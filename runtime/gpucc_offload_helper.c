/* The process that holds the GPU for a program compiled with GPU offload (docs/gpu-offload.md, "The
 * helper"). The run-time library carries this executable inside itself and starts it from memory.
 *
 * It exists because a GPU failure cannot be survived in one's own process: after a page fault on the
 * device, or a reset that some other program caused, the HSA runtime calls abort() from a thread of its
 * own, while calls that wait for the GPU never return. Here that ends or stops only the helper; the
 * program notices and runs its own loop.
 *
 * Usage (by the library only): gpucc-offload <fd of the control block> <pid of the program> */
#define _GNU_SOURCE
#include "gpucc_offload_ctl.h"
#include "gpucc_offload.h"
#include <dlfcn.h>
#include <errno.h>
#include <limits.h>
#include <linux/futex.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#ifndef GPUCC_ROCM_LIBDIR
#define GPUCC_ROCM_LIBDIR ""
#endif

static struct gpucc_ctl* c;

static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static void note(const char* s) { snprintf(c->note, sizeof c->note, "%s", s ? s : ""); }

/* ---- guard against a start-up race in the ROCm 7.10 HSA runtime (docs/amd-toolchain.md) ----
 * While the runtime initialises, inside the first HIP call of the process, it starts two service threads
 * before it has built the lists they wait on. A thread that looks first either waits for ever or reads
 * through a null pointer. So a thread created during that call starts with a wait for it to return (two
 * seconds at most). Without the guard a process confined to one CPU hung every time. */
static __thread int t_in_start;
static pthread_mutex_t s_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t s_cv = PTHREAD_COND_INITIALIZER;
static int s_started;
struct held { void* (*fn)(void*); void* arg; };
static void* held_thread(void* p) {
    struct held h = *(struct held*)p;
    struct timespec until;
    free(p);
    clock_gettime(CLOCK_REALTIME, &until);
    until.tv_sec += 2;
    pthread_mutex_lock(&s_mu);
    while (!s_started && pthread_cond_timedwait(&s_cv, &s_mu, &until) == 0) {}
    pthread_mutex_unlock(&s_mu);
    return h.fn(h.arg);
}
int pthread_create(pthread_t* t, const pthread_attr_t* attr, void* (*fn)(void*), void* arg) {
    typedef int (*create_fn)(pthread_t*, const pthread_attr_t*, void* (*)(void*), void*);
    static create_fn real;
    if (!real) real = (create_fn)dlsym(RTLD_NEXT, "pthread_create");
    if (!real) return EAGAIN;
    struct held* h = t_in_start ? malloc(sizeof *h) : NULL;
    if (!h) return real(t, attr, fn, arg);
    h->fn = fn; h->arg = arg;
    int r = real(t, attr, held_thread, h);
    if (r != 0) free(h);
    return r;
}
static void start_done(void) {
    t_in_start = 0;
    pthread_mutex_lock(&s_mu);
    s_started = 1;
    pthread_cond_broadcast(&s_cv);
    pthread_mutex_unlock(&s_mu);
}

/* ---- HIP and rocBLAS, by hand: no ROCm file is needed to build this ---- */
enum { H2D = 1, D2H = 2, BLAS_N = 111, BLAS_T = 112 };
static struct {
    int (*Init)(unsigned); int (*GetDeviceCount)(int*); int (*Malloc)(void**, size_t); int (*Free)(void*);
    int (*Memcpy)(void*, const void*, size_t, int); int (*MemcpyAsync)(void*, const void*, size_t, int, void*);
    int (*DeviceSynchronize)(void); int (*MemGetInfo)(size_t*, size_t*); int (*HostMalloc)(void**, size_t, unsigned);
    int (*StreamCreate)(void**); int (*StreamSynchronize)(void*);
    int (*ModuleLoadData)(void**, const void*); int (*ModuleGetFunction)(void**, void*, const char*);
    int (*ModuleLaunchKernel)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**);
} hip;
static int (*dgemm)(void*, int, int, int, int, int, const double*, const double*, int, const double*, int, const double*, double*, int);
static int (*sgemm)(void*, int, int, int, int, int, const float*, const float*, int, const float*, int, const float*, float*, int);
static void *blas_handle, *stream[2];
static char* block; static size_t block_len;

static void* open_gpu_lib(const char* a, const char* b) {
    const char* env = getenv("GPUCC_OFFLOAD_ROCM_LIB");
    const char* const dirs[2] = { env && *env ? env : GPUCC_ROCM_LIBDIR, "" };
    for (int d = 0; d < (env && *env ? 1 : 2); d++) for (int k = 0; k < 2; k++) {
        char path[4096];
        if (d == 0 && !dirs[0][0]) continue;
        snprintf(path, sizeof path, "%s%s%s", dirs[d], dirs[d][0] ? "/" : "", k ? b : a);
        void* h = dlopen(path, RTLD_NOW | RTLD_GLOBAL);
        if (h) return h;
    }
    return NULL;
}

static int start_hip(void) {
    void* h = open_gpu_lib("libamdhip64.so", "libamdhip64.so.7");
    if (!h) { note(dlerror()); return -1; }
#define F(N) if (!(*(void**)&hip.N = dlsym(h, "hip" #N))) { note("the HIP library lacks hip" #N); return -1; }
    F(Init) F(GetDeviceCount) F(Malloc) F(Free) F(Memcpy) F(MemcpyAsync) F(DeviceSynchronize) F(MemGetInfo) F(HostMalloc) F(StreamCreate) F(StreamSynchronize)
    F(ModuleLoadData) F(ModuleGetFunction) F(ModuleLaunchKernel)
    int n = 0;
    t_in_start = 1;
    int st = hip.Init(0) != 0 || hip.GetDeviceCount(&n) != 0;
    void* probe = NULL;                       /* the runtime itself starts in the first call that needs the device */
    if (!st && n >= 1 && hip.Malloc(&probe, 64) == 0 && probe) hip.Free(probe);
    start_done();
    if (st || n < 1) { note("no usable GPU device"); return -1; }
    for (int k = 0; k < 2; k++) if (hip.HostMalloc(&c->slots[k], SLOT, 0) != 0 || hip.StreamCreate(&stream[k]) != 0) { note("no memory for transfers"); return -1; }
    return 0;
}

static int start_blas(void) {
    static int state;
    if (state) return state;
    state = -1;
    void* h = open_gpu_lib("librocblas.so", "librocblas.so.5");
    if (!h) { note(dlerror()); return -1; }
    int (*create)(void**) = (int (*)(void**))dlsym(h, "rocblas_create_handle");
    *(void**)&dgemm = dlsym(h, "rocblas_dgemm");
    *(void**)&sgemm = dlsym(h, "rocblas_sgemm");
    if (!create || !dgemm || !sgemm || create(&blas_handle) != 0) { note("rocBLAS does not start"); return -1; }
    return state = 1;
}

/* ---- transfers ---- */
static int64_t ahead_off = -1, ahead_len; static int ahead_slot;        /* the piece being fetched before it is asked for */
static int settle(void) { ahead_off = -1; return hip.StreamSynchronize(stream[0]) | hip.StreamSynchronize(stream[1]); }
static int put(void) {
    const int k = c->slot;
    if (c->off < 0 || c->len < 0 || c->len > SLOT || (size_t)(c->off + c->len) > block_len) return GPUCC_RT_GPU_ERROR;
    return hip.MemcpyAsync(block + c->off, c->slots[k], (size_t)c->len, H2D, stream[k]) || hip.StreamSynchronize(stream[1 - k]) ? GPUCC_RT_GPU_ERROR : 0;
}
static int get(void) {
    const int k = c->slot;
    if (c->off < 0 || c->len < 0 || c->len > SLOT || (size_t)(c->off + c->len) > block_len) return GPUCC_RT_GPU_ERROR;
    if (ahead_off == c->off && ahead_len == c->len && ahead_slot == k) { if (hip.StreamSynchronize(stream[k]) != 0) return GPUCC_RT_GPU_ERROR; }
    else if (hip.StreamSynchronize(stream[k]) != 0 || hip.Memcpy(c->slots[k], block + c->off, (size_t)c->len, D2H) != 0) return GPUCC_RT_GPU_ERROR;
    ahead_off = -1;
    if (c->next_len > 0 && c->next_len <= SLOT && (size_t)(c->next_off + c->next_len) <= block_len) {
        if (hip.MemcpyAsync(c->slots[1 - k], block + c->next_off, (size_t)c->next_len, D2H, stream[1 - k]) != 0) return GPUCC_RT_GPU_ERROR;
        ahead_off = c->next_off; ahead_len = c->next_len; ahead_slot = 1 - k;
    }
    return 0;
}

/* ---- kernels ---- */
extern const char gpucc_mm_co[], gpucc_mm_co_end[];
static int run_mm(void) {
    static int state; static void* fn[5][2];
    static const char* const ty[5] = { 0, "f32", "f64", "i32", "i64" };
    const int mode = c->mm.mode, tc = c->mm.tc;
    unsigned flag = 0;
    if (settle() != 0) return GPUCC_RT_GPU_ERROR;
    if (c->blas) {
        if (start_blas() != 1) return GPUCC_RT_NO_GPU;
        /* Row-major C = A'B' is column-major C^T = B'^T A'^T: a row-major matrix read column-major is its
         * transpose, so the operands swap and each keeps its own transpose flag. */
        const double beta = mode & GPUCC_MM_CLEAR ? 0.0 : mode & GPUCC_MM_SCALE ? c->mm.fb : 1.0, fs = c->mm.fs;
        const float fsf = (float)fs, betaf = (float)beta;
        const int tb = c->mm.tb ? BLAS_T : BLAS_N, ta = c->mm.ta ? BLAS_T : BLAS_N, n = (int)c->mm.n, m = (int)c->mm.m, k = (int)c->mm.k;
        const int st = tc == 2 ? dgemm(blas_handle, tb, ta, m, n, k, &fs, (double*)(block + c->mm.b), (int)c->mm.ldb, (double*)(block + c->mm.a), (int)c->mm.lda, &beta, (double*)(block + c->mm.c), (int)c->mm.ldc)
                               : sgemm(blas_handle, tb, ta, m, n, k, &fsf, (float*)(block + c->mm.b), (int)c->mm.ldb, (float*)(block + c->mm.a), (int)c->mm.lda, &betaf, (float*)(block + c->mm.c), (int)c->mm.ldc);
        return st != 0 || hip.DeviceSynchronize() != 0 ? GPUCC_RT_GPU_ERROR : 0;
    }
    if (!state) {
        void* mod = NULL; char nm[32];
        state = -1;
        if (gpucc_mm_co_end - gpucc_mm_co < 64 || hip.ModuleLoadData(&mod, gpucc_mm_co) != 0) note("the library's kernels do not load on this device");
        else {
            state = 1;
            for (int t = 1; t <= 4; t++) for (int q = 0; q < 2; q++) { snprintf(nm, sizeof nm, "gpucc_mm_%s_%d", ty[t], q); if (hip.ModuleGetFunction(&fn[t][q], mod, nm) != 0) state = -1; }
        }
    }
    if (state != 1) return GPUCC_RT_NO_GPU;
    struct gpucc_mm_args a;
    memset(&a, 0, sizeof a);
    a.A = block + c->mm.a; a.B = block + c->mm.b; a.C0 = block + c->mm.c; a.W = block + c->mm.w; a.nan = (unsigned*)block;
    a.n = c->mm.n; a.m = c->mm.m; a.k = c->mm.k; a.lda = c->mm.lda; a.ldb = c->mm.ldb; a.ldc = c->mm.ldc;
    a.fs = c->mm.fs; a.fb = c->mm.fb; a.is = c->mm.is; a.ib = c->mm.ib; a.ta = c->mm.ta; a.tb = c->mm.tb; a.mode = mode;
    if (hip.Memcpy(block, &flag, sizeof flag, H2D) != 0) return GPUCC_RT_GPU_ERROR;
    const int post = ((mode & GPUCC_MM_FORM) >> GPUCC_MM_FORM_SHIFT) == GPUCC_MM_POST;
    for (long z = 0; z < a.k; z += c->mm.chunk) {
        struct gpucc_mm_args b = a;
        b.k0 = z; b.k1 = a.k - z < c->mm.chunk ? a.k : z + c->mm.chunk;
        void* params[1] = { &b };
        if (hip.ModuleLaunchKernel(fn[tc][post], (unsigned)((a.m + 31) / 32), (unsigned)((a.n + 31) / 32), 1, 256, 1, 1, 0, NULL, params, NULL) != 0) return GPUCC_RT_GPU_ERROR;
    }
    if (hip.DeviceSynchronize() != 0 || hip.Memcpy(&flag, block, sizeof flag, D2H) != 0) return GPUCC_RT_GPU_ERROR;
    return tc <= 2 && flag ? GPUCC_RT_NAN : 0;
}

static struct { int64_t key; int id; void* fn[R_KERN]; } region[64];
static struct { int64_t key; void* mod; } mods[64];
static int nregion, nmod;
static int load_code(void) {
    if (nmod == 64 || !c->code || hip.ModuleLoadData(&mods[nmod].mod, c->code) != 0) { note("the program's kernels do not load on this device"); return GPUCC_RT_NO_KERNEL; }
    mods[nmod++].key = c->code_key;
    return 0;
}
static void** region_kernels(int64_t key, int id, int nk) {
    int m = 0;
    for (int i = 0; i < nregion; i++) if (region[i].key == key && region[i].id == id) return region[i].fn;
    while (m < nmod && mods[m].key != key) m++;
    if (nregion == 64 || m == nmod) return NULL;
    for (int k = 0; k < nk; k++) { char nm[48]; snprintf(nm, sizeof nm, "gk%d_%d", id, k); if (hip.ModuleGetFunction(&region[nregion].fn[k], mods[m].mod, nm) != 0) return NULL; }
    region[nregion].key = key; region[nregion].id = id;
    return region[nregion++].fn;
}

static void hand_over(void);
/* Lets the program run host operation op; it may fetch arrays (C_GET) before it answers. */
static int64_t call_program(int64_t op, int64_t t) {
    c->rg.op = op; c->rg.t = t; c->ask = H_CALL; c->rc = 0;
    for (;;) {
        hand_over();
        if (c->cmd == C_GET) { c->ask = H_ANSWER; c->rc = get(); if (c->rc) return -1; continue; }
        c->ask = H_ANSWER;
        return c->cmd == C_CONTINUE ? c->rc : -1;
    }
}

struct region_args { void* buf[R_ARR]; long off[R_ARR], len[R_ARR], iv[R_IV]; double fv[R_FV]; long t, lo[3], n[3]; unsigned* flag; long* cell; long first[3]; };      /* first: where a piece of a launch begins */
static int run_region(void) {
    const int64_t* D = c->rg.D;
    const int na = (int)D[0], nk = (int)D[1], ni = (int)D[3], nf = (int)D[4], nit = (int)D[7], sa = (int)D[9], sb = (int)D[10], cop = (int)D[11], before = (int)D[12];
    const int64_t t0 = D[5], steps = D[6], *arr = D + R_HEAD, *ker = arr + 2 * na, *item = ker + R_KER * nk;
    static const unsigned bx[4][3] = { { 1, 1, 1 }, { 256, 1, 1 }, { 64, 4, 1 }, { 64, 2, 2 } };
    void** fn = region_kernels(c->code_key, (int)D[8], nk);
    unsigned flag[32] = { 0 };
    struct region_args a;
    double since = 0;
    if (!fn) return GPUCC_RT_NO_KERNEL;
    if (settle() != 0 || hip.Memcpy(block, flag, sizeof flag, H2D) != 0) return GPUCC_RT_GPU_ERROR;
    memset(&a, 0, sizeof a);
    for (int i = 0; i < na; i++) {
        a.buf[i] = block + c->rg.at[i] - arr[2 * i];               /* so that the source's own subscripts work */
        a.off[i] = arr[2 * i]; a.len[i] = arr[2 * i + 1]; c->rg.holds[i] = i;
    }
    memset(c->rg.role, 0, sizeof c->rg.role);
    a.flag = (unsigned*)block; a.cell = (long*)(block + 64);
#define SCALARS() (memcpy(a.iv, c->rg.iv, (size_t)ni * 8), memcpy(a.fv, c->rg.fv, (size_t)nf * 8))
#define LOOK() (hip.DeviceSynchronize() != 0 || hip.Memcpy(flag, block, sizeof flag, D2H) != 0)
#define FLAGGED() (flag[0] == 1 ? GPUCC_RT_NAN : GPUCC_RT_OUTSIDE)
    SCALARS();
    if (before && call_program(cop, t0) != 0) return GPUCC_RT_SMALL;       /* not a single step */
    for (int64_t s = 0;;) {
        a.t = t0 + s;
        for (int x = 0; x < nit; x++) {
            const int64_t* it = item + x * R_ITEM;
            if (it[0] == 2) {
                void* p = a.buf[sa]; a.buf[sa] = a.buf[sb]; a.buf[sb] = p;
                long o = a.off[sa]; a.off[sa] = a.off[sb]; a.off[sb] = o; o = a.len[sa]; a.len[sa] = a.len[sb]; a.len[sb] = o;
                int h = c->rg.holds[sa]; c->rg.holds[sa] = c->rg.holds[sb]; c->rg.holds[sb] = h;
                continue;
            }
            if (it[0] == 0) {
                const int64_t* q = ker + R_KER * it[1]; const int nd = (int)q[0]; unsigned g[3] = { 1, 1, 1 }; void* params[1] = { &a };
                if (q[13]) {
                    long cells[4];
                    for (int r = 0; r < 4; r++) cells[r] = q[13 + r] == 2 ? LONG_MIN : q[13 + r] == 3 ? LONG_MAX : 0;
                    if (hip.DeviceSynchronize() != 0 || hip.Memcpy(a.cell, cells, sizeof cells, H2D) != 0) return GPUCC_RT_GPU_ERROR;
                }
                int none = 0;
                for (int d = 0; d < 3; d++) { a.lo[d] = q[1 + 4 * d] + q[3 + 4 * d] * a.t; a.n[d] = q[2 + 4 * d] + q[4 + 4 * d] * a.t; none |= a.n[d] < 1; }
                if (none) continue;                        /* loops that do not run at this step */
                /* HIP takes no more than 65536 groups in y and in z: longer loops go in pieces. */
                int64_t gr[3] = { 1, 1, 1 };                 /* groups in x, y, z */
                for (int d = 0; d < nd; d++) { const int64_t b = bx[nd][nd - 1 - d]; gr[nd - 1 - d] = (a.n[d] + b - 1) / b; }
                if (gr[0] > (1L << 31) / bx[nd][0]) return GPUCC_RT_TOO_BIG;
                for (int64_t z = 0; z < gr[2]; z += 65536) for (int64_t y = 0; y < gr[1]; y += 65536) {
                    for (int k = 0; k < 2; k++) { const int64_t left = gr[k + 1] - (k ? z : y); g[k + 1] = (unsigned)(left < 65536 ? left : 65536); }
                    g[0] = (unsigned)gr[0];
                    memset(a.first, 0, sizeof a.first);
                    if (nd >= 2) a.first[nd - 2] = y * bx[nd][1];
                    if (nd == 3) a.first[0] = z * bx[nd][2];
                    if (hip.ModuleLaunchKernel(fn[it[1]], g[0], g[1], g[2], bx[nd][0], bx[nd][1], bx[nd][2], 0, NULL, params, NULL) != 0) return GPUCC_RT_GPU_ERROR;
                }
                for (int i = 0; i < na; i++) c->rg.role[c->rg.holds[i]][i] = 1;
                continue;
            }
            /* a part that runs in order, in the program */
            if (it[0] == 3 || it[2]) {
                if (LOOK()) return GPUCC_RT_GPU_ERROR;
                if (flag[0]) return FLAGGED();
                memcpy(c->rg.cells, (char*)flag + 64, sizeof c->rg.cells);
                since = 0;
            }
            const int64_t r = call_program(it[1], a.t);
            if (r != 0) return r < 0 ? GPUCC_RT_GPU_ERROR : GPUCC_RT_NAN;
            SCALARS();
        }
        s++;
        int last = s == steps;
        if (cop >= 0) { last = call_program(cop, a.t) != 0; }
        /* Wait now and then: it bounds what is queued, and a NaN ends the attempt early. */
        since += c->rg.F[1] + nk * c->rg.launch_ns;
        if (since > 50e6 || last) {
            since = 0;
            if (LOOK()) return GPUCC_RT_GPU_ERROR;
            if (flag[0]) return FLAGGED();
            if (kill(c->program, 0) != 0) _exit(0);
        }
        if (last) { c->rg.steps = s; return 0; }
    }
}

/* ---- taking turns ---- */
static int alone(void) { return kill(c->program, 0) != 0 && errno == ESRCH; }
/* Give the program its turn and wait for the next one. Ends the process when the program is gone, or when
 * nothing has been asked for in half a minute: an idle helper would only hold device memory. */
static void hand_over(void) {
    const struct timespec tick = { 0, 100000000 };
    __atomic_store_n(&c->turn, T_PROGRAM, __ATOMIC_RELEASE);
    syscall(SYS_futex, &c->turn, FUTEX_WAKE, 1, NULL, NULL, 0);
    for (int i = 0; i < 4000; i++) { if (__atomic_load_n(&c->turn, __ATOMIC_ACQUIRE) == T_HELPER) return; __builtin_ia32_pause(); }
    for (int idle = 0; __atomic_load_n(&c->turn, __ATOMIC_ACQUIRE) != T_HELPER;) {
        syscall(SYS_futex, &c->turn, FUTEX_WAIT, T_PROGRAM, &tick, NULL, 0);
        if (alone()) _exit(0);
        if (++idle > 300 && c->ask == H_ANSWER) {
            uint32_t want = T_PROGRAM;
            if (__atomic_compare_exchange_n(&c->turn, &want, T_GONE, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) _exit(0);
        }
    }
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    c = mmap(NULL, sizeof *c, PROT_READ | PROT_WRITE, MAP_SHARED, atoi(argv[1]), 0);
    if (c == MAP_FAILED) return 2;
    close(atoi(argv[1]));
    c->program = atoi(argv[2]); c->helper = getpid();
    prctl(PR_SET_NAME, "gpucc-offload");
    prctl(PR_SET_PTRACER, (unsigned long)c->program, 0, 0, 0);      /* the program moves its arrays into this process and out */
    sigset_t none; sigemptyset(&none); sigprocmask(SIG_SETMASK, &none, NULL);
    const double t0 = now_ms();
    c->rc = start_hip() == 0 ? 0 : GPUCC_RT_NO_GPU;
    c->start_ms = now_ms() - t0;
    c->ask = H_ANSWER;
    for (int served = 0;;) {
        const int dead = c->rc == GPUCC_RT_NO_GPU && !served;
        if (dead) { __atomic_store_n(&c->turn, T_PROGRAM, __ATOMIC_RELEASE); syscall(SYS_futex, &c->turn, FUTEX_WAKE, 1, NULL, NULL, 0); _exit(1); }
        hand_over();
        served++;
        if (c->test > 0 && served >= c->test) abort();                            /* testing: the GPU fails; */
        if (c->test < 0 && served >= -c->test) { c->test = 0; raise(SIGSTOP); }    /* the GPU never answers */
        switch (c->cmd) {
            case C_ALLOC: {
                size_t fr = 0, tot = 0;
                if (block) { settle(); hip.Free(block); block = NULL; block_len = 0; }
                if (hip.MemGetInfo(&fr, &tot) != 0 || (double)fr < (double)c->len + (double)c->reserve) { c->rc = GPUCC_RT_NO_MEM; break; }
                c->rc = hip.Malloc((void**)&block, (size_t)c->len) == 0 && block ? 0 : GPUCC_RT_GPU_ERROR;
                block_len = c->rc ? 0 : (size_t)c->len;
                break;
            }
            case C_FREE: settle(); if (block) hip.Free(block); block = NULL; block_len = 0; c->rc = 0; break;
            case C_PUT: c->rc = put(); break;
            case C_GET: c->rc = get(); break;
            case C_CODE_BUFFER: free(c->code); c->code = c->len > 0 && c->len < (64 << 20) ? malloc((size_t)c->len) : NULL; c->rc = c->code ? 0 : GPUCC_RT_NO_KERNEL; break;
            case C_CODE: c->rc = load_code(); c->code = NULL; break;     /* (the loaded module may go on using the bytes) */
            case C_MM: c->rc = run_mm(); break;
            case C_REGION: c->rc = run_region(); c->ask = H_ANSWER; break;
            case C_QUIT: _exit(0);
            default: c->rc = GPUCC_RT_BAD_ARGS;
        }
    }
}
