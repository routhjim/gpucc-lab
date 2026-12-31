/* Run-time library for gpucc -fgpu-offload. See gpucc_offload.h for the interface and
 * docs/gpu-offload.md for the design.
 *
 * The GPU libraries (HIP and rocBLAS) are loaded with dlopen on first use, so a program linked with
 * this library starts and runs on a machine that has neither: every call then returns
 * GPUCC_RT_NO_GPU and the program's own loops do the work.
 *
 * Environment:
 *   GPUCC_OFFLOAD=0            never use the GPU
 *   GPUCC_OFFLOAD_MIN=<count>  smallest n*m*k worth sending to the GPU (default below)
 *   GPUCC_OFFLOAD_MIN_FIRST=<count>  the GPU is started (about 0.12 s, once per process) only when
 *                              the multiplies that qualified so far add up to this much n*m*k
 *   GPUCC_OFFLOAD_WARM=1       start the GPU from a background thread when the program starts
 *   GPUCC_OFFLOAD_MAX_MB=<mb>  largest total size of the three matrices (default 4096)
 *   GPUCC_OFFLOAD_ROCM_LIB=<dir>  directory holding libamdhip64.so and librocblas.so; when set, no
 *                              other place is tried
 *   GPUCC_OFFLOAD_VERBOSE=1    one line on stderr per call; 2 adds timings
 *   GPUCC_OFFLOAD_MIN_CPUS=<n> the GPU is not started when the process may run on fewer CPUs than
 *                              this (default 1: no limit). Before the start-up guard below, a
 *                              process pinned to one CPU hung every time in the HIP runtime.
 * For gpucc_rt_kernel (docs/llm-gpu-kernels.md) also:
 *   GPUCC_OFFLOAD_KMIN=<count> replaces every kernel's own smallest amount of work
 *   GPUCC_OFFLOAD_KERNEL_DIR=<dir>  where the kernel libraries are (nothing else is tried)
 *   GPUCC_OFFLOAD_RESERVE_MB=<mb>   device memory that must stay free after the call's buffers
 *                              (default 2048)
 *   GPUCC_OFFLOAD_WHOLE_COPYBACK=1  copy 'b' arrays back whole instead of only the bytes the kernel
 *                              changed (faster; wrong when another thread writes elements of
 *                              the array that the nest does not touch)
 *   GPUCC_OFFLOAD_POISON=1     testing: buffers that are not copied to the device are filled with a
 *                              pattern first, so that a kernel that reads them gives wrong results
 */
#define _GNU_SOURCE
#include "gpucc_offload.h"
#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Measured on an RX 7900 XTX (docs/gpu-offload.md): for square double matrices a GPU call, copies
 * included, beats gpucc's own code for the loop from about n = 48 and gcc -O3's from about n = 120.
 * The loop that runs instead is gpucc's, so the default sits just above its break-even: 64^3.
 * Starting the GPU costs about 0.12 s, which is what gpucc's loop needs for about 1e8 steps. */
#ifndef GPUCC_OFFLOAD_DEFAULT_MIN
#define GPUCC_OFFLOAD_DEFAULT_MIN 262144L
#endif
#ifndef GPUCC_OFFLOAD_DEFAULT_MIN_FIRST
#define GPUCC_OFFLOAD_DEFAULT_MIN_FIRST 1e8
#endif
#ifndef GPUCC_ROCM_LIBDIR
#define GPUCC_ROCM_LIBDIR ""
#endif

static long cube_root_floor(double v) {
    long r = 1;
    while ((double)(r + 1) * (double)(r + 1) * (double)(r + 1) <= v) r++;
    return r;
}

static double g_min_work = (double)GPUCC_OFFLOAD_DEFAULT_MIN;
static double g_min_first = GPUCC_OFFLOAD_DEFAULT_MIN_FIRST, g_pending_work;
long gpucc_rt_gemm_min_dim = 64; /* cube_root_floor(GPUCC_OFFLOAD_DEFAULT_MIN), reset by rt_config */
static double g_max_bytes = 4096.0 * 1048576.0;
static int g_verbose, g_disabled, g_warm;
static void* rt_warm_thread(void* arg);
static unsigned long g_n_ok, g_n_refused;

static double g_reserve_bytes = 2048.0 * 1048576.0, g_kmin = -1;
static int g_poison, g_min_cpus = 1, g_whole_copyback;
long gpucc_rt_kernel_force; /* nonzero: generated code calls gpucc_rt_kernel whatever the amount of work */

static void rt_after_fork_in_child(void);

__attribute__((constructor)) static void rt_config(void) {
    const char* s;
    pthread_atfork(NULL, NULL, rt_after_fork_in_child);
    if ((s = getenv("GPUCC_OFFLOAD_MIN")) && *s) { g_min_work = atof(s); if (g_min_work < 1) g_min_work = 1; }
    if ((s = getenv("GPUCC_OFFLOAD_MAX_MB")) && *s) g_max_bytes = atof(s) * 1048576.0;
    if ((s = getenv("GPUCC_OFFLOAD_VERBOSE")) && *s) g_verbose = atoi(s);
    if ((s = getenv("GPUCC_OFFLOAD_MIN_FIRST")) && *s) g_min_first = atof(s);
    if ((s = getenv("GPUCC_OFFLOAD")) && s[0] == '0') g_disabled = 1;
    gpucc_rt_gemm_min_dim = cube_root_floor(g_min_work);
    if ((s = getenv("GPUCC_OFFLOAD_KMIN")) && *s) { g_kmin = atof(s); gpucc_rt_kernel_force = 1; }
    if ((s = getenv("GPUCC_OFFLOAD_RESERVE_MB")) && *s) g_reserve_bytes = atof(s) * 1048576.0;
    if ((s = getenv("GPUCC_OFFLOAD_POISON")) && s[0] == '1') g_poison = 1;
    if ((s = getenv("GPUCC_OFFLOAD_MIN_CPUS")) && *s) g_min_cpus = atoi(s);
    if ((s = getenv("GPUCC_OFFLOAD_WHOLE_COPYBACK")) && s[0] == '1') g_whole_copyback = 1;
    if ((s = getenv("GPUCC_OFFLOAD_WARM")) && s[0] == '1' && !g_disabled) {
        pthread_t t;
        if (pthread_create(&t, NULL, rt_warm_thread, NULL) == 0) { pthread_detach(t); g_warm = 1; }
    }
}

/* ---- the GPU libraries, by hand: no ROCm header or library is needed to build this file ---- */
typedef int (*fn_hipInit)(unsigned);
typedef int (*fn_hipGetDeviceCount)(int*);
typedef int (*fn_hipMalloc)(void**, size_t);
typedef int (*fn_hipFree)(void*);
typedef int (*fn_hipMemcpy)(void*, const void*, size_t, int);
typedef int (*fn_hipDeviceSynchronize)(void);
typedef int (*fn_hipMemGetInfo)(size_t*, size_t*);
typedef int (*fn_create_handle)(void**);
typedef int (*fn_dgemm)(void*, int, int, int, int, int, const double*, const double*, int, const double*, int,
                        const double*, double*, int);
typedef int (*fn_sgemm)(void*, int, int, int, int, int, const float*, const float*, int, const float*, int,
                        const float*, float*, int);
enum { HIP_H2D = 1, HIP_D2H = 2, ROCBLAS_N = 111, ROCBLAS_T = 112 };

typedef int (*fn_kernel_run)(void** buf, const long* iv, const double* fv);
enum { K_MAX_ARR = 16, K_MAX_LIBS = 64 };
static struct {
    int state; /* HIP: 0 not tried, 1 ready, -1 failed */
    int blas;  /* rocBLAS, once HIP is ready: 0 not tried, 1 ready, -1 failed */
    fn_hipMalloc hipMalloc; fn_hipFree hipFree; fn_hipMemcpy hipMemcpy; fn_hipDeviceSynchronize hipSync;
    fn_hipMemGetInfo hipMemGetInfo;
    fn_dgemm dgemm; fn_sgemm sgemm;
    void* handle;
    void* kdev[K_MAX_ARR]; size_t kdev_cap[K_MAX_ARR]; /* device buffers of gpucc_rt_kernel, by argument position */
    void* kstage; size_t kstage_cap;
    void* ksnap; size_t ksnap_cap;   /* what was sent to the device of the 'b' arrays */
    struct { char* path; fn_kernel_run run; } klib[K_MAX_LIBS]; int nklib; /* run == NULL: could not be loaded */
    void* dev[3]; size_t dev_cap[3]; /* device buffers for A, B, C, kept between calls */
    void* stage; size_t stage_cap;   /* host buffer the result lands in before it is copied to C */
} G;
static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;

/* ---- guard against a start-up race in the ROCm 7.10 HSA runtime (docs/amd-toolchain.md) ----
 * While the runtime initialises, inside the first HIP call of the process, it starts two service
 * threads before it has built the lists they wait on. A thread that looks first either waits for
 * ever (the program hangs at its first kernel) or reads through a null pointer. gpucc guards its
 * own start the same way (hip-compat/rt_start_guard.hpp): this library defines pthread_create, and a
 * thread created by a thread that is inside the first HIP call starts with a wait for that call to
 * return (two seconds at most). Every other pthread_create of the program goes straight through.
 * Without the guard a program confined to one CPU hung every time. */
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
    if (!real) return 11; /* EAGAIN */
    if (!t_in_start) return real(t, attr, fn, arg);
    struct held* h = malloc(sizeof *h);
    if (!h) return real(t, attr, fn, arg);
    h->fn = fn; h->arg = arg;
    int r = real(t, attr, held_thread, h);
    if (r != 0) free(h);
    return r;
}

static void rt_start_done(void) {
    t_in_start = 0;
    pthread_mutex_lock(&s_mu);
    s_started = 1;
    pthread_cond_broadcast(&s_cv);
    pthread_mutex_unlock(&s_mu);
}

static double now_ms(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static void* open_lib(const char* dir, const char* name) {
    char path[4096];
    if (dir && *dir) { snprintf(path, sizeof path, "%s/%s", dir, name); return dlopen(path, RTLD_NOW | RTLD_GLOBAL); }
    return dlopen(name, RTLD_NOW | RTLD_GLOBAL);
}

static void* open_gpu_lib(const char* a, const char* b) {
    const char* env = getenv("GPUCC_OFFLOAD_ROCM_LIB");
    void* h;
    if (env && *env) { h = open_lib(env, a); return h ? h : open_lib(env, b); }
    if (GPUCC_ROCM_LIBDIR[0]) {
        if ((h = open_lib(GPUCC_ROCM_LIBDIR, a))) return h;
        if ((h = open_lib(GPUCC_ROCM_LIBDIR, b))) return h;
    }
    h = open_lib(NULL, a);
    return h ? h : open_lib(NULL, b);
}

static int rt_init_locked(void) {
    if (G.state) return G.state;
    G.state = -1;
    if (g_disabled) return -1;
    {   /* An escape for machines on which HIP does not start reliably in a process confined to a few CPUs. */
        cpu_set_t set;
        int n = sched_getaffinity(0, sizeof set, &set) == 0 ? CPU_COUNT(&set) : g_min_cpus;
        if (n < g_min_cpus) {
            if (g_verbose) fprintf(stderr, "gpucc-offload: the process may use %d CPU(s), fewer than %d: GPU not started\n", n, g_min_cpus);
            return -1;
        }
    }
    double t0 = now_ms();
    void* hip = open_gpu_lib("libamdhip64.so", "libamdhip64.so.7");
    if (!hip) { if (g_verbose) fprintf(stderr, "gpucc-offload: no HIP runtime (%s)\n", dlerror()); return -1; }
    fn_hipInit hipInit = (fn_hipInit)dlsym(hip, "hipInit");
    fn_hipGetDeviceCount hipGetDeviceCount = (fn_hipGetDeviceCount)dlsym(hip, "hipGetDeviceCount");
    G.hipMalloc = (fn_hipMalloc)dlsym(hip, "hipMalloc");
    G.hipFree = (fn_hipFree)dlsym(hip, "hipFree");
    G.hipMemcpy = (fn_hipMemcpy)dlsym(hip, "hipMemcpy");
    G.hipSync = (fn_hipDeviceSynchronize)dlsym(hip, "hipDeviceSynchronize");
    G.hipMemGetInfo = (fn_hipMemGetInfo)dlsym(hip, "hipMemGetInfo");
    if (!hipInit || !hipGetDeviceCount || !G.hipMalloc || !G.hipFree || !G.hipMemcpy || !G.hipSync || !G.hipMemGetInfo) {
        if (g_verbose) fprintf(stderr, "gpucc-offload: GPU libraries lack a needed function\n");
        return -1;
    }
    int ndev = 0;
    t_in_start = 1;
    int st = hipInit(0) != 0 || hipGetDeviceCount(&ndev) != 0;
    void* probe = NULL;                       /* the runtime itself starts in the first call that needs the device */
    if (!st && ndev >= 1 && G.hipMalloc(&probe, 64) == 0 && probe) G.hipFree(probe);
    rt_start_done();
    if (st || ndev < 1) {
        if (g_verbose) fprintf(stderr, "gpucc-offload: no usable GPU device\n");
        return -1;
    }
    G.state = 1;
    if (g_verbose) fprintf(stderr, "gpucc-offload: GPU ready (%.1f ms)\n", now_ms() - t0);
    return 1;
}

/* rocBLAS on top of a started HIP: needed by the matrix multiply only. */
static int rt_init_blas_locked(void) {
    if (rt_init_locked() != 1) return -1;
    if (G.blas) return G.blas;
    G.blas = -1;
    double t0 = now_ms();
    void* blas = open_gpu_lib("librocblas.so", "librocblas.so.5");
    if (!blas) { if (g_verbose) fprintf(stderr, "gpucc-offload: no rocBLAS (%s)\n", dlerror()); return -1; }
    fn_create_handle create = (fn_create_handle)dlsym(blas, "rocblas_create_handle");
    G.dgemm = (fn_dgemm)dlsym(blas, "rocblas_dgemm");
    G.sgemm = (fn_sgemm)dlsym(blas, "rocblas_sgemm");
    if (!create || !G.dgemm || !G.sgemm) {
        if (g_verbose) fprintf(stderr, "gpucc-offload: GPU libraries lack a needed function\n");
        return -1;
    }
    if (create(&G.handle) != 0 || !G.handle) {
        if (g_verbose) fprintf(stderr, "gpucc-offload: rocblas_create_handle failed\n");
        return -1;
    }
    G.blas = 1;
    if (g_verbose) fprintf(stderr, "gpucc-offload: rocBLAS ready (%.1f ms)\n", now_ms() - t0);
    return 1;
}

/* A forked child does not inherit a usable GPU context: it keeps to its own loops. */
static void rt_after_fork_in_child(void) {
    pthread_mutex_t fresh = PTHREAD_MUTEX_INITIALIZER;
    g_lock = fresh;
    g_disabled = 1;
    G.state = -1;
}

static void* rt_warm_thread(void* arg) {
    (void)arg;
    pthread_mutex_lock(&g_lock);
    rt_init_blas_locked();
    pthread_mutex_unlock(&g_lock);
    return NULL;
}

static int dev_reserve(int i, size_t bytes) {
    if (G.dev_cap[i] >= bytes) return 0;
    if (G.dev[i]) { G.hipFree(G.dev[i]); G.dev[i] = NULL; G.dev_cap[i] = 0; }
    if (G.hipMalloc(&G.dev[i], bytes) != 0 || !G.dev[i]) { G.dev[i] = NULL; return -1; }
    G.dev_cap[i] = bytes;
    return 0;
}

static const char* why(int rc) {
    static const char* const t[] = { "ok", "no GPU", "below threshold", "arrays overlap", "bad arguments",
                                     "over memory budget", "GPU error", "GPU not started yet (too little work so far)",
                                     "kernel library not found" };
    return (rc >= 0 && rc <= 8) ? t[rc] : "?";
}

static int gemm_impl(int tc, int ta, int tb, long n, long m, long k, double alpha, const void* A, long lda,
                     const void* B, long ldb, double beta, void* C, long ldc) {
    size_t es = tc == 2 ? sizeof(double) : sizeof(float);
    if (tc != 1 && tc != 2) return GPUCC_RT_BAD_ARGS;
    if (n < 1 || m < 1 || k < 1 || n > INT_MAX || m > INT_MAX || k > INT_MAX) return GPUCC_RT_BAD_ARGS;
    if (lda > INT_MAX || ldb > INT_MAX || ldc > INT_MAX || !A || !B || !C) return GPUCC_RT_BAD_ARGS;
    /* A result of a single element could legally be the same object as a scalar the loop reads
     * (alpha, a bound); with two or more it cannot, and the caller relies on that. */
    if ((double)n * (double)m < 2.0) return GPUCC_RT_BAD_ARGS;
    /* rows and row length of each matrix as stored */
    long ar = ta ? k : n, ac = ta ? n : k, br = tb ? m : k, bc = tb ? k : m;
    if (lda < ac || ldb < bc || ldc < m) return GPUCC_RT_BAD_ARGS;
    if ((double)n * (double)m * (double)k < g_min_work) return GPUCC_RT_SMALL;
    double fa = ((double)(ar - 1) * (double)lda + (double)ac) * (double)es;
    double fb = ((double)(br - 1) * (double)ldb + (double)bc) * (double)es;
    double fc = ((double)(n - 1) * (double)ldc + (double)m) * (double)es;
    if (fa + fb + fc > g_max_bytes) return GPUCC_RT_TOO_BIG;
    size_t na = (size_t)fa, nb = (size_t)fb, nc = (size_t)fc;
    uintptr_t a0 = (uintptr_t)A, b0 = (uintptr_t)B, c0 = (uintptr_t)C;
    if ((c0 < a0 + na && a0 < c0 + nc) || (c0 < b0 + nb && b0 < c0 + nc)) return GPUCC_RT_OVERLAP;

    int rc = GPUCC_RT_GPU_ERROR;
    double t0 = now_ms(), t1 = 0, t2 = 0, t3 = 0;
    pthread_mutex_lock(&g_lock);
    int first = (G.state == 0);
    if (first && !g_warm) {
        /* Not worth starting the GPU for yet? Count the work and let the caller's loop do this one. */
        g_pending_work += (double)n * (double)m * (double)k;
        if (g_pending_work < g_min_first) { pthread_mutex_unlock(&g_lock); return GPUCC_RT_WARMUP; }
    }
    if (rt_init_blas_locked() != 1) { pthread_mutex_unlock(&g_lock); return GPUCC_RT_NO_GPU; }
    if (G.stage_cap < nc) {
        free(G.stage); G.stage = malloc(nc); G.stage_cap = G.stage ? nc : 0;
        if (!G.stage) goto out;
    }
    if (dev_reserve(0, na) || dev_reserve(1, nb) || dev_reserve(2, nc)) goto out;
    if (G.hipMemcpy(G.dev[0], A, na, HIP_H2D) != 0) goto out;
    if (G.hipMemcpy(G.dev[1], B, nb, HIP_H2D) != 0) goto out;
    /* beta == 0: the old values of C are not used (rocBLAS does not read them), so they stay here. */
    if (beta != 0.0 && G.hipMemcpy(G.dev[2], C, nc, HIP_H2D) != 0) goto out;
    t1 = now_ms();
    /* Row-major C = A'B' is column-major C^T = B'^T A'^T: a row-major matrix read column-major is
     * its transpose, so the operands swap and each keeps its own transpose flag. */
    int st;
    if (tc == 2) {
        st = G.dgemm(G.handle, tb ? ROCBLAS_T : ROCBLAS_N, ta ? ROCBLAS_T : ROCBLAS_N, (int)m, (int)n, (int)k, &alpha,
                     (const double*)G.dev[1], (int)ldb, (const double*)G.dev[0], (int)lda, &beta, (double*)G.dev[2], (int)ldc);
    } else {
        float fal = (float)alpha, fbe = (float)beta;
        st = G.sgemm(G.handle, tb ? ROCBLAS_T : ROCBLAS_N, ta ? ROCBLAS_T : ROCBLAS_N, (int)m, (int)n, (int)k, &fal,
                     (const float*)G.dev[1], (int)ldb, (const float*)G.dev[0], (int)lda, &fbe, (float*)G.dev[2], (int)ldc);
    }
    if (st != 0 || G.hipSync() != 0) goto out;
    t2 = now_ms();
    if (G.hipMemcpy(G.stage, G.dev[2], nc, HIP_D2H) != 0) goto out;
    /* Only now is C written, and only the elements the loop would have written: the bytes between
     * the rows of a C with a larger stride may belong to someone else (another thread's half of a
     * matrix, say) and are left alone. */
    if (ldc == m) memcpy(C, G.stage, nc);
    else for (long r = 0; r < n; r++) memcpy((char*)C + (size_t)r * ldc * es, (char*)G.stage + (size_t)r * ldc * es, (size_t)m * es);
    t3 = now_ms();
    rc = GPUCC_RT_OK;
out:
    pthread_mutex_unlock(&g_lock);
    if (g_verbose >= 2 && rc == GPUCC_RT_OK)
        fprintf(stderr, "gpucc-offload: gemm %s %ldx%ldx%ld%s: to GPU %.2f ms, multiply %.2f ms, back %.2f ms\n",
                tc == 2 ? "f64" : "f32", n, m, k, first ? " (first call, includes GPU start-up)" : "", t1 - t0, t2 - t1, t3 - t2);
    return rc;
}

int gpucc_rt_gemm(int tc, int ta, int tb, long n, long m, long k, double alpha, const void* A, long lda,
                  const void* B, long ldb, double beta, void* C, long ldc) {
    int rc = gemm_impl(tc, ta, tb, n, m, k, alpha, A, lda, B, ldb, beta, C, ldc);
    if (rc == 0) __atomic_add_fetch(&g_n_ok, 1, __ATOMIC_RELAXED); else __atomic_add_fetch(&g_n_refused, 1, __ATOMIC_RELAXED);
    if (g_verbose)
        fprintf(stderr, "gpucc-offload: gemm %s %ldx%ldx%ld: %s\n", tc == 2 ? "f64" : tc == 1 ? "f32" : "?", n, m, k,
                rc == 0 ? "ran on the GPU" : why(rc));
    return rc;
}

int gpucc_rt_gemm_f64(int ta, int tb, long n, long m, long k, double alpha, const double* A, long lda,
                      const double* B, long ldb, double beta, double* C, long ldc) {
    return gpucc_rt_gemm(2, ta, tb, n, m, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

int gpucc_rt_gemm_f32(int ta, int tb, long n, long m, long k, float alpha, const float* A, long lda,
                      const float* B, long ldb, float beta, float* C, long ldc) {
    return gpucc_rt_gemm(1, ta, tb, n, m, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

/* ---- model-written kernels (docs/llm-gpu-kernels.md) ---- */

/* The library holding one kernel: <GPUCC_OFFLOAD_KERNEL_DIR>/<file name> when that is set, else the
 * path the compiler wrote into the program. A library that cannot be loaded is not tried again. */
static fn_kernel_run klib_get(const char* path) {
    for (int i = 0; i < G.nklib; i++) if (strcmp(G.klib[i].path, path) == 0) return G.klib[i].run;
    if (G.nklib == K_MAX_LIBS) return NULL;
    char full[4096];
    const char* dir = getenv("GPUCC_OFFLOAD_KERNEL_DIR");
    const char* base = strrchr(path, '/');
    if (dir && *dir) snprintf(full, sizeof full, "%s/%s", dir, base ? base + 1 : path);
    else snprintf(full, sizeof full, "%s", path);
    fn_kernel_run run = NULL;
    void* h = dlopen(full, RTLD_NOW | RTLD_LOCAL);
    if (h) run = (fn_kernel_run)dlsym(h, "gpucc_kernel_run");
    if (!run && g_verbose) fprintf(stderr, "gpucc-offload: kernel library %s: %s\n", full, h ? "no gpucc_kernel_run in it" : dlerror());
    if (!(G.klib[G.nklib].path = strdup(path))) return NULL;
    G.klib[G.nklib++].run = run;
    return run;
}

/* dst[i] = now[i] wherever now[i] differs from was[i]: the bytes the kernel changed, and no others.
 * An 'inout' array comes back with elements the nest never writes (borders, the gaps between short
 * rows); storing those again would undo a store another thread made to them meanwhile. */
static void store_changed(unsigned char* dst, const unsigned char* now, const unsigned char* was, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t a, b;
        memcpy(&a, now + i, 8); memcpy(&b, was + i, 8);
        if (a == b) continue;
        for (size_t k = i; k < i + 8; k++) if (now[k] != was[k]) dst[k] = now[k];
    }
    for (; i < n; i++) if (now[i] != was[i]) dst[i] = now[i];
}

static int kernel_impl(const char* lib, double work, double min_work, int narr, void* const* ptr, const long* bytes,
                       const char* dir, const long* iv, const double* fv, double* tm) {
    if (!lib || narr < 1 || narr > K_MAX_ARR || !ptr || !bytes || !dir) return GPUCC_RT_BAD_ARGS;
    double total = 0, out_total = 0, both_total = 0;
    for (int i = 0; i < narr; i++) {
        char d = dir[i];
        if (d != 'i' && d != 'o' && d != 'b' && d != 't' && d != 'g') return GPUCC_RT_BAD_ARGS;
        if (bytes[i] < 1 || (d != 't' && !ptr[i])) return GPUCC_RT_BAD_ARGS;
        if (d != 'g') total += (double)bytes[i];
        if (d == 'o' || d == 'b') out_total += (double)bytes[i];
        if (d == 'b') both_total += (double)bytes[i];
    }
    if (!(work >= (g_kmin >= 0 ? g_kmin : min_work))) return GPUCC_RT_SMALL;
    if (total > g_max_bytes) return GPUCC_RT_TOO_BIG;
    /* What the kernel writes must not share a byte with anything else it is given, nor with the
     * objects named as guards ('g': scalars the nest reads that the compiler could not prove local). */
    for (int i = 0; i < narr; i++) {
        if (dir[i] != 'o' && dir[i] != 'b') continue;
        uintptr_t a = (uintptr_t)ptr[i], an = (uintptr_t)bytes[i];
        for (int j = 0; j < narr; j++) {
            if (j == i || dir[j] == 't') continue;
            uintptr_t b = (uintptr_t)ptr[j], bn = (uintptr_t)bytes[j];
            if (a < b + bn && b < a + an) return GPUCC_RT_OVERLAP;
        }
    }
    int rc = GPUCC_RT_GPU_ERROR;
    double t0 = now_ms();
    pthread_mutex_lock(&g_lock);
    int first = (G.state == 0);
    if (first && !g_warm) {
        g_pending_work += work;
        if (g_pending_work < g_min_first) { pthread_mutex_unlock(&g_lock); return GPUCC_RT_WARMUP; }
    }
    if (rt_init_locked() != 1) { pthread_mutex_unlock(&g_lock); return GPUCC_RT_NO_GPU; }
    fn_kernel_run run = klib_get(lib);
    if (!run) { pthread_mutex_unlock(&g_lock); return GPUCC_RT_NO_KERNEL; }
    /* Device memory: what this call must newly allocate has to leave the reserve free. An
     * over-committed device does not fail the allocation on every driver; it starts to evict. */
    double fresh = 0;
    for (int i = 0; i < narr; i++) if (dir[i] != 'g' && G.kdev_cap[i] < (size_t)bytes[i]) fresh += (double)bytes[i];
    if (fresh > 0) {
        size_t fr = 0, tot = 0;
        for (int i = 0; i < narr; i++)   /* buffers about to be replaced are given back first */
            if (dir[i] != 'g' && G.kdev[i] && G.kdev_cap[i] < (size_t)bytes[i]) { G.hipFree(G.kdev[i]); G.kdev[i] = NULL; G.kdev_cap[i] = 0; }
        if (G.hipMemGetInfo(&fr, &tot) != 0 || (double)fr < fresh + g_reserve_bytes) { rc = GPUCC_RT_TOO_BIG; goto out; }
    }
    if (G.kstage_cap < (size_t)out_total) {
        free(G.kstage); G.kstage = malloc((size_t)out_total); G.kstage_cap = G.kstage ? (size_t)out_total : 0;
        if (!G.kstage && out_total > 0) goto out;
    }
    if (!g_whole_copyback && G.ksnap_cap < (size_t)both_total) {
        free(G.ksnap); G.ksnap = malloc((size_t)both_total); G.ksnap_cap = G.ksnap ? (size_t)both_total : 0;
        if (!G.ksnap && both_total > 0) goto out;
    }
    void* dev[K_MAX_ARR];
    size_t snap_at = 0;
    for (int i = 0; i < narr; i++) {
        dev[i] = NULL;
        if (dir[i] == 'g') continue;
        if (G.kdev_cap[i] < (size_t)bytes[i]) {
            if (G.hipMalloc(&G.kdev[i], (size_t)bytes[i]) != 0 || !G.kdev[i]) { G.kdev[i] = NULL; goto out; }
            G.kdev_cap[i] = (size_t)bytes[i];
        }
        dev[i] = G.kdev[i];
        if (dir[i] == 'b' && !g_whole_copyback) {
            /* the device gets exactly the bytes that the result is later compared with */
            memcpy((char*)G.ksnap + snap_at, ptr[i], (size_t)bytes[i]);
            if (G.hipMemcpy(dev[i], (char*)G.ksnap + snap_at, (size_t)bytes[i], HIP_H2D) != 0) goto out;
            snap_at += (size_t)bytes[i];
        }
        else if (dir[i] == 'i' || dir[i] == 'b') { if (G.hipMemcpy(dev[i], ptr[i], (size_t)bytes[i], HIP_H2D) != 0) goto out; }
        else if (g_poison) {
            void* p = malloc((size_t)bytes[i]);
            if (!p) goto out;
            memset(p, 0xA5, (size_t)bytes[i]);
            int st = G.hipMemcpy(dev[i], p, (size_t)bytes[i], HIP_H2D);
            free(p);
            if (st != 0) goto out;
        }
    }
    tm[0] = now_ms() - t0;
    if (run(dev, iv, fv) != 0 || G.hipSync() != 0) goto out;
    tm[1] = now_ms() - t0 - tm[0];
    /* Everything comes back to a staging buffer first; the program's arrays are written only when
     * every copy has succeeded. */
    size_t at = 0;
    for (int i = 0; i < narr; i++) {
        if (dir[i] != 'o' && dir[i] != 'b') continue;
        if (G.hipMemcpy((char*)G.kstage + at, dev[i], (size_t)bytes[i], HIP_D2H) != 0) goto out;
        at += (size_t)bytes[i];
    }
    at = 0; snap_at = 0;
    for (int i = 0; i < narr; i++) {
        if (dir[i] != 'o' && dir[i] != 'b') continue;
        if (dir[i] == 'b' && !g_whole_copyback) {
            store_changed((unsigned char*)ptr[i], (unsigned char*)G.kstage + at, (unsigned char*)G.ksnap + snap_at, (size_t)bytes[i]);
            snap_at += (size_t)bytes[i];
        } else memcpy(ptr[i], (char*)G.kstage + at, (size_t)bytes[i]);
        at += (size_t)bytes[i];
    }
    tm[2] = now_ms() - t0 - tm[0] - tm[1];
    tm[3] = first;
    rc = GPUCC_RT_OK;
out:
    pthread_mutex_unlock(&g_lock);
    return rc;
}

int gpucc_rt_kernel(const char* lib, double work, double min_work, int narr, void* const* ptr, const long* bytes,
                    const char* dir, const long* iv, const double* fv) {
    double tm[4] = { 0, 0, 0, 0 };
    int rc = kernel_impl(lib, work, min_work, narr, ptr, bytes, dir, iv, fv, tm);
    if (rc == 0) __atomic_add_fetch(&g_n_ok, 1, __ATOMIC_RELAXED); else __atomic_add_fetch(&g_n_refused, 1, __ATOMIC_RELAXED);
    if (g_verbose) {
        const char* base = lib ? strrchr(lib, '/') : NULL;
        fprintf(stderr, "gpucc-offload: kernel %s work %.0f: %s\n", lib ? (base ? base + 1 : lib) : "?", work,
                rc == 0 ? "ran on the GPU" : why(rc));
        if (g_verbose >= 2 && rc == 0)
            fprintf(stderr, "gpucc-offload: kernel timing%s: to GPU %.3f ms, compute %.3f ms, back %.3f ms\n",
                    tm[3] != 0 ? " (first call, includes GPU start-up)" : "", tm[0], tm[1], tm[2]);
    }
    return rc;
}

void gpucc_rt_stats(unsigned long* offloaded, unsigned long* refused) {
    if (offloaded) *offloaded = __atomic_load_n(&g_n_ok, __ATOMIC_RELAXED);
    if (refused) *refused = __atomic_load_n(&g_n_refused, __ATOMIC_RELAXED);
}
