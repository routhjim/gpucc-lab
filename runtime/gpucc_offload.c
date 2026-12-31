/* Run-time library for gpucc -fgpu-offload. See gpucc_offload.h for the interface and
 * docs/gpu-offload.md for the design.
 *
 * The GPU libraries (HIP and rocBLAS) are loaded with dlopen on first use, so a program linked with
 * this library starts and runs on a machine that has neither: every call then returns
 * GPUCC_RT_NO_GPU and the program's own loops do the work.
 *
 * Environment:
 *   GPUCC_OFFLOAD=0            never use the GPU
 *   GPUCC_OFFLOAD_MIN=<count>  send every multiply of at least this many steps (n*m*k) to the GPU,
 *                              instead of asking the cost model below
 *   GPUCC_OFFLOAD_MIN_FIRST=<count>  with GPUCC_OFFLOAD_MIN: start the GPU only when the multiplies
 *                              that qualified so far add up to this many steps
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
 *   GPUCC_OFFLOAD_CHUNK=<count>  testing: steps of a matrix multiply per kernel launch (default 2^34)
 *   GPUCC_OFFLOAD_POISON=1     testing: buffers that are not copied to the device are filled with a
 *                              pattern first, so that a kernel that reads them gives wrong results
 */
#define _GNU_SOURCE
#include "gpucc_offload.h"
#include "gpucc_offload_mm.h"
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>
#include <xmmintrin.h>
#if __has_include(<sys/single_threaded.h>)
#include <sys/single_threaded.h>
#define SINGLE_THREADED __libc_single_threaded
#else
#define SINGLE_THREADED 0
#endif

/* ---- is the GPU worth it? ----
 * Times in ns, measured on an RX 7900 XTX and one core of a Ryzen 9 8945HX (docs/gpu-offload.md).
 * The program's own loop is taken at its best (vectorised, data in cache), so the estimate errs
 * towards the CPU. Index: element type 1 float, 2 double, 3 32-bit integer, 4 64-bit integer. */
static const double CPU_NS_STEP[5] = { 0, 0.047, 0.10, 0.054, 1.5 };
static const double GPU_NS_STEP[5] = { 0, 0.001, 0.004, 0.001, 0.002 };
static const double GPU_NS_BYTE = 0.12, GPU_NS_CALL = 250e3, GPU_NS_START = 110e6, GPU_NS_LAUNCH = 6e3, GPU_NS_SYNC = 40e3;
#ifndef GPUCC_OFFLOAD_DEFAULT_MIN_FIRST
#define GPUCC_OFFLOAD_DEFAULT_MIN_FIRST 1e8     /* the kernels of -fgpu-kernels, in their own unit of work */
#endif
#ifndef GPUCC_ROCM_LIBDIR
#define GPUCC_ROCM_LIBDIR ""
#endif

static long cube_root_floor(double v) {
    long r = 1;
    while ((double)(r + 1) * (double)(r + 1) * (double)(r + 1) <= v) r++;
    return r;
}

static double g_min_work = -1;   /* GPUCC_OFFLOAD_MIN; negative: the cost model decides */
static double g_missed_ns;        /* what the GPU would have saved so far, had it been running */
static int g_nan_seen;
static double g_chunk = 17179869184.0;   /* steps of one launch, GPUCC_OFFLOAD_CHUNK */
static double g_min_first = GPUCC_OFFLOAD_DEFAULT_MIN_FIRST, g_pending_work;
long gpucc_rt_gemm_min_dim = 128; /* reset by rt_config */
int (*gpucc_rt_mm_p)(int, int, int, int, long, long, long, double, long, const void*, long, const void*, long, double, long, void*, long) = gpucc_rt_mm;
static double g_max_bytes = 4096.0 * 1048576.0;
static int g_verbose, g_disabled, g_warm;
static void* rt_warm_thread(void* arg);
static unsigned long g_n_ok, g_n_refused;

static double g_reserve_bytes = 2048.0 * 1048576.0, g_kmin = -1;
static int g_poison, g_min_cpus = 1, g_whole_copyback;
int (*gpucc_rt_region_p)(const void*, long, void* const*, const long*, const double*, long*, double*, long (*)(long, void* const*, long*, double*, long, const long*)) = gpucc_rt_region;
double gpucc_rt_region_min = 5e6; /* operations below which a time loop is not worth a call; reset by rt_config */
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
    /* (assigned here as well: a program linked with the shared library uses its own copies of these two) */
    gpucc_rt_gemm_min_dim = g_disabled ? LONG_MAX : g_min_work >= 0 ? cube_root_floor(g_min_work) : 128;
    gpucc_rt_mm_p = gpucc_rt_mm;
    gpucc_rt_region_p = gpucc_rt_region;
    gpucc_rt_region_min = g_disabled ? 1e300 : g_min_work >= 0 ? g_min_work : 5e6;
    if ((s = getenv("GPUCC_OFFLOAD_KMIN")) && *s) { g_kmin = atof(s); gpucc_rt_kernel_force = 1; }
    if ((s = getenv("GPUCC_OFFLOAD_RESERVE_MB")) && *s) g_reserve_bytes = atof(s) * 1048576.0;
    if ((s = getenv("GPUCC_OFFLOAD_CHUNK")) && *s) g_chunk = atof(s);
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
typedef int (*fn_hipModuleLoadData)(void**, const void*);
typedef int (*fn_hipModuleGetFunction)(void**, void*, const char*);
typedef int (*fn_hipModuleLaunchKernel)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**);
enum { HIP_H2D = 1, HIP_D2H = 2, ROCBLAS_N = 111, ROCBLAS_T = 112 };

typedef int (*fn_kernel_run)(void** buf, const long* iv, const double* fv);
enum { K_MAX_ARR = 16, K_MAX_LIBS = 64 };
static struct {
    int state; /* HIP: 0 not tried, 1 ready, -1 failed */
    int mm;    /* the kernels of gpucc_offload_kernels.hip: 0 not tried, 1 ready, -1 failed */
    fn_hipModuleLaunchKernel launch;
    void* mmfn[5][2];
    int blas;  /* rocBLAS, once HIP is ready: 0 not tried, 1 ready, -1 failed */
    fn_hipMalloc hipMalloc; fn_hipFree hipFree; fn_hipMemcpy hipMemcpy; fn_hipDeviceSynchronize hipSync;
    fn_hipMemGetInfo hipMemGetInfo;
    fn_dgemm dgemm; fn_sgemm sgemm;
    void* handle;
    void* kdev[K_MAX_ARR]; size_t kdev_cap[K_MAX_ARR]; /* device buffers of gpucc_rt_kernel, by argument position */
    void* kstage; size_t kstage_cap;
    void* ksnap; size_t ksnap_cap;   /* what was sent to the device of the 'b' arrays */
    struct { char* path; fn_kernel_run run; } klib[K_MAX_LIBS]; int nklib; /* run == NULL: could not be loaded */
    void* dev[5]; size_t dev_cap[5]; /* device buffers for A, B, C, sums, the NaN flag; small ones are kept between calls */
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

__attribute__((weak)) /* a program that defines its own keeps it */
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

/* Free memory of the emptiest AMD card according to the kernel driver; -1 when it does not say.
 * Asked before HIP is started, which itself needs a few hundred MB. */
static double sysfs_free_vram(void) {
    double best = -1;
    for (int c = 0; c < 16; c++) {
        double v[2]; int ok = 1;
        for (int q = 0; q < 2 && ok; q++) {
            char path[96];
            snprintf(path, sizeof path, "/sys/class/drm/card%d/device/mem_info_vram_%s", c, q ? "used" : "total");
            FILE* f = fopen(path, "re");
            ok = f && fscanf(f, "%lf", &v[q]) == 1;
            if (f) fclose(f);
        }
        if (ok && v[0] - v[1] > best) best = v[0] - v[1];
    }
    return best;
}
/* MemAvailable in bytes, -1 when unknown. */
static double host_available(void) {
    char line[128]; double kb = -1;
    FILE* f = fopen("/proc/meminfo", "re");
    if (!f) return -1;
    while (fgets(line, sizeof line, f)) if (sscanf(line, "MemAvailable: %lf", &kb) == 1) break;
    fclose(f);
    return kb < 0 ? -1 : kb * 1024.0;
}
/* Things that make starting a GPU runtime inside somebody else's process a bad idea. */
static const char* start_obstacle(void) {
    struct rlimit rl;
    if (access("/dev/kfd", R_OK | W_OK) != 0) return "no usable /dev/kfd";
    if (getrlimit(RLIMIT_AS, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY) return "address space is limited";
    if (prctl(PR_GET_SECCOMP, 0, 0, 0, 0) > 0) return "the process is sandboxed";
    return NULL;
}
static int rt_start_locked(void);
/* The runtime's threads must not take the program's signals, its files must not reach programs the
 * program starts, and a GPU error should come back as an error, not as abort() (that switch is an
 * environment variable: set only while no other thread can be reading the environment). */
static int rt_init_locked(void) {
    if (G.state) return G.state;
    if (g_disabled) return G.state = -1;
    const char* no = start_obstacle();
    if (no) {
        if (g_verbose) fprintf(stderr, "gpucc-offload: GPU not started: %s\n", no);
        return G.state = -1;
    }
    sigset_t all, old;
    sigfillset(&all);
    int masked = pthread_sigmask(SIG_SETMASK, &all, &old) == 0;
    const int single = SINGLE_THREADED;
    char** before = NULL;                    /* the program's environment: ROCm libraries add variables of their own */
    size_t nenv = 0;
    if (single) {
        while (environ && environ[nenv]) nenv++;
        before = malloc((nenv + 1) * sizeof *before);
        if (before) memcpy(before, environ, nenv * sizeof *before);
        if (before && !getenv("HIP_SKIP_ABORT_ON_GPU_ERROR")) setenv("HIP_SKIP_ABORT_ON_GPU_ERROR", "1", 1);
    }
    unsigned char had[128] = { 0 };
    for (int fd = 0; fd < 1024; fd++) if (fcntl(fd, F_GETFD) != -1) had[fd >> 3] |= (unsigned char)(1 << (fd & 7));
    int r = rt_start_locked();
    if (single) {                            /* with more threads a new file or variable may be the program's own */
        for (int fd = 0; fd < 1024; fd++)
            if (!(had[fd >> 3] & (1 << (fd & 7)))) { int fl = fcntl(fd, F_GETFD); if (fl != -1) fcntl(fd, F_SETFD, fl | FD_CLOEXEC); }
        for (size_t i = 0; before && environ && environ[i];) {
            size_t j = 0, len = strcspn(environ[i], "=");
            while (j < nenv && strncmp(before[j], environ[i], len + 1) != 0) j++;
            char name[256];
            if (j < nenv || len >= sizeof name) { i++; continue; }
            memcpy(name, environ[i], len); name[len] = 0;
            unsetenv(name);
        }
        free(before);
    }
    if (masked) pthread_sigmask(SIG_SETMASK, &old, NULL);
    return r;
}

static int rt_start_locked(void) {
    G.state = -1;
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

/* The library's own kernels on top of a started HIP. The code object is empty when the library was
 * built without a ROCm compiler, and is refused by HIP on an architecture it was not built for. */
extern const char gpucc_mm_co[], gpucc_mm_co_end[];
static int rt_init_mm_locked(void) {
    if (rt_init_locked() != 1) return -1;
    if (G.mm) return G.mm;
    G.mm = -1;
    void* hip = open_gpu_lib("libamdhip64.so", "libamdhip64.so.7");
    void* mod = NULL;
    if (!hip || gpucc_mm_co_end - gpucc_mm_co < 64) return -1;
    fn_hipModuleLoadData load = (fn_hipModuleLoadData)dlsym(hip, "hipModuleLoadData");
    fn_hipModuleGetFunction get = (fn_hipModuleGetFunction)dlsym(hip, "hipModuleGetFunction");
    G.launch = (fn_hipModuleLaunchKernel)dlsym(hip, "hipModuleLaunchKernel");
    if (!load || !get || !G.launch || load(&mod, gpucc_mm_co) != 0) {
        if (g_verbose) fprintf(stderr, "gpucc-offload: the kernels do not load on this device\n");
        return -1;
    }
    static const char* const ty[5] = { 0, "f32", "f64", "i32", "i64" };
    for (int t = 1; t <= 4; t++) for (int q = 0; q < 2; q++) {
        char nm[32];
        snprintf(nm, sizeof nm, "gpucc_mm_%s_%d", ty[t], q);
        if (get(&G.mmfn[t][q], mod, nm) != 0) return -1;
    }
    return G.mm = 1;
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
    rt_init_mm_locked();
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
                                     "kernel library not found", "result has a NaN", "floating-point mode is not the default", "GPU in use by another thread",
                                     "not enough free memory", "an access outside the arrays, or a value the processors treat differently" };
    return (rc >= 0 && rc <= 13) ? t[rc] : "?";
}

/* Rounding to nearest, no flushing of denormals, every exception masked: what the kernels compute with. */
static int fp_mode_is_default(void) { return (_mm_getcsr() & 0xffc0u) == 0x1f80u; }

static double steps_of(long n, long m, long k) { return (double)n * (double)m * (double)k; }

/* Decide with the lock held. A GPU that is not running yet is started once the savings that were
 * missed for want of it, this call's included, exceed what the start costs: whatever comes next,
 * the program has then lost at most about one start-up time against always deciding right. */
static int worth_it_locked(int tc, double steps, double bytes) {
    if (g_min_work >= 0) {                      /* thresholds given by hand */
        if (steps < g_min_work) return GPUCC_RT_SMALL;
        if (G.state == 0 && !g_warm) { g_pending_work += steps; if (g_pending_work < g_min_first) return GPUCC_RT_WARMUP; }
        return GPUCC_RT_OK;
    }
    double gain = steps * (CPU_NS_STEP[tc] - GPU_NS_STEP[tc]) - bytes * GPU_NS_BYTE - GPU_NS_CALL;
    if (gain <= 0) return GPUCC_RT_SMALL;
    if (G.state == 0 && !g_warm) { g_missed_ns += gain; if (g_missed_ns < GPU_NS_START) return GPUCC_RT_WARMUP; }
    return GPUCC_RT_OK;
}

static int run_mm_kernels(int tc, int ta, int tb, int mode, long n, long m, long k, double fs, long is, long lda, long ldb,
                          double fb, long ib, long ldc) {
    int acc = (mode & GPUCC_MM_ACC) && !(mode & GPUCC_MM_CLEAR);
    struct gpucc_mm_args a;
    memset(&a, 0, sizeof a);
    a.A = G.dev[0]; a.B = G.dev[1]; a.C0 = G.dev[2]; a.W = acc ? G.dev[3] : G.dev[2]; a.nan = (unsigned*)G.dev[4];
    a.n = n; a.m = m; a.k = k; a.lda = lda; a.ldb = ldb; a.ldc = ldc;
    a.fs = fs; a.fb = fb; a.is = is; a.ib = ib; a.ta = ta; a.tb = tb; a.mode = mode;
    unsigned zero = 0;
    if (G.hipMemcpy(G.dev[4], &zero, sizeof zero, HIP_H2D) != 0) return -1;
    /* One launch does at most 2^34 steps (some 60 ms in double): the card may also be drawing the
     * desktop, and the driver resets a GPU whose queue does not answer for long. */
    double chunk = g_chunk / ((double)n * (double)m);
    long step = chunk >= (double)k ? k : chunk < 32 ? 32 : (long)chunk / 32 * 32;
    int post = ((mode & GPUCC_MM_FORM) >> GPUCC_MM_FORM_SHIFT) == GPUCC_MM_POST;
    for (long z = 0; z < k; z += step) {
        a.k0 = z; a.k1 = k - z < step ? k : z + step;
        void* params[1] = { &a };
        if (G.launch(G.mmfn[tc][post], (unsigned)((m + 31) / 32), (unsigned)((n + 31) / 32), 1, 256, 1, 1, 0, NULL, params, NULL) != 0) return -1;
    }
    return G.hipSync();
}

static int mm_impl(int tc, int ta, int tb, int mode, long n, long m, long k, double fs, long is, const void* A, long lda,
                   const void* B, long ldb, double fb, long ib, void* C, long ldc) {
    if (tc < 1 || tc > 4) return GPUCC_RT_BAD_ARGS;
    const int is_fp = tc <= 2, clear = mode & GPUCC_MM_CLEAR;
    const int blas = is_fp && (mode & GPUCC_MM_RELAXED);
    const int acc = !blas && (mode & GPUCC_MM_ACC) && !clear;
    if (!blas && (mode & GPUCC_MM_ANYFORM)) return GPUCC_RT_BAD_ARGS;
    size_t es = (tc == 2 || tc == 4) ? 8 : 4;
    if (n < 1 || m < 1 || k < 1 || n > INT_MAX || m > INT_MAX || k > INT_MAX) return GPUCC_RT_BAD_ARGS;
    if (lda > INT_MAX || ldb > INT_MAX || ldc > INT_MAX || !A || !B || !C) return GPUCC_RT_BAD_ARGS;
    /* A result of a single element could legally be the same object as a scalar the loop reads
     * (alpha, a bound); with two or more it cannot, and the caller relies on that. */
    if ((double)n * (double)m < 2.0) return GPUCC_RT_BAD_ARGS;
    /* rows and row length of each matrix as stored */
    long ar = ta ? k : n, ac = ta ? n : k, br = tb ? m : k, bc = tb ? k : m;
    if (lda < ac || ldb < bc || ldc < m) return GPUCC_RT_BAD_ARGS;
    double fa = ((double)(ar - 1) * (double)lda + (double)ac) * (double)es;
    double fbb = ((double)(br - 1) * (double)ldb + (double)bc) * (double)es;
    double fc = ((double)(n - 1) * (double)ldc + (double)m) * (double)es;
    double steps = steps_of(n, m, k), bytes = fa + fbb + (clear ? 1 : 2) * fc;
    if (steps < g_min_work || (g_min_work < 0 && steps * CPU_NS_STEP[tc] <= GPU_NS_CALL)) return GPUCC_RT_SMALL;
    if (fa + fbb + fc > g_max_bytes) return GPUCC_RT_TOO_BIG;
    size_t na = (size_t)fa, nb = (size_t)fbb, nc = (size_t)fc;
    uintptr_t a0 = (uintptr_t)A, b0 = (uintptr_t)B, c0 = (uintptr_t)C;
    if ((c0 < a0 + na && a0 < c0 + nc) || (c0 < b0 + nb && b0 < c0 + nc)) return GPUCC_RT_OVERLAP;
    if (is_fp && !fp_mode_is_default()) return GPUCC_RT_FPMODE;

    int rc = GPUCC_RT_GPU_ERROR;
    double t0 = now_ms(), t1 = 0, t2 = 0, t3 = 0;
    /* Another thread is starting or using the GPU: this one is better off with its own loop. */
    if (pthread_mutex_trylock(&g_lock) != 0) return GPUCC_RT_BUSY;
    int first = (G.state == 0);
    if (G.state < 0) { rc = GPUCC_RT_NO_GPU; goto out; }
    if (g_nan_seen >= 2) { rc = GPUCC_RT_NAN; goto out; }     /* a program full of NaNs: stop trying */
    if ((rc = worth_it_locked(tc, steps, bytes)) != GPUCC_RT_OK) goto out;
    rc = GPUCC_RT_GPU_ERROR;
    size_t want[5] = { na, nb, nc, acc ? nc : 0, 64 };
    double fresh = 0;
    for (int i = 0; i < 5; i++) if (G.dev_cap[i] < want[i]) fresh += (double)want[i];
    /* Memory first, on both sides: the device must keep its reserve (an over-committed one does not
     * fail the allocation, it evicts into system memory), and so must the host. */
    if (first) {
        double fr = sysfs_free_vram();
        if (fr >= 0 && fr < fresh + g_reserve_bytes + 512e6) { rc = GPUCC_RT_NO_MEM; goto out; }
    }
    if (G.stage_cap < nc) {
        double av = host_available();
        if (av >= 0 && av < fc + 2e9) { rc = GPUCC_RT_NO_MEM; goto out; }
    }
    if ((blas ? rt_init_blas_locked() : rt_init_mm_locked()) != 1) { rc = GPUCC_RT_NO_GPU; goto out; }
    if (fresh > 0) {
        size_t fr = 0, tot = 0;
        for (int i = 0; i < 5; i++)
            if (G.dev[i] && G.dev_cap[i] < want[i]) { G.hipFree(G.dev[i]); G.dev[i] = NULL; G.dev_cap[i] = 0; }
        if (G.hipMemGetInfo(&fr, &tot) != 0 || (double)fr < fresh + g_reserve_bytes) { rc = GPUCC_RT_NO_MEM; goto out; }
    }
    if (G.stage_cap < nc) {
        free(G.stage); G.stage = malloc(nc); G.stage_cap = G.stage ? nc : 0;
        if (!G.stage) goto out;
    }
    for (int i = 0; i < 5; i++) if (dev_reserve(i, want[i])) goto out;
    if (G.hipMemcpy(G.dev[0], A, na, HIP_H2D) != 0) goto out;
    if (G.hipMemcpy(G.dev[1], B, nb, HIP_H2D) != 0) goto out;
    if (!clear && G.hipMemcpy(G.dev[2], C, nc, HIP_H2D) != 0) goto out;
    t1 = now_ms();
    if (!blas) {
        unsigned nan = 0;
        if (run_mm_kernels(tc, ta, tb, mode, n, m, k, fs, is, lda, ldb, fb, ib, ldc) != 0) goto out;
        if (is_fp) {
            if (G.hipMemcpy(&nan, G.dev[4], sizeof nan, HIP_D2H) != 0) goto out;
            if (nan) { g_nan_seen++; rc = GPUCC_RT_NAN; goto out; }
        }
    } else {
        /* Row-major C = A'B' is column-major C^T = B'^T A'^T: a row-major matrix read column-major is
         * its transpose, so the operands swap and each keeps its own transpose flag. */
        int st;
        double beta = clear ? 0.0 : (mode & GPUCC_MM_SCALE) ? fb : 1.0;
        if (tc == 2) {
            st = G.dgemm(G.handle, tb ? ROCBLAS_T : ROCBLAS_N, ta ? ROCBLAS_T : ROCBLAS_N, (int)m, (int)n, (int)k, &fs,
                         (const double*)G.dev[1], (int)ldb, (const double*)G.dev[0], (int)lda, &beta, (double*)G.dev[2], (int)ldc);
        } else {
            float fal = (float)fs, fbe = (float)beta;
            st = G.sgemm(G.handle, tb ? ROCBLAS_T : ROCBLAS_N, ta ? ROCBLAS_T : ROCBLAS_N, (int)m, (int)n, (int)k, &fal,
                         (const float*)G.dev[1], (int)ldb, (const float*)G.dev[0], (int)lda, &fbe, (float*)G.dev[2], (int)ldc);
        }
        if (st != 0 || G.hipSync() != 0) goto out;
    }
    t2 = now_ms();
    if (G.hipMemcpy(G.stage, G.dev[acc ? 3 : 2], nc, HIP_D2H) != 0) goto out;
    /* Only now is C written, and only the elements the loop would have written: the bytes between
     * the rows of a C with a larger stride may belong to someone else (another thread's half of a
     * matrix, say) and are left alone. */
    if (ldc == m) memcpy(C, G.stage, nc);
    else for (long r = 0; r < n; r++) memcpy((char*)C + (size_t)r * ldc * es, (char*)G.stage + (size_t)r * ldc * es, (size_t)m * es);
    t3 = now_ms();
    rc = GPUCC_RT_OK;
out:
    if (rc == GPUCC_RT_GPU_ERROR) G.state = -1;              /* a GPU that failed once is not asked again */
    /* Nothing large is held between calls: other programs need the memory too. */
    for (int i = 0; i < 5; i++) if (G.dev[i] && G.dev_cap[i] > ((size_t)256 << 20)) { G.hipFree(G.dev[i]); G.dev[i] = NULL; G.dev_cap[i] = 0; }
    if (G.stage_cap > ((size_t)256 << 20)) { free(G.stage); G.stage = NULL; G.stage_cap = 0; }
    pthread_mutex_unlock(&g_lock);
    if (g_verbose >= 2 && rc == GPUCC_RT_OK)
        fprintf(stderr, "gpucc-offload: mm %ldx%ldx%ld%s: to GPU %.2f ms, multiply %.2f ms, back %.2f ms\n",
                n, m, k, first ? " (first call, includes GPU start-up)" : "", t1 - t0, t2 - t1, t3 - t2);
    return rc;
}

int gpucc_rt_mm(int tc, int ta, int tb, int mode, long n, long m, long k, double fs, long is, const void* A, long lda,
                const void* B, long ldb, double fb, long ib, void* C, long ldc) {
    static const char* const ty[5] = { "?", "f32", "f64", "i32", "i64" };
    int e = errno;
    int rc = mm_impl(tc, ta, tb, mode, n, m, k, fs, is, A, lda, B, ldb, fb, ib, C, ldc);
    if (rc == 0) __atomic_add_fetch(&g_n_ok, 1, __ATOMIC_RELAXED); else __atomic_add_fetch(&g_n_refused, 1, __ATOMIC_RELAXED);
    if (g_verbose)
        fprintf(stderr, "gpucc-offload: gemm %s %ldx%ldx%ld: %s\n", tc >= 1 && tc <= 4 ? ty[tc] : "?", n, m, k,
                rc == 0 ? "ran on the GPU" : why(rc));
    errno = e;
    return rc;
}

int gpucc_rt_gemm(int tc, int ta, int tb, long n, long m, long k, double alpha, const void* A, long lda,
                  const void* B, long ldb, double beta, void* C, long ldc) {
    int mode = GPUCC_MM_RELAXED | (beta == 0.0 ? GPUCC_MM_CLEAR : GPUCC_MM_SCALE);
    if (tc != 1 && tc != 2) return GPUCC_RT_BAD_ARGS;
    return gpucc_rt_mm(tc, ta, tb, mode, n, m, k, alpha, 0, A, lda, B, ldb, beta, 0, C, ldc);
}

int gpucc_rt_gemm_f64(int ta, int tb, long n, long m, long k, double alpha, const double* A, long lda,
                      const double* B, long ldb, double beta, double* C, long ldc) {
    return gpucc_rt_gemm(2, ta, tb, n, m, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

int gpucc_rt_gemm_f32(int ta, int tb, long n, long m, long k, float alpha, const float* A, long lda,
                      const float* B, long ldb, float beta, float* C, long ldc) {
    return gpucc_rt_gemm(1, ta, tb, n, m, k, alpha, A, lda, B, ldb, beta, C, ldc);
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

/* ---- time loops over generated kernels (src/gpu_nest_rewrite.hpp) ---- */
enum { R_ARR = 12, R_KERN = 12, R_IV = 40, R_FV = 24, R_HEAD = 13, R_KER = 11, R_ITEM = 3, R_BOX = 10 };
struct region_args { void* buf[R_ARR]; long off[R_ARR], len[R_ARR], iv[R_IV]; double fv[R_FV]; long t, lo[3], n[3]; unsigned* flag; long* cell; };
typedef long (*region_host)(long op, void* const* arrays, long* iv, double* fv, long t, const long* cells);
static struct { const void* code; int id; void* fn[R_KERN]; } g_region[64];
static int g_nregion;

/* The kernels of one time loop; loaded once per program. */
static void** region_kernels(const void* code, int id, int nkern) {
    static struct { const void* code; void* mod; } mods[64];
    static int nmod;
    for (int i = 0; i < g_nregion; i++) if (g_region[i].code == code && g_region[i].id == id) return g_region[i].fn[0] ? g_region[i].fn : NULL;
    void* hip = open_gpu_lib("libamdhip64.so", "libamdhip64.so.7");
    if (!hip || g_nregion == 64) return NULL;
    /* what fails now is not tried again: the entry stays, with a null function */
    g_region[g_nregion].code = code; g_region[g_nregion].id = id;
    void** fn = g_region[g_nregion++].fn;
    fn_hipModuleLoadData load = (fn_hipModuleLoadData)dlsym(hip, "hipModuleLoadData");
    fn_hipModuleGetFunction get = (fn_hipModuleGetFunction)dlsym(hip, "hipModuleGetFunction");
    G.launch = (fn_hipModuleLaunchKernel)dlsym(hip, "hipModuleLaunchKernel");
    if (!load || !get || !G.launch) return NULL;
    int m = 0;
    while (m < nmod && mods[m].code != code) m++;
    if (m == nmod) {
        if (nmod == 64 || load(&mods[m].mod, code) != 0) return NULL;
        mods[m].code = code; nmod++;
    }
    for (int k = 0; k < nkern; k++) {
        char nm[48];
        snprintf(nm, sizeof nm, "gk%d_%d", id, k);
        if (get(&fn[k], mods[m].mod, nm) != 0) { fn[0] = NULL; return NULL; }
    }
    return fn;
}

/* P: address of element 0 of every array.
 * D: narr, nkern, nbox, niv, nfv, first step, number of steps (-1: not known), nitem, id, the two arrays
 *    that change places (or -1, -1), the host operation that evaluates the loop's condition (or -1),
 *    whether that comes before a step; then
 *    per array: first byte used, relative to P, and bytes used;
 *    per kernel: dimensions, start and count for each of three, and up to four results (1 sum, 2 largest, 3 smallest);
 *    per item of a step: 0 a kernel, 1 a host operation, 2 the swap, 3 a host operation that takes the
 *    results of the kernel before it; its number; the arrays a host operation reads (bits);
 *    per box of stored elements: array, first byte, bytes of a run, count and distance for each of three
 *    outer dimensions, and whether only some of its elements may be stored.
 * F: ns of one step on the CPU, of its kernels, and of its host operations.
 * V, W: the scalars, integers and floating point; what the loop leaves in them comes back in place, and
 *    the number of steps behind the last integer. */
static int region_impl(const void* code, long len, void* const* P, const long* D, const double* F, long* V, double* W, region_host host, double* tm, long* done) {
    const int na = (int)D[0], nk = (int)D[1], nb = (int)D[2], ni = (int)D[3], nf = (int)D[4], nit = (int)D[7], id = (int)D[8], sa = (int)D[9], sb = (int)D[10], cop = (int)D[11], before = (int)D[12];
    const long t0 = D[5], steps = D[6];
    const long *arr = D + R_HEAD, *ker = arr + 2 * na, *item = ker + R_KER * nk, *box = item + R_ITEM * nit;
    if (len < 64 || na < 1 || na > R_ARR || nk < 1 || nk > R_KERN || ni > R_IV || nf > R_FV || steps == 0 || (steps < 0 && cop < 0)) return GPUCC_RT_BAD_ARGS;
    const double guess = steps > 0 ? (double)steps : 50;      /* a loop that runs until it converges */
    char written[R_ARR] = { 0 }, some[R_ARR] = { 0 }, role[R_ARR][R_ARR] = { { 0 } };
    double total = 0, hostbytes = 0; int syncs = 0;
    for (int i = 0; i < nb; i++) { const int x = (int)box[i * R_BOX]; written[x] = 1; if (box[i * R_BOX + 9]) some[x] = 1; }
    if (sa >= 0) { written[sa] = written[sb] = written[sa] | written[sb]; some[sa] = some[sb] = some[sa] | some[sb]; }
    for (int i = 0; i < na; i++) {
        if (arr[2 * i + 1] < 1) return GPUCC_RT_BAD_ARGS;
        /* (one element could legally be the same object as a scalar the loop reads) */
        if (written[i] && arr[2 * i + 1] < 16) return GPUCC_RT_BAD_ARGS;
        total += (double)arr[2 * i + 1] + 4096;
    }
    for (int i = 0; i < nit; i++) {
        const long* q = item + i * R_ITEM;
        if (q[0] == 3) syncs++;
        if (q[0] == 1 && q[2]) { syncs++; for (int a = 0; a < na; a++) if (q[2] >> a & 1) hostbytes += (double)arr[2 * a + 1]; }
    }
    for (int k = 0; k < nk; k++) for (int d = 0; d < 3; d++) if (ker[R_KER * k + 2 + 2 * d] < 1 || ker[R_KER * k + 2 + 2 * d] > INT_MAX) return GPUCC_RT_BAD_ARGS;
    if (total > g_max_bytes) return GPUCC_RT_TOO_BIG;
    for (int i = 0; i < na; i++) if (written[i]) for (int j = 0; j < na; j++) {
        const uintptr_t a = (uintptr_t)P[i] + (uintptr_t)arr[2 * i], b = (uintptr_t)P[j] + (uintptr_t)arr[2 * j];
        if (i != j && a < b + (uintptr_t)arr[2 * j + 1] && b < a + (uintptr_t)arr[2 * i + 1]) return GPUCC_RT_OVERLAP;
    }
    if (!fp_mode_is_default()) return GPUCC_RT_FPMODE;
    if (pthread_mutex_trylock(&g_lock) != 0) return GPUCC_RT_BUSY;
    int rc = GPUCC_RT_GPU_ERROR, first = G.state == 0;
    char *dev = NULL, *stage = NULL, *was = NULL;
    double at0 = now_ms();
    if (G.state < 0) { rc = GPUCC_RT_NO_GPU; goto out; }
    if (g_nan_seen >= 2) { rc = GPUCC_RT_NAN; goto out; }
    if (g_min_work < 0) {
        const double step = F[1] + F[2] + nk * GPU_NS_LAUNCH + syncs * GPU_NS_SYNC + hostbytes * GPU_NS_BYTE;
        const double gain = guess * (F[0] - step) - 2.0 * total * GPU_NS_BYTE - GPU_NS_CALL;
        if (gain <= 0) { rc = GPUCC_RT_SMALL; goto out; }
        if (first && !g_warm && (g_missed_ns += gain) < GPU_NS_START) { rc = GPUCC_RT_WARMUP; goto out; }
    }
    if (first) { const double fr = sysfs_free_vram(); if (fr >= 0 && fr < total + g_reserve_bytes + 512e6) { rc = GPUCC_RT_NO_MEM; goto out; } }
    { const double av = host_available(); if (av >= 0 && av < 2 * total + 2e9) { rc = GPUCC_RT_NO_MEM; goto out; } }
    if (rt_init_locked() != 1) { rc = GPUCC_RT_NO_GPU; goto out; }
    {
        size_t fr = 0, tot = 0;
        if (G.hipMemGetInfo(&fr, &tot) != 0 || (double)fr < total + g_reserve_bytes) { rc = GPUCC_RT_NO_MEM; goto out; }
    }
    void** fn = region_kernels(code, id, nk);
    if (!fn) { rc = GPUCC_RT_NO_KERNEL; goto out; }
    /* one block for all arrays, each at the alignment it has in the program; in front the flag that says
     * "a NaN was stored" or "an access outside the arrays", and the cells for results */
    size_t at[R_ARR], size = 256, need = 0, sat[R_ARR], snap[R_ARR], nsnap = 0;
    for (int i = 0; i < na; i++) {
        size = (size + 255) / 256 * 256 + ((uintptr_t)P[i] + (uintptr_t)arr[2 * i]) % 256;
        at[i] = size; size += (size_t)arr[2 * i + 1];
        need = (need + 63) / 64 * 64; sat[i] = need; need += (size_t)arr[2 * i + 1];
        snap[i] = nsnap; if (some[i]) nsnap += (size_t)arr[2 * i + 1];
    }
    if (G.hipMalloc((void**)&dev, size) != 0 || !dev) { dev = NULL; goto out; }
    if (!(stage = malloc(need)) || (nsnap && !(was = malloc(nsnap)))) goto out;
    unsigned flag[32] = { 0 };
    if (G.hipMemcpy(dev, flag, sizeof flag, HIP_H2D) != 0) goto out;
    struct region_args a;
    memset(&a, 0, sizeof a);
    int holds[R_ARR];                                          /* which of the program's arrays stands in each place now */
    for (int i = 0; i < na; i++) {
        const char* from = (char*)P[i] + arr[2 * i];
        if (some[i]) { memcpy(was + snap[i], from, (size_t)arr[2 * i + 1]); from = was + snap[i]; }
        if (G.hipMemcpy(dev + at[i], from, (size_t)arr[2 * i + 1], HIP_H2D) != 0) goto out;
        a.buf[i] = dev + at[i] - arr[2 * i];                   /* so that the source's own subscripts work */
        a.off[i] = arr[2 * i]; a.len[i] = arr[2 * i + 1]; holds[i] = i;
    }
    memcpy(a.iv, V, (size_t)ni * sizeof *V);
    memcpy(a.fv, W, (size_t)nf * sizeof *W);
    a.flag = (unsigned*)dev; a.cell = (long*)(dev + 64);
    tm[0] = now_ms() - at0;
    static const unsigned bx[4][3] = { { 1, 1, 1 }, { 256, 1, 1 }, { 64, 4, 1 }, { 64, 2, 2 } };
    double since = 0;
    long s = 0, cells[4] = { 0 };
    if (before && host(cop, NULL, a.iv, a.fv, t0, cells) != 0) { rc = GPUCC_RT_SMALL; goto out; }      /* not a single step */
    for (;;) {
        a.t = t0 + s;
        for (int x = 0; x < nit; x++) {
            const long* it = item + x * R_ITEM;
            if (it[0] == 2) {
                void* p = a.buf[sa]; a.buf[sa] = a.buf[sb]; a.buf[sb] = p;
                long o = a.off[sa]; a.off[sa] = a.off[sb]; a.off[sb] = o; o = a.len[sa]; a.len[sa] = a.len[sb]; a.len[sb] = o;
                int h = holds[sa]; holds[sa] = holds[sb]; holds[sb] = h;
                continue;
            }
            if (it[0] == 0) {
                const long* q = ker + R_KER * it[1]; const int nd = (int)q[0]; unsigned g[3] = { 1, 1, 1 }; void* params[1] = { &a };
                if (q[7]) {
                    for (int r = 0; r < 4; r++) cells[r] = q[7 + r] == 2 ? LONG_MIN : q[7 + r] == 3 ? LONG_MAX : 0;
                    if (G.hipSync() != 0 || G.hipMemcpy(a.cell, cells, sizeof cells, HIP_H2D) != 0) goto out;
                }
                for (int d = 0; d < 3; d++) { a.lo[d] = q[1 + 2 * d]; a.n[d] = q[2 + 2 * d]; }
                for (int d = 0; d < nd; d++) { const unsigned b = bx[nd][nd - 1 - d]; g[nd - 1 - d] = (unsigned)((a.n[d] + b - 1) / b); }
                if (G.launch(fn[it[1]], g[0], g[1], g[2], bx[nd][0], bx[nd][1], bx[nd][2], 0, NULL, params, NULL) != 0) goto out;
                for (int i = 0; i < na; i++) role[holds[i]][i] = 1;
                continue;
            }
            /* a part that runs in order, on copies of the arrays it reads */
            void* hb[R_ARR] = { 0 };
            if (it[0] == 3 || it[2]) {
                if (G.hipSync() != 0 || G.hipMemcpy(flag, dev, sizeof flag, HIP_D2H) != 0) goto out;
                if (flag[0]) goto flagged;
                memcpy(cells, (char*)flag + 64, sizeof cells);
                since = 0;
            }
            for (int i = 0; i < na; i++) if (it[0] == 1 && (it[2] >> i & 1)) {
                if (G.hipMemcpy(stage + sat[i], (char*)a.buf[i] + a.off[i], (size_t)a.len[i], HIP_D2H) != 0) goto out;
                hb[i] = stage + sat[i] - a.off[i];
            }
            const long r = host(it[1], hb, a.iv, a.fv, a.t, cells);
            if (r != 0) { rc = GPUCC_RT_NAN; goto out; }
        }
        s++;
        const int last = cop >= 0 ? host(cop, NULL, a.iv, a.fv, a.t, cells) != 0 : s == steps;
        /* Wait now and then: it bounds what is queued, and a NaN ends the attempt early. */
        since += F[1] + nk * GPU_NS_LAUNCH;
        if (since > 50e6 || last) {
            since = 0;
            if (G.hipSync() != 0 || G.hipMemcpy(flag, dev, sizeof flag, HIP_D2H) != 0) goto out;
            if (flag[0]) goto flagged;
        }
        if (last) break;
    }
    tm[1] = now_ms() - at0 - tm[0];
    /* Everything comes to the host first; the program's arrays are written only when every copy has
     * arrived, and of them only the elements the nests store. */
    for (int i = 0; i < na; i++) if (written[i] && G.hipMemcpy(stage + sat[i], dev + at[i], (size_t)arr[2 * i + 1], HIP_D2H) != 0) goto out;
    for (int b = 0; b < nb; b++) for (int i = 0; i < na; i++) {
        const long* q = box + b * R_BOX;
        if (!role[i][q[0]] || (i != q[0] && !((i == sa || i == sb) && (q[0] == sa || q[0] == sb)))) continue;
        const char* from = stage + sat[i] - arr[2 * i];
        for (long x = 0; x < q[3]; x++) for (long y = 0; y < q[5]; y++) for (long z = 0; z < q[7]; z++) {
            long o = q[1] + x * q[4] + y * q[6] + z * q[8], n = q[2];
            if (!q[9]) { memcpy((char*)P[i] + o, from + o, (size_t)n); continue; }
            /* stores under a condition: those that changed something, of the elements that exist */
            if (o < arr[2 * i]) { n -= arr[2 * i] - o; o = arr[2 * i]; }
            if (o + n > arr[2 * i] + arr[2 * i + 1]) n = arr[2 * i] + arr[2 * i + 1] - o;
            if (n > 0) store_changed((unsigned char*)P[i] + o, (const unsigned char*)from + o, (const unsigned char*)was + snap[i] - arr[2 * i] + o, (size_t)n);
        }
    }
    memcpy(V, a.iv, (size_t)ni * sizeof *V);
    memcpy(W, a.fv, (size_t)nf * sizeof *W);
    V[ni] = *done = s;
    tm[2] = now_ms() - at0 - tm[0] - tm[1];
    rc = GPUCC_RT_OK;
    goto out;
flagged:
    if (flag[0] == 1) { g_nan_seen++; rc = GPUCC_RT_NAN; }
    else { fn[0] = NULL; rc = GPUCC_RT_OUTSIDE; }               /* it would happen again: this loop is not tried again */
out:
    if (rc == GPUCC_RT_GPU_ERROR) G.state = -1;
    if (dev) { if (rc != GPUCC_RT_OK) G.hipSync(); G.hipFree(dev); }
    free(stage); free(was);
    pthread_mutex_unlock(&g_lock);
    return rc;
}

int gpucc_rt_region(const void* code, long len, void* const* P, const long* D, const double* F, long* V, double* W, long (*host)(long, void* const*, long*, double*, long, const long*)) {
    const int e = errno;
    double tm[3] = { 0, 0, 0 };
    long s = D[6];
    const int rc = region_impl(code, len, P, D, F, V, W, host, tm, &s);
    __atomic_add_fetch(rc == 0 ? &g_n_ok : &g_n_refused, 1, __ATOMIC_RELAXED);
    if (g_verbose) fprintf(stderr, "gpucc-offload: time loop %ld, %ld steps of %ld nest(s): %s\n", D[8], s, D[1], rc == 0 ? "ran on the GPU" : why(rc));
    if (g_verbose >= 2 && rc == 0) fprintf(stderr, "gpucc-offload: start and to GPU %.2f ms, steps %.2f ms, back %.2f ms (estimates for the steps: CPU %.2f, GPU %.2f and %.2f on the host)\n", tm[0], tm[1], tm[2],
                                          (double)s * F[0] / 1e6, (double)s * (F[1] + (double)D[1] * GPU_NS_LAUNCH) / 1e6, (double)s * F[2] / 1e6);
    errno = e;
    return rc;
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
