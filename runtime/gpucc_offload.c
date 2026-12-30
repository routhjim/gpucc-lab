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
 */
#define _GNU_SOURCE
#include "gpucc_offload.h"
#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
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

static struct {
    int state; /* 0 not tried, 1 ready, -1 failed */
    fn_hipMalloc hipMalloc; fn_hipFree hipFree; fn_hipMemcpy hipMemcpy; fn_hipDeviceSynchronize hipSync;
    fn_dgemm dgemm; fn_sgemm sgemm;
    void* handle;
    void* dev[3]; size_t dev_cap[3]; /* device buffers for A, B, C, kept between calls */
    void* stage; size_t stage_cap;   /* host buffer the result lands in before it is copied to C */
} G;
static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;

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
    double t0 = now_ms();
    void* hip = open_gpu_lib("libamdhip64.so", "libamdhip64.so.7");
    if (!hip) { if (g_verbose) fprintf(stderr, "gpucc-offload: no HIP runtime (%s)\n", dlerror()); return -1; }
    void* blas = open_gpu_lib("librocblas.so", "librocblas.so.5");
    if (!blas) { if (g_verbose) fprintf(stderr, "gpucc-offload: no rocBLAS (%s)\n", dlerror()); return -1; }
    fn_hipInit hipInit = (fn_hipInit)dlsym(hip, "hipInit");
    fn_hipGetDeviceCount hipGetDeviceCount = (fn_hipGetDeviceCount)dlsym(hip, "hipGetDeviceCount");
    fn_create_handle create = (fn_create_handle)dlsym(blas, "rocblas_create_handle");
    G.hipMalloc = (fn_hipMalloc)dlsym(hip, "hipMalloc");
    G.hipFree = (fn_hipFree)dlsym(hip, "hipFree");
    G.hipMemcpy = (fn_hipMemcpy)dlsym(hip, "hipMemcpy");
    G.hipSync = (fn_hipDeviceSynchronize)dlsym(hip, "hipDeviceSynchronize");
    G.dgemm = (fn_dgemm)dlsym(blas, "rocblas_dgemm");
    G.sgemm = (fn_sgemm)dlsym(blas, "rocblas_sgemm");
    if (!hipInit || !hipGetDeviceCount || !create || !G.hipMalloc || !G.hipFree || !G.hipMemcpy || !G.hipSync ||
        !G.dgemm || !G.sgemm) {
        if (g_verbose) fprintf(stderr, "gpucc-offload: GPU libraries lack a needed function\n");
        return -1;
    }
    int ndev = 0;
    if (hipInit(0) != 0 || hipGetDeviceCount(&ndev) != 0 || ndev < 1) {
        if (g_verbose) fprintf(stderr, "gpucc-offload: no usable GPU device\n");
        return -1;
    }
    if (create(&G.handle) != 0 || !G.handle) {
        if (g_verbose) fprintf(stderr, "gpucc-offload: rocblas_create_handle failed\n");
        return -1;
    }
    G.state = 1;
    if (g_verbose) fprintf(stderr, "gpucc-offload: GPU ready (%.1f ms)\n", now_ms() - t0);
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
    rt_init_locked();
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
                                     "over memory budget", "GPU error", "GPU not started yet (too little work so far)" };
    return (rc >= 0 && rc <= 7) ? t[rc] : "?";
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
    if (rt_init_locked() != 1) { pthread_mutex_unlock(&g_lock); return GPUCC_RT_NO_GPU; }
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

void gpucc_rt_stats(unsigned long* offloaded, unsigned long* refused) {
    if (offloaded) *offloaded = __atomic_load_n(&g_n_ok, __ATOMIC_RELAXED);
    if (refused) *refused = __atomic_load_n(&g_n_refused, __ATOMIC_RELAXED);
}
