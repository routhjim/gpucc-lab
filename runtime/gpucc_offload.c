/* Run-time library for GPU offload in programs compiled by gpucc. See gpucc_offload.h for the interface
 * and docs/gpu-offload.md for the design.
 *
 * This is the program's side: it decides whether the GPU is worth it, and checks that nothing speaks
 * against it. The GPU itself is used by a helper process (gpucc_offload_helper.c), an executable that this
 * library carries inside and starts from memory. When the helper fails, is killed or does not answer,
 * the call returns nonzero, nothing of the program's has been changed, and the program's own loop does
 * the work.
 *
 * Environment:
 *   GPUCC_OFFLOAD=0            never use the GPU
 *   GPUCC_OFFLOAD_MIN=<count>  send every multiply of at least this many steps (n*m*k), and every time loop of
 *                              this many operations, to the GPU instead of asking the cost model below
 *   GPUCC_OFFLOAD_MIN_FIRST=<count>  with GPUCC_OFFLOAD_MIN: start the GPU only when the multiplies
 *                              that qualified so far add up to this many steps
 *   GPUCC_OFFLOAD_WARM=1       start the GPU when the program starts
 *   GPUCC_OFFLOAD_MAX_MB=<mb>  largest total size of the arrays of one call (default 4096)
 *   GPUCC_OFFLOAD_RESERVE_MB=<mb>   device memory that must stay free after the call's buffers (default 2048)
 *   GPUCC_OFFLOAD_ROCM_LIB=<dir>  directory holding libamdhip64.so and librocblas.so; when set, no
 *                              other place is tried
 *   GPUCC_OFFLOAD_VERBOSE=1    one line on stderr per call; 2 adds timings
 *   GPUCC_OFFLOAD_MIN_CPUS=<n> the GPU is not started when the process may run on fewer CPUs than this
 *   GPUCC_OFFLOAD_CHUNK=<count>  testing: steps of a matrix multiply per kernel launch (default 2^34)
 *   GPUCC_OFFLOAD_TEST=abort:<n> or stop:<n>  testing: the helper fails, or stops answering, at its n-th request
 *   GPUCC_OFFLOAD_PATIENCE_MS=<ms>   how long an answer may take beyond ten times the estimate (default 10000)
 */
#define _GNU_SOURCE
#include "gpucc_offload.h"
#include "gpucc_offload_ctl.h"
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include <xmmintrin.h>

/* ---- is the GPU worth it? ----
 * Times in ns, measured on an RX 7900 XTX and one core of a Ryzen 9 8945HX (docs/gpu-offload.md).
 * The program's own loop is taken at its best (vectorised, data in cache), so the estimate errs
 * towards the CPU. Index: element type 1 float, 2 double, 3 32-bit integer, 4 64-bit integer. */
static const double CPU_NS_STEP[5] = { 0, 0.045, 0.085, 0.054, 1.5 };
static const double GPU_NS_STEP[5] = { 0, 0.001, 0.004, 0.001, 0.002 };
static const double GPU_NS_BYTE = 0.12, GPU_NS_CALL = 250e3, GPU_NS_START = 130e6, GPU_NS_LAUNCH = 6e3, GPU_NS_SYNC = 40e3;

static double g_min_work = -1;           /* GPUCC_OFFLOAD_MIN; negative: the cost model decides */
static double g_min_first = 1e8, g_pending_work;
static double g_missed_ns;               /* what the GPU would have saved so far, had it been running */
static double g_max_bytes = 4096.0 * 1048576.0, g_reserve_bytes = 2048.0 * 1048576.0, g_patience_ms = 10000;
static double g_chunk = 17179869184.0;   /* steps of one launch */
static int g_verbose, g_disabled, g_warm, g_min_cpus = 1, g_nan_seen, g_test;
static unsigned long g_n_ok, g_n_refused;

long gpucc_rt_gemm_min_dim = 128;        /* these are set by rt_config */
int (*gpucc_rt_mm_p)(int, int, int, int, long, long, long, double, long, const void*, long, const void*, long, double, long, void*, long) = gpucc_rt_mm;
const long* (*gpucc_rt_region_p)(const void*, long, void* const*, const long*, const double*, long*, double*, long (*)(long, void* const*, long*, double*, long, const long*)) = gpucc_rt_region;
double gpucc_rt_region_min = 5e6;        /* operations below which a time loop is not worth a call */

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static struct gpucc_ctl* c;              /* shared with the helper */
static int g_state;                      /* 0 no helper, 2 starting, 1 running, -1 not to be tried again */
static double g_started_at;
static char* g_stage; static size_t g_stage_cap;

static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static double env_num(const char* n, double d) { const char* s = getenv(n); return s && *s ? atof(s) : d; }

static void rt_after_fork_in_child(void) {
    const pthread_mutex_t fresh = PTHREAD_MUTEX_INITIALIZER;
    g_lock = fresh; g_disabled = 1; g_state = -1; c = NULL;      /* (the shared memory is not mapped in the child) */
}
static int start_helper(double need, double patience_ms);
__attribute__((constructor)) static void rt_config(void) {
    const char* s;
    pthread_atfork(NULL, NULL, rt_after_fork_in_child);
    g_min_work = env_num("GPUCC_OFFLOAD_MIN", -1);
    if (g_min_work >= 0 && g_min_work < 1) g_min_work = 1;
    g_max_bytes = env_num("GPUCC_OFFLOAD_MAX_MB", 4096) * 1048576.0;
    g_reserve_bytes = env_num("GPUCC_OFFLOAD_RESERVE_MB", 2048) * 1048576.0;
    g_verbose = (int)env_num("GPUCC_OFFLOAD_VERBOSE", 0);
    g_min_first = env_num("GPUCC_OFFLOAD_MIN_FIRST", 1e8);
    g_min_cpus = (int)env_num("GPUCC_OFFLOAD_MIN_CPUS", 1);
    g_chunk = env_num("GPUCC_OFFLOAD_CHUNK", g_chunk);
    g_patience_ms = env_num("GPUCC_OFFLOAD_PATIENCE_MS", 10000);
    if ((s = getenv("GPUCC_OFFLOAD_TEST"))) g_test = !strncmp(s, "abort:", 6) ? atoi(s + 6) : !strncmp(s, "stop:", 5) ? -atoi(s + 5) : 0;
    if ((s = getenv("GPUCC_OFFLOAD")) && s[0] == '0') g_disabled = 1;
    /* (assigned here as well: a program linked with the shared library uses its own copies of these) */
    long r = 1;
    while ((double)(r + 1) * (double)(r + 1) * (double)(r + 1) <= g_min_work) r++;
    gpucc_rt_gemm_min_dim = g_disabled ? LONG_MAX : g_min_work >= 0 ? r : 128;
    gpucc_rt_region_min = g_disabled ? 1e300 : g_min_work >= 0 ? g_min_work : 5e6;
    gpucc_rt_mm_p = gpucc_rt_mm;
    gpucc_rt_region_p = gpucc_rt_region;
    if (!g_disabled && (s = getenv("GPUCC_OFFLOAD_WARM")) && s[0] == '1') { start_helper(0, 0); g_warm = g_state > 0; }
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
/* Why no helper should be started for this process, or NULL. */
static const char* start_obstacle(void) {
    struct rlimit rl;
    cpu_set_t set;
    if (access("/dev/kfd", R_OK | W_OK) != 0) return "no usable /dev/kfd";
    if (getrlimit(RLIMIT_AS, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY) return "address space is limited";
    if (getrlimit(RLIMIT_FSIZE, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY) return "file size is limited";
    if (prctl(PR_GET_SECCOMP, 0, 0, 0, 0) > 0) return "the process is sandboxed";
    if (sched_getaffinity(0, sizeof set, &set) == 0 && CPU_COUNT(&set) < g_min_cpus) return "the process may use too few CPUs";
    return NULL;
}

/* ---- starting the helper ----
 * It must not be a child the program can see: no SIGCHLD, nothing for the program's own wait(). So a
 * process in between, which reports to nobody, starts it and ends at once; the helper then belongs to
 * init. Both share the program's memory until the helper's exec and may only make system calls. */
struct launch { int exe, ctl, quiet; char** argv; char** envp; char* stack; int ok; };
static int launch_helper(void* p) {
    struct launch* l = p;
    syscall(SYS_setsid);                                    /* the terminal's signals are not for it */
    if (syscall(SYS_chdir, "/")) {}
    const int null = (int)syscall(SYS_openat, AT_FDCWD, "/dev/null", O_RDWR, 0);
    if (null < 0) syscall(SYS_exit_group, 1);
    /* it must not hold the program's files open: a pipe would never end */
    syscall(SYS_dup3, l->exe, 1000, O_CLOEXEC); syscall(SYS_dup3, l->ctl, 999, 0);
    for (int fd = 0; fd < (l->quiet ? 3 : 2); fd++) if (fd != null) syscall(SYS_dup3, null, fd, 0);
    syscall(SYS_close_range, 3u, 998u, 0u); syscall(SYS_close_range, 1001u, ~0u, 0u);
    const struct rlimit nocore = { 0, 0 };
    syscall(SYS_prlimit64, 0, RLIMIT_CORE, &nocore, NULL);
    syscall(SYS_execveat, 1000, "", l->argv, l->envp, AT_EMPTY_PATH);
    l->ok = 0;
    syscall(SYS_exit_group, 1);
    return 1;
}
static int launch_between(void* p) {
    struct launch* l = p;
    if (clone(launch_helper, l->stack + 65536, CLONE_VM | CLONE_VFORK, l) < 0) l->ok = 0;
    syscall(SYS_exit_group, 0);
    return 0;
}

static int helper_dead(void) {
    char path[48], st = 0;
    if (kill(c->helper, 0) != 0 && errno == ESRCH) return 1;
    snprintf(path, sizeof path, "/proc/%d/stat", c->helper);       /* dead, but nobody has collected it yet? */
    FILE* f = fopen(path, "re");
    if (!f) return 1;
    if (fscanf(f, "%*d (%*[^)]) %c", &st) != 1) st = 0;
    fclose(f);
    return st == 'Z' || st == 'X';
}
static void drop_helper(int again) {
    if (c && c->helper > 0 && !helper_dead()) kill(c->helper, SIGKILL);
    if (c) munmap(c, sizeof *c);
    c = NULL; g_state = again ? 0 : -1;
}
/* Wait for the program's turn. 0: it has come. The helper gets limit_ms; one that has died or takes
 * longer is given up, for good. */
static int wait_turn_(double limit_ms, int give_up) {
    const struct timespec tick = { 0, 50000000 };
    for (int i = 0; i < 4000; i++) { if (__atomic_load_n(&c->turn, __ATOMIC_ACQUIRE) == T_PROGRAM) return 0; _mm_pause(); }
    const double until = now_ms() + limit_ms;
    while (__atomic_load_n(&c->turn, __ATOMIC_ACQUIRE) != T_PROGRAM) {
        const long r = syscall(SYS_futex, &c->turn, FUTEX_WAIT, T_HELPER, &tick, NULL, 0);
        if (r != 0 && errno == ETIMEDOUT && c->helper && helper_dead()) {
            if (__atomic_load_n(&c->turn, __ATOMIC_ACQUIRE) == T_PROGRAM) return 0;
            if (g_verbose) fprintf(stderr, "gpucc-offload: the GPU helper has ended\n");
            drop_helper(0);
            return -1;
        }
        if (now_ms() > until) {
            if (!give_up) return 1;
            if (g_verbose) fprintf(stderr, "gpucc-offload: the GPU does not answer\n");
            drop_helper(0);
            return -1;
        }
    }
    return 0;
}
static int wait_turn(double limit_ms) { return wait_turn_(limit_ms, 1); }
static void give_turn(void) {
    __atomic_store_n(&c->turn, T_HELPER, __ATOMIC_RELEASE);
    syscall(SYS_futex, &c->turn, FUTEX_WAKE, 1, NULL, NULL, 0);
}
/* One request. expect_ms: how long the work itself should take. Returns the helper's rc. */
static int ask(int cmd, double expect_ms) {
    c->cmd = cmd;
    give_turn();
    return wait_turn(g_patience_ms + 10 * expect_ms) != 0 ? GPUCC_RT_GPU_ERROR : c->rc;
}

extern const char gpucc_helper_exe[], gpucc_helper_exe_end[];
extern char** environ;
/* The start usually takes a tenth of a second, but it has been seen to take more than one, inside the
 * kernel (docs/gpu-offload.md). Wait for it for patience_ms; when that is not enough the program goes on
 * with its own loop and finds the helper ready at a later call. */
static int finish_start(double patience_ms) {
    const int r = wait_turn_(patience_ms, 0);
    if (r > 0 && now_ms() - g_started_at < 30000) return GPUCC_RT_STARTING;
    if (r != 0 || c->rc != 0) {
        if (g_verbose) fprintf(stderr, "gpucc-offload: GPU not started: %s\n", r > 0 ? "no answer" : c && c->note[0] ? c->note : "the helper has ended");
        drop_helper(0);
        return GPUCC_RT_NO_GPU;
    }
    g_state = 1;
    if (g_verbose) fprintf(stderr, "gpucc-offload: GPU ready (%.1f ms, %.1f of them in HIP)\n", now_ms() - g_started_at, c->start_ms);
    return 0;
}
/* need: bytes of device memory the first call wants. 0: the helper runs and has a device. */
static int start_helper(double need, double patience_ms) {
    const size_t size = (size_t)(gpucc_helper_exe_end - gpucc_helper_exe);
    if (g_state == 2) return finish_start(patience_ms);
    if (g_state) return g_state == 1 ? 0 : GPUCC_RT_NO_GPU;
    if (g_disabled) return GPUCC_RT_NO_GPU;
    const char* no = start_obstacle();
    const double fr = sysfs_free_vram();
    if (!no && fr >= 0 && fr < need + g_reserve_bytes + 512e6) return GPUCC_RT_NO_MEM;     /* later perhaps */
    int exe = -1, ctl = -1, rc = GPUCC_RT_NO_GPU;
    char **envp = NULL, *stacks = MAP_FAILED, a1[16], a2[16];
    g_started_at = now_ms();
    g_state = -1;
    if (no || size < 64) { if (g_verbose) fprintf(stderr, "gpucc-offload: GPU not started: %s\n", no ? no : "built without the helper"); return rc; }
    exe = memfd_create("gpucc-offload", MFD_CLOEXEC); ctl = memfd_create("gpucc-offload-ctl", MFD_CLOEXEC);
    if (exe < 0 || ctl < 0 || exe >= 999 || ctl >= 999 || ftruncate(ctl, sizeof *c) != 0) goto out;
    for (size_t at = 0; at < size;) { const ssize_t w = write(exe, gpucc_helper_exe + at, size - at); if (w <= 0) goto out; at += (size_t)w; }
    c = mmap(NULL, sizeof *c, PROT_READ | PROT_WRITE, MAP_SHARED, ctl, 0);
    if (c == MAP_FAILED) { c = NULL; goto out; }
    madvise(c, sizeof *c, MADV_DONTFORK);
    c->turn = T_HELPER; c->test = g_test; c->verbose = g_verbose; c->reserve = (int64_t)g_reserve_bytes;
    size_t n = 0, k = 0;
    while (environ && environ[n]) n++;
    if (!(envp = malloc((n + 1) * sizeof *envp))) goto out;
    for (size_t i = 0; i < n; i++) if (strncmp(environ[i], "LD_PRELOAD=", 11) != 0) envp[k++] = environ[i];
    envp[k] = NULL;
    stacks = mmap(NULL, 131072, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (stacks == MAP_FAILED) goto out;
    snprintf(a1, sizeof a1, "%d", 999); snprintf(a2, sizeof a2, "%d", (int)getpid());
    char* argv[] = { "gpucc-offload", a1, a2, NULL };
    struct launch l = { exe, ctl, g_verbose < 2, argv, envp, stacks, 1 };
    sigset_t all, old;
    sigfillset(&all);
    pthread_sigmask(SIG_SETMASK, &all, &old);
    const pid_t between = clone(launch_between, stacks + 131072, CLONE_VM | CLONE_VFORK, &l);
    pthread_sigmask(SIG_SETMASK, &old, NULL);
    int st;
    if (between < 0) goto out;
    while (waitpid(between, &st, __WCLONE) < 0 && errno == EINTR) {}
    if (!l.ok) goto out;
    g_state = 2; rc = 0;
out:
    if (rc != 0 && c) { munmap(c, sizeof *c); c = NULL; }
    if (exe >= 0) close(exe);
    if (ctl >= 0) close(ctl);
    if (stacks != MAP_FAILED) munmap(stacks, 131072);
    free(envp);
    return rc != 0 ? rc : finish_start(patience_ms);
}
/* A helper that had nothing to do for a while has ended itself: then the GPU counts as not started. */
static void look_after_helper(void) { if (g_state == 1 && __atomic_load_n(&c->turn, __ATOMIC_ACQUIRE) == T_GONE) { c->helper = 0; drop_helper(1); g_missed_ns = 0; g_pending_work = 0; } }

/* ---- arrays: from here into the helper's transfer buffers, and back ---- */
static int move(int out, char* mine, char* its, size_t n) {
    while (n) {
        const struct iovec a = { mine, n }, b = { its, n };
        const ssize_t r = out ? process_vm_writev(c->helper, &a, 1, &b, 1, 0) : process_vm_readv(c->helper, &a, 1, &b, 1, 0);
        if (r <= 0) { if (g_verbose) fprintf(stderr, "gpucc-offload: cannot reach the helper's memory (%s)\n", strerror(errno)); return GPUCC_RT_GPU_ERROR; }
        mine += r; its += r; n -= (size_t)r;
    }
    return 0;
}
static int g_slot;
static int put(int64_t off, const void* from, size_t n) {
    for (size_t at = 0; at < n; at += SLOT) {
        const size_t len = n - at < SLOT ? n - at : SLOT;
        if (move(1, (char*)from + at, c->slots[g_slot], len) != 0) return GPUCC_RT_GPU_ERROR;
        c->slot = g_slot; c->off = off + (int64_t)at; c->len = (int64_t)len;
        const int rc = ask(C_PUT, 10);
        if (rc != 0) return rc;
        g_slot ^= 1;
    }
    return 0;
}
static int get(int64_t off, void* to, size_t n) {
    for (size_t at = 0; at < n; at += SLOT) {
        const size_t len = n - at < SLOT ? n - at : SLOT, rest = n - at - len;
        c->slot = g_slot; c->off = off + (int64_t)at; c->len = (int64_t)len; c->next_off = c->off + c->len; c->next_len = (int64_t)(rest < SLOT ? rest : SLOT);
        const int rc = ask(C_GET, 10);
        if (rc != 0) return rc;
        if (move(0, (char*)to + at, c->slots[g_slot], len) != 0) return GPUCC_RT_GPU_ERROR;
        g_slot ^= 1;
    }
    return 0;
}
static int stage_for(size_t n) {
    if (g_stage_cap >= n) return 0;
    free(g_stage); g_stage = malloc(n); g_stage_cap = g_stage ? n : 0;
    return g_stage ? 0 : -1;
}
/* After a call: nothing large is held between calls, other programs need the memory too. */
static void tidy(int rc, double bytes) {
    if (rc == GPUCC_RT_GPU_ERROR && c) drop_helper(0);           /* a GPU that failed once is not asked again */
    if (g_state == 1 && c && (bytes > 268435456.0 || (rc != 0 && rc != GPUCC_RT_SMALL && rc != GPUCC_RT_WARMUP && rc != GPUCC_RT_STARTING))) ask(C_FREE, 100);
    if (g_stage_cap > ((size_t)256 << 20)) { free(g_stage); g_stage = NULL; g_stage_cap = 0; }
}

static const char* why(int rc) {
    static const char* const t[] = { "ok", "no GPU", "below threshold", "arrays overlap", "bad arguments", "over memory budget", "GPU error", "GPU not started yet (too little work so far)",
                                     "kernels not usable", "result has a NaN", "floating-point mode is not the default", "GPU in use by another thread", "not enough free memory",
                                     "an access outside the arrays, or a value the processors treat differently",
                                     "the GPU is still starting" };
    return rc >= 0 && rc <= 14 ? t[rc] : "?";
}
void gpucc_rt_count(int ran) { __atomic_add_fetch(ran ? &g_n_ok : &g_n_refused, 1, __ATOMIC_RELAXED); }

/* Rounding to nearest, no flushing of denormals, every exception masked: what the kernels compute with. */
static int fp_mode_is_default(void) { return (_mm_getcsr() & 0xffc0u) == 0x1f80u; }

/* Decide with the lock held. A GPU that is not running yet is started once the savings that were
 * missed for want of it, this call's included, exceed what the start costs: whatever comes next,
 * the program has then lost at most about one start-up time against always deciding right. */
static double g_patience_start;           /* how long the call at hand may wait for the start: a quarter of what it hopes to gain */
static int worth_it(double gain) {
    if (gain <= 0) return GPUCC_RT_SMALL;
    g_patience_start = 0.25 * gain / 1e6 > 200 ? 0.25 * gain / 1e6 : 200;
    if (g_state == 0 && !g_warm) { g_missed_ns += gain; if (g_missed_ns < GPU_NS_START) return GPUCC_RT_WARMUP; }
    return GPUCC_RT_OK;
}

/* ---- matrix multiply ---- */
static int mm_impl(int tc, int ta, int tb, int mode, long n, long m, long k, double fs, long is, const void* A, long lda,
                   const void* B, long ldb, double fb, long ib, void* C, long ldc) {
    if (tc < 1 || tc > 4) return GPUCC_RT_BAD_ARGS;
    const int is_fp = tc <= 2, clear = mode & GPUCC_MM_CLEAR, blas = is_fp && (mode & GPUCC_MM_RELAXED), acc = !blas && (mode & GPUCC_MM_ACC) && !clear;
    if (!blas && (mode & GPUCC_MM_ANYFORM)) return GPUCC_RT_BAD_ARGS;
    const size_t es = (tc == 2 || tc == 4) ? 8 : 4;
    if (n < 1 || m < 1 || k < 1 || n > INT_MAX || m > INT_MAX || k > INT_MAX) return GPUCC_RT_BAD_ARGS;
    if (lda > INT_MAX || ldb > INT_MAX || ldc > INT_MAX || !A || !B || !C) return GPUCC_RT_BAD_ARGS;
    /* A result of a single element could legally be the same object as a scalar the loop reads
     * (alpha, a bound); with two or more it cannot, and the caller relies on that. */
    if ((double)n * (double)m < 2.0) return GPUCC_RT_BAD_ARGS;
    /* rows and row length of each matrix as stored */
    const long ar = ta ? k : n, ac = ta ? n : k, br = tb ? m : k, bc = tb ? k : m;
    if (lda < ac || ldb < bc || ldc < m) return GPUCC_RT_BAD_ARGS;
    const double fa = ((double)(ar - 1) * (double)lda + (double)ac) * (double)es, fbb = ((double)(br - 1) * (double)ldb + (double)bc) * (double)es, fc = ((double)(n - 1) * (double)ldc + (double)m) * (double)es;
    const double steps = (double)n * (double)m * (double)k, bytes = fa + fbb + (clear ? 1 : 2) * fc;
    if (steps < g_min_work || (g_min_work < 0 && steps * CPU_NS_STEP[tc] <= GPU_NS_CALL)) return GPUCC_RT_SMALL;
    if (fa + fbb + fc > g_max_bytes) return GPUCC_RT_TOO_BIG;
    const size_t na = (size_t)fa, nb = (size_t)fbb, nc = (size_t)fc;
    const uintptr_t a0 = (uintptr_t)A, b0 = (uintptr_t)B, c0 = (uintptr_t)C;
    if ((c0 < a0 + na && a0 < c0 + nc) || (c0 < b0 + nb && b0 < c0 + nc)) return GPUCC_RT_OVERLAP;
    if (is_fp && !fp_mode_is_default()) return GPUCC_RT_FPMODE;

    int rc;
    const double t0 = now_ms(); double t1 = 0, t2 = 0, t3 = 0;
    /* Another thread is starting or using the GPU: this one is better off with its own loop. */
    if (pthread_mutex_trylock(&g_lock) != 0) return GPUCC_RT_BUSY;
    if (g_state >= 0) look_after_helper();
    const int first = g_state == 0;
    const int64_t oa = 256, ob = oa + (int64_t)((na + 255) / 256 * 256), oc = ob + (int64_t)((nb + 255) / 256 * 256), ow = oc + (acc ? (int64_t)((nc + 255) / 256 * 256) : 0), end = ow + (int64_t)nc;
    if (g_state < 0) { rc = GPUCC_RT_NO_GPU; goto out; }
    if (g_nan_seen >= 2) { rc = GPUCC_RT_NAN; goto out; }     /* a program full of NaNs: stop trying */
    g_patience_start = 30000;
    if (g_min_work >= 0) {                                    /* thresholds given by hand */
        rc = GPUCC_RT_WARMUP;
        if (first && !g_warm) { g_pending_work += steps; if (g_pending_work < g_min_first) goto out; }
    } else if ((rc = worth_it(steps * (CPU_NS_STEP[tc] - GPU_NS_STEP[tc]) - bytes * GPU_NS_BYTE - GPU_NS_CALL)) != 0) goto out;
    if (g_stage_cap < nc) { const double av = host_available(); if (av >= 0 && av < fc + 2e9) { rc = GPUCC_RT_NO_MEM; goto out; } }
    if ((rc = start_helper((double)end, g_patience_start)) != 0) goto out;
    if (stage_for(nc) != 0) { rc = GPUCC_RT_NO_MEM; goto out; }
    c->len = end;
    if ((rc = ask(C_ALLOC, 100)) != 0 || (rc = put(oa, A, na)) != 0 || (rc = put(ob, B, nb)) != 0 || (!clear && (rc = put(oc, C, nc)) != 0)) goto out;
    t1 = now_ms();
    /* One launch does at most 2^34 steps (some 60 ms in double): the card may also be drawing the
     * desktop, and the driver resets a GPU whose queue does not answer for long. */
    const double chunk = g_chunk / ((double)n * (double)m);
    c->mm.chunk = chunk >= (double)k ? k : chunk < 32 ? 32 : (long)chunk / 32 * 32;
    c->mm.tc = tc; c->mm.ta = ta; c->mm.tb = tb; c->mm.mode = mode; c->blas = blas;
    c->mm.n = n; c->mm.m = m; c->mm.k = k; c->mm.lda = lda; c->mm.ldb = ldb; c->mm.ldc = ldc;
    c->mm.a = oa; c->mm.b = ob; c->mm.c = oc; c->mm.w = ow; c->mm.fs = fs; c->mm.fb = fb; c->mm.is = is; c->mm.ib = ib;
    rc = ask(C_MM, 100 + steps * GPU_NS_STEP[tc] / 1e6);
    if (rc == GPUCC_RT_NAN) g_nan_seen++;
    if (rc != 0) goto out;
    t2 = now_ms();
    if ((rc = get(ow, g_stage, nc)) != 0) goto out;
    /* Only now is C written, and only the elements the loop would have written: the bytes between
     * the rows of a C with a larger stride may belong to someone else (another thread's half of a
     * matrix, say) and are left alone. */
    if (ldc == m) memcpy(C, g_stage, nc);
    else for (long r = 0; r < n; r++) memcpy((char*)C + (size_t)r * ldc * es, g_stage + (size_t)r * ldc * es, (size_t)m * es);
    t3 = now_ms();
out:
    tidy(rc, (double)end);
    if (g_verbose >= 2 && c && c->note[0] && rc != 0) fprintf(stderr, "gpucc-offload: %s\n", c->note);
    pthread_mutex_unlock(&g_lock);
    if (g_verbose >= 2 && rc == GPUCC_RT_OK)
        fprintf(stderr, "gpucc-offload: mm %ldx%ldx%ld%s%s: to GPU %.2f ms, multiply %.2f ms, back %.2f ms\n",
                n, m, k, blas ? " by rocBLAS" : "", first ? " (first call, includes GPU start-up)" : "", t1 - t0, t2 - t1, t3 - t2);
    return rc;
}

int gpucc_rt_mm(int tc, int ta, int tb, int mode, long n, long m, long k, double fs, long is, const void* A, long lda,
                const void* B, long ldb, double fb, long ib, void* C, long ldc) {
    static const char* const ty[5] = { "?", "f32", "f64", "i32", "i64" };
    int e = errno;
    int rc = mm_impl(tc, ta, tb, mode, n, m, k, fs, is, A, lda, B, ldb, fb, ib, C, ldc);
    gpucc_rt_count(rc == 0);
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

/* ---- time loops over generated kernels (src/gpu_nest_rewrite.hpp) ---- */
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

/* P: address of element 0 of every array.
 * D: narr, nkern, nbox, niv, nfv, first step, number of steps (-1: not known), nitem, id, the two arrays
 *    that change places (or -1, -1), the host operation that evaluates the loop's condition (or -1),
 *    whether that comes before a step; then
 *    per array: first byte used, relative to P, and bytes used;
 *    per kernel: dimensions; for each of three start and count, and what one step adds to them; and up to four
 *    results (1 sum, 2 largest, 3 smallest);
 *    per item of a step: 0 a kernel, 1 a host operation, 2 the swap, 3 a host operation that takes the
 *    results of the kernel before it; its number; the arrays a host operation reads (bits);
 *    per box of stored elements: array, first byte, bytes of a run, count and distance for each of three
 *    outer dimensions, and whether only some of its elements may be stored.
 * F: ns of one step on the CPU, of its kernels, and of its host operations.
 * V, W: the scalars, integers and floating point; what the loop leaves in them comes back in place, and
 *    the number of steps behind the last integer. */
typedef long (*region_host)(long op, void* const* arrays, long* iv, double* fv, long t, const long* cells);
static int region_impl(const void* code, long len, void* const* P, const long* D, const double* F, long* V, double* W, region_host host, double* tm, long* done) {
    static struct { const void* code; int helper; } sent[64]; static int nsent;       /* which kernels the helper has */
    static struct { const void* code; long id; } never[64]; static int nnever;          /* loops not to be tried again */
    const int na = (int)D[0], nk = (int)D[1], nb = (int)D[2], ni = (int)D[3], nf = (int)D[4], nit = (int)D[7], sa = (int)D[9], sb = (int)D[10], cop = (int)D[11];
    const long steps = D[6];
    const long *arr = D + R_HEAD, *ker = arr + 2 * na, *item = ker + R_KER * nk, *box = item + R_ITEM * nit;
    const long nd = (box - D) + R_BOX * nb;
    if (len < 64 || na < 1 || na > R_ARR || nk < 1 || nk > R_KERN || ni > R_IV || nf > R_FV || nd > R_D || steps == 0 || (steps < 0 && cop < 0)) return GPUCC_RT_BAD_ARGS;
    const double guess = steps > 0 ? (double)steps : 50;      /* a loop that runs until it converges */
    char written[R_ARR] = { 0 }, some[R_ARR] = { 0 };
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
    for (int k = 0; k < nk; k++) for (int d = 0; d < 3; d++) {
        const long* q = ker + R_KER * k + 1 + 4 * d;
        if (labs(q[0]) > (1L << 40) || q[1] > INT_MAX || (q[3] == 0 && q[1] < 1) || labs(q[2]) > 1 || labs(q[3]) > 2) return GPUCC_RT_BAD_ARGS;
    }
    if (total > g_max_bytes) return GPUCC_RT_TOO_BIG;
    for (int i = 0; i < na; i++) if (written[i]) for (int j = 0; j < na; j++) {
        const uintptr_t a = (uintptr_t)P[i] + (uintptr_t)arr[2 * i], b = (uintptr_t)P[j] + (uintptr_t)arr[2 * j];
        if (i != j && a < b + (uintptr_t)arr[2 * j + 1] && b < a + (uintptr_t)arr[2 * i + 1]) return GPUCC_RT_OVERLAP;
    }
    if (!fp_mode_is_default()) return GPUCC_RT_FPMODE;
    if (pthread_mutex_trylock(&g_lock) != 0) return GPUCC_RT_BUSY;
    int rc;
    char* was = NULL;
    double at0 = now_ms();
    const double step_ns = F[1] + F[2] + nk * GPU_NS_LAUNCH + syncs * GPU_NS_SYNC + hostbytes * GPU_NS_BYTE;
    if (g_state >= 0) look_after_helper();
    if (g_state < 0) { rc = GPUCC_RT_NO_GPU; goto out; }
    if (g_nan_seen >= 2) { rc = GPUCC_RT_NAN; goto out; }
    rc = GPUCC_RT_OUTSIDE;
    for (int i = 0; i < nnever; i++) if (never[i].code == code && never[i].id == D[8]) goto out;
    g_patience_start = 30000;
    if (g_min_work < 0 && (rc = worth_it(guess * (F[0] - step_ns) - 2.0 * total * GPU_NS_BYTE - GPU_NS_CALL)) != 0) goto out;
    { const double av = host_available(); if (av >= 0 && av < 2 * total + 2e9) { rc = GPUCC_RT_NO_MEM; goto out; } }
    if ((rc = start_helper(total, g_patience_start)) != 0) goto out;
    /* one block for all arrays, each at the alignment it has in the program; in front the flag that says
     * "a NaN was stored" or "an access outside the arrays", and the cells for results */
    size_t size = 256, need = 0, sat[R_ARR], snap[R_ARR], nsnap = 0;
    for (int i = 0; i < na; i++) {
        size = (size + 255) / 256 * 256 + ((uintptr_t)P[i] + (uintptr_t)arr[2 * i]) % 256;
        c->rg.at[i] = (int64_t)size; size += (size_t)arr[2 * i + 1];
        need = (need + 63) / 64 * 64; sat[i] = need; need += (size_t)arr[2 * i + 1];
        snap[i] = nsnap; if (some[i]) nsnap += (size_t)arr[2 * i + 1];
    }
    if (stage_for(need) != 0 || (nsnap && !(was = malloc(nsnap)))) { rc = GPUCC_RT_NO_MEM; goto out; }
    int have = 0;
    for (int i = 0; i < nsent; i++) have |= sent[i].code == code && sent[i].helper == c->helper;
    if (!have) {
        c->len = len;
        if ((rc = ask(C_CODE_BUFFER, 1)) != 0 || (rc = move(1, (char*)code, c->code, (size_t)len)) != 0) goto out;
        c->code_key = (int64_t)(uintptr_t)code;
        if ((rc = ask(C_CODE, 100)) != 0) goto out;
        if (nsent == 64) nsent = 0;
        sent[nsent].code = code; sent[nsent++].helper = c->helper;
    }
    c->len = (int64_t)size;
    if ((rc = ask(C_ALLOC, 100)) != 0) goto out;
    for (int i = 0; i < na; i++) {
        const char* from = (char*)P[i] + arr[2 * i];
        if (some[i]) { memcpy(was + snap[i], from, (size_t)arr[2 * i + 1]); from = was + snap[i]; }
        if ((rc = put(c->rg.at[i], from, (size_t)arr[2 * i + 1])) != 0) goto out;
    }
    tm[0] = now_ms() - at0;
    memcpy(c->rg.D, D, (size_t)nd * sizeof *D); memcpy(c->rg.F, F, sizeof c->rg.F);
    memcpy(c->rg.iv, V, (size_t)ni * sizeof *V); memcpy(c->rg.fv, W, (size_t)nf * sizeof *W);
    c->rg.launch_ns = GPU_NS_LAUNCH; c->code_key = (int64_t)(uintptr_t)code;
    /* The steps. The helper answers when they are done, or asks for a part that has to run in order. */
    const double most = steps > 0 ? (double)steps * step_ns / 1e6 : 0;
    rc = ask(C_REGION, most);
    while (rc != GPUCC_RT_GPU_ERROR && c->ask == H_CALL) {
        void* hb[R_ARR] = { 0 };
        const int64_t op = c->rg.op, t = c->rg.t; long cells[4], hv[R_IV + 1]; double hw[R_FV + 1];
        for (int i = 0; i < 4; i++) cells[i] = c->rg.cells[i];
        long mask = 0;
        for (int i = 0; i < nit; i++) if (item[i * R_ITEM] == 1 && item[i * R_ITEM + 1] == op) mask = item[i * R_ITEM + 2];
        for (int i = 0; i < na; i++) if (mask >> i & 1) {
            const int h = c->rg.holds[i];                       /* the program's array that stands in place i now */
            if ((rc = get(c->rg.at[h], g_stage + sat[h], (size_t)arr[2 * h + 1])) != 0) goto out;
            hb[i] = g_stage + sat[h] - arr[2 * h];
        }
        memcpy(hv, c->rg.iv, sizeof c->rg.iv); memcpy(hw, c->rg.fv, sizeof c->rg.fv);
        const long r = host(op, hb, hv, hw, t, cells);
        memcpy(c->rg.iv, hv, sizeof c->rg.iv); memcpy(c->rg.fv, hw, sizeof c->rg.fv);
        c->rc = (int)r;
        rc = ask(C_CONTINUE, most);
    }
    if (rc == GPUCC_RT_NAN) g_nan_seen++;
    if (rc == GPUCC_RT_OUTSIDE && nnever < 64) { never[nnever].code = code; never[nnever++].id = D[8]; }     /* it would happen again */
    if (rc != 0) goto out;
    tm[1] = now_ms() - at0 - tm[0];
    /* Everything comes here first; the program's arrays are written only when every copy has arrived, and
     * of them only the elements the nests store. */
    for (int i = 0; i < na; i++) if (written[i] && (rc = get(c->rg.at[i], g_stage + sat[i], (size_t)arr[2 * i + 1])) != 0) goto out;
    for (int b = 0; b < nb; b++) for (int i = 0; i < na; i++) {
        const long* q = box + b * R_BOX;
        if (!c->rg.role[i][q[0]] || (i != q[0] && !((i == sa || i == sb) && (q[0] == sa || q[0] == sb)))) continue;
        const char* from = g_stage + sat[i] - arr[2 * i];
        for (long x = 0; x < q[3]; x++) for (long y = 0; y < q[5]; y++) for (long z = 0; z < q[7]; z++) {
            long o = q[1] + x * q[4] + y * q[6] + z * q[8], n = q[2];
            if (!q[9]) { memcpy((char*)P[i] + o, from + o, (size_t)n); continue; }
            /* stores under a condition: those that changed something, of the elements that exist */
            if (o < arr[2 * i]) { n -= arr[2 * i] - o; o = arr[2 * i]; }
            if (o + n > arr[2 * i] + arr[2 * i + 1]) n = arr[2 * i] + arr[2 * i + 1] - o;
            if (n > 0) store_changed((unsigned char*)P[i] + o, (const unsigned char*)from + o, (const unsigned char*)was + snap[i] - arr[2 * i] + o, (size_t)n);
        }
    }
    memcpy(V, c->rg.iv, (size_t)ni * sizeof *V);
    memcpy(W, c->rg.fv, (size_t)nf * sizeof *W);
    V[ni] = *done = c->rg.steps;
    tm[2] = now_ms() - at0 - tm[0] - tm[1];
out:
    tidy(rc, total);
    if (g_verbose >= 2 && c && c->note[0] && rc != 0) fprintf(stderr, "gpucc-offload: %s\n", c->note);
    free(was);
    pthread_mutex_unlock(&g_lock);
    return rc;
}

const long* gpucc_rt_region(const void* code, long len, void* const* P, const long* D, const double* F, long* V, double* W, long (*host)(long, void* const*, long*, double*, long, const long*)) {
    static __thread long left[64 + R_FV];
    const int e = errno;
    double tm[3] = { 0, 0, 0 };
    long s = D[6];
    const int rc = region_impl(code, len, P, D, F, V, W, host, tm, &s);
    gpucc_rt_count(rc == 0);
    if (g_verbose) fprintf(stderr, "gpucc-offload: time loop %ld, %ld steps of %ld nest(s): %s\n", D[8], s, D[1], rc == 0 ? "ran on the GPU" : why(rc));
    if (g_verbose >= 2 && rc == 0) fprintf(stderr, "gpucc-offload: start and to GPU %.2f ms, steps %.2f ms, back %.2f ms (estimates for the steps: CPU %.2f, GPU %.2f and %.2f on the host)\n", tm[0], tm[1], tm[2],
                                          (double)s * F[0] / 1e6, (double)s * (F[1] + (double)D[1] * GPU_NS_LAUNCH) / 1e6, (double)s * F[2] / 1e6);
    errno = e;
    if (rc != 0) return NULL;
    memcpy(left, V, ((size_t)D[3] + 1) * sizeof *V);
    memcpy(left + 64, W, (size_t)D[4] * sizeof *W);
    return left;
}

void gpucc_rt_stats(unsigned long* offloaded, unsigned long* refused) {
    if (offloaded) *offloaded = __atomic_load_n(&g_n_ok, __ATOMIC_RELAXED);
    if (refused) *refused = __atomic_load_n(&g_n_refused, __ATOMIC_RELAXED);
}
