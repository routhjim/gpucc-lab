/* Run-time library of -fidle-cores (docs/idle-cores.md): lets other, idle cores take calls that the compiler has proven
   to write nothing outside their own frame.

   The thread that enters a region offers calls by putting them on a small queue (gpucc_ic_push) and does the last one of
   each group itself. A helper takes the OLDEST call that has been waiting for at least GPUCC_IDLE_MIN_US: the
   owner has then been busy with its sibling for that long, which is the size test. What nobody took the
   owner takes back in gpucc_ic_join and does itself, so an absent or late helper costs nothing but the queue operations.

   Environment of the program: GPUCC_IDLE=0 switches it off, GPUCC_IDLE_HELPERS=n sets the most helpers (default 3,
   0 = off, at most 7), GPUCC_IDLE_MIN_US=n the size test (default 2), GPUCC_IDLE_VERBOSE=1 a summary at exit. For tests:
   GPUCC_IDLE_ANYCORE=1 takes helpers without looking for idle cores.

   Plain execution, for good or for the moment, whenever: a signal handler is installed (it could jump out of a region
   or see another thread), the stack limit is unlimited, another thread is in a region, no physical core is idle, the affinity
   mask or CPU quota leaves none, or a thread cannot be started. */
#define _GNU_SOURCE
#include "gpucc_idle.h"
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
#include <sys/resource.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#define LOAD(p) __atomic_load_n(&(p), __ATOMIC_ACQUIRE)
#define PEEK(p) __atomic_load_n(&(p), __ATOMIC_RELAXED)
#define SET(p, v) __atomic_store_n(&(p), (v), __ATOMIC_RELEASE)
#define POKE(p, v) __atomic_store_n(&(p), (v), __ATOMIC_RELAXED)
#define PAUSE() __builtin_ia32_pause()

enum { MAXH = 7, RING = 64, DEPTH0 = 6, DEPTH_MAX = 10, NCPU = 1024 };

/* what gpucc_ic_job.w holds */
enum { W_DONE, W_THIEF, W_ERRNO0, W_ERRNO, W_FLAGS, W_QUEUED };

typedef struct gpucc_ic_job job;
/* One queue per thread: 0 is the thread inside the region, the others the helpers. The owner works at `bot`, thieves at `top`. */
static struct { _Alignas(128) long top; _Alignas(64) long bot, count; job *a[RING]; long id[RING]; } Q[MAXH + 1];   /* id: tells two jobs in the same place apart */
static _Thread_local int me = -1;                      /* my queue, -1 outside */

static _Alignas(128) struct {
    int busy;                                          /* a region is running */
    int cpu;                                           /* where its thread was when it woke the helpers */
    unsigned csr, x87;                                 /* its floating-point control settings */
    int woken; long t0, forks;
} R;
static int ready, off, handlers, max_helpers, any_core, verbose; static long min_ns;
static _Alignas(128) int seq; static int sleepers, started; static long last_end, retry_at;   /* retry_at: no new helpers before this time */
static long n_regions, n_forks, n_taken, n_aside; static const char *why = "";

static long now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1000000000L + t.tv_nsec; }
static unsigned getcsr(void) { unsigned v; __asm__ volatile("stmxcsr %0" : "=m"(v)); return v; }
static void setcsr(unsigned v) { __asm__ volatile("ldmxcsr %0" : : "m"(v)); }
static unsigned getx87(void) { unsigned short v; __asm__ volatile("fnstcw %0" : "=m"(v)); return v; }
static void setx87(unsigned c) { unsigned short v = (unsigned short)c; __asm__ volatile("fldcw %0" : : "m"(v)); }
static unsigned x87flags(void) { unsigned short v; __asm__ volatile("fnstsw %0" : "=am"(v)); return v & 0x3f; }

/* ---- signal handlers: any handler at all means plain execution ---- */

extern int __sigaction(int, const struct sigaction *, struct sigaction *);
static void caught(void)
{
    __atomic_store_n(&handlers, 1, __ATOMIC_SEQ_CST);
    while (me < 0 && __atomic_load_n(&R.busy, __ATOMIC_SEQ_CST)) PAUSE();      /* another thread is in a region: let it finish first */
}
#ifndef __SANITIZE_THREAD__                             /* (ThreadSanitizer has handlers of its own) */
int sigaction(int s, const struct sigaction *n, struct sigaction *o)
{
    if (n && n->sa_handler != SIG_DFL && n->sa_handler != SIG_IGN) caught();
    return __sigaction(s, n, o);
}
extern __sighandler_t ssignal(int, __sighandler_t), sysv_signal(int, __sighandler_t);          /* glibc's other names for the two */
__sighandler_t signal(int s, __sighandler_t h) { if (h != SIG_DFL && h != SIG_IGN) caught(); return ssignal(s, h); }
__sighandler_t __sysv_signal(int s, __sighandler_t h) { if (h != SIG_DFL && h != SIG_IGN) caught(); return sysv_signal(s, h); }
#endif
static int read_file(const char *p, char *b, int n) { int f = open(p, O_RDONLY | O_CLOEXEC); if (f < 0) return 0; long r = 0, k; while (r < n - 1 && (k = read(f, b + r, n - 1 - r)) > 0) r += k; close(f); b[r] = 0; return (int)r; }
static int kernel_has_handlers(void)                   /* those that came in another way (sigset, a raw system call) */
{
#ifdef __SANITIZE_THREAD__
    return 0;
#endif
    char b[4096]; if (!read_file("/proc/self/status", b, sizeof b)) return 1;
    char *p = strstr(b, "SigCgt:"); if (!p) return 1;
    return (strtoull(p + 7, 0, 16) & ~(3ull << 31)) != 0;                      /* 32 and 33 belong to glibc */
}

/* ---- queue ---- */

static int take_back(int q, job *j)                    /* 1: nobody has it. Only the last job pushed is ever asked for. */
{
    long b = PEEK(Q[q].bot) - 1; __atomic_exchange_n(&Q[q].bot, b, __ATOMIC_SEQ_CST);
    long t = __atomic_load_n(&Q[q].top, __ATOMIC_SEQ_CST); (void)j;
    if (t < b) return 1;
    int ok = t == b && __atomic_compare_exchange_n(&Q[q].top, &t, t + 1, 0, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED);
    POKE(Q[q].bot, b + 1); return ok;
}

/* Take the oldest job of queue q if it has been the oldest for min_ns. *seen, *since: what this thread saw there last. */
static job *steal(int q, long *seen, long *since)
{
    long t = __atomic_load_n(&Q[q].top, __ATOMIC_SEQ_CST);
    if (t >= __atomic_load_n(&Q[q].bot, __ATOMIC_SEQ_CST)) { *seen = -1; return 0; }
    job *j = PEEK(Q[q].a[t % RING]);
    if (min_ns) { long c = now(); long id = PEEK(Q[q].id[t % RING]); if (*seen != id) { *seen = id; *since = c; return 0; } if (c - *since < min_ns) return 0; }
    *seen = -1;
    return __atomic_compare_exchange_n(&Q[q].top, &t, t + 1, 0, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED) ? j : 0;
}

/* Run somebody else's job under his floating-point settings; errno and the exception flags go back with the result. */
static void run_stolen(job *j)
{
    SET(j->w[W_THIEF], me + 1); __atomic_fetch_add(&n_taken, 1, __ATOMIC_RELAXED);
    unsigned c = getcsr(), x = getx87(); int e = errno;
    __asm__ volatile("fnclex"); setx87(R.x87); setcsr(R.csr & ~0x3fu); errno = 0;
    j->f(j);
    j->w[W_ERRNO] = errno; j->w[W_FLAGS] = (getcsr() & 0x3f) | x87flags();
    __asm__ volatile("fnclex"); setx87(x); setcsr(c); errno = e;
    SET(j->w[W_DONE], 1);
}

static void start_helpers(void);
static void wake(void)
{
    R.cpu = sched_getcpu(); R.woken = 1;
    if (!PEEK(started)) { start_helpers(); return; }
    __atomic_fetch_add(&seq, 1, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&sleepers, __ATOMIC_SEQ_CST)) { int e = errno; syscall(SYS_futex, &seq, FUTEX_WAKE_PRIVATE, INT_MAX, 0, 0, 0); errno = e; }
}

void gpucc_ic_push(job *j)
{
    long b = PEEK(Q[me].bot); 
    j->w[W_DONE] = 0; j->w[W_THIEF] = 0; j->w[W_ERRNO0] = errno; errno = 0;
    if (me == 0) { n_forks++; R.forks++; if (!R.woken && now() - R.t0 > 20000) wake(); }
    if ((j->w[W_QUEUED] = b - LOAD(Q[me].top) < RING - 1)) { POKE(Q[me].a[b % RING], j); POKE(Q[me].id[b % RING], ++Q[me].count); SET(Q[me].bot, b + 1); }
}

void gpucc_ic_join(job *j)
{
    int late = errno;                                  /* set by a call that comes after this one in the program */
    if (!j->w[W_QUEUED] || take_back(me, j)) { errno = 0; j->f(j); j->w[W_ERRNO] = errno; }
    else {                                             /* while the thief works, help with what he has queued: parts of the same call */
        long seen = -1, since = 0;
        while (!LOAD(j->w[W_DONE])) { int q = (int)LOAD(j->w[W_THIEF]) - 1; job *k = q >= 0 ? steal(q, &seen, &since) : 0; if (k) run_stolen(k); else PAUSE(); }
        if (j->w[W_FLAGS]) setcsr(getcsr() | (unsigned)j->w[W_FLAGS]);
    }
    errno = late ? late : j->w[W_ERRNO] ? (int)j->w[W_ERRNO] : (int)j->w[W_ERRNO0];
}

/* ---- regions ---- */

static void in_child(void);
static void summary(void)
{
    fprintf(stderr, "gpucc-idle: %ld regions, %ld calls offered, %ld taken by helpers, %ld withdrawals%s%s\n", n_regions, n_forks, PEEK(n_taken), PEEK(n_aside), *why ? "; plain: " : "", why);
}
static long env(const char *n, long d) { const char *s = secure_getenv(n); return s && *s ? atol(s) : d; }
static int setup(void)
{
    struct rlimit l; long h = env("GPUCC_IDLE_HELPERS", 3);
    any_core = env("GPUCC_IDLE_ANYCORE", 0) != 0; min_ns = env("GPUCC_IDLE_MIN_US", 2) * 1000; if (min_ns < 0) min_ns = 0;
    max_helpers = h < 0 ? 0 : h > MAXH ? MAXH : (int)h; verbose = env("GPUCC_IDLE_VERBOSE", 0) != 0;
    if (!env("GPUCC_IDLE", 1) || !max_helpers) off = 1, why = "switched off";
    else if (getrlimit(RLIMIT_STACK, &l) || l.rlim_cur == RLIM_INFINITY) off = 1, why = "no stack limit to copy";
    else if (kernel_has_handlers()) handlers = 1;
    if (!off) pthread_atfork(0, 0, in_child);
    if (verbose) atexit(summary);
    SET(ready, 1); return 0;
}

int gpucc_ic_enter(struct gpucc_ic_site *s)
{
    if (me >= 0) return 0;                             /* already inside, or a helper */
    int free_ = 0; if (!__atomic_compare_exchange_n(&R.busy, &free_, 1, 0, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED)) return 0;
    if (!ready) { int e = errno; setup(); errno = e; }
    if (off || __atomic_load_n(&handlers, __ATOMIC_SEQ_CST)) { if (!off) why = "a signal handler is installed"; s->skip = off ? LONG_MAX : 1L << 20; __atomic_store_n(&R.busy, 0, __ATOMIC_SEQ_CST); return 0; }
    if (!s->depth) s->depth = DEPTH0;
    me = 0; n_regions++; R.csr = getcsr(); R.x87 = getx87(); R.forks = 0; R.woken = 0; R.t0 = now();
    if (s->ns > 20000) wake();
    return (int)s->depth;
}

void gpucc_ic_leave(struct gpucc_ic_site *s)
{
    long c = now(), t = c - R.t0, part = t / (R.forks + 1);
    me = -1; POKE(last_end, c); __atomic_store_n(&R.busy, 0, __ATOMIC_SEQ_CST);
    /* What this place in the program learned: how long it takes, and how deep it is worth cutting. */
    s->ns = s->ns ? (s->ns * 3 + t) / 4 : t;
    if (min_ns && t < 4 * min_ns) { if (s->small < 14) s->small++; s->skip = 16L << s->small; if (s->depth > 1) s->depth--; }
    else { s->small = 0; if (min_ns && part < min_ns && s->depth > 1) s->depth--; else if (part > 16 * min_ns && s->depth < DEPTH_MAX) s->depth++; }
}

/* ---- helpers ---- */

static int cpu_list(const char *fmt, int cpu, int *out, int max)               /* "0-7,16-23" */
{
    char p[128], b[512]; int n = 0; snprintf(p, sizeof p, fmt, cpu); if (!read_file(p, b, sizeof b)) return 0;
    for (char *s = b; *s >= '0' && *s <= '9';) {
        long a = strtol(s, &s, 10), z = a; if (*s == '-') z = strtol(s + 1, &s, 10);
        for (; a <= z && n < max; a++) out[n++] = (int)a;
        if (*s == ',') s++;
    }
    return n;
}
static int siblings(int cpu, int *out) { int n = cpu_list("/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", cpu, out, 16); if (!n) out[n++] = cpu; return n; }
typedef struct { long t, cpu, busy[NCPU], idle[NCPU]; int n; char text[NCPU * 128]; } look;
static long cputime(void) { struct timespec t; clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t); return t.tv_sec * 1000000000L + t.tv_nsec; }
static void look_now(look *l)
{
    l->n = 0; l->text[0] = 0; read_file("/proc/stat", l->text, sizeof l->text);
    for (char *s = strchr(l->text, '\n'); s && !strncmp(s + 1, "cpu", 3); s = strchr(s + 1, '\n')) {
        long v[7]; char *q = s + 4; long c = strtol(q, &q, 10); for (int i = 0; i < 7; i++) v[i] = strtol(q, &q, 10);
        if (c < 0 || c >= NCPU) break;
        l->busy[c] = v[0] + v[1] + v[2] + v[5] + v[6]; l->idle[c] = v[3] + v[4]; if (c >= l->n) l->n = (int)c + 1;
    }
    l->t = now(); l->cpu = cputime();
}
static int busy_cpu(const look *a, const look *b, int c) { if (c >= a->n || c >= b->n) return 1; long x = b->busy[c] - a->busy[c], i = b->idle[c] - a->idle[c]; return x * 5 > x + i || x + i <= 0; }

static pthread_mutex_t choose = PTHREAD_MUTEX_INITIALIZER; static int core_of[MAXH + 1];   /* CPU + 1 of each helper, 0: none */
static int find_core(int h, const cpu_set_t *may, const look *a, const look *b)            /* an idle physical core, first on the program's own chiplet */
{
    int home = PEEK(R.cpu), near[256], sib[16], pick = -1, nn = cpu_list("/sys/devices/system/cpu/cpu%d/cache/index3/shared_cpu_list", home, near, 256);
    pthread_mutex_lock(&choose); core_of[h] = 0;
    for (int pass = 0; pass < 2 && pick < 0; pass++) for (int c = 0; c < b->n && pick < 0; c++) {
        int is_near = 0; for (int i = 0; i < nn; i++) is_near |= near[i] == c;
        if (is_near == pass || !CPU_ISSET(c, may)) continue;
        int k = siblings(c, sib), ok = 1;
        for (int i = 0; i < k; i++) { ok &= sib[i] != home && !busy_cpu(a, b, sib[i]); for (int o = 1; o <= MAXH; o++) ok &= core_of[o] != sib[i] + 1; }
        if (ok) pick = c;
    }
    if (pick >= 0) core_of[h] = pick + 1;
    pthread_mutex_unlock(&choose); return pick;
}
static int quota(void)                                 /* CPUs the control group may use, rounded down */
{
    char b[4096], p[4300], v[64]; long q, per; if (!read_file("/proc/self/cgroup", b, sizeof b)) return INT_MAX;
    char *s = strstr(b, "0::/"); if (!s) return INT_MAX;
    s += 3; s[strcspn(s, "\n")] = 0; int best = INT_MAX;
    for (;;) {
        snprintf(p, sizeof p, "/sys/fs/cgroup%s/cpu.max", s);
        if (read_file(p, v, sizeof v) && sscanf(v, "%ld %ld", &q, &per) == 2 && per > 0 && q / per < best) best = (int)(q / per);
        char *e = strrchr(s, '/'); if (!e) return best;
        *e = 0; if (!*s) return best;
    }
}

static void in_child(void)                             /* after fork() only the calling thread is left */
{
    memset(Q, 0, sizeof Q); memset(&R, 0, sizeof R); memset(core_of, 0, sizeof core_of); sleepers = started = 0; retry_at = 0; me = -1; pthread_mutex_init(&choose, 0);
}
static int naps(long ns, int s)                        /* sleep until woken; 1: nothing happened for that long */
{
    struct timespec t = { ns / 1000000000L, ns % 1000000000L };
    __atomic_fetch_add(&sleepers, 1, __ATOMIC_SEQ_CST);
    long r = __atomic_load_n(&seq, __ATOMIC_SEQ_CST) == s ? syscall(SYS_futex, &seq, FUTEX_WAIT_PRIVATE, s, &t, 0, 0) : 0; int e = errno;
    __atomic_fetch_sub(&sleepers, 1, __ATOMIC_SEQ_CST);
    return r < 0 && e == ETIMEDOUT;
}

static void *helper(void *x)
{
    int h = (int)(intptr_t)x, have = any_core, sib[16]; long seen[MAXH + 1], since[MAXH + 1]; cpu_set_t may;
    look *a = malloc(sizeof *a * 2), *b = a + 1; me = h; memset(seen, -1, sizeof seen); memset(since, 0, sizeof since);
    if (!a || sched_getaffinity(0, sizeof may, &may)) goto out;
    int room = CPU_COUNT(&may) - 1, qt = quota() - 1; if (!any_core && h > (room < qt ? room : qt)) goto out;
    if (have) look_now(a);
    for (;;) {
        int s = PEEK(seq); long c = now();
        if (!__atomic_load_n(&R.busy, __ATOMIC_SEQ_CST) && c - PEEK(last_end) > 50000) {   /* no region for a while: sleep, after 2 s leave for good (the process may be waiting for its last thread) */
            if (naps(2000000000L, s)) break;
            if (have) look_now(a);
            continue;
        }
        if (!have) {                                   /* watch the machine for 10 ms, asleep, and choose a core */
            look_now(a); usleep(10000); look_now(b); int p = find_core(h, &may, a, b);
            if (p < 0) { usleep(40000); continue; }
            cpu_set_t one; CPU_ZERO(&one); CPU_SET(p, &one); if (sched_setaffinity(0, sizeof one, &one)) break;
            have = 1; look_now(a); continue;
        }
        if (!any_core && c - a->t > 10000000) {        /* every 10 ms: does somebody else want this core? */
            look_now(b); int cpu = sched_getcpu(), k = siblings(cpu, sib), bad = (b->cpu - a->cpu) * 10 < (b->t - a->t) * 8;
            for (int i = 0; i < k; i++) if (sib[i] != cpu) { long y = b->busy[sib[i]] - a->busy[sib[i]], z = b->idle[sib[i]] - a->idle[sib[i]]; bad |= y * 2 > y + z; }
            if (bad) { have = 0; pthread_mutex_lock(&choose); core_of[h] = 0; pthread_mutex_unlock(&choose); __atomic_fetch_add(&n_aside, 1, __ATOMIC_RELAXED); sched_setaffinity(0, sizeof may, &may); continue; }
            memcpy(a, b, sizeof *a);
        }
        job *j = 0;
        for (int q = 0; q <= MAXH && !j; q++) if (q != h) j = steal(q, &seen[q], &since[q]);
        if (j) run_stolen(j); else for (int i = 0; i < 8; i++) PAUSE();
    }
out:
    free(a); pthread_mutex_lock(&choose); core_of[h] = 0; pthread_mutex_unlock(&choose);
    __atomic_fetch_sub(&started, 1, __ATOMIC_SEQ_CST);
    return 0;
}

static void start_helpers(void)
{
    int e = errno; struct rlimit l; pthread_attr_t a; sigset_t all, was; pthread_t t;
    if (R.t0 < retry_at) return;
    retry_at = R.t0 + 1000000000L;
    if (getrlimit(RLIMIT_STACK, &l) || l.rlim_cur == RLIM_INFINITY) { why = "no stack limit to copy"; return; }
    pthread_attr_init(&a); pthread_attr_setdetachstate(&a, PTHREAD_CREATE_DETACHED);
    pthread_attr_setstacksize(&a, ((l.rlim_cur + 65535) & ~65535ul) + (1ul << 20));
    sigfillset(&all); pthread_sigmask(SIG_SETMASK, &all, &was);               /* signals sent to the process stay with the program's threads */
    for (int h = 1; h <= max_helpers; h++) {
        __atomic_fetch_add(&started, 1, __ATOMIC_SEQ_CST);
        if (pthread_create(&t, &a, helper, (void *)(intptr_t)h)) { __atomic_fetch_sub(&started, 1, __ATOMIC_SEQ_CST); why = "a thread could not be started"; break; }
    }
    pthread_sigmask(SIG_SETMASK, &was, 0); pthread_attr_destroy(&a); errno = e;
}
