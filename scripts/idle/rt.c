#define _GNU_SOURCE
#include "rt.h"
#define IH_PAUSE() __builtin_ia32_pause()
#include <errno.h>
#include <fcntl.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

enum { IDLE, RESERVED, POSTED, RUNNING, DONE };
static struct slot { _Alignas(128) int st; int sleeping, off; ih_fn *f; void *a; int cpu; } S[8];
int ih_n;
static __thread int tid;
static long spin_ns = 50000;
static pthread_t th[8];

int ih_tid(void) { return tid; }
static long now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1000000000L + t.tv_nsec; }
static void pin(int c) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(c, &s); sched_setaffinity(0, sizeof s, &s); }

/* IH_WATCH=1: the helper itself finds out whether its core is free, so the main thread only ever reads the slot.
   Every 10 ms it compares its CPU time with the clock (somebody else runs on this CPU) and reads the SMT sibling's
   ticks from /proc/stat (35 us, spent on the helper's core). Either takes the slot out of service until a 30 ms look
   while asleep finds CPU and sibling idle. */
static int watch;
static int rdbusy(long *busy, long *idle);
static int rdlist(const char *fmt, int cpu, int *out);
typedef struct { long t, cpu, busy[1024], idle[1024]; int own, sib; } look;
static long cputime(void) { struct timespec t; clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t); return t.tv_sec * 1000000000L + t.tv_nsec; }
static void look_now(look *l) { l->own = sched_getcpu(); rdbusy(l->busy, l->idle); l->t = now(); l->cpu = cputime(); }
static int taken(look *l, look *n, int asleep)
{
    look_now(n); int bad = 0, q[64], k = rdlist("/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", n->own, q);
    if (!asleep) bad = (n->cpu - l->cpu) * 10 < (n->t - l->t) * 8;
    for (int i = 0; i < k; i++) if (q[i] != n->own || asleep) { long b = n->busy[q[i]] - l->busy[q[i]], d = n->idle[q[i]] - l->idle[q[i]]; bad |= b * 2 > b + d; }
    return bad;
}
static void check(struct slot *s, look *l, look *n)
{
    if (!taken(l, n, 0)) { *l = *n; return; }
    __atomic_store_n(&s->off, 1, __ATOMIC_SEQ_CST);      /* no new work; what is already posted the caller takes back in ih_join */
    do { look_now(l); usleep(30000); } while (taken(l, n, 1));
    __atomic_store_n(&s->off, 0, __ATOMIC_RELEASE); look_now(l);
}

static void *helper(void *x)
{
    struct slot *s = x; tid = (int)(s - S) + 1;
    if (s->cpu >= 0) pin(s->cpu);
    static __thread look l[1], n[1]; if (watch) look_now(l);
    for (;;) {
        long t0 = 0;
        for (unsigned i = 1; __atomic_load_n(&s->st, __ATOMIC_ACQUIRE) != POSTED; i++) {
            IH_PAUSE();
            if (i % 64) continue;
            long t = now(); if (!t0) t0 = t;
            if (watch && t - l->t > 10000000) { check(s, l, n); t0 = 0; continue; }
            if (t - t0 < spin_ns) continue;
            __atomic_store_n(&s->sleeping, 1, __ATOMIC_SEQ_CST);
            int v = __atomic_load_n(&s->st, __ATOMIC_SEQ_CST);
            if (v != POSTED) syscall(SYS_futex, &s->st, FUTEX_WAIT_PRIVATE, v, 0, 0, 0);
            __atomic_store_n(&s->sleeping, 0, __ATOMIC_SEQ_CST); t0 = 0; if (watch) look_now(l);
        }
        int e = POSTED;
        if (!__atomic_compare_exchange_n(&s->st, &e, RUNNING, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) continue;
        s->f(s->a);
        __atomic_store_n(&s->st, DONE, __ATOMIC_RELEASE);
        if (watch && now() - l->t > 10000000) while (__atomic_load_n(&s->st, __ATOMIC_ACQUIRE) == DONE) IH_PAUSE();   /* let the main thread collect, then look */
        if (watch && now() - l->t > 10000000) check(s, l, n);
    }
    return 0;
}

int ih_fork(ih_fn *f, void *a)
{
    for (int k = 0; k < ih_n; k++) {
        int e = IDLE;
        if (__atomic_load_n(&S[k].st, __ATOMIC_RELAXED) != IDLE || __atomic_load_n(&S[k].off, __ATOMIC_RELAXED)) continue;
        if (!__atomic_compare_exchange_n(&S[k].st, &e, RESERVED, 0, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) continue;
        S[k].f = f; S[k].a = a;
        __atomic_store_n(&S[k].st, POSTED, __ATOMIC_SEQ_CST);
        if (__atomic_load_n(&S[k].sleeping, __ATOMIC_SEQ_CST)) syscall(SYS_futex, &S[k].st, FUTEX_WAKE_PRIVATE, 1, 0, 0, 0);
        return k;
    }
    return -1;
}

int ih_join(int k)
{
    int e = POSTED;
    if (__atomic_compare_exchange_n(&S[k].st, &e, IDLE, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) return 0;
    while (__atomic_load_n(&S[k].st, __ATOMIC_ACQUIRE) != DONE) IH_PAUSE();
    __atomic_store_n(&S[k].st, IDLE, __ATOMIC_RELEASE);
    return 1;
}

void ih_pause(void) { IH_PAUSE(); }
long ih_claim_by(long *p, long at, long n)
{
    long v = __atomic_load_n(p, __ATOMIC_RELAXED), w;
    do w = v > at ? v : at; while (!__atomic_compare_exchange_n(p, &v, w + n, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED));
    return w;
}
long ih_claim(long *p, long at) { return ih_claim_by(p, at, 1); }

struct loop { _Alignas(128) int next; int n; void (*f)(void *, int); void *ctx; };
static void drain(void *x)
{
    struct loop *l = x; int i;
    while ((i = __atomic_fetch_add(&l->next, 1, __ATOMIC_RELAXED)) < l->n) l->f(l->ctx, i);
}
void ih_for(int n, void (*f)(void *, int), void *ctx)
{
    struct loop l = { 0, n, f, ctx }; int s[8], m = 0;
    for (; m < ih_n && m < n - 1; m++) if ((s[m] = ih_fork(drain, &l)) < 0) break;
    drain(&l);
    while (m--) ih_join(s[m]);       /* a helper that never woke up is simply taken back */
}

/* ---- choosing cores: idle physical cores that share the L3 with the caller, never a sibling of a busy one ---- */
static int rdlist(const char *fmt, int cpu, int *out)   /* "0-7,16-23" */
{
    char p[128], b[256]; snprintf(p, sizeof p, fmt, cpu); int fd = open(p, O_RDONLY), n = 0; if (fd < 0) return 0;
    long r = read(fd, b, sizeof b - 1); close(fd); if (r <= 0) return 0; b[r] = 0;
    for (char *s = b; *s >= '0' && *s <= '9';) {
        int a = strtol(s, &s, 10), z = a; if (*s == '-') z = strtol(s + 1, &s, 10);
        for (; a <= z; a++) out[n++] = a;
        if (*s == ',') s++;
    }
    return n;
}
static int rdbusy(long *busy, long *idle)      /* USER_HZ ticks since boot, per CPU */
{
    static __thread char b[65536]; int fd = open("/proc/stat", O_RDONLY), n = 0; long r = 0, k;
    while ((k = read(fd, b + r, sizeof b - 1 - r)) > 0) r += k;
    close(fd); b[r] = 0;
    for (char *s = strchr(b, '\n'); s && !strncmp(s + 1, "cpu", 3); s = strchr(s + 1, '\n')) {
        long v[8]; char *q = s + 4; int c = strtol(q, &q, 10); for (int i = 0; i < 8; i++) v[i] = strtol(q, &q, 10);
        busy[c] = v[0] + v[1] + v[2] + v[5] + v[6]; idle[c] = v[3] + v[4]; if (c >= n) n = c + 1;
    }
    return n;
}
/* fills out[] with up to want idle cores; window_ms is how long to watch */
int ih_pick(int self, int want, int window_ms, int *out)
{
    long b0[1024], i0[1024], b1[1024], i1[1024]; int l3[1024], sib[64], n = 0;
    rdbusy(b0, i0); usleep(window_ms * 1000); rdbusy(b1, i1);
    int nl = rdlist("/sys/devices/system/cpu/cpu%d/cache/index3/shared_cpu_list", self, l3);
    char seen[1024] = { 0 }; int ns = rdlist("/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", self, sib);
    for (int i = 0; i < ns; i++) seen[sib[i]] = 1;
    for (int i = 0; i < nl && n < want; i++) {
        int c = l3[i]; if (seen[c]) continue;
        ns = rdlist("/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", c, sib); int ok = ns > 0;
        for (int j = 0; j < ns; j++) { long b = b1[sib[j]] - b0[sib[j]], d = i1[sib[j]] - i0[sib[j]]; seen[sib[j]] = 1; if (b * 10 > b + d) ok = 0; }
        if (ok) out[n++] = c;
    }
    return n;
}

static long mark_t;
void ih_mark(const char *name) { long t = now(); if (name) fprintf(stderr, "@%s %.6f\n", name, (t - mark_t) / 1e9); mark_t = now(); }

__attribute__((constructor)) void ih_init(void)
{
    static int once; if (once++) return;
    const char *h = getenv("IH_HELPERS"), *c = getenv("IH_CPUS"), *a = getenv("IH_AUTO"), *sp = getenv("IH_SPIN");
    int cpus[8], nc = 0, want = h ? atoi(h) : 0;
    if (want > 3) want = 3;
    watch = getenv("IH_WATCH") && atoi(getenv("IH_WATCH"));
    if (sp) spin_ns = atol(sp) * 1000;
    for (int i = 0; i < 8; i++) cpus[i] = -1;
    if (c) for (char *s = (char *)c; *s && nc < 8;) { cpus[nc++] = strtol(s, &s, 10); if (*s == ',') s++; }
    if (nc) pin(cpus[0]);
    if (a && want) {
        long t = now(); cpus[0] = sched_getcpu(); int k = ih_pick(cpus[0], want, atoi(a), cpus + 1);
        fprintf(stderr, "@pick %.6f\n@got %d\n", (now() - t) / 1e9, k); want = k;
    }
    for (int i = 0; i < want; i++) { S[i].cpu = cpus[i + 1]; if (pthread_create(&th[i], 0, helper, &S[i])) break; ih_n = i + 1; }
    ih_mark(0);
}
