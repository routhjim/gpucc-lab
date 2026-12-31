/* Can a read-ahead helper survive stale pointers? The main thread unmaps and overwrites memory while the helper chases
   pointers through it; a SIGSEGV or SIGBUS inside the helper's guarded region abandons that walk, any other goes to the
   program's own handler. usage: IH_HELPERS=1 IH_CPUS=6,5 IH_SPIN=100000 ./faults [rounds] */
#define _GNU_SOURCE
#include "rt.h"
#include <setjmp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e9 + t.tv_nsec; }
static __thread sigjmp_buf jb; static __thread volatile sig_atomic_t guarded; static struct sigaction old[2]; static long faults, walks, loops;
static void on_fault(int sig, siginfo_t *i, void *c)
{
    if (guarded) { guarded = 0; siglongjmp(jb, 1); }
    struct sigaction *o = &old[sig == SIGBUS];                       /* the program's own */
    if (o->sa_flags & SA_SIGINFO) o->sa_sigaction(sig, i, c); else if (o->sa_handler != SIG_DFL && o->sa_handler != SIG_IGN) o->sa_handler(sig); else { signal(sig, SIG_DFL); raise(sig); }
}
typedef struct node { struct node *next; long v[7]; } node; enum { PER = 512 };           /* 32 KB blocks */
static node *head; static long stop, sink;
static void walk(void *x)
{
    while (!IH_GET(stop)) {
        walks++; if (sigsetjmp(jb, 0)) { __atomic_fetch_add(&faults, 1, __ATOMIC_RELAXED); continue; }
        guarded = 1; __atomic_signal_fence(__ATOMIC_SEQ_CST); long n = 0;
        for (node *p = __atomic_load_n(&head, __ATOMIC_RELAXED); p; p = (node *)__atomic_load_n(&p->next, __ATOMIC_RELAXED)) { sink += p->v[0]; if (++n > 100000) { loops++; break; } }   /* a stale list can be a ring */
        __atomic_signal_fence(__ATOMIC_SEQ_CST); guarded = 0;
    }
}
int main(int c, char **v)
{
    int rounds = c > 1 ? atoi(v[1]) : 20000; struct sigaction a; memset(&a, 0, sizeof a); a.sa_sigaction = on_fault; a.sa_flags = SA_SIGINFO | SA_NODEFER;
    sigaction(SIGSEGV, &a, &old[0]); sigaction(SIGBUS, &a, &old[1]);
    int h = ih_fork(walk, 0); long bad = 0; uint64_t r = 88172645463325252ull;
    for (int i = 0; i < rounds; i++) {
        node *b = mmap(0, PER * sizeof(node), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); long want = 0, got = 0;
        for (int k = 0; k < PER; k++) { b[k].v[0] = k ^ i; want += k ^ i; __atomic_store_n(&b[k].next, k + 1 < PER ? &b[k + 1] : 0, __ATOMIC_RELAXED); }
        __atomic_store_n(&head, b, __ATOMIC_RELEASE);
        for (node *p = b; p; p = p->next) got += p->v[0];
        bad += got != want;
        r ^= r << 13; r ^= r >> 7; r ^= r << 17; if (i & 1) __atomic_store_n(&b[r % PER].next, (node *)(r << 3 & 0x7ffffffffff8), __ATOMIC_RELAXED);    /* garbage in place of a pointer */
        __atomic_store_n(&head, 0, __ATOMIC_RELAXED); munmap(b, PER * sizeof(node));
    }
    IH_PUB(stop, 1); if (h >= 0) ih_join(h);
    printf("helper %s: %d rounds, main thread wrong %ld, helper walks %ld, faults caught %ld, rings cut %ld\n", h >= 0 ? "ran" : "absent", rounds, bad, walks, faults, loops);
    for (int i = 0; i < 1000; i++) __builtin_prefetch((char *)(r + i * 4096));       /* never faults */
    long n = 20000; double t = now(); volatile long s = 0;
    for (volatile long i = 0; i < n; i++) if (!sigsetjmp(jb, 0)) { guarded = 1; s += *(volatile long *)8; }
    printf("one caught fault: %.0f ns\n", (now() - t) / n); (void)s;
    t = now(); for (volatile long i = 0; i < n * 100; i++) { if (!sigsetjmp(jb, 0)) { guarded = 1; guarded = 0; } } printf("entering a guarded region: %.1f ns\n", (now() - t) / n / 100);
    return bad != 0;
}
