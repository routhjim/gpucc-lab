/* -fidle-cores: situations at run time. usage: runtime <case>; prints results that do not depend on helpers. */
#define _GNU_SOURCE
#include <pthread.h>
#include <setjmp.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <unistd.h>
typedef struct node { struct node *l, *r; long v; } node;
static node *mk(int d, unsigned *s) { node *n; if (!d) return 0; n = malloc(sizeof *n); *s ^= *s << 13; *s ^= *s >> 17; *s ^= *s << 5; n->v = *s % 1000; n->l = mk(d - 1, s); n->r = mk(d - 1, s); return n; }
static long sum(const node *t, int k) { long a, b; if (!t) return k; a = sum(t->l, k + 1); b = sum(t->r, k ^ 3); return (a ^ b << 1) + t->v; }
static long work(const node *t, int n) { long s = 0; for (int i = 0; i < n; i++) s = s * 31 + sum(t, i); return s; }
static sigjmp_buf jb; static volatile sig_atomic_t hits;
static void jump(int s) { hits++; siglongjmp(jb, s); }
static void count(int s) { (void)s; hits++; }
static const node *T; static long res[4];
static void *thr(void *x) { long i = (long)x; res[i] = work(T, 30 + (int)i); return 0; }
static void *late(void *x) { usleep(200000); printf("late %ld\n", work(x, 10)); fflush(stdout); return 0; }
static void bye(void) { printf("bye %ld\n", work(T, 3)); }

int main(int c, char **v)
{
    unsigned s = 11; node *t = mk(17, &s); const char *m = c > 1 ? v[1] : "plain"; T = t;
    if (!strcmp(m, "plain")) printf("%ld\n", work(t, 60));
    else if (!strcmp(m, "small")) { unsigned long x = 0; for (int i = 0; i < 3000000; i++) x = x * 3 + (unsigned long)sum(t->l->l->l->l->l->l->l->l->l->l->l->l->l->l, i & 7); printf("%lu\n", x); }   /* 7 nodes at a time */
    else if (!strcmp(m, "handler")) { signal(SIGUSR1, count); long a = work(t, 20); raise(SIGUSR1); printf("%ld %d\n", a, (int)hits); }
    else if (!strcmp(m, "jump")) {     /* a timer whose handler leaves the computation again and again, after helpers have been at work */
        long a = work(t, 40); struct sigaction n; memset(&n, 0, sizeof n); n.sa_handler = jump; sigaction(SIGALRM, &n, 0);
        volatile int left = 0; for (volatile int i = 0; i < 30; i++) { if (sigsetjmp(jb, 1)) { left++; continue; } struct itimerval it = { { 0, 0 }, { 0, 3000 } }; setitimer(ITIMER_REAL, &it, 0); a = work(t, 1000000); }
        a = work(t, 40); printf("%ld %d %d\n", a, left, (int)hits);
    }
    else if (!strcmp(m, "ignored")) { signal(SIGPIPE, SIG_IGN); signal(SIGINT, SIG_DFL); printf("%ld\n", work(t, 60)); }
    else if (!strcmp(m, "fork")) {
        long a = work(t, 30); fflush(stdout); int st = 0;
        for (int i = 0; i < 4; i++) { pid_t p = fork(); if (!p) { printf("child %d %ld\n", i, work(t, 30 + i)); fflush(stdout); _exit(i); } waitpid(p, &st, 0); a += WEXITSTATUS(st) + (WIFSIGNALED(st) ? 1000 : 0); a += work(t, 5); }
        printf("%ld\n", a);
    }
    else if (!strcmp(m, "threads")) { pthread_t p[4]; for (long i = 0; i < 4; i++) pthread_create(&p[i], 0, thr, (void *)i); for (int i = 0; i < 4; i++) pthread_join(p[i], 0); printf("%ld %ld %ld %ld\n", res[0], res[1], res[2], res[3]); }
    else if (!strcmp(m, "deep")) {     /* a tree that is nearly a list: 40,000 frames, on a helper's stack too */
        node *top = 0; for (int i = 0; i < 40000; i++) { node *n = malloc(sizeof *n); n->v = i; n->l = i % 2 ? top : t->l->l->l->l->l->l->l->l->l->l; n->r = i % 2 ? t->r->r->r->r->r->r->r->r->r->r : top; top = n; }
        node a = { top, top, 1 }, b = { &a, &a, 2 }; printf("%ld\n", work(&b, 20));
    }
    else if (!strcmp(m, "mainexit")) { pthread_t p; printf("%ld\n", work(t, 30)); fflush(stdout); pthread_create(&p, 0, late, t); pthread_exit(0); }
    else if (!strcmp(m, "exit")) { atexit(bye); printf("%ld\n", work(t, 30)); exit(5); }
    else if (!strcmp(m, "crash")) { node bad = { (node *)16, t, 0 }; long a = work(t, 40); printf("%ld\n", a); fflush(stdout); node top = { t, &bad, 0 }; printf("%ld\n", work(&top, 1)); }   /* the program dies of SIGSEGV either way */
    return 0;
}
