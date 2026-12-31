/* Break-even of running a side of a branch on another core while its condition is still being computed.
   usage: IH_HELPERS=2 IH_CPUS=6,5,4 IH_SPIN=100000 ./branch            see docs/idle-cores.md
   The condition is a dependent chain of C ns, each side of the branch one of P ns. */
#include "rt.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e9 + t.tv_nsec; }
static double per_ns;
static __attribute__((noinline)) uint64_t chain(uint64_t x, long n, long *stop)
{
    for (long i = 0; i < n; i++) { x = x * 0x9E3779B97F4A7C15ull ^ x >> 29; if (stop && !(i & 63) && IH_GET(*stop)) break; }
    return x;
}
static uint64_t rnd(uint64_t *s) { *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17; return *s; }

/* one side of the branch: P ns of work that rewrites W bytes of `obj` */
enum { MAXW = 1 << 20 };
typedef struct { _Alignas(128) uint64_t in, out; long n, stop; int w; uint64_t *priv; } side;
static uint64_t obj[MAXW / 8], pv[2][MAXW / 8];
static void body(uint64_t *o, int w, uint64_t x) { for (int i = 0; i < w / 8; i++) o[i] = o[i] * 5 + x; }
static void run(void *p)
{
    side *s = p; if (s->w) memcpy(s->priv, obj, s->w);
    s->out = chain(s->in, s->n, &s->stop); if (s->w) body(s->priv, s->w, s->out);
}
static side A[2][2];

static double test(int mode, long C, long P, int w, double p, int N)
{
    uint64_t seed = 88172645463325252ull, x = 1; double t0 = now();
    for (int i = 0; i < N; i++) {
        int truth = (rnd(&seed) >> 11) * 0x1p-53 < p ? 0 : 1, slot[2] = { -1, -1 };
        for (int k = 0; k < mode; k++) { side *s = &A[k][i & 1]; s->in = x + k; s->n = P; s->stop = 0; s->w = w; s->priv = pv[k]; slot[k] = ih_fork(run, s); }
        uint64_t c = chain(x, C, 0); truth += c == 12345;                 /* the condition */
        for (int k = 0; k < mode; k++) if (k != truth) IH_PUB(A[k][i & 1].stop, 1);
        if (truth < mode && slot[truth] >= 0 && ih_join(slot[truth])) { x = A[truth][i & 1].out; if (w) memcpy(obj, pv[truth], w); }
        else { x = chain(x + truth, P, 0); if (w) body(obj, w, x); }
        for (int k = 0; k < mode; k++) if (k != truth && slot[k] >= 0) ih_join(slot[k]);
    }
    if (x == 42) puts("");
    return (now() - t0) / N;
}

/* a store log: what isolating arbitrary writes costs per access (no hardware transactions on this machine) */
typedef struct { uint64_t *a, v; } ent; static ent lg[8192]; static uint64_t *und[8192]; static int nund;
static inline ent *slot(uint64_t *a) { unsigned h = (uint32_t)((uintptr_t)a >> 3) * 0x9E3779B1u >> 19; while (lg[h].a && lg[h].a != a) h = (h + 1) & 8191; return &lg[h]; }
static __attribute__((noinline)) uint64_t acc_plain(uint64_t *o, int m, int n, uint64_t s) { uint64_t r = 0; for (int i = 0; i < n; i++) { uint64_t *q = &o[(s + i * 37) & (m - 1)]; r += *q; *q = r; } return r; }
static __attribute__((noinline)) uint64_t acc_log(uint64_t *o, int m, int n, uint64_t s)
{
    uint64_t r = 0; nund = 0;
    for (int i = 0; i < n; i++) { uint64_t *q = &o[(s + i * 37) & (m - 1)]; ent *e = slot(q); r += e->a ? e->v : *q; if (!e->a) { e->a = q; und[nund++] = q; } e->v = r; }
    return r;
}
static void commit(void) { for (int i = 0; i < nund; i++) { ent *e = slot(und[i]); *und[i] = e->v; } memset(lg, 0, sizeof lg); }

int main(void)
{
    double t = now(); volatile uint64_t s = chain(1, 200000000, 0); (void)s; per_ns = 200000000 / (now() - t);
    long c[] = { 50, 100, 200, 400, 1000, 3000, 10000, 100000 }; int nc = 8;
    printf("%.2f chain steps per ns, %d helpers\n", per_ns, ih_n);
    if (ih_n) for (int m = 1; m <= 2 && m <= ih_n; m++) for (double p = 1; p > 0.4; p -= 0.5) {
        printf("\n%s, likely side right %.0f%%: time over the plain program (C down, P across)\n%8s", m == 1 ? "one helper, the likely side" : "two helpers, both sides", p * 100, "ns");
        for (int j = 0; j < nc; j++) printf("%8ld", c[j]);
        for (int i = 0; i < nc; i++) {
            printf("\n%8ld", c[i]);
            for (int j = 0; j < nc; j++) {
                long C = c[i] * per_ns, P = c[j] * per_ns; int N = 6e6 / (c[i] + c[j] + 300) + 20; double a = 1e30, b = 1e30;
                for (int r = 0; r < 3; r++) { double u = test(0, C, P, 0, p, N), v = test(m, C, P, 0, p, N); if (u < a) a = u; if (v < b) b = v; }
                printf("%8.2f", b / a);
            }
        }
        puts("");
    }
    if (ih_n) {
        printf("\nC = P = 10 us, one helper, always right, the side rewrites W bytes through a private copy\n");
        for (int w = 0; w <= MAXW; w = w ? w * 8 : 64) { double a = 1e30, b = 1e30; for (int r = 0; r < 5; r++) { double u = test(0, 10000 * per_ns, 10000 * per_ns, w, 1, 100), v = test(1, 10000 * per_ns, 10000 * per_ns, w, 1, 100); if (u < a) a = u; if (v < b) b = v; }
            printf("W %8d  plain %8.0f ns  speculative %8.0f ns  ratio %.2f\n", w, a, b, b / a); }
    }
    printf("\nstore log: ns per read-modify-write\n");
    for (int n = 64; n <= 4096; n *= 8) { double a = 1e30, b = 1e30, d = 1e30; for (int r = 0; r < 200; r++) { double t0 = now(); acc_plain(obj, 4096, n, r); double t1 = now(); acc_log(obj, 4096, n, r); double t2 = now(); commit(); double t3 = now();
        if (t1 - t0 < a) a = t1 - t0; if (t2 - t1 < b) b = t2 - t1; if (t3 - t2 < d) d = t3 - t2; }
        printf("%5d accesses: plain %.2f  logged %.2f  commit %.2f per access\n", n, a / n, b / n, d / n); }
    printf("\nfork() + exit + wait as isolation:\n");
    for (long mb = 0; mb <= 512; mb = mb ? mb * 8 : 8) { char *m = malloc(mb << 20 | 1); memset(m, 1, mb << 20 | 1); double best = 1e30; for (int r = 0; r < 10; r++) { double t0 = now(); pid_t k = fork(); if (!k) _exit(0); waitpid(k, 0, 0); t0 = now() - t0; if (t0 < best) best = t0; } printf("%4ld MB touched: %.0f us\n", mb, best / 1e3); free(m); }
    return 0;
}
