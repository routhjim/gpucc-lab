/* Can a helper get ahead of the main thread on a plain linked list?
   usage: IH_HELPERS=1 IH_CPUS=6,5 IH_SPIN=100000 ./list
   A shuffled list larger than L3; the main thread does K steps of dependent work per node. */
#include "rt.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e9 + t.tv_nsec; }
typedef struct node { struct node *next; struct pay *p; uint64_t v[6]; } node; typedef struct pay { uint64_t v[8]; } pay;
enum { N = 1 << 20 };                                   /* 64 MB of nodes, 64 MB of payload */
static node *head; static long cur, ahead_sum, ahead_n; static uint64_t sink[64];
static void warm(void *x)
{
    int both = *(int *)x; long i = 0; uint64_t s = 0;
    for (node *n = head; n; n = n->next, i++) { if (both) __builtin_prefetch(n->p); s += n->v[0];
        if (!(i & 255)) { long c = IH_GET(cur); if (c < 0) break; ahead_sum += i - c; ahead_n++; while (i > IH_GET(cur) + 20000 && IH_GET(cur) >= 0) ih_pause(); } }
    sink[0] += s;
}
static uint64_t walk(int k, int pf, int both) { uint64_t s = 1; long i = 0; for (node *n = head; n; n = n->next, i++) { if (pf) { __builtin_prefetch(n->next); } s += n->v[0]; if (both) s += n->p->v[1]; for (int j = 0; j < k; j++) s = s * 0x9E3779B97F4A7C15ull ^ s >> 29; if (!(i & 63)) IH_PUB(cur, i); } IH_PUB(cur, -1); return s; }
int main(void)
{
    node *a = aligned_alloc(64, sizeof(node) * (size_t)N); pay *b = aligned_alloc(64, sizeof(pay) * (size_t)N); uint32_t *o = malloc(4 * (size_t)N); uint64_t r = 88172645463325252ull;
    for (int i = 0; i < N; i++) o[i] = i;
    for (int i = N - 1; i > 0; i--) { r ^= r << 13; r ^= r >> 7; r ^= r << 17; int j = r % (i + 1); uint32_t t = o[i]; o[i] = o[j]; o[j] = t; }
    for (int i = 0; i < N; i++) { r ^= r << 13; r ^= r >> 7; r ^= r << 17; a[o[i]] = (node){ i + 1 < N ? &a[o[i + 1]] : 0, 0, { i } }; a[o[i]].p = &b[o[N - 1 - i]]; b[i].v[1] = i; }
    head = &a[o[0]];
    printf("%-22s %6s %10s %10s %10s %8s %10s\n", "main touches", "steps", "plain", "prefetch", "helper", "gain", "mean lead");
    for (int both = 0; both < 2; both++) for (int k = 0; k <= 256; k = k ? k * 4 : 4) {
        double t[3] = { 1e30, 1e30, 1e30 }; uint64_t s[3];
        for (int q = 0; q < 2; q++) for (int m = 0; m < 3; m++) { double t0 = now(); int h = -1; if (m == 2) { ahead_sum = ahead_n = 0; IH_PUB(cur, 0); h = ih_fork(warm, &both); }
            s[m] = walk(k, m == 1, both); if (h >= 0) ih_join(h); t0 = (now() - t0) / N; if (t0 < t[m]) t[m] = t0; }
        if (s[0] != s[1] || s[0] != s[2]) puts("WRONG");
        printf("%-22s %6d %7.1f ns %7.1f ns %7.1f ns %7.2fx %10.0f\n", both ? "node and payload" : "node", k, t[0], t[1], t[2], t[0] / t[2], ahead_n ? (double)ahead_sum / ahead_n : 0);
    }
    return 0;
}
