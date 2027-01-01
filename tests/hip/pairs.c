/* Interleaved bytes: a[2*i] and a[2*i+1] both read in a loop, one load for the two (src/gpu_vec_rewrite.hpp: pair_of) */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
typedef uint8_t u8;
#define NI __attribute__((noinline))
NI void chroma(u8 *du, u8 *dv, long ds, u8 *s, long ss, int mx, int my, int w, int h) { int cA = (8 - mx) * (8 - my), cB = mx * (8 - my), cC = (8 - mx) * my, cD = mx * my; u8 *t = s + ss;
    for (int y = 0; y < h; y++) { for (int x = 0; x < w; x++) { du[x] = (cA * s[2*x] + cB * s[2*x+2] + cC * t[2*x] + cD * t[2*x+2] + 32) >> 6; dv[x] = (cA * s[2*x+1] + cB * s[2*x+3] + cC * t[2*x+1] + cD * t[2*x+3] + 32) >> 6; } du += ds; dv += ds; s = t; t += ss; } }
NI void mid(int *d, const u8 *a, int n, int k) { for (int i = 0; i < n; i++) d[i] = a[i * 2 + 1] * k - a[i * 2]; }
NI long sum(const u8 *a, int n) { int s = 0; for (int i = 0; i < n; i++) s += a[2 * i] * 3 + a[2 * i + 1]; return s; }
NI int sad2(const u8 *a, const u8 *b, int n) { int s = 0; for (int i = 0; i < n; i++) s += abs(a[2 * i] - b[2 * i]) + abs(a[2 * i + 1] - b[2 * i + 1]); return s; }
NI int sad1(const u8 *a, const u8 *b, int n) { int s = 0; for (int i = 0; i < n; i++) s += abs(a[2 * i] - a[2 * i + 1]); return s + b[0]; }
NI void split(u8 *d, u8 *e, const u8 *a, int n) { for (int i = 0; i < n; i++) { d[i] = a[2 * i]; e[i] = a[2 * i + 1]; } }
NI void fixed8(u8 *d, const u8 *a) { for (int i = 0; i < 8; i++) d[i] = (a[2 * i] * 5 + a[2 * i + 1] * 3) >> 3; }
NI void fixed4(int *d, const u8 *a) { for (int i = 0; i < 4; i++) d[i] = a[2 * i] * 5 + a[2 * i + 1] * 3; }
NI void fixed20(int *d, const u8 *a) { for (int i = 0; i < 20; i++) d[i] = a[2 * i + 4] * 5 + a[2 * i + 5] * 3; }
/* only one byte of the pair, or not a pair */
NI void even(int *d, const u8 *a, int n) { for (int i = 0; i < n; i++) d[i] = a[2 * i] * 7; }
NI void gap(int *d, const u8 *a, int n) { for (int i = 0; i < n; i++) d[i] = a[2 * i] * 7 + a[2 * i + 3]; }
NI void cond(int *d, const u8 *a, int n) { for (int i = 0; i < n; i++) d[i] = a[2 * i] & 1 ? a[2 * i + 1] * 3 : 1; }
NI void down(int *d, const u8 *a, int n) { for (int i = n - 1; i >= 0; i--) d[i] = a[2 * i] * 7 - a[2 * i + 1]; }
NI void uns(int *d, const u8 *a, unsigned n) { for (unsigned i = 0; i < n; i++) d[i] = a[2 * i] * 7 - a[2 * i + 1]; }
NI void shorts(int *d, const uint16_t *a, int n) { for (int i = 0; i < n; i++) d[i] = a[2 * i] * 7 - a[2 * i + 1]; }
NI void sgn(int *d, const signed char *a, int n) { for (int i = 0; i < n; i++) d[i] = a[2 * i] * 7 - a[2 * i + 1]; }
NI void store2(u8 *d, const u8 *a, int n) { for (int i = 0; i < n; i++) { d[2 * i] = a[i] + 1; d[2 * i + 1] = a[i] * 3; } }
static unsigned long h = 9; static void hash(const void *p, int n) { const u8 *c = p; while (n--) h = h * 1000003 + *c++; }
int main(void) {
    static u8 S[6000], P[6000], U[3000], V[3000]; static int D[200];
#define FILL for (int i = 0; i < 6000; i++) { S[i] = (i * 2654435761u) >> 19; P[i] = (i * 40503u) >> 5; }
#define R(f, a) for (int n = 0; n < 60; n++) { memset(D, 3, sizeof D); f(D, (const void *)(a + n % 5), n); hash(D, 300); } printf(#f " %016lx\n", h);
    FILL
    for (int w = 0; w < 40; w += 1 + w / 10) for (int k = 0; k < 64; k += 5) { chroma(U, V, 48, S + k, 96, k & 7, k >> 3, w, 9); hash(U, 500); hash(V, 500); } printf("chroma %016lx\n", h);
    for (int n = 0; n < 60; n++) { mid(D, S + n, n, 300 - n); hash(D, 260); h = h * 31 + sum(P + n, n); h = h * 31 + sad2(S, P + n, n); h = h * 31 + sad1(S + n, P, n); split(U, V, S + 1, n); hash(U, 80); hash(V, 80); } printf("lines %016lx\n", h);
    fixed8(U, S + 3); hash(U, 20); fixed4(D, S + 3); hash(D, 40); fixed20(D, S + 3); hash(D, 99); printf("fixed %016lx\n", h);
    R(even, S) R(gap, S) R(cond, S) R(down, S) R(uns, S) R(shorts, S) R(sgn, S) for (int n = 0; n < 60; n++) { store2(U, S, n); hash(U, 130); } printf("store %016lx\n", h);
    /* the ranges run into each other, at every distance */
    for (int o = 0; o < 80; o++) { FILL chroma(S + 20 + o, S + 300, 48, S + 60, 32, 3, 5, 16, 3); hash(S, 700); FILL chroma(S + 300, S + 20 + o, 48, S + 60, 32, 3, 5, 10, 3); hash(S, 700); FILL chroma(U, U + o % 17, 48, S, 32, 3, 5, 12, 2); hash(U, 200); FILL mid((int *)S + 40, S + 100 + o, 20, 7); hash(S, 500); } printf("overlap %016lx\n", h);
    /* the last byte read is the last one of a page, the next page cannot be read */
    u8 *m = mmap(0, 12288, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); mprotect(m + 8192, 4096, PROT_NONE); for (int i = 0; i < 8192; i++) m[i] = i * 7;
    for (int n = 1; n < 40; n++) { mid(D, m + 8192 - 2 * n, n, 5); hash(D, 160); even(D, m + 8192 - 2 * n + 1, n); hash(D, 160); h += sum(m + 8192 - 2 * n, n); chroma(U, V, 48, m + 8192 - 2 * n - 2 - 200, 200, 3, 2, n, 1); hash(U, 50); } printf("page %016lx\n", h);
    return 0; }
