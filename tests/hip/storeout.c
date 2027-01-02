// A place in new memory that a loop adds to, in a local while the loop runs (src/gpu_loop_store.hpp). Compared with gcc.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define N __attribute__((noinline))
N float *filter(float *im, float *g, int t, int n) {
    float *d, *d1; short l, j; d = d1 = (float *)calloc(n, sizeof(float)); if (!d) return 0;
    for (j = 0; j < n; j++) { for (l = -(t / 2); l <= t / 2; l++) { float v; if (j + l < 0) v = im[0]; else if (j + l >= n) v = im[n - 1]; else v = im[j + l]; *d = (v * g[t / 2 - l]) + *d; } d++; }
    return d1;
}
N double *mul(const double *a, const double *b, int n) {
    double *c = malloc(n * n * sizeof *c), *row; int i, j, k; memset(c, 0, n * n * sizeof(double));
    for (i = 0; i < n; i++) for (j = 0; j < n; j++) for (k = 0; k < n; k++) { row = c + i * n; row[j] += a[i * n + k] * b[k * n + j]; }
    return c;
}
double *keep; static int *seen; N void look(void) { if (keep) keep[0] += 1; if (seen) seen[1] ^= 5; }
N double stored_before(double *x, int n) { double *p = malloc(8 * n); for (int i = 0; i < n; i++) p[i] = i; keep = p; for (int i = 1; i < n; i++) { p[0] += x[i]; look(); } keep = 0; double r = p[0]; free(p); return r; }
N double stored_in_outer(double *x, int n) { double r = 0, *p = calloc(n, 8); for (int k = 0; k < 3; k++) { for (int i = 0; i < n; i++) { p[1] += x[i]; look(); } keep = p; } keep = 0; r = p[1] + p[0]; free(p); return r; }
N int alias_same(int n) { int *p = calloc(n, 4), *q = p + 2, r; for (int i = 0; i < n; i++) p[i] = i; for (int i = 0; i < n; i++) { *q += p[i]; } r = *q + p[2]; free(p); return r; }
N int alias_cond(int *o, int n) { int *p = calloc(n + 4, 4), *q = n > 3 ? o : p, r; for (int i = 0; i < 4; i++) { o[1] = i; q[1] += 3; } r = q[1]; free(p); return r + o[1]; }
N int in_braces(int n) { int *p = calloc(n, 4); int *v[2] = {p, 0}; for (int i = 0; i < n; i++) { p[1] += i; v[0][1] += 2; } n = p[1]; free(p); return n; }
N int never(int n) { int *p = malloc(4), s = 0; p[0] = 7; for (int i = 3; i < n; i++) p[1000000000] += i; s = p[0]; free(p); return s; }
N int maybe(int *x, int n) { int *p = malloc(8), s; p[0] = 7; for (int i = 0; i < n; i++) { if (x[i] > 50) break; p[0] += x[i]; } s = p[0]; free(p); return s; }
N int maybe2(int *x, int n) { int *p = malloc(8), s; p[0] = 7; for (int i = 0; i < n; i++) { p[0] += x[i]; if (x[i] > 50) break; if (x[i] & 1) continue; p[0] ^= 3; } s = p[0]; free(p); return s; }
N int narrow(int n) { unsigned char *p = calloc(4, 1); int s; for (int i = 0; i < n; i++) p[3] = p[3] * 3 + i; s = p[3]; free(p); return s; }
N int moves(int n) { int *p = calloc(n + 1, 4), s = 0; for (int i = 0; i < n; i++) { *p += i; p++; } p -= n; for (int i = 0; i < n; i++) s = s * 3 + p[i]; free(p); return s; }
N int returns(int *x, int n) { int *p = calloc(2, 4); seen = p; seen = 0; for (int i = 0; i < n; i++) { p[1] += x[i]; if (x[i] == 9) { int r = p[1]; free(p); return r; } } n = p[1]; free(p); return -n; }
N int back(int n) { int *p = calloc(4, 4), t = 0, s; again: for (int i = 0; i < n; i++) { p[1] += i; look(); } seen = p; if (t++ < 3) goto again; seen = 0; s = p[1]; free(p); return s; }
N int dow(int *x, int n) { int *p = calloc(4, 4), i = 0, s; do { p[2] -= x[i]; } while (++i < n); while (i > 0) { i--; p[3] += p[2]; } s = p[2] * 3 + p[3]; free(p); return s; }
N int self_init(int n) { int *p = calloc(4, 4), i = 2, s; for (i = i + 1; i < n; i++) p[0] += i; s = p[0]; free(p); return s * 100 + i; }
N int own(int n) { int *p = calloc(4, 4), *q = p, s; for (int i = 0; i < n; i++) { *q += i; p[0] *= 2; } s = *p; free(p); return s; }
int main(void) {
    float im[40], g[9]; double x[40], y[40]; int v[40];
    for (int i = 0; i < 40; i++) { im[i] = i * 0.37f - 3; x[i] = i * 0.11; y[i] = 1.0 / (i + 1); v[i] = i * 37 % 61; } for (int i = 0; i < 9; i++) g[i] = 0.1f * i;
    float *f = filter(im, g, 7, 40); for (int i = 0; i < 40; i++) printf("%.9g ", f[i]); puts(""); free(f);
    double *m = mul(x, y, 6); for (int i = 0; i < 36; i++) printf("%.17g ", m[i]); puts(""); free(m);
    printf("%g %g\n", stored_before(x, 9), stored_in_outer(x, 9));
    for (int n = 3; n < 12; n++) { int o[4] = {1, 2, 3, 4}; printf("%d %d %d %d %d %d %d %d %d %d %d %d %d\n", alias_same(n), alias_cond(o, n), in_braces(n), never(n - 9), maybe(v, n), maybe2(v, n), narrow(n), moves(n), returns(v, n), back(n), dow(v, n), self_init(n), own(n)); }
    return 0;
}
