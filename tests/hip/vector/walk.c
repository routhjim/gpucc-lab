/* Loops that step pointers (docs/vectorize.md, "Stepped pointers"): every form with values read and written behind the loop too,
   look-alikes behind them. The output is compared with gcc's. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define NI __attribute__((noinline))
typedef unsigned char u8;
#define TAIL return (long)(d - d0) * 1000 + (s - s0) * 7 + n
NI long w_head(float *d, float *s, int n, float t) { float *d0 = d, *s0 = s; int i; for (i = 2; i < n; i++, d++, s++) *d += t * (*s); TAIL + i; }
NI long w_head2(float *d, float *s, int n, float t) { float *d0 = d, *s0 = s; int i; for (i = 0; i <= n; ++d, i++, s += 1) d[0] = s[1] * t + *(s + 2) - i; TAIL + i; }
NI long w_body(int *d, int *s, int n) { int *d0 = d, *s0 = s; for (int i = 0; i < n; i++) *d++ = *s++ * 3 + i; TAIL; }
NI long w_body2(int *d, int *s, int n) { int *d0 = d, *s0 = s; int i; for (i = 0; i < n; i++) { *d = *s + s[1]; d++; *d0 = *d0; s++; } TAIL; }
NI long w_after(int *d, int *s, int n) { int *d0 = d, *s0 = s; while (n--) { int a = *s++; *d = a + *s; d++; } TAIL; }
NI long w_post(u8 *d, u8 *s, int n) { u8 *d0 = d, *s0 = s; while (n-- > 0) *d++ = *s++; TAIL; }
NI long w_pre(u8 *d, u8 *s, int n) { u8 *d0 = d, *s0 = s; while (--n >= 0) *d++ = *s++ ^ 5; TAIL; }
NI long w_pre2(u8 *d, u8 *s, unsigned n) { u8 *d0 = d, *s0 = s; while (--n) *d++ = *s++; TAIL; }
NI long w_gt(short *d, short *s, long n) { short *d0 = d, *s0 = s; while (n > 0) { *d = *s; s++; d++; n--; } TAIL; }
NI long w_ne(double *d, double *s, long n) { double *d0 = d, *s0 = s; for (; n; n--) *d++ = *s++ * 0.5; TAIL; }
NI long w_forgt(double *d, double *s, int m) { double *d0 = d, *s0 = s; int n; for (n = m; n > 0; n--) { *d++ += *s++; } TAIL; }
NI long w_do(int *d, int *s, int n) { int *d0 = d, *s0 = s; do { *d++ = *s++ - 9; } while (--n); TAIL; }
NI long w_do2(int *d, int *s, int n) { int *d0 = d, *s0 = s; do { *d++ = *s++ - 9; } while (n-- > 0); TAIL; }
NI long w_do3(int *d, int *s, int n) { int *d0 = d, *s0 = s; do { *d++ = *s++ - 9; } while (--n >= 0); TAIL; }
NI long w_end(int *d, int *s, int n) { int *d0 = d, *s0 = s, *e = d + n; while (d < e) *d++ = *s++ | 64; TAIL; }
NI long w_endf(float *d, int n) { float *e = d + n, *d0 = d; for (; d != e; d++) *d = 1.5f; return d - d0; }
NI double w_dot(double *a, double *b, int n) { double r = 1; while (n--) r += *a++ * *b++; return r; }
NI long w_sum(int *a, int n) { long r = 0; int m = 7; for (int i = 0; i < n; i++, a++) { r += *a; if (*a > m) m = *a; } return r * 3 + m; }
NI long w_uns(unsigned *d, unsigned *s, unsigned n) { unsigned *d0 = d, *s0 = s; for (unsigned i = 0; i < n; i++) { *d++ = *s >> 3; s++; } TAIL; }
NI long w_sgefa(float **pd, int n, int k) { float *akk = pd[k] + k, *aij, *mik, t; int i, j; for (j = k + 1; j < n; j++) { t = pd[j][k]; for (i = k + 1, aij = pd[j] + k + 1, mik = akk + 1; i < n; i++, aij++, mik++) *aij += t * (*mik); } return n; }
/* look-alikes */
NI long n_twice(int *d, int *s, int n) { int *d0 = d, *s0 = s; while (n-- > 0) { *d++ = *s++; *d++ = 1; } TAIL; }
NI long n_cond(int *d, int *s, int n) { int *d0 = d, *s0 = s; while (n-- > 0) { if (*s & 1) *d++ = *s; s++; } TAIL; }
NI long n_self(int *d, int *s, int n) { int *d0 = d, *s0 = s; while (n-- > 0) { *d = (int)(d - d0); d++; s++; } TAIL; }
NI long n_bound(int *d, int *s, int n) { int *d0 = d, *s0 = s; for (int i = 0; i < n; i++) { *d++ = *s++; if (i == 5) n = n - 3; } TAIL; }
NI long n_cnt(int *d, int *s, int n) { int *d0 = d, *s0 = s; while (n-- > 0) *d++ = *s++ + n; TAIL; }
NI long n_down(int *d, int *s, int n) { int *d0 = d, *s0 = s; while (n-- > 0) *d-- = *s++; TAIL; }
NI long n_str(char *d, char *s, int n) { char *d0 = d, *s0 = s; while ((*d++ = *s++)) n++; TAIL; }
NI long n_over(int *d, int n) { int *s = d, *d0 = d, *s0 = s; d += 3; while (n-- > 0) *d++ = *s++ + 1; TAIL; }      /* each pass reads what an earlier one stored */
NI long n_brk(int *d, int *s, int n) { int *d0 = d, *s0 = s; while (n-- > 0) { if (*s == 77) break; *d++ = *s++; } TAIL; }
#define HASH(a) { unsigned h = 0; u8 *p = (u8 *)a; for (size_t j = 0; j < sizeof a; j++) h = h * 31 + p[j]; printf("%x ", h); }
#define RUN(T, f, ...) { static T a[300], b[300]; for (int j = 0; j < 300; j++) { a[j] = (T)(j * 7 % 101); b[j] = (T)(j * 13 % 97 + 1); } T *d = a + o, *s = b + 5; printf(#f " %d %ld ", n, (long)f(__VA_ARGS__)); HASH(a) printf("\n"); }
int main(void) {
    for (int o = 0; o < 3; o++) for (int n = 0; n < 130; n += n < 20 ? 1 : 29) {
        RUN(float, w_head, d, s, n, 1.5f) RUN(float, w_head2, d, s, n, 0.5f) RUN(int, w_body, d, s, n) RUN(int, w_body2, d, s, n) RUN(int, w_after, d, s, n) RUN(u8, w_post, d, s, n) RUN(u8, w_pre, d, s, n)
        RUN(u8, w_pre2, d, s, n + 1) RUN(short, w_gt, d, s, n) RUN(double, w_ne, d, s, n) RUN(double, w_forgt, d, s, n) RUN(int, w_do, d, s, n + 1) RUN(int, w_do2, d, s, n) RUN(int, w_do3, d, s, n) RUN(int, w_end, d, s, n)
        RUN(float, w_endf, d, n) RUN(double, w_dot, d, s, n) RUN(int, w_sum, d, n) RUN(unsigned, w_uns, d, s, n)
        RUN(int, n_twice, d, s, n) RUN(int, n_cond, d, s, n) RUN(int, n_self, d, s, n) RUN(int, n_bound, d, s, n) RUN(int, n_cnt, d, s, n) RUN(int, n_down, d + 140, s, n) RUN(int, n_over, d, n) RUN(int, n_brk, d, s, n)
        RUN(int, w_body, d, d + 1, n) RUN(int, w_body, d + 1, d, n) RUN(u8, w_post, d + 1, d, n)
    }
    { static float m[40][40]; float *pd[40]; for (int i = 0; i < 40; i++) { pd[i] = m[i]; for (int j = 0; j < 40; j++) m[i][j] = (i * 7 + j * 3) % 11 - 4; } for (int k = 0; k < 39; k++) w_sgefa(pd, 40, k % 7); HASH(m) }
    { char x[90], y[90]; strcpy(x, "the quick brown fox jumps over the lazy dog"); printf("%ld %s\n", n_str(y, x, 0), y); }
    return 0;
}
