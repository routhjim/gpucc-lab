/* Loops with a constant trip count: no rest loop behind the vectors, and registers kept over the enclosing
   loop (docs/vectorize.md, "Constant trip counts"). Forms that qualify first, look-alikes behind them.
   The output is compared with gcc's. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef unsigned char u8;
static unsigned seed = 7;
static unsigned rnd(void) { seed = seed * 1103515245u + 12345u; return seed >> 16 & 0x7fff; }

#define SAD(name, lx, ly) \
__attribute__((noinline)) static int name(u8 *p, long sp, u8 *q, long sq) { \
    int sum = 0; \
    for (int y = 0; y < ly; y++) { \
        for (int x = 0; x < lx; x++) { sum += abs(p[x] - q[x]); } \
        p += sp; q += sq; \
    } \
    return sum; }
SAD(sad4, 4, 7) SAD(sad8, 8, 9) SAD(sad16, 16, 16) SAD(sad24, 24, 3) SAD(sad32, 32, 8) SAD(sad64, 64, 5) SAD(sad20, 20, 6)

__attribute__((noinline)) static int sad_h(u8 *p, int sp, u8 *q, int sq, int h) {
    int x = 7, y, sum = 3;
    for (y = 0; y < h; y++) {
        for (x = 0; x < 16; x++) sum += abs(p[x] - q[x]);
        p += sp; q += sq;
    }
    return sum * 100 + x + y;
}
__attribute__((noinline)) static int isum(int *a, int w, int h) {
    int s = 1, t = -5;
    for (int y = 0; y < h; y++) { for (int x = 0; x < 8; x++) { s += a[x]; t -= a[x] ^ 3; } a += w; }
    return s ^ t << 3;
}
/* elements kept in registers */
__attribute__((noinline)) static void block(float *m, int n) {
    float l[256], t[256], sum[16] = {0.f};
    for (int i = 0; i < 16; i++) for (int j = 0; j < 16; j++) { l[i * 16 + j] = m[i * n + j]; }
    for (int i = 0; i < 16; i++) for (int j = 0; j < 16; j++) t[i * 16 + j] = m[(i + 3) * n + j + 1];
    for (int i = 0; i < 16; i++) {
        for (int k = 0; k < 16; k++) {
#pragma omp simd
            for (int j = 0; j < 16; j++) { sum[j] += l[16 * i + k] * t[16 * k + j]; }
        }
        for (int j = 0; j < 16; j++) { m[i * n + j] -= sum[j]; sum[j] = 0.f; }
    }
}
__attribute__((noinline)) static double rows(double *a) {
    double acc[4][8], s = 0;
    memset(acc, 0, sizeof acc);
    for (int r = 0; r < 4; r++)
        for (int k = 1; k < 9; k++) for (int j = 0; j < 8; j++) acc[r][j] = acc[r][j] * 0.5 + a[k * 8 + j];
    for (int r = 0; r < 4; r++) for (int j = 0; j < 8; j++) s = s * 0.75 + acc[r][j];
    return s;
}
#define BEST(name, T, a0) __attribute__((noinline)) static T name(T *a, int w, int h, T m) { T lo = a0; \
    for (int y = 0; y < h; y++) { for (int x = 0; x < 16; x++) { if (a[x] > m) m = a[x]; lo = a[x] < lo ? a[x] : lo; } a += w; } return m * 3 + lo; }
BEST(best_i, int, 50) BEST(best_u, unsigned, 7u) BEST(best_l, long, 1L << 40) BEST(best_f, float, 1.5f) BEST(best_d, double, -0.0)
/* an exact maximum falls back to the scalar loop, which has to be there although the count is a multiple of the vector */
__attribute__((noinline)) static float max16(float *a, float m) { for (int x = 0; x < 16; x++) if (a[x] > m) m = a[x]; return m; }
/* look-alikes: these must not be kept in registers */
__attribute__((noinline)) static void moves(int *a) {          /* another row in every pass */
    int b[8 * 10]; memset(b, 1, sizeof b);
    for (int k = 0; k < 10; k++) for (int j = 0; j < 8; j++) b[k * 8 + j] += a[j];
    for (int k = 0; k < 80; k++) a[k] = b[k];
}
__attribute__((noinline)) static int reads_sum(int *a) {        /* the accumulator steps the pointer */
    int s = 0;
    for (int k = 0; k < 6; k++) { for (int j = 0; j < 8; j++) s += a[j]; a += s & 7; }
    return s;
}
__attribute__((noinline)) static void reads_row(int *out) {     /* a pass reads what an earlier one stored */
    int b[32];
    for (int j = 0; j < 32; j++) b[j] = j * 7;
    for (int k = 0; k < 24; k++) for (int j = 0; j < 8; j++) b[j] += b[k + j];
    for (int j = 0; j < 32; j++) out[j] = b[j];
}
__attribute__((noinline)) static void overlap(float *p, float *q) {     /* may be the same memory */
    for (int k = 0; k < 5; k++) { for (int j = 0; j < 8; j++) p[j] += q[j] * 0.5f; q += 3; }
}
__attribute__((noinline)) static void given(int *a, int *o) {   /* a parameter that is changed: it may lead to b */
    int b[16];
    for (int j = 0; j < 16; j++) b[j] = j;
    if (o[0] & 1) a = b + 4;
    for (int j = 0; j < 8; j++) b[j] = a[j] + 1;
    for (int j = 0; j < 16; j++) o[j] = b[j];
}
static int *keep;
__attribute__((noinline)) static int st(int *a, int pass) {     /* a static array: the caller can know its address */
    static int b[16];
    if (pass == 0) { keep = b; for (int j = 0; j < 16; j++) b[j] = j * j; return 0; }
    for (int j = 0; j < 8; j++) b[j] = a[j] + 1;
    return b[3] * 1000 + b[7];
}
__attribute__((noinline)) static int zero_trip(int *a, int n) { /* x is read behind a loop that may not run */
    int x = 99, s = 0, y;
    for (y = 0; y < n; y++) for (x = 0; x < 8; x++) s += a[x];
    return s * 1000 + x;
}
__attribute__((noinline)) static int ends(int *a) {             /* the counter's value behind the loop */
    int i, s = 0;
    for (i = 0; i <= 15; i++) a[i] += 3;
    s = i;
    for (i = 0; i < 17; i++) a[i] ^= 5;
    return s * 100 + i;
}
/* loops that run a counter down to zero */
#define DOWN(name, T, N, M, e) __attribute__((noinline)) static long name(T *p, N n, unsigned w) { M m; T *q = p; \
    do { m = *--p; *p = (T)(e); } while (--n); return (long)m * 64 + (q - p) + (long)n; }
DOWN(d_hash, unsigned short, unsigned, unsigned, m >= w ? m - w : 0) DOWN(d_int, int, long, int, m * 3 + (int)w) DOWN(d_short, short, int, int, m > 5 ? m : -m)
__attribute__((noinline)) static void d_last(int *p, int n) { int m; do { m = *--p; *p = m ^ 9; } while (--n); }   /* nothing behind it */
__attribute__((noinline)) static int d_fill(int *p, int n, int v) { do { *--p = v; } while (--n); return *p + n; }
__attribute__((noinline)) static int d_sum(int *p, int n) { int m = 0; do { m = *--p; *p = m + p[1]; } while (--n); return m; }
int main(void) {
    static u8 A[4096], B[4096]; static float M[32 * 40]; static double D[128]; static int I[256], O[64];
    for (int i = 0; i < 4096; i++) { A[i] = rnd(); B[i] = rnd() >> 3; }
    for (int i = 0; i < 32 * 40; i++) M[i] = (rnd() % 1000) * 0.01f;
    for (int i = 0; i < 128; i++) D[i] = rnd() * 0.37;
    for (int i = 0; i < 256; i++) I[i] = rnd() - 9000;
    for (int k = 0; k < 20; k++)
        printf("%d %d %d %d %d %d %d\n", sad4(A + k, 33, B, 17), sad8(A + k, 33, B, 17), sad16(A, 40, B + k, 1), sad24(A, k, B + 3, 64),
               sad32(A + k, 65, B + 1, 70), sad64(A + k, 65, B + 1, 90), sad20(A + k, 65, B + 1, 90));
    for (int h = 0; h < 5; h++) printf("%d %d %d\n", sad_h(A, 19, B, 31, h), isum(I, 9, h), zero_trip(I, h));
    block(M, 32);
    float fs = 0; for (int i = 0; i < 32 * 40; i++) fs += M[i];
    printf("%.9g %.17g\n", fs, rows(D));
    moves(I); reads_row(O);
    for (int j = 0; j < 32; j++) printf("%d %d%c", O[j], I[j], j % 8 == 7 ? '\n' : ' ');
    printf("%d\n", reads_sum(I));
    for (int j = 0; j < 40; j++) M[j] = j * 0.25f;
    overlap(M, M + 2); overlap(M + 9, M + 8);
    for (int j = 0; j < 40; j++) printf("%.9g%c", M[j], j % 8 == 7 ? '\n' : ' ');
    O[0] = 1; given(I, O); for (int j = 0; j < 16; j++) printf("%d ", O[j]);
    O[0] = 2; given(I, O); for (int j = 0; j < 16; j++) printf("%d ", O[j]);
    st(0, 0); printf("\n%d", st(keep + 2, 1)); printf(" %d\n", ends(I));
    for (int j = 0; j < 20; j++) printf("%d ", I[j]);
    printf("\n");
    for (int n = 1; n < 90; n += n < 40 ? 1 : 13) {
        unsigned short u[100]; short w[100]; int v[100]; unsigned h = 0;
        for (int j = 0; j < 100; j++) { u[j] = rnd() * 3; w[j] = rnd() - 9000; v[j] = rnd() - 5000; }
        printf("%ld %ld %ld ", d_hash(u + n + 3, n, 32768), d_int(v + n + 2, n, 5), d_short(w + n + 5, n, 0));
        d_last(v + n + 1, n); printf("%d ", d_sum(v + n + 1, n)); for (int j = 0; j < 100; j++) h = h * 31 + u[j] + w[j] * 3 + v[j]; 
        printf("%d ", d_fill(v + n + 4, n, 9)); for (int j = 0; j < 100; j++) h = h * 31 + v[j];
        printf("%u\n", h);
    }
    for (int k = 0; k < 30; k++) {
        int a[200]; unsigned u[200]; long l[200]; float f[200]; double d[200];
        for (int j = 0; j < 200; j++) { a[j] = rnd() - 16000; u[j] = rnd() * 262147u; l[j] = (long)rnd() * a[j] << 20; f[j] = a[j] % 5; d[j] = a[j] * 0.5; if (k % 3 == 1 && rnd() % 20 == 0) f[j] = d[j] = 0.0 / 0.0; if (k % 3 == 2) f[j] = -(f[j] * f[j]) * 0.0f; }
        float m = max16(f, -1), g = best_f(f, 11, k % 9, -4); double e = best_d(d, 11, k % 9, -4);
        printf("%d %u %ld %g %g %g %d\n", best_i(a, 11, k % 9, -4), best_u(u, 11, k % 9, 4), best_l(l, 11, k % 9, -4), m == m ? m : 99, g == g ? g : 99, e == e ? e : 99, m == 0 ? 1 / m > 0 : 2);
    }
    return 0;
}
