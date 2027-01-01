/* The remainder of a loop as one vector that overlaps the last one (docs/vectorize.md, "The remainder"): every length, in place and next to
   each other, and loops where doing an element twice would show. Compared with gcc's output (-fwrapv). */
#include <stdio.h>
#include <string.h>
#define NI __attribute__((noinline))
typedef unsigned char u8;
NI void copy(u8 *d, const u8 *s, int n) { for (int i = 0; i < n; i++) d[i] = s[i]; }
NI void fill(u8 *d, int n, u8 c) { for (int i = 0; i < n; i++) d[i] = c; }
NI void twice(int *d, const int *s, int n) { for (int i = 0; i < n; i++) d[i] = s[i] * 2 + 1; }               /* in place: d == s */
NI void narrow(short *d, const int *s, int n) { for (int i = 0; i < n; i++) d[i] = s[i] >> 3; }
NI void two(float *a, float *b, const float *s, int n) { for (int i = 0; i < n; i++) { float t = s[i] * 3; a[i] = t; b[i] = t - 1; } }
NI void sel(int *d, const int *s, int n, int k) { for (int i = 0; i < n; i++) d[i] = s[i] > k ? k : s[i + 1]; }
NI void c143(u8 (*d)[150], u8 (*s)[150], int j) { for (unsigned long i = 0; i < 143; i++) d[j][i + 1] = s[2 * j][i]; }
NI void c21(int *d, const int *s) { for (int i = 0; i < 21; i++) d[i] = s[i] * 5; }
NI void loc(int *o, const int *s) { int t[19]; for (int i = 0; i < 19; i++) t[i] = s[i] ^ 3; for (int i = 0; i < 19; i++) o[i] = t[i] + t[18 - i]; }
NI void pair21(int *d, const u8 *a) { for (int i = 0; i < 21; i++) d[i] = a[2 * i + 4] * 5 - a[2 * i + 5]; }          /* bytes read in pairs */
NI void pairs(u8 *d, const u8 *a, int n) { for (int i = 0; i < n; i++) d[i] = (a[2 * i] + a[2 * i + 1] * 3) >> 2; }
/* not these */
NI void n_add(int *d, const int *s, int n) { for (int i = 0; i < n; i++) d[i] += s[i]; }
NI int n_sum(int *d, const int *s, int n) { int r = 0; for (int i = 0; i < n; i++) { d[i] = s[i]; r += s[i]; } return r; }
NI int n_last(int *d, const int *s, int n) { int t = 0; for (int i = 0; i < n; i++) { t = s[i] + 1; d[i] = t; } return t; }
#define H(x) { unsigned h = 0; for (size_t j = 0; j < sizeof x; j++) h = h * 31 + ((u8 *)x)[j]; printf("%x ", h); }
int main(void) {
    static u8 a[400], b[400], m[9][150], k[9][150]; static int x[200], y[200]; static short s[200]; static float f[200], g[200], e[200];
    for (int n = 0; n < 150; n++) {
        for (int i = 0; i < 400; i++) { a[i] = i * 7 + n; b[i] = 0; } for (int i = 0; i < 200; i++) { x[i] = i * i % 1009 - n; y[i] = 0; s[i] = 0; e[i] = i - n; f[i] = g[i] = 0; } for (int i = 0; i < 9 * 150; i++) { m[0][i] = i * 3 + n; k[0][i] = 0; }
        copy(b + 1, a, n * 2); H(b) fill(b + 9, n, 200); H(b) copy(a + n, a, n); H(a) copy(a, a + 1, n); H(a) copy(a + 1, a, n); H(a)
        twice(y, x, n); H(y) twice(x, x, n); H(x) twice(x + 1, x, n); H(x) twice(x, x + 1, n); H(x) narrow(s, x, n); H(s) two(f, g, e, n); H(f) H(g) two(e, f, e, n); H(e) two(f, e, e, n); H(e) two(f, f, e, n); H(f)
        sel(y, x, n, 99); H(y) sel(x, x, n, 99); H(x) c143(k, m, n % 4); H(k) c21(y, x + 3); H(y) c21(x + 1, x + 1); H(x) loc(y, x); H(y) pair21(y, a + n); H(y) pairs(b, a, n); H(b) pairs(a, a, n); H(a)
        n_add(y, x, n); H(y) printf("%d ", n_sum(y, x, n)); H(y) printf("%d ", n_last(y, x + 1, n)); H(y) printf("\n");
    }
    return 0;
}
