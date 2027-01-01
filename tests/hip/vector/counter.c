/* The loop counter as a value, in every kind of lane (docs/vectorize.md, "The counter as a value"). Compared with gcc's output. */
#include <stdio.h>
#include <math.h>
#include <string.h>
#define NI __attribute__((noinline))
NI void iota(int *a, int n) { for (int i = 0; i < n; i++) a[i] = i; }
NI void from(int *a, int b, int n) { for (int i = b; i <= n; i++) a[i] = i * 7 - b; }
NI void fl(float *a, int n, float k) { for (int i = 0; i < n; i++) a[i] = i * k + a[i]; }
NI void dbl(double *a, int n) { for (int i = 0; i < n; i++) a[i] = (double)i / 3; }
NI void lng(long *a, long n) { for (long i = 0; i < n; i++) a[i] = i * 3 ^ a[i]; }
NI void wide(long *a, int n) { for (int i = 0; i < n; i++) a[i] = i; }
NI void uns(unsigned *a, unsigned b, unsigned n) { for (unsigned i = b; i < n; i++) a[i - b] = i >> 1; }
NI void sz(unsigned long *a, size_t n) { for (size_t i = 0; i < n; i++) a[i] = i + 5; }
NI void bytes(unsigned char *a, int n) { for (int i = 0; i < n; i++) a[i] = i; }
NI void shorts(short *a, int n) { for (int i = 0; i < n; i++) a[i] = i * 3; }
NI void bytes2(unsigned char *a, int n, int k) { for (int i = 0; i < n; i++) a[i] = (i * k) >> 4; }
NI int sum(int n, int k) { int r = 0; for (int i = 0; i < n; i++) r += i * k; return r; }
NI long suml(const int *a, int n) { long r = 0; for (int i = 0; i < n; i++) r += a[i] * i; return r; }
NI int where(const int *a, int n) { int r = 0; for (int i = 0; i < n; i++) if (i & 1) r += a[i]; else r -= a[i]; return r; }
NI int last(const int *a, int n) { int t = -1; for (int i = 0; i < n; i++) t = a[i] + i; return t; }
NI void fixed(int *a) { for (int i = 0; i < 16; i++) a[i] = i * i; }
NI void fixed2(int *a) { for (int i = 3; i < 21; i++) a[i] = -i; }
NI void sel(int *a, int n, int m) { for (int i = 0; i < n; i++) a[i] = i < m ? i : m; }
NI void walk(int *p, int n) { int i; for (i = 0; i < n; i++) *p++ = i + 1; }
NI void both(int *a, int *b, int n) { for (int i = 0; i < n; i++) { a[i] = i; b[i] = a[i] * i; } }
NI long nest(int (*a)[16], int n) { long r = 0; for (int j = 0; j < n; j++) for (int i = 0; i < 16; i++) r += a[j][i] * i; return r; }
NI int flags(const unsigned *a, int n) { int r = 0; for (int i = 0; i < n; i++) if (a[i] & 4) r++; return r; }
NI int nots(const int *a, int n) { int r = 0; for (int i = 0; i < n; i++) if (!a[i]) r += i; return r; }
NI void nz(float *a, const float *b, int n) { for (int i = 0; i < n; i++) a[i] = b[i] ? 1 / b[i] : 7; }
NI void notc(int *a, int n) { for (int i = 0; i < n; i++) if (!(a[i] > 9 && a[i] < 30)) a[i] = -1; }
NI void rows(short (*d)[40], short (*s)[40], int n) { short (*t)[40] = d + 1; for (int i = 0; i < n; i++) t[0][i] = s[2][i] + s[1][i]; }
NI int dup(const int *a, int n) { int r = 0; for (int i = 0; i < n; i++) r = r ^ (i + 1) ^ a[i]; return r; }
NI unsigned chain(const int *a, const short *b, int n) { unsigned r = 7; for (int i = 0; i < n; i++) r = r + a[i] * 3 - b[i] + i; return r; }
NI short chain16(const int *a, int n) { short r = 1; for (int i = 0; i < n; i++) r = r + a[i] - 70000; return r; }
NI long n_chain64(const int *a, const int *b, int n) { long r = 0; for (int i = 0; i < n; i++) r = r + a[i] + b[i]; return r; }      /* each term is widened before it is added */
#define H(x) { unsigned h = 0; for (size_t j = 0; j < sizeof x; j++) h = h * 31 + ((unsigned char *)x)[j]; printf("%x ", h); }
int main(void) {
    static int a[200], b[200], m[9][16]; static float f[200]; static double d[200]; static long l[200]; static unsigned u[200]; static unsigned long z[200]; static unsigned char c[700]; static short s[200]; static short q[6][40];
    for (int i = 0; i < 9 * 16; i++) m[0][i] = i * 11 % 37;
    for (int n = 0; n < 190; n += n < 36 ? 1 : 31) {
        iota(a, n); H(a) from(a, 2, n); H(a) fl(f, n, 0.3f); H(f) dbl(d, n); H(d) lng(l, n); H(l) wide(l, n); H(l) uns(u, 4294967290u, 4294967290u + (n & 3)); uns(u, 7, n); H(u) sz(z, n); H(z) bytes(c, n * 3); H(c) shorts(s, n); H(s) bytes2(c, n, 77); H(c)
        for (int i = 0; i < 200; i++) b[i] = 2000000000 + i * 12345678; printf("%d %u %d %ld ", dup(a, n), chain(b, s, n), chain16(b, n), n_chain64(b, b + 9, n));
        printf("%d %ld %d %d ", sum(n, 3), suml(a, n), where(a, n), last(a, n)); fixed(a); fixed2(b); H(a) H(b) sel(a, n, 20); H(a) walk(b, n); H(b) both(a, b, n); H(b) printf("%d %d ", flags(u, n), nots(b, n)); nz(f, f, n); H(f) notc(a, n); H(a) for (int i = 0; i < 40; i++) q[3][i] = q[4][i] = i * n; rows(q, q + 2, n % 41); H(q) rows(q, q, 30); H(q) printf("%ld\n", nest(m, n % 10));
    }
    return 0;
}
