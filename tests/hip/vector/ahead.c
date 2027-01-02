/* Elements read in front of where the loop stores (`a[i] = a[i + 1]`, GPUCC_VECTOR_AHEAD), fills of bytes and words, and the look-alikes where the order shows. */
#include <stdio.h>
#include <string.h>
#define NI __attribute__((noinline))
typedef unsigned char u8; typedef unsigned short u16;
NI void down1(int *a, int k, int n) { for (int i = k; i < n; i++) a[i] = a[i + 1]; }
NI void down3(u8 *a, int n) { for (int i = 0; i < n; i++) a[i] = a[i + 3]; }
NI void fir(float *a, int n) { for (int i = 0; i < n; i++) a[i] = a[i] * 0.5f + a[i + 1] * 0.25f + a[i + 2]; }
NI void both(int *a, int *b, int n) { for (int i = 0; i < n; i++) { b[i] = a[i + 1] - a[i]; a[i] = a[i + 2] + 1; } }
NI void temp(double *a, int n) { for (int i = 0; i < n; i++) { double t = a[i + 1]; a[i] = t * t + 1; } }
NI void sel(int *a, int n) { for (int i = 0; i < n; i++) if (a[i] < 9) a[i] = a[i + 1]; }
NI void row(int a[][40], int j) { for (int i = 0; i < 39; i++) a[j][i] = a[j][i + 1]; }
NI void c33(u8 *a) { for (int i = 0; i < 33; i++) a[i] = a[i + 1]; }
NI int sum(int *a, int n) { int s = 0; for (int i = 0; i < n; i++) { s += a[i + 1]; a[i] = a[i + 1]; } return s; }
NI void add(int *a, int n) { for (int i = 0; i < n; i++) a[i] += a[i + 1]; }
NI void wshort(short *a, int n) { for (int i = 0; i < n; i++) a[i] = a[i + 1] * 3 + a[i]; }
/* right behind a loop in lanes of 16 bits, whose mode it must not inherit (8 of 32 bytes were stored until 2027-01-01) */
NI long filled(u8 *d, u8 *s, int n) { long r = 0; for (int i = 0; i < n; i++) { s[i] = 264; r += d[i]; } return r; }
/* pairs of bytes widened to 64 bits (were read one by one until 2027-01-01) */
NI void pair64(long *d, long *e, const u8 *s) { for (int i = 0; i < 17; i++) { d[i] = s[2 * i + 1]; e[i] = (s[2 * i] | s[2 * i + 1]) * 3; } }
NI void avg(u8 *a, int n) { for (int i = 0; i < n; i++) a[i] = (a[i] + a[i + 1] + 1) >> 1; }
NI void step(int *p, int n) { while (n-- > 0) { *p = p[1]; p++; } }
NI void zero(u8 *d, int n) { for (int i = 0; i < n; i++) d[i] = 0; }
NI void nine(u8 *d, int n, int c) { for (int i = 0; i < n; i++) d[i] = c + 9; }
NI void minus(short *d, int n) { for (int i = 0; i < n; i++) d[i] = -1; }
NI void mixed(u8 *d, int *e, u16 *f, int n) { for (int i = 0; i < n; i++) { d[i] = 300; e[i] = i; f[i] = 70000; } }
NI void clear(u8 *d, u8 *e) { while (d < e) *d++ = 7; }
/* the order shows here */
NI void n_after(int *a, int *b, int n) { for (int i = 0; i < n; i++) { a[i] = i; b[i] = a[i + 1]; } }
NI void n_up(int *a, int n) { for (int i = 0; i < n; i++) a[i + 1] = a[i]; }
NI void n_back(int *a, int n) { for (int i = n - 1; i >= 0; i--) a[i] = a[i + 1]; }
NI void n_upback(int *a, int n) { for (int i = n - 1; i >= 0; i--) a[i + 1] = a[i]; }
NI void n_two(int *a, int n) { for (int i = 0; i < n; i++) { a[i] = a[i + 2]; a[i + 1] = a[i + 3] + 1; } }
NI void n_cross(int *a, int *b, int n) { for (int i = 0; i < n; i++) { a[i] = a[i + 1]; b[i] = b[i + 1] + 1; } }
#define H(x) { unsigned h = 0; for (size_t j = 0; j < sizeof x; j++) h = h * 31 + ((u8 *)x)[j]; printf("%x ", h); }
int main(void) {
    static int a[400], b[400], m[5][40]; static u8 c[400]; static short s[400]; static u16 w[400]; static float f[400]; static double d[400];
    for (int n = 0; n < 140; n++) {
        for (int i = 0; i < 400; i++) { a[i] = i * i % 1009 - n; b[i] = i * 7 - n; c[i] = i * 13 + n; s[i] = i * 31 - n; w[i] = i; f[i] = (i * 3 + n) % 17; d[i] = (i + n) % 5; } for (int i = 0; i < 200; i++) m[i / 40][i % 40] = i * n;
        down1(a, n % 5, n); H(a) down3(c, n * 2); H(c) fir(f, n); H(f) both(a, b, n); H(a) H(b) temp(d, n); H(d) sel(a, n); H(a) row(m, n % 5); H(m) c33(c + n); H(c) printf("%d ", sum(a, n)); H(a) add(b, n); H(b) wshort(s, n); H(s) avg(c, n); H(c) step(a + 3, n); H(a)
        printf("%ld ", filled(c, c + 200, n)); H(c) { static long l[40]; pair64(l, l + 18, c + n); H(l) }
        zero(c + 5, n); H(c) nine(c, n, n); H(c) minus(s + 1, n); H(s) mixed(c + n, a, w, n); H(c) H(a) H(w) clear(c + 2, c + n); H(c)
        n_after(a, b, n); H(b) n_up(b, n); H(b) n_back(a + 9, n); H(a) n_upback(a, n); H(a) n_two(a, n); H(a) n_cross(a, a, n); H(a) n_cross(a, a + 1, n); H(a) n_cross(a + 1, a, n); H(a) n_cross(a, a + n, n); H(a) n_cross(a, a + n + 1, n); H(a) n_cross(a + n, a, n); H(a) both(a, a, n); H(a) both(a, a + 1, n); H(a) both(a + 1, a, n); H(a) both(a + 2, a, n); H(a) printf("\n");
    }
    return 0;
}
