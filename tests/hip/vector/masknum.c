// The result of a comparison used as a number behind a cast, a sign or a shift: 0 or 1, not the mask of a vector loop (0 or -1).
#include <stdio.h>
#define NI __attribute__((noinline))
typedef unsigned long u64;
static u64 g;
NI void inv(unsigned a) { for (long i = 0; i < 40; i++) g += (u64)(!a); }
NI long c8(const long *a, int n, long t) { long r = 0; for (int i = 0; i < n; i++) r += (long)(a[i] == t); return r; }
NI int c4(const int *a, int n, int t) { int r = 0; for (int i = 0; i < n; i++) r += (int)(a[i] > t); return r; }
NI int neg(const int *a, int n, int t) { int r = 0; for (int i = 0; i < n; i++) r += -(a[i] > t); return r; }
NI int inv4(const int *a, int n, int t) { int r = 0; for (int i = 0; i < n; i++) r += ~(a[i] > t); return r; }
NI int shl(const int *a, int n, int t) { int r = 0; for (int i = 0; i < n; i++) r += (a[i] > t) << 3; return r; }
NI void st(int *d, const int *a, int n, int t) { for (int i = 0; i < n; i++) d[i] = (int)(a[i] != t); }
NI void sb(unsigned char *d, const int *a, int n, int t) { for (int i = 0; i < n; i++) d[i] = (unsigned char)(a[i] != t); }
NI double fl(const double *a, int n) { double r = 0; for (int i = 0; i < n; i++) r += (double)(a[i] > 1.5) * a[i]; return r; }
int main(void) {
    long a[70]; int b[70], d[70]; double f[70]; unsigned char e[70]; long h = 0;
    for (int i = 0; i < 70; i++) { a[i] = i % 5; b[i] = i % 7 - 2; f[i] = i % 4; }
    inv(0); inv(3); st(d, b, 70, 1); sb(e, b, 70, 1); for (int i = 0; i < 70; i++) h = h * 3 + d[i] + e[i];
    printf("%lu %ld %d %d %d %d %ld %g\n", g, c8(a, 70, 3), c4(b, 70, 1), neg(b, 70, 1), inv4(b, 70, 1), shl(b, 70, 1), h, fl(f, 70));
    return 0;
}
