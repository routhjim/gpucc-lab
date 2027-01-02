// Loops that read in front of where they store, through two pointers or with a distance only the run knows (GPUCC_VECTOR_AHEAD). Compared with gcc.
#include <stdio.h>
#include <string.h>
#define N __attribute__((noinline))
#define KINDS(T, S) \
N void mv##S(T *a, const T *b, int n) { for (int i = 0; i < n; i++) a[i] = b[i]; } \
N void dist##S(T *a, const T *b, int n, int m) { for (int i = 0; i < n; i++) a[i] = a[i + m] + b[i]; } \
N void late##S(T *a, T *b, const T *c, int n) { for (int i = 0; i < n; i++) { a[i] = c[i] + 1; b[i] = a[i] * 2 + c[i]; } } \
N void after##S(T *a, T *b, const T *c, int n) { for (int i = 0; i < n; i++) { a[i] = b[i] + 1; b[i] = c[i] * 2; } } \
N void cond##S(T *a, const T *b, int n) { for (int i = 0; i < n; i++) if (b[i] > 3) a[i] = b[i] - 2; } \
N void temp##S(T *a, const T *b, T *c, int n) { for (int i = 0; i < n; i++) { T t = b[i]; c[i] = t + 1; a[i] = t * 3 + b[i]; } } \
N void down##S(T *a, const T *b, int n) { for (int i = n - 1; i >= 0; i--) a[i] = b[i] + 1; } \
N void rows##S(T *a, const T *b, int n, int h, int s) { for (int y = 0; y < h; y++) { for (int i = 0; i < n; i++) a[i] = a[i] + b[i]; a += s; b += s; } } \
static void all##S(void) { \
    static T v[400]; unsigned long h = 1469598103934665603ul; \
    for (int k = 0; k < 8; k++) for (int n = 1; n < 75; n += 1 + n / 9) for (int d = -40; d <= 40; d += (d > -10 && d < 10) ? 1 : 5) { \
        for (int i = 0; i < 400; i++) v[i] = (T)((i * 7 + k) % 23); T *p = v + 150, *q = p + d, *r = p + 2 * d + 1; \
        switch (k) { case 0: mv##S(p, q, n); break; case 1: dist##S(p, v, n, d); break; case 2: late##S(p, q, r, n); break; case 3: after##S(p, q, r, n); break; \
            case 4: cond##S(p, q, n); break; case 5: temp##S(p, q, r, n); break; case 6: down##S(p, q, n); break; default: rows##S(p, q, n, 3, n / 2); } \
        for (int i = 0; i < 400; i++) { long x = (long)(v[i] * 4); h = (h ^ (unsigned long)x) * 1099511628211ul; } } \
    printf(#S " %lx\n", h); }
KINDS(float, f) KINDS(double, d) KINDS(int, i) KINDS(short, s) KINDS(unsigned char, b) KINDS(long, l)
int main(void) { allf(); alld(); alli(); alls(); allb(); alll(); return 0; }
