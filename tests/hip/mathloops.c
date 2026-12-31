// Library math in line (sqrtsd/sqrtss, fabs, the classification builtins) inside loops: an invariant
// sqrt that the loop stage may move, a varying one, the errno path behind a condition that is never true
// for most elements, NaN / infinity / signed zero through the classification builtins. Compared with gcc
// plain, with -fprofile and with -fvectorize (tests/hip/regress.sh).
#include <math.h>
#include <stdio.h>
#include <errno.h>
#define NI __attribute__((noinline))
NI double inv(const double *a, int n, double k) { double s = 0; for (int i = 0; i < n; i++) s += a[i] * sqrt(k) + fabs(k - a[i]); return s; }
NI double var(const double *a, int n) { double s = 0; for (int i = 0; i < n; i++) { double r = sqrt(a[i]); s = s * 0.5 + r; if (r != r) s = -1; } return s; }
NI float mixf(const float *a, int n, float k) { float s = 0, t = sqrtf(k); for (int i = 0; i < n; i++) { float u = sqrtf(a[i] * a[i] + k); s += u > t ? u - t : fabsf(u) + t; } return s; }
NI int cls(const double *a, int n) { int c = 0; for (int i = 0; i < n; i++) c += __builtin_isnan(a[i]) * 100 + __builtin_isfinite(a[i]) * 10 + __builtin_signbit(a[i]) + (__builtin_isinf_sign(a[i]) + 1); return c; }
NI double neg_in_loop(const double *a, int n, double k) { double s = 0; errno = 0; for (int i = 0; i < n; i++) { if (a[i] > 1e300) s += sqrt(k); else s += 1; } return s + errno; }
int main(void) {
    double a[40]; float f[40];
    for (int i = 0; i < 40; i++) { a[i] = i * 1.25 - 3; f[i] = i * 0.5f - 7; }
    printf("inv %.17g\nvar %.17g\nmixf %.9g\n", inv(a, 40, 7.5), var(a + 3, 37), mixf(f, 40, 2.5f));
    a[5] = 0.0 / 0.0; a[6] = 1.0 / 0.0; a[7] = -1.0 / 0.0; a[8] = -0.0;
    printf("cls %d\nerrno_path %.17g\nvar_nan %.17g\n", cls(a, 40), neg_in_loop(a, 40, -4.0), var(a, 5));
    return 0;
}
