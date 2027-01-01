/* Floating-point sums without leave to reorder: the terms in vectors, the sum in the order of the source (src/gpu_vec_rewrite.hpp, Stmt::ordered) */
#include <math.h>
#include <stdio.h>
#include <string.h>
#define NI __attribute__((noinline))
#define F(name, T, init, term) NI T name(const T *a, const T *b, int n) { T s = init; for (int i = 0; i < n; i++) term; return s; }
F(dotf, float, 0, s += a[i] * b[i]) F(dotd, double, 0, s += a[i] * b[i]) F(minf, float, 7.5f, s -= a[i] * b[i]) F(mind, double, -0.0, s = s - (a[i] - b[i]) * 0.5)
F(distf, float, 0, s += (a[i] - b[i]) * (a[i] - b[i])) F(distd, double, 1e300, s += (a[i] - b[i]) * (a[i] - b[i])) F(divd, double, 3, s += a[i] / (b[i] + 10)) F(sqf, float, 0, s = sqrtf(a[i] * a[i] + 1) + s)
F(absd, double, 0, s += fabs(a[i] - b[i])) F(negz, double, -0.0, s += a[i] * 0.0) F(condd, double, 0, s += a[i] > b[i] ? a[i] - b[i] : b[i] * 2) F(plain, double, 0, s += a[i])
NI double wide(const float *a, const float *b, int n) { double s = 0; for (int i = 0; i < n; i++) s += (double)a[i] * b[i]; return s; }
NI float narrow(const float *a, const float *b, int n) { float s = 0; for (int i = 0; i < n; i++) s += (double)a[i] * b[i]; return s; }
NI double ints(const int *a, const double *b, int n) { double s = 0; for (int i = 0; i < n; i++) s += a[i] * b[i]; return s; }
NI double two(const double *a, const double *b, int n) { double s = 0; for (int i = 0; i < n; i++) { s += a[i] * b[i]; s += a[i] - b[i]; } return s; }
NI double pairs(const double *a, const double *b, int n, double *o) { double s = 0, t = 1; for (int i = 0; i < n; i++) { s += a[i] * b[i]; t -= a[i] * a[i]; } *o = t; return s; }
NI double guarded(const double *a, const double *b, int n) { double s = 0; for (int i = 0; i < n; i++) if (b[i] > 0) s += a[i] * b[i]; return s; }
NI double stores(const double *a, const double *b, double *c, int n) { double s = 0; for (int i = 0; i < n; i++) { c[i] = a[i] * b[i]; s += a[i] * 1.5 + b[i]; } return s; }
NI double running(const double *a, double *c, int n) { double s = 0; for (int i = 0; i < n; i++) { s += a[i] * 2; c[i] = s; } return s; }
NI double down(const double *a, const double *b, int n) { double s = 0; for (int i = n - 1; i >= 0; i--) s += a[i] * b[i]; return s; }
NI double column(double (*m)[9], const double *b, int n) { double s = 0; for (int i = 0; i < n; i++) s += m[i][3] * b[i]; return s; }
NI double matvec(double (*m)[40], const double *x, double *y, int n) { double t = 0; for (int i = 0; i < n; i++) { y[i] = 0; for (int j = 0; j < 40; j++) y[i] += m[i][j] * x[j]; t += y[i]; } return t; }
NI double fixed16(const double *a, const double *b) { double s = 0.25; for (int i = 0; i < 16; i++) s += a[i] * b[i]; return s; }
static unsigned long h = 7; static void d(double x) { unsigned long w; if (x != x) x = 1234.5; memcpy(&w, &x, 8); h = h * 1000003 ^ w; } static void f(float x) { d(x); }
int main(void) {
    static float a[203], b[203]; static double x[203], y[203], c[203], m[40][9], mm[12][40]; static int k[203]; unsigned r = 12345;
    for (int i = 0; i < 203; i++) { r = r * 1103515245 + 12345; a[i] = (float)((int)(r >> 8) % 20011) * 0.013f * (i % 5 ? 1 : 1e4f); r = r * 1103515245 + 12345; b[i] = (float)((int)(r >> 9) % 3001) * 0.37f; x[i] = a[i] * 1.0000001; y[i] = b[i] / 3; k[i] = (int)(r >> 20) - 2000; }
    for (int i = 0; i < 40; i++) for (int j = 0; j < 9; j++) m[i][j] = x[i + j] * 0.1; for (int i = 0; i < 12; i++) for (int j = 0; j < 40; j++) mm[i][j] = y[i * 7 + j];
    for (int n = 0; n < 75; n++) for (int o = 0; o < 4; o++) {
        f(dotf(a + o, b, n)); d(dotd(x + o, y, n)); f(minf(a, b + o, n)); d(mind(x, y + o, n)); f(distf(a + o, b, n)); d(distd(x + o, y, n)); d(divd(x + o, y, n)); f(sqf(a + o, b, n)); d(absd(x + o, y, n)); d(negz(x + o, y, n)); d(condd(x + o, y, n)); d(plain(x + o, y, n));
        d(wide(a + o, b, n)); f(narrow(a + o, b, n)); d(ints(k + o, y, n)); d(two(x + o, y, n)); double t; d(pairs(x + o, y, n, &t)); d(t); d(guarded(x + o, y, n)); d(stores(x + o, y, c, n)); d(c[n / 2]); d(running(x + o, c, n)); d(c[n / 3]); d(down(x + o, y, n)); d(column(m, y + o, n < 40 ? n : 40));
        if (n % 25 == 24 && o == 3) printf("%d %016lx\n", n, h); }
    d(matvec(mm, x, c, 12)); d(c[5]); d(fixed16(x, y)); printf("%016lx %a %a\n", h, dotf(a, b, 200), distd(x, y, 200));
    x[20] = INFINITY; x[30] = -INFINITY; printf("%d %d\n", isinf(dotd(x, y, 25)), isnan(dotd(x, y, 60))); x[20] = NAN; printf("%d\n", isnan(distd(x, y, 60))); return 0; }
