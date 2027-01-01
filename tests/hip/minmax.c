/* Largest and smallest value in vectors, every bit as the scalar loop leaves it: NaNs, the sign of zero, all spellings (src/gpu_vec_rewrite.hpp) */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#define NI __attribute__((noinline))
#define KINDS(F) F(d, double) F(f, float) F(i, int) F(u, unsigned) F(l, long) F(ul, unsigned long) F(s, short) F(uc, unsigned char) F(c, signed char)
#define DEF(t, T) \
  NI T gt_##t(const T *a, int n, T m) { for (int i = 0; i < n; i++) if (a[i] > m) m = a[i]; return m; } \
  NI T ge_##t(const T *a, int n, T m) { for (int i = 0; i < n; i++) if (a[i] >= m) m = a[i]; return m; } \
  NI T lt_##t(const T *a, int n, T m) { for (int i = 0; i < n; i++) if (a[i] < m) m = a[i]; return m; } \
  NI T le_##t(const T *a, int n, T m) { for (int i = 0; i < n; i++) if (m >= a[i]) m = a[i]; return m; } \
  NI T keep_##t(const T *a, int n, T m) { for (int i = 0; i < n; i++) m = a[i] > m ? a[i] : m; return m; } \
  NI T take_##t(const T *a, int n, T m) { for (int i = 0; i < n; i++) m = m > a[i] ? m : a[i]; return m; } \
  NI T mkeep_##t(const T *a, int n, T m) { for (int i = 0; i < n; i++) m = (a[i] < m) ? a[i] : m; return m; } \
  NI T mtake_##t(const T *a, int n, T m) { for (int i = 0; i < n; i++) m = (m <= a[i]) ? m : a[i]; return m; } \
  NI T both_##t(const T *a, int n, T m) { T lo = m, hi = m; for (int i = 0; i < n; i++) { if (a[i] > hi) hi = a[i]; lo = lo < a[i] ? lo : a[i]; } return hi - lo; } \
  NI T fix_##t(const T *a, T m) { for (int i = 0; i < 24; i++) if (a[i] > m) m = a[i]; return m; }
KINDS(DEF)
NI double absd(const double *a, int n) { double m = 0; for (int i = 0; i < n; i++) if (fabs(a[i]) > m) m = fabs(a[i]); return m; }
NI double diff(const double *a, const double *b, int n) { double m = -1; for (int i = 0; i < n; i++) m = (a[i] - b[i]) * (a[i] - b[i]) > m ? (a[i] - b[i]) * (a[i] - b[i]) : m; return m; }
NI double widen(const float *a, int n) { double m = -1e300; for (int i = 0; i < n; i++) if (a[i] > m) m = a[i]; return m; }
NI double with_sum(const double *a, const double *b, int n, double *s) { double m = -5, t = 0; int c = 0; for (int i = 0; i < n; i++) { t += a[i] * b[i]; c += 3; if (a[i] > m) m = a[i]; } *s = t + c; return m; }
NI double stores(const double *a, double *o, int n) { double m = -5; for (int i = 0; i < n; i++) { o[i] = a[i] * 2; if (a[i] > m) m = a[i]; } return m; }
NI double elem(const double *a, double *o, int n) { for (int i = 0; i < n; i++) if (a[i] > o[0]) o[0] = a[i]; return o[0]; }
NI int counter(const double *a, int n, double *m) { int i; double x = a[0]; for (i = 0; i < n; i++) if (a[i] > x) x = a[i]; *m = x; return i; }
static unsigned long h = 9; static unsigned r = 77; static unsigned rnd(void) { return (r = r * 1103515245 + 12345) >> 8; }
static void put(const void *p, int z) { unsigned long w = 0; memcpy(&w, p, z); h = h * 1000003 ^ w; }
static void putd(double x) { put(&x, 8); }      /* all bits, those of a NaN too: the scalar loop copies them */
#define SPECIAL(T, k) ((k) == 0 ? (T)NAN : (k) == 1 ? (T)-0.0 : (k) == 2 ? (T)0.0 : (k) == 3 ? (T)INFINITY : (T)-INFINITY)
#define RUN(t, T) { static T a[96]; for (int mode = 0; mode < 7; mode++) for (int n = 0; n < 90; n += 1 + n / 12) { \
    for (int i = 0; i < 96; i++) { a[i] = (T)((int)(rnd() % 2001) - 1000); if (((T)0.5) != 0) { \
      if (mode == 1 && rnd() % 9 == 0) a[i] = SPECIAL(T, rnd() % 5); if (mode == 2) a[i] = rnd() % 2 ? (T)-0.0 : (T)0.0; if (mode == 3) a[i] = rnd() % 4 ? -a[i] * a[i] : (T)(rnd() % 2 ? -0.0 : 0.0); if (mode == 4) a[i] = rnd() % 4 ? a[i] * a[i] : (T)(rnd() % 2 ? -0.0 : 0.0); if (mode == 5 && i == (int)(rnd() % 90)) a[i] = (T)NAN; } } \
    T m0 = mode == 6 ? ((T)0.5 != 0 ? (T)NAN : (T)7) : mode == 3 ? (T)-5000 : a[0], v; int o = n % 4; \
    v = gt_##t(a + o, n, m0); put(&v, sizeof v); v = ge_##t(a + o, n, m0); put(&v, sizeof v); v = lt_##t(a + o, n, m0); put(&v, sizeof v); v = le_##t(a + o, n, m0); put(&v, sizeof v); v = keep_##t(a + o, n, m0); put(&v, sizeof v); v = take_##t(a + o, n, m0); put(&v, sizeof v); \
    v = mkeep_##t(a + o, n, m0); put(&v, sizeof v); v = mtake_##t(a + o, n, m0); put(&v, sizeof v); v = both_##t(a + o, n, m0); if (v == v) put(&v, sizeof v); v = fix_##t(a + o, m0); put(&v, sizeof v); } \
    printf(#T " %016lx\n", h); }
int main(void) {
    KINDS(RUN)
    static double a[100], b[100], o[100]; static float f[100];
    for (int k = 0; k < 40; k++) { for (int i = 0; i < 100; i++) { a[i] = (int)(rnd() % 401) - 200; b[i] = (int)(rnd() % 99) - 50; f[i] = a[i] / 3; if (k % 3 == 1 && rnd() % 30 == 0) a[i] = b[i] = f[i] = NAN; if (k % 5 == 4) a[i] = -fabs(a[i]) * (rnd() % 3 != 0); }
        int n = 20 + 2 * k; double s, x; putd(absd(a, n)); putd(diff(a, b, n)); putd(widen(f, n)); putd(with_sum(a, b, n, &s)); if (s == s) putd(s); putd(stores(a, o, n)); if (o[3] == o[3]) putd(o[3]); o[0] = -3; putd(elem(a, o, n)); put(&(int){counter(a, n, &x)}, 4); putd(x); }
    printf("%016lx\n", h); return 0; }
