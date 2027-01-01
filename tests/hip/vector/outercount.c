/* A sum inside whose terms compute with the counters, also through a function that only returns an expression (docs/vectorize.md, "A sum inside"). Compared with
   the same source compiled by another compiler. Functions named no_* must stay scalar or fall back. */
#include <stdio.h>
#include <string.h>
#define N 41
#define NI __attribute__((noinline))
double u[4 * N], v[4 * N], dc[N][N], da[N][N], db[N][N]; float fu[N], fv[N], fa[N][N], fb[N][N]; int iu[N], iv[N], ib[N][N]; double gd = 1.25; int gi = 3, hook_n;
double eval(int i, int j) { return 1.0 / ((i + j) * (i + j + 1) / 2 + i + 1); }
static float evalf(int a, int b) { return 1.0f / (a * b - 3000); }
static int evali(int i, int j) { return i * 100003 * j - i; }
static double mul(double x, double y) { return x * y; }
static float narrow(int i, int j) { return 1.0 / (i + j + 1); }
static double wide(double x, int j) { return x / (j + 100); }
static double short_(short i, int j) { return i * 2.0 + j; }
static double global(int i, int j) { return i * gd + j; }
static NI double kept(int i, int j) { return i * 2.0 - j; }
static int hook(int x) { hook_n += x; return x & 3; }
#define OUT for (i = 0; i < n; i++)
#define IN for (j = 0; j < n; j++)
NI void spec(int n, const double* x, double* y) { int i, j; OUT { y[i] = 0; IN y[i] += eval(i, j) * x[j]; } }
NI void spec_t(int n, const double* x, double* y) { int i, j; OUT { y[i] = 0; IN y[i] += eval(j, i) * x[j]; } }
NI void spec_decl(int n, const double* x, double* y) { for (int i = 0; i < n; i++) { double s = 0; for (int j = 0; j < n; ++j) s += eval(i, j) * x[j]; y[i] = s; } }
NI void spec_f(int n) { int i, j; OUT { float s = 0; IN s += evalf(i, j) * fu[j]; fv[i] = s; } }
NI void args(int n, double* y) { int i, j; OUT { double s = 0; IN s += eval(2 * i + 1, j + n) - eval(i, 3); y[i] = s; } }
NI void args1(int n, double* y) { int i, j; OUT { double s = 0; IN s += eval(2 * i + 1, j + n); y[i] = s; } }
NI void elems(int n) { int i, j, k; for (i = 0; i < 3; i++) for (j = 0; j < n; j++) { double s = 0; for (k = 0; k < n; k++) s += mul(da[i][k], db[k][j]); dc[i][j] = s; } }
NI void minus(int n, int m, double* y) { int i, j; for (i = -n; i < n; i++) { double s = 1; for (j = -m; j <= m; j++) s += (i * j - 5) / 8 * 0.5 - (double)(j - i) / 2 + (i - j) / 1073741824 - -i / 2; y[i + n] = s; } }
NI void wraps(int n, double* y) { int i, j; OUT { double s = 0; IN s -= (i + 40000) * (j + 70000) / 4 + 0x7fffffff * i; y[i] = s; } }
NI void mixed_f(int n, float x) { int i, j; OUT { float s = x; IN s += i * x + (float)(i - j) * fu[j] + fb[j][i]; fv[i] = s; } }
NI void ints(int n) { int i, j; OUT { int s = 0; IN s += ib[j][i] * (i - j) + evali(i, j); iv[i] = s; } }
NI void lanes_only(int n, double* y) { int i, j; OUT { double s = 0; IN s += da[2][j] * i; y[i] = s; } }
NI void adds(int n, double* y) { int i, j; OUT { double s = 0; IN s += eval(i, j); y[i] += s; } }
NI void after_j(int n, double* y) { int i, j; for (i = 0; i < n; i++) { double s = i; IN s += 1.0 / (i + j + 1); y[i] = s * i; } }
NI double down(int n, double* y) { int i, j = 0; double s = 0; OUT { s = 0; for (j = n - 1; j >= 0; j--) s += 1.0 / (i + j + 1); y[i] = s; } return s + i * 100 + j; }
/* look-alikes */
NI void no_intdiv(int n, double* y) { int i, j; OUT { double s = 0; IN s += 100 / (i + j + 1); y[i] = s; } }
NI void no_div3(int n, double* y) { int i, j; OUT { double s = 0; IN s += (i - 3 * j) / 3 * 1.5; y[i] = s; } }
NI void no_behind(int n, double* y) { int i, j; OUT { double s = 0; IN s += da[j][i]; y[i] = s + j; } }
NI void no_before(int n, double* y) { int i, j = 7; OUT { double s = j; IN s += da[j][i]; y[i] = s; } }
NI void no_unsigned(int n, double* y) { unsigned i, j; OUT { double s = 0; IN s += 1.0 / (i - j + 0.5); y[i] = s; } }
NI void no_long(long n, double* y) { long i, j; OUT { double s = 0; IN s += 1.0 / (i * 3000000000 + j + 1); y[i] = s; } }
NI void no_lit_div(int n, double* y) { int i, j; OUT { double s = 0; IN s += da[j][i] * (1 / 2) + i; y[i] = s; } }
NI void no_narrow(int n, double* y) { int i, j; OUT { double s = 0; IN s += narrow(i, j); y[i] = s; } }
NI void no_wide(int n, double* y) { int i, j; OUT { double s = 0; IN s += wide(i, j); y[i] = s; } }
NI void no_short(int n, double* y) { int i, j; OUT { double s = 0; IN s += short_(i * 5000, j); y[i] = s; } }
NI void no_global(int n, double* y) { int i, j; OUT { double s = 0; IN s += global(i, j); y[i] = s; } }
NI void no_kept(int n, double* y) { int i, j; OUT { double s = 0; IN s += kept(i, j); y[i] = s; } }
NI void no_effect(int n, double* y) { int i, j; OUT { double s = 0; IN s += eval(i, hook(j)); y[i] = s; } }
NI void no_effect2(int n, double* y) { int i, j; OUT { double s = 0; IN s += eval(i, gi++); y[i] = s; } }
NI void no_pointer(int n, double* y, double (*eval)(int, int)) { int i, j; OUT { double s = 0; IN s += eval(i, j); y[i] = s; } }
NI void no_triangle(int n, double* y) { int i, j; OUT { double s = 0; for (j = 0; j <= i; j++) s += eval(i, j); y[i] = s; } }
static void init(void) { unsigned r = 5; int i, j; gi = 3; for (i = 0; i < 4 * N; i++) u[i] = i / 3.0 + 1, v[i] = i;
  for (i = 0; i < N; i++) { fu[i] = i / 7.0f; fv[i] = i; iu[i] = i * i; iv[i] = 9; for (j = 0; j < N; j++) { r = r * 1103515245 + 12345; da[i][j] = (r >> 16) / 77.0; db[i][j] = (r >> 9) / 3.0; dc[i][j] = 1; fa[i][j] = r >> 20; fb[i][j] = (r >> 18) / 9.0f; ib[i][j] = r; } } }
static void show(const char* w, int n) { unsigned long h = 14695981039346656037ul; const unsigned char* p; size_t i;
#define M(x) for (p = (const unsigned char*)&x, i = 0; i < sizeof x; i++) h = (h ^ p[i]) * 1099511628211ul;
  M(u) M(v) M(dc) M(da) M(db) M(fu) M(fv) M(iv) M(ib) M(gi) M(hook_n) printf("%s %d %016lx\n", w, n, h); init(); }
int main(void) { int n, k; init();
  for (n = 0; n <= 37; n++) {
#define T(f) f(n, v); show(#f, n);
#define S(f) f(n, u, v); show(#f, n); for (k = 0; k < 9; k++) { f(n, u, u + k * 5); show(#f " alias", n); f(n, u + k * 5, u); show(#f " alias2", n); }
    S(spec) S(spec_t) S(spec_decl) spec_f(n); show("spec_f", n); T(args) T(args1) elems(n); show("elems", n); minus(n, 9, v); show("minus", n); T(wraps) mixed_f(n, 1.5f); show("mixed_f", n); ints(n); show("ints", n);
    T(lanes_only) T(adds) T(after_j) printf("%a\n", down(n, v)); show("down", n);
    T(no_intdiv) T(no_div3) T(no_behind) T(no_before) T(no_unsigned) T(no_long) T(no_lit_div) T(no_narrow) T(no_wide) T(no_short) T(no_global) T(no_kept) T(no_effect) T(no_effect2) T(no_triangle)
    no_pointer(n, v, kept); show("no_pointer", n); }
  return 0; }
