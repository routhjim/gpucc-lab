/* The last columns of "a sum inside" as one vector that overlaps the one before. */
#include <stdio.h>
#include <string.h>
#define N 41
#define NI __attribute__((noinline))
float fa[N][N], fb[N][N], fc[N][N], fd[N][N]; double da[N][N], db[N][N], dc[N][N], dd[N][N]; int ia[N][N], ib[N][N], ic[N][N]; short sb[N][N]; long la[N][N], lb[N][N], lc[N][N];
double* rb[N]; double* rc[N]; int last;
#define NEST(J0) for (i = 0; i < 3; i++) for (j = J0; j < n; j++)
NI void f_lap(int n) { int i, j, k; NEST(0) { float s = 0; for (k = 0; k < 5; k++) s += fa[i][k] * fb[k][j]; fc[i][j] = s; } }
NI void d_lap(int n) { int i, j, k; NEST(1) { double s = 1; for (k = 0; k < 5; k++) s += da[i][k] * db[k][j]; dc[i][j] = s; } }
NI void i_lap(int n) { int i, j, k; NEST(0) { int s = 0; for (k = 0; k < 5; k++) s += ia[i][k] * sb[k][j]; ic[i][j] = s; } }
NI void l_lap(long n) { long i, j, k; NEST(3) { long s = 0; for (k = 0; k < 5; k++) s += la[i][k] - lb[k][j]; lc[i][j] = s; } }
NI void d_mem(int n) { int i, j, k; NEST(0) { dc[i][j] = 0; for (k = 0; k < 5; k++) dc[i][j] += da[i][k] * db[k][j]; } }
NI void d_two(int n) { int i, j, k; NEST(0) { double s = 0, t = 1; for (k = 0; k < 5; k++) { s += da[i][k] * db[k][j]; t -= db[k][j]; } dc[i][j] = s; dd[i][j] = t * s; } }
NI void d_rows(int n) { int i, j, k; NEST(0) { double s = 0; for (k = 0; k < 5; k++) s += da[i][k] * rb[k][j]; rc[i][j] = s; } }
NI double d_after(unsigned n) { unsigned j; int k; double s = 3; for (j = 0; j < n; j++) { s = 0; for (k = 0; k < 5; k++) s += da[3][k] * db[k][j]; dc[4][j] = s; } last = j; return s; }
NI void d_incl(int n) { int j, k; for (j = 2; j <= n; j++) { double s = 0; for (k = 4; k >= 0; k--) s += da[3][k] * db[k][j]; dc[4][j] = s; } last = j; }
/* must not do an instance twice */
NI void d_add(int n) { int i, j, k; NEST(0) { double s = 0; for (k = 0; k < 5; k++) s += da[i][k] * db[k][j]; dc[i][j] += s; } }
NI void f_addmem(int n) { int i, j, k; NEST(0) { fc[i][j] *= 0.5f; for (k = 0; k < 5; k++) fc[i][j] += fa[i][k] * fb[k][j]; } }
NI void d_start(int n) { int i, j, k; NEST(0) { double s = dc[i][j]; for (k = 0; k < 5; k++) s -= da[i][k] * db[k][j]; dc[i][j] = s; } }
NI void d_other(int n) { int i, j, k; NEST(0) { double s = 0, t = dd[i][j]; for (k = 0; k < 5; k++) { s += da[i][k] * db[k][j]; t += db[k][j]; } dc[i][j] = s; dd[i][j] = t; } }
NI void d_late(int n) { int i, j, k; NEST(0) { double s = 0; for (k = 0; k < 5; k++) s += da[i][k] * db[k][j]; dc[i][j] = s + dd[i][j]; dd[i][j] = s; } }
/* known counts */
#define LIT(n) NI void lit_##n(void) { int i, j, k; for (i = 0; i < 3; i++) for (j = 0; j < n; j++) { float s = 0; double t = 0; for (k = 0; k < 9; k++) s += fa[i][k] * fb[k][j]; fc[i][j] = s; } \
  for (i = 0; i < 3; i++) for (j = 2; j < n + 2; j++) { double t = 0; for (k = 0; k < 9; k++) t += da[i][k] * db[k][j]; dc[i][j] = t; } \
  for (i = 0; i < 3; i++) for (j = 0; j < n; j++) { float s = fc[i + 3][j]; for (k = 0; k < 9; k++) s += fa[i][k] * fb[k][j]; fc[i + 3][j] = s; } }
#define ALL(X) X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15) X(16) X(17) X(19) X(20) X(21) X(23) X(24) X(25) X(27) X(29) X(31) X(32) X(33) X(37)
ALL(LIT)
static void init(void) { unsigned r = 7; int i, j; for (i = 0; i < N; i++) { rb[i] = db[i]; rc[i] = dc[i]; for (j = 0; j < N; j++) { r = r * 1103515245 + 12345; fa[i][j] = (r >> 16) % 997 / 7.0f; fb[i][j] = (r >> 9) % 991 / 3.0f - 99; fc[i][j] = i - j; fd[i][j] = j;
  da[i][j] = fa[i][j] / 3.0; db[i][j] = fb[i][j] / 1.7; dc[i][j] = i * j; dd[i][j] = i + j; ia[i][j] = r * 77; ib[i][j] = r >> 3; ic[i][j] = 1; sb[i][j] = r >> 11; la[i][j] = (long)r * r; lb[i][j] = (long)r << 20; lc[i][j] = 4; } } }
static void show(const char* w, int n) { unsigned long h = 14695981039346656037ul; const unsigned char* p; size_t i;
#define M(x) for (p = (const unsigned char*)x, i = 0; i < sizeof x; i++) h = (h ^ p[i]) * 1099511628211ul;
  M(fa) M(fb) M(fc) M(da) M(db) M(dc) M(dd) M(ic) M(lc) printf("%s %d %d %016lx\n", w, n, last, h); init(); }
int main(void) { int n, k; init();
  for (n = 0; n <= 38; n++) {
#define T(f) f(n); show(#f, n);
    T(f_lap) T(d_lap) T(i_lap) T(l_lap) T(d_mem) T(d_two) T(d_rows) T(d_incl) T(d_add) T(f_addmem) T(d_start) T(d_other) T(d_late) printf("%a\n", d_after(n)); show("after", n);
    for (k = 0; k < 6; k++) { rc[k % 3] = k < 3 ? db[k] + k : da[0] + k; d_rows(n); show("rows alias", n); } }
#define C(n) lit_##n(); show("lit", n);
  ALL(C) return 0; }
