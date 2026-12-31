/* Loops split at one step, nests with the first pass on its own, nests with several inner loops
   (docs/vectorize.md). Prints one checksum per function; compared with gcc, and between gpucc with the
   vectoriser on and off. All data is generated so that no signed overflow happens. */
#include <stdio.h>
#include <string.h>
#define N 40
static unsigned seed;
static int rnd(int m) { seed = seed * 1103515245u + 12345u; return (int)((seed >> 16) % (unsigned)m); }
static unsigned long h;
static void mix(const void *p, size_t n) { const unsigned char *c = p; for (size_t i = 0; i < n; i++) h = h * 1099511628211ul + c[i] + 1; }
static int A[N][N], B[N][N]; static double D[N][N], E[N][N], F[N][N], G[N][N]; static long L[N][N];
static void fill(void) {
    for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) {
        A[i][j] = rnd(200) - 60; B[i][j] = rnd(100); L[i][j] = rnd(1000) - 300;
        D[i][j] = rnd(1000) / 7.0; E[i][j] = rnd(1000) / 3.0 - 100; F[i][j] = rnd(50) - 25; G[i][j] = rnd(9) * 0.1; }
}
/* ---- split ---- */
__attribute__((noinline)) static void s_row(int p[N][N], int q[N][N], int i, int k, int s, int n) {
    int j;
    for (j = s; j < n; j++) p[i][j] = p[i][j] < p[i][k] + q[k][j] ? p[i][j] : p[i][k] + q[k][j];
    h += (unsigned)j;
}
__attribute__((noinline)) static void s_decl(long p[N][N], int i, long k, long n) {
    for (long j = 0; j < n; j++) { p[i][j] -= p[i][k] & 15; }
}
__attribute__((noinline)) static void s_ptr(int *a, const int *b, int k, int n) {
    int j;
    for (j = 1 + 0 * 0; j < n; j++) a[j] = a[k] + b[j];
    for (j = 0; j < n; j++) a[j] = (a[k] & 63) + b[j];
    h += (unsigned)j;
}
__attribute__((noinline)) static void s_dbl(double *a, const double *b, int k, int n) {
    for (int j = 0; j < n; j++) a[j] = a[j] * 0.5 + a[k] * b[j];
}
__attribute__((noinline)) static void s_store_k(int *a, int *kp, int n) {      /* the store may hit *kp, not the local k */
    int k = *kp, j;
    for (j = 0; j < n; j++) a[j] = (a[k] & 31) + 1;
    h += (unsigned)k;
}
/* look-alikes that must stay as they are */
__attribute__((noinline)) static void n_addr(int *a, int n) {
    int k = 3, j; int *pk = &k;
    if (n > 20) pk = &a[5];
    for (j = 0; j < n; j++) { a[j] = (a[k] & 7) + j % 2 * 0 + 1; }
    h += (unsigned)*pk;
}
__attribute__((noinline)) static int n_break(int *a, int k, int n) {
    int j;
    for (j = 0; j < n; j++) { a[j] = a[k] & 1023; if (a[j] == 77) break; }
    return j;
}
__attribute__((noinline)) static void n_kwrite(int *a, int n) {
    int k = 0, j;
    for (j = 0; j < n; j++) { a[j] = (a[k] & 255) + 1; k = a[j] % 7 & 3; }
}
__attribute__((noinline)) static void n_uns(int *a, unsigned k, int n) {
    int j;
    for (j = 0; j < n; j++) a[j] = (a[k] & 255) + 1;
}
/* ---- first pass on its own ---- */
__attribute__((noinline)) static void p_cov(double d[N][N], double c[N][N], int n, int m) {
    int i, j = 0, k = 0;
    for (i = 0; i < m; i++)
        for (j = i; j < m; j++) {
            c[i][j] = 0.0;
            for (k = 0; k < n; k++) c[i][j] += d[k][i] * d[k][j];
            c[i][j] /= 3.5;
            c[j][i] = c[i][j];
        }
    h += (unsigned)(i * 100 + j * 10 + k);
}
__attribute__((noinline)) static void p_decl(double d[N][N], double c[N][N], int n, int m) {
    for (int i = 0; i < m; i++)
        for (int j = i; j <= m - 1; j++) {
            c[i][j] = 1.0;
            for (int k = 0; k < n; k++) c[i][j] += d[k][i] * d[k][j];
            c[j][i] = c[i][j];
        }
}
/* ---- several inner loops, and elements selected by both counters ---- */
__attribute__((noinline)) static void m_gs(double a[N][N], double r[N][N], double q[N][N], int k, int m, int n) {
    int i, j;
    for (j = k + 1; j < n; j++) {
        r[k][j] = 0.0;
        for (i = 0; i < m; i++) r[k][j] += q[i][k] * a[i][j];
        for (i = 0; i < m; i++) a[i][j] = a[i][j] - q[i][k] * r[k][j];
    }
    h += (unsigned)j;
}
__attribute__((noinline)) static void m_col(double a[N][N], double b[N][N], double x[N], int m, int n) {
    int i, j;
    for (j = 0; j < n; j++) {
        for (i = 0; i < m; i++) a[i][j] = b[i][j] * 2.0;
        x[j] = 1.0;
        for (i = 0; i < m; i++) { a[i][j] += b[i][j]; x[j] += a[i][j]; }
        x[j] *= 0.5;
    }
}
__attribute__((noinline)) static void m_diffhdr(double a[N][N], double x[N], int m, int n) {   /* other bounds: left alone */
    int i, j;
    for (j = 0; j < n; j++) {
        x[j] = 0.0;
        for (i = 0; i < m; i++) x[j] += a[i][j];
        for (i = 1; i < m; i++) a[i][j] -= x[j];
    }
}
__attribute__((noinline)) static void m_shift(double a[N][N], int m, int n) {                  /* column j reads column j - 1 */
    int i, j;
    for (j = 1; j < n; j++)
        for (i = 0; i < m; i++) a[i][j] = a[i][j] + a[i][j - 1] * 0.25;
}
__attribute__((noinline)) static void m_flat(double *a, const double *b, int w, int m, int n) { /* a[i * w + j]: i and j share a subscript */
    int i, j;
    for (j = 0; j < n; j++)
        for (i = 0; i < m; i++) a[i * w + j] = a[i * w + j] * 0.5 + b[i * w + j];
}
#define T(name, ...) T_(name, __VA_ARGS__)
#define T_(name, call, obj) do { h = 7; for (int r = 0; r < 60; r++) { seed = (unsigned)r * 7919u + 1u; fill(); int n = r < 12 ? r % 5 : 1 + rnd(N - 1), m = r < 12 ? r / 4 : rnd(N - 1); \
    int k = r % 7 == 0 ? n : r % 7 == 1 ? 0 : r % 7 == 2 && n > 0 ? n - 1 : rnd(N - 1); int i = r % 3 == 0 ? k : rnd(N - 1); (void)m; (void)k; (void)i; call; mix(obj, sizeof obj); } printf("%s %lx\n", name, h); } while (0)
int main(void) {
    T("s_row_same", s_row(A, A, i, k, 0, n), A);
    T("s_row_two", s_row(A, B, i, k, 0, n), A);
    T("s_row_start", s_row(A, A, i, k, rnd(6), n), A);
    T("s_decl", s_decl(L, i, k, n), L);
    T("s_ptr", s_ptr(A[i], B[k], k, n), A);
    T("s_ptr_over", { int x = rnd(50); int y = rnd(50); s_ptr(&A[0][0] + x, &A[0][0] + y, k, n); }, A);
    T("s_dbl", s_dbl(D[i], E[k], k, n), D);
    T("s_dbl_over", { int x = rnd(9); int y = rnd(9); s_dbl(&D[0][0] + x, &D[0][0] + y, k, n); }, D);
    T("s_store_k", { A[3][5] = rnd(N - 1); s_store_k(A[3], &A[3][5], n); }, A);
    T("n_addr", n_addr(A[i], n), A);
    T("n_break", h += (unsigned)n_break(A[i], k, n), A);
    T("n_kwrite", n_kwrite(A[i], n), A);
    T("n_uns", n_uns(A[i], (unsigned)k, n), A);
    T("p_cov", p_cov(D, E, m, n), E);
    T("p_cov_over", p_cov(D, D, m, n), D);
    T("p_decl", p_decl(D, E, m, n), E);
    T("m_gs", m_gs(D, E, F, k, m, n), D);
    T("m_gs_r", m_gs(D, E, F, k, m, n), E);
    T("m_gs_same", m_gs(F, G, F, k, m, n), F);
    T("m_gs_over", m_gs(F, F, G, k, m, n), F);
    T("m_col", m_col(D, E, F[2], m, n), D);
    T("m_col_x", m_col(D, E, D[3], m, n), D);
    T("m_col_same", m_col(D, D, F[2], m, n), D);
    T("m_diffhdr", m_diffhdr(D, F[1], m, n), D);
    T("m_shift", m_shift(D, m, n), D);
    T("m_flat", m_flat(&D[0][0], &E[0][0], 1 + r % (N - 1), m, n), D);
    return 0;
}
