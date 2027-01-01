/* Vectors over the loop around a sum (docs/vectorize.md, "A sum inside"): every function is compared with the same source compiled by another
   compiler, so the program prints the bits of every result. The functions named no_* must stay as they are or fall back at run time. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define N 37
float fa[N][N], fb[N][N], fc[N][N];
double da[N][N], db[N][N], dc[N][N], dv[4 * N];
int ia[N][N], ib[N][N], ic[N][N];
unsigned ua[N][N], ub[N][N], uc[N][N];
short sa[N][N], sb[N][N], sc[N][N];
unsigned char ca[N][N], cb[N][N];
long la[N][N], lb[N][N], lc[N][N];
int hook_n, lim = N;
__attribute__((noinline)) int hook(int x) { hook_n += x; return x & 1; }
#define NI __attribute__((noinline))

NI void f_plain(int n) { int i, j, k; for (i = 0; i < n; i++) for (j = 0; j < n; j++) { float s = 0; for (k = 0; k < n; k++) s += fa[i][k] * fb[k][j]; fc[i][j] = s; } }
NI void d_plain(int n) { int i, j, k; for (i = 0; i < n; i++) for (j = 0; j < n; j++) { double s = 0.0; for (k = 0; k < n; k++) s += da[i][k] * db[k][j]; dc[i][j] = s; } }
NI void i_plain(int n) { int i, j, k; for (i = 0; i < n; i++) for (j = 0; j < n; j++) { int s = 0; for (k = 0; k < n; k++) s += ia[i][k] * ib[k][j]; ic[i][j] = s; } }
NI void u_plain(int n) { int i, j, k; for (i = 0; i < n; i++) for (j = 0; j < n; j++) { unsigned s = 7; for (k = 0; k < n; k++) s -= ua[i][k] * ub[k][j]; uc[i][j] = s; } }
NI void d_mem(int n) { int i, j, k; for (i = 0; i < n; i++) for (j = 0; j < n; j++) { dc[i][j] = 0; for (k = 0; k < n; k++) dc[i][j] = dc[i][j] + da[i][k] * db[k][j]; } }
NI void f_from_c(int n) { int i, j, k; for (i = 0; i < n; i++) for (j = 0; j < n; j++) { float s = fc[i][j]; for (k = 0; k < n; k++) s += fa[i][k] * fb[k][j]; fc[i][j] = s; } }
NI void f_from_x(int n, float x) { int i, j, k; for (i = 0; i < n; i++) for (j = 0; j < n; j++) { float s = x; for (k = 0; k < n; k++) s -= fb[k][j] / fa[i][k]; fc[i][j] += -s * 2; } }
NI void d_sub_rev(int n) { int i, j, k; for (i = 0; i < n; i++) for (j = 0; j < n; j++) { double s = 1, t = 0; for (k = 0; k < n; k++) { s = da[i][k] - s * 0.5; t = t + s * db[k][j]; } dc[i][j] = t; } }
NI double d_used_after(int n) { int j, k; double s = 3; for (j = 0; j < n; j++) { s = 0; for (k = 0; k < n; k++) s += da[3][k] * db[k][j]; dc[4][j] = s; } return s * 2 + j * 100 + k; }
NI float f_used_after(int n) { int j, k; float s = 3; for (j = 0; j < n; j++) { s = 0; for (k = 0; k < n; k++) s += fa[3][k] * fb[k][j]; fc[4][j] = s; } return s * 2 + j * 100 + k; }
NI void i_narrow(int n) { int i, j, k; for (i = 0; i < n; i++) for (j = 0; j < n; j++) { int s = 0; for (k = 0; k < n; k++) s += sa[i][k] * sb[k][j]; ic[i][j] = s; } }
NI void i_bytes(int n) { int i, j, k; for (i = 0; i < n; i++) for (j = 0; j < n; j++) { int s = 0; for (k = 0; k < n; k++) s += ca[i][k] * sb[k][j] - cb[k][j]; ic[i][j] = s; } }
NI void d_down(int n) { int i, j, k; for (i = 0; i < n; i++) for (j = 1; j <= n - 1; j++) { double s = 0; for (k = n - 1; k >= 0; k--) s += da[i][k] * db[k][j]; dc[i][j] = s; } }
NI void d_filter(double* restrict y, const double* x, const double* h, int n, int m) { int j, k; for (j = 0; j < n; j++) { double s = 0; for (k = 0; k < m; k++) s += h[k] * x[j + k]; y[j] = s; } }
NI void d_flat(double* c, double* a, double* b, int n, int w) { int i, j, k; for (i = 0; i < n; i++) for (j = 0; j < n; j++) { double s = 0; for (k = 0; k < n; k++) s += a[i * w + k] * b[k * w + j]; c[i * w + j] = s; } }
/* rows through pointers */
NI void i_rows(int rows, int cols, int** a, int** b, int** c) { int i, j, k, v; for (i = 0; i < rows; i++) for (j = 0; j < cols; j++) { v = 0; for (k = 0; k < cols; k++) v += a[i][k] * b[k][j]; c[i][j] = v; } }
NI void d_rows(int n, double** a, double** b, double** c) { int i, j, k; for (i = 0; i < n; i++) for (j = 0; j < n; j++) { double v = 0; for (k = 0; k < n; k++) v += a[i][k] * b[k][j]; c[i][j] = v; } }
NI void d_rows_mem(int n, double** a, double** b, double** c) { int i, j, k; for (i = 0; i < n; i++) for (j = 0; j < n; j++) for (k = 0; k < n; k++) c[i][j] += a[i][k] * b[k][j]; }
double* rp[N];
NI void d_rows_arr(int n, double* out) { int j, k; for (j = 0; j < n; j++) { double v = 0; for (k = 0; k < n; k++) v += da[1][k] * rp[k][j]; out[j] = v; } }
/* through a function */
void inner(float* r, float a[N][N], float b[N][N], int row, int col) { int i; *r = 0.0f; for (i = 0; i < N; i++) *r = *r + a[row][i] * b[i][col]; }
NI void f_call(void) { int i, j; for (i = 0; i < N; i++) for (j = 0; j < N; j++) inner(&fc[i][j], fa, fb, i, j); }
NI void f_call_alias(void) { int i, j; for (i = 0; i < N; i++) for (j = 0; j < N; j++) inner(&fa[i][j], fa, fb, i, j); }
NI void f_call_swapped(int n) { int i, j; for (i = 0; i < n; i++) for (j = 0; j < n; j++) inner(&fc[j][i], fa, fb, i, j); }
/* look-alikes */
NI void no_triangle(int n) { int i, j, k; for (i = 0; i < n; i++) for (j = 0; j < n; j++) { double s = 0; for (k = 0; k < j; k++) s += da[i][k] * db[k][j]; dc[i][j] = s; } }
NI void no_triangle2(int n) { int i, j, k; for (i = 0; i < n; i++) for (j = 0; j < n; j++) { double s = 0; for (k = j; k < n; k++) s += da[i][k] * db[k][j]; dc[i][j] = s; } }
NI void no_carried(int n) { int i, j, k; double s = 0; for (i = 0; i < n; i++) for (j = 0; j < n; j++) { for (k = 0; k < n; k++) s += da[i][k] * db[k][j]; dc[i][j] = s; } }
NI void no_break(int n) { int i, j, k; for (i = 0; i < n; i++) for (j = 0; j < n; j++) { double s = 0; for (k = 0; k < n; k++) { if (db[k][j] > 60) break; s += da[i][k] * db[k][j]; } dc[i][j] = s; } }
NI void no_call(int n) { int i, j, k; for (i = 0; i < n; i++) for (j = 0; j < n; j++) { double s = 0; for (k = 0; k < n; k++) s += da[i][k] * hook(k + j); dc[i][j] = s; } }
NI void no_store_in(int n) { int i, j, k; for (i = 0; i < n; i++) for (j = 0; j < n; j++) { double s = 0; for (k = 0; k < n; k++) { s += da[i][k] * db[k][j]; dv[k] = s; } dc[i][j] = s; } }
NI void no_stride(int n) { int j, k; for (j = 0; j < n / 2; j++) { double s = 0; for (k = 0; k < n; k++) s += da[2][k] * db[k][2 * j]; dc[1][j] = s; } }
NI void no_column(int n) { int j, k; for (j = 0; j < n; j++) { double s = 0; for (k = 0; k < n; k++) s += da[2][k] * db[j][k]; dc[1][j] = s; } }
NI void no_short(int n) { int i, j, k; for (i = 0; i < n; i++) for (j = 0; j < n; j++) { short s = 0; for (k = 0; k < n; k++) s += sa[i][k] * sb[k][j]; sc[i][j] = s; } }
NI void no_mixed(int n) { int i, j, k; for (i = 0; i < n; i++) for (j = 0; j < n; j++) { double s = 0; for (k = 0; k < n; k++) s += fa[i][k] * fb[k][j]; dc[i][j] = s; } }
NI void no_double_lit(int n) { int i, j, k; for (i = 0; i < n; i++) for (j = 0; j < n; j++) { float s = 0; for (k = 0; k < n; k++) s += fa[i][k] * fb[k][j] * 0.1; fc[i][j] = s; } }
NI void no_int_div(int n) { int i, j, k; for (i = 0; i < n; i++) for (j = 0; j < n; j++) { float s = 0; for (k = 0; k < n; k++) s += fb[k][j] * (k ? 1 : 2) + 1 / 2; fc[i][j] = s; } }
NI void l_sum(int n) { int i, j, k; for (i = 0; i < n; i++) for (j = 0; j < n; j++) { long s = 0; for (k = 0; k < n; k++) s += la[i][k] ^ lb[k][j]; lc[i][j] = s; } }
NI void l_add(int n) { int i, j, k; for (i = 0; i < n; i++) for (j = 0; j < n; j++) { long s = -1; for (k = 0; k < n; k++) s += la[i][k] - lb[k][j]; lc[i][j] = s; } }
NI void d_global_bound(void) { int i, j, k; for (i = 0; i < lim; i++) for (j = 0; j < lim; j++) { double s = 0; for (k = 0; k < lim; k++) s += da[i][k] * db[k][j]; dc[i][j] = s; } }
NI void i_over_bound(int* out, int n) { int j, k; for (j = 0; j < n; j++) { int s = 0; for (k = 0; k < lim; k++) s += ib[k][j]; out[j] = s & 7; } }
NI void u_wrap(float* x, unsigned off, unsigned n) { unsigned j, k; for (j = 0; j < n; j++) { float s = 0; for (k = 0; k < n; k++) s += fa[k][j] * x[j + off]; fc[0][j] = s; } }

static void init(void) {
    unsigned r = 12345; int i, j;
    for (i = 0; i < N; i++) for (j = 0; j < N; j++) {
        r = r * 1103515245 + 12345; fa[i][j] = (int)(r >> 16) % 1000 / 7.0f - 50.1f; r = r * 1103515245 + 12345; fb[i][j] = (int)(r >> 16) % 1000 / 9.0f - 30.3f;
        da[i][j] = fa[i][j] / 3.0; db[i][j] = fb[i][j] / 1.7; fc[i][j] = i - j; dc[i][j] = i * j;
        ia[i][j] = r * 77; ib[i][j] = r >> 3; ic[i][j] = 1; ua[i][j] = r ^ 99; ub[i][j] = r * r; uc[i][j] = 2; sa[i][j] = r >> 8; sb[i][j] = r >> 11; sc[i][j] = 3;
        ca[i][j] = r >> 13; cb[i][j] = r >> 17; la[i][j] = (long)r * r; lb[i][j] = (long)r << 20; lc[i][j] = 4;
    }
    for (i = 0; i < 4 * N; i++) dv[i] = i / 7.0;
    lim = N;
}
static unsigned long h;
static void mix(const void* p, size_t n) { const unsigned char* c = p; while (n--) h = (h ^ *c++) * 1099511628211ul; }
static void show(const char* what, int n) {
    h = 14695981039346656037ul;
#define M(x) mix(x, sizeof x)
    M(fa); M(fb); M(fc); M(da); M(db); M(dc); M(dv); M(ia); M(ib); M(ic); M(ua); M(ub); M(uc); M(sa); M(sb); M(sc); M(la); M(lb); M(lc); mix(&lim, 4); mix(&hook_n, 4);
    printf("%s %d %016lx\n", what, n, h);
    init();
}
int main(void) {
    static const int sz[] = {0, 1, 2, 3, 4, 5, 7, 8, 10, 12, 15, 16, 17, 20, 24, 31, 32, 36, 37};
    int x, i, k; double *A[N], *B[N], *C[N]; int *P[N], *Q[N], *R[N];
    init();
    for (x = 0; x < (int)(sizeof sz / sizeof sz[0]); x++) {
        const int n = sz[x];
#define T(f) f(n); show(#f, n);
        T(f_plain) T(d_plain) T(i_plain) T(u_plain) T(d_mem) T(f_from_c) T(d_sub_rev) T(i_narrow) T(i_bytes) T(d_down) T(f_call_swapped)
        T(no_triangle) T(no_triangle2) T(no_carried) T(no_break) T(no_call) T(no_store_in) T(no_stride) T(no_column) T(no_short) T(no_mixed) T(no_double_lit) T(no_int_div) T(l_sum) T(l_add)
        f_from_x(n, 1.5f); show("f_from_x", n);
        printf("%a %a\n", n ? d_used_after(n) : 0, n ? f_used_after(n) : 0); show("used_after", n);
        d_filter(dv, da[0], db[0], n, 5); show("filter", n);
        d_flat(dc[0], da[0], db[0], n, N); show("flat", n);
        for (k = 0; k < 12; k++) d_flat(da[0] + k * 5, da[0], db[0], n < 30 ? n : 30, N), d_flat(db[0] + 7 * k, da[0], db[0], n < 30 ? n : 30, N);      /* c over a, c over b */
        show("flat alias", n);
        u_wrap(fb[1], 2, n); show("unsigned", n);
        lim = n; d_global_bound(); show("global bound", n);
        lim = 9; i_over_bound(&lim, 1); i_over_bound(ic[3], n); show("over bound", n);
        for (i = 0; i < N; i++) { A[i] = da[i]; B[i] = db[N - 1 - i]; C[i] = dc[i]; P[i] = ia[i]; Q[i] = ib[(i * 5) % N]; R[i] = ic[i]; rp[i] = db[i]; }
        i_rows(n, n, P, Q, R); show("i_rows", n);
        d_rows(n, A, B, C); show("d_rows", n);
        d_rows_mem(n, A, B, C); show("d_rows_mem", n);
        d_rows_arr(n, dv); show("d_rows_arr", n);
        for (k = 0; k < 8; k++) {                                                          /* one row of b, or part of it, is a row of c; c is a; rows of a twice */
            C[k] = B[n ? (k * 3) % n : 0] + k % 3 - (k == 4 && B[n ? 12 % n : 0] > db[0]); d_rows(n, A, B, C); d_rows_mem(n < 30 ? n : 30, A, B, C); show("d_rows alias b", n);
            C[k] = A[k] + (k & 1); d_rows(n < 36 ? n : 36, A, B, C); show("d_rows alias a", n);
            R[k] = Q[k] + k % 2; i_rows(n < 36 ? n : 36, n < 36 ? n : 36, P, Q, R); show("i_rows alias", n);
        }
        rp[2] = dv + 3; rp[5] = dv + 2 * N; d_rows_arr(n, dv); show("d_rows_arr alias", n);
        i_rows(n, n, P, P, P); show("i_rows all one", n);
    }
    f_call(); show("call", N); f_call_alias(); show("call alias", N);
    return 0;
}
