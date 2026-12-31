// Loop vectoriser: floating-point reductions. They reorder the additions (eight or four partial
// sums), so they are only vectorised with -fvectorize-fp-reassoc, and the result agrees with the
// sequential sum to rounding, not bit for bit. Prints "name value"; run.sh compares with gcc's
// output to a relative tolerance (1e-4 for float sums, 1e-11 for double; the data is all positive,
// so there is no cancellation).
#include <stdio.h>
#define NI __attribute__((noinline)) static
#define N 1003
static float fa[N], fb[N];
static double da[N], db[N];
NI float sum_f32(const float* a, int n) { float s = 0; for (int i = 0; i < n; i++) s += a[i]; return s; }
NI double sum_f64(const double* a, int n) { double s = 1.5; for (int i = 0; i < n; i++) s += a[i]; return s; }
NI float dot_f32(const float* a, const float* b, int n) { float s = 0; for (int i = 0; i < n; i++) s += a[i] * b[i]; return s; }
NI double dot_f64(const double* a, const double* b, int n) { double s = 0.0; for (int i = 0; i < n; i++) s += a[i] * b[i]; return s; }
NI double sub_f64(const double* a, const double* b, int n) { double s = 1e9; for (int i = 0; i < n; i++) s -= a[i] + b[i]; return s; }
NI double dsum_f32(const float* a, int n) { double s = 0; for (int i = 0; i < n; i++) s += a[i]; return s; }
NI double csum_f64(const double* a, const double* b, int n) { double s = 0; for (int i = 0; i < n; i++) if (a[i] > b[i]) s += a[i]; return s; }
NI float l2_f32(const float* a, const float* b, int n) { float s = 0; for (int i = 0; i < n; i++) s += (a[i] - b[i]) * (a[i] - b[i]); return s; }
// sums kept in an array element (forms.c: acc_*): without the switch the element is kept in a register
// and the loop stays scalar (bit-identical); with it the sum is split across lanes
NI void mv_f64(int n, int m, double* x, const double* A, const double* y) { for (int i = 0; i < n; i++) for (int j = 0; j < m; j++) x[i] += A[i * m + j] * y[j]; }
NI void ges_f64(int n, double* t, double* y, const double* a, const double* b, const double* x, int i) { for (int j = 0; j < n; j++) { t[i] = a[j] * x[j] + t[i]; y[i] = b[j] * x[j] + y[i]; } }
NI void tri_f64(int n, double* x, const double* L) { for (int i = 0; i < n; i++) for (int j = 0; j < i; j++) x[i] -= 1e-5 * L[i + j] * x[j]; }
NI float acc_f32(int n, float* x, const float* a, const float* b, int k) { for (int j = 0; j < n; j++) x[k] = x[k] + a[j] * b[j]; return x[k]; }
int main(void) {
    for (int i = 0; i < N; i++) { fa[i] = 1.0f + (i % 37) * 0.125f; fb[i] = 2.0f + (i % 11) * 0.5f; da[i] = 0.1 + (i % 53) * 0.37; db[i] = 3.0 + (i % 7) * 0.11; }
    static const int ns[] = {0, 1, 7, 8, 9, 31, 32, 33, 1000, N};
    for (unsigned k = 0; k < sizeof ns / sizeof *ns; k++) {
        int n = ns[k];
        printf("sum_f32_%d %.9g\n", n, sum_f32(fa, n));
        printf("sum_f64_%d %.17g\n", n, sum_f64(da, n));
        printf("dot_f32_%d %.9g\n", n, dot_f32(fa, fb, n));
        printf("dot_f64_%d %.17g\n", n, dot_f64(da, db, n));
        printf("sub_f64_%d %.17g\n", n, sub_f64(da, db, n));
        printf("dsum_f32_%d %.17g\n", n, dsum_f32(fa, n));
        printf("csum_f64_%d %.17g\n", n, csum_f64(da, db, n));
        printf("l2_f32_%d %.9g\n", n, l2_f32(fa, fb, n));
        { double x[3] = {0.5, 1.5, 2.5}; mv_f64(3, n % 300, x, da, db); printf("mv_f64_%d %.17g\n", n, x[0] + x[1] + x[2]); }
        { double t[2] = {1.0, 2.0}, y[2] = {3.0, 4.0}; ges_f64(n, t, y, da, db, da, 1); printf("ges_f64_%d %.17g\n", n, t[1] * 3 + y[1]); }
        { static double x[400]; for (int i = 0; i < 400; i++) x[i] = 1.0 + i % 5; tri_f64(n % 400, x, da); printf("tri_f64_%d %.17g\n", n, x[(n % 400) / 2] + x[n % 400 ? n % 400 - 1 : 0]); }
        { float x[4] = {1, 2, 3, 4}; printf("acc_f32_%d %.9g\n", n, acc_f32(n, x, fa, fb, 2)); }
    }
    return 0;
}
