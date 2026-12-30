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
    }
    return 0;
}
