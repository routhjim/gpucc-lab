/* Loop nests that look like a matrix multiply but are not one of the accepted forms.
 * -fgpu-offload must leave every one alone: no nest reported, and the object file is the same as
 * without the flag. Output is bit-identical to gcc's. */
#include <stdio.h>
#include <string.h>

#define N 12
static double A[N][N], B[N][N], C[N][N];
static int hits;
static double bump(double x) { hits++; return x; }

static void m_step2(void)    { for (int i = 0; i < N; i += 2) for (int j = 0; j < N; j++) for (int k = 0; k < N; k++) C[i][j] += A[i][k] * B[k][j]; }
static void m_start1(void)   { for (int i = 1; i < N; i++) for (int j = 0; j < N; j++) for (int k = 0; k < N; k++) C[i][j] += A[i][k] * B[k][j]; }
static void m_le(void)       { for (int i = 0; i <= N - 1; i++) for (int j = 0; j < N; j++) for (int k = 0; k < N; k++) C[i][j] += A[i][k] * B[k][j]; }
static void m_down(void)     { for (int i = N - 1; i >= 0; i--) for (int j = 0; j < N; j++) for (int k = 0; k < N; k++) C[i][j] += A[i][k] * B[k][j]; }
static void m_tri(void)      { for (int i = 0; i < N; i++) for (int j = 0; j < i; j++) for (int k = 0; k < N; k++) C[i][j] += A[i][k] * B[k][j]; }
static void m_tri_k(void)    { for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) for (int k = 0; k < j; k++) C[i][j] += A[i][k] * B[k][j]; }
static void m_extra(void)    { for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) for (int k = 0; k < N; k++) { C[i][j] += A[i][k] * B[k][j]; hits++; } }
static void m_call(void)     { for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) for (int k = 0; k < N; k++) C[i][j] += bump(A[i][k]) * B[k][j]; }
static void m_minus(void)    { for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) for (int k = 0; k < N; k++) C[i][j] = C[i][j] - A[i][k] * B[k][j]; }
static void m_plus1(void)    { for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) for (int k = 0; k < N; k++) C[i][j] += A[i][k] * B[k][j] + 1.0; }
static void m_div(void)      { for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) for (int k = 0; k < N; k++) C[i][j] += A[i][k] / (B[k][j] + 3.0); }
static void m_elem(void)     { for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) for (int k = 0; k < N; k++) C[i][j] += A[i][k] * B[i][j]; }
static void m_diag(void)     { for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) for (int k = 0; k < N; k++) C[i][i] += A[i][k] * B[k][j]; }
static void m_three(void)    { for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) for (int k = 0; k < N; k++) C[i][j] += A[i][k] * B[k][j] * A[k][j]; }
static void m_inplace(void)  { for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) for (int k = 0; k < N; k++) C[i][j] += C[i][k] * B[k][j]; }
static void m_counter(void)  { for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) for (int k = 0; k < N; k++) C[i][j] += k * A[i][k] * B[k][j]; }
static void m_other0(void)   { for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) { A[i][j] = 0; for (int k = 0; k < N; k++) C[i][j] += A[i][k] * B[k][j]; } }
static void m_late0(void)    { for (int i = 0; i < N; i++) for (int k = 0; k < N; k++) for (int j = 0; j < N; j++) { C[i][j] = 0; C[i][j] += A[i][k] * B[k][j]; } }
static void m_zero_k(void)   { for (int i = 0; i < N; i++) for (int k = 0; k < N; k++) { C[i][k] = 0; for (int j = 0; j < N; j++) C[i][j] += A[i][k] * B[k][j]; } }
static void m_expr_bound(void) { int n = N / 2; for (int i = 0; i < n * 2; i++) for (int j = 0; j < N; j++) for (int k = 0; k < N; k++) C[i][j] += A[i][k] * B[k][j]; }
static void m_same_ctr(void) { for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) for (int j2 = 0; j2 < N; j2++) C[i][j] += A[i][j] * B[j][j2]; }
static void m_two_deep(void) { for (int i = 0; i < N; i++) for (int k = 0; k < N; k++) C[i][k] += A[i][k] * B[k][i]; }
static void m_while(void)    { for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) { int k = 0; while (k < N) { C[i][j] += A[i][k] * B[k][j]; k++; } } }
static void m_if(void)       { for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) for (int k = 0; k < N; k++) if (k != j) C[i][j] += A[i][k] * B[k][j]; }
static void m_acc_outer(void) { double s = 0; for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) { for (int k = 0; k < N; k++) s += A[i][k] * B[k][j]; C[i][j] = s; } }
static void m_acc_scaled(void) { for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) { double s = 0; for (int k = 0; k < N; k++) s += A[i][k] * B[k][j]; C[i][j] = 2 * s; } }
static void m_offset(void)   { for (int i = 0; i < N - 1; i++) for (int j = 0; j < N; j++) for (int k = 0; k < N; k++) C[i][j] += A[i][k] * B[k][j]; }
static void m_shift(double* c, const double* a, const double* b, int n) { for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) for (int k = 0; k < n - 1; k++) c[i * n + j] += a[i * n + k + 1] * b[k * n + j]; }
static void m_flat_bad(double* c, const double* a, const double* b, int n) { for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) for (int k = 0; k < n; k++) c[i * n + j] += a[i * k + k] * b[k * n + j]; }
static void m_1d(double* c, const double* a, const double* b, int n) { for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) for (int k = 0; k < n; k++) c[i] += a[j] * b[k]; }
static void w_shift(void) { m_shift(&C[0][0], &A[0][0], &B[0][0], N); }
static void w_flat_bad(void) { m_flat_bad(&C[0][0], &A[0][0], &B[0][0], N); }
static void w_1d(void) { m_1d(&C[0][0], &A[0][0], &B[0][0], N); }

static void (*const fns[])(void) = { m_step2, m_start1, m_le, m_down, m_tri, m_tri_k, m_extra, m_call, m_minus, m_plus1, m_div, m_elem, m_diag,
    m_three, m_inplace, m_counter, m_other0, m_late0, m_zero_k, m_expr_bound, m_same_ctr, m_two_deep, m_while, m_if, m_acc_outer, m_acc_scaled,
    m_offset, w_shift, w_flat_bad, w_1d };

int main(void) {
    unsigned s = 3;
    for (unsigned f = 0; f < sizeof fns / sizeof fns[0]; f++) {
        for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) {
            s = s * 1103515245u + 12345u; A[i][j] = (double)(s >> 8) / (1 << 24);
            s = s * 1103515245u + 12345u; B[i][j] = (double)(s >> 8) / (1 << 24);
            C[i][j] = 0.25 * (i - j);
        }
        hits = 0;
        fns[f]();
        unsigned long long h = 1469598103934665603ull;
        for (size_t i = 0; i < sizeof C; i++) { h ^= ((unsigned char*)C)[i]; h *= 1099511628211ull; }
        for (size_t i = 0; i < sizeof A; i++) { h ^= ((unsigned char*)A)[i]; h *= 1099511628211ull; }
        printf("%2u %016llx %d\n", f, h, hits);
    }
    return 0;
}
