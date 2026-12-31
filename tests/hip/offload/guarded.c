/* Loop nests that have the shape of a matrix multiply, are big enough for the GPU with the default
 * threshold, and still must run on the CPU: the element types differ, the arrays are rows of
 * pointers, the arrays overlap, a counter or bound has a type the rewrite does not accept, the
 * row stride is shorter than the row. The run-time library must report "ran on the GPU" only for
 * the first two (integers, which are fine), and the output is bit-identical to gcc's. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define N 130
static double A[N][N], B[N][N], C[N][N];
static volatile double V[N][N];
typedef volatile double vdouble;
static vdouble V2[N][N];
static float fC[N][N];
static int iA[N][N], iB[N][N], iC[N][N];
static long lA[N * N], lB[N * N], lC[N * N];
static double *rA[N], *rB[N], *rC[N];
static double big[3 * N * N];

static void g_int(void)   { for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) for (int k = 0; k < N; k++) iC[i][j] += iA[i][k] * iB[k][j]; }
static void g_long(long* c, const long* a, const long* b, int n) { for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) for (int k = 0; k < n; k++) c[i * n + j] += a[i * n + k] * b[k * n + j]; }
static void w_long(void)  { g_long(lC, lA, lB, N); }
static void g_rows(double** c, double** a, double** b, int n) { for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) for (int k = 0; k < n; k++) c[i][j] += a[i][k] * b[k][j]; }
static void w_rows(void)  { g_rows(rC, rA, rB, N); }
static void g_rowarr(void) { for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) for (int k = 0; k < N; k++) rC[i][j] += rA[i][k] * rB[k][j]; }
static void g_mixed(void) { for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) for (int k = 0; k < N; k++) fC[i][j] += A[i][k] * B[k][j]; }
static void g_flat(double* c, const double* a, const double* b, int n, int ld) { for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) for (int k = 0; k < n; k++) c[i * ld + j] += a[i * n + k] * b[k * n + j]; }
static void w_overlap_a(void) { memcpy(big, A, sizeof A); memcpy(big + 2 * N * N, B, sizeof B); g_flat(big + N, big, big + 2 * N * N, N, N); memcpy(C, big + N, sizeof C); }
static void w_overlap_b(void) { memcpy(big, A, sizeof A); memcpy(big + N * N, B, sizeof B); g_flat(big + N * N, big, big + N * N, N, N); memcpy(C, big + N * N, sizeof C); }
static void w_stride(void) { g_flat(&C[0][0], &A[0][0], &B[0][0], N, N - 1); }   /* rows of C overlap each other */
static void g_short(void) { short i, j, k; for (i = 0; i < N; i++) for (j = 0; j < N; j++) for (k = 0; k < N; k++) C[i][j] += A[i][k] * B[k][j]; }
typedef short small_t;
static void g_small_t(void) { for (small_t i = 0; i < N; i++) for (int j = 0; j < N; j++) for (int k = 0; k < N; k++) C[i][j] += A[i][k] * B[k][j]; }
static void g_dbound(double n) { for (int i = 0; i < n; i++) for (int j = 0; j < N; j++) for (int k = 0; k < N; k++) C[i][j] += A[i][k] * B[k][j]; }
static void w_dbound(void) { g_dbound(N - 0.5); }
static void g_narrow(void) { for (int i = 0; i < N; i++) for (int k = 0; k < N; k++) { float t = A[i][k]; for (int j = 0; j < N; j++) C[i][j] += t * B[k][j]; } }
static void g_volatile(void) { for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) for (int k = 0; k < N; k++) C[i][j] += V[i][k] * B[k][j]; }
static void g_volatile2(void) { for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) for (int k = 0; k < N; k++) C[i][j] += A[i][k] * V2[k][j]; }
static void g_vscale(volatile double* s) { for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) for (int k = 0; k < N; k++) C[i][j] += *s * A[i][k] * B[k][j]; }
static void g_vscale2(volatile double s) { for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) for (int k = 0; k < N; k++) C[i][j] += s * A[i][k] * B[k][j]; }
static void w_vscale(void) { volatile double s = 1.25; g_vscale(&s); g_vscale2(s); }
static void g_dot(double* c, const double* a, const double* b, int k_) { for (int i = 0; i < 1; i++) for (int j = 0; j < 1; j++) for (int k = 0; k < k_; k++) c[i * 1 + j] += a[i * k_ + k] * b[k * 1 + j]; }
static void w_dot(void)   { g_dot(&C[0][0], &A[0][0], &B[0][0], N * N); }
static void g_tiny(void)  { for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) for (int k = 0; k < 4; k++) C[i][j] += A[i][k] * B[k][j]; }
static void g_thin(void)  { for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) for (int k = 0; k < N; k++) C[i][j] += A[i][k] * B[k][j]; }   /* one long side, small product */

static void (*const fns[])(void) = { g_int, w_long, w_rows, g_rowarr, g_mixed, w_overlap_a, w_overlap_b, w_stride, g_short, g_small_t, w_dbound, g_narrow,
                                     g_volatile, g_volatile2, w_vscale, w_dot, g_tiny, g_thin };

static unsigned long long hash(unsigned long long h, const void* p, size_t n) {
    for (size_t i = 0; i < n; i++) { h ^= ((const unsigned char*)p)[i]; h *= 1099511628211ull; }
    return h;
}

int main(void) {
    for (int i = 0; i < N; i++) { rA[i] = malloc(N * sizeof(double)); rB[i] = malloc(N * sizeof(double)); rC[i] = malloc(N * sizeof(double)); }
    unsigned s = 5;
    for (unsigned f = 0; f < sizeof fns / sizeof fns[0]; f++) {
        for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) {
            s = s * 1103515245u + 12345u; A[i][j] = (double)(s >> 8) / (1 << 24); V[i][j] = A[i][j]; rA[i][j] = A[i][j]; iA[i][j] = (int)(s >> 20); lA[i * N + j] = iA[i][j];
            s = s * 1103515245u + 12345u; B[i][j] = (double)(s >> 8) / (1 << 24); rB[i][j] = B[i][j]; V2[i][j] = B[i][j]; iB[i][j] = (int)(s >> 20); lB[i * N + j] = iB[i][j];
            C[i][j] = 0.25 * (i - j); rC[i][j] = C[i][j]; fC[i][j] = (float)C[i][j]; iC[i][j] = i - j; lC[i * N + j] = i - j;
        }
        fns[f]();
        unsigned long long h = 1469598103934665603ull;
        h = hash(h, C, sizeof C); h = hash(h, fC, sizeof fC); h = hash(h, iC, sizeof iC); h = hash(h, lC, sizeof lC);
        for (int i = 0; i < N; i++) h = hash(h, rC[i], N * sizeof(double));
        printf("%2u %016llx\n", f, h);
    }
    return 0;
}
