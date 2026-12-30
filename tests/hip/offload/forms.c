/* Loop nests that -fgpu-offload must recognise, one per function. Each result is checked against a
 * reference computed with while loops (which are never recognised). Output: one line per form with
 * a hash of the result bytes, the counters after the nest, and the largest relative error.
 * On the CPU path the whole output is bit-identical to gcc's; on the GPU path only the error column
 * is meaningful (run.sh checks it against a tolerance). */
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#define N 37
#define M 29
#define K 23

static double A[N][K], B[K][M], C[N][M], At[K][N], Bt[M][K], C0[N][M], R[N][M];
static float fA[N][K], fB[K][M], fC[N][M], fC0[N][M];
static double W[N][M + 5];          /* a result with a row stride larger than its rows */
static int ci, cj, ck;              /* counter values after the nest, when the form exposes them */

/* ---- two-dimensional arrays, the six loop orders ---- */
static void f_ijk(void) { int i, j, k; for (i = 0; i < N; i++) for (j = 0; j < M; j++) for (k = 0; k < K; k++) C[i][j] += A[i][k] * B[k][j]; ci = i; cj = j; ck = k; }
static void f_ikj(void) { for (size_t i = 0; i < N; i++) for (int k = 0; k < K; k++) for (int j = 0; j < M; j++) C[i][j] += A[i][k] * B[k][j]; }
static void f_jik(void) { for (int j = 0; j < M; j++) for (int i = 0; i < N; i++) for (int k = 0; k < K; k++) C[i][j] += A[i][k] * B[k][j]; }
static void f_jki(void) { for (int j = 0; j < M; j++) for (int k = 0; k < K; k++) for (int i = 0; i < N; i++) C[i][j] += A[i][k] * B[k][j]; }
static void f_kij(void) { for (int k = 0; k < K; k++) for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) C[i][j] += A[i][k] * B[k][j]; }
static void f_kji(void) { int i, j, k; for (k = 0; k < K; k++) for (j = 0; j < M; j++) for (i = 0; i < N; i++) C[i][j] += A[i][k] * B[k][j]; ci = i; cj = j; ck = k; }

/* ---- parameters, scale factors, spellings of the statement ---- */
static void p_alpha(int n, int m, int k_, double alpha, double c[N][M], double a[N][K], double b[K][M]) {
    int i, j, k;
    for (i = 0; i < n; i++) for (j = 0; j < m; j++) for (k = 0; k < k_; k++) c[i][j] += alpha * a[i][k] * b[k][j];
    ci = i; cj = j; ck = k;
}
static void f_alpha(void) { p_alpha(N, M, K, 1.5, C, A, B); }
static void p_rowptr(long n, unsigned m, int k_, double (*c)[M], const double (*a)[K], const double (*b)[M]) {
    for (unsigned i = 0; i < n; ++i) { for (unsigned j = 0; j < m; j += 1) { for (long k = 0; k < k_; k = k + 1) { c[i][j] = c[i][j] + b[k][j] * a[i][k]; } } }
}
static void f_rowptr(void) { p_rowptr(N, M, K, C, A, B); }
static void f_sum_rhs(void) { for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) for (int k = 0; k < K; k++) C[i][j] = A[i][k] * B[k][j] * 2.0 + C[i][j]; }
static void f_zero(void) {   /* PolyBench 3mm */
    int i, j, k;
    for (i = 0; i < N; i++)
        for (j = 0; j < M; j++) {
            C[i][j] = 0.0;
            for (k = 0; k < K; ++k) C[i][j] += A[i][k] * B[k][j];
        }
    ci = i; cj = j; ck = k;
}
static void p_gemm(int ni, int nj, int nk, double alpha, double beta) {   /* PolyBench gemm */
    int i, j, k;
    for (i = 0; i < ni; i++) {
        for (j = 0; j < nj; j++) C[i][j] *= beta;
        for (k = 0; k < nk; k++) {
            for (j = 0; j < nj; j++) C[i][j] += alpha * A[i][k] * B[k][j];
        }
    }
    ci = i; cj = j; ck = k;
}
static void f_gemm(void) { p_gemm(N, M, K, 1.5, 1.2); }
static void p_beta(int ni, int nj, int nk, double beta) {   /* PolyBench 2mm, second nest */
    for (int i = 0; i < ni; i++)
        for (int j = 0; j < nj; j++) {
            C[i][j] *= beta;
            for (int k = 0; k < nk; ++k) C[i][j] += A[i][k] * B[k][j];
        }
}
static void f_beta(void) { p_beta(N, M, K, 1.2); }
static void p_beta2(double beta) {
    for (int j = 0; j < M; j++) {
        for (int i = 0; i < N; i++) C[i][j] = beta * C[i][j];
        for (int i = 0; i < N; i++) for (int k = 0; k < K; k++) C[i][j] += A[i][k] * B[k][j];
    }
}
static void f_beta2(void) { p_beta2(1.2); }
static void f_acc(void) {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < M; j++) {
            double s = 0;
            for (int k = 0; k < K; k++) s += A[i][k] * B[k][j];
            C[i][j] = s;
        }
}
static void f_acc_add(void) {
    for (int j = 0; j < M; j++)
        for (int i = 0; i < N; i++) {
            double s = 0.0;
            for (int k = 0; k < K; k++) s = s + 1.5 * A[i][k] * B[k][j];
            C[i][j] += s;
        }
}
static void f_inner_temp(void) {
    for (int i = 0; i < N; i++) for (int k = 0; k < K; k++) for (int j = 0; j < M; j++) { const double t = A[i][k] * B[k][j]; C[i][j] += t; }
}

/* ---- transposed operands ---- */
static void f_ta(void) { for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) for (int k = 0; k < K; k++) C[i][j] += At[k][i] * B[k][j]; }
static void f_tb(void) { for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) for (int k = 0; k < K; k++) C[i][j] += A[i][k] * Bt[j][k]; }
static void f_tab(void) { for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) for (int k = 0; k < K; k++) C[i][j] += Bt[j][k] * At[k][i]; }

/* ---- flattened indexing ---- */
static void p_flat(double* c, const double* a, const double* b, int n, int m, int k_) {
    for (int i = 0; i < n; i++) for (int k = 0; k < k_; k++) for (int j = 0; j < m; j++) c[i * m + j] += a[i * k_ + k] * b[k * m + j];
}
static void f_flat(void) { p_flat(&C[0][0], &A[0][0], &B[0][0], N, M, K); }
static void p_flat_hoist(double* c, const double* a, const double* b, int n, int m, int k_, int ldc) {   /* tests/hip/loops.c k_matmul */
    for (int i = 0; i < n; i++)
        for (int k = 0; k < k_; k++) {
            double aik = a[i * k_ + k];
            for (int j = 0; j < m; j++) c[i * ldc + j] += aik * b[k * m + j];
        }
}
static void f_flat_hoist(void) { p_flat_hoist(&W[0][0], &A[0][0], &B[0][0], N, M, K, M + 5); }
static void p_flat_spell(double* c, const double* a, const double* b, long n, long m, long k_) {
    int i, j, k;
    for (i = 0; i < n; i++) for (j = 0; j < m; j++) for (k = 0; k < k_; k++) c[j + m * i] += a[(i * k_) + k] * b[j + (k * 29)];
    ci = i; cj = j; ck = k;
}
static void f_flat_spell(void) { p_flat_spell(&C[0][0], &A[0][0], &B[0][0], N, M, K); }
static void p_mixed(double* c, int m) { for (int i = 0; i < N; i++) for (int j = 0; j < m; j++) for (int k = 0; k < K; k++) c[i * m + j] += A[i][k] * B[k][j]; }
static void f_mixed(void) { p_mixed(&C[0][0], M); }

/* ---- float ---- */
static void f_float(void) { for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) for (int k = 0; k < K; k++) fC[i][j] += fA[i][k] * fB[k][j]; }
static void p_float_flat(float* c, const float* a, const float* b, int n, int m, int k_, double alpha) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < m; j++) {
            float s = 0.0f;
            for (int k = 0; k < k_; k++) s += a[i * k_ + k] * b[k * m + j];
            c[i * m + j] = s;
        }
    (void)alpha;
}
static void f_float_flat(void) { p_float_flat(&fC[0][0], &fA[0][0], &fB[0][0], N, M, K, 1.0); }

struct form { const char* name; void (*fn)(void); double alpha, beta; int fl, wide; };
static const struct form forms[] = {
    {"ijk", f_ijk, 1, 1, 0, 0}, {"ikj", f_ikj, 1, 1, 0, 0}, {"jik", f_jik, 1, 1, 0, 0}, {"jki", f_jki, 1, 1, 0, 0},
    {"kij", f_kij, 1, 1, 0, 0}, {"kji", f_kji, 1, 1, 0, 0}, {"alpha", f_alpha, 1.5, 1, 0, 0}, {"rowptr", f_rowptr, 1, 1, 0, 0},
    {"sum_rhs", f_sum_rhs, 2, 1, 0, 0}, {"zero", f_zero, 1, 0, 0, 0}, {"gemm", f_gemm, 1.5, 1.2, 0, 0}, {"beta", f_beta, 1, 1.2, 0, 0},
    {"beta2", f_beta2, 1, 1.2, 0, 0}, {"acc", f_acc, 1, 0, 0, 0}, {"acc_add", f_acc_add, 1.5, 1, 0, 0}, {"inner_temp", f_inner_temp, 1, 1, 0, 0},
    {"ta", f_ta, 1, 1, 0, 0}, {"tb", f_tb, 1, 1, 0, 0}, {"tab", f_tab, 1, 1, 0, 0}, {"flat", f_flat, 1, 1, 0, 0},
    {"flat_hoist", f_flat_hoist, 1, 1, 0, 1}, {"flat_spell", f_flat_spell, 1, 1, 0, 0}, {"mixed", f_mixed, 1, 1, 0, 0},
    {"float", f_float, 1, 1, 1, 0}, {"float_flat", f_float_flat, 1, 0, 1, 0},
};

static unsigned long long hash(const void* p, size_t n) {
    unsigned long long h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) { h ^= ((const unsigned char*)p)[i]; h *= 1099511628211ull; }
    return h;
}

int main(void) {
    unsigned s = 7;
    int i, j, k;
    i = 0; while (i < N) { k = 0; while (k < K) { s = s * 1103515245u + 12345u; A[i][k] = (double)(s >> 8) / (1 << 24) - 0.5; At[k][i] = A[i][k]; fA[i][k] = (float)A[i][k]; k++; } i++; }
    k = 0; while (k < K) { j = 0; while (j < M) { s = s * 1103515245u + 12345u; B[k][j] = (double)(s >> 8) / (1 << 24) - 0.5; Bt[j][k] = B[k][j]; fB[k][j] = (float)B[k][j]; j++; } k++; }
    i = 0; while (i < N) { j = 0; while (j < M) { s = s * 1103515245u + 12345u; C0[i][j] = (double)(s >> 8) / (1 << 24) - 0.5; fC0[i][j] = (float)C0[i][j]; j++; } i++; }
    for (unsigned f = 0; f < sizeof forms / sizeof forms[0]; f++) {
        const struct form* F = &forms[f];
        memcpy(C, C0, sizeof C); memcpy(fC, fC0, sizeof fC);
        i = 0; while (i < N) { j = 0; while (j < M + 5) { W[i][j] = j < M ? C0[i][j] : -7.0; j++; } i++; }
        ci = cj = ck = -1;
        F->fn();
        /* reference */
        double worst = 0;
        int gaps = 1;
        i = 0;
        while (i < N) {
            j = 0;
            while (j < M) {
                double sum = 0;
                k = 0;
                while (k < K) { sum += F->fl ? (double)fA[i][k] * (double)fB[k][j] : A[i][k] * B[k][j]; k++; }
                R[i][j] = F->alpha * sum + F->beta * (F->fl ? (double)fC0[i][j] : C0[i][j]);
                double got = F->fl ? (double)fC[i][j] : F->wide ? W[i][j] : C[i][j];
                double d = fabs(got - R[i][j]) / (fabs(R[i][j]) + 1.0);
                if (d > worst) worst = d;
                j++;
            }
            j = M; while (j < M + 5) { if (W[i][j] != -7.0) gaps = 0; j++; }
            i++;
        }
        unsigned long long h = F->fl ? hash(fC, sizeof fC) : F->wide ? hash(W, sizeof W) : hash(C, sizeof C);
        printf("%-11s %016llx counters %d %d %d gaps %d err %.3e\n", F->name, h, ci, cj, ck, gaps, worst);
    }
    /* a forked child must still get the right answer (it has no GPU context and computes on the CPU) */
    fflush(stdout);
    memcpy(C, C0, sizeof C);
    f_ijk();
    memcpy(R, C, sizeof C);
    pid_t pid = fork();
    if (pid == 0) {
        double worst = 0;
        memcpy(C, C0, sizeof C);
        f_ikj();
        i = 0; while (i < N) { j = 0; while (j < M) { double d = fabs(C[i][j] - R[i][j]) / (fabs(R[i][j]) + 1.0); if (d > worst) worst = d; j++; } i++; }
        _exit(worst <= 1e-12 ? 0 : 1);
    }
    int st = 1;
    waitpid(pid, &st, 0);
    printf("fork        child %s\n", WIFEXITED(st) && WEXITSTATUS(st) == 0 ? "ok" : "failed");
    return 0;
}
