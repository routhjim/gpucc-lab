/* The library's own matrix-multiply kernels against the plain loop, byte for byte: every element
 * type, transpose combination, position of the scalar and way to start the sum, over ordinary
 * values and over values that show any difference in order, rounding or denormal handling.
 * Expects GPUCC_OFFLOAD_MIN=1 GPUCC_OFFLOAD_MIN_FIRST=1. Prints counts; exit status 1 on a mismatch.
 * Compile with -O1 -ffp-contract=off. */
#include "gpucc_offload.h"
#include "gpucc_offload_mm.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <xmmintrin.h>

static uint64_t seed = 88172645463325252ull;
static uint64_t r64(void) { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return seed; }
/* kind 0: around 1; 1: exponents all over the range where products neither overflow nor vanish
 * altogether; 2: products and sums in the denormal range; 3: huge, sums overflow to infinity */
static double fval(int tc, int kind) {
    double m = 1.0 + (double)(r64() >> 12) / 4503599627370496.0, s = (r64() & 1) ? -1 : 1;
    int e = (int)(r64() % 1000), f = tc == 1;
    if (r64() % 23 == 0) return s * 0.0;
    switch (kind) {
        case 0: return s * m;
        case 1: return s * ldexp(m, e % (f ? 60 : 400) - (f ? 30 : 200));
        case 2: return s * ldexp(m, (f ? -70 : -530) + e % 16);
        default: return s * ldexp(m, (f ? 62 : 510) + e % 4);
    }
}

#define LOOP(NAME, T, U)                                                                                             \
static void NAME(int ta, int tb, int mode, long n, long m, long k, T s, const T* A, long lda, const T* B, long ldb,  \
                 T beta, T* C, long ldc) {                                                                           \
    int form = (mode & GPUCC_MM_FORM) >> GPUCC_MM_FORM_SHIFT, acc = mode & GPUCC_MM_ACC, clear = mode & GPUCC_MM_CLEAR; \
    for (long p = 0; p < n; p++) for (long q = 0; q < m; q++) {                                                      \
        volatile U sum = acc || clear ? (U)0 : (U)C[p * ldc + q];                                                    \
        if (!acc && !clear && (mode & GPUCC_MM_SCALE)) sum = sum * (U)beta;                                          \
        for (long z = 0; z < k; z++) {                                                                               \
            U a = (U)(ta ? A[z * lda + p] : A[p * lda + z]), b = (U)(tb ? B[q * ldb + z] : B[z * ldb + q]);          \
            volatile U x = form == GPUCC_MM_SA ? (U)s * a : a, y = form == GPUCC_MM_SB ? (U)s * b : b, w = x * y;    \
            if (form == GPUCC_MM_POST) w = w * (U)s;                                                                 \
            sum = sum + w;                                                                                           \
        }                                                                                                            \
        C[p * ldc + q] = (T)(acc && !clear ? (U)C[p * ldc + q] + sum : sum);                                         \
    }                                                                                                                \
}
LOOP(loop_f32, float, float)
LOOP(loop_f64, double, double)
LOOP(loop_i32, int32_t, uint32_t)
LOOP(loop_i64, int64_t, uint64_t)

static long n_same, n_bad, n_nan;
static void one(int tc, int ta, int tb, int mode, int kind, long n, long m, long k, long pad) {
    long ar = ta ? k : n, ac = ta ? n : k, br = tb ? m : k, bc = tb ? k : m, lda = ac + pad, ldb = bc + 2 * pad, ldc = m + pad;
    size_t es = tc == 2 || tc == 4 ? 8 : 4, na = ar * lda, nb = br * ldb, nc = n * ldc;
    void *A = malloc(na * es), *B = malloc(nb * es), *C = malloc(nc * es), *R = malloc(nc * es), *O = malloc(nc * es);
    void* v[3] = { A, B, C }; size_t cnt[3] = { na, nb, nc };
    for (int q = 0; q < 3; q++) for (size_t i = 0; i < cnt[q]; i++) {
        if (tc == 1) ((float*)v[q])[i] = (float)fval(1, kind); else if (tc == 2) ((double*)v[q])[i] = fval(2, kind);
        else if (tc == 3) ((int32_t*)v[q])[i] = (int32_t)r64(); else ((int64_t*)v[q])[i] = (int64_t)r64();
    }
    memcpy(R, C, nc * es); memcpy(O, C, nc * es);
    double fs = tc == 1 ? (float)1.3 : 1.3, fb = tc == 1 ? (float)-0.7 : -0.7; long is = 0x123456789abcdefl, ib = -987654321987l;
    if (tc == 1) loop_f32(ta, tb, mode, n, m, k, (float)fs, A, lda, B, ldb, (float)fb, R, ldc);
    else if (tc == 2) loop_f64(ta, tb, mode, n, m, k, fs, A, lda, B, ldb, fb, R, ldc);
    else if (tc == 3) loop_i32(ta, tb, mode, n, m, k, (int32_t)is, A, lda, B, ldb, (int32_t)ib, R, ldc);
    else loop_i64(ta, tb, mode, n, m, k, is, A, lda, B, ldb, ib, R, ldc);
    int nan = 0;
    if (tc <= 2) for (long i = 0; i < n; i++) for (long j = 0; j < m; j++) nan |= tc == 1 ? isnan(((float*)R)[i * ldc + j]) : isnan(((double*)R)[i * ldc + j]);
    int rc = gpucc_rt_mm(tc, ta, tb, mode, n, m, k, fs, is, A, lda, B, ldb, fb, ib, C, ldc);
    int good = nan ? rc == GPUCC_RT_NAN && !memcmp(C, O, nc * es) : rc == 0 && !memcmp(C, R, nc * es);
    if (nan) n_nan++;
    if (good) n_same++;
    else if (++n_bad < 10) printf("FAIL tc=%d ta=%d tb=%d mode=%d kind=%d %ldx%ldx%ld pad=%ld nan=%d rc=%d\n", tc, ta, tb, mode, kind, n, m, k, pad, nan, rc);
    free(A); free(B); free(C); free(R); free(O);
}

int main(int argc, char** argv) {
    static const long size[4][4] = { { 33, 65, 47, 0 }, { 64, 32, 32, 3 }, { 7, 90, 101, 5 }, { 130, 3, 1, 1 } };
    if (argc > 1) {   /* one NaN result only, then a refusal without a GPU call after the second */
        for (int i = 0; i < 40; i++) one(2, 0, 0, 0, 3, 33, 65, 47, 0);
        printf("%s overflow: %ld calls, %ld with NaN results left to the loop\n", n_bad ? "FAIL" : "ok  ", n_same + n_bad, n_nan);
        return n_bad || !n_nan;
    }
    for (int tc = 1; tc <= 4; tc++) for (int ta = 0; ta < 2; ta++) for (int tb = 0; tb < 2; tb++)
        for (int form = 0; form < 4; form++)
            for (int start = 0; start < 5; start++) {
                static const int st[5] = { 0, GPUCC_MM_CLEAR, GPUCC_MM_SCALE, GPUCC_MM_ACC, GPUCC_MM_ACC | GPUCC_MM_CLEAR };
                for (int kind = 0; kind < (tc <= 2 ? 3 : 1); kind++)
                    for (int z = 0; z < 4; z++) one(tc, ta, tb, form << GPUCC_MM_FORM_SHIFT | st[start], kind, size[z][0], size[z][1], size[z][2], size[z][3]);
            }
    printf("%s exact: %ld multiplies identical to the loop, %ld different\n", n_bad ? "FAIL" : "ok  ", n_same, n_bad);
    /* a program that changed the floating-point mode gets its own loop */
    unsigned csr = _mm_getcsr(); static double x[4096], y[4096], c[4096];
    int r[3];
    _mm_setcsr(csr | 0x8000); r[0] = gpucc_rt_mm(2, 0, 0, 0, 64, 64, 64, 1, 1, x, 64, y, 64, 1, 1, c, 64);
    _mm_setcsr(csr | 0x2000); r[1] = gpucc_rt_mm(2, 0, 0, 0, 64, 64, 64, 1, 1, x, 64, y, 64, 1, 1, c, 64);
    _mm_setcsr(csr & ~0x200u); r[2] = gpucc_rt_mm(2, 0, 0, 0, 64, 64, 64, 1, 1, x, 64, y, 64, 1, 1, c, 64);
    _mm_setcsr(csr);
    int fm = r[0] == GPUCC_RT_FPMODE && r[1] == GPUCC_RT_FPMODE && r[2] == GPUCC_RT_FPMODE;
    printf("%s floating-point mode: rc=%d,%d,%d\n", fm ? "ok  " : "FAIL", r[0], r[1], r[2]);
    return n_bad != 0 || !fm;
}
