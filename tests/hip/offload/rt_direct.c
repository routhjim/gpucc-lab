/* The run-time library called directly, without the compiler: every transpose combination, row
 * strides larger than the row, float and double, against a plain loop. Prints "ok" lines; exit
 * status 1 on a mismatch. Expects GPUCC_OFFLOAD_MIN=1 so that the small cases reach the GPU. */
#include "gpucc_offload.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double rnd(void) { static unsigned s = 12345; s = s * 1103515245u + 12345u; return (double)(s >> 8) / (1 << 24) - 0.5; }

static int one(int tc, int ta, int tb, long n, long m, long k, long pa, long pb, long pc, double alpha, double beta) {
    long ar = ta ? k : n, ac = ta ? n : k, br = tb ? m : k, bc = tb ? k : m;
    long lda = ac + pa, ldb = bc + pb, ldc = m + pc;
    size_t es = tc == 2 ? 8 : 4, na = ar * lda, nb = br * ldb, nc = n * ldc;
    double *A = malloc(na * 8), *B = malloc(nb * 8), *C = malloc(nc * 8), *R = malloc(nc * 8);
    void *a = malloc(na * es), *b = malloc(nb * es), *c = malloc(nc * es);
    for (size_t i = 0; i < na; i++) { A[i] = rnd(); if (tc == 2) ((double*)a)[i] = A[i]; else { ((float*)a)[i] = (float)A[i]; A[i] = ((float*)a)[i]; } }
    for (size_t i = 0; i < nb; i++) { B[i] = rnd(); if (tc == 2) ((double*)b)[i] = B[i]; else { ((float*)b)[i] = (float)B[i]; B[i] = ((float*)b)[i]; } }
    for (size_t i = 0; i < nc; i++) { C[i] = rnd(); if (tc == 2) ((double*)c)[i] = C[i]; else { ((float*)c)[i] = (float)C[i]; C[i] = ((float*)c)[i]; } }
    memcpy(R, C, nc * 8);
    for (long p = 0; p < n; p++) for (long q = 0; q < m; q++) {
        double s = 0;
        for (long z = 0; z < k; z++) s += (ta ? A[z * lda + p] : A[p * lda + z]) * (tb ? B[q * ldb + z] : B[z * ldb + q]);
        R[p * ldc + q] = alpha * s + beta * C[p * ldc + q];
    }
    int rc = gpucc_rt_gemm(tc, ta, tb, n, m, k, alpha, a, lda, b, ldb, beta, c, ldc);
    double worst = 0, tol = tc == 2 ? 1e-12 : 1e-4;
    for (size_t i = 0; i < nc; i++) {
        double got = tc == 2 ? ((double*)c)[i] : ((float*)c)[i];
        double d = fabs(got - R[i]) / (fabs(R[i]) + 1.0);
        if (d > worst) worst = d;
    }
    int good = rc == 0 && worst <= tol;
    printf("%s %s ta=%d tb=%d %ldx%ldx%ld pad=%ld,%ld,%ld alpha=%g beta=%g rc=%d err=%.1e\n", good ? "ok  " : "FAIL",
           tc == 2 ? "f64" : "f32", ta, tb, n, m, k, pa, pb, pc, alpha, beta, rc, worst);
    free(A); free(B); free(C); free(R); free(a); free(b); free(c);
    return !good;
}

int main(void) {
    int bad = 0;
    for (int tc = 1; tc <= 2; tc++)
        for (int ta = 0; ta < 2; ta++)
            for (int tb = 0; tb < 2; tb++) {
                bad += one(tc, ta, tb, 7, 5, 3, 0, 0, 0, 1.0, 1.0);
                bad += one(tc, ta, tb, 33, 65, 17, 2, 3, 4, 1.5, 0.0);
                bad += one(tc, ta, tb, 64, 20, 90, 1, 0, 5, -0.5, 1.2);
            }
    /* beta == 0 must not read the old C: fill it with NaN (padded rows, so that it is sent to the device) */
    {
        enum { n = 40, m = 30, k = 20, ld = 33 };
        static double a[n * k], b[k * m], c[n * ld];
        static float fa[n * k], fb[k * m], fc[n * ld];
        for (int i = 0; i < n * k; i++) fa[i] = (float)(a[i] = rnd());
        for (int i = 0; i < k * m; i++) fb[i] = (float)(b[i] = rnd());
        for (int i = 0; i < n * ld; i++) fc[i] = (float)(c[i] = NAN);
        int r1 = gpucc_rt_gemm_f64(0, 0, n, m, k, 1.0, a, k, b, m, 0.0, c, ld);
        int r2 = gpucc_rt_gemm_f32(0, 0, n, m, k, 1.0f, fa, k, fb, m, 0.0f, fc, ld);
        int finite = 1, pad = 1;
        for (int i = 0; i < n; i++) for (int j = 0; j < ld; j++) {
            if (j < m) finite &= isfinite(c[i * ld + j]) && isfinite(fc[i * ld + j]);
            else if (i < n - 1) pad &= isnan(c[i * ld + j]) && isnan(fc[i * ld + j]);
        }
        int good = r1 == 0 && r2 == 0 && finite && pad;
        printf("%s beta=0 over NaN: rc=%d,%d finite=%d padding kept=%d\n", good ? "ok  " : "FAIL", r1, r2, finite, pad);
        bad += !good;
    }
    /* refusals: nothing may be written to C */
    double x[64], y[64], z[64];
    for (int i = 0; i < 64; i++) x[i] = y[i] = z[i] = i;
    int r1 = gpucc_rt_gemm_f64(0, 0, 4, 4, 4, 1, x, 4, y, 4, 1, x + 8, 4);   /* C inside A */
    int r2 = gpucc_rt_gemm_f64(0, 0, 4, 4, 4, 1, x, 4, y, 4, 1, y, 4);       /* C is B */
    int r3 = gpucc_rt_gemm_f64(0, 0, 4, 4, 4, 1, x, 3, y, 4, 1, z, 4);       /* stride under row length */
    int r4 = gpucc_rt_gemm_f64(0, 0, 0, 4, 4, 1, x, 4, y, 4, 1, z, 4);       /* empty */
    int r5 = gpucc_rt_gemm_f64(0, 0, 1, 1, 64, 1, x, 64, y, 1, 1, z, 1);     /* one-element result */
    int same = 1;
    for (int i = 0; i < 64; i++) same &= x[i] == i && y[i] == i && z[i] == i;
    printf("%s refusals rc=%d,%d,%d,%d,%d untouched=%d\n", (r1 == 3 && r2 == 3 && r3 == 4 && r4 == 4 && r5 == 4 && same) ? "ok  " : "FAIL", r1, r2, r3, r4, r5, same);
    bad += !(r1 == 3 && r2 == 3 && r3 == 4 && r4 == 4 && r5 == 4 && same);
    return bad != 0;
}
