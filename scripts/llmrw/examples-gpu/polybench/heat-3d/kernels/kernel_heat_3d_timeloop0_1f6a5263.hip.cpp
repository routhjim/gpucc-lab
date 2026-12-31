#include "gpucc_kernel.h"
#define AT(p, s1, s2, i, j, k) p[((i) * (s1) + (j)) * (s2) + (k)]
__global__ void k_sweep(const double* A, long a1, long a2, double* B, long b1, long b2, long n) {
    long t = GK_TID, m = n - 2;
    long k = 1 + t % m, j = 1 + (t / m) % m, i = 1 + t / (m * m);
    if (i >= n - 1) return;
    AT(B, b1, b2, i, j, k) = 0.125 * (AT(A, a1, a2, i+1, j, k) - 2.0 * AT(A, a1, a2, i, j, k) + AT(A, a1, a2, i-1, j, k))
                           + 0.125 * (AT(A, a1, a2, i, j+1, k) - 2.0 * AT(A, a1, a2, i, j, k) + AT(A, a1, a2, i, j-1, k))
                           + 0.125 * (AT(A, a1, a2, i, j, k+1) - 2.0 * AT(A, a1, a2, i, j, k) + AT(A, a1, a2, i, j, k-1))
                           + AT(A, a1, a2, i, j, k);
}
GK_RUN {
    long steps = I[0], n = I[1];
    double *A = (double*)buf[0], *B = (double*)buf[1];
    long count = (n - 2) * (n - 2) * (n - 2);
    for (long t = 1; t <= steps; t++) {
        GK_LAUNCH(k_sweep, count, A, I[2], I[3], B, I[4], I[5], n);
        GK_LAUNCH(k_sweep, count, B, I[4], I[5], A, I[2], I[3], n);
    }
    return GK_STATUS;
}
