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
    long n = I[0];
    GK_LAUNCH(k_sweep, (n - 2) * (n - 2) * (n - 2), (const double*)buf[0], I[1], I[2], (double*)buf[1], I[3], I[4], n);
    return GK_STATUS;
}
