#include "gpucc_kernel.h"
__global__ void k_sweep(const double* src, long ss, double* dst, long ds, long n) {
    long t = GK_TID, m = n - 2;
    long i = 1 + t / m, j = 1 + t % m;
    if (i >= n - 1) return;
    dst[i * ds + j] = 0.2 * (src[i * ss + j] + src[i * ss + j - 1] + src[i * ss + 1 + j] + src[(1 + i) * ss + j] + src[(i - 1) * ss + j]);
}
GK_RUN {
    long n = I[0];
    GK_LAUNCH(k_sweep, (n - 2) * (n - 2), (const double*)buf[0], I[1], (double*)buf[1], I[2], n);
    return GK_STATUS;
}
