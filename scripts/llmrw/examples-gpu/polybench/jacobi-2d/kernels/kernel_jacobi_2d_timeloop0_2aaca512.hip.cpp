#include "gpucc_kernel.h"
__global__ void k_sweep(const double* src, long ss, double* dst, long ds, long n) {
    long t = GK_TID, m = n - 2;
    long i = 1 + t / m, j = 1 + t % m;
    if (i >= n - 1) return;
    dst[i * ds + j] = 0.2 * (src[i * ss + j] + src[i * ss + j - 1] + src[i * ss + 1 + j] + src[(1 + i) * ss + j] + src[(i - 1) * ss + j]);
}
GK_RUN {
    long tsteps = I[0], n = I[1], sa = I[2], sb = I[3];
    double *A = (double*)buf[0], *B = (double*)buf[1];
    long count = (n - 2) * (n - 2);
    for (long t = 0; t < tsteps; t++) {
        GK_LAUNCH(k_sweep, count, A, sa, B, sb, n);
        GK_LAUNCH(k_sweep, count, B, sb, A, sa, n);
    }
    return GK_STATUS;
}
