#include "gpucc_kernel.h"
__global__ void k_sweep(const double* src, double* dst, long n) {
    long i = 1 + GK_TID;
    if (i < n - 1) dst[i] = 0.33333 * (src[i - 1] + src[i] + src[i + 1]);
}
GK_RUN {
    long n = I[0];
    GK_LAUNCH(k_sweep, n - 2, (const double*)buf[0], (double*)buf[1], n);
    return GK_STATUS;
}
