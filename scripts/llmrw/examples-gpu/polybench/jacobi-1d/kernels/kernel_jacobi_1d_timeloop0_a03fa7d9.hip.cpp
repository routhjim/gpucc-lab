#include "gpucc_kernel.h"
__global__ void k_sweep(const double* src, double* dst, long n) {
    long i = 1 + GK_TID;
    if (i < n - 1) dst[i] = 0.33333 * (src[i - 1] + src[i] + src[i + 1]);
}
GK_RUN {
    long tsteps = I[0], n = I[1];
    double *A = (double*)buf[0], *B = (double*)buf[1];
    for (long t = 0; t < tsteps; t++) {
        GK_LAUNCH(k_sweep, n - 2, A, B, n);
        GK_LAUNCH(k_sweep, n - 2, B, A, n);
    }
    return GK_STATUS;
}
