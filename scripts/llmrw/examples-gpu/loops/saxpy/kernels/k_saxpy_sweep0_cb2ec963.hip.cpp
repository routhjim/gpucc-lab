#include "gpucc_kernel.h"
__global__ void k_saxpy(float* y, const float* x, float a, long n) {
    long i = GK_TID;
    if (i < n) y[i] = a * x[i] + y[i];
}
GK_RUN {
    long n = I[0];
    GK_LAUNCH(k_saxpy, n, (float*)buf[0], (const float*)buf[1], (float)F[0], n);
    return GK_STATUS;
}
