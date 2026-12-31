#include "gpucc_kernel.h"
__global__ void k_scale(float* y, const float* x, float f, float bias, long n) {
    long i = GK_TID;
    if (i < n) y[i] = f * x[i] + bias;
}
GK_RUN {
    GK_LAUNCH(k_scale, I[0], (float*)buf[0], (const float*)buf[1], (float)F[0], (float)F[1], I[0]);
    return GK_STATUS;
}
