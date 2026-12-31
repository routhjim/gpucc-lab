#include "gpucc_kernel.h"
__global__ void k_stencil(float* out, const float* in, long w, long h) {
    long t = GK_TID, x = 1 + t % (w - 2), y = 1 + t / (w - 2);
    if (y >= h - 1) return;
    out[y * w + x] = 0.2f * (in[y * w + x] + in[y * w + x - 1] + in[y * w + x + 1] + in[(y - 1) * w + x] + in[(y + 1) * w + x]);
}
GK_RUN {
    long w = I[0], h = I[1];
    GK_LAUNCH(k_stencil, (w - 2) * (h - 2), (float*)buf[0], (const float*)buf[1], w, h);
    return GK_STATUS;
}
