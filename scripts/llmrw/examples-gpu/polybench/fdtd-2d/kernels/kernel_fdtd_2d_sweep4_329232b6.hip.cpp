#include "gpucc_kernel.h"
__global__ void k_ex(double* ex, long sx, const double* hz, long sh, long nx, long ny) {
    long q = GK_TID, i = q / (ny - 1), j = 1 + q % (ny - 1);
    if (i < nx) ex[i * sx + j] = ex[i * sx + j] - 0.5 * (hz[i * sh + j] - hz[i * sh + j - 1]);
}
GK_RUN {
    long nx = I[0], ny = I[1];
    GK_LAUNCH(k_ex, nx * (ny - 1), (double*)buf[0], I[2], (const double*)buf[1], I[3], nx, ny);
    return GK_STATUS;
}
