#include "gpucc_kernel.h"
__global__ void k_hz(double* hz, long sh, const double* ex, long sx, const double* ey, long sy, long nx, long ny) {
    long q = GK_TID, i = q / (ny - 1), j = q % (ny - 1);
    if (i < nx - 1) hz[i * sh + j] = hz[i * sh + j] - 0.7 * (ex[i * sx + j + 1] - ex[i * sx + j] + ey[(i + 1) * sy + j] - ey[i * sy + j]);
}
GK_RUN {
    long nx = I[0], ny = I[1];
    GK_LAUNCH(k_hz, (nx - 1) * (ny - 1), (double*)buf[0], I[2], (const double*)buf[1], I[3], (const double*)buf[2], I[4], nx, ny);
    return GK_STATUS;
}
