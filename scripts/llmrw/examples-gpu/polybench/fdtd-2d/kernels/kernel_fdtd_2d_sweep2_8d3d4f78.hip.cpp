#include "gpucc_kernel.h"
__global__ void k_ey(double* ey, long sy, const double* hz, long sh, long nx, long ny) {
    long q = GK_TID, i = 1 + q / ny, j = q % ny;
    if (i < nx) ey[i * sy + j] = ey[i * sy + j] - 0.5 * (hz[i * sh + j] - hz[(i - 1) * sh + j]);
}
GK_RUN {
    long nx = I[0], ny = I[1];
    GK_LAUNCH(k_ey, (nx - 1) * ny, (double*)buf[0], I[2], (const double*)buf[1], I[3], nx, ny);
    return GK_STATUS;
}
