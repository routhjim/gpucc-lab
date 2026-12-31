#include "gpucc_kernel.h"
__global__ void k_row0(double* ey, const double* fict, long t, long ny) {
    long j = GK_TID;
    if (j < ny) ey[j] = fict[t];
}
__global__ void k_ey(double* ey, long sy, const double* hz, long sh, long nx, long ny) {
    long q = GK_TID, i = 1 + q / ny, j = q % ny;
    if (i < nx) ey[i * sy + j] = ey[i * sy + j] - 0.5 * (hz[i * sh + j] - hz[(i - 1) * sh + j]);
}
__global__ void k_ex(double* ex, long sx, const double* hz, long sh, long nx, long ny) {
    long q = GK_TID, i = q / (ny - 1), j = 1 + q % (ny - 1);
    if (i < nx) ex[i * sx + j] = ex[i * sx + j] - 0.5 * (hz[i * sh + j] - hz[i * sh + j - 1]);
}
__global__ void k_hz(double* hz, long sh, const double* ex, long sx, const double* ey, long sy, long nx, long ny) {
    long q = GK_TID, i = q / (ny - 1), j = q % (ny - 1);
    if (i < nx - 1) hz[i * sh + j] = hz[i * sh + j] - 0.7 * (ex[i * sx + j + 1] - ex[i * sx + j] + ey[(i + 1) * sy + j] - ey[i * sy + j]);
}
GK_RUN {
    long tmax = I[0], nx = I[1], ny = I[2], sx = I[3], sy = I[4], sh = I[5];
    double *ex = (double*)buf[0], *ey = (double*)buf[1], *hz = (double*)buf[2];
    const double* fict = (const double*)buf[3];
    for (long t = 0; t < tmax; t++) {
        GK_LAUNCH(k_row0, ny, ey, fict, t, ny);
        GK_LAUNCH(k_ey, (nx - 1) * ny, ey, sy, hz, sh, nx, ny);
        GK_LAUNCH(k_ex, nx * (ny - 1), ex, sx, hz, sh, nx, ny);
        GK_LAUNCH(k_hz, (nx - 1) * (ny - 1), hz, sh, ex, sx, ey, sy, nx, ny);
    }
    return GK_STATUS;
}
