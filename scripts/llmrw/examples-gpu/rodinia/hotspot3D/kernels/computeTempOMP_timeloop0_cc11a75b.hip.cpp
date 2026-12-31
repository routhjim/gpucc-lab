#include "gpucc_kernel.h"
__global__ void k_step(const float* tIn, float* tOut, const float* pIn, long nx, long ny, long nz,
                       float cc, float cw, float ce, float cs, float cn, float cb, float ct, float dt, float Cap, float amb_temp) {
    long q = GK_TID;
    if (q >= nx * ny * nz) return;
    long x = q % nx, y = (q / nx) % ny, z = q / (nx * ny);
    long c = x + y * nx + z * nx * ny;
    long w = (x == 0) ? c : c - 1;
    long e = (x == nx - 1) ? c : c + 1;
    long n = (y == 0) ? c : c - nx;
    long s = (y == ny - 1) ? c : c + nx;
    long b = (z == 0) ? c : c - nx * ny;
    long t = (z == nz - 1) ? c : c + nx * ny;
    tOut[c] = cc * tIn[c] + cw * tIn[w] + ce * tIn[e]
            + cs * tIn[s] + cn * tIn[n] + cb * tIn[b] + ct * tIn[t] + (dt / Cap) * pIn[c] + ct * amb_temp;
}
GK_RUN {
    long nx = I[0], ny = I[1], nz = I[2], iters = I[3] > 1 ? I[3] : 1;
    float *in = (float*)buf[0], *out = (float*)buf[1];
    for (long k = 0; k < iters; k++) {
        GK_LAUNCH(k_step, nx * ny * nz, in, out, (const float*)buf[2], nx, ny, nz,
                  (float)F[0], (float)F[1], (float)F[2], (float)F[3], (float)F[4], (float)F[5], (float)F[6], (float)F[7], (float)F[8], (float)F[9]);
        float* tmp = in; in = out; out = tmp;
    }
    return GK_STATUS;
}
