#include "gpucc_kernel.h"
#define Q 19
__global__ void k_step(const double* src, double* dst, const unsigned char* solid, const int* cx, const int* cy, const int* cz,
                       const int* opp, const double* wt, long NX, long NY, long NZ, double OMEGA, double FORCE) {
    long cell = GK_TID;
    if (cell >= NX * NY * NZ) return;
    long x = cell % NX, y = (cell / NX) % NY, z = cell / (NX * NY);
    double* out = dst + cell * Q;
    if (solid[cell]) {
        for (int i = 0; i < Q; i++) out[i] = src[cell * Q + i];
        return;
    }
    double fl[Q], rho = 0.0, ux = 0.0, uy = 0.0, uz = 0.0;
    for (int i = 0; i < Q; i++) {
        long xs = x - cx[i], ys = y - cy[i], zs = z - cz[i];
        if (xs < 0) xs += NX; else if (xs >= NX) xs -= NX;
        long nb = (zs * NY + ys) * NX + xs;
        double v = solid[nb] ? src[cell * Q + opp[i]] : src[nb * Q + i];
        fl[i] = v;
        rho += v;
        ux += v * cx[i];
        uy += v * cy[i];
        uz += v * cz[i];
    }
    ux = ux / rho + FORCE / OMEGA;
    uy /= rho;
    uz /= rho;
    double usq = 1.5 * (ux * ux + uy * uy + uz * uz);
    for (int i = 0; i < Q; i++) {
        double cu = 3.0 * (cx[i] * ux + cy[i] * uy + cz[i] * uz);
        double feq = wt[i] * rho * (1.0 + cu + 0.5 * cu * cu - usq);
        out[i] = fl[i] + OMEGA * (feq - fl[i]);
    }
}
GK_RUN {
    long NX = I[0], NY = I[1], NZ = I[2];
    GK_LAUNCH(k_step, NX * NY * NZ, (const double*)buf[0], (double*)buf[1], (const unsigned char*)buf[2], (const int*)buf[3],
              (const int*)buf[4], (const int*)buf[5], (const int*)buf[6], (const double*)buf[7], NX, NY, NZ, F[0], F[1]);
    return GK_STATUS;
}
