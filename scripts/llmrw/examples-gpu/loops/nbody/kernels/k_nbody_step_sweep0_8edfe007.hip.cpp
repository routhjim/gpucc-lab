#include "gpucc_kernel.h"
struct Body { double x, y, z, vx, vy, vz, m; };
__global__ void k_acc(Body* b, long n, double dt) {
    long i = GK_TID;
    if (i >= n) return;
    double ax = 0, ay = 0, az = 0;
    for (long j = 0; j < n; j++) {
        double dx = b[j].x - b[i].x, dy = b[j].y - b[i].y, dz = b[j].z - b[i].z;
        double d2 = dx * dx + dy * dy + dz * dz + 0.01;
        double inv = b[j].m / (d2 * d2);
        ax += dx * inv; ay += dy * inv; az += dz * inv;
    }
    b[i].vx += ax * dt; b[i].vy += ay * dt; b[i].vz += az * dt;
}
GK_RUN {
    long n = I[0];
    GK_LAUNCH(k_acc, n, (Body*)buf[0], n, F[0]);
    return GK_STATUS;
}
