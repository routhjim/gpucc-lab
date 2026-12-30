#include "kernels.h"
void k_nbody_step(Body* b, int n, double dt) {
    for (int i = 0; i < n; i++) {
        double ax = 0, ay = 0, az = 0;
        for (int j = 0; j < n; j++) {
            double dx = b[j].x - b[i].x, dy = b[j].y - b[i].y, dz = b[j].z - b[i].z;
            double d2 = dx * dx + dy * dy + dz * dz + 0.01;
            double inv = b[j].m / (d2 * d2);
            ax += dx * inv; ay += dy * inv; az += dz * inv;
        }
        b[i].vx += ax * dt; b[i].vy += ay * dt; b[i].vz += az * dt;
    }
    for (int i = 0; i < n; i++) { b[i].x += b[i].vx * dt; b[i].y += b[i].vy * dt; b[i].z += b[i].vz * dt; }
}
