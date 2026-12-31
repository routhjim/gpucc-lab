#include "gpucc_kernel.h"
__global__ void k_row(double* u, long su, const double* v, long sv, double* p, long sp, double* q, long sq, long n,
                      double a, double c, double d, double e, double f) {
    long i = 1 + GK_TID;
    if (i >= n - 1) return;
    u[i * su + 0] = 1.0;
    p[i * sp + 0] = 0.0;
    q[i * sq + 0] = u[i * su + 0];
    for (long j = 1; j < n - 1; j++) {
        p[i * sp + j] = -f / (d * p[i * sp + j - 1] + e);
        q[i * sq + j] = (-a * v[(i - 1) * sv + j] + (1.0 + 2.0 * a) * v[i * sv + j] - c * v[(i + 1) * sv + j] - d * q[i * sq + j - 1]) / (d * p[i * sp + j - 1] + e);
    }
    u[i * su + n - 1] = 1.0;
    for (long j = n - 2; j >= 1; j--)
        u[i * su + j] = p[i * sp + j] * u[i * su + j + 1] + q[i * sq + j];
}
GK_RUN {
    long n = I[0];
    GK_LAUNCH(k_row, n - 2, (double*)buf[0], I[1], (const double*)buf[1], I[2], (double*)buf[2], I[3], (double*)buf[3], I[4], n, F[0], F[1], F[2], F[3], F[4]);
    return GK_STATUS;
}
