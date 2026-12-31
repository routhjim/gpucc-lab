#include "gpucc_kernel.h"
__global__ void k_col(const double* u, long su, double* v, long sv, double* p, long sp, double* q, long sq, long n,
                      double a, double b, double c, double d, double f) {
    long i = 1 + GK_TID;
    if (i >= n - 1) return;
    v[0 * sv + i] = 1.0;
    p[i * sp + 0] = 0.0;
    q[i * sq + 0] = v[0 * sv + i];
    for (long j = 1; j < n - 1; j++) {
        p[i * sp + j] = -c / (a * p[i * sp + j - 1] + b);
        q[i * sq + j] = (-d * u[j * su + i - 1] + (1.0 + 2.0 * d) * u[j * su + i] - f * u[j * su + i + 1] - a * q[i * sq + j - 1]) / (a * p[i * sp + j - 1] + b);
    }
    v[(n - 1) * sv + i] = 1.0;
    for (long j = n - 2; j >= 1; j--)
        v[j * sv + i] = p[i * sp + j] * v[(j + 1) * sv + i] + q[i * sq + j];
}
GK_RUN {
    long n = I[0];
    GK_LAUNCH(k_col, n - 2, (const double*)buf[0], I[1], (double*)buf[1], I[2], (double*)buf[2], I[3], (double*)buf[3], I[4], n, F[0], F[1], F[2], F[3], F[4]);
    return GK_STATUS;
}
