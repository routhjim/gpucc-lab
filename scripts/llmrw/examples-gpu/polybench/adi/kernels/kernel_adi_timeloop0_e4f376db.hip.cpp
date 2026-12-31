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
    long tsteps = I[0], n = I[1], su = I[2], sv = I[3], sp = I[4], sq = I[5];
    double *u = (double*)buf[0], *v = (double*)buf[1], *p = (double*)buf[2], *q = (double*)buf[3];
    for (long t = 1; t <= tsteps; t++) {
        GK_LAUNCH(k_col, n - 2, u, su, v, sv, p, sp, q, sq, n, F[0], F[1], F[2], F[3], F[5]);
        GK_LAUNCH(k_row, n - 2, u, su, v, sv, p, sp, q, sq, n, F[0], F[2], F[3], F[4], F[5]);
    }
    return GK_STATUS;
}
