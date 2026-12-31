#include "gpucc_kernel.h"
__global__ void k_ab(const double* a, double* b, long n, long st) {
    long t = GK_TID, m = n - 2, i = 1 + t / m, j = 1 + t % m;
    if (i < n - 1) b[i * st + j] = 0.25 * (a[(i - 1) * st + j] + a[(i + 1) * st + j] + a[i * st + j - 1] + a[i * st + j + 1]);
}
__global__ void k_ba(double* a, const double* b, long n, long st) {
    long t = GK_TID, m = n - 2, i = 1 + t / m, j = 1 + t % m;
    if (i < n - 1) a[i * st + j] = 0.5 * (a[i * st + j] + b[i * st + j]);
}
GK_RUN {
    long steps = I[0], n = I[1], st = I[2], count = (n - 2) * (n - 2);
    for (long s = 0; s < steps; s++) {
        GK_LAUNCH(k_ab, count, (const double*)buf[0], (double*)buf[1], n, st);
        GK_LAUNCH(k_ba, count, (double*)buf[0], (const double*)buf[1], n, st);
    }
    return GK_STATUS;
}
