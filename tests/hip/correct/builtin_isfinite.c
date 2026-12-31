/* isfinite / isnan / isinf / signbit through the paths glibc's <math.h> takes for a GNU compiler:
   __builtin_isfinite, __builtin_isnan, __builtin_isinf_sign, __builtin_signbit (found in x264,
   encoder/ratecontrol.c). gpucc does not call itself a GNU compiler, so the test does. */
#ifndef __GNUC__
#define __GNUC__ 7
#define __GNUC_MINOR__ 5
#define __USER_LABEL_PREFIX__
#define _Float128 long double
#endif
#include <math.h>
#include <stdio.h>
int main(void) {
    volatile double a = 1.5, z = 0.0;
    volatile float f = -2.5f, fz = 0.0f;
    printf("%d %d %d %d\n", isfinite(a) != 0, isfinite(a / z) != 0, isnan(a) != 0, isnan(z / z) != 0);
    printf("%d %d %d %d\n", isinf(a / z), isinf(-a / z), isinf(a), isinf(z / z));
    printf("%d %d %d %d\n", isfinite(f) != 0, isfinite(f / fz) != 0, isnan(fz / fz) != 0, isinf(f / fz));
    printf("%d %d %d %d\n", signbit(a) != 0, signbit(-z) != 0, signbit(f) != 0, signbit(fz) != 0);
    return 0;
}
