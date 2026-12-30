// MISSING FEATURE (clear error): __builtin_isfinite / __builtin_isnan / __builtin_isinf_sign, which
// glibc's <math.h> uses for isfinite(), isnan() and isinf() as soon as __GNUC__ >= 4.4 is defined.
// Found in x264 (encoder/ratecontrol.c). speclike.py passes "-D__builtin_isfinite(x)=((x)-(x)==0)".
// Compile with -D__GNUC__=7 -D__GNUC_MINOR__=5 -D__USER_LABEL_PREFIX__= "-D_Float128=long double".
// Expected output: 1 0 0 1
#include <math.h>
#include <stdio.h>
int main(void) { volatile double a = 1.5, z = 0.0; printf("%d %d %d %d\n", isfinite(a) != 0, isfinite(a / z) != 0, isnan(a) != 0, isnan(z / z) != 0); return 0; }
