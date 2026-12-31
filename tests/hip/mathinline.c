/* fabs / sqrt and the classification builtins are expanded in line: results (and errno) must equal the
   library's, including negative arguments, NaNs, infinities and signed zeros. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <errno.h>
#include <string.h>
static unsigned long long bits(double d) { unsigned long long u; memcpy(&u, &d, 8); return u; }
static unsigned bitsf(float f) { unsigned u; memcpy(&u, &f, 4); return u; }
static double hyp(double a, double b) { return sqrt(a * a + b * b); }
static float hypf_(float a, float b) { return sqrtf(a * a + b * b); }
/* many values live across the conditional library call */
static double mix(const double *v, int n, long k, double s) {
    double acc = s, t = 1.5; long c = k; int neg = 0;
    for (int i = 0; i < n; i++) {
        double r = sqrt(v[i]);
        if (r != r) { neg++; r = fabs(v[i]) * 0.5; }
        acc += r * t + (double)c; t += 0.25; c += i ^ k;
    }
    return acc + neg * 1000.0 + t + (double)c;
}
struct P { double x, y; float w; };
static double norm(const struct P *p, int n) {
    double s = 0;
    for (int i = 0; i < n; i++) s += sqrt(p[i].x * p[i].x + p[i].y * p[i].y) + fabsf(p[i].w) + fabs(p[i].x - p[i].y);
    return s;
}
int main(void) {
    volatile double z = 0.0;
    double inf = 1.0 / z, nan = z / z;
    double dv[] = { 0.0, -0.0, 1.0, 2.0, 1e-320, 4.0, 0x1p1000, -1.0, -4.0, inf, -inf, nan, -nan, 0.25, 123456.789 };
    int n = (int)(sizeof dv / sizeof dv[0]);
    for (int i = 0; i < n; i++) {
        errno = 0;
        double r = sqrt(dv[i]); int e1 = errno;
        errno = 0;
        float rf = sqrtf((float)dv[i]); int e2 = errno;
        /* the sign and payload of a NaN result are not compared */
        printf("%d: %016llx %d %08x %d | %016llx %08x\n", i, r != r ? 0ull : bits(r), e1, rf != rf ? 0u : bitsf(rf), e2,
               bits(fabs(dv[i])), bitsf(fabsf((float)dv[i])));
        printf("   nan %d %d fin %d %d inf %d %d sign %d %d sb %d %d\n",
               !!__builtin_isnan(dv[i]), !!__builtin_isnan((float)dv[i]),
               !!__builtin_isfinite(dv[i]), !!__builtin_isfinite((float)dv[i]),
               !!__builtin_isinf(dv[i]), !!__builtin_isinf((float)dv[i]),
               __builtin_isinf_sign(dv[i]), __builtin_isinf_sign((float)dv[i]),
               !!__builtin_signbit(dv[i]), !!__builtin_signbitf((float)dv[i]));
    }
    printf("%.17g %.9g %.17g\n", hyp(3, 4), (double)hypf_(5, 12), mix(dv, 9, 7, 0.5));
    struct P p[4] = { {3, 4, -1.5f}, {-5, 12, 2.5f}, {0, 0, -0.0f}, {1e10, -1e10, -7} };
    printf("%.17g\n", norm(p, 4));
    printf("%.17g %.17g %d\n", sqrt(2), fabs(-3) + sqrt(16), (int)sqrt(1000001));   /* integer arguments */
    printf("%.17g %.9g\n", __builtin_sqrt(10.0) + __builtin_fabs(-2.5), (double)(__builtin_sqrtf(10.0f) + __builtin_fabsf(-2.5f)));
    int i = 0; double w = sqrt((double)(i++ + 9)) + fabs((double)(i++ - 5));    /* arguments evaluated once */
    printf("%.17g %d\n", w, i);
    long double ld = -2.5L;
    printf("%d %d %d\n", !!__builtin_isnan(ld), !!__builtin_isfinite(ld), !!__builtin_signbit(ld));
    static double buf[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    double *ap = __builtin_assume_aligned(buf, 16), *bp = __builtin_assume_aligned(buf + 1, 16, 8);
    printf("%g %g\n", ap[2] + bp[2], sqrt(ap[3]));
    double (*fp)(double) = sqrt, (*fq)(double) = fabs;   /* taking the address still calls the library */
    printf("%g %g\n", fp(81.0), fq(-81.0));
    return 0;
}
