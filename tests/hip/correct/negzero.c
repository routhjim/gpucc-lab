/* Negation of a floating value flips the sign bit: -(+0.0) is -0.0. */
#include <stdio.h>
#include <math.h>
double gz = -0.0; float gzf = -0.0f; double gp = 0.0;
static double neg(double x) { return -x; }
static float negf(float x) { return -x; }
void test(double X, float Y) { double z = 0.0; printf("%f %f %f %f\n", -0.0 - X, -X, (double)-Y, -z); }
int main(void) {
    test(+0.0, 0.0f); test(-0.0, -0.0f); printf("%f %f\n", -0.0, +0.0);
    volatile double v = 0.0; volatile float vf = 0.0f;
    double a = -v, b = -(-v), c = -gp, d = -gz;
    float e = -vf, f = -gzf;
    printf("%d %d %d %d %d %d\n", !!signbit(a), !!signbit(b), !!signbit(c), !!signbit(d), !!signbit(e), !!signbit(f));
    printf("%g %g %g %g %g\n", neg(0.0), neg(-0.0), (double)negf(0.0f), neg(2.5), (double)negf(-1.5f));
    printf("%g %g %g\n", 1.0 / -v, 1.0 / neg(v), copysign(1.0, -gp));
    double arr[2] = { -0.0, -v }; static double sarr[2] = { -0.0, 0.0 };
    printf("%g %g %g %g %g %g\n", arr[0], arr[1], sarr[0], -sarr[1], gz, (double)gzf);
    double x = 3.0; x = -x; float y = 4.0f; y = -y; printf("%g %g %g\n", x, (double)y, -x * -(double)y);
    return 0;
}
