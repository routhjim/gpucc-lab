/* Static initializers that are floating-point constant expressions (not a single literal). */
#include <stdio.h>
#define PI 3.141592653589793
double a = 2.0 * 3.5;
double e = 1.0 / 3.0;
double f = 4 * 3.14;
double h = 2.5 + 1;
float i = 1.5f * 2;
double m[3] = { 1.5, 2.0 * 0.25, -3.0 };
struct P { double x, m; } p[2] = { {0, 4 * PI * PI}, {1.5, 2.0 * 0.25} };
static const double q = 365.24 * 2;
int main(void) {
    static double s = 2.0 * 3.5;
    printf("%g %g %g %g %g | %g %g %g | %g %g %g %g | %g %g\n", a, e, f, h, i, m[0], m[1], m[2], p[0].x, p[0].m, p[1].x, p[1].m, q, s);
    return 0;
}
