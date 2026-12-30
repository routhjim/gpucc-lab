/* Static initializers that are floating-point constant expressions (not a single literal):
   globals, static locals, float/double/integer targets, casts, unary minus, mixed operands,
   array and struct members, conditional expressions, INFINITY/NAN. */
#include <stdio.h>
#include <math.h>
#define PI 3.141592653589793
enum { E3 = 3, E7 = 7 };
double a = 2.0 * 3.5;
double e = 1.0 / 3.0;
double f = 4 * 3.14;
double h = 2.5 + 1;
float i = 1.5f * 2;
double m[3] = { 1.5, 2.0 * 0.25, -3.0 };
struct P { double x, m; } p[2] = { {0, 4 * PI * PI}, {1.5, 2.0 * 0.25} };
static const double q = 365.24 * 2;
double c1 = (double)1 / 3;
double c2 = (float)1 / 3;
float c3 = 1.0f / 3.0f + 0.1f;
double c4 = -(1.5 + 2);
double c5 = (int)2.7 * 1.5;
double c6 = 1 / 2 * 3.0;
double c7 = 1 / 2.0 * 3;
int n1 = (int)(2.5 * 4);
int n2 = 3.99;
unsigned n3 = (unsigned)(1e9 * 3);
long n4 = (long)(1e15 + 0.5);
int n5 = 2.5 > 1 ? 10 : 20;
double c8 = 1.5 < 1 ? 2.5 : 4;
double c9 = E3 * 0.5 + E7;
double c10 = sizeof(double) * 0.25;
double c11 = 0x7fffffff * 2.0;
double c12 = 4000000000u * 1.0;
double c13 = -2147483648.0 / 2;
float c14 = (float)PI;
double c15 = (float)PI;
double c16 = 1e308 * 10;
double c17 = INFINITY;
double c18 = -INFINITY;
float c19 = HUGE_VALF;
double c20 = NAN;
double c21 = (2.0) * (3.5);
double c22 = ((1.5 + 2.5) * (2 - 0.5)) / 4;
double c23 = 10 % 4 * 1.5;
double c24 = (1 << 4) * 0.5;
double c25 = 2.0 * -3.5;
double c26 = !0.5 + !0.0 * 2.0;
double c27 = 1.5 - 0.5 - 0.25;
double c28 = 8.0 / 2.0 / 2.0;
long long c29 = 1.9e18;
unsigned long long c30 = 18446744073709549568.0;
unsigned long long c31 = 3ull * 1.5;
double c32 = 18446744073709551615ull * 1.0;
struct M { int k; float f; double d; char c; } ms[2] = { { 1, 0.5f * 3, 1e3 / 7, 'a' + 1 }, { .d = PI / 2, .f = -PI, .k = 2.9 * 2 } };
float fa[4] = { 1.0f / 3, 2 * 0.1f, -0.0f * 1, 3 };
double da[2][2] = { { 1.0 / 7, 2.0 / 7 }, { 3.0 / 7, 4.0 / 7 } };
int main(void) {
    static double s = 2.0 * 3.5;
    static float sf = 1.0f / 3;
    static double sa[2] = { PI * 2, 1 / 3.0 };
    printf("%g %g %g %g %g | %g %g %g | %g %g %g %g | %g %g\n", a, e, f, h, i, m[0], m[1], m[2], p[0].x, p[0].m, p[1].x, p[1].m, q, s);
    printf("%a %a %a %a %a %a %a\n", c1, c2, c3, c4, c5, c6, c7);
    printf("%d %d %u %ld %d\n", n1, n2, n3, n4, n5);
    printf("%a %a %a %a %a %a %a %a\n", c8, c9, c10, c11, c12, c13, c14, c15);
    printf("%g %g %g %g %d\n", c16, c17, c18, c19, c20 != c20);
    printf("%a %a %a %a %a %a %a %a\n", c21, c22, c23, c24, c25, c26, c27, c28);
    printf("%lld %llu %llu %a\n", c29, c30, c31, c32);
    printf("%d %a %a %d | %d %a %a %d\n", ms[0].k, ms[0].f, ms[0].d, ms[0].c, ms[1].k, ms[1].f, ms[1].d, ms[1].c);
    printf("%a %a %a %a | %a %a %a %a\n", fa[0], fa[1], fa[2], fa[3], da[0][0], da[0][1], da[1][0], da[1][1]);
    printf("%a %a %a %a\n", s, sf, sa[0], sa[1]);
    return 0;
}
