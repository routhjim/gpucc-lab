// A program with an fma of its own, and one that hides the name: the program's function is called.
#include <stdio.h>
double fma(double a, double b, double c) { return a - b - c; }
static float fmaf(float a, float b, float c) { return a + 10 * b + 100 * c; }
static double hide(double (*fma)(double, double, double), double x) { return fma(x, 2, 3); }
static double other(double a, double b, double c) { return a * 1000 + b * 100 + c; }
int main(void) {
    double v[9], w[9];
    for (int i = 0; i < 9; i++) v[i] = i;
    for (int i = 0; i < 9; i++) w[i] = fma(v[i], 2, 3) + fmaf(v[i], 1, 2);
    for (int i = 0; i < 9; i++) printf("%g ", w[i]);
    printf("%g %g %g\n", fma(5, 2, 1), fmaf(5, 2, 1), hide(other, 4));
    return 0;
}
