// Floats that go through memory and come back: a reload replaced by the register leaves other upper bytes behind, which only
// matters where 8 bytes are read. Compiled with GPUCC_O2_CHECK=1 as well: that check must not take it for an error.
#include <stdio.h>
#include <string.h>
#define NI __attribute__((noinline))
NI double q(double x) { return x * 3; }
NI double f1(double a) { double r = q(a) / 8.0; float s = (float)a; double b = (double)s; return r + b; }
NI float f2(float a, float b) { float s = a * b; volatile float t = s; float u = s + 1; q(u); return s + t - u; }
NI float f3(int n) { float s = (float)n, t; double d = q(s); t = s; return t * (float)d + s; }
NI unsigned long f4(double a) { union { float f; unsigned u; } x; x.f = (float)a; return x.u; }
NI unsigned long f5(double a) { union { float f[2]; double d; unsigned long l; } x; x.l = 0; x.f[0] = (float)a; double d = x.d; unsigned long l; memcpy(&l, &d, 8); return l; }
NI float f6(double a) { float s = (float)a; q(a); if (s > 2) s = -s; q(s); return s; }
NI void f7(float *p, double a) { p[0] = (float)a; p[1] = p[0]; q(a); p[2] = p[0] / p[1]; }
NI float callee(float a, double b, float c) { return a + (float)b * c; }
NI float f8(double a) { float s = (float)a, t = s + 1; q(a); return callee(s, a, t); }
int main(void) {
    float p[3]; f7(p, 1.7);
    printf("%g %g %g %lx %lx %g %g %g %g %g\n", f1(1.1), f2(1.5f, 2.5f), f3(7), f4(3.3), f5(3.3), f6(1.2), f6(9.2), p[1], p[2], f8(2.3));
    return 0;
}
