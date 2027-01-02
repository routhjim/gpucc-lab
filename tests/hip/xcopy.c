// Register copies that one register can serve (GPUCC_XCOPY, src/gpu_ir_xcopy.cuh): operations turned round, loads folded into them, both sides of a copy in one register,
// and look-alikes that must keep the copy. Same output as gcc.
#include <stdio.h>
#include <string.h>
#define NI __attribute__((noinline))
double K1 = 0.25, K2 = -1.5, K3 = 3.0, K4 = 7.0, one = 1.0; volatile double vo = 2.0; float F1 = 0.5f, F2 = -3.0f;
NI double poly(double a, double b, long n) {          // a sum per round, constants kept in registers (flops)
    double s = 0.0;
    for (long i = 1; i <= n; i++) { double u = (double)i * a, w = u * u; s = s + w * ((((K1 * w + K2) * w + K3) * w + K4) * w + b) + one; }
    return s;
}
NI double both(double a, double b, double c) { double t = a + b; double u = t * c; return u + t * a - b; }         // t is needed twice
NI double order(double a, double b) { double t = a * b; return (a - t) / (t - b); }                               // not commutative
NI double mem(double* p, double x) { double y = p[1]; p[1] = x; double z = x * 3.0; return y * z + p[1]; }         // the load must stay in front of the store
NI double vola(double x) { double a = vo; vo = x; return a * (x + 1.0) + vo; }
NI double exits(const double* p, int n, double lim) {                                                              // a value that is wanted where the loop is left
    double s = 1.0, t = 0.0;
    for (int i = 0; i < n; i++) { t = s * p[i]; if (t > lim) return s; s = t + p[i]; if (s < -lim) return t; }
    return s + t;
}
NI float fl(float a, float b, const float* p) { float s = a * F1 + b; for (int i = 0; i < 9; i++) s = F2 * s + p[i] * s + (float)i; return s; }
NI void body(double* x, double* v, const double* m, double dt) {                                                    // n-body: the same factor three times
    for (int i = 0; i < 4; i++) for (int j = i + 1; j < 4; j++) {
        double d0 = x[3 * i] - x[3 * j], d1 = x[3 * i + 1] - x[3 * j + 1], d2 = x[3 * i + 2] - x[3 * j + 2], q = d0 * d0 + d1 * d1 + d2 * d2 + 0.01, g = dt / (q * q);
        v[3 * i] -= d0 * m[j] * g; v[3 * i + 1] -= d1 * m[j] * g; v[3 * i + 2] -= d2 * m[j] * g;
        v[3 * j] += d0 * m[i] * g; v[3 * j + 1] += d1 * m[i] * g; v[3 * j + 2] += d2 * m[i] * g;
    }
}
NI unsigned long mix(unsigned long a, unsigned long b, unsigned long c, int n) {
    unsigned long h = a;
    for (int i = 0; i < n; i++) { unsigned long t = h; t ^= b + i; unsigned long u = t & c; h = (u | a) + t * 3; b = h; b += t; if (u == 77) return b ^ t; c ^= b >> 7; }
    return h ^ b ^ c;
}
NI unsigned m32(unsigned a, unsigned b, long w) { unsigned long x = (unsigned long)w; unsigned y = (unsigned)x; y += a; y *= b; x -= y; return (unsigned)(x >> 3) ^ y; }
NI long regs(long a, long b, long c, long d, long e, long f) { long t = a; t += b; long u = c; u *= t; long v = d; v &= u; long w = e; w |= v; long z = f; z ^= w; return (t << 1) + (u >> 1) - v + (w / (z | 1)) + (a % (e | 1)); }
NI long shifts(long a, long n) { long c = n; c += a; long t = a; t <<= (c & 31); long u = c; u >>= (n & 7); return t ^ u ^ c; }
int main(void) {
    double p[6] = {1.5, -2, 0.5, 3, -0.25, 1}, x[12], v[12], m[4] = {1, 2, 0.5, 4}; float q[9];
    for (int i = 0; i < 12; i++) { x[i] = i * 1.25 - (i % 5) * 2; v[i] = i * 0.1; } for (int i = 0; i < 9; i++) q[i] = 0.125f * i - 0.3f;
    printf("%.17g %.17g %.17g\n", poly(0.01, 2.0, 1000), both(1.5, 2.5, -3), order(3, 5));
    double r = mem(p, 9); double v4 = vola(4), v5 = vola(5); printf("%.17g %.17g %.17g %.17g\n", r, p[1], v4, v5);
    for (int l = 1; l < 2000; l *= 5) printf("%.17g ", exits(p, 6, l)); printf("%.9g\n", fl(1.5f, 0.25f, q));
    for (int i = 0; i < 50; i++) body(x, v, m, 0.01); for (int i = 0; i < 12; i++) printf("%.15g ", v[i]); printf("\n");
    for (int i = 0; i < 9; i++) printf("%lx %x ", mix(i * 77777ul, ~i, i * 0x123456789ul, i * 3), m32(i, i + 5, -i * 991L)); printf("\n");
    for (int i = -3; i < 4; i++) printf("%ld %ld ", regs(i, 7 * i, 3, i - 9, 1L << 40, i ^ 5), shifts(i * 1001, i + 3)); printf("\n");
    return 0;
}
