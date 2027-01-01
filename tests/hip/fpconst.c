// Floating-point constants, signs and zero (o2w_stage, src/gpu_ir_fpconst.cuh; GPUCC_FPCONST): every form and look-alikes that must not change. Results are printed as
// bit patterns (a NaN as "nan": which NaN an operation gives is not fixed); compared with gcc.
#include <math.h>
#include <stdio.h>
#include <string.h>
#define NI __attribute__((noinline))
static unsigned long bd(double v) { unsigned long u; memcpy(&u, &v, 8); return u; }
static unsigned bf(float v) { unsigned u; memcpy(&u, &v, 4); return u; }
static void pd(const char *s, double v) { if (v != v) printf(" %s nan", s); else printf(" %s %lx", s, bd(v)); }
static void pf(const char *s, float v) { if (v != v) printf(" %s nan", s); else printf(" %s %x", s, bf(v)); }
NI static double da(double a) { return a + 1.5; }
NI static double ds(double a) { return a - 0.1; }
NI static double dsr(double a) { return 0.1 - a; }
NI static double dm(double a) { return a * 3.7; }
NI static double dd(double a) { return a / 7.0; }
NI static double ddr(double a) { return 7.0 / a; }
NI static float fa(float a) { return a + 1.5f; }
NI static float fs(float a) { return a - 0.1f; }
NI static float fsr(float a) { return 0.1f - a; }
NI static float fm(float a) { return a * 3.7f; }
NI static float fd(float a) { return a / 7.0f; }
NI static double neg(double a) { return -a; }
NI static float negf(float a) { return -a; }
NI static double ab(double a) { return fabs(a); }
NI static float abf(float a) { return fabsf(a); }
NI static double nab(double a) { return -fabs(a); }
NI static double ab2(double a, double b) { return fabs(a) * b + a; }        // the operand lives on
NI static double ab3(double a, double b) { return fabs(a - b) + fabs(b - a) * fabs(a + b); }
NI static float abf3(float a, float b) { return fabsf(a - b) + fabsf(b - a) * fabsf(a + b); }
NI static double zero(double a) { double z = 0.0; if (a > 0.0) z = a; return z; }
NI static double mzero(double a) { return a + -0.0; }
NI static double mul0(double a) { return a * 0.0; }
NI static int cmp(double a) { return (a < 1.5) | (a <= 1.5) << 1 | (a > 1.5) << 2 | (a >= 1.5) << 3 | (a == 1.5) << 4 | (a != 1.5) << 5 | (1.5 < a) << 6 | (a == 0.0) << 7; }
NI static int cmpf(float a) { return (a < 1.5f) | (a <= 1.5f) << 1 | (a > 1.5f) << 2 | (a >= 1.5f) << 3 | (a == 1.5f) << 4 | (a != 1.5f) << 5 | (1.5f < a) << 6 | (a == 0.0f) << 7; }
NI static double twice(double a) { double k = 2.5; return a * k + k; }       // the constant is read twice
NI static double thrice(double a, double b) { double k = 1e10; return (a + k) * (b - k) / k; }
NI static double mixed(double a, long i) { long k = 0x4014000000000000; double d; memcpy(&d, &k, 8); return a * d + (double)(i ^ k); }   // the register is read as an integer too
NI static double loop(const double *p, int n) { double s = 0.0, t = 1.0; for (int i = 0; i < n; i++) { s += p[i] * 0.3; if (s > 4.0) s -= 2.0; t *= -0.5; } return s + t; }
NI static double branch(double a, int c) { double k; if (c) k = 2.0; else k = -3.0; return a * k; }
NI static double flags(double a, long x, long y) { long s = x - y; double z = 0.0; return s < 0 ? z : s == 0 ? a : 1.0; }
NI static double widen(float a) { return a * 0.1; }
NI static float narrow(double a) { return (float)(a * 0.1) + 0.2f; }
NI static double bitops(double a) { unsigned long u = bd(a); u ^= 1ul << 63; u &= ~7ul; double r; memcpy(&r, &u, 8); return r + 1.0; }
NI static double shifts(double a) { unsigned long u = bd(a); u <<= 2; u >>= 2; double r; memcpy(&r, &u, 8); return r; }              // not fabs
NI static double shl1(double a) { unsigned long u = bd(a), w = u << 1; w >>= 1; double r, q; memcpy(&r, &w, 8); w += 3; memcpy(&q, &w, 8); return r - q; }
NI static double calls(double a) { return ds(a * 1.25) * 1.25 + dm(0.75) - 0.75; }
NI static double vol(double a) { volatile double v = 2.0; v = v * 3.0; return a * v; }
NI static double many(double a, float f) {
  double s = 0.0; float g = 0.0f;
  s = s * 0.3333333333333333 + a; g = g * 0.5f - f;
  s = s * 0.25 + a; g = g * 0.515625f - f;
  s = s * 0.2 + a; g = g * 0.53125f - f;
  s = s * 0.16666666666666666 + a; g = g * 0.546875f - f;
  s = s * 0.14285714285714285 + a; g = g * 0.5625f - f; s = -s; g = fabsf(g);
  s = s * 0.125 + a; g = g * 0.578125f - f;
  s = s * 0.1111111111111111 + a; g = g * 0.59375f - f;
  s = s * 0.1 + a; g = g * 0.609375f - f; s = fabs(s) - 7.25;
  s = s * 0.09090909090909091 + a; g = g * 0.625f - f;
  s = s * 0.08333333333333333 + a; g = g * 0.640625f - f;
  s = s * 0.07692307692307693 + a; g = g * 0.65625f - f;
  s = s * 0.07142857142857142 + a; g = g * 0.671875f - f;
  s = s * 0.06666666666666667 + a; g = g * 0.6875f - f;
  s = s * 0.0625 + a; g = g * 0.703125f - f; s = -s; g = fabsf(g);
  s = s * 0.058823529411764705 + a; g = g * 0.71875f - f;
  s = s * 0.05555555555555555 + a; g = g * 0.734375f - f;
  s = s * 0.05263157894736842 + a; g = g * 0.75f - f; s = fabs(s) - 16.25;
  s = s * 0.05 + a; g = g * 0.765625f - f;
  s = s * 0.047619047619047616 + a; g = g * 0.78125f - f;
  s = s * 0.045454545454545456 + a; g = g * 0.796875f - f;
  s = s * 0.043478260869565216 + a; g = g * 0.8125f - f;
  s = s * 0.041666666666666664 + a; g = g * 0.828125f - f;
  s = s * 0.04 + a; g = g * 0.84375f - f; s = -s; g = fabsf(g);
  s = s * 0.038461538461538464 + a; g = g * 0.859375f - f;
  s = s * 0.037037037037037035 + a; g = g * 0.875f - f;
  s = s * 0.03571428571428571 + a; g = g * 0.890625f - f; s = fabs(s) - 25.25;
  s = s * 0.034482758620689655 + a; g = g * 0.90625f - f;
  s = s * 0.03333333333333333 + a; g = g * 0.921875f - f;
  s = s * 0.03225806451612903 + a; g = g * 0.9375f - f;
  s = s * 0.03125 + a; g = g * 0.953125f - f;
  s = s * 0.030303030303030304 + a; g = g * 0.96875f - f;
  s = s * 0.029411764705882353 + a; g = g * 0.984375f - f; s = -s; g = fabsf(g);
  s = s * 0.02857142857142857 + a; g = g * 1.0f - f;
  s = s * 0.027777777777777776 + a; g = g * 1.015625f - f;
  s = s * 0.02702702702702703 + a; g = g * 1.03125f - f; s = fabs(s) - 34.25;
  s = s * 0.02631578947368421 + a; g = g * 1.046875f - f;
  s = s * 0.02564102564102564 + a; g = g * 1.0625f - f;
  s = s * 0.025 + a; g = g * 1.078125f - f;
  s = s * 0.024390243902439025 + a; g = g * 1.09375f - f;
  s = s * 0.023809523809523808 + a; g = g * 1.109375f - f;
  s = s * 0.023255813953488372 + a; g = g * 1.125f - f; s = -s; g = fabsf(g);
  s = s * 0.022727272727272728 + a; g = g * 1.140625f - f;
  s = s * 0.022222222222222223 + a; g = g * 1.15625f - f;
  s = s * 0.021739130434782608 + a; g = g * 1.171875f - f; s = fabs(s) - 43.25;
  s = s * 0.02127659574468085 + a; g = g * 1.1875f - f;
  s = s * 0.020833333333333332 + a; g = g * 1.203125f - f;
  s = s * 0.02040816326530612 + a; g = g * 1.21875f - f;
  s = s * 0.02 + a; g = g * 1.234375f - f;
  s = s * 0.0196078431372549 + a; g = g * 1.25f - f;
  s = s * 0.019230769230769232 + a; g = g * 1.265625f - f; s = -s; g = fabsf(g);
  s = s * 0.018867924528301886 + a; g = g * 1.28125f - f;
  s = s * 0.018518518518518517 + a; g = g * 1.296875f - f;
  s = s * 0.01818181818181818 + a; g = g * 1.3125f - f; s = fabs(s) - 52.25;
  s = s * 0.017857142857142856 + a; g = g * 1.328125f - f;
  s = s * 0.017543859649122806 + a; g = g * 1.34375f - f;
  s = s * 0.017241379310344827 + a; g = g * 1.359375f - f;
  s = s * 0.01694915254237288 + a; g = g * 1.375f - f;
  s = s * 0.016666666666666666 + a; g = g * 1.390625f - f;
  s = s * 0.01639344262295082 + a; g = g * 1.40625f - f; s = -s; g = fabsf(g);
  s = s * 0.016129032258064516 + a; g = g * 1.421875f - f;
  s = s * 0.015873015873015872 + a; g = g * 1.4375f - f;
  s = s * 0.015625 + a; g = g * 1.453125f - f; s = fabs(s) - 61.25;
  s = s * 0.015384615384615385 + a; g = g * 1.46875f - f;
  s = s * 0.015151515151515152 + a; g = g * 1.484375f - f;
  s = s * 0.014925373134328358 + a; g = g * 1.5f - f;
  s = s * 0.014705882352941176 + a; g = g * 1.515625f - f;
  s = s * 0.014492753623188406 + a; g = g * 1.53125f - f;
  s = s * 0.014285714285714285 + a; g = g * 1.546875f - f; s = -s; g = fabsf(g);
  s = s * 0.014084507042253521 + a; g = g * 1.5625f - f;
  s = s * 0.013888888888888888 + a; g = g * 1.578125f - f;
  s = s * 0.0136986301369863 + a; g = g * 1.59375f - f; s = fabs(s) - 70.25;
  s = s * 0.013513513513513514 + a; g = g * 1.609375f - f;
  s = s * 0.013333333333333334 + a; g = g * 1.625f - f;
  s = s * 0.013157894736842105 + a; g = g * 1.640625f - f;
  s = s * 0.012987012987012988 + a; g = g * 1.65625f - f;
  s = s * 0.01282051282051282 + a; g = g * 1.671875f - f;
  s = s * 0.012658227848101266 + a; g = g * 1.6875f - f; s = -s; g = fabsf(g);
  s = s * 0.0125 + a; g = g * 1.703125f - f;
  s = s * 0.012345679012345678 + a; g = g * 1.71875f - f;
  s = s * 0.012195121951219513 + a; g = g * 1.734375f - f; s = fabs(s) - 79.25;
  s = s * 0.012048192771084338 + a; g = g * 1.75f - f;
  s = s * 0.011904761904761904 + a; g = g * 1.765625f - f;
  s = s * 0.011764705882352941 + a; g = g * 1.78125f - f;
  s = s * 0.011627906976744186 + a; g = g * 1.796875f - f;
  s = s * 0.011494252873563218 + a; g = g * 1.8125f - f;
  s = s * 0.011363636363636364 + a; g = g * 1.828125f - f; s = -s; g = fabsf(g);
  s = s * 0.011235955056179775 + a; g = g * 1.84375f - f;
  s = s * 0.011111111111111112 + a; g = g * 1.859375f - f;
  s = s * 0.01098901098901099 + a; g = g * 1.875f - f; s = fabs(s) - 88.25;
  s = s * 0.010869565217391304 + a; g = g * 1.890625f - f;
  return s + g;
}
int main(void) {
  static const double v[] = {0.0, -0.0, 1.0, -1.0, 1.5, -2.25, 1e300, -1e-300, 4e-324, INFINITY, -INFINITY, NAN, 3.3, -7.0};
  const int n = sizeof v / sizeof *v;
  for (int i = 0; i < n; i++) {
    double a = v[i], b = v[(i * 5 + 3) % n]; float f = (float)a, g = (float)b;
    printf("%d:", i);
    pd("da", da(a)); pd("ds", ds(a)); pd("dsr", dsr(a)); pd("dm", dm(a)); pd("dd", dd(a)); pd("ddr", ddr(a)); pf("fa", fa(f)); pf("fs", fs(f)); pf("fsr", fsr(f)); pf("fm", fm(f)); pf("fd", fd(f));
    pd("neg", neg(a)); pf("negf", negf(f)); pd("ab", ab(a)); pf("abf", abf(f)); pd("nab", nab(a)); pd("ab2", ab2(a, b)); pd("ab3", ab3(a, b)); pf("abf3", abf3(f, g));
    pd("zero", zero(a)); pd("mzero", mzero(a)); pd("mul0", mul0(a)); printf(" cmp %x %x", cmp(a), cmpf(f)); pd("twice", twice(a)); pd("thrice", thrice(a, b)); pd("mixed", mixed(a, i));
    pd("branch", branch(a, i & 1)); pd("flags", flags(a, i, 5)); pd("widen", widen(f)); pf("narrow", narrow(a)); pd("bitops", bitops(a)); pd("shifts", shifts(a)); pd("shl1", shl1(a)); pd("calls", calls(a)); pd("vol", vol(a));
    pd("many", many(a * 1e-3, f * 1e-3f)); printf("\n");
  }
  static const double w[] = {1, 2.5, -3, 4, 5, 6.25, 7, -8, 9}; printf("loop"); pd("", loop(w, 9)); printf("\n");
  return 0;
}
