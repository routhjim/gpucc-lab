// Floating-point locals in XMM registers (o2_xslot_stage, src/gpu_ir_xslot.cuh): forms that are renamed
// and look-alikes that must stay in memory. Compared with gcc; the volatile functions are also checked
// in the object code.
#include <math.h>
#include <setjmp.h>
#include <stdio.h>
#include <string.h>
#define N 64
#define NI __attribute__((noinline))
static double a[N][N], b[N][N], x[N], y[N];
static float fx[N], fy[N];
static int calls;

NI static double ext(double v) { calls++; return v * 0.5 + 1.0; }
NI static void put(double *p, double v) { *p += v; }
NI static double sum1(const double *p, int n) { double s = 0; for (int i = 0; i < n; i++) s += p[i]; return s; }
NI static float sumf(const float *p, int n) { float s = 0; for (int i = 0; i < n; i++) s += p[i] * 1.25f; return s; }
// next to vector code (the first loop is vectorised)
NI static double mixvec(int n) {
  double s = 0;
  for (int i = 0; i < n; i++) y[i] = x[i] * 2.0 + y[i];
  for (int i = 0; i < n; i++) s += y[i] * x[i];
  for (int i = 0; i < n; i++) y[i] = y[i] - s;
  return s;
}
// a call inside the live range, before it and behind it
NI static double callin(int n) { double s = 0; for (int i = 0; i < n; i++) s += ext(x[i]); return s; }
NI static double callout(int n) {
  double t = 0, u = ext(3.0);
  for (int i = 0; i < n; i++) t += x[i] * u;
  t = ext(t);
  double w = 1.0;
  for (int i = 0; i < n; i++) w = w * 0.99 + x[i];
  return t + w;
}
NI static double callcold(int n) {
  double s = 0;
  for (int i = 0; i < n; i++) { s += x[i]; if (s > 1e30) s = ext(s); }
  return s;
}
// sqrt: one instruction, with a call on the cold path
NI static double withsqrt(int n) { double s = 0; for (int i = 0; i < n; i++) { double t = x[i] * x[i]; s += sqrt(t + 1.0); } return s; }
// more values live at once than there are registers
NI static double many(int n) {
  double c0 = 1, c1 = 2, c2 = 3, c3 = 4, c4 = 5, c5 = 6, c6 = 7, c7 = 8, c8 = 9, c9 = 10, ca = 11, cb = 12, cc = 13, cd = 14, ce = 15, cf = 16, cg = 17;
  for (int i = 0; i < n; i++) {
    double t = x[i];
    c0 += t; c1 += c0 * .5; c2 -= c1 * .25; c3 += c2 * .125; c4 -= c3 * .5; c5 += c4 * .25; c6 -= c5 * .5; c7 += c6 * .5; c8 -= c7 * .25;
    c9 += c8 * .5; ca -= c9 * .5; cb += ca * .5; cc -= cb * .5; cd += cc * .5; ce -= cd * .5; cf += ce * .5; cg -= cf * .5; c0 -= cg * .001;
  }
  return c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7 + c8 + c9 + ca + cb + cc + cd + ce + cf + cg;
}
// address taken: for the whole loop, only behind it, by a pointer that is stored
NI static double addr1(int n) { double s = 0; for (int i = 0; i < n; i++) { s += x[i]; put(&s, 1.0); } return s; }
NI static double addr2(int n) { double s = 0; for (int i = 0; i < n; i++) s += x[i]; put(&s, 2.0); return s; }
NI static double addr3(int n) { double s = 1, t = 2; double *p = n > 3 ? &s : &t; for (int i = 0; i < n; i++) { *p += x[i]; s = s * 0.5 + t; } return s + t; }
// the bytes of a double: union, memcpy, casts
NI static unsigned long bits(double v) { union { double d; unsigned long u; } z; z.d = v; z.u ^= 1ul << 63; z.d += 1.0; return z.u; }
NI static double halves(double v) { union { double d; float f[2]; unsigned w[2]; } z; z.d = v; z.w[0] = 0; double r = z.d; z.f[1] = 1.5f; return r + z.d; }
NI static double viamem(double v) { long l; memcpy(&l, &v, 8); l += 1L << 52; memcpy(&v, &l, 8); return v * 3.0; }
// a structure and an array on the frame next to scalars
NI static double agg(int n) {
  struct { double p, q; float r; } g = {1, 2, 3}; double loc[300], s = 0, m = -1e9;
  for (int i = 0; i < n; i++) loc[i] = x[i] + g.p;
  for (int i = 0; i < n; i++) { s += loc[n - 1 - i] * g.q; if (loc[i] > m) m = loc[i]; g.p += g.r; }
  return s + m + g.p;
}
NI static double neighbour(int n) { double p = 1, z[2], q = 2; z[0] = x[1]; z[1] = x[2]; for (int i = 0; i < n; i++) { z[i & 1] += p; p += z[0] * q; q = q * .5 + z[1]; } return p + q; }
// assigned on one path only, swapped, carried round a loop, read before the loop writes it
NI static double paths(int n) {
  double u = 1, v = 2, w = 0;
  for (int i = 0; i < n; i++) {
    double t = u; u = v; v = t;
    if (x[i] > 0) w += u; else if (i & 1) { w -= v; u *= 0.5; } else continue;
    switch (i & 3) { case 0: v += 1; break; case 1: w += v; /* fall */ case 2: u -= x[i]; break; default: break; }
  }
  return u + v * 10 + w * 100;
}
NI static double gotos(int n) { double s = 0, k = 1; int i = 0; again: s += k * x[i]; if (s > 10) { k = -k; goto next; } k += 0.25; next: if (++i < n) goto again; return s * k; }
NI static double maybe(int n, int f) { double s; if (f) s = 5; for (int i = 0; i < n; i++) if (f) s += x[i]; return f ? s : -1; }
// float and double together, integer conversions
NI static double conv(int n) { float f = 0; double d = 0; for (int i = 0; i < n; i++) { f += fx[i]; d += f; f = (float)(d * 0.125); int k = (int)d; d -= k; f += k; } return d + f; }
NI static float args(float p, double q, float r, double s, int n) { for (int i = 0; i < n; i++) { p += r; q -= s; r *= .5f; s = s * .5 + p; } return p + (float)q + r + (float)s; }
NI static void nest(int n) {
  for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) { double s = 0; for (int k = 0; k < n; k++) s += a[i][k] * b[k][j]; a[i][j] = s * 1e-3 + 1; }
}
NI static double rec(int d, double v) { double l = v * .5, r = v * .25; if (d == 0) return l - r; double t = rec(d - 1, l); return t + rec(d - 1, r) + l * r; }
// values kept in registers around calls (GPUCC_XCALL): sqrt and its rare call for a negative operand, a call that always runs between many uses,
// one whose argument is made right in front of it, one whose result is used right behind it, two in a row, a float next to doubles
NI static double nearest(int n, double px, double py, int *at) {
  double best = 1e30; *at = -1;
  for (int i = 0; i < n; i++) { double dx = x[i] - px, dy = y[i] - py, d = sqrt(dx * dx + dy * dy); if (d < best) { best = d; *at = i; } }
  return best;
}
NI static double neg(int n) { double s = 0, k = 1.5, m = 0.25; for (int i = 0; i < n; i++) { double r = sqrt(x[i]); if (r != r) { m += k; continue; } s += r * k - m; k *= 0.99; } return s + k + m; }
NI static double hotcall(int n) { double p = 1, q = 2, r = 3, s = 0; for (int i = 0; i < n; i++) { s += p * q + r * p - q * r; p += s * 1e-3; double e = ext(p * q); s += e * p - q + r * p; q = r - s * 1e-3; r = p * 0.5 + q * 0.25; } return s + p + q + r; }
NI static float ext2(float p, double q) { calls += 2; return p - (float)q * 0.5f; }
NI static double tworow(int n) { float f = 1; double d = 2, e = 3; for (int i = 0; i < n; i++) { if (i % 7 == 3) { f = ext2(f, d); e = ext(ext(e)); } d = d * 0.5 + f * e; e -= f * 0.125 + d * d * 1e-6; f = f * 0.75f + (float)(d * 1e-3) * f; } return f + d * 10 + e * 100; }
static jmp_buf jb;
NI static double jumpy(int n) { volatile double k = 1; double s = 0; if (setjmp(jb)) return k; for (int i = 0; i < n; i++) { s += x[i]; k += 1; if (i == 9) longjmp(jb, 1); } return s; }
// volatile: every store of the source happens (5 per function, counted in the object code by regress.sh)
NI double vol_d(double p) { volatile double v; v = p; v = v + 1.0; v = v * 2.0; v = 3.0; v = p; (void)v; return v; }
NI float vol_f(float p) { volatile float v; v = p; v = v + 1.0f; v = v * 2.0f; v = 3.0f; v = p; (void)v; return v; }

int main(void) {
  for (int i = 0; i < N; i++) {
    x[i] = (i * 37 % 19) * 0.37 - 2.5; y[i] = i * 0.11; fx[i] = (float)(x[i] * 0.7); fy[i] = 1.0f / (i + 1);
    for (int j = 0; j < N; j++) { a[i][j] = (i * j % 7) * .3; b[i][j] = (i + 2 * j) % 5 - 1.5; }
  }
  printf("sum %.17g %.9g %.17g\n", sum1(x, N), sumf(fy, N), mixvec(N));
  for (int n = 0; n < 5; n++) printf("short %.17g %.9g\n", sum1(x, n), sumf(fx, n));
  printf("call %.17g %.17g %.17g", callin(N), callout(N), callcold(N)); printf(" %d\n", calls);
  printf("sqrt %.17g many %.17g\n", withsqrt(N), many(N));
  printf("addr %.17g %.17g %.17g %.17g\n", addr1(N), addr2(N), addr3(N), addr3(2));
  printf("bits %lx %.17g %.17g\n", bits(2.75), halves(123.456), viamem(1.1));
  printf("agg %.17g %.17g\n", agg(N), neighbour(20));
  printf("paths %.17g %.17g %.17g %.17g\n", paths(N), gotos(N), maybe(N, 1), maybe(N, 0));
  printf("conv %.17g %.9g\n", conv(N), args(1, 2, 3, 4, 10));
  nest(N); nest(N); { double s = 0; for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) s = s * .9 + a[i][j]; printf("nest %.17g\n", s); }
  { int at; double d = nearest(N, 0.3, 2.2, &at); printf("around %.17g %d %.17g %.17g %.17g\n", d, at, neg(N), hotcall(N), tworow(N)); }
  printf("rec %.17g jump %.17g vol %.17g %.9g\n", rec(7, 3.0), jumpy(N), vol_d(1.5), vol_f(2.5f));
  return 0;
}
