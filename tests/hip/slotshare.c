// Floating-point locals whose place in the frame is also touched by other ops (src/gpu_ir_xslot.cuh, O2X_ESC): a saved argument that lay in
// the same bytes, unions, partial stores, in and around loops. Output as with gcc.
#include <stdio.h>
#include <string.h>
#define NI __attribute__((noinline))
static float a[64]; static double d[64]; static int ix[64]; static int G;
NI static int init(const char* s) { G += (int)strlen(s); return G; }
NI static void sink(float v) { G += (int)v; }
NI static void sinkd(double v) { G += 3 * (int)v; }
// the sum is not set when n is 0; the string argument was saved in the same place
NI static float sum1(int n) { init("abc"); float s; for (int k = 0; k < n; k++) { s = 0.f; for (int i = 0; i < 64; i++) s += a[i]; sink(s); } if (n > 0) return s; return 1.f; }
NI static double sum2(int n, const char* p) { init(p); double s, t; for (int k = 0; k < n; k++) { s = 1.; t = 0.; for (int i = 0; i < 64; i++) { s *= 1.0 + d[i] * 1e-3; t += d[ix[i]]; } sinkd(s); } init(p); return n > 0 ? s + t : 0.; }
// the bytes written by integer stores are read: in front of, in and behind a loop
NI static float pun1(unsigned u, int n) { union { float f; unsigned u; } z; z.u = u; for (int i = 0; i < n; i++) z.f += a[i]; return z.f; }
NI static unsigned pun2(float f, int n) { union { float f; unsigned u; } z; z.f = f; for (int i = 0; i < n; i++) { z.f *= 1.5f; if (i == 5) z.u ^= 0x80000000u; } return z.u; }
NI static double pun3(double v, int n) { union { double d; unsigned w[2]; unsigned short h[4]; unsigned long l; } z; z.d = v; for (int i = 0; i < n; i++) { z.d += d[i]; if ((i & 15) == 7) z.w[0] = (unsigned)i; if (i == 20) z.h[3] ^= 0x8000; } z.w[0] &= ~7u; return z.d + (double)(z.l & 1023); }
NI static double pun4(long l, int n) { union { double d; long l; } z; z.l = l; double s = 0; for (int i = 0; i < n; i++) { s += z.d; if (i == 9) z.l += 1L << 52; if (i == 30) sinkd(z.d); } return s; }
NI static float pun5(int n) { union { float f[2]; unsigned long l; } z; z.l = 0x3f80000040000000ul; for (int i = 0; i < n; i++) { z.f[0] += a[i]; z.f[1] *= 1.01f; if (i == 11) { sink(z.f[1]); z.l ^= 0x8000000000000000ul; } } return z.f[0] - z.f[1]; }
NI static float mem1(const void* p, int n) { float s; memcpy(&s, p, 4); for (int i = 0; i < n; i++) s = s * 0.5f + a[i]; int k; memcpy(&k, &s, 4); k &= ~1; memcpy(&s, &k, 4); return s; }
NI static double sel(int n, int w) { double s; for (int i = 0; i < n; i++) { if (i == w) { long q = 0x4008000000000000l + i; memcpy(&s, &q, 8); } else if (i == 0) s = 2.0; s += d[i]; } return n > 0 ? s : -1.; }
// scopes that share places: an integer pair, then floats
NI static double scopes(int n, long x, long y) {
    double r = 0;
    for (int k = 0; k < n; k++) {
        { long p = x + k, q = y - k; init("s"); r += (double)((p ^ q) & 255); init("t"); r += (double)(p & q & 15); }
        { float u = 1, v; for (int i = 0; i < 40; i++) { u += a[i]; v = u * 0.5f; } r += u - v; init("u"); r += v; }
        { double u, v = 0; for (int i = 0; i < 40; i++) { u = d[i]; v += u; } init("v"); r += u * v; }
    }
    return r;
}
int main(void) {
    for (int i = 0; i < 64; i++) { a[i] = (float)(i % 7) * 0.25f; d[i] = (i % 11) * 0.5; ix[i] = (i * 13) & 63; }
    for (int n = 0; n < 4; n++) printf("%g %.12g %.12g\n", sum1(n), sum2(n, "pq"), scopes(n, 1000 + n, 77));
    for (int n = 0; n < 50; n += 7) printf("%g %u %.17g %.17g %g %g %.17g %.17g\n", pun1(0x3fc00000u + n, n), pun2(1.25f, n), pun3(3.5, n), pun4(0x3ff8000000000000l, n), pun5(n), mem1(&a[3], n), sel(n, 3), sel(n, 0));
    printf("%d\n", G); return 0;
}
