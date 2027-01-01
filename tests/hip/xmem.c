// Remembered memory, floating-point values (GPUCC_XMEM, o2m_stage in src/gpu_ir_opt2.cuh): a float / double in a part of the frame a
// pointer may reach is known until a store or call that may reach it. Half of these must take the value from the register, the
// other half look the same and must load it again. Prints bits, so that NaN payloads and signed zeros count.
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#define NI __attribute__((noinline))
static void p8(const char* n, double v) { uint64_t b; memcpy(&b, &v, 8); printf("%s %016llx\n", n, (unsigned long long)b); }
static void p4(const char* n, float v) { uint32_t b; memcpy(&b, &v, 4); printf("%s %08x\n", n, b); }
static double* keep; static float* keepf; static int cnt;
NI void esc(double* p) { keep = p; cnt++; }
NI void escf(float* p) { keepf = p; cnt++; }
NI void poke(void) { if (keep) keep[1] += 1.0; }
NI double peek(void) { return keep[0] * 2.0 + keep[1]; }
NI double pure(double a) { return a * 0.5; }
// known: straight code between two calls
NI double known(double x, double y) {
    double a[2], g[2], s = 0; esc(a);
    a[0] = x * y; a[1] = x - y; g[0] = a[0] * 3.0 + a[1]; g[1] = a[0] / a[1];
    s = a[0] * a[0] + a[1] * a[1] + g[0]; s = s * a[0] - g[1]; a[0] = s + a[1]; s += a[0] * a[1]; s -= a[0];
    return s + peek();
}
// a call changes it
NI double call(double x) { double a[2]; esc(a); a[0] = x; a[1] = x + 1; double s = a[1]; poke(); s += a[1]; s = s * 2 + a[1]; poke(); return s - a[1] * a[0]; }
// a store through a pointer of the same type changes it, one of another type cannot
NI double ptr(double x, double* q, int* ip, int k) { double a[2]; esc(a); a[0] = x; a[1] = -x; double s = a[0] * 2; keep[k] = 5.0 + s; s += a[0] + a[1]; *ip = 7; s = s * 3 + a[1]; *q = s; return s + a[0] - a[1]; }
// through a char pointer, in part
NI double bytes(double x, int k) { double a[2]; esc(a); a[0] = x; a[1] = x; unsigned char* c = (unsigned char*)keep; c[k] ^= 0x80; double s = a[0]; c[15 - k] ^= 1; return s + a[1] * 4; }
// indexed in the frame
NI double index_(double x, int k) { double a[4]; esc(a); a[0] = x; a[1] = x * 2; a[2] = x * 3; a[3] = 1; a[k] = 9.5; double s = a[0] + a[1] * 10; a[k ^ 1] = -s; return s + a[0] * a[1] - a[2]; }
// different widths over each other
union U { double d; float f[2]; uint32_t u[2]; uint64_t q; };
NI void escu(union U* u) { keep = &u->d; cnt++; }
NI double widths(double x, float y) { union U u; escu(&u); u.d = x; float h = u.f[1]; u.f[0] = y; double s = u.d; u.u[1] ^= 0x80000000u; p4("w", h); p4("w", u.f[1]); p8("w", s); return u.d; }
NI double ints(double x) { union U u; escu(&u); u.d = x; uint64_t b = u.q; u.q = b | 1; double s = u.d; u.u[0] = 3; return s * 2 + u.d; }
// block copies over it
struct S { double a, b; float c, d; };
NI void escs(struct S* s) { keep = &s->a; cnt++; }
NI double copy(const struct S* q) { struct S s; escs(&s); s.a = 1.5; s.c = 2.5f; double t = s.a + s.c; s = *q; t = t * 3 + s.a * s.c; s.b = t; memcpy(&s.a, &s.b, 8); t += s.a; memset(&s, 0, sizeof s); return t + s.b + s.c; }
// loops and joins
NI double loop(int n, double x) { double a[2], s = 0; esc(a); a[0] = x; a[1] = 0.25; for (int i = 0; i < n; i++) { s += a[0]; a[0] = s * 0.5 + a[1]; if (i & 1) a[1] = a[0] - s; else s += a[1]; s += a[1] * a[0]; if (i % 3 == 2) poke(); } return s + a[1]; }
NI double join(int c, double x) { double a[2]; esc(a); a[0] = x; a[1] = 2; double s = x; if (c & 1) { a[0] = s + 1; s = a[0] * 2; } else if (c & 2) poke(); s += a[0]; if (c & 4) s = -s; return s * a[1] + a[0]; }
// volatile: every access happens
NI double vol(double x) { volatile double v[2]; double a[2]; esc((double*)v); v[0] = x; v[1] = v[0] + v[0]; esc(a); a[0] = v[1]; a[1] = a[0] + v[0]; return a[0] + a[1] + v[1]; }
NI double volcast(double x) { double a[2]; esc(a); a[0] = x; double s = *(volatile double*)a; s += *(volatile double*)a; return s + a[0]; }
// bit copies only: NaN payloads and signed zeros
NI void bits(uint64_t b, uint32_t c) { double a[2]; float f[2]; esc(a); escf(f); memcpy(&a[0], &b, 8); a[1] = a[0]; f[0] = 0; memcpy(&f[1], &c, 4); f[0] = f[1]; p8("b", a[1]); p4("b", f[0]); double z = a[1]; float y = f[0]; poke(); a[0] = z; f[1] = y; p8("b", a[0]); p4("b", f[1]); }
// the other lanes of a register are not zero as behind a load: loops a vectorizer starts with a remembered value
NI void lanes(const double* v, const float* w, double* o, float* q) {
    double a[2]; float f[2]; esc(a); escf(f); a[0] = v[0] + v[1]; f[0] = w[0] * w[1]; a[1] = a[0]; f[1] = f[0]; double s = a[0]; float t = f[0];
    for (int i = 0; i < 16; i++) o[i] = v[i] * a[0]; for (int i = 0; i < 16; i++) q[i] = w[i] * f[0]; for (int i = 0; i < 16; i++) s += v[i]; for (int i = 0; i < 16; i++) t += w[i];
    for (int i = 0; i < 16; i += 5) { p8("l", o[i]); p4("l", q[i]); } p8("l", s + a[1]); p4("l", t + f[1]);
}
// many values at once: no register left to keep them all
NI double press(const double* p) { double a[16], s = 0; esc(a); for (int i = 0; i < 3; i++) { 
    a[0] = p[0] * p[1]; a[1] = p[1] * p[2]; a[2] = p[2] - p[3]; a[3] = p[3] * p[0]; a[4] = p[0] + 1; a[5] = p[1] + 2; a[6] = p[2] + 3; a[7] = p[3] + 4; a[8] = a[0] * a[7]; a[9] = a[1] * a[6]; a[10] = a[2] * a[5]; a[11] = a[3] * a[4];
    a[12] = a[8] - a[9]; a[13] = a[10] + a[11]; a[14] = a[12] * a[13] - a[0]; a[15] = a[14] / (a[13] + 100) + a[1]; s += a[0] - a[1] * a[2] + a[3] * a[4] - a[5] + a[6] * a[7] - a[8] + a[9] - a[10] * a[11] + a[12] - a[13] + a[14] * a[15]; if (i) s = pure(s) + a[i]; } return s + peek(); }
NI float single(float x, float y) { float a[3]; escf(a); a[0] = x * y; a[1] = a[0] + y; a[2] = a[1] * a[0]; keepf[1] = 3; float s = a[1] * a[2]; a[0] = s; return s * a[0] - a[2] + a[1]; }
// own slots, more than fit in registers: parked values
NI double own(double a, double b, double c, double d, int n) { double s = 0; for (int i = 0; i < n; i++) { double e = a * b - s, f = c * d + e, g = e * f - a, h = f * g + b, j = g - h * c, k = h * j + d, l = j * k - e, m = k * l + f, o = l - m * g, p = m * o + h, q = o * p - j, r = p - q * k, t = q * r + l, u = r * t - m, v = t + u * o, w = u - v * p; s = (e - f + g - h + j - k + l - m + o - p + q - r + t - u + v - w) * 1e-3; s = s > 1e3 || s < -1e3 || s != s ? 0.5 : s; a = a * 0.5 + s; } return s + a; }
int main(void) {
    double q[4] = {1.5, -2.25, 3.125, 0.75}; int k = 0; struct S s = {2, 3, 4, 5};
    p8("known", known(1.5, 0.25)); p8("call", call(2)); p8("ptr", ptr(2, q, &k, 0)); p8("ptr", ptr(2, q, &k, 1)); p8("bytes", bytes(1.25, 7)); p8("bytes", bytes(1.25, 6));
    for (int i = 0; i < 4; i++) p8("index", index_(1.5, i));
    p8("widths", widths(1.1, 2.2f)); p8("ints", ints(1.1)); p8("copy", copy(&s)); p8("loop", loop(9, 1.5)); for (int i = 0; i < 8; i++) p8("join", join(i, 1.25));
    p8("vol", vol(1.5)); p8("volcast", volcast(1.5)); bits(0x7ff4000000001234ull, 0x7fa01234u); bits(0xfff8000000000077ull, 0xffc00077u); bits(0x8000000000000000ull, 0x80000000u); bits(1, 1);
    { double v[16], o[16]; float w[16], r[16]; for (int i = 0; i < 16; i++) v[i] = i + 0.5, w[i] = 3 - i; lanes(v, w, o, r); } p8("press", press(q)); p4("single", single(1.5f, 2.5f)); p8("own", own(1.1, 0.9, 1.3, 0.7, 20)); printf("%d %d\n", cnt, k); return 0;
}
