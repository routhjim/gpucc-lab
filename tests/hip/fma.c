// fma() and fmaf() as one instruction: every result to the last bit as the C library gives it. Compared with gcc's output.
// Operand shapes: registers, memory, constants, negations of each operand, the same operand twice, calls in the arguments, loops.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
typedef uint64_t u64; typedef uint32_t u32;
static u64 H = 1469598103934665603ull; static int cnt;
static void d(double x) { u64 b; memcpy(&b, &x, 8); if (x != x) b = 0x7ff8000000000000ull; H = (H ^ b) * 1099511628211ull; cnt++; }
static void f(float x) { u32 b; memcpy(&b, &x, 4); if (x != x) b = 0x7fc00000u; H = (H ^ b) * 1099511628211ull; cnt++; }
static void say(const char* s) { printf("%-10s %6d %016llx\n", s, cnt, (unsigned long long)H); }
#define NI __attribute__((noinline))
double ga = 1.25, gb = -3.5; float gfa = 0.1f; struct S { int k; double x, y; float u, v; } gs = {1, 1e-3, 7.0 / 3, 0.3f, -9.f};
NI void dd(double a, double b, double c) {
    d(fma(a, b, c)); d(fma(-a, b, c)); d(fma(a, -b, c)); d(fma(a, b, -c)); d(fma(-a, b, -c)); d(fma(-a, -b, -c)); d(-fma(a, b, c)); d(-fma(-a, b, -c));
    d(__builtin_fma(a, b, c)); d(__builtin_fma(-(-a), b, c)); d(fma(a, a, c)); d(fma(a, b, a)); d(fma(a, b, b)); d(fma(a, a, a)); d(fma(a, a, -a)); d(fma(-a, a, a));
    d(fma(a, 3.0, c)); d(fma(a, b, 0.1)); d(fma(a, b, 0.0)); d(fma(a, -0.3, -0.7)); d(fma(2.5, b, 1e300)); d(fma(a, b, -0.0)); d(fma(ga, b, c)); d(fma(a, gs.x, gs.y)); d(fma(a, b, -gs.y));
    d(fma(fma(a, b, c), b, a)); d(fma(a, b, fma(b, c, a))); d(a * b + fma(a, b, -(a * b))); d(fma(a + b, a - b, c * c)); d(fma(a, b, c) + a * b + c);
}
NI void ff(float a, float b, float c) {
    f(fmaf(a, b, c)); f(fmaf(-a, b, c)); f(fmaf(a, -b, c)); f(fmaf(a, b, -c)); f(fmaf(-a, b, -c)); f(-fmaf(a, b, c)); f(__builtin_fmaf(a, b, c)); f(fmaf(a, a, c)); f(fmaf(a, b, a));
    f(fmaf(a, 3.0f, c)); f(fmaf(a, b, 0.1f)); f(fmaf(gfa, b, c)); f(fmaf(a, gs.u, -gs.v)); f(fmaf(a, b, 0.1)); d(fma(a, b, c)); d(fmaf(a, b, c) * 2.0); f(fmaf(a, 2, 7));
}
static int seq; NI double next(double x) { seq = seq * 3 + (int)x; return x + seq % 5; }
NI double mem(const double* p, int i, double* q) { double r = fma(p[i], p[i + 1], *q); *q = r; r = fma(r, p[2 * i], *q); q[1] = 1; return fma(r, *p, q[1]); }
NI double horner(const double* k, int n, double x) { double s = k[n]; while (n-- > 0) s = fma(s, x, k[n]); return s; }
NI double dot(const double* a, const double* b, int n) { double s = 0; for (int i = 0; i < n; i++) s = fma(a[i], b[i], s); return s; }
NI void v1(double* restrict o, const double* a, const double* b, const double* c, int n) { for (int i = 0; i < n; i++) o[i] = fma(a[i], b[i], c[i]); }
NI void v2(double* restrict o, const double* a, const double* b, const double* c, double k, int n) { for (int i = 0; i < n; i++) o[i] = fma(-a[i], k, c[i]) - fma(a[i], b[i], -k); }
NI void v3(float* restrict o, const float* a, const float* b, const float* c, int n) { for (int i = 0; i < n; i++) o[i] = fmaf(a[i], b[i], -c[i]); }
NI void v4(float* restrict o, const float* a, const float* b, int n) { for (int i = 0; i < n; i++) o[i] = fmaf(a[i] - b[i], a[i] - b[i], __builtin_fmaf(a[i], 0.5f, -b[i])); }
NI void v5(double* restrict o, const float* a, const int* b, int n) { for (int i = 0; i < n; i++) o[i] = fma(a[i], b[i], o[i]) + fma(3, a[i], 1); }
NI void v6(double* o, int n, double k, double m) { for (int i = 0; i < n; i++) o[i] = o[i] > 0 ? fma(o[i], k, m) : fma(k, m, o[i]); }
NI void v7(double* restrict o, const double* a, double k, double m, int n) { for (int i = 0; i < n; i++) o[i] = fma(k, m, a[i]) * fma(a[i], a[i], k); }
int main(void) {
    static const u64 sp[] = {0, 0x8000000000000000ull, 0x3ff0000000000000ull, 0xbff0000000000000ull, 0x7ff0000000000000ull, 0xfff0000000000000ull, 0x7ff8000000000001ull, 0xfff8000000000123ull, 1, 0x8000000000000001ull,
        0x000fffffffffffffull, 0x0010000000000000ull, 0x7fefffffffffffffull, 0xffefffffffffffffull, 0x3ff0000000000001ull, 0x3fefffffffffffffull, 0x3ca0000000000000ull, 0x1ff0000000000001ull, 0x5fe0000000000003ull, 0x4340000000000001ull};
    static const u32 sf[] = {0, 0x80000000u, 0x3f800000u, 0xbf800000u, 0x7f800000u, 0xff800000u, 0x7fc00001u, 1, 0x80000001u, 0x007fffffu, 0x00800000u, 0x7f7fffffu, 0xff7fffffu, 0x3f800001u, 0x3f7fffffu, 0x1f800001u, 0x5f000003u, 0x4b800001u};
    enum { N = sizeof sp / 8, M = sizeof sf / 4 };
    double x[N]; float y[M]; memcpy(x, sp, sizeof x); memcpy(y, sf, sizeof y);
    for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) for (int k = 0; k < N; k++) dd(x[i], x[j], x[k]);
    say("double");
    for (int i = 0; i < M; i++) for (int j = 0; j < M; j++) for (int k = 0; k < M; k++) ff(y[i], y[j], y[k]);
    say("float");
    u64 r = 88172645463325252ull;
    for (int i = 0; i < 20000; i++) {
        u64 v[3]; double t[3]; float u[6];
        for (int j = 0; j < 3; j++) { r ^= r << 13; r ^= r >> 7; r ^= r << 17; v[j] = i & 1 ? r : (r & 0x800fffffffffffffull) | (1000ull + (r >> 52) % 48) << 52; }
        memcpy(t, v, 24); memcpy(u, v, 24); dd(t[0], t[1], t[2]); ff(u[0], u[2], u[4]); ff(u[1], u[3], u[5]);
    }
    say("random");
    static double a[203], b[203], c[203], o[203]; static float p[203], q[203], s[203], w[203]; static int z[203];
    for (int i = 0; i < 203; i++) { a[i] = 1.0 / (i + 3); b[i] = (i - 100) / 7.0; c[i] = -a[i] * b[i] * (1 + 1e-15 * i); p[i] = (float)a[i]; q[i] = (float)b[i]; s[i] = -p[i] * q[i]; z[i] = i * 77 - 5000; }
    for (int i = 0; i < N; i++) { a[i] = x[i]; b[i + 1] = x[i]; c[i + 3] = x[i]; }
    for (int n = 0; n < 203; n += n < 20 ? 1 : 61) {
#define OUT for (int i = 0; i < 203; i++) { d(o[i]); f(w[i]); }
        v1(o, a, b, c, n); v3(w, p, q, s, n); OUT v2(o, a, b, c, 1.1, n); v4(w, p, q, n); OUT v5(o, p, z, n); OUT v6(o, n, 0.9, 1e-3); OUT v7(o, a, 1 / 3.0, 3, n); OUT
        d(dot(a + 30, b + 30, n > 170 ? 170 : n));
    }
    say("loops");
    double k[3] = {1 / 3.0, 5, 6}; d(mem(b + 50, 7, k)); d(k[0]); d(k[1]); d(horner(b + 30, 20, 0.97)); d(fma(next(1), next(1), 2) + 0 * seq); d(fma(1, 2, 3)); d(fma('a', 2u, 3L)); d(fma(0.1, 10, -1));
    { double (*fp)(double, double, double) = fma; d(fp(0.1, 10, -1)); d((fma)(0.1, 10, -1)); d((seq++, fma(0.1f, 10, -1))); }
    say("rest");
    return 0;
}
