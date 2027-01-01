// src/fp80.hpp against the processor's x87 and the C library: fp80_check [rounds]
#include "../../src/fp80.hpp"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static uint64_t x = 88172645463325252ull;
static uint64_t rnd() { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return x; }
static F80 of(long double v) { F80 r; memcpy(&r, &v, 10); return r; }
static long double ld(F80 a) { long double v = 0; memcpy(&v, &a, 10); return v; }
static bool same(F80 a, F80 b) { return (f80_isnan(a) && f80_isnan(b)) || (a.m == b.m && a.se == b.se); }
static F80 any() {
    const uint64_t k = rnd() % 16; F80 r; r.m = rnd() | (1ull << 63); uint32_t e;
    if (k < 6) e = 16383 - 70 + rnd() % 140; else if (k < 8) e = 1 + rnd() % 0x7FFE; else if (k == 8) e = 1 + rnd() % 80; else if (k == 9) e = 0x7FFE - rnd() % 70;
    else if (k == 10) { r.m = rnd() >> (1 + rnd() % 63); return f80_make(r.m, 0, rnd() & 1); }
    else if (k == 11) return f80_make(0, 0, rnd() & 1); else if (k == 12) return rnd() % 3 ? f80_inf(rnd() & 1) : f80_nan();
    else return f80_from_i64((int64_t)rnd() >> (rnd() % 64));
    if (rnd() & 1) r.m = (r.m >> (rnd() % 63)) << (rnd() % 63) | (1ull << 63);
    return f80_make(r.m, e, rnd() & 1);
}
static long bad = 0;
static void no(const char* w, F80 a, F80 b, F80 got, F80 want) { if (bad++ < 20) printf("%s: %La %La: %La, not %La\n", w, ld(a), ld(b), ld(got), ld(want)); }
int main(int argc, char** argv) {
    const long n = argc > 1 ? atol(argv[1]) : 3000000;
    for (long i = 0; i < n; i++) {
        const F80 a = any(), b = rnd() % 8 ? any() : f80_make(a.m ^ (rnd() % 4), a.se ^ (rnd() & 1 ? 0x8000 : 0), false).m >> 63 ? f80_make(a.m ^ (rnd() % 4), a.se & 0x7FFF, rnd() & 1) : a;
        if (f80_exp(b) && !(b.m >> 63)) continue;
        const volatile long double p = ld(a), q = ld(b); F80 w;
        w = of(p + q); if (!same(f80_add(a, b), w)) no("+", a, b, f80_add(a, b), w);
        w = of(p - q); if (!same(f80_sub(a, b), w)) no("-", a, b, f80_sub(a, b), w);
        w = of(p * q); if (!same(f80_mul(a, b), w)) no("*", a, b, f80_mul(a, b), w);
        w = of(p / q); if (!same(f80_div(a, b), w)) no("/", a, b, f80_div(a, b), w);
        const int c = p < q ? -1 : p > q ? 1 : p == q ? 0 : 2; if (f80_cmp(a, b) != c) no("compare", a, b, a, b);
        if (!f80_isnan(a)) {
            const double d = (double)p; const float f = (float)p; uint64_t ud; uint32_t uf; memcpy(&ud, &d, 8); memcpy(&uf, &f, 4);
            if (f80_to_bits(a, 53) != ud) no("to double", a, a, f80_from_bits64(f80_to_bits(a, 53)), of(d)); if (f80_to_bits(a, 24) != uf) no("to float", a, a, a, of(f));
            if (!same(f80_from_double(d), of(d))) no("from double", a, a, f80_from_double(d), of(d));
            if (fabsl(p) < 0x1p63L && f80_to_i64(a) != (int64_t)p) no("to long", a, a, f80_from_i64(f80_to_i64(a)), a); if (p >= 0 && p < 0x1p64L && f80_to_u64(a) != (uint64_t)p) no("to unsigned long", a, a, a, a);
        }
        const int64_t v = (int64_t)rnd() >> (rnd() % 64); if (!same(f80_from_i64(v), of((long double)v)) || !same(f80_from_u64((uint64_t)v, false), of((long double)(uint64_t)v))) no("from long", a, a, a, a);
    }
    for (long i = 0; i < n / 20; i++) {       // literals
        char s[200]; const long double v = ld(any()); if (v != v || isinf(v)) continue;
        switch (rnd() % 6) {
            case 0: snprintf(s, sizeof s, "%.*Le", (int)(rnd() % 30), fabsl(v)); break; case 1: snprintf(s, sizeof s, "%La", fabsl(v)); break; case 2: snprintf(s, sizeof s, "%llu.%llu", (unsigned long long)(rnd() >> (rnd() % 64)), (unsigned long long)(rnd() >> (rnd() % 64))); break;
            case 3: snprintf(s, sizeof s, "0.%0*llu", (int)(rnd() % 40 + 1), (unsigned long long)(rnd() >> (rnd() % 64))); break; case 4: snprintf(s, sizeof s, "%.100Le", fabsl(v)); break;
            default: { const F80 a = of(fabsl(v)); if (!a.m || f80_exp(a) < 2 || f80_exp(a) > 16383 + 50 || f80_exp(a) < 16383 - 60) continue; snprintf(s, sizeof s, "%.150Lf", fabsl(v) + ld(f80_make(1ull << 63, f80_exp(a) - 64, false))); }
        }
        const F80 w = of(strtold(s, nullptr)), g = f80_literal(s, (uint32_t)strlen(s)); if (!same(g, w)) { if (bad++ < 20) printf("literal %s: %La, not %La\n", s, ld(g), ld(w)); }
    }
    static const char* const L[] = {"1e4932", "1.18973149535723176502e+4932", "1.18973149535723176508e+4932", "3.6451995318824746025e-4951", "1.8225997659412373012e-4951", "1.8225997659412373013e-4951", "0", "0.0", "1e-5000", "1e5000", "0x1p-16445", "0x1p-16446", "0x1.8p-16446", "0x1.fffffffffffffffp0", "0x1.ffffffffffffffffp0", "100000000000000000000000000000000000000000", "0x.8p1", "1.e1", ".5"};
    for (const char* s : L) {
        const F80 w = of(strtold(s, nullptr)), g = f80_literal(s, (uint32_t)strlen(s)); if (!same(g, w)) { bad++; printf("literal %s: %La, not %La\n", s, ld(g), ld(w)); } }
    printf("%ld differences\n", bad); return bad != 0;
}
