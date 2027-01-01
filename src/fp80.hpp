#pragma once
// The 80-bit extended format of the x87 (long double) in integer arithmetic: conversions, + - * /, comparisons and literals, each rounded
// once to 64 bits, to nearest, ties to even, as the processor does it. For constants: a GPU has no such type. docs/longdouble.md.
#include <stdint.h>
#ifndef FP80_FN
#if defined(__CUDACC__) || defined(__HIPCC__)
#define FP80_FN __host__ __device__
#else
#define FP80_FN
#endif
#endif
typedef unsigned __int128 fp80_u128;
struct F80 { uint64_t m; uint16_t se; };       // mantissa with its leading one; sign and exponent (bias 16383)

FP80_FN inline F80 f80_make(uint64_t m, uint32_t e, bool neg) { F80 r; r.m = m; r.se = (uint16_t)(e | (neg ? 0x8000u : 0u)); return r; }
FP80_FN inline F80 f80_inf(bool neg) { return f80_make(1ull << 63, 0x7FFF, neg); }
FP80_FN inline F80 f80_nan() { return f80_make(3ull << 62, 0x7FFF, false); }
FP80_FN inline uint32_t f80_exp(const F80& a) { return a.se & 0x7FFFu; }
FP80_FN inline bool f80_neg(const F80& a) { return (a.se >> 15) != 0; }
FP80_FN inline bool f80_isnan(const F80& a) { return f80_exp(a) == 0x7FFFu && (a.m << 1) != 0; }
FP80_FN inline bool f80_isinf(const F80& a) { return f80_exp(a) == 0x7FFFu && (a.m << 1) == 0; }
FP80_FN inline bool f80_iszero(const F80& a) { return f80_exp(a) != 0x7FFFu && a.m == 0; }
FP80_FN inline F80 f80_minus(F80 a) { a.se ^= 0x8000u; return a; }
FP80_FN inline int f80_clz(uint64_t x) { int n = 0; while (!(x >> 63)) { x <<= 1; n++; } return n; }       // x != 0

// w * 2^e (and a little more if sticky), rounded
FP80_FN inline F80 f80_round(fp80_u128 w, int e, bool sticky, bool neg) {
    if (!w) return f80_make(0, 0, neg);
    while (!(uint64_t)(w >> 64)) { w <<= 64; e -= 64; }
    { const int n = f80_clz((uint64_t)(w >> 64)); w <<= n; e -= n; }
    int be = e + 127 + 16383;                                            // the leading one has the weight 2^(e + 127)
    if (be <= 0) {                                                       // below the normal numbers: the last place is 2^-16445
        const int s = 1 - be;
        if (s > 127) { sticky = true; w = 0; } else { sticky |= (w & (((fp80_u128)1 << s) - 1)) != 0; w >>= s; }
        be = 0;
    }
    uint64_t m = (uint64_t)(w >> 64); const uint64_t low = (uint64_t)w;
    if ((low >> 63) && ((low << 1) || sticky || (m & 1u))) {
        if (++m == 0) { m = 1ull << 63; be++; }
    }
    if (be == 0 && (m >> 63)) be = 1;                                    // rounded up to the smallest normal number
    if (be >= 0x7FFF) return f80_inf(neg);
    return f80_make(m, (uint32_t)be, neg);
}
FP80_FN inline int f80_lsb(const F80& a) { const int e = (int)f80_exp(a); return (e ? e : 1) - 16383 - 63; }   // a = m * 2^this

FP80_FN inline F80 f80_from_u64(uint64_t v, bool neg) { return f80_round((fp80_u128)v, 0, false, neg && v); }
FP80_FN inline F80 f80_from_i64(int64_t v) { return f80_from_u64(v < 0 ? 0ull - (uint64_t)v : (uint64_t)v, v < 0); }
FP80_FN inline F80 f80_from_u128(fp80_u128 v, bool neg) { return f80_round(v, 0, false, neg && v); }
FP80_FN inline F80 f80_from_bits64(uint64_t b) {                         // of a double
    const bool neg = (b >> 63) != 0; const int e = (int)(b >> 52) & 0x7FF; const uint64_t f = b & ((1ull << 52) - 1);
    if (e == 0x7FF) { F80 r = f80_inf(neg); if (f) r.m = (3ull << 62) | (f << 11); return r; }
    if (!e && !f) return f80_make(0, 0, neg);
    return f80_round(e ? f | (1ull << 52) : f, (e ? e : 1) - 1075, false, neg);
}
// To a smaller format with p bits of mantissa: its bits (p = 53: double, 24: float, 11: _Float16)
FP80_FN inline uint64_t f80_to_bits(const F80& a, int p) {
    const int ebits = p == 53 ? 11 : p == 24 ? 8 : 5, bias = (1 << (ebits - 1)) - 1, top = (1 << ebits) - 1; const uint64_t sign = f80_neg(a) ? 1ull << (p - 1 + ebits) : 0;
    const uint64_t inf = (uint64_t)top << (p - 1);
    if (f80_isnan(a)) return sign | inf | (1ull << (p - 2)) | ((a.m << 1) >> (65 - p));
    if (f80_isinf(a)) return sign | inf;
    if (!a.m) return sign;
    uint64_t m = a.m; int e = f80_lsb(a); { const int n = f80_clz(m); m <<= n; e -= n; }
    int be = e + 63 + bias, cut = 64 - p;                                // bits to drop
    if (be >= top) return sign | inf;
    if (be <= 0) { cut += 1 - be; be = 0; }
    if (cut > 64) return sign;
    const uint64_t kept = cut == 64 ? 0 : m >> cut, rest = cut == 64 ? m : m << (64 - cut);
    uint64_t r = kept + ((rest >> 63) && ((rest << 1) || (kept & 1u)) ? 1u : 0u);
    r += (uint64_t)(be ? be - 1 : 0) << (p - 1);                         // (the leading one adds the last unit of the exponent)
    return sign | (r >= inf ? inf : r);
}
FP80_FN inline double half_value(uint32_t h) {                          // of the 16 bits of a _Float16
    const uint32_t e = (h >> 10) & 31u, m = h & 1023u; union { uint64_t u; double d; } x;
    if (e == 31u) x.u = 0x7FF0000000000000ull | ((uint64_t)m << 42); else x.d = e ? (double)(1024u + m) / (double)(1ull << 25) * (double)(1ull << e) : (double)m / 16777216.0;
    if (h >> 15) x.u |= 1ull << 63;
    return x.d;
}
FP80_FN inline double f80_to_double(const F80& a) { union { uint64_t u; double d; } x; x.u = f80_to_bits(a, 53); return x.d; }
FP80_FN inline F80 f80_from_double(double d) { union { uint64_t u; double d; } x; x.d = d; return f80_from_bits64(x.u); }
// Towards zero; what does not fit gives 2^63 (signed) as fistp does
FP80_FN inline fp80_u128 f80_trunc(const F80& a) {                       // the magnitude, below 2^128
    const int e = f80_lsb(a); if (e >= 65) return 0;
    return e >= 0 ? (fp80_u128)a.m << e : e <= -64 ? 0 : (fp80_u128)(a.m >> -e);
}
FP80_FN inline int64_t f80_to_i64(const F80& a) {
    const fp80_u128 w = f80_trunc(a); const bool neg = f80_neg(a);
    if (f80_exp(a) >= 16383 + 64 || w > ((fp80_u128)1 << 63) - (neg ? 0 : 1)) return (int64_t)(1ull << 63);
    return neg ? (int64_t)(0 - (uint64_t)w) : (int64_t)(uint64_t)w;
}
FP80_FN inline uint64_t f80_to_u64(const F80& a) { return f80_neg(a) ? (uint64_t)f80_to_i64(a) : f80_exp(a) >= 16383 + 64 ? 1ull << 63 : (uint64_t)f80_trunc(a); }

FP80_FN inline F80 f80_mul(const F80& a, const F80& b) {
    const bool neg = f80_neg(a) != f80_neg(b);
    if (f80_isnan(a)) return a; if (f80_isnan(b)) return b;
    if (f80_isinf(a) || f80_isinf(b)) return f80_iszero(a) || f80_iszero(b) ? f80_nan() : f80_inf(neg);
    return f80_round((fp80_u128)a.m * b.m, f80_lsb(a) + f80_lsb(b), false, neg);
}
FP80_FN inline F80 f80_div(const F80& a, const F80& b) {
    const bool neg = f80_neg(a) != f80_neg(b);
    if (f80_isnan(a)) return a; if (f80_isnan(b)) return b;
    if (f80_isinf(a)) return f80_isinf(b) ? f80_nan() : f80_inf(neg);
    if (f80_isinf(b)) return f80_make(0, 0, neg);
    if (f80_iszero(b)) return f80_iszero(a) ? f80_nan() : f80_inf(neg);
    if (f80_iszero(a)) return f80_make(0, 0, neg);
    uint64_t x = a.m, y = b.m; int e = f80_lsb(a) - f80_lsb(b);
    { const int n = f80_clz(x); x <<= n; e -= n; } { const int n = f80_clz(y); y <<= n; e += n; }
    // 66 or 67 bits of the quotient, a bit at a time
    fp80_u128 r = x, q = 0;
    for (int i = 0; i < 67; i++) { q <<= 1; if (r >= y) { r -= y; q |= 1; } r <<= 1; }
    return f80_round(q, e - 66, r != 0, neg);
}
FP80_FN inline F80 f80_add(const F80& a, const F80& b) {
    if (f80_isnan(a)) return a; if (f80_isnan(b)) return b;
    const bool na = f80_neg(a), nb = f80_neg(b);
    if (f80_isinf(a)) return f80_isinf(b) && na != nb ? f80_nan() : a;
    if (f80_isinf(b)) return b;
    if (f80_iszero(a) && f80_iszero(b)) return f80_make(0, 0, na && nb);
    if (f80_iszero(a)) return b; if (f80_iszero(b)) return a;
    const bool less = f80_exp(a) < f80_exp(b) || (f80_exp(a) == f80_exp(b) && a.m < b.m);
    const F80 x = less ? b : a, y = less ? a : b;                        // |x| >= |y|
    const int d = f80_lsb(x) - f80_lsb(y);
    fp80_u128 p = (fp80_u128)x.m << 62, q = (fp80_u128)y.m << 62; bool sticky = false;
    if (d >= 126) { q = 0; sticky = true; } else if (d) { sticky = (q & (((fp80_u128)1 << d) - 1)) != 0; q >>= d; }
    if (na == nb) p += q; else { p -= q; if (sticky) p -= 1; }           // (what was cut off is between 0 and 1 units: then the difference is a bit more)
    if (!p && !sticky) return f80_make(0, 0, false);
    return f80_round(p, f80_lsb(x) - 62, sticky, f80_neg(x));
}
FP80_FN inline F80 f80_sub(const F80& a, const F80& b) { return f80_isnan(b) ? (f80_isnan(a) ? a : b) : f80_add(a, f80_minus(b)); }
FP80_FN inline int f80_cmp(const F80& a, const F80& b) {                 // -1, 0, 1; 2: a NaN
    if (f80_isnan(a) || f80_isnan(b)) return 2;
    if (f80_iszero(a) && f80_iszero(b)) return 0;
    if (f80_neg(a) != f80_neg(b)) return f80_neg(a) ? -1 : 1;
    const int c = f80_exp(a) != f80_exp(b) ? (f80_exp(a) < f80_exp(b) ? -1 : 1) : a.m != b.m ? (a.m < b.m ? -1 : 1) : 0;
    return f80_neg(a) ? -c : c;
}

FP80_FN inline F80 f80_sqrt(const F80& a) {
    if (f80_isnan(a) || f80_iszero(a) || (f80_isinf(a) && !f80_neg(a))) return a;
    if (f80_neg(a)) return f80_nan();
    uint64_t m = a.m; int e = f80_lsb(a); { const int n = f80_clz(m); m <<= n; e -= n; }
    const int s = (e & 1) ? 67 : 68;                                     // of m * 2^s the root has 66 bits; e - s is even
    fp80_u128 r = 0, q = 0;
    for (int i = 65; i >= 0; i--) {                                      // two bits of it at a time
        uint32_t two = 0; for (int b = 2 * i + 1; b >= 2 * i; b--) two = (two << 1) | (b >= s && b - s < 64 ? (uint32_t)(m >> (b - s)) & 1u : 0u);
        r = (r << 2) | two; const fp80_u128 t = (q << 2) | 1;
        q <<= 1; if (r >= t) { r -= t; q |= 1; }
    }
    return f80_round(q, (e - s) / 2, r != 0, false);
}
// To an integer: 0 towards zero, 1 down, 2 up, 3 to nearest, halves away from zero, 4 to nearest, halves to even
FP80_FN inline F80 f80_rint(const F80& a, int how) {
    const int e = f80_lsb(a); const bool neg = f80_neg(a);
    if (f80_exp(a) == 0x7FFFu || e >= 0 || !a.m) return a;
    const int d = -e; const uint64_t whole = d < 64 ? a.m >> d : 0, rest = d < 64 ? a.m << (64 - d) : d == 64 ? a.m : 1, half = 1ull << 63;
    const bool up = how == 1 ? neg && rest : how == 2 ? !neg && rest : how == 3 ? rest >= half : how == 4 ? rest > half || (rest == half && (whole & 1)) : false;
    F80 r = f80_from_u64(whole + up, false); if (neg) r.se |= 0x8000u;
    return r;
}
FP80_FN inline F80 f80_scale(const F80& a, int64_t n) {                  // a * 2^n
    if (f80_exp(a) == 0x7FFFu || !a.m) return a;
    return f80_round(a.m, f80_lsb(a) + (int)(n > 40000 ? 40000 : n < -40000 ? -40000 : n), false, f80_neg(a));
}

// ---- literals ----
// 32-bit words: 3072 bits. Small, for the stack of a GPU thread. The first 500 digits count exactly, what follows them only as "a little more"; words
// that do not fit are cut off below, far under the last place. Halfway between two numbers, where that would matter, such a value cannot lie: there
// 5^|exponent| divides the digits (or the 65 bits), and then all of it fits.
#define FP80_W 96
struct Fp80Big { uint32_t w[FP80_W]; int n; };
FP80_FN inline bool fp80_muladd(Fp80Big& b, uint32_t f, uint32_t c0, int& e) {      // true: something was cut off
    uint64_t c = c0; for (int i = 0; i < b.n; i++) { c += (uint64_t)b.w[i] * f; b.w[i] = (uint32_t)c; c >>= 32; }
    if (!c) return false;
    if (b.n < FP80_W) { b.w[b.n++] = (uint32_t)c; return false; }
    const bool lost = b.w[0] != 0; for (int i = 1; i < b.n; i++) b.w[i - 1] = b.w[i];
    b.w[b.n - 1] = (uint32_t)c; e += 32;
    return lost;
}
FP80_FN inline uint32_t fp80_divrem(Fp80Big& b, uint32_t d) {
    uint64_t r = 0; for (int i = b.n - 1; i >= 0; i--) { r = (r << 32) | b.w[i]; b.w[i] = (uint32_t)(r / d); r %= d; }
    while (b.n && !b.w[b.n - 1]) b.n--;
    return (uint32_t)r;
}
FP80_FN inline F80 fp80_take(const Fp80Big& b, int e, bool sticky) {     // b * 2^e
    if (!b.n) return f80_make(0, 0, false);
    fp80_u128 w = 0; int i = b.n - 1, k = 0;
    for (; k < 4 && i >= 0; k++, i--) w = (w << 32) | b.w[i];
    e += 32 * (i + 1); for (; i >= 0; i--) sticky |= b.w[i] != 0;
    return f80_round(w, e, sticky, false);
}
// Decimal or hexadecimal literal s[0 .. len); a suffix ends it
FP80_FN inline F80 f80_literal(const char* s, uint32_t len) {
    Fp80Big b; b.n = 0;
    uint32_t i = 0; bool dot = false, sticky = false; int64_t e = 0;
    const bool hex = len > 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X');
    if (hex) i = 2;
    const uint32_t base = hex ? 16u : 10u; int64_t scale = 0; int sig = 0; const int most = hex ? 40 : 500; int x2 = 0;       // digits that are kept
    for (; i < len; i++) {
        const char c = s[i]; uint32_t d;
        if (c == '\'') continue;
        if (c == '.') { if (dot) break; dot = true; continue; }
        if (c >= '0' && c <= '9') d = (uint32_t)(c - '0'); else if (hex && c >= 'a' && c <= 'f') d = (uint32_t)(c - 'a' + 10); else if (hex && c >= 'A' && c <= 'F') d = (uint32_t)(c - 'A' + 10); else break;
        if (sig >= most) { sticky |= d != 0; if (!dot) scale++; continue; }
        if (sig || d) { sig++; if (!b.n) { b.w[0] = 0; b.n = 1; } fp80_muladd(b, base, d, x2); }
        if (dot) scale--;
    }
    if (i < len && (hex ? (s[i] == 'p' || s[i] == 'P') : (s[i] == 'e' || s[i] == 'E'))) {
        i++; bool neg = false; if (i < len && (s[i] == '+' || s[i] == '-')) { neg = s[i] == '-'; i++; }
        for (; i < len && s[i] >= '0' && s[i] <= '9'; i++) if (e < 100000000) e = e * 10 + (s[i] - '0');
        if (neg) e = -e;
    }
    while (b.n && !b.w[b.n - 1]) b.n--;
    if (!b.n) return f80_make(0, 0, false);
    if (hex) { const int64_t x = scale * 4 + e; return x > 40000 ? f80_inf(false) : x < -40000 ? f80_make(0, 0, false) : fp80_take(b, (int)x, sticky); }
    e += scale;                                                          // b * 10^e, b < 10^sig
    if (e + sig > 4940) return f80_inf(false);
    if (e + sig < -4960) return f80_make(0, 0, false);
    if (e >= 0) { for (; e >= 9; e -= 9) sticky |= fp80_muladd(b, 1000000000u, 0u, x2); for (; e > 0; e--) sticky |= fp80_muladd(b, 10u, 0u, x2); return fp80_take(b, x2, sticky); }
    // divided by 10^-e, filled up with zeros from below before each step
    for (int64_t k = -e; k > 0;) {
        const int up = FP80_W - b.n;
        if (up > 0) { for (int q = b.n - 1; q >= 0; q--) b.w[q + up] = b.w[q]; for (int q = 0; q < up; q++) b.w[q] = 0; b.n += up; x2 -= 32 * up; }
        const bool nine = k >= 9; sticky |= fp80_divrem(b, nine ? 1000000000u : 10u) != 0; k -= nine ? 9 : 1;
    }
    return fp80_take(b, x2, sticky);
}
