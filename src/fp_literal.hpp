#pragma once
// Floating-point literals, correctly rounded (round to nearest, ties to even) to double or float.
//
// Decimal: an estimate that is a few units in the last place off is corrected by exact comparisons of the
// literal with the point half way between two neighbouring values. The comparison needs no copy of the digits:
//   - the integer part of the literal is read into a big integer and compared with the integer part of the
//     half-way point;
//   - if they are equal, the digits of the half-way point behind the decimal point are produced one at
//     a time (fraction times ten, take the integer part) and compared with the digits in the text.
// Every half-way point has at most 1024 bits in front of the binary point and 1075 behind it, so both numbers
// fit in FPL_W words and a literal may have any number of digits. A literal with suffix f is rounded
// once, to float, not by way of double.
#include <stdint.h>
#ifndef __HIP_DEVICE_COMPILE__
#include <string.h>
#endif
#ifndef FPL_FN
#if defined(__CUDACC__) || defined(__HIPCC__)
#define FPL_FN __host__ __device__
#else
#define FPL_FN
#endif
#endif
#define FPL_W 35   // 32-bit words: 1120 bits

struct FplFormat { int p, emin, inf_exp; };   // precision; exponent of the smallest unit; biased exponent of infinity
FPL_FN inline FplFormat fpl_format(bool f32) { FplFormat f; f.p = f32 ? 24 : 53; f.emin = f32 ? -149 : -1074; f.inf_exp = f32 ? 255 : 2047; return f; }

// The literal: digits s[0 .. n) with at most one '.', leading zeros skipped; the value is 0.d1 d2 d3... * 10^pt
struct FplDec { const char* s; uint32_t first, n; int64_t pt; };

// sign of (literal - half-way point m * 2^q), m < 2^54
FPL_FN inline int fpl_cmp(const FplDec& d, uint64_t m, int q) {
    uint32_t a[FPL_W], b[FPL_W];   // integer part of the literal; first the integer part, then the fraction of the point
    for (int i = 0; i < FPL_W; i++) a[i] = b[i] = 0u;
    uint32_t k = d.first;
    int64_t left = d.pt;           // digits in front of the decimal point
    for (; left > 0; left--) {
        uint32_t dig = 0u;         // behind the last digit: zeros
        while (k < d.n && d.s[k] == '.') k++;
        if (k < d.n) dig = (uint32_t)(d.s[k++] - '0');
        uint64_t c = dig;
        for (int i = 0; i < FPL_W; i++) { c += (uint64_t)a[i] * 10u; a[i] = (uint32_t)c; c >>= 32; }
        if (c) return 1;           // larger than any half-way point
    }
    // bit j of m has weight 2^(q + j)
    for (int j = 0; j < 54; j++) if ((m >> j) & 1u) { const int w = q + j; if (w >= 0) b[w >> 5] |= 1u << (w & 31); }
    for (int i = FPL_W - 1; i >= 0; i--) if (a[i] != b[i]) return a[i] > b[i] ? 1 : -1;
    for (int i = 0; i < FPL_W; i++) b[i] = 0u;   // the fraction: bit 31 of the top word is 2^-1
    bool more = false;
    for (int j = 0; j < 54; j++) if ((m >> j) & 1u) { const int w = q + j; if (w < 0) { const int t = FPL_W * 32 + w; b[t >> 5] |= 1u << (t & 31); more = true; } }
    int64_t zeros = -d.pt;         // zeros between the decimal point and the first digit
    for (;;) {
        uint32_t dig = 0u; bool rest = false;
        if (zeros > 0) { zeros--; rest = true; }
        else {
            while (k < d.n && d.s[k] == '.') k++;
            if (k < d.n) { dig = (uint32_t)(d.s[k++] - '0'); rest = true; }
        }
        if (!more) {               // the point has no digits left: any digit but zero decides
            if (dig) return 1;
            if (!rest) return 0;
            continue;
        }
        if (!rest) return -1;
        uint64_t c = 0; uint32_t any = 0u;
        for (int i = 0; i < FPL_W; i++) { c += (uint64_t)b[i] * 10u; b[i] = (uint32_t)c; any |= b[i]; c >>= 32; }
        if (dig != (uint32_t)c) return dig > (uint32_t)c ? 1 : -1;
        more = any != 0u;
    }
}

// The value with bit pattern v in the format, plus half a unit: m * 2^q
FPL_FN inline void fpl_half(uint64_t v, const FplFormat& f, uint64_t& m, int& q) {
    const uint64_t frac = v & ((1ull << (f.p - 1)) - 1u); const int e = (int)(v >> (f.p - 1));
    const uint64_t sig = e ? (frac | (1ull << (f.p - 1))) : frac;
    m = 2u * sig + 1u; q = f.emin + (e ? e - 1 : 0) - 1;
}

// Decimal literal s[0 .. len) without suffix, e.g. "12.5e-3" -> bit pattern in the format
FPL_FN inline uint64_t fpl_decimal(const char* s, uint32_t len, bool f32) {
    const FplFormat f = fpl_format(f32);
    FplDec d; d.s = s; d.first = 0u; d.n = 0u; d.pt = 0;
    uint64_t lead = 0; int nlead = 0; int64_t skipped = 0; bool dot = false, seen = false; int64_t ip = 0;
    uint32_t i = 0;
    for (; i < len; i++) {
        const char c = s[i];
        if (c == '.') { if (dot) break; dot = true; continue; }
        if (c < '0' || c > '9') break;
        if (!seen && c != '0') { seen = true; d.first = i; }
        if (seen) { if (nlead < 18) { lead = lead * 10u + (uint64_t)(c - '0'); nlead++; } if (!dot) ip++; }
        else if (dot) skipped++;
    }
    d.n = i;
    if (!seen) return 0u;
    int64_t e = 0;
    if (i < len && (s[i] == 'e' || s[i] == 'E')) {
        bool neg = false; i++;
        if (i < len && (s[i] == '+' || s[i] == '-')) { neg = s[i] == '-'; i++; }
        for (; i < len && s[i] >= '0' && s[i] <= '9'; i++) if (e < 100000000) e = e * 10 + (s[i] - '0');
        if (neg) e = -e;
    }
    d.pt = (ip ? ip : -skipped) + e;
    const uint64_t inf = (uint64_t)f.inf_exp << (f.p - 1);
    if (d.pt > 310) return inf;
    if (d.pt < -330) return 0u;
    // Estimate: lead * 10^x as a 64-bit significand and a binary exponent; each step loses at most a unit
    // in the last of the 64 places, 11 more than a double has.
    int64_t x = d.pt - nlead; int e2 = 0; uint64_t w = lead;
    while (!(w >> 63)) { w <<= 1; e2--; }
    for (; x > 0; x--) {                                   // * 10 = * 5/4 * 8
        const uint64_t t = (w >> 1) + (w >> 3);
        if (t >> 63) { w = t; e2 += 4; } else { w = t << 1; e2 += 3; }
    }
    for (; x < 0; x++) {                                   // / 10 = * 4/5 / 8
        w = (w / 5u) * 4u + ((w % 5u) * 4u) / 5u; e2 -= 3;
        if (!(w >> 63)) { w <<= 1; e2--; }
    }
    // value = w * 2^e2, 2^63 <= w: cut to the format
    uint64_t v; const int top = e2 + 63, emin_n = f.emin + f.p - 1;   // exponent of the leading bit; the smallest normal one
    if (top >= emin_n) {
        const int be = top - emin_n + 1;
        v = be >= f.inf_exp ? inf : (((uint64_t)be << (f.p - 1)) | ((w >> (64 - f.p)) & ((1ull << (f.p - 1)) - 1u)));
    } else { const int sh = f.emin - e2; v = sh > 63 ? 0u : (w >> sh); }
    for (int it = 0; it < 4096; it++) {
        uint64_t m; int q;
        if (v < inf) {
            fpl_half(v, f, m, q); const int c = fpl_cmp(d, m, q);
            if (c > 0 || (c == 0 && (v & 1u))) { v++; continue; }
        }
        if (v == 0u) break;
        fpl_half(v - 1u, f, m, q); const int c = fpl_cmp(d, m, q);
        if (c < 0 || (c == 0 && (v & 1u))) { v--; continue; }
        break;
    }
    return v;
}

// Hexadecimal literal s[0 .. len) = "0x1.8p3" -> bit pattern in the format
FPL_FN inline uint64_t fpl_hex(const char* s, uint32_t len, bool f32) {
    const FplFormat f = fpl_format(f32);
    uint64_t w = 0; bool sticky = false, dot = false; int64_t e2 = 0;
    uint32_t i = 2;
    for (; i < len; i++) {
        const char c = s[i]; uint32_t d;
        if (c == '.') { if (dot) break; dot = true; continue; }
        if (c >= '0' && c <= '9') d = (uint32_t)(c - '0'); else if (c >= 'a' && c <= 'f') d = (uint32_t)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') d = (uint32_t)(c - 'A' + 10); else break;
        if (!(w >> 60)) { w = w * 16u + d; if (dot) e2 -= 4; } else { sticky |= d != 0u; if (!dot) e2 += 4; }
    }
    if (i < len && (s[i] == 'p' || s[i] == 'P')) {
        bool neg = false; int64_t e = 0; i++;
        if (i < len && (s[i] == '+' || s[i] == '-')) { neg = s[i] == '-'; i++; }
        for (; i < len && s[i] >= '0' && s[i] <= '9'; i++) if (e < 1000000000) e = e * 10 + (s[i] - '0');
        e2 += neg ? -e : e;
    }
    if (!w) return 0u;
    while (!(w >> 63)) { w <<= 1; e2--; }
    const uint64_t inf = (uint64_t)f.inf_exp << (f.p - 1);
    const int64_t top = e2 + 63; const int emin_n = f.emin + f.p - 1;
    if (top > 4000) return inf;
    if (top < f.emin - 1) return 0u;
    const int64_t unit = top >= emin_n ? top - (f.p - 1) : f.emin;      // exponent of the last place kept
    const int sh = (int)(unit - e2);                                    // bits cut off, 1..64
    uint64_t sig = sh >= 64 ? 0u : (w >> sh);
    const uint64_t cut = sh >= 64 ? w : (w << (64 - sh));               // the part cut off, first bit on top
    const bool up = (cut >> 63) && ((cut << 1) || sticky || (sig & 1u));
    sig += up;
    // (a carry out of the significand moves into the exponent field by itself)
    const uint64_t v = top >= emin_n ? (((uint64_t)(top - emin_n) << (f.p - 1)) + sig) : sig;
    return v >= inf ? inf : v;
}
