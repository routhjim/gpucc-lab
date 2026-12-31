/* The late folding stage (src/gpu_ir_latefold.cuh): every form it rewrites, and look-alikes that must
 * keep their meaning. The output must equal gcc's. */
#pragma GCC optimize("wrapv")   /* signed sums here may overflow; gpucc always wraps */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
typedef uint8_t u8; typedef uint16_t u16; typedef uint32_t u32; typedef uint64_t u64;
typedef int32_t i32; typedef int64_t i64;
#define NI __attribute__((noinline))
static u64 H = 1469598103934665603ull;
static void out(u64 v) { for (int i = 0; i < 8; i++) { H ^= (v >> (8 * i)) & 255; H *= 1099511628211ull; } }
static void show(const char* n) { printf("%-10s %016llx\n", n, (unsigned long long)H); }

/* ---- read-modify-write: widths, operations, immediates, registers, flags wanted afterwards ---- */
struct S { u8 b; signed char c; u16 h; short s; u32 w; i32 i; u64 q; i64 l; u8 ab[8]; u16 ah[8]; u32 aw[8]; u64 aq[8]; };
NI void rmw_i(struct S* p) {
    p->b += 1; p->c -= 3; p->h += 1; p->s ^= 0x55; p->w |= 0x10000; p->i &= ~5; p->q -= 1; p->l += 1000;
    p->h += 300; p->b |= 0x80; p->c ^= 0x7F; p->s -= 300; p->w += 0x80000000u; p->q ^= 0xFFFFFFFFull; p->q += 0x7FFFFFFF;
    p->q |= 0x80000000ull; p->q &= 0xFFFFFFFF00000001ull; p->i -= 0x7FFFFFFF; p->h &= 0xFF7F; p->b = (u8)(p->b - 200);
}
NI void rmw_r(struct S* p, u32 x, u64 y, i32 k, u32 j) {
    p->b += (u8)x; p->h ^= (u16)x; p->w -= x; p->q += y; p->l &= (i64)y | 0xFF; p->i |= k; p->s += (short)k;
    p->w = x - p->w; p->w = x + p->w; p->q = y ^ p->q; p->q = y - p->q; p->q += x; p->l += k; p->w += (u32)y;
    p->ab[j] += (u8)y; p->ah[j] -= (u16)x; p->aw[j] ^= x; p->aq[j] |= y; p->aw[j & 3]++; p->aq[j & 3]--; p->aw[j] += p->aw[j ^ 1];
}
NI int rmw_flags(struct S* p) {
    int r = 0;
    if (--p->w) r |= 1; if (p->q += 5) r |= 2; if ((p->i -= 7) < 0) r |= 4; if (!(p->b -= 1)) r |= 8;
    if ((p->w &= 0xFF) == 0) r |= 16; if ((u16)(p->h += 1) == 0) r |= 32; if ((p->l ^= -1) > 0) r |= 64;
    if ((p->w += 0xFFFFFF80u) < 100u) r |= 128;
    return r;
}
NI u32 rmw_live(struct S* p, u32 x) { u32 a = p->w; a += x; p->w = a; return a * 3; }       /* the result lives on */
NI u32 rmw_old(struct S* p, u32 x) { u32 a = p->w; p->w = a + x; return a; }                 /* the old value lives on */
NI void rmw_other(struct S* p, struct S* q) { u32 a = p->w; q->w = 77; p->w = a + 1; q->q = p->q + 1; p->aw[1] = p->aw[2] + 1; }
NI void rmw_base(u32** pp, u32 x) { u32* p = *pp; *p += x; *pp = p + 1; **pp ^= (u32)(uintptr_t)0 + x; }
NI void rmw_idx(u32* a, u32 i) { a[i] += i; a[i + 1] += a[i]; a[i] = i - a[i]; }
static volatile u32 vol;
NI u32 rmw_vol(u32 x) { vol += x; vol ^= 3; vol++; return vol; }
static void t_rmw(void) {
    struct S s, t; memset(&s, 0x5A, sizeof s); memset(&t, 0xC3, sizeof t);
    for (int i = 0; i < 400; i++) {
        rmw_i(&s); for (unsigned k = 0; k < sizeof s; k++) out(((u8*)&s)[k]);
        rmw_r(&s, 0x89ABCDEFu * (u32)i, 0x123456789ABCDEFull * (u64)(i + 1), -i, (u32)i & 7);
        out((u64)rmw_flags(&s)); out(rmw_live(&s, (u32)i)); out(rmw_old(&s, 5)); rmw_other(&s, &t); rmw_other(&s, &s);
        { u32 a[4] = {1, 2, 3, (u32)i}; u32* p = a; rmw_base(&p, 9u + (u32)i); rmw_idx(a, 2); out(a[0]); out(a[1]); out(a[2]); out(a[3]); out((u64)(p - a)); }
        for (unsigned k = 0; k < sizeof s; k++) out(((u8*)&s)[k]); for (unsigned k = 0; k < sizeof t; k++) out(((u8*)&t)[k]);
        out(rmw_vol((u32)i));
    }
    show("rmw");
}

/* ---- values that are extended already, and values that are not ---- */
NI u64 ext_u32(const u32* w, u32 n) { u64 s = 0; for (u32 i = 0; i < n; i += 3) s += w[i] * 3ull + w[i + 1] + w[(i + 2) & 15] + (u64)i; return s; }
NI u64 ext_wrap(const u32* w, u32 i) { u64 s = 0; for (u32 k = 0; k < 6; k++, i++) s = s * 31 + w[i] + (u64)(i + 1u) + (u64)(i - 1u); return s; }   /* i passes 2^32 */
NI u64 ext_param(u64 x, int c) { u32 a = (u32)x; u64 r = 0; while (c-- > 0) { r += (u64)a; if (c & 1) a = (u32)(x >> 8); } return r + a; }
NI i64 ext_s32(i64 x, int c) { i32 a = (i32)x; i64 r = 0; do { r += (i64)a; a = a * 5 - 3; r ^= (i64)(u32)a; } while (c-- > 0); return r; }
NI u64 ext_u8(const u8* p, u8 e, int n) { u64 r = 0; u8 d = (u8)(e + 1); for (int i = 0; i < n; i++) { if (p[i] == e) r += 1000; if (p[i] == d) r += (u64)d << 9; d = (n & 1) ? p[i] : (u8)(d * 7); } return r; }
NI u64 ext_call(u32 (*f)(u32), u32 x) { u64 s = 0; for (u32 i = 0; i < 9; i++) { u32 v = f(i ^ x); s += (u64)v << (i & 7); x = v; } return s; }
NI u32 cb(u32 x) { return x * 0x9E3779B9u; }
NI u64 ext_sel(u32 a, i32 b, int c) { u64 r = c ? a : (u64)(i64)b; if (c > 3) r = a & 0xFF; return (u64)(u32)r + (u64)(u8)r * 3 + (u64)(i64)(i32)r; }
NI u64 ext_goto(u64 x, int c) { u32 a = 7; if (c == 1) goto in; if (c == 2) { a = (u32)x; goto in; } x >>= 3; a = (u16)x; in: x += (u64)a << 4; if (c--) goto in; return x + (u16)a + (u8)a; }
/* sums of bounded values: the bound comes from the loop's test, and some that have none */
static const u32 KT[72] = {3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9};
NI u64 bnd1(const u32* w) { u64 s = 0; for (u32 i = 0; i < 64; i += 8) s = s * 5 + KT[i + 1] + KT[i + 7] + w[(i + 3) & 31]; return s; }
NI u64 bnd2(const u32* w) { u64 s = 0; for (int i = 5; i < 20; i++) s = s * 5 + w[i + 1] + w[i - 5] + (u64)(i + 70000); return s; }
NI u64 bnd3(const u32* w, u32 i, u32 e) { u64 s = 0; for (; i != e; i++) s = s * 5 + w[i + 2] + (u64)(i + 0x3FFFFFFFu); return s; }          /* i wraps */
NI u64 bnd4(u32 i) { u64 r = 0; if (i < 100) r = (u64)(i + 0x3FFFFFFF); if (i > 100) r += (u64)(i + 5); if (i == 77) r += i + 0xFFFFFFFFu; if (i <= 0x7FFFFFFFu) r += (u64)(i + 0x7FFFFFFFu) << 1; return r; }
NI u64 bnd5(int i) { u64 r = 0; if (i < 100) r = (u64)(i + 1); if (i >= 0 && i < 9) r += (u64)(i - 3); if (i <= -1) r ^= (u64)i; if (i > 50000 && i <= 60000) r += (u64)(i * 3 + 7); return r; }
NI u64 bnd6(u64 x) { u64 r = 0; if ((u32)x < 50) r = x + 1; if ((int)x < 50) r += x * 3; return r + (u64)(u32)((u32)x + 1); }                       /* only the low half is bounded */
NI u64 bnd7(const u8* p, const u16* q) { u32 a = p[0], b = q[0]; return (u64)(a + b) + (u64)(a - b) * 3 + p[(a & 3) + (b & 7)]; }
NI u64 bnd8(int n) { u32 a[70]; u64 s = 0; for (u32 i = 0; i < 70; i++) a[i] = i * (u32)n; for (u32 i = 0; i < 64; i += 4) { a[i + 3] ^= a[i + 2] + KT[i + 1]; a[i] = KT[i + 5]; s = s * 3 + a[i + 3] + a[i + 1]; } return s; }
static void t_ext(void) {
    u32 w[32]; for (int i = 0; i < 32; i++) w[i] = 0x80000001u * (u32)i ^ 0x1234u;
    u8 b[64]; for (int i = 0; i < 64; i++) b[i] = (u8)(i * 37);
    for (int i = 0; i < 200; i++) {
        out(ext_u32(w, (u32)i % 14)); out(ext_param(0xFFFFFFFF80000001ull * (u64)i, i % 9)); out((u64)ext_s32(-0x123456789ll * i, i % 7));
        out(ext_u8(b, (u8)i, i % 64)); out(ext_call(cb, (u32)i)); out(ext_sel(0x80000000u + (u32)i, -i, i % 6)); out(ext_goto(0xF0F0F0F0F0F0ull * (u64)i, i % 5));
    }
    out(bnd1(w)); out(bnd2(w)); out(bnd3(w, 3, 9)); out(bnd3(w + 4, 0xFFFFFFFEu, 0xFFFFFFFEu)); { u32 z[2]; z[0] = 7; z[1] = 9; out(bnd3(z, 0xFFFFFFFEu, 0)); }
    for (u32 i = 0; i < 40; i++) { u32 v[] = {i, i + 60, i + 90, 0xFFFFFFF0u + i, 0x7FFFFFF0u + i, i * 2000}; for (int k = 0; k < 6; k++) { out(bnd4(v[k])); out(bnd5((int)v[k])); out(bnd6(v[k] | (u64)i << 33)); } u16 h = (u16)(i * 1700); u8 c[16] = {(u8)(i * 9), 1, 2, 3, 4, 5, 6, 7, 8, 9, 10}; out(bnd7(c, &h)); out(bnd8((int)i)); }
    out(ext_wrap(w + 4, 3)); { const u32* z = w + 8; u64 s = 0; for (u32 i = 0xFFFFFFFEu, k = 0; k < 4; k++, i++) s = s * 7 + z[(i32)i] + (u64)i; out(s); }
    show("ext");
}

/* ---- three-operand sums, copies in front of an operation ---- */
NI u64 lea64(u64 a, u64 b, u64 c) { u64 x = a + b, y = a + 12345, z = b - 77, w = c + a; return (x ^ y) + (z ^ w) * 3 + a + b + c; }
NI u32 lea32(u32 a, u32 b, u32 c) { u32 x = a + b, y = a + 0x7FFFFFFFu, z = b - 0x80000000u, w = c + a; return (x ^ y) + (z ^ w) * 3 + a + b + c; }
NI u64 lea32z(u32 a, u32 b) { u32 x = a + b, y = a + 9; u64 r = x; return r + a + ((u64)y << 1) + b; }
NI int leaflag(u32 a, u32 b) { u32 x = a + b; int r = x < a; if (a + b == 0) r |= 2; if ((i32)(a - 5) < 0) r |= 4; return r + (int)(a & 1) + (int)(b & 1); }
NI u32 ch(u32 x, u32 y, u32 z) { return z ^ (x & (y ^ z)); }
NI u32 maj(u32 x, u32 y, u32 z) { return (x & y) | (z & (x | y)); }
NI u64 acc(u64 a, u64 b, u64 c) { u64 t = a ^ b, u = a & c, v = a | b; t = (a ^ t) * c; return t + u + v + a * b + (a ^ (b & c)) + (c | (a ^ b)); }
NI u32 sha(u32* s, const u32* k, const u32* w, u32 n) {
    u32 a = s[0], b = s[1], c = s[2], d = s[3], e = s[4], f = s[5], g = s[6], h = s[7];
    for (u32 i = 0; i < n; i++) {
        u32 t1 = h + ((e >> 6 | e << 26) ^ (e >> 11 | e << 21) ^ (e >> 25 | e << 7)) + (g ^ (e & (f ^ g))) + k[i] + w[i];
        u32 t2 = ((a >> 2 | a << 30) ^ (a >> 13 | a << 19) ^ (a >> 22 | a << 10)) + ((a & b) | (c & (a | b)));
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    s[0] += a; s[1] += b; s[2] += c; s[3] += d; s[4] += e; s[5] += f; s[6] += g; s[7] += h; return a ^ e;
}
static void t_sum(void) {
    u32 st[8] = {1, 2, 3, 4, 5, 6, 7, 8}, k[16], w[16]; for (int i = 0; i < 16; i++) { k[i] = 0x9E3779B9u * (u32)(i + 1); w[i] = ~k[i] >> i; }
    for (u32 i = 0; i < 300; i++) {
        u64 x = 0x9E3779B97F4A7C15ull * i, y = x << 7 ^ x >> 9;
        out(lea64(x, y, i)); out(lea32((u32)x, (u32)y, i)); out(lea32z((u32)x, (u32)y)); out((u64)leaflag((u32)x, (u32)y)); out((u64)leaflag(i, 0u - i));
        out(ch((u32)x, (u32)y, i)); out(maj((u32)x, (u32)y, i)); out(acc(x, y, i)); out(sha(st, k, w, i & 15));
    }
    for (int i = 0; i < 8; i++) out(st[i]);
    show("sum");
}

/* ---- constants ---- */
static inline __attribute__((always_inline)) u64 hsh(u64 v, int sh, u64 salt, int mode) { switch (mode) { case 4: return ((u32)v * 2654435761u ^ (u32)salt) >> (32 - sh); case 5: return ((v << 24) * 889523592379ull ^ salt) >> (64 - sh); default: return (v * 0xCF1BBCDCB7A56463ull ^ salt) >> (64 - sh); } }
NI u64 cst(u64 v, int a) { return hsh(v, a, 0, 4) + hsh(v, a, 0, 5) * 3 + hsh(v, a, 0, 8) * 5; }
NI int be16(const u8* p, int i) { return p[2 * i] << 8 | p[2 * i + 1]; }
NI i64 muls(i32 a, i64 b, u32 c) { return (i64)(4 * a) + 8 * b + (i64)(16u * c) + (i64)(7 * a) + 200 * b + (i64)(1000u * c) + (i64)(-4 * a) + (-8) * b + (i64)(0x40000000 * (a & 1)); }
NI int cmpk(u32 a, i64 b) { u32 k = 1000; i64 m = -5; return (a < k) + 2 * (b > m) + 4 * (k == a) + 8 * (a - k > k) + 16 * (b == 0x100000000ll); }
static void t_cst(void) {
    u8 b[64]; for (int i = 0; i < 64; i++) b[i] = (u8)(i * 91 + 3);
    for (int i = 0; i < 300; i++) { out(cst(0x9E3779B97F4A7C15ull * (u64)i, 1 + i % 30)); out((u64)be16(b, i % 31)); out((u64)muls(i * 7654321 % 100000, -i * 1234567ll, (u32)i * 77777u)); out((u64)cmpk((u32)i * 10, i - 100)); }
    show("cst");
}

/* ---- low bits, shift counts ---- */
NI u64 lowbits(u64 v, u32 s, u32 n) { return (v >> (s & 63)) & (((u64)1 << n) - 1); }
NI u32 lowbits32(u32 v, u32 s, u32 n) { return (v >> (s & 31)) & ((1u << n) - 1); }
NI u64 lowbits_m(u64 v, u32 n) { return v & (((u64)1 << (n & 63)) - 1); }          /* n = 64 gives 0, not v */
NI u32 lowbits32_m(u32 v, u32 n) { return v & ((1u << (n & 31)) - 1); }
NI u64 lowbits_l(u64 v, u32 n) { u64 m = ((u64)1 << n) - 1; return (v & m) + m; }    /* the mask lives on */
NI u64 lowbits_x(u64 v, u32 n) { return (v & (((u64)1 << n) - 2)) + (v & (((u64)2 << n) - 1)) + (v & (((u32)1 << (n & 31)) - 1)); }
NI u64 shc(u64 v, u32 n) { return (v << (n & 63)) ^ (v >> (n & 63)) ^ (u64)((i64)v >> (n & 63)) ^ (v << (n & 31)) ^ (u64)((u32)v << (n & 31)) ^ (v >> (64 - (n | 1) & 63)) ^ (n & 63); }
typedef struct { u64 c; u32 n; const u8* p; } bs;
NI u64 bits(bs* b, u32 n) { u64 r = (b->c >> ((64 - b->n - n) & 63)) & (((u64)1 << n) - 1); b->n += n; return r; }
static void t_bit(void) {
    for (u32 i = 0; i < 640; i++) {
        u64 v = 0x9E3779B97F4A7C15ull * (i + 1); u32 n = i & 63;
        out(lowbits(v, i, n)); out(lowbits32((u32)v, i, n & 31)); out(lowbits_m(v, i)); out(lowbits_m(v, 64)); out(lowbits32_m((u32)v, i)); out(lowbits32_m((u32)v, 32)); out(lowbits_l(v, n)); out(lowbits_x(v, n)); out(shc(v, i));
        bs b = {v, 0, 0}; for (u32 k = 1; k < 8; k++) out(bits(&b, k)); out(b.n);
    }
    show("bit");
}

/* ---- bytes and words compared, conditions as values ---- */
NI int cmp8(const u8* a, const u8* b, int n) { int i = 0; while (i < n && a[i] == b[i]) i++; return i; }
NI int cmp8o(const u8* a, const u8* b) { return (a[0] < b[0]) + 2 * (a[1] > b[1]) + 4 * (a[2] <= b[2]) + 8 * ((int)a[3] - (int)b[3] < 0) + 16 * ((signed char)a[4] < (signed char)b[4]); }
NI int cmp16(const u16* a, const u16* b, u16 e) { int r = 0; for (int i = 0; i < 6; i++) { if (a[i] == b[i]) r += 1; if (a[i] < e) r += 16; if (b[i] == e) r += 256; if (a[i] > (u8)b[i]) r += 4096; } return r; }
NI int cmp8r(const u8* w, u32 cur, int len, u8 e1, u8 e) { int r = 0; for (u32 k = 0; k < 20; k++) { const u8* m = w + cur + k; if (m[len] != e || m[len - 1] != e1) continue; r += (int)k + 1; } return r; }
NI int setj(u64 a, u64 b, int* p) { int r = 0; int c = a > b; if (__builtin_expect(c != 0, 0)) r += 1; *p = c; if (!!(a == b)) r += 2; int d = (i64)a < (i64)b; if (d) r += 4; if (!d) r += 8; return r + d * 16; }
static void t_cmp(void) {
    u8 a[64], b[64]; u16 h[8], g[8];
    for (int i = 0; i < 500; i++) {
        for (int k = 0; k < 64; k++) { a[k] = (u8)(k * i); b[k] = (u8)(k * i + (k > (i & 63))); }
        for (int k = 0; k < 8; k++) { h[k] = (u16)(i * k * 777); g[k] = (u16)(h[k] ^ ((k & i) << 9)); }
        int c = 0; out((u64)cmp8(a, b, 64)); out((u64)cmp8o(a + (i & 31), b + (i & 15))); out((u64)cmp16(h, g, (u16)(i * 131))); out((u64)cmp8r(a, 5, 1 + i % 9, (u8)i, (u8)(i * 3)));
        out((u64)setj((u64)(i % 7), (u64)(i % 5), &c)); out((u64)c); out((u64)setj(0ull - (u64)i, 3, &c)); out((u64)c);
    }
    show("cmp");
}
int main(void) { t_rmw(); t_ext(); t_sum(); t_cst(); t_bit(); t_cmp(); return 0; }
