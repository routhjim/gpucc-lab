// Frame slots that change between a register and memory along the way (GPUCC_OPT2B bit 15), address slots by
// flow, and unreachable code: the forms the passes rewrite and look-alikes that must keep their meaning.
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <setjmp.h>
#include <stdint.h>
typedef unsigned u32; typedef unsigned long u64; typedef unsigned char u8; typedef unsigned short u16;
#define NI __attribute__((noinline))
#define ROR(x, n) (((x) >> (n)) | ((x) << (32 - (n))))
static u64 h = 14695981039346656037ull;
static void put(const char* n, u64 v) { h = (h ^ v) * 1099511628211ull; printf("%-12s %016lx\n", n, v); }

// the state array: filled and read back by a variable index, wiped at the end, scalar in between
NI static void wipe(void* p, size_t n) { volatile u8* q = p; while (n--) *q++ = 0; }
NI static void rounds(u32* st, const u32* w) {
    struct { u32 t1, t2, A[8]; } l; u32 i;
    for (i = 0; i < 8; i++) l.A[i] = st[i];
#define RND(a, b, c, d, e, f, g, h, k) do { l.t1 = h + (ROR(e, 6) ^ ROR(e, 11)) + ((e & f) ^ (~e & g)) + k; \
        l.t2 = (ROR(a, 2) ^ ROR(a, 13)) + ((a & b) | (c & (a | b))); d += l.t1; h = l.t1 + l.t2; } while (0)
    for (i = 0; i < 16; i += 8) {
        RND(l.A[0], l.A[1], l.A[2], l.A[3], l.A[4], l.A[5], l.A[6], l.A[7], w[i]);
        RND(l.A[7], l.A[0], l.A[1], l.A[2], l.A[3], l.A[4], l.A[5], l.A[6], w[i + 1]);
        RND(l.A[6], l.A[7], l.A[0], l.A[1], l.A[2], l.A[3], l.A[4], l.A[5], w[i + 2]);
        RND(l.A[5], l.A[6], l.A[7], l.A[0], l.A[1], l.A[2], l.A[3], l.A[4], w[i + 3]);
    }
    for (i = 0; i < 8; i++) st[i] += l.A[i];
    wipe(&l, sizeof l);
}
// a bit writer handed by address to inlined helpers, and out of the function at the end
typedef struct { u64 acc; u32 bits; u8 *start, *ptr, *end; } BW;
static inline u64 bw_init(BW* b, u8* d, size_t n) { b->acc = 0; b->bits = 0; b->start = b->ptr = d; b->end = d + n - 8; return n <= 8; }
static inline void bw_add(BW* b, u64 v, u32 n) { b->acc |= (v & ((1ull << n) - 1)) << b->bits; b->bits += n; }
static inline void bw_flush(BW* b) {
    u32 k = b->bits >> 3; memcpy(b->ptr, &b->acc, 8); b->ptr += k; if (b->ptr > b->end) b->ptr = b->end;
    b->bits &= 7; b->acc >>= k * 8;
}
static inline void only32(BW* b) { if (sizeof(void*) == 4) bw_flush(b); }
NI static u64 bw_done(BW* b) { return (u64)(b->ptr - b->start) * 8 + b->bits; }
NI static u64 writer(u8* d, size_t n, const u32* s, int m) {
    BW b; if (bw_init(&b, d, n)) return 0;
    for (int i = 0; i < m; i++) { bw_add(&b, s[i], 5 + (s[i] & 7)); only32(&b); bw_add(&b, s[i] >> 9, 11); if (i & 1) bw_flush(&b); else { only32(&b); bw_flush(&b); } }
    return bw_done(&b);
}
// the address escapes only on one path / only after the loop / before the loop (then nothing may move)
static u32* leaked; NI static void bump(void) { if (leaked) *leaked += 3; }
NI static u32 late(int n) { u32 v = 1, w = 2; leaked = 0; for (int i = 0; i < n; i++) { v = v * 5 + w; w ^= v >> 3; bump(); } leaked = &v; bump(); w += v; leaked = 0; return v ^ w; }
NI static u32 early(int n) { u32 v = 1; leaked = &v; for (int i = 0; i < n; i++) { v = v * 5; bump(); v ^= i; } leaked = 0; return v; }
NI static u32 onepath(int n, int k) { u32 v = 7; for (int i = 0; i < n; i++) { if (i == k) leaked = &v; v += i; bump(); v *= 3; } leaked = 0; return v; }
// pointers derived, stepped, compared, selected, stored in a struct, returned through a union
NI static u32 derive(int n, int s) {
    u32 a[4] = {1, 2, 3, 4}, b = 9; u32 *p = a + (s & 3), *q = s & 4 ? &b : p; struct { u32* p; } bx; bx.p = &a[2];
    for (int i = 0; i < n; i++) { a[1] += i; a[2] ^= a[1]; *p += 5; b += a[0]; (*q)++; a[3] = a[2] + b; *bx.p += 1; }
    uintptr_t z = (uintptr_t)a; z += 4; a[0] += *(u32*)z; return a[0] ^ a[1] * 3 ^ a[2] * 5 ^ a[3] * 7 ^ b;
}
// slots read and written at other widths and positions than their own
NI static u64 widths(u64 x, int n) {
    union { u64 q; u32 d[2]; u16 w[4]; u8 b[8]; double f; } u; u.q = x; u64 r = 0;
    for (int i = 0; i < n; i++) { u.d[1] += 3; r += u.q; u.w[1] ^= 0x55; r ^= u.d[0]; u.b[i & 7] += 1; u.q += r; }
    u.b[0] = 9; r += u.q; u.w[3] = 77; r ^= u.q; *(u32*)(u.b + 2) = 5; return r + u.q;
}
NI static u32 small(const u8* s, int n) {
    struct { u8 c; u16 w; signed char k; short z; } t = {1, 2, -3, -4}; u32 r = 0;
    for (int i = 0; i < n; i++) { t.c += s[i]; t.w = t.w * 3 + t.c; t.k ^= s[i]; t.z -= t.k; r += t.c + t.w + t.k + t.z; }
    u8 raw[sizeof t]; memcpy(raw, &t, sizeof t); return r * 31 + raw[0] + raw[2];
}
// loops with calls, breaks, goto into and out of a loop, a switch in a loop, an early return
NI static u32 use(const u32* p, int n) { u32 r = 0; for (int i = 0; i < n; i++) r = r * 33 + p[i]; return r; }
NI static u32 flow(int n, int s) {
    u32 a[4] = {5, 6, 7, 8}, r = 0; int i = 0;
    if (s & 1) goto mid;
top: a[0] += a[1]; a[1] ^= i;
mid: a[2] += a[0]; if (a[2] % 11 == 3) r += use(a, 4);
    if (++i < n) goto top;
    for (i = 0; i < n; i++) {
        switch ((a[0] + i) % 7) {
            case 0: a[0] += 3; break; case 1: a[1] += a[0]; break; case 2: a[2] ^= a[1]; continue; case 3: a[3] += use(a, 3); break;
            case 4: a[0] = a[3] >> 1; break; case 5: if (r > 0xfff00000u) return use(a, 4); r += a[2]; break; default: a[i & 3]++;
        }
        a[1]++; if (a[1] == 12345) break;
    }
    return r ^ use(a, 4);
}
// one frame place, different objects of different scopes; an address slot that is a value slot elsewhere
static inline void add2(u32* p, u32* q, u32 v) { *p += v; *q ^= *p; }
NI static u32 scopes(int n) {
    u32 r = 0;
    for (int i = 0; i < n; i++) {
        { u32 x = i, y = r; add2(&x, &y, 7); r += x ^ y; }
        { u64 z = r; z *= 0x100000001ull; r ^= (u32)(z >> 31); }
        { u32 y = r, x = 3; add2(&y, &x, i); add2(&x, &y, r); r += x + y; }
    }
    return r;
}
// volatile: every access stays (counted in the output of a handler-free run only by value)
NI static u32 vol(int n) { volatile u32 v[3] = {1, 2, 3}; u32 t = 0; for (int i = 0; i < n; i++) { v[1] += v[0]; t += v[i % 3]; v[0]++; } return t + v[2]; }
static jmp_buf jb; NI static void thrower(int x) { if (x > 5) longjmp(jb, x); }
NI static u32 sj(int n) { volatile u32 k = 0; u32 a[2] = {1, 2}; leaked = a; int e = setjmp(jb); if (e) { leaked = 0; return k * 100 + e + a[0]; } for (int i = 0; i < n; i++) { k++; a[0] += 2; thrower(i); } leaked = 0; return 1; }
NI static u32 asmio(u32 x, int n) { u32 a[2] = {x, 1}; for (int i = 0; i < n; i++) { a[0] += i; __asm__ volatile("addl $3,%0" : "+m"(a[1])); a[0] ^= a[1]; } return a[0] + a[1]; }
NI static u32 cg(int n) { static void* t[] = {&&l0, &&l1, &&l2, &&end}; u32 a[3] = {1, 2, 3}; int i = 0;
    goto *t[0]; l0: a[0] += a[2]; if (++i > n) goto *t[3]; goto *t[1 + (a[0] & 1)]; l1: a[1] ^= a[0]; a[i % 3]++; goto *t[2]; l2: a[2] += a[1]; goto *t[0]; end: return use(a, 3); }
NI static double fp(const double* s, int n) { double a[3] = {0, 1, 2}; for (int i = 0; i < n; i++) { a[0] += s[i]; a[1] *= 1.0 + a[0] * 1e-3; a[i % 3] += 0.5; } return a[0] + a[1] * a[2]; }
NI static u64 rec(int d, u64 x) { u64 a[2] = {x, d}; if (d) { a[0] += rec(d - 1, x * 3); a[1] ^= a[0]; } for (int i = 0; i < 3; i++) a[0] = a[0] * 7 + a[1]; return a[0] ^ a[d & 1]; }

int main(void) {
    u32 st[8], w[16], s[64]; u8 out[600]; double ds[32];
    for (int i = 0; i < 8; i++) st[i] = i * 0x9e3779b9u; for (int i = 0; i < 16; i++) w[i] = i * i * 77773u + 5; for (int i = 0; i < 64; i++) s[i] = (i + 3) * 2654435761u; for (int i = 0; i < 32; i++) ds[i] = i * 0.25;
    for (int i = 0; i < 5; i++) rounds(st, w); put("rounds", use(st, 8));
    memset(out, 0, sizeof out); u64 nb = writer(out, sizeof out, s, 64); put("writer", nb); u64 c = 0; for (int i = 0; i < 600; i++) c = c * 131 + out[i]; put("bytes", c);
    memset(out, 0, sizeof out); put("writer.s", writer(out, 40, s, 64)); put("writer.0", writer(out, 8, s, 3));
    for (int n = 0; n < 20; n += 6) { put("late", late(n)); put("early", early(n)); put("onepath", onepath(n, 5) ^ onepath(n, 99)); put("widths", widths(n * 0x123456789abcull, n)); put("small", small((u8*)s, n)); put("scopes", scopes(n)); put("vol", vol(n)); put("asmio", asmio(n, n)); put("cg", cg(n)); put("rec", rec(n, n + 1)); put("sj", sj(n)); double f = fp(ds, n); u64 b; memcpy(&b, &f, 8); put("fp", b); }
    for (int k = 0; k < 8; k++) { put("derive", derive(9, k)); put("flow", flow(40 + k, k)); }
    put("all", h); return 0;
}
