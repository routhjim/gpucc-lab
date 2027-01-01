// Locals and parameters with one value (docs/inlining.md, "Constants in locals"): every answer must be gcc's.
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
typedef unsigned long long u64; typedef unsigned int u32; typedef unsigned short u16; typedef unsigned char u8;
#define INL static inline __attribute__((always_inline))
__attribute__((noinline)) static long see(long x) { __asm__ volatile("" : "+r"(x)); return x; }
__attribute__((noinline)) static void poke(u32* p) { *p += 7; }
INL u32 width(const u32 e) { ((void)0); (void)e; return 1; }
INL u32 width3(const u32 e) { (void)e; return 3; }
INL u32 notconst(u32 e) { (void)e; return e; }
INL u64 mask(const u8* src, u8 tag, u32 head, const u32 n) {
    const int cs = sizeof(size_t); const size_t sh = (cs * 8) - cs, ff = ~(size_t)0, x01 = ff / 0xFF, x80 = x01 << 7, splat = tag * x01, magic = (ff / 0x7F) >> cs;
    u64 m = 0; int i = n - cs;
    do { size_t c; memcpy(&c, src + i, 8); c ^= splat; c = (((c | x80) - x01) | c) & x80; m <<= cs; m |= (c * magic) >> sh; i -= cs; } while (i >= 0);
    m = ~m;
    if (n == 16) return (u16)((u16)m >> (head & 15) | (u16)m << (-head & 15));
    if (n == 32) return (u32)((u32)m >> (head & 31) | (u32)m << (-head & 31));
    return m >> (head & 63) | m << (-head & 63);
}
INL u32 changed(u32 n, u32 k) { u32 s = 0; for (u32 i = 0; i < k; i++) { s += n * i; n++; } return s; }        // n is assigned
INL u32 taken(u32 n, u32 k) { poke(&n); for (u32 i = 0; i < k; i++) { if (n == 5) s: k += 0; poke((u32*)&(n)); } return n; }
INL u32 paren(u32 n, u32 k) { while (k--) { (n) = (n) * 3 + 1; ((n))++; } return n; }
INL u32 readonly(u32 n, u32 k) { u32 s = 0; while (k--) { s = s * n + (k & n) + (n ? 1 : 2); if (n > 4) s ^= n; } return s; }
INL int narrow(u8 n, signed char m, u32 k) { int s = 0; while (k--) s += n - m; return s; }
INL u32 shadow(u32 n, u32 k) { u32 s = 0; while (k--) { u32 n = k; n += 2; s += n; } return s + n; }
static u64 rng = 88172645463325252ull; static u64 rnd(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }
int main(void) {
    u8 b[64]; u64 h = 0; int k = (int)see(9);
    for (int r = 0; r < 300; r++) {
        for (int i = 0; i < 64; i++) b[i] = rnd() & 3;
        h = h * 31 + mask(b, r & 3, r, 16); h = h * 31 + mask(b, r & 3, r, 32); h = h * 31 + mask(b, r & 3, r, 64);
    }
    printf("%llx\n", h);
    const u32 e = 1u << 4, m = e - 1, w = width(e), w3 = width3(e), nc = notconst(k);
    u32 s = 0;
    for (int i = 0; i < k; i++) { see(i); s += ((i * 7) / w & m) + (i * 100 / w3) + nc; if (e == 16) s ^= w3; }
    printf("%u\n", s);
    const u8 c = 300; const signed char sc = 200; const u16 us = -1; const _Bool t = 42; const u64 big = ~0ull; const int neg = -7; const long l = (long)neg * 1000000007L;
    for (int i = 0; i < k; i++) { see(i); s = s * 5 + c + sc + us + t + (u32)(big >> i) + neg / 2 + neg % 4 + (neg >> 1) + (u32)(l >> i) + ((u32)neg > 5) + (neg < (int)e) + (c > sc) + (us > neg); }
    printf("%u %zu %zu %zu %zu\n", s, sizeof c, sizeof us, sizeof big, sizeof(c + 0));
    printf("%d %d\n", _Generic(c, unsigned char: 1, int: 2, default: 3), _Generic(big, unsigned long long: 1, default: 2));
    const int* pm; const int z = 11, y = z * 2; pm = &z; { int q = 0; for (int i = 0; i < k; i++) { q += *pm; pm = i & 1 ? &z : &y; } printf("%d %d\n", q, &z != &y); }
    const int ar[2] = {1, 2}; const int a1 = ar[1]; const int* const pa = &a1; printf("%d %d\n", a1, *pa);
    for (int i = 0; i < 3; i++) { const int v = i; const int f = 3; printf("%d %d ", v, v * f); }
    printf("\n%u %u %u %u %d %u\n", changed(3, k), taken(5, k), paren(2, k), readonly(6, k), narrow(250, -3, k), shadow(8, k));
    switch (k) { case 1: { const int u = 5; printf("%d", u); } break; case 9: { const int u = 6; if (see(1)) goto in; } { const int u = 7; in: see(u); printf("in\n"); } }
    { const unsigned n = 4; int v[n]; for (unsigned i = 0; i < n; i++) v[i] = i * i; printf("%d %zu\n", v[3], sizeof v); }
    { const volatile int vo = 3; int q = 0; for (int i = 0; i < k; i++) q += vo; printf("%d\n", q); }
    { const u32 a = 0xFFFFFFFFu, d = a + 1, g = a * a; const long long x = (long long)a + 1; const int sh = 33 - 2; printf("%u %u %lld %d %d\n", d, g, x, 1 << sh >> sh, (int)(a >> sh)); }
    return 0;
}
