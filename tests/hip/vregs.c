// Registers for whole functions (GPUCC_VREGS=1, src/gpu_ir_vreg.cuh): shapes that were wrong once, and look-alikes.
#include <stdio.h>
#include <string.h>
typedef unsigned u32; typedef unsigned long u64; typedef unsigned short u16; typedef unsigned char u8;
#define NI __attribute__((noinline))
static u32 g = 1, *keep;
NI static void wr(u32 *p, u32 v) { p[0] ^= v; p[1] += v; }
NI static u32 poke(u32 v) { if (keep) *keep += v; return g = g * 5 + v; }
NI static u32 six(u32 a, u32 b, u32 c, u32 d, u32 e, u32 f) { return a + 3 * b + 5 * c + 7 * d + 11 * e + 13 * f; }
// locals of sibling scopes share bytes of the frame; the address of one is taken anew in every iteration
NI static u32 scopes(u32 x, u32 n) {
    u32 r = 0;
    for (u32 i = 0; i < n; i++) {
        if ((x + i) & 1) { u32 l[2] = {i, x}; wr(l, r); if (l[0] & 4) continue; r ^= l[1]; }
        else { u64 m = x * 3ul + i; u32 o = (u32)(m >> 1); m = m * 5 + o; if ((m & 63) == 9) break; r += (u32)m ^ o; }
        { u32 o = i * x, *w = &o; *w += r; r ^= o; }
    }
    return r;
}
// a small struct moved as a whole, its odd byte written and read by itself
struct N { u16 a; u8 b, c; u32 d; };
NI static u32 whole(u32 x, u32 y) {
    struct N v = {(u16)x, (u8)y, 7, y}, w = {1, 2, 3, 4};
    if (x & 1) w = v;
    w.b ^= (u8)(x >> 3); v = w; v.c += 5; w = v;
    return v.a + w.b * 3u + w.c * 5u + v.d;
}
// an interpreter: an address taken in one case is no business of the others
NI static u32 interp(const u8 *pc, u32 acc) {
    u32 steps = 0;
    for (;; steps++) switch (*pc++) {
        case 0: return acc ^ steps;
        case 1: { u32 l = acc * 3; u64 m = l * 7ul; acc = (u32)(m >> 2) + l; break; }
        case 2: { u32 l[2] = {acc, steps}; wr(l, 9); acc = l[0] - l[1]; break; }
        case 3: { u16 h = (u16)acc; u8 c = (u8)(h >> 3); acc += poke(h) ^ c; break; }
        case 4: { u32 t = acc; keep = &t; poke(3); acc ^= t; keep = 0; break; }
        default: acc += 11;
    }
}
// more values than registers, across calls in likely and unlikely arms, written and read in several widths
NI static u64 crowd(u64 a, u64 b, u32 c, u8 d, int n) {
    u64 e = a * 3, f = b * 5, h = a ^ b, i = c * 7ul, j = d + 1, k = a - b, l = b << 3, m = a >> 2, o = e ^ f, q = h + i, s = 0;
    for (int t = 0; t < n; t++) {
        if ((t & 15) == 15) s += six((u32)e, (u32)f, (u32)h, (u32)i, (u32)j, (u32)k);
        u32 lo = (u32)e; u8 by = (u8)l; short sh = (short)o;
        e += f ^ t; f = f * 3 + h; h ^= i + lo; i += j << 1; j = j * 7 + by; k -= l; l ^= m + sh; m += o; o = (o >> 1) + q; q ^= s + k;
        if (t & 1) s += e / (j | 1); else s ^= (u64)(int)f >> (d & 31);
    }
    return a ^ b ^ c ^ d ^ e ^ f ^ h ^ i ^ j ^ k ^ l ^ m ^ o ^ q ^ s;
}
// the likely way makes no call; recursion, a call through a pointer, a shift count and a division next to live values
NI static u32 early(u32 *p, u32 n, u32 (*fn)(u32)) {
    if (!p) return n;
    if (n < 2) return p[n];
    u32 a = p[0], b = p[1];
    u32 r = early(p + 1, n - 1, fn);
    a = a << (b & 31) | b / (a | 1);
    return fn(r + a) + b % 7 + a;
}
// a return value that is set in front of the early exit, in the return register all along
extern char *getenv(const char *);
NI static u32 preset(const u8 *s) { u32 h = 5; for (; *s; s++) h = h * 31 + (getenv("GPUCC_NOT_SET") ? 1 : *s); return h; }
static int cmp(const void *x, const void *y) { u32 a = *(const u32 *)x, b = *(const u32 *)y; return (a > b) - (a < b); }
int main(void) {
    static const u8 prog[] = {1, 2, 3, 1, 4, 5, 2, 2, 1, 3, 9, 4, 1, 0};
    u32 v[9] = {5, 3, 0x80000001u, 9, 77, 0xffffffffu, 2, 1, 1000};
    for (u32 i = 0; i < 9; i++) {
        printf("%u %u %u %u\n", scopes(v[i], i * 5), whole(v[i], v[8 - i]), interp(prog, v[i]), scopes(i, 40));
        printf("%lu %lu\n", crowd(v[i], v[8 - i], i, (u8)v[i], 40), crowd(i, v[i], 3, 250, (int)i));
        printf("%u %u %u\n", early(v, i, poke), early(0, i, poke), cmp(v + i, v));
    }
    printf("%u %u\n%u\n", preset((const u8 *)""), preset((const u8 *)"abc"), g);
    return 0;
}
