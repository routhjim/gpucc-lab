/* 32-bit shifts by a constant that arrives in CL (src/gpu_ir_shiftimm.cuh), and look-alikes. Output must equal gcc's. */
#include <stdio.h>
#include <stdint.h>
typedef uint32_t u32; typedef int32_t i32; typedef uint64_t u64; typedef uint16_t u16; typedef uint8_t u8;
#define NI __attribute__((noinline))
static u64 H = 1469598103934665603ull;
static void out(u64 v) { for (int i = 0; i < 8; i++) { H ^= (v >> (8 * i)) & 255; H *= 1099511628211ull; } }
struct S { u32 u; i32 i; u16 h; u8 b; signed char c; short s; u32 a[4]; u64 q; };
/* counts of type size_t, narrow types, compound assignment */
NI u32 l16(u32 x) { return x << (8 * sizeof(u16)); }
NI u32 r24(u32 x) { return x >> (8 * sizeof(u16) + 8 * sizeof(u8)); }
NI i32 s31(i32 x) { return x >> (8 * sizeof(x) - 1); }
NI u32 hi(u32 x) { return x << (sizeof(char) * 31); }
NI void mem(struct S* p) { p->u >>= 1; p->i >>= 3; p->h >>= 2; p->b <<= 1; p->c >>= 1; p->s <<= 3; p->a[1] <<= (u8)7; p->a[p->b & 3] >>= 2; p->q >>= 5; }
/* the upper half must be clear, or the sign, when the result is widened */
NI u64 wide(u32 x) { return (u64)(x << (8 * sizeof(u16))) + (u64)(x >> (sizeof(u32))); }
NI long widei(i32 x) { return (long)(x >> sizeof(u32)) * 3; }
NI u64 low(u64 q) { u32 x = (u32)q; x <<= (int)sizeof(u8) - 1; return x; }                     /* count 0: still cuts to 32 bits */
NI u64 low2(u64 q) { u32 x = (u32)q; x >>= (u8)0; return x; }
/* flags of the shift, and flags around it */
NI int fl(u32 x) { if (x >>= sizeof(u16)) return 1; return 2; }
NI int fl2(i32 x) { return (x >> sizeof(u32)) < 0 ? 5 : (x << sizeof(u16)) == 0 ? 6 : 7; }
/* the constant is wanted afterwards; the count is not a constant; it is one on one path only; the shifted value is the count */
NI u32 keep(u32 x, u32* p) { u32 c = 5; asm("" : "+r"(c)); u32 r = x << c; *p = c; return r ^ c; }
NI u32 keep2(u32 x, u32* p) { size_t c = 8 * sizeof(u16); *p = (u32)c; x <<= c; return x + (u32)c; }
NI u32 var(u32 x, u32 n) { return (x << (n & 31)) ^ (x >> (n % 32)); }
NI u32 path(u32 x, int k) { size_t c = 3; if (k > 2) c = (size_t)k; return x << c; }
NI u32 self(void) { size_t c = 3; u32 r = (u32)c << c; return r; }
NI u32 loop(u32 x, int n) { size_t c = 1; u32 r = 0; while (n--) { r ^= x << c; c = (c + 5) & 31; } return r; }
NI u32 many(const u8* a, const u8* b) {                                                         /* x264's packed differences */
    u32 t[4]; for (int i = 0; i < 4; i++) t[i] = (u32)(a[i] - b[i]) + ((u32)(a[i + 4] - b[i + 4]) << (8 * sizeof(u16)));
    u32 s = ((t[0] + t[1]) >> (8 * sizeof(u16) - 1)) & 0x10001; return (t[0] ^ t[2]) + s * 0xffff + (t[3] >> sizeof(u8));
}
int main(void) {
    static const u32 V[] = {0, 1, 2, 3, 0x7FFFFFFF, 0x80000000u, 0xFFFFFFFFu, 0xDEADBEEFu, 0x10001, 0xFFFF0000u, 12345};
    struct S s = {0xDEADBEEFu, -77777777, 0xABCD, 0x9C, -77, -3000, {1, 0xFFFFFFFFu, 3, 0x80000001u}, 0x123456789ABCDEFull};
    for (int i = 0; i < 11; i++) {
        u32 x = V[i], p = 0; u8 a[8], b[8]; for (int k = 0; k < 8; k++) { a[k] = (u8)(x >> k); b[k] = (u8)(x * 7 >> (k + 3)); }
        out(l16(x)); out(r24(x)); out((u64)s31((i32)x)); out(hi(x)); out(wide(x)); out((u64)widei((i32)x)); out(low(x * 0x100000001ull)); out(low2(~(u64)x)); out((u64)fl(x)); out((u64)fl2((i32)x));
        out(keep(x, &p)); out(p); out(keep2(x, &p)); out(p); for (u32 n = 0; n < 32; n++) out(var(x, n)); for (int k = 0; k < 32; k += 3) { out(path(x, k)); out(loop(x, k)); } out(self()); out(many(a, b));
        mem(&s); out(s.u); out((u64)s.i); out(s.h); out(s.b); out((u64)s.c); out((u64)s.s); for (int k = 0; k < 4; k++) out(s.a[k]); out(s.q);
    }
    printf("shiftimm %016llx\n", (unsigned long long)H); return 0;
}
