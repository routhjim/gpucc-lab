// __builtin_add_overflow and its relatives with operands and results of every integer type, against gcc
#include <stdio.h>
#include <limits.h>
typedef unsigned char u8; typedef unsigned short u16; typedef unsigned u32; typedef unsigned long u64; typedef signed char s8;
#define N __attribute__((noinline))
#define F(r, a, b) \
    N static unsigned long f_##r##_##a##_##b(a x, b y) { r z = 0; unsigned long h = 0; \
        h = h * 2 + __builtin_add_overflow(x, y, &z); h = h * 31 + (unsigned long)z; h = h * 2 + __builtin_sub_overflow(x, y, &z); h = h * 31 + (unsigned long)z; \
        h = h * 2 + __builtin_mul_overflow(x, y, &z); h = h * 31 + (unsigned long)z; if (__builtin_add_overflow(x, 100, &z)) h += 5; return h * 31 + (unsigned long)z; }
#define B(r, a) F(r, a, s8) F(r, a, u8) F(r, a, short) F(r, a, u16) F(r, a, int) F(r, a, u32) F(r, a, long) F(r, a, u64)
#define A(r) B(r, s8) B(r, u8) B(r, short) B(r, u16) B(r, int) B(r, u32) B(r, long) B(r, u64)
A(s8) A(u8) A(short) A(u16) A(int) A(u32) A(long) A(u64)
static const long v[] = { 0, 1, -1, 2, 127, 128, 255, 256, -128, -129, 32767, 65535, 65536, -32768, INT_MAX, INT_MIN, UINT_MAX, 1l << 32, LONG_MAX, LONG_MIN, LONG_MAX - 1, 3037000500l, -7 };
#define NV (sizeof v / sizeof *v)
#define CF(r, a, b) h = h * 1099511628211ul + f_##r##_##a##_##b((a)v[i], (b)v[j]);
#define CB(r, a) CF(r, a, s8) CF(r, a, u8) CF(r, a, short) CF(r, a, u16) CF(r, a, int) CF(r, a, u32) CF(r, a, long) CF(r, a, u64)
#define CA(r) { unsigned long h = 0; for (int i = 0; i < NV; i++) for (int j = 0; j < NV; j++) { CB(r, s8) CB(r, u8) CB(r, short) CB(r, u16) CB(r, int) CB(r, u32) CB(r, long) CB(r, u64) } printf(#r " %016lx\n", h); }
int main(void) {
    CA(s8) CA(u8) CA(short) CA(u16) CA(int) CA(u32) CA(long) CA(u64)
    printf("%d %d %d %d\n", __builtin_popcount(0x1ffffffffl), __builtin_ctzll(8), __builtin_clz(1u), __builtin_popcountll(-1));
    return 0;
}
