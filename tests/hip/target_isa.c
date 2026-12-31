// Instruction-set consumers of the target table (ir_target_select in src/gpu_ir.cuh): variable
// shifts (shlx/shrx/sarx), rotates by a constant (rorx, also of a value in memory), and-not (andn),
// __builtin_clz / ctz (lzcnt / tzcnt), __builtin_popcount (popcnt, or the in-line fallback),
// byte-swapped loads (movbe).
// The output must be the same for every target and equal to gcc's.
#include <stdio.h>
#include <stdint.h>
#include <string.h>

static uint64_t rng = 0x9E3779B97F4A7C15ull;
static uint64_t next(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }

__attribute__((noinline)) uint64_t shl64(uint64_t x, unsigned n) { return x << n; }
__attribute__((noinline)) uint64_t shr64(uint64_t x, unsigned n) { return x >> n; }
__attribute__((noinline)) int64_t  sar64(int64_t x, unsigned n) { return x >> n; }
__attribute__((noinline)) uint32_t shl32(uint32_t x, unsigned n) { return x << n; }
__attribute__((noinline)) uint32_t shr32(uint32_t x, unsigned n) { return x >> n; }
__attribute__((noinline)) int32_t  sar32(int32_t x, unsigned n) { return x >> n; }
// the count stays in use after the shift, and the flags of a compare are read across a shift
__attribute__((noinline)) uint64_t mix(uint64_t x, uint64_t y, unsigned n, unsigned m) {
    uint64_t r = (x << n) ^ (y >> m) ^ ((uint64_t)((int64_t)x >> m) + n);
    if (n > m) r += x >> n; else r -= y << m;
    for (unsigned i = 0; i < 4; i++) r = (r << (n & 7)) | (r >> ((64 - (n & 7)) & 63));
    return r + n * m;
}
__attribute__((noinline)) uint32_t rot32(uint32_t x, uint32_t y) {
    uint32_t a = (x << 7) | (x >> 25), b = (y >> 13) | (y << 19), c = (x << 30) | (x >> 2);
    return a ^ b ^ c ^ x;   // x is still needed after its rotates
}
__attribute__((noinline)) uint64_t rot64(uint64_t x, uint64_t y) {
    uint64_t a = (x << 41) | (x >> 23), b = (y >> 61) | (y << 3);
    return (a + b) ^ x ^ y;
}
// rotates of values that come straight from memory (rorx with a memory operand), plain and indexed
__attribute__((noinline)) uint64_t rotm(const uint32_t* w, const uint64_t* q, long i, const int* sw) {
    uint32_t s0 = ((w[1] >> 7) | (w[1] << 25)) ^ ((w[i] >> 18) | (w[i] << 14)) ^ (w[i + 2] >> 3);
    uint32_t s1 = (((uint32_t)sw[i] << 9) | ((uint32_t)sw[i] >> 23)) + (((uint32_t)*sw >> 1) | ((uint32_t)*sw << 31));
    uint64_t s2 = ((q[i] << 17) | (q[i] >> 47)) + ((*q >> 63) | (*q << 1));
    return s0 + (uint64_t)s1 * 7u + s2;
}
__attribute__((noinline)) uint64_t andn64(uint64_t x, uint64_t y, uint64_t z) { return (~x & y) ^ (z & ~y); }
__attribute__((noinline)) uint32_t andn32(uint32_t x, uint32_t y) { uint32_t t = ~x & y; return t ? t : x; }
__attribute__((noinline)) int bits(uint64_t x, uint32_t y) {
    int r = 0;
    if (x) r += __builtin_clzll(x) * 3 + __builtin_ctzll(x) * 5;
    if (y) r += __builtin_clz(y) * 7 + __builtin_ctz(y) * 11;
    r += __builtin_popcountll(x) * 13 + __builtin_popcount(y) * 17 + __builtin_ffs((int)y) + __builtin_ffsll((long long)x);
    return r;
}
// bsf in inline asm keeps its meaning (destination unchanged for a zero operand)
__attribute__((noinline)) int ffs_asm(uint32_t x) {
    int r = -1;
    __asm__("bsfl %1, %0" : "+r"(r) : "r"(x));
    return r + 1;
}
__attribute__((noinline)) uint64_t be_load(const unsigned char* p, long i) {
    uint32_t a; uint64_t b;
    memcpy(&a, p + i, 4); memcpy(&b, p + 2 * i + 4, 8);
    return (uint64_t)__builtin_bswap32(a) * 3u + __builtin_bswap64(b) + __builtin_bswap32(*(const uint32_t*)(p + 16));
}

// The same kinds of code in a function with an asm statement: such a function is not optimised and is
// encoded on the host, from the IR the instruction selection has already been through.
__attribute__((noinline)) uint64_t with_asm(uint64_t x, uint64_t y, unsigned n, const unsigned char* p) {
    uint64_t r = x;
    __asm__ volatile("addq $1, %0" : "+r"(r));
    r += (x << n) + (y >> n) + (uint64_t)((int64_t)x >> n);
    r ^= ((uint32_t)x << 5) | ((uint32_t)x >> 27);
    r += ~x & y;
    r ^= ((*(const uint32_t*)(p + 4) << 11) | (*(const uint32_t*)(p + 4) >> 21)) + ((*(const uint64_t*)(p + 32) >> 9) | (*(const uint64_t*)(p + 32) << 55));
    if (y) r += (uint64_t)(__builtin_clzll(y) + __builtin_ctzll(y));
    r += __builtin_bswap32(*(const uint32_t*)(p + 8)) + __builtin_bswap64(*(const uint64_t*)(p + 24));
    return r + (uint64_t)__builtin_popcountll(x);
}

int main(void) {
    unsigned char buf[64];
    for (int i = 0; i < 64; i++) buf[i] = (unsigned char)(i * 37 + 11);
    buf[23] = 0x9C; buf[35] = 0xF1;   // some loaded values are negative as int
    uint64_t h = 0;
    for (int it = 0; it < 20000; it++) {
        uint64_t x = next(), y = next();
        unsigned n = (unsigned)(next() & 63), m = (unsigned)(next() & 31);
        if ((it & 15) == 0) x = 0; if ((it & 31) == 5) y = 0; if ((it & 63) == 9) n = 0;
        h = h * 1099511628211ull + shl64(x, n) + shr64(y, n) + (uint64_t)sar64((int64_t)x, n);
        h = h * 1099511628211ull + shl32((uint32_t)x, m) + shr32((uint32_t)y, m) + (uint32_t)sar32((int32_t)x, m);
        h = h * 1099511628211ull + mix(x, y, n, m) + rot32((uint32_t)x, (uint32_t)y) + rot64(x, y);
        h = h * 1099511628211ull + andn64(x, y, h) + andn32((uint32_t)x, (uint32_t)y);
        h = h * 1099511628211ull + (uint64_t)bits(x, (uint32_t)y) + (uint64_t)ffs_asm((uint32_t)y) + (uint64_t)ffs_asm((uint32_t)x & 0);
        h = h * 1099511628211ull + be_load(buf, (long)(n & 7));
        h = h * 1099511628211ull + with_asm(x, y, n, buf);
        h = h * 1099511628211ull + rotm((const uint32_t*)(buf + 4 * (m & 3)), (const uint64_t*)(buf + 8), (long)(n & 3), (const int*)(buf + 20));
    }
    printf("%016llx\n", (unsigned long long)h);
    return 0;
}
