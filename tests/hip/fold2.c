/* Value-pass folding added with opt2 pass bit 17: NOT / NEG of constants (operand masks built from
 * `~(T)0 << n`), multiplication by 2^k as a shift, branches on a materialized comparison, and dead
 * code in front of a variable shift (which may or may not rewrite EFLAGS). Output must equal gcc's. */
#include <stdio.h>
#include <stdint.h>
typedef unsigned int Instruction;
#define MASK1(n, p) ((~((~(Instruction)0) << (n))) << (p))
#define MASK0(n, p) (~MASK1(n, p))
#define NOINL __attribute__((noinline))
struct TV { long v; unsigned char tt; };
NOINL long getarg(Instruction i, const struct TV* base) {
    return base[(int)((i >> 7) & MASK1(8, 0))].v + base[(int)((i >> 16) & MASK1(8, 0))].v - (int)((i >> 24) & MASK1(8, 0));
}
NOINL Instruction setarg(Instruction i, unsigned v) { return (i & MASK0(8, 7)) | ((v << 7) & MASK1(8, 7)); }
NOINL long negc(long a) { long m = 5; unsigned long u = 0; return a * -m + (long)(~u >> 60) + (int)-(unsigned)7; }
NOINL long scale(long a, int i, unsigned j) { return a + (long)i * 16 + (long)j * 8 + (i * 4) + (long)(j * 1024u); }
/* a comparison result that is kept and tested later, with other flag writers around it */
NOINL int cmpkeep(unsigned a, unsigned b, unsigned c) {
    int ll0 = (a == 0);
    int r = 0;
    if (__builtin_expect((b == 0), 1)) r += 1 + ll0; else r += 10;
    if (__builtin_expect(!!(c > 1), 0)) r += 100 * ll0 + 7;
    if ((a + b >= 31) || c == 3) r += 1000;
    return r;
}
NOINL int boolchain(long a, long b) { int x = a < b; int y = (a ^ b) != 0; if (x) { if (!y) return 1; return 2 + y; } return y ? 3 : 4; }
/* shifts by a variable count between a flag writer and a branch */
struct BS { uint64_t c; unsigned pos; };
static inline void addbits(struct BS* s, uint64_t v, unsigned n) { s->c |= v << s->pos; s->pos += n; }
NOINL uint64_t bits(uint64_t a, uint64_t b, unsigned n) {
    struct BS s; s.c = 0; s.pos = 0;
    addbits(&s, a & 7, 3); addbits(&s, b & 31, 5);
    if (a > b) addbits(&s, a & 127, n);
    return s.c + s.pos;
}
NOINL uint64_t shflags(uint64_t a, unsigned n, int64_t d) {
    uint64_t r = a;
    d -= 3;
    r = (r << n) | (r >> ((64 - n) & 63));
    if (d < 0) r ^= 0x55;     /* must test d, not what the shifts left in EFLAGS */
    return r;
}
int main(void) {
    struct TV base[256]; for (int i = 0; i < 256; i++) { base[i].v = i * 1000003L; base[i].tt = (unsigned char)i; }
    long acc = 0;
    for (Instruction i = 1; i < 4000000000u - 77777777u; i += 77777777u) acc += getarg(i, base) + setarg(i, i >> 5);
    printf("args %ld\n", acc);
    printf("negc %ld %ld\n", negc(3), negc(-1000000007L));
    printf("scale %ld %ld\n", scale(1, -3, 5), scale(-9, 1 << 20, 0xFFFFFFFFu));
    for (unsigned a = 0; a < 2; a++) for (unsigned b = 0; b < 40; b += 13) for (unsigned c = 0; c < 4; c++)
        printf("cmpkeep %u %u %u = %d\n", a, b, c, cmpkeep(a, b, c));
    printf("boolchain %d %d %d %d\n", boolchain(1, 2), boolchain(2, 1), boolchain(5, 5), boolchain(-1, 1));
    printf("bits %lu %lu %lu\n", (unsigned long)bits(13, 77, 7), (unsigned long)bits(1000, 77, 0), (unsigned long)bits(1000, 77, 9));
    for (unsigned n = 0; n < 64; n += 21) printf("shflags %lx %lx\n", (unsigned long)shflags(0x123456789abcdefULL, n, 2), (unsigned long)shflags(0x123456789abcdefULL, n, 4));
    return 0;
}
