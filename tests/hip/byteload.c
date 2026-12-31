/* Big-endian and little-endian loads written as shifts and ors of byte loads, in the spellings that
   must become one load (+ bswap) and in spellings that look alike and must not. Compared with gcc. */
#include <stdio.h>
#include <stdint.h>
#define NOINL __attribute__((noinline))
#define GET_BE32(data, offset) (((uint32_t)(data)[(offset)] << 24) | ((uint32_t)(data)[(offset) + 1] << 16) | ((uint32_t)(data)[(offset) + 2] << 8) | ((uint32_t)(data)[(offset) + 3]))
#define GET_LE32(data, offset) (((uint32_t)(data)[(offset)]) | ((uint32_t)(data)[(offset) + 1] << 8) | ((uint32_t)(data)[(offset) + 2] << 16) | ((uint32_t)(data)[(offset) + 3] << 24))
#define GET_BE64(b, i) (((uint64_t)(b)[(i)] << 56) | ((uint64_t)(b)[(i) + 1] << 48) | ((uint64_t)(b)[(i) + 2] << 40) | ((uint64_t)(b)[(i) + 3] << 32) | \
                        ((uint64_t)(b)[(i) + 4] << 24) | ((uint64_t)(b)[(i) + 5] << 16) | ((uint64_t)(b)[(i) + 6] << 8) | ((uint64_t)(b)[(i) + 7]))
#define GET_LE64(b, i) (((uint64_t)(b)[(i) + 7] << 56) | ((uint64_t)(b)[(i) + 6] << 48) | ((uint64_t)(b)[(i) + 5] << 40) | ((uint64_t)(b)[(i) + 4] << 32) | \
                        ((uint64_t)(b)[(i) + 3] << 24) | ((uint64_t)(b)[(i) + 2] << 16) | ((uint64_t)(b)[(i) + 1] << 8) | ((uint64_t)(b)[(i)]))
struct ctx { int pad; unsigned char buf[80]; const unsigned char *p; signed char sb[16]; };
static unsigned char G[96];
NOINL static uint32_t be(const unsigned char *p, int i) { return GET_BE32(p, i); }
NOINL static uint32_t le(const unsigned char *p, int i) { return GET_LE32(p, i); }
NOINL static uint64_t be8(const unsigned char *p, long i) { return GET_BE64(p, i); }
NOINL static uint64_t le8(const unsigned char *p, unsigned i) { return GET_LE64(p, i); }
NOINL static uint32_t be_c(const struct ctx *c, int i) { return GET_BE32(c->buf, 4 * i) + GET_LE32(c->p, i) + GET_BE32(G, 3 * i + 1); }
NOINL static void fill(uint32_t *W, const unsigned char *data) { int i; for (i = 0; i < 16; i++) W[i] = GET_BE32(data, 4 * i); }
NOINL static uint64_t wide(const unsigned char *p) { return ((uint64_t)p[0] << 24) | ((uint64_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (p[3]); }
NOINL static uint32_t plus(const unsigned char *p) { return ((uint32_t)p[3] << 24) + (p[2] << 16) + (p[1] << 8) + (p[0]); }
NOINL static uint32_t in_expr(const unsigned char *p, uint32_t x) { return x ^ GET_BE32(p, 1) ^ (GET_LE32(p, 2) >> 3) ; }
NOINL static uint32_t prec(const unsigned char *p, uint32_t x) { return x & ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | ((uint32_t)p[3]); }
NOINL static uint32_t prec2(const unsigned char *p, uint32_t x) { return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | ((uint32_t)p[3]) & x; }
NOINL static uint32_t prec3(const unsigned char *p, uint32_t x) { return x * ((uint32_t)p[0] << 24) + ((uint32_t)p[1] << 16) + ((uint32_t)p[2] << 8) + ((uint32_t)p[3]) * 3u; }
/* look-alikes that are not a plain load */
NOINL static uint32_t sgn(const struct ctx *c, int i) { return ((uint32_t)c->sb[i] << 24) | ((uint32_t)c->sb[i + 1] << 16) | ((uint32_t)c->sb[i + 2] << 8) | ((uint32_t)c->sb[i + 3]); }
NOINL static long nocast(const unsigned char *p) { return (p[0] << 24) | (p[1] << 16) | (p[2] << 8) | (p[3]); }
NOINL static uint32_t gap(const unsigned char *p) { return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | ((uint32_t)p[4]); }
NOINL static uint32_t dup(const unsigned char *p) { return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[1] << 8) | ((uint32_t)p[3]); }
NOINL static uint32_t mixed(const unsigned char *p) { return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3]); }
NOINL static uint32_t twob(const unsigned char *p, const unsigned char *q) { return ((uint32_t)p[0] << 24) | ((uint32_t)q[1] << 16) | ((uint32_t)p[2] << 8) | ((uint32_t)p[3]); }
NOINL static uint32_t idx2(const unsigned char *p, int i, int j) { return ((uint32_t)p[i] << 24) | ((uint32_t)p[j + 1] << 16) | ((uint32_t)p[i + 2] << 8) | ((uint32_t)p[i + 3]); }
NOINL static uint32_t side(const unsigned char **pp) { const unsigned char *p = *pp; uint32_t v = ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | ((uint32_t)p[3]); *pp = p + 4; return v; }
NOINL static uint32_t xor24(const unsigned char *p) { return ((uint32_t)p[0] << 16) ^ ((uint32_t)p[1] << 8) ^ ((uint32_t)p[2]) ^ ((uint32_t)p[3] << 24); }
NOINL static uint32_t wide16(const uint16_t *p) { return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | ((uint32_t)p[3]); }
NOINL static uint32_t shifted(const unsigned char *p) { return ((uint32_t)p[0] << 25) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | ((uint32_t)p[3]); }
NOINL static uint64_t five(const unsigned char *p) { return ((uint64_t)p[0] << 32) | ((uint32_t)p[1] << 24) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 8) | ((uint32_t)p[4]); }
NOINL static uint32_t mulidx(const unsigned char *p, int i) { return ((uint32_t)p[2 * i] << 24) | ((uint32_t)p[2 * i + 1] << 16) | ((uint32_t)p[2 * (i + 1)] << 8) | ((uint32_t)p[2 * i + 3]); }
int main(void) {
    static struct ctx c; uint32_t W[16]; unsigned i; const unsigned char *q; uint32_t x = 2463534242u;
    static uint16_t H[8] = {0x1234, 0xfedc, 0x00ff, 0x8001, 1, 2, 3, 4};
    for (i = 0; i < 96; i++) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; G[i] = (unsigned char)(x >> 11); }
    for (i = 0; i < 80; i++) c.buf[i] = (unsigned char)(G[i] * 7 + i); for (i = 0; i < 16; i++) c.sb[i] = (signed char)(G[i + 40] - 128);
    c.p = G + 8; G[20] = 0xff; G[21] = 0x80; G[22] = 0; G[23] = 0x7f; G[24] = 0xfe;
    for (i = 0; i < 80; i++) printf("%u %08x %08x %016llx %016llx\n", i, be(G, (int)i), le(G, (int)i), (unsigned long long)be8(G, i), (unsigned long long)le8(G, i));
    for (i = 0; i < 16; i++) printf("c %u %08x\n", i, be_c(&c, (int)i));
    fill(W, G + 3); for (i = 0; i < 16; i++) printf("W %08x\n", W[i]);
    for (i = 0; i < 60; i += 3) {
        const unsigned char *p = G + i;
        printf("m %u %016llx %08x %08x %08x %08x %08x\n", i, (unsigned long long)wide(p), plus(p), in_expr(p, i * 0x01010101u), prec(p, 0xff00ff00u), prec2(p, 0x0ff0u), prec3(p, i + 3));
        printf("n %u %08x %ld %08x %08x %08x %08x %08x %08x\n", i, sgn(&c, (int)(i % 12)), nocast(p), gap(p), dup(p), mixed(p), twob(p, G + 50), idx2(p, 1, 2), xor24(p));
        printf("o %u %08x %08x %016llx %08x\n", i, wide16(H + i % 4), shifted(p), (unsigned long long)five(p), mulidx(p, (int)(i % 5)));
    }
    q = G; x = side(&q); printf("side %08x %ld\n", x, (long)(q - G));
    return 0;
}
