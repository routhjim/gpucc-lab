// Rotates written as two shifts of the same operand (code generator: c1_try_rotate) and frame arrays
// indexed by a variable (opt2: o2c_addr_chunk). Output is compared with gcc's. The cases that must
// NOT become a rotate are here too: signed operands, counts that do not add up, operands with side
// effects, different operands, surrounding operators that group differently.
#include <stdio.h>
#include <stdint.h>

#define SHR(x, n) (((x) & 0xFFFFFFFF) >> (n))
#define ROTR(x, n) (SHR(x, n) | ((x) << (32 - (n))))
#define ROTL64(x, n) (((x) << (n)) | ((x) >> (64 - (n))))
#define S0(x) (ROTR(x, 7) ^ ROTR(x, 18) ^ SHR(x, 3))
#define S1(x) (ROTR(x, 17) ^ ROTR(x, 19) ^ SHR(x, 10))
struct C { uint32_t h[8]; uint64_t q[4]; int si; unsigned char b[4]; };
static uint32_t G[16];
__attribute__((noinline)) static uint32_t sched(const unsigned char *d) {
    uint32_t W[64], acc = 0; unsigned i;
    for (i = 0; i < 16; i++) W[i] = d[i] * 0x01000193u + i;
    for (i = 16; i < 64; i++) { W[i] = S1(W[i - 2]) + W[i - 7] + S0(W[i - 15]) + W[i - 16]; acc ^= ROTR(W[i], 5) + ROTR(W[(i) - 3], 27); }
    return acc;
}
__attribute__((noinline)) static uint64_t mem(struct C *c, const uint32_t *p, unsigned i, long j) {
    uint64_t r = 0;
    r += ROTR(c->h[2], 11) ^ ROTR(c->h[i], 6) ^ ROTR(p[i + 1], 25) ^ ROTR(*p, 2) ^ ROTR(G[i & 15], 13) ^ ROTR(G[3], 22);
    r += ROTL64(c->q[1], 13) ^ ROTL64(c->q[j], 32) ^ ROTL64(c->q[j - 1], 63) ^ ROTL64(r, 1);
    r += ((c->h[1] << 3) | (c->h[1] >> 29)) + ((c->h[3] >> 31) ^ (c->h[3] << 1)) + ((p[2] << 16) + (p[2] >> 16));
    return r;
}
__attribute__((noinline)) static uint64_t not_rot(struct C *c, uint32_t *p, int s, unsigned u) {
    uint64_t r = 0; unsigned k = 0;
    r += (c->si >> 5) | (c->si << 27);                       /* signed: arithmetic shift */
    r = r * 3 + ((s >> 3) | (s << 29));
    r = r * 3 + ((u >> 3) | (u << 28));                      /* counts do not add up to 32 */
    r = r * 3 + ((u >> 4) | (c->h[0] << 28));                /* different operands */
    r = r * 3 + ((p[k++] >> 7) | (p[k++] << 25));            /* side effects (the order is unspecified: same element is fine) */
    r = r * 3 + ((c->b[1] >> 3) | (c->b[1] << 5));           /* promoted to int, counts 8 */
    r = r * 3 + ((c->b[2] >> 3) | (c->b[2] << 29));          /* promoted to int: not an unsigned rotate */
    r = r * 3 + (u & (u >> 9) | (u << 23));                  /* & binds tighter: (u & (u >> 9)) | (u << 23) */
    r = r * 3 + ((u >> 9) | (u << 23) & 0xff00u);            /* (u >> 9) | ((u << 23) & 0xff00) */
    r = r * 3 + (u - (u >> 9) + (u << 23));                  /* (u - (u >> 9)) + (u << 23) */
    r = r * 3 + ((u >> 9) + (u << 23) * 3u);
    r = r * 3 + (((uint64_t)u >> 9) | ((uint64_t)u << 55)); /* casts */
    r = r * 3 + ((c->q[0] >> 9) | (c->q[0] << 23));          /* 64-bit operand, counts add up to 32 */
    r = r * 3 + (((c->q[0] & 0xFFFFFFFF) >> 9) | (c->q[0] << 55));   /* masked 64-bit operand */
    r = r * 3 + ((u >> 32 - 9) | (u << 9)) + ((u >> 0) | (u << 0));
    r = r * 3 + (unsigned char)((u >> 3) | (u << 29));
    r = r * 3 + ~((u >> 3) | (u << 29)) + -((u << 30) | (u >> 2)) + !((u >> 1) | (u << 31));
    return r + k;
}
__attribute__((noinline)) static long frame_arr(int n, unsigned k) {
    int a[12]; long b[6]; short s[10]; double d[4]; long r = 0;
    for (int i = 0; i < 12; i++) a[i] = i * n;
    for (int i = 0; i < 6; i++) b[i] = (long)a[i * 2] << 20;
    for (int i = 0; i < 10; i++) s[i] = (short)(a[i + 1] - a[i]);
    for (int i = 0; i < 4; i++) d[i] = a[i + 4] * 0.5;
    for (int i = 1; i < 11; i++) { a[i] += a[i - 1] ^ s[i - 1]; r += b[i % 6] + a[(i + k) % 12]; if (i & 1) b[i % 6] -= r; else s[i % 10] += (short)r; }
    r += (long)(d[k & 3] + d[(k + 1) & 3] * 3);
    int *p = &a[k % 12]; *p += 7; r += a[k % 12] + a[(k + 1) % 12];
    return r + b[k % 6] + s[k % 10];
}
/* narrow stores: the cast before the store is dropped only when nothing else reads the value */
__attribute__((noinline)) static long narrow(unsigned short *h, unsigned char *b, int *w, unsigned v, long n) {
    long r = 0;
    for (long i = 0; i < n; i++) {
        h[i] = (unsigned short)(v + i);
        b[i] = (unsigned char)(h[i] >> 3);
        unsigned short t = (h[i] = (unsigned short)(v * 3u + i)); r += t;
        signed char c = (signed char)(b[i] = (unsigned char)(v + 200 + i)); r += c;
        w[i] = (int)(v - i); r += (w[i] = (short)(r + v));
        h[n - 1 - i] ^= (unsigned short)r; b[n - 1 - i] += (unsigned char)(r >> 4);
    }
    return r;
}
int main(void) {
    unsigned char d[16]; for (int i = 0; i < 16; i++) d[i] = (unsigned char)(i * 17 + 3);
    struct C c; for (int i = 0; i < 8; i++) c.h[i] = 0x9e3779b9u * (unsigned)(i + 1); for (int i = 0; i < 4; i++) c.q[i] = 0x9e3779b97f4a7c15ull * (unsigned)(i + 3);
    c.si = -123456789; c.b[0] = 1; c.b[1] = 0xC5; c.b[2] = 0x93; c.b[3] = 4;
    for (int i = 0; i < 16; i++) G[i] = 0x85ebca6bu * (unsigned)(i + 7);
    uint32_t p[4] = {0xdeadbeefu, 0x01234567u, 0x89abcdefu, 0xfedcba98u};
    printf("sched %08x\n", sched(d));
    printf("mem %llx %llx\n", (unsigned long long)mem(&c, p, 1u, 2), (unsigned long long)mem(&c, p + 1, 2u, 1));
    printf("not %llx %llx\n", (unsigned long long)not_rot(&c, p, -98765, 0x80000001u), (unsigned long long)not_rot(&c, p, 12345, 0x7ffffffeu));
    printf("frame %ld %ld %ld\n", frame_arr(3, 0u), frame_arr(-5, 7u), frame_arr(11, 23u));
    unsigned short hh[9]; unsigned char bb[9]; int ww[9];
    long nr = narrow(hh, bb, ww, 0xfff0u, 9), ns = 0;
    for (int i = 0; i < 9; i++) ns = ns * 131 + hh[i] + bb[i] * 7 + ww[i];
    printf("narrow %ld %ld\n", nr, ns);
    return 0;
}
