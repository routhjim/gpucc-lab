// Registers for whole functions in the place of the frame-slot stage (GPUCC_VREG_EARLY=1, docs/vregs.md): values that are in memory in
// some blocks only, addresses kept in slots, slots that share a parameter's register, stores moved behind a read, vector code; and look-alikes.
#include <stdio.h>
#include <string.h>
typedef unsigned char u8; typedef unsigned int u32; typedef unsigned long long u64;
#define NI __attribute__((noinline))
// filled and read by a variable index, used by constant ones in the hot loop in between
NI u32 rounds(u32 *st, const u32 *d, int n) {
    u32 a[8], w[16]; int i;
    for (i = 0; i < 8; i++) a[i] = st[i];
    for (i = 0; i < 16; i++) w[i] = d[i] * 3u + (u32)i;
    for (i = 0; i < n; i++) { a[7] += (a[0] ^ a[1]) + w[i & 15]; a[3] += a[7]; a[0] = a[1] + 5u; a[1] = a[2] ^ a[7]; a[2] = a[3]; w[i & 15] += a[7] >> 3; }
    for (i = 0; i < 8; i++) st[i] += a[i];
    return st[0] ^ st[7];
}
// the same, but the loop may write any element: memory has to win
NI u32 rounds2(u32 *st, int n, int k) {
    u32 a[8]; int i;
    for (i = 0; i < 8; i++) a[i] = st[i];
    for (i = 0; i < n; i++) { a[7] += a[0]; a[(i + k) & 7] ^= 0x55u; a[0] += a[7] + a[1]; }
    return a[0] ^ a[7] ^ a[3];
}
// an address in the parameter of an inlined function; the same place holds a number later
struct bits { u64 c; u32 n; u8 *p, *e; };
static inline void bput(struct bits *b, u64 v, u32 k) { b->c |= (v & ((1ull << k) - 1)) << b->n; b->n += k; }
static inline void bflush(struct bits *b) { u32 k = b->n >> 3; memcpy(b->p, &b->c, 8); b->p += k; if (b->p > b->e) b->p = b->e; b->n &= 7; b->c >>= k * 8; }
NI int pack(u8 *out, int cap, const u32 *v, int n) {
    struct bits b = {0, 0, out, out + cap - 8}; int i;
    for (i = 0; i < n; i++) { bput(&b, v[i], 5 + (v[i] & 7)); if (i & 1) bflush(&b); }
    bflush(&b);
    return (int)(b.p - out) + (b.n != 0);
}
// two objects through one pointer variable: either may be meant
NI int pick(int c, int n) { int x = 3, y = 4, i; int *p; for (i = 0; i < n; i++) { p = ((i ^ c) & 1) ? &x : &y; *p += i; x += y & 3; } return x * 1000 + y; }
// parameters that are copied and changed while the old value is still read
NI long upto(const u8 *a, const u8 *b, const u8 *end) {
    const u8 *s = a;
    if (a + 4 < end) { if (*a != *b) return -1; a += 2; b += 2; }
    while (a < end && *a == *b) { a++; b++; }
    return (long)(a - s) * 16 + (a < end ? *a - *b : 0);
}
NI int narrow(int x, long y) { int z = x; long w = y; z += 1; w -= x; x = z * 2; return (int)(w ^ x) + z; }
NI long both(long x, int n) { long y = x; int i; for (i = 0; i < n; i++) { y += x; if (y & 4) x = y - 1; } return x * 7 + y; }
NI void copy3(u8 *out, const u8 *from, unsigned len) {
    while (len > 2) { *out++ = *from++; *out++ = *from++; *out++ = *from++; len -= 3; }
    if (len) { *out++ = *from++; if (len > 1) *out++ = *from++; }
}
// (reads of the old pointer behind the store of the new one, which then overlaps)
NI u32 back(u8 *p, int n) { u32 s = 0; while (n-- > 0) { u8 *q = p++; *p = (u8)(*q + 1); s = s * 31 + *q + p[0]; } return s; }
// a loop that becomes vector code next to ordinary values
NI u32 sums(const u32 *v, int n, u32 *min) { u32 s = 0, m = ~0u; int i, k = n * 3; for (i = 0; i < n; i++) s += v[i]; for (i = 0; i < n; i++) if (v[i] < m) m = v[i]; *min = m + (u32)k; return s ^ (u32)k; }
NI int jump(int n) { int t = 0, i, a[3] = {1, 2, 3}; for (i = 0; i < n; i++) switch ((i * 7) % 6) { case 0: t += a[0]; break; case 1: a[1] += t; break; case 2: a[i % 3]++; break; case 3: t ^= a[2]; break; case 5: t += a[1]; } return t * 10 + a[0] + a[1] + a[2]; }
int main(void) {
    u32 st[8], d[64]; u8 o[400], q[64]; int i; u32 m;
    for (i = 0; i < 8; i++) st[i] = (u32)i * 0x01234567u + 9u; for (i = 0; i < 64; i++) { d[i] = (u32)(i * 2654435761u) >> 7; q[i] = (u8)(i * 5); }
    printf("%u", rounds(st, d, 50)); for (i = 0; i < 8; i++) printf(" %u", st[i]); printf("\n%u %u\n", rounds2(st, 33, 2), rounds2(st, 0, 1));
    memset(o, 0, sizeof o); i = pack(o, 300, d, 64); printf("%d", i); for (i = 0; i < 24; i++) printf(" %02x", o[i]); printf("\n");
    printf("%d %d\n", pick(0, 9), pick(1, 12));
    printf("%ld %ld %ld\n", upto(q, q, q + 20), upto(q, q + 1, q + 20), upto(q, q, q + 3));
    printf("%d %d %ld %ld\n", narrow(-5, 1l << 40), narrow(7, -9), both(3, 20), both(-8, 0));
    memset(o, 0, 70); copy3(o, q, 64); copy3(o + 70, q, 5); printf("%d %d %d\n", memcmp(o, q, 64), o[74], o[75]);
    m = back(o, 40); printf("%u %u\n", m, o[40]); i = (int)sums(d, 61, &m); printf("%d %u %d %d\n", i, m, jump(40), jump(1));
    return 0;
}
