/* Byte and word locals as frame slots (opt2 pass bit 19): char / short scalars read with zero and
 * sign extension, across calls and branches, next to small fields that must stay in memory.
 * Output must equal gcc's. */
#include <stdio.h>
#include <string.h>
#define NOINL __attribute__((noinline))
NOINL int g(int x) { return x * 7 - 3; }
NOINL int bytes(unsigned n, int s) {
    unsigned char nb = (unsigned char)n, mb = (unsigned char)(n >> 8);
    signed char sc = (signed char)(n >> 16);
    short sh = (short)(n >> 4);
    unsigned short us = (unsigned short)(n * 3u);
    int r = 0;
    if (nb > 1) r += g(s) + mb; else r += (nb == 0) ? 3 : mb;
    for (int i = 0; i < 5; i++) { nb = (unsigned char)(nb * 3 + sc); sc = (signed char)(sc - i); sh = (short)(sh + us + nb); us ^= (unsigned short)(sh << 3); }
    r += nb + sc * 2 + sh * 3 + us;
    if (s & 1) { mb += 200; r += g(mb) + (mb > 100); }
    return r + mb;
}
struct Small { unsigned char a, b; short c; int d; };
NOINL int fields(const unsigned char* p, int n) {
    struct Small s; unsigned char first, last; short sum = 0;
    s.a = p[0]; s.b = p[1]; s.c = (short)(p[2] | (p[3] << 8)); s.d = n;
    first = p[0]; last = p[n - 1];
    for (int i = 0; i < n; i++) { sum = (short)(sum + (signed char)p[i]); s.b ^= p[i]; if (p[i] == last) first++; }
    unsigned char copy[4]; memcpy(copy, &s, 4);
    return s.a + s.b * 3 + s.c + s.d + first * 5 + last + sum + copy[1] + copy[3];
}
/* a byte slot whose 4-byte cell is also read as a whole, and a word read of a byte store */
NOINL unsigned pun(unsigned v) {
    union { unsigned u; unsigned char c[4]; unsigned short h[2]; } x; x.u = v;
    unsigned char lo = x.c[0]; x.c[0] = (unsigned char)(lo + 1); x.h[1] ^= 0x5555;
    unsigned w = v * 2654435761u; unsigned char wb = (unsigned char)w; unsigned short wh = (unsigned short)(w >> 3);
    return x.u ^ (unsigned)(wb << 8) ^ wh ^ (unsigned)((signed char)wb) ^ lo;
}
NOINL long bits(unsigned long acc, const unsigned char* tab, unsigned idx) {
    unsigned char nb = tab[idx & 15], ob = tab[(idx >> 4) & 15]; unsigned short base = (unsigned short)(tab[(idx >> 8) & 15] * 257u);
    unsigned char total = (unsigned char)(nb + ob);
    long r = (long)(acc >> (total & 31));
    if (ob > 1) r += g(nb) + base; else if (ob == 0) r -= base; else r ^= nb;
    return r + total;
}
int main(void) {
    unsigned char buf[64]; for (int i = 0; i < 64; i++) buf[i] = (unsigned char)(i * 37 + 11);
    for (unsigned n = 0; n < 0xFFFFFFF0u - 0x13579BDFu; n += 0x13579BDFu) printf("%d %d %u\n", bytes(n, (int)(n >> 7)), bytes(n ^ 0xFF, 2), pun(n));
    printf("%d %d %d\n", fields(buf, 64), fields(buf + 7, 9), fields(buf + 30, 4));
    long t = 0; for (unsigned i = 0; i < 5000; i += 7) t += bits(0x123456789abcdefUL + i, buf, i);
    printf("%ld\n", t);
    return 0;
}
