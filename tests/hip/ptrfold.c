/* Address arithmetic in the value pass: `p->f = v` through a computed pointer, `*p++`, a base that
 * is another register plus a constant under an index, and constants on the left of commutative
 * operators. Output must equal gcc's. */
#include <stdio.h>
#include <string.h>
#define NOINL __attribute__((noinline))
struct T { long a; long b; int c; char d; };
struct C { struct T* t; long* top; unsigned* pc; };
NOINL void s1(struct C* c, long v) { c->t->b = v; c->t->c = (int)v + 1; c->t[1].a += v; }
NOINL unsigned s2(struct C* c) { unsigned i = *c->pc++; return i & 0x7f; }
NOINL long s3(struct C* c, long k) { return c->top[k + 2] + c->t[k].b; }
NOINL void s4(struct C* c, const struct T* src) { struct T* d = c->t + 1; d->a = src->a; d->d = src->d; c->top++; *c->top = d->a - 1; }
NOINL unsigned s5(const unsigned char* p, const unsigned char* e) { unsigned h = 0; while (p < e) { h = h * 31 + *p++; } return h; }
NOINL long s6(long* p, int n) { long s = 0; while (n-- > 0) { long* q = p; p += 2; s += q[0] * 3 - q[1] + (p - q); if (s & 1) p--; } return s + *p; }
NOINL unsigned s7(unsigned x, unsigned long y) { unsigned a = 0xFF00u & x; unsigned long b = 77 + y; unsigned c = 3u | (x >> 3); unsigned long d = 0x1234 ^ y; return a + (unsigned)b + c + (unsigned)(d * 5) + (unsigned)(17 * y); }
NOINL int s8(const signed char* p, int n) { int s = 0; for (int i = 0; i < n; i++) { unsigned char u = (unsigned char)p[i]; int k = u & 0x3f; s += (k << 2) + (int)(u >> 6) - p[i]; } return s; }
NOINL void s9(char* dst, const char* src) { while ((*dst++ = *src++) != 0) { } dst[-1] = '!'; *dst = 0; }
int main(void) {
    struct T ts[4]; long stack[16]; unsigned code[8]; struct C c = {ts, stack + 3, code};
    memset(ts, 0, sizeof ts); for (int i = 0; i < 16; i++) stack[i] = i * 11 - 40; for (int i = 0; i < 8; i++) code[i] = 0x1234567u * (unsigned)(i + 1);
    for (int i = 0; i < 4; i++) { ts[i].a = i; ts[i].b = 100 + i; ts[i].d = (char)('a' + i); }
    s1(&c, 9); unsigned u = s2(&c) + s2(&c) * 3;
    printf("%ld %d %ld %u %ld\n", ts[0].b, ts[0].c, ts[1].a, u, (long)(c.pc - code));
    printf("%ld %ld\n", s3(&c, 0), s3(&c, 2));
    s4(&c, &ts[3]); printf("%ld %c %ld %ld\n", ts[1].a, ts[1].d, (long)(c.top - stack), *c.top);
    unsigned char buf[40]; for (int i = 0; i < 40; i++) buf[i] = (unsigned char)(i * 7 + 200);
    printf("%u %u %ld\n", s5(buf, buf + 40), s5(buf + 5, buf + 5), s6(stack, 5));
    printf("%u %u %d %d\n", s7(0xABCDEF12u, 0x123456789ULL), s7(7, 0), s8((const signed char*)buf, 40), s8((const signed char*)buf, 1));
    char out[32]; s9(out, "hello"); printf("%s\n", out);
    return 0;
}
