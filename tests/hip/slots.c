// Frame-slot stage of the dataflow optimizer: values that must stay in memory although their slot
// is shared with plain scalars, and scalars that move to registers around calls.
// Output is compared with gcc's.
#include <stdio.h>
#include <string.h>
#include <stdint.h>

__attribute__((noinline)) static int set_int(int *p, int v) { *p = v; return v & 1; }
__attribute__((noinline)) static long id(long x) { return x; }
__attribute__((noinline)) static void bump(long *p) { *p += 7; }
__attribute__((noinline)) static long rd(const long *p) { return *p; }
static long *g_keep;
__attribute__((noinline)) static void poke(void) { if (g_keep) *g_keep += 100; }

// out-parameter with a fast path: one arm writes the slot directly, the other through a pointer
__attribute__((noinline)) static long outparam(long a, int slow) {
    long r = 0;
    for (int i = 0; i < 4; i++) {
        { long ib; if (!slow) ib = a + i; else if (set_int((int *)&ib, (int)a + i)) ib |= 1L << 40; else ib &= 0xffffffffL; r += ib; }
        { long t = id(a) * 3; long u = id(i) + t; r ^= u << 3; }      // reuses the slot of ib as a scalar
    }
    return r;
}
// address escapes into a global; later direct writes must be seen through the pointer
__attribute__((noinline)) static long escape(long a) {
    long x = a; long y = a * 2;
    g_keep = &x;
    x = 5; poke(); y += x;     // x is 105 here
    x = 9; poke(); y += x;     // 109
    g_keep = 0;
    return y;
}
// the same slot: scalar, then address-taken, then scalar again, in a loop
__attribute__((noinline)) static long reuse(long n) {
    long s = 0;
    for (long i = 0; i < n; i++) {
        if (i & 1) { long a = id(i); long b = id(a + 1); s += a * b; }
        else       { long c = i; bump(&c); s += rd(&c); }
        { long d = id(s) ^ i; s = d + id(3); }
    }
    return s;
}
// partial writes and reads
union pun { long l; int i; unsigned char b[8]; double d; };
__attribute__((noinline)) static long puns(long a) {
    union pun u; u.l = a; u.i = 0x1234;
    long r = u.l;
    u.b[3] = 0x7f; r += u.l;
    u.d = 1.5; r ^= u.l;
    long w = a; *(int *)&w = 7; r += w;
    int z = (int)a; r += *(unsigned char *)&z + *(short *)&z;
    return r;
}
struct pair { int a, b; };
__attribute__((noinline)) static long structs(int a) {
    struct pair p; p.a = a; p.b = a * 3;
    struct pair q = p; q.a += id(1);
    long r = 0; memcpy(&r, &q, sizeof q);
    return r + p.a + p.b;
}
// many values live across calls
__attribute__((noinline)) static long many(long a, long b, long c, long d, long e, long f) {
    long v1 = id(a) + 1, v2 = id(b) + 2, v3 = id(c) + 3, v4 = id(d) + 4, v5 = id(e) + 5, v6 = id(f) + 6;
    long v7 = id(v1 ^ v2), v8 = id(v3 ^ v4), v9 = id(v5 ^ v6), v10 = id(v7 + v8 + v9);
    return v1 + 2 * v2 + 3 * v3 + 4 * v4 + 5 * v5 + 6 * v6 + 7 * v7 + 8 * v8 + 9 * v9 + 10 * v10 + id(a + b + c + d + e + f);
}
__attribute__((noinline)) static long fib(long n) { long a, b; if (n < 2) return n; a = fib(n - 1); b = fib(n - 2); return a + b; }
// a backward goto that keeps a later-declared local (and a pointer to it) alive across a nested block
__attribute__((noinline)) static long back(long a) {
    long *gp = 0; long r = 0; int round = 0;
top:
    { long t = id(a) + round; r += t; }
    long y;
    y = 3 + round;
    if (gp) { *gp += 40; r += y; return r; }
    gp = &y; round++;
    goto top;
}
// 32-bit and 64-bit use of one slot in different scopes; narrow accesses of a scalar
__attribute__((noinline)) static long widths(long a) {
    long r = 0;
    for (int k = 0; k < 3; k++) {
        { int i = (int)a + k; i = (int)id(i) * 3; r += i; }
        { long l = a << 33; l += id(k); r ^= l; }
        { unsigned u = (unsigned)a * 2654435761u; u = (unsigned)id(u) >> 3; r += u; }
        { char ch = (char)(a + k); ch += (char)id(1); r += ch; short sh = (short)(a * 5); sh -= (short)id(2); r += sh; }
        { float f = (float)a; f = f * 0.5f + (float)id(k); double d = f; d += (double)id(3); r += (long)d; }
    }
    return r;
}
// loop counters and accumulators without calls
__attribute__((noinline)) static long leaf(const int *v, int n) {
    long s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
    for (int i = 0; i < n; i++) {
        int x = v[i];
        s0 += x; s1 ^= (long)x << (i & 7); s2 += s0 & 0xff; s3 = s3 * 31 + x; s4 += s3 >> 5; s5 -= s1 & s2; s6 += (x & 1) ? s4 : s5; s7 ^= s6 + i;
    }
    return s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7;
}
// calls at every stack depth: the callee needs a 16-byte aligned stack (printf with doubles does)
__attribute__((noinline)) static double fmt(char *buf, double a, double b) { return (double)sprintf(buf, "%.3f %.3f", a, b); }
__attribute__((noinline)) static long nine(long a, long b, long c, long d, long e, long f, long g, long h, long i) {
    char buf[64]; return a + b + c + d + e + f + g + h + i + (long)fmt(buf, (double)g, (double)i);
}
__attribute__((noinline)) static long depths(long a, int n) {
    char buf[64];
    long r = (long)fmt(buf, 1.5, 2.5) + a * ((long)fmt(buf, 3.25, a) + a * ((long)fmt(buf, a, 4.75) + (a ^ id((long)fmt(buf, 0.5, 0.25)))));
    r += nine(1, 2, 3, 4, 5, 6, 7, 8, a) * (id(2) + nine(a, 1, 1, 1, 1, 1, 1, 1, id(r & 7)));
    double x = 0.5 + fmt(buf, 1.0, 2.0) * (0.25 + fmt(buf, 3.0, 4.0));
    return r + n + (long)(x * 8) + buf[0];
}
__attribute__((noinline)) static long vlas(long a, int n) {
    char buf[64]; long vla[n + 1];
    for (int i = 0; i <= n; i++) vla[i] = id(i) * a + (long)fmt(buf, (double)i, 0.5);
    return vla[n] + vla[n / 2] * (1 + (long)fmt(buf, (double)a, 1.0 + fmt(buf, 2.0, 3.0)));
}
static int sw(int op, long *acc) {
    switch (op) {
        case 0: { long t = id(*acc) + 1; *acc = t * 2; break; }
        case 1: { long t; bump(&t); t = 4; bump(&t); *acc += t; break; }
        case 2: { int i = (int)*acc; if (set_int(&i, i + 3)) *acc += i; else *acc -= i; break; }
        case 3: { long a = *acc, b = id(a), c = id(b + 1); if (c & 1) goto odd; *acc = a + b + c; break; }
        odd:
        default: { long q = id(op); *acc ^= q << 4; break; }
    }
    return op + 1;
}
int main(void) {
    int v[64]; for (int i = 0; i < 64; i++) v[i] = (i * 2654435761u) >> 20;
    printf("outparam %ld %ld\n", outparam(1000, 0), outparam(1001, 1));
    printf("escape %ld\n", escape(11));
    printf("reuse %ld\n", reuse(9));
    printf("puns %ld\n", puns(0x1122334455667788L));
    printf("structs %ld\n", structs(41));
    printf("many %ld\n", many(1, 2, 3, 4, 5, 6));
    printf("fib %ld\n", fib(20));
    printf("back %ld\n", back(5));
    printf("widths %ld\n", widths(123456789));
    printf("leaf %ld\n", leaf(v, 64));
    printf("depths %ld %ld\n", depths(3, 5), depths(-2, 0));
    printf("vlas %ld %ld\n", vlas(3, 5), vlas(-2, 0));
    long acc = 17; for (int op = 0, k = 0; k < 40; k++) op = sw(op % 5, &acc);
    printf("sw %ld\n", acc);
    return 0;
}
