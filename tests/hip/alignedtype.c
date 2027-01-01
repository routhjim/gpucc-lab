// Types with an alignment of their own (typedef ... aligned): the size stays, and they work like the types they are made of.
#include <stdio.h>
#include <stddef.h>
#include <stdarg.h>
#include <stdatomic.h>
#define A(n) __attribute__((aligned(n)))
typedef long c64 A(4); typedef unsigned long cu64 A(4); typedef int i16a A(16); typedef char ch8 A(8); typedef double d4 A(4); typedef float f8 A(8); typedef short s1 A(1); typedef int *ip4 A(4); typedef c64 cc64; typedef c64 c2 A(2); typedef A(4) long pre; typedef long A(4) mid; typedef int arr4[4] A(16);
typedef volatile int v8 A(8); typedef _Atomic int at8 A(8); typedef enum { X, Y = 5 } en8 A(8); typedef long plain A(8); typedef int def __attribute__((aligned)); typedef int (*fp4)(int) A(4); typedef unsigned char bool2 A(2);
struct C { int a; c64 b; int c; }; struct D { char c; cu64 x[2]; d4 d; ip4 p; }; union U { c64 a; char b[9]; }; struct B { int a : 3; c64 b : 40; int c : 5; }; struct P { char c; c64 x; i16a y; } __attribute__((packed)); struct N { char c; struct C in; cc64 z; }; struct E { char a; c2 b; pre c; mid d; };
struct F { char c; arr4 m; char d; }; struct G { char c; v8 v; at8 a; en8 e; def f; };
enum eb { EB0, EB1, EB200 = 200 } __attribute__((mode(byte))); enum __attribute__((__mode__(HI))) eh { EH = -3, EH2 = 300 }; typedef enum { ED } ed __attribute__((mode(DI))); struct H { char c; enum eb b; enum eh h; enum { IN = 7 } __attribute__((__mode__(__QI__))) q; ed d; enum eb t[3]; };
static enum eb next(enum eb e) { return e + 1; }
#define S(t) printf(#t " %zu %zu\n", sizeof(t), _Alignof(t))
static c64 add(c64 a, cu64 b, i16a c, d4 d, ch8 e, f8 f) { return a + (long)b * c + (long)(d * 2) + e + (long)f; }
static d4 half(d4 x) { return x / 2; } static s1 neg(s1 x) { return -x; } static int inc(int x) { return x + 1; }
static long sum(int n, ...) { va_list ap; long s = 0; va_start(ap, n); while (n--) { s += va_arg(ap, c64); s += va_arg(ap, int); s += (long)va_arg(ap, d4); } va_end(ap); return s; }
static struct C make(c64 v) { struct C r = { 1, v, 3 }; return r; }
static c64 table[5] = { 1, -2, 3L << 33, 4 }; static d4 dt[3] = { 1.5, 2.5 }; static cu64 big = 1ul << 63; static struct C sc[2] = { { 1, 2, 3 }, { 4, 5, 6 } };
int main(void) {
    S(c64); S(i16a); S(ch8); S(d4); S(s1); S(cc64); S(c2); S(pre); S(mid); S(arr4); S(v8); S(at8); S(en8); S(plain); S(def); S(fp4); S(struct C); S(struct D); S(union U); S(struct B); S(struct P); S(struct N); S(struct E); S(struct F); S(struct G);
    printf("%zu %zu %zu %zu %zu %zu %zu\n", offsetof(struct C, c), offsetof(struct D, d), offsetof(struct D, p), offsetof(struct P, y), offsetof(struct N, z), offsetof(struct E, c), offsetof(struct F, d)); printf("%zu %zu\n", __alignof__(((struct C *)0)->b), __alignof__(((struct P *)0)->x));
    S(enum eb); S(enum eh); S(ed); S(struct H); { struct H w = { 1, EB200, EH, IN, ED, { EB1, EB200 } }; w.b = next(w.b); w.h += 100; printf("%d %d %d %d %zu\n", w.b, w.h, w.q, w.t[1], offsetof(struct H, t)); }
    typedef long loc4 A(4); struct L { int a; loc4 b; char c; loc4 d[2]; } l = { 1, 2, 3, { 4, 5 } }; printf("%zu %zu %zu %ld\n", sizeof(struct L), offsetof(struct L, b), offsetof(struct L, d), l.b + l.d[1]);
    c64 a = -5; cu64 b = 7; i16a c = 3; d4 d = 2.25; ch8 e = -1; f8 f = 1.5f; s1 g = 300; bool2 h = 250;
    printf("%ld %g %d\n", add(a, b, c, d, e, f), half(d), neg(g)); a += c; b <<= 3; c = a * 2 - b; d = d * c + a; e += 200; f /= 2; g *= 200; h += 10; a++; --b; printf("%ld %lu %d %g %d %g %d %d\n", a, b, c, d, e, f, g, h);
    printf("%d %d %d %ld\n", a < b, (a > 0) + (big > 1), c ? a : b, sizeof(a + c)); printf("%ld %ld\n", sum(2, a, 1, d, (c64)9, 2, 3.5), sum(1, 1L, 2, 2.5));
    struct C m = make(1L << 40), n = m; n.b += m.c; printf("%d %ld %d %ld\n", n.a, n.b, n.c, sc[1].b); long t = 0; for (int i = 0; i < 5; i++) { table[i] += i; t ^= table[i] * 3; } c64 *q = &table[1]; q += 2; printf("%ld %ld %ld %g %d\n", t, *q, q - table, dt[0] + dt[1], (int)((char *)(table + 1) - (char *)table));
    struct B x = { -2, -(3L << 37), 11 }; x.b += 5; x.c--; printf("%d %ld %d\n", x.a, (long)x.b, x.c); v8 vv = 4; vv += 2; at8 av = 3; atomic_fetch_add(&av, 4); fp4 fn = inc; ip4 ptr = (int *)&c; *ptr = 77; arr4 ar = { 1, 2, 3, 4 }; en8 en = Y; printf("%d %d %d %d %d %d\n", vv, atomic_load(&av), fn(1), c, ar[3], en);
    switch (a) { case -1: puts("minus one"); break; default: printf("%ld\n", a); } return (int)(a & 0) + !&l; }
