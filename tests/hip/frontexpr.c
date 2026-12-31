// Forms found by tests/hip/fuzz_front.py and the LLVM test-suite that were compiled wrongly, one group per cause.
#include <stdio.h>
#include <string.h>
#include <alloca.h>
#include <wchar.h>
typedef unsigned long u64; typedef unsigned u32; typedef unsigned char u8; typedef signed char s8;
#define NI __attribute__((noinline))
static void p(const char* n, long v) { printf("%s %ld\n", n, v); }
#define T(x) p(#x, (long)(x))
#define TY(x) _Generic((x), int: 1, unsigned: 2, long: 3, unsigned long: 4, double: 5, float: 6, char*: 7, void*: 8, default: 9)
// alloca and arrays of variable length while the expression around them has values on the stack
struct A { char* q; int n; char* r[3]; };
NI static int fill(char* b, int n, int v) { memset(b, v, n); return b[0] + b[n - 1]; }
NI static int al1(char** v, int n) { int s = 0; for (int i = 0; i < 4; i++) v[i] = alloca(n + i); for (int i = 0; i < 4; i++) s += fill(v[i], n + i, i + 1); for (int i = 0; i < 4; i++) s = s * 3 + v[i][0]; return s; }
NI static int al2(struct A* a, int k, int n) { a[k].q = __builtin_alloca(n); a[k].r[k % 3] = a->r[2] = alloca(n * 2); fill(a[k].q, n, 5); fill(a[k].r[k % 3], n * 2, 6); return a[k].q[n - 1] * 10 + a[0].r[2][0] + (((u64)a[k].q | (u64)a->r[2]) & 15); }
NI static long al3(int n, long x) { char** t = alloca(sizeof(char*) * 3); int i = 0; t[i++] = (char*)(x * n + (long)strlen(memset(memset(alloca(n + 1), 0, n + 1), 'a', n))); *(t + (i++)) = (char*)(x - (long)strlen(memset(memset(alloca(9), 0, 9), 'b', n & 7))); t[n & 1 ? 2 : i] = alloca(32); fill(t[2], 32, 9); return (long)t[0] * 7 + (long)t[1] + t[2][31]; }
NI static int al4(int n) { int s = 1; for (int i = 1; i < n; i++) { int v[i]; char w[i * 3]; v[i - 1] = i; w[i * 3 - 1] = (char)i; s = s * 3 + v[i - 1] + w[i * 3 - 1] + ({ int z[i]; z[0] = s; z[0] & 7; }); } return s; }
static inline int inl(int n) { char* b = alloca(n); return fill(b, n, n) + n; }
NI static int al5(int* a, int n) { a[n] = inl(n + 1) * 2 + (a[0] = inl(n + 2)); return a[n] + a[0] * 5; }
// character constants
NI static void chars(void) {
    T('\377'); T('\200'); T('\x80'); T('\x7f'); T('a'); T('ab'); T('abcd'); T('\377\1'); T('\1\377'); T('\377' == (char)0xFF); T('\377' < 0); T((u8)'\377'); T(L'\377'); T(L'a'); T(L'\x263a'); T(sizeof 'a');
    static const int tab['\x05'] = { ['\2'] = '\376' }; T(tab[2]); switch (-1) { case '\377': T(1); break; default: T(2); } enum { EC = '\xf0' }; T(EC); char c = '\xe9'; T(c == '\xe9'); static signed char sc = '\x90'; T(sc);
}
// the type of `?:` is the common type of both arms, whichever a constant condition selects
NI static void cond(int x, u32 u, long l, double d) {
    T((1 ? -1 : 0u) / 2); T((0 ? 0u : -1) / 2); T((1 ? -1 : 0u) > 0); T((1 ? -1 : 0ul) > 0); T((1 ? -2 : 0u) >> 1); T((1 ? x : u) < 1); T((1 ? x : u) / 3); T((0 ? l : x) >> 33); T((1 ? 7 : 0.5) / 2 * 10); T((1 ? x : d) / 2 * 10); T((long)(1 ? x : u)); T((long)(1 ? (s8)-1 : (u8)1)); T((1 ? (u8)200 : (s8)1) + 100);
    T(TY(1 ? 1 : 0u)); T(TY(1 ? 1 : 0L)); T(TY(0 ? 1.0 : 1)); T(TY(1 ? 'a' : (s8)1)); T(sizeof(1 ? 1 : 2L)); T((1 ? (1 ? -1 : 0u) : 0L) / 2); T((-1 ?: 0u) / 2); T((sizeof(int) == 4 ? -5 : 1u) % 7); T(1 ? x > 0 : u); T(-(1 ? 1 : 0u) / 2);
    static const long g = (1 ? -1 : 0u); static const u64 h = (1 ? -1 : 0u) / 2; T(g); T(h); T((long)(1 ? -7 : (1 ? 1 : (u) | 1, 1))); T((long)(1 ? -7 : (1, u))); T(TY((u, x))); T(sizeof(x, 1L)); T(sizeof(1 ? x : (u, 1.0)));
}
// a bit-field takes part in an expression as an int when it fits; `||` and `&&` of a known value are 0 or 1
struct BF { u32 a : 3; int b : 7; u32 c : 13; u8 d : 5; u64 e : 20; long f : 20; u32 g : 32; };
NI static void bits(struct BF* q, int x) {
    struct BF v = *q; T((long)(v.c ^ v.b)); T(v.a - 5 < 0); T(q->a - 5 < 0); T((long)(v.a - 7)); T((long)-v.c); T((long)~v.a); T((long)+v.e - 3000000); T(v.e - 3000000 < 0); T((long)(v.g - 5)); T(v.g > -1); T((v.a - 6) / 2); T(v.c * v.b); T((long)(v.c << 5)); T((long)(x ? v.a : v.b)); T((x ? v.a : v.c) - 7000 < 0); T((1 ? v.a : 9) - 8 < 0); T(v.f + v.a); T((v.a, v.a) >= 0);
    v.a /= -1; T(v.a); v.a = 6; v.a %= -4; T(v.a); v.b >>= 1; T(v.b); v.b += v.a; T(v.b); T(v.c++); T(++v.a); T(--v.b); T(v.d -= 9); T((v.c = 8195)); T(v.a = v.b); (v.d) = 4; T(v.d); T((v.d | v.a) == ~3);
}
NI static void logic(int x) { const s8 k = 5; const int z = 0; u32 b = 7; T(11 - ((k) || 1)); T(((k) || x) + 1); b += (k) || x; T(b); T(11 - ((z) && x)); T(((z) || 7) * 3); T(((k) && 9) * 3); T((x > 100) + ((k) || x)); T(x + ((k) && x) * 2); T((x, k) || x); T(!(k) + ((z) && 1)); T(((x) && 0) + ((x) || 4)); }
// the type of an expression that is not evaluated, and constant conditions with operands of different types
NI static void types(int x, u32 u, long l, char c, char* s) {
    T(TY(1 + 2L)); T(TY(c + c)); T(TY(x + u)); T(TY(c << 3L)); T(TY(l >> 1)); T(TY(x < l)); T(TY(x < l | 1L)); T(TY(u && l)); T(TY(s + 1)); T(TY(1 + s)); T(TY(s - s)); T(TY(-c)); T(TY(~u)); T(TY(!l)); T(TY(x * 2.0f)); T(TY((char)x + l)); T(TY((long)-x)); T(TY((c) + 1u)); T(TY(sizeof(x) * x)); T(TY(x = l)); T(TY(*s)); T(TY(*s + 0)); T(TY(s[1] - 1L)); T(TY(x ? u : l)); T(TY(x & u ^ 1)); T(TY(1 | 2 | 3u)); T(TY(0x80000000)); T(TY(2147483648)); T(TY(0xffffffffff)); T(TY(017777777777777777777777)); T(TY(0x7fffffff)); T((1 ? x : 0x80000000) > 1); T((0 ? 0x80000000 : x) < 1); T((1 ? x : 2147483648) < 1);
    __typeof__(1 + 2L) a = 1L << 40; T(a); __typeof__(c + c) b = 100000; T(b); __typeof__(u > 1 ? 1L : 2) d = 1L << 41; T(d); __typeof__(x + 1.5) e = 2.5; T(e * 2);
    if ((0 | (-255L) <= (1u)) ? 1 : 0) T(1); else T(2); if (-1 < 1u) T(3); else T(4); if (-1L < 1u) T(5); else T(6); if ((~0u >> 1) == 0x7fffffff) T(7); else T(8); if (0u - 1 > 0) T(9); if (-1 / 2u > 5) T(10); if ((1 << 31) < 0) T(11); if (0xffffffff + 1 == 0) T(12); if (4294967295 + 1 == 0) T(13); if (~0ul >> 63 == 1) T(14); if ((2147483647 + 1u) / 2 == 1073741824) T(15);
    switch (-1 / 2u > 5) { case 1: T(16); break; default: T(17); } T(((0) ? (l) || 1 >> 22 : (-185)) / ((1 ? -1 : 0u) & 63)); const int k = -3; const u32 m = 2; if (k / m > 5) T(18); if (k < 0 && k + m > 0) T(19); if (k * 1L < m) T(20);
}
static u64 id(u64 x) { return x; } static long idl(long x) { return x * 2; }
NI static void args(void) { T(id(1 ? -1 : 0u)); T(id(0 ? 0u : -1)); T(idl(1 ? -7 : 1u)); T(id(5 ?: 3)); T(idl(-5 ?: 3u)); T((1 ? 1 | (-1) : 1 ? 1 : (sizeof(struct A)) % 1) % 2); T((0 ? (sizeof(struct A)) : (8u)) * (-1)); T(TY((sizeof(int)))); T(TY(((char)1))); T(TY((1L))); long z = 1 ? -1 : 0u; T(z); if ((1 ? -1 : 0u) > 5) T(1); switch (1 ? -1 : 0u) { case 4294967295: T(2); break; default: T(3); } }
// a long constant expression as a condition whose dead arm holds a label (so that it is compiled as well), and its value again
NI static long memo(int x) {
    long r = 0; if (!(((((-2)) * (255UL))) << 48)) { L1:; return 1; } if ((((((((1UL)) << 40)) + (0UL)) * (1UL)) >> 38) == 4) r += 2; else { L2:; r += 100; }
    if ((((((3L)) * (1L)) << 33) + ((0L) * (5L))) > 0x7fffffffL) r += 4; else { L3:; r += 200; } while ((((((1UL)) << 35) + ((0UL) * (7UL))) >> 34) == 0) { L4:; r += 1000; break; } if (x > 90) goto L2; if (x > 80) goto L3; if (x > 70) goto L4; if (x > 60) goto L1; return r + ((((((5UL)) << 40) + ((0UL) * (7UL)))) >> 40);
}
int main(int argc, char** argv) { args(); T(memo(1)); T(memo(argc));
    types(-4, 7, 9, 'x', "hello");
    struct BF q = { 3, -5, 8000, 30, 1000000, -500000, 3 }; bits(&q, argc); logic(argc); logic(0);
    char* v[4]; struct A a[5]; int ia[40]; memset(a, 0, sizeof a);
    for (int n = 1; n < 40; n += 6) { p("al1", al1(v, n)); p("al2", al2(a, n % 5, n)); p("al3", al3(n, 1000 + n)); p("al4", al4(n % 11)); p("al5", al5(ia, n)); }
    chars(); cond(-6 + argc, 5, -7, 2.5); return 0;
}
