// Constant expressions inside functions that look at the types of local variables and parameters, which have no value there.
#include <stdio.h>
#include <stddef.h>
#include <assert.h>
struct S { int a; char c[7]; }; typedef struct { long x, y; } T;
#define SAME(a, b) __builtin_types_compatible_p(__typeof__(a), __typeof__(b))
#define ASSERT_ARRAY(a) _Static_assert(!SAME(a, &(a)[0]), "array")
#define COUNT(a) (sizeof(a) / sizeof((a)[0]) + sizeof(struct { int z : 1 - 2 * !!SAME(a, &(a)[0]); }) * 0)
#define CHECK(c) ((void)sizeof(char[1 - 2 * !(c)]))
static int sa(int p, struct S *q, T t) { _Static_assert(sizeof p == 4, "l"); int l = p; _Static_assert(sizeof(l) == sizeof p && sizeof *q == 12, "m"); _Static_assert(_Alignof(t) == 8, "n"); _Static_assert(sizeof q->c == 7, "o");
    for (int i = 0; i < 2; i++) { short k = i; _Static_assert(sizeof k == 2 && SAME(k, short), "p"); _Static_assert(sizeof(k + 1) == 4, "q"); l += k; } static_assert(offsetof(struct S, c) == sizeof l, "r"); return l; }
static int al(char c) { double d = 1; _Alignas(sizeof d) char a[3] = { 1, 2, 3 }; _Alignas(double) char b = c; char e __attribute__((aligned(sizeof(d) * 4))) = 2; _Alignas(_Alignof(d)) char f = 1; return ((size_t)a % 8 + (size_t)&b % 8 + (size_t)&e % 32 + (size_t)&f % 8) * 1000 + a[2] + b + e + f; }
static int ch(int p, double d) { int r = __builtin_choose_expr(sizeof p == 4, p + 1, d); double e = __builtin_choose_expr(SAME(d, int), p, d); return r * 10 + (int)(e * 2) + __builtin_choose_expr(__builtin_constant_p(p), 1000, 0); }
static int ge(int p, char *s, struct S v) { return _Generic(p, int: 1, default: 2) + _Generic(s, char *: 10, default: 20) + _Generic(v.c[0], char: 100, default: 200) + _Generic(&v, struct S *: 1000, default: 0) + _Generic(sizeof p, unsigned long: 10000, default: 0); }
static int bf(int p) { short h = 2; struct { unsigned a : sizeof p; unsigned b : sizeof(h) * 4; int c : 8 * sizeof(h); } x = { 15, 255, p }; union { char c[sizeof(h) + 1]; int : 8 * sizeof p; } u; struct B { char b[sizeof p * 2]; struct { int i[sizeof h]; } n; } y; return x.a + x.b + x.c + (int)sizeof u + (int)sizeof y; }
static int en(int p) { long g; enum { A = sizeof p, B = sizeof g * 2, C = SAME(p, int) ? 7 : 9 }; int a[A], b[sizeof(a) / sizeof *a + B]; switch (p) { case sizeof p: return A + B + C; case sizeof(g) + 1: return 1; } return (int)(sizeof a + sizeof b); }
static int ma(int n) { int arr[5] = { 1, 2, 3, 4, 5 }, s = 0; ASSERT_ARRAY(arr); CHECK(sizeof(arr) == 20); for (size_t i = 0; i < COUNT(arr); i++) s += arr[i]; __typeof__(arr) c; CHECK(sizeof c == sizeof arr); static int st[sizeof(arr) / 4 + 1] = { [sizeof n] = 6 }; static char z[] = { [sizeof s] = 1 }; return s * 100 + st[4] * 10 + (int)sizeof st + (int)sizeof z; }
static int se(int p) { return ({ char q = p; _Static_assert(sizeof q == 1, "s"); struct { int m[sizeof q + 1]; } w; (int)sizeof w + q; }); }
static inline int inl(const unsigned short v) { _Static_assert(sizeof v == 2, "t"); struct { int f : sizeof v; } b = { 1 }; return b.f + v; }
static int vec(int x) { typedef __typeof__(x) X; X y = x; _Static_assert(SAME(y, int), "u"); typedef struct { char c[sizeof y]; } Y; Y k[2]; return (int)sizeof k + y; }
int main(void) { int p = 1; _Static_assert(sizeof p == 4, "l"); struct S s = { 1, "abc" }; T t = { 1, 2 };
    printf("%d %d %d %d\n", sa(3, &s, t), al(4), ch(5, 2.5), ge(1, s.c, s)); printf("%d %d %d %d\n", bf(3), en(4), en(5), ma(1)); printf("%d %d %d\n", se(65), inl(7), vec(9)); return p - 1; }
