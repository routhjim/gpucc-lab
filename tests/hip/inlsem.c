// What a function means must not change when it is copied into its caller (docs/inlining.md): the frame, state and address
// that are its own, attributes on any of its declarations, builtins that ask about it.
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <stdarg.h>
#include <setjmp.h>
#include <alloca.h>
typedef unsigned long u64; typedef unsigned u32;
static void p(const char* n, long v) { printf("%s %ld\n", n, v); }
#define T(x) p(#x, (long)(x))
volatile int vx; int calls;
// attributes on an earlier declaration only, on a later one, before the type, in one of several; and return addresses
void* ra0(int) __attribute__((__noinline__)); void* ra0(int i) { calls++; return __builtin_return_address(0); }
void* ra1(int) __attribute__((__noinline__, __noclone__)); void* ra1(int i) { vx = 0; return (char*)ra0(i) + vx++; }
static __attribute__((noinline)) void* ra2(int); static void* ra2(int i) { void* r = ra0(i); vx = 0; return r; }
extern void* ra3(int); __attribute__((noipa)) extern void* ra3(int); extern void* ra3(int); void* ra3(int i) { void* r = ra0(i); vx = 0; return r; }
// frames: alloca and arrays of variable length in helpers and in loops
static int al(int n) { char* b = alloca(n); memset(b, n, n); return b[n - 1]; }
static int vl(int n) { char b[n]; b[0] = 3; b[n - 1] = (char)n; b[0]++; return b[n - 1] + b[0]; }
static long deep(int n) { long s = 0; for (int i = 0; i < n; i++) { int v[i % 500 + 1]; v[i % 500] = i; v[0]++; if (i % 7 == 0) continue; s += v[i % 500]; if (i % 11 == 0) { char w[(i & 255) + 1]; w[i & 255] = 1; s += w[i & 255]; } s += vl((i & 127) + 1); } return s; }
static long nest(int n) { long s = 0; for (int i = 1; i < n; i++) { int a[i % 90 + 1]; a[0] = i; int j = 0; while (j < 20) { int b[j + 1]; b[j] = a[0] + j; if (j++ == 15) break; if (j & 1) continue; s += b[j - 1]; } do { long c[4 + (i & 3)]; c[3] = i; s ^= c[3]; } while (j-- > 0); s += a[0]; } return s; }
static int calls_in_loop(int n) { int s = 0; for (int i = 0; i < n; i++) s += al(100 + (i & 7)) & 3; return s; }
static long gl(int n) { long s = 0; int i = 0; again:; { int v[i % 700 + 1]; v[0] = 1; v[i % 700] = i; s += v[i % 700] + v[0]; if (i % 5 == 0) { i++; goto again; } } { char w[i % 300 + 1]; w[i % 300] = 3; s += w[i % 300]; i++; } if (i < n) goto again; return s; }
static long gl2(int n) { char keep[n % 50 + 20]; strcpy(keep, "kept"); long s = 0; int i = 0; again:; { int v[i % 90 + 1]; v[i % 90] = i; s += v[i % 90]; } if (++i < 3000) goto again; return s + keep[2]; }
static long ga(int n) { char* first = 0; long s = 0; int i = 0; again:; { int v[i + 1]; v[i] = i; s += v[i]; char* a = alloca(16); a[0] = (char)i; if (!first) { first = a; first[0] = 77; } } if (++i < n) goto again; return s + first[0]; }
// ++ and -- of 128-bit integers
static void wide(void) { __int128 i = 5; ++i; T(i); i++; T(i--); T(--i); i = -1; T((long)++i); __int128 k = (__int128)~0ul; k++; T((long)k); T((long)(k >> 64)); k--; T((long)(k >> 64)); T(k--); int n = 0; i = 0; do { ++i; if (++n > 50) break; } while (i != 11); T(n); struct { __int128 x; } q = { 7 }; q.x++; T(q.x); __int128 a[2] = { 1, 2 }, *w = a; ++*w; w[1]--; (*w)++; T(a[0]); T(a[1]); }
// state: static locals, tables whose address is seen, string literals
static int cnt(void) { static int c = 5; return c++; } static int* cp(void) { static int c; return &c; }
static const int* tab(void) { static const int t[4] = {1, 2, 3, 4}; return t; } static const int* tabi(int i) { static const int t[4] = {1, 2, 3, 4}; return &t[i]; } static int tabv(int i) { static const int t[4] = {7, 8, 9, 10}; return t[i & 3]; }
static const char* nm(void) { return __func__; } static int once(void) { static const int k = 9; return k; }
static int selfp(int (*q)(int)); static int self(int x) { return x + (selfp(self) ? 1 : 0); } static int selfp(int (*q)(int)) { return q == self; }
// setjmp in a helper, in the caller; variable arguments; labels; cleanup
static jmp_buf jb; static int sj(int x) { volatile int v = x; if (setjmp(jb)) return v + 100; v += 5; if (x) longjmp(jb, 1); return v; }
static void lj(int k) { if (k) longjmp(jb, k); } static int sc(int x) { volatile int a = x; int r = setjmp(jb); if (r == 0) { a++; lj(x); } return a * 10 + r; }
static int va(int n, ...) { va_list ap; va_start(ap, n); int s = 0; while (n--) s += va_arg(ap, int); va_end(ap); return s; }
static int lab(int x) { static void* const t[] = {&&a, &&b}; goto *t[x & 1]; a: return 1; b: return 2; }
static int fin; static void clean(int* q) { fin += *q; } static int cl(int x) { __attribute__((cleanup(clean))) int y = x; if (x > 2) return y * 2; y++; return y; }
// builtins that ask whether something is constant
int gy; static int ce(int x) { return __builtin_choose_expr(!__builtin_constant_p(x), 3, gy++); } int cx(int x) { return __builtin_choose_expr(!__builtin_constant_p(x), 3, gy++); } static int cs(int x) { int a[__builtin_choose_expr(__builtin_constant_p(x), 1, 5)]; return sizeof a / sizeof *a; }
static int cs2(int x) { switch (1) { case __builtin_choose_expr(__builtin_constant_p(x), 2, 1): return 7; } return 8; } static int cg(void) { return __builtin_choose_expr(__builtin_constant_p(3 + 4), 1, 2); }
// ranges in the type of the switch, with an operand that is known only after inlining
static int rg(unsigned long long a) { switch (a) { case 1000000000000000000ULL ... 9999999999999999999ULL: return 19; default: return 20; } } int rgx(unsigned long long a) { switch (a) { case 1000000000000000000ULL ... 9999999999999999999ULL: return 19; case 5: return 5; case 0xfffffffffffffff0ull ... 0xffffffffffffffffull: return 6; default: return 20; } }
static int rs(long a) { switch (a) { case -9000000000000000000 ... -5: return 1; case -4 ... 5000000000: return 2; case 5000000001 ... 0x7fffffffffffffff: return 3; } return 0; }
// parameters are the callee's own: converted, assigned to, address taken
static int pc(signed char c, unsigned short u) { c += 100; u -= 1; return c * 1000 + u; } static int pa(int x) { int* q = &x; *q += 3; return x; } static float pf(float f) { return f / 3; } struct S { int a[5]; }; static int ps(struct S s) { s.a[1] = 77; return s.a[0] + s.a[1]; }
int wk(int x) __attribute__((weak)); int wk(int x) { return x + 1; }
int main(int argc, char** argv) {
    void* r[4]; for (int i = 0; i < 2; i++) { r[0] = ra1(i); r[1] = ra1(i + 1); r[2] = ra1(i + 2); T(r[0] == r[1] && r[1] == r[2]); r[0] = ra2(1); r[1] = ra2(2); T(r[0] == r[1]); r[0] = ra3(1); r[1] = ra3(2); T(r[0] == r[1]); } T(calls);
    T(al(9)); T(vl(9)); T(deep(200000)); T(nest(20000)); T(calls_in_loop(200000)); T(gl(300000)); T(gl2(33)); T(ga(500)); wide(); T(cnt() + cnt() * 10); T(cnt()); T(cp() == cp()); T(tab() == tab()); T(tabi(1) == tabi(1)); T(tabi(2) - tab() > 0 || 1); T(tabv(argc)); T(strcmp(nm(), "nm")); T(once()); T(self(4));
    T(sj(0)); T(sj(3)); T(sc(0)); T(sc(2)); T(va(3, 1, 2, 3)); T(lab(0) * 10 + lab(1)); T(cl(1)); T(cl(5)); T(fin); T(ce(4)); T(cx(4)); T(cs(4)); T(cs2(4)); T(cg()); T(gy);
    T(rg(1000000000000000000ULL)); T(rg(5)); T(rg(~0ull)); T(rg(9999999999999999999ULL)); T(rgx(1000000000000000000ULL)); T(rgx(9999999999999999999ULL)); T(rgx(~0ull)); T(rgx(~0ull - 99)); for (int i = 0; i < 3; i++) T(rgx(argc * 4000000000000000000ull * i)); T(rs(-6)); T(rs(-4)); T(rs(5000000001)); T(rs(5000000000)); T(rs(argc - 7000000000000000000)); T(rs(0x7fffffffffffffff));
    T(pc(100, 0)); T(pc(300, 65536)); int k = 4; T(pa(k) + k); T(pf(1) * 1000); struct S s = {{1, 2}}; T(ps(s) + s.a[1]); T(wk(1)); return 0;
}
