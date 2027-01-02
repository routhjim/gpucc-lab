/* inlining of static functions with one call place: look-alikes that must behave as calls */
#include <alloca.h>
#include <setjmp.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
typedef unsigned u;
static u H = 1; static void mix(u x) { H = (H ^ x) * 16777619u; }
struct car { int car, cdr; struct car *next; };
int car(struct car *p) { if (!p) return 0; if (p->car > 3) return p->car; return p->cdr; }      /* member named as the function */
struct ops { int (*apply)(int); };
static int plus1(int x) { return x + 1; }
static int apply(struct ops *o, int x) { int s = 0; for (int i = 0; i < 3; i++) s += o->apply(x + i); return s; }
static int loops(const int *a, int n) { int s = 0; for (int i = 0; i < n; i++) { if (a[i] == 7) continue; if (a[i] == 99) break; s += a[i]; } while (s > 1000) s -= 13; return s; }
static int manyret(int x) { for (int i = 0; i < 10; i++) { if (x == i) return i * 3; if (x < -i) return -i; } switch (x & 3) { case 0: return 5; case 1: for (;;) { if (x-- < 20) return x; } case 2: return 9; } return 11; }
static int vla(int n, int k) { int t[n], s = 0; for (int i = 0; i < n; i++) t[i] = i * k; for (int i = 0; i < n; i++) s += t[n - 1 - i] ^ i; return s; }
static int al(int n) { char *p = alloca(n + 1); int s = 0; for (int i = 0; i < n; i++) p[i] = (char)i; for (int i = 0; i < n; i++) s += p[i]; return s; }
static jmp_buf jb; static void thrower(int x) { for (int i = 0; i < x; i++) if (i == 3) longjmp(jb, 5); }
static int catcher(int x) { volatile int k = 1; int r = setjmp(jb); if (r) return r + k; for (k = 2; k < 4; k++) ; thrower(x); return 0; }
static int va(int n, ...) { va_list l; int s = 0; va_start(l, n); while (n--) s += va_arg(l, int); va_end(l); return s; }
static int cgoto(int x) { static void *t[] = { &&a, &&b, &&c }; goto *t[x % 3]; a: return 1; b: return 2; c: return 3; }
static int state(int x) { static int n; for (int i = 0; i < x; i++) n += i; return n; }
static __attribute__((noinline)) int ni(int x) { for (int i = 0; i < 4; i++) x = x * 3 + i; return x; }
static inline __attribute__((always_inline)) int ai(int x) { for (int i = 0; i < 4; i++) x = x * 5 + i; return x; }
static int deep(int n);
static int bigframe(int n) { char b[3000]; memset(b, n, sizeof b); for (int i = 1; i < 9; i++) b[i] ^= b[i * 300]; return b[5] + b[2999]; }
static int deep(int n) { return n ? deep(n - 1) + bigframe(n) + deep(0) : 1; }
static int even(int n); static int odd(int n) { while (n > 1000) n -= 2; if (n == 0) return 0; return even(n - 1); }
static int even(int n) { while (n > 1000) n -= 2; if (n == 0) return 1; return odd(n - 1); }
static int addr(int a, int *o) { int x = a; int *p = &x; for (int i = 0; i < 5; i++) { *p += i; if (*p > 40) p = o; } a = *p + x; return a; }
static volatile int vol = 3; static int vr(int k) { int s = 0; for (int i = 0; i < k; i++) { s += vol; vol = s & 7; } return s; }
__attribute__((weak)) int wk(int x) { int s = 0; for (int i = 0; i < x; i++) s += i; return s; }
struct big { int v[9]; double d; }; static struct big agg(struct big b, int k) { for (int i = 0; i < 9; i++) b.v[i] = b.v[i] * k + i; b.d += k; return b; }
static double fl(double x, float y, int n) { for (int i = 0; i < n; i++) { x = x * 0.5 + y; if (x > 10) return x - 1; } return x; }
static int inner1(int x) { int s = 0; for (int i = 0; i < x; i++) s += i * x; return s; }          /* one call, in a function that is itself copied */
static int mid(int x) { return x > 2 ? inner1(x) : x; }
static int nest3(int x) { int i, s = 0; for (i = 0; i < x; i++) { s ^= i << 2; } return s + x; }
static int nest2(int x) { int i, s = 1; for (i = 0; i < 3; i++) s += nest3(x + i) * i; return s; }
static int nest1(int x) { int i, s = 2; for (i = 0; i < 3; i++) s = s * 7 + nest2(x - i); return s; }
static int early(int *p, int n) { if (!p) return -1; int m = p[0]; for (int i = 1; i < n; i++) if (p[i] > m) m = p[i]; return m; }
static int (*fp)(int); static int viaptr(int x) { for (int i = 0; i < 3; i++) x ^= x << 1; return x; }
static _Bool nb(int x) { while (x > 300) x -= 256; return x; } static signed char sc(int x) { while (x > 3000) x--; return x; }
int main(int c, char **v) {
    int a[] = { 1, 2, 7, 400, 800, 99, 5 }, z = 0; struct car q = { 2, 17, 0 }, w = { 9, 1, &q }; struct ops o = { plus1 };
    mix(car(&q)); mix(car(&w)); mix(car(0)); mix(apply(&o, c)); mix(loops(a, 7));
    for (int i = -12; i < 40; i++) mix(manyret(i * c));
    for (int i = 0; i < 300000; i += 1) { int r = vla(3 + (i & 15), i); if (!(i & 1023)) mix(r); }
    for (int i = 0; i < 200; i++) mix(al(100 + i));
    for (int i = 0; i < 6; i++) mix(catcher(i));
    for (int i = 0; i < 6; i++) { mix(va(3, i, 2, 3)); mix(cgoto(i)); mix(state(i)); mix(ni(i)); mix(ai(i)); mix(vr(i)); mix(wk(i)); mix(addr(i * 9, &z)); mix(z); }
    mix(deep(1500)); mix(odd(c + 20)); struct big b = { { 1, 2, 3, c }, 1.5 }; for (int i = 0; i < 3; i++) b = agg(b, i + 2); for (int i = 0; i < 9; i++) mix(b.v[i]); mix((u)b.d);
    for (int i = 0; i < 9; i++) { mix((u)(fl(i, i * .25f, i) * 100)); mix(mid(i)); mix(mid(i + 5)); mix(nest1(i)); }
    mix(early(a, 7)); fp = viaptr; mix(fp(c)); mix(viaptr(7)); mix(nb(256 * c)); mix(sc(3000 * c)); mix(sc(200));
    printf("%u\n", H); return 0; }
