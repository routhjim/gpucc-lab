// A function that ends in a call of itself (docs/inlining.md): what becomes a loop, and what looks like it and must stay a call.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <setjmp.h>
#include <alloca.h>
static long cnt;
// ---- jumps
int ack(int x, int y) { if (x == 0) return y + 1; return ack(x - 1, ((y | 0) ? ack(x, y - 1) : 1)); }
int tak(int x, int y, int z) { if (y < x) return tak(tak(x - 1, y, z), tak(y - 1, z, x), tak(z - 1, x, y)); return z; }
static unsigned long gcd(unsigned long a, unsigned long b) { if (!b) return a; else return gcd(b, a % b); }
__attribute__((noinline)) int down(int n) { if (n == 0) return 7; return down(n - 1); }                 // deep: would need 100 M frames
static int swap3(int a, int b, int c, int n) { if (!n) return a * 100 + b * 10 + c; return swap3(b, c, a, n - 1); }
static double horner(const double *p, int n, double x, double acc) { if (n < 0) return acc; return horner(p, n - 1, x, acc * x + p[n]); }
static float halves(float f, int n) { if (n <= 0) return f; return halves(f * 0.5, n - 1); }
static unsigned char wrap8(unsigned char c, signed char d, int n) { if (!n) return c; return wrap8(c + 200, d + 100, n - 1) + 0 * d; }
static unsigned char wrap8t(unsigned char c, signed char d, _Bool b, int n) { if (!n) return c + d + b; return wrap8t(c + 200, d + 100, c & 64, n - 1); }
static short wrap16(short c, unsigned short u, int n) { if (!n) return c ^ u; return wrap16(c * 3 + 1, u * 5 + 7, n - 1); }
static long widen(long s, int i) { if (i < 0) return s; return widen(s + i, i - 1); }
static int narrow(int s, long i) { if (i <= 0) return s; return narrow(i * 3000000000L, i - 1); }
void qs(int *a, int l, int r) {
    int i = l, j = r, p = a[(l + r) / 2];
    do { while (a[i] < p) i++; while (p < a[j]) j--; if (i <= j) { int t = a[i]; a[i] = a[j]; a[j] = t; i++; j--; } } while (i <= j);
    if (l < j) qs(a, l, j);
    if (i < r) qs(a, i, r);
}
struct N { struct N *l, *r; int v; };
static void ins(struct N **t, struct N *n) { if (!*t) *t = n; else if (n->v < (*t)->v) ins(&(*t)->l, n); else ins(&(*t)->r, n); }
static void walk(struct N *t) { if (t) { walk(t->l); printf("%d ", t->v); walk(t->r); } }
static struct N *find(struct N *t, int v) { if (!t || t->v == v) return t; if (v < t->v) return find(t->l, v); return find(t->r, v); }
static int inloop(int *a, int n, int k) { for (int i = 0; i < n; i++) { int q = a[i]; if (q == k) return inloop(a, i, q - 1); } return n * 1000 + k; }
static void count(int n) { cnt += n; if (n > 0) { cnt ^= 5; count(n - 1); } else cnt += 3; }
static void thenret(int n) { cnt = cnt * 3 + n; if (n > 3) { thenret(n - 2); return; } if (n > 0) { thenret(n - 1); } }
struct S3 { long a, b, c; }; struct S2 { int a; double d; };
static struct S3 big(int n, long x) { if (!n) { struct S3 s = {x, x + 1, x + 2}; return s; } return big(n - 1, x * 3); }
static struct S2 small(int n, double x) { if (!n) return (struct S2){n + 5, x}; return small(n - 1, x + 0.25); }
static long double ld(int n, double x) { if (!n) return x; return ld(n - 1, x * 1.5); }
static int seven(int a, int b, int c, int d, int e, int f, int g, int h) { if (a <= 0) return b + 2 * c + 3 * d + 4 * e + 5 * f + 6 * g + 7 * h; return seven(a - 1, h, b, c, d, e, f, g); }
static int noargs(void) { if (++cnt > 50) return (int)cnt; return noargs(); }
static int stat(int n) { static int k; k += n; if (!n) return k; return stat(n - 1); }
static int even(int n); static int odd(int n) { if (!n) return 0; return even(n - 1); } static int even(int n) { if (!n) return 1; return odd(n - 1); }
static int sideeff(int *p, int n) { if (n <= 0) return *p; return sideeff(p, (*p += n, n - 1)); }
static int constarg(int k, int n) { if (k == 3 && n == 0) return 42; if (n == 0) return k; return constarg(k + 1, n - 1); }
static int usecaller(int x) { int k = 2, y = constarg(1, 2) + constarg(5, 1); return y * k + x; }
// ---- calls
static int addr(int *p, int n) { int x = n; if (p) x += *p; if (n == 0) return x; return addr(&x, n - 1); }
static int addr2(int *p, int n) { int x = n; int *q = &x; if (p) *q += *p * 3; if (n == 0) return x; return addr2(q, n - 1); }
static int addrp(int *p, int n) { if (p) n -= (*p == n + 1); if (n <= 0) return n; if (n > 90) return addrp(&n, n - 1); return p ? *p * 1000 + n : 0; }
static int arr(int *p, int n) { int b[4] = {n, n + 1, n + 2, n + 3}; if (p) b[1] += p[1] + p[3]; if (!n) return b[1]; return arr(b, n - 1); }
static int arr2(int *p, int n) { if (!n) return p[1]; { int b[2]; b[0] = n; b[1] = (p ? p[1] : 0) * 2 + n; return arr2(b, n - 1); } }
struct A { int v[3]; int w; };
static int agg(struct A *p, int n) { struct A s; s.v[0] = s.v[1] = n; s.v[2] = p ? p->v[2] + p->w : 1; s.w = n * 2; if (!n) return s.v[2]; return agg(&s, n - 1); }
static int agg2(int *p, int n) { struct A s; s.v[1] = n + (p ? p[1] : 0) * 3; if (!n) return s.v[1]; return agg2(s.v, n - 1); }
static int lit(int *p, int n) { if (!n) return p[0] * 10 + p[1]; return lit((int[]){n + (p ? p[1] : 0), p ? p[0] : 9}, n - 1); }
static int lit2(struct S2 *p, int n) { if (!n) return p->a; return lit2(&(struct S2){n * 2 + (p ? p->a : 1), 1.0}, n - 1); }
static int vla(int *p, int n) { int b[n + 2]; b[0] = n; b[n + 1] = 5; if (p) b[0] += p[0] * 2; if (!n) return b[0]; return vla(b, n - 1); }
static int allo(int *p, int n) { int *b = alloca(8); b[0] = n + (p ? p[0] * 2 : 0); if (!n) return b[0]; return allo(b, n - 1); }
static int va(int n, ...) { va_list ap; va_start(ap, n); int a = va_arg(ap, int), b = va_arg(ap, int); va_end(ap); if (n == 0) return a * 10 + b; return va(n - 1, b, a + n); }
static jmp_buf *J[8];
static int sj(int n) { jmp_buf j; J[n] = &j; int r = setjmp(j); if (r) return r * 10 + n; if (n == 0) longjmp(*J[3], 4); return sj(n - 1); }
static void clean(int *p) { cnt = cnt * 2 + *p; }
static int cleanup(int n) { int k __attribute__((cleanup(clean))) = n; if (!n) return (int)cnt; return cleanup(n - 1); }
static int notlast(int n) { if (!n) return 1; return notlast(n - 1) + 1; }
static void inloop2(int n) { for (int i = 0; i < 2; i++) if (n > 0) inloop2(n - 1); cnt++; }
static void inloop3(int n) { int i = 2; while (i--) if (n > 0) inloop3(n - 1); }
static void insw(int n) { cnt += n; switch (n) { case 3: insw(1); case 1: cnt *= 2; break; default: if (n > 3) insw(n - 1); } }
static void onlythen(int n) { if (n > 0) onlythen(n - 1); else cnt += 2; cnt = cnt * 2 + n; }
__attribute__((weak)) int weakf(int n) { if (n <= 0) return 5; return weakf(n - 2); }
static int fp(int (*f)(int), int n) { if (!n) return f(3); return fp(down, n - 1); }
static int shadow(int (*shadow)(int, int), int n) { if (n > 5) return shadow(n, 1); return n; }
static int seadd(int a, int b) { return a * 7 + b; }
static int vol(volatile int a, int n) { if (!n) return a; a++; return vol(a * 2, n - 1); }
static int casted(int a, int n) { if (!n) return (a) & n + 7; return (casted)(a + 3, n - 1); }

int main(void) {
    int a[200]; unsigned x = 12345; struct N n[40], *t = 0; double p[5] = {1, -2, 0.5, 3, 0.25};
    printf("%d %d %d\n", ack(2, 9), ack(3, 4), tak(14, 9, 3));
    printf("%lu %lu %d\n", gcd(123456789012UL, 987654320UL), gcd(0, 5), down(100000000));
    for (int i = 0; i < 5; i++) printf("%d ", swap3(1, 2, 3, i)); puts("");
    printf("%.17g %.9g\n", horner(p, 4, 1.1, 0), halves(3.3f, 9));
    for (int i = 0; i < 6; i++) printf("%d %d %d %ld %d, ", wrap8(3, 5, i), wrap8t(9, 50, 1, i), wrap16(77, 900, i), widen(1L << 40, i * 1000), narrow(1, i)); puts("");
    for (int i = 0; i < 200; i++) { x = x * 1103515245u + 12345u; a[i] = (x >> 16) % 1000; } qs(a, 0, 199); for (int i = 0; i < 200; i += 13) printf("%d ", a[i]); puts("");
    for (int i = 0; i < 40; i++) { x = x * 1103515245u + 12345u; n[i].l = n[i].r = 0; n[i].v = (x >> 16) % 500; ins(&t, &n[i]); } walk(t); printf("%d %d\n", find(t, n[17].v)->v, find(t, 1000) == 0);
    for (int i = 0; i < 12; i++) a[i] = 11 - i; printf("%d\n", inloop(a, 12, 4));
    count(20); printf("%ld ", cnt); thenret(19); printf("%ld\n", cnt);
    { struct S3 s = big(9, 2); struct S2 u = small(7, 1.5); printf("%ld %ld %ld %d %g %.10Lg\n", s.a, s.b, s.c, u.a, u.d, ld(5, 1.25)); }
    printf("%d %d ", seven(3, 1, 2, 3, 4, 5, 6, 7), seven(10, 1, 2, 3, 4, 5, 6, 7)); cnt = 0; printf("%d ", noargs()); printf("%d ", stat(5)); printf("%d %d\n", stat(4), even(1001));
    { int z = 4; printf("%d %d %d %d\n", sideeff(&z, 10), constarg(1, 2), constarg(2, 2), usecaller(9)); }
    printf("%d %d %d %d %d\n", addr(0, 5), addr2(0, 5), addrp(0, 95), arr(0, 5), arr2(0, 5));
    printf("%d %d %d %d %d %d\n", agg(0, 5), agg2(0, 5), lit(0, 5), lit2(0, 5), vla(0, 5), allo(0, 5));
    printf("%d %d ", va(4, 1, 2), sj(5)); cnt = 1; printf("%d ", cleanup(6)); printf("%ld %d\n", cnt, notlast(50));
    cnt = 0; inloop2(6); printf("%ld ", cnt); inloop3(5); for (int i = 0; i < 7; i++) { insw(i); printf("%ld ", cnt); } cnt = 1; onlythen(6); printf("%ld %d\n", cnt, weakf(9));
    printf("%d %d %d %d\n", fp(0, 2), shadow(seadd, 9), vol(1, 6), casted(4, 5));
    return 0;
}
