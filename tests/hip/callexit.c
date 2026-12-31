// Calls and short loops (docs/inlining.md): functions with external linkage inlined, recursive functions copied into themselves,
// loops of constant trip count written out, early exits in front of the prologue, integer constants as floating point; and
// look-alikes that must keep their meaning. Output compared with a reference compiler.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <setjmp.h>
#define NI __attribute__((noinline))
typedef struct T { struct T *l, *r; int v; double d; } T;
static unsigned long long H = 14695981039346656037ull;
static void h(unsigned long long x) { H = (H ^ x) * 1099511628211ull; }
static void hd(double d) { unsigned long long x; memcpy(&x, &d, 8); h(x); }
#define SHOW(n) printf("%s %llx\n", n, H)

/* ---- external linkage: inlined unless replaceable ---- */
int ext_add(int a, int b) { return a + b * 3; }
double ext_mix(double x, float f) { if (x < f) return f - x; return x * 2 + 1; }
int kr(a, b, c) int a; short b; float c; { return a + b + (int)(c * 2); }
__attribute__((weak)) int weak_f(int x) { return x + 1; }
int state(void) { static int n; return ++n; }
int has_goto(int x) { again: if (x > 100) { x -= 37; goto again; } return x; }
unsigned char narrow(unsigned char c) { c += 200; return c; }
NI int never(int x) { return x ^ 5; }
int (*fp)(int, int) = ext_add;

/* ---- recursion ---- */
T *build(int n, int s) { if (n == 0 || s % 11 == 10) return NULL; T *t = malloc(sizeof *t); t->v = s; t->d = s / 7.0; t->l = build(n - 1, s * 2 + 1); t->r = build(n - 1, s * 3 + 2); return t; }
int sum(T *t) { if (t == NULL) return 0; else { int a = sum(t->l), b; b = sum(t->r); return a + b + t->v; } }
double dsum(T *t) { if (!t) return 0; return dsum(t->l) * 0.5 + dsum(t->r) * 0.25 + t->d; }
void walk(T *t, int depth) { if (!t) return; walk(t->l, depth + 1); h(t->v * 31 + depth); t->v ^= depth; walk(t->r, depth + 1); }
int len(T *t) { return t ? 1 + len(t->l) : 0; }
int fib(int n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }
int ack(int m, int n) { if (m == 0) return n + 1; if (n == 0) return ack(m - 1, 1); return ack(m - 1, ack(m, n - 1)); }
int is_odd(int n); int is_even(int n) { return n == 0 ? 1 : is_odd(n - 1); } int is_odd(int n) { return n == 0 ? 0 : is_even(n - 1); }
int addr_rec(int n, int *up) { int me = n; if (n == 0) return *up; int r = addr_rec(n - 1, &me); me += r; *up += me; return r + me; }
long rec_loop(int n) { long s = n; for (int i = 0; i < n; i++) s += rec_loop(i); return s; }
int rec_modifies(int n, int k) { if (n <= 0) return k; k = rec_modifies(n - 1, k + n); n -= 2; k = rec_modifies(n, k ^ 3); return k + n; }
struct big { long a[5]; }; struct big rec_agg(int n, struct big b) { if (n == 0) return b; b.a[n % 5] += n; b = rec_agg(n - 1, b); b.a[(n + 1) % 5] ^= n; return b; }
int rec_static(int n) { static int calls; calls++; if (n == 0) return calls; return rec_static(n - 1) + calls; }

/* ---- early exits ---- */
NI long ex_null(T *p, long k) { if (p == NULL) return -1; k += fib(3); h(k); k += p->v; h(k); return k + p->v; }
NI void ex_void(T *p, int n) { if (n <= 0) return; h(n); ex_void(p, n - 1); h(p->v); }
NI int ex_param(int n, T *p) { if (n < 5) return n; h(n); h(p->v); return n * 2 + never(n); }
NI double ex_fp(double x, T *p) { if (p == 0) return 1.5; h(1); return x * p->d + never(3); }
NI int ex_mem(T *p, int k) { if (p->v == 77) return 0; h(k); return never(k) + p->v; }
NI int ex_flags(int a, int b) { int r = never(3); if (a == b) return 0; r += a < b ? 5 : 9; h(r); return r + never(a); }
NI int ex_flags2(int a, int b) { if (a == b) return 0; if (a < b) { h(a); return never(a); } h(b); return never(b) + 1; }
NI int ex_two(int a, int b, T *t) { if (a == 0 || b == 0) return a + b; h(a); h(b); return never(a) * never(b) + t->v; }
NI int ex_stackarg(int a, int b, int c, int d, int e, int f, int g) { if (g == 0) return a; h(g); return never(a) + b + c + d + e + f + g; }
NI int ex_loop(int n) { do { h(n); n = never(n) - 6; } while (n > 0); return n; }

/* ---- short loops ---- */
#define DIM 3
enum { FOUR = 4 };
NI double norm(const double *a, const double *b) { double d[DIM], s = 0; int i; for (i = 0; i < DIM; i++) d[i] = a[i] - b[i]; for (i = 0; i < DIM; i++) s += d[i] * d[i]; return s + i; }
NI void mulmv(double *v, double m[3][3], double *u) { int i, j; for (i = 0; i < 3; i++) { v[i] = 0; for (j = 0; j < 3; j++) v[i] += m[i][j] * u[j]; } h(i * 10 + j); }
NI int with_break(int *p, int x) { int i; for (i = 0; i < 4; i++) { if (p[i] == x) break; h(i); } return i; }
NI int with_cont(int *p) { int s = 0, i, last = 9; for (i = 3; i >= 0; i--) { if (p[i] & 1) continue; s = s * 5 + p[i] + i; last = i; } return s * 100 + last * 10 + i; }
NI int with_ret(int *p, int x) { for (int i = 1; i <= FOUR; i += 2) if (p[i] == x) return i * 100; return -1; }
NI int body_changes(int *p) { int s = 0, i; for (i = 0; i < 4; i++) { s += p[i]; if (s > 5) i++; } return s * 10 + i; }
NI int by_ptr(int *p) { int i, s = 0, *q = &i; for (i = 0; i < 4; i++) { s += p[i & 3]; if (s == p[0]) *q += 1; } return s * 10 + i; }
NI int is_vol(int *p) { volatile int i; int s = 0; for (i = 0; i < 3; i++) s = s * 3 + p[i]; return s + i; }
NI unsigned uns(unsigned n) { unsigned i, s = 0; for (i = 0; i < 3; i++) s += (i - 1 > 0u) ? n : i - 2; return s; }
NI long lng(int n) { long i, s = 0; for (i = 0; i < 4; i++) s += i * 2000000000 + n; return s; }
NI int chr(int n) { signed char i; int s = 0; for (i = 0; i < 5; i++) s += (int)sizeof(i) * n + i; return s; }
NI int cond_set(int c) { int x = 1, y = 2; for (int i = 0; i < 3; i++) { if (c == i) x = 7; if (c == 5) break; y = i; } return x * 10 + y; }
NI int shadow(int c) { int s = 0; for (int i = 0; i < 3; i++) { int k = i * c; { int i = k + 1; s = s * 7 + i; } s += i; } return s; }
NI int lazy(int n) { int s = 0; for (int i = 0; i < 3; i++) { static int seen; seen += i + n; s += seen; } return s; }
NI int bound_moves(int c) { int n = 3, s = 0; for (int i = 0; i < n; i++) { s += i; if (c && i == 2) { n = 5; c = 0; } } return s; }
NI int sw(int *p) { int s = 0; for (int i = 0; i < 3; i++) switch (p[i]) { case 1: s += 1; break; case 2: s += 20; default: s += 300; } return s; }
NI int lbl(int c) { int s = 0; for (int i = 0; i < 3; i++) { if (c == i) goto in; s += 10; in: s += i; } return s; }
NI int zero_trip(int c) { int i; for (i = 5; i < 3; i++) c = 0; return c + i; }
NI int nine(int c) { int s = 0; for (int i = 0; i < 9; i++) s = s * 3 + (c ^ i); return s; }
NI int callee_loop(int n) { int s = 0; for (int i = 0; i < 3; i++) s += ext_add(i, n) + narrow(i) + fib(i + n); return s; }
NI int idx2(int a[4][4], int k) { int s = 0; for (int i = 1; i < 4; i++) s = s * 3 + a[i][i - 1] + a[i - 1][k] + a[3 - i][i]; return s; }
static double unit(void) { double g[2]; int i; double m = 0; g[0] = 1.0; g[1] = -5.0; for (i = 0; i < 2; i++) m += g[i] * g[i]; for (i = 0; i < 2; i++) g[i] /= m; return g[0] - g[1]; }
static jmp_buf jb; NI void jump(int i) { if (i == 2) longjmp(jb, 5); }
NI int sj(void) { volatile int seen = 0; if (setjmp(jb)) return seen; for (int i = 0; i < 4; i++) { seen = i + 1; jump(i); } return -1; }

/* ---- integer constants as floating point ---- */
NI double k1(double x) { return 1 / (1 + x) - 2 * x + (x - 3) / 7; }
NI float k2(float x) { return 1 / (1 + x) - 2 * x + 16777217 * x; }
NI double k3(double x) { return x + 9007199254740993ll + (x < 0) + (x > -1) - (-4) * x + 18446744073709551615ull; }
NI double k4(int c, double x) { return (c ? 3 : 4) * x + (c && x > 1) + (x == 0 ? 0 : -1); }
NI double k5(double x) { return 0 * x + -0.0 + 0 - x; }

int main(void) {
    T *t = build(12, 1); double a[3] = {1.5, -2.25, 3e10}, b[3] = {0.1, 7, -1e-9}, v[3], m[3][3] = {{1, 2, 3}, {4, 5.5, 6}, {7, 8, 9.25}};
    int p[8] = {2, 5, 4, 1, 8, 6, 2, 3}, q[4][4]; struct big g = {{1, 2, 3, 4, 5}};
    for (int i = 0; i < 16; i++) q[i / 4][i % 4] = i * i - 7;
    h(ext_add(3, 4) + fp(5, 6)); hd(ext_mix(1, 2.5f)); hd(ext_mix(4, 2.5f)); h(kr(3, 70000, 2.75)); h(weak_f(4)); h(state() * 10 + state()); h(has_goto(1000)); h(narrow(100)); h(never(9)); SHOW("ext");
    h(sum(t)); hd(dsum(t)); walk(t, 0); h(sum(t)); h(len(t)); h(len(NULL)); h(fib(20)); h(ack(2, 7)); h(is_even(41)); SHOW("rec");
    { int up = 5; h(addr_rec(9, &up)); h(up); } h(rec_loop(9)); h(rec_modifies(11, 3)); g = rec_agg(23, g); for (int i = 0; i < 5; i++) h(g.a[i]); h(rec_static(10)); h(rec_static(3)); SHOW("rec2");
    h(ex_null(NULL, 3)); h(ex_null(t, 3)); ex_void(t, 0); ex_void(t, 4); ex_void(NULL, -3); h(ex_param(4, NULL)); h(ex_param(6, t)); hd(ex_fp(2, NULL)); hd(ex_fp(2, t)); { int o = t->v; t->v = 77; h(ex_mem(t, 2)); t->v = o; h(ex_mem(t, 2)); } SHOW("exit");
    for (int i = -1; i < 2; i++) for (int j = -1; j < 2; j++) { h(ex_flags(i, j)); h(ex_flags2(i, j)); h(ex_two(i, j, t)); h(ex_stackarg(i, 1, 2, 3, 4, 5, j)); } h(ex_loop(9)); SHOW("exit2");
    hd(norm(a, b)); mulmv(v, m, a); for (int i = 0; i < 3; i++) hd(v[i]); h(with_break(p, 4)); h(with_break(p, 99)); h(with_break(p, 2)); h(with_cont(p)); h(with_ret(p, 1)); h(with_ret(p, 5)); h(with_ret(p, 77)); h(body_changes(p)); h(by_ptr(p)); h(is_vol(p)); SHOW("loops");
    h(uns(5)); h(lng(3)); h(chr(4)); for (int c = 0; c < 7; c++) { h(cond_set(c)); h(shadow(c)); h(lazy(c)); h(bound_moves(c)); h(lbl(c)); h(nine(c)); h(callee_loop(c)); } h(sw(p)); h(zero_trip(6)); h(idx2(q, 2)); hd(unit()); h(sj()); SHOW("loops2");
    double xs[] = {0, -0.0, 1, 0.3, -7.25, 0x1p997, 0x1p-1060}; for (int i = 0; i < 7; i++) { hd(k1(xs[i])); hd(k2((float)xs[i])); hd(k3(xs[i])); hd(k4(i & 1, xs[i])); hd(k5(xs[i])); } SHOW("const");
    return 0;
}
