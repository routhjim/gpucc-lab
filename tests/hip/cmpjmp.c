/* Compares and jumps in the finished code (GPUCC_CMPJMP=0 switches the stage off): floating-point == and != as conditions, compares whose flags are
 * still there, short tests copied to the jumps that lead to them. With look-alikes that must stay. Output as from gcc. */
#include <stdio.h>
#include <math.h>
typedef unsigned u32;
static u32 H = 2166136261u;
static void mix(u32 x) { H = (H ^ x) * 16777619u; H ^= H >> 13; }
static void show(const char *s) { printf("%-10s %08x\n", s, H); }
#define NI __attribute__((noinline))

/* 1. values that may be NaN */
NI int ne(double a, double b) { if (a != b) return 3; return 5; }
NI int eq(double a, double b) { if (a == b) return 3; return 5; }
NI int nef(float a, float b, int k) { int r = 0; while (k--) { if (a != b) r += 2; else r ^= 1; a += 0.5f; } return r; }
NI int zero(double a) { int r = 1; if (a) r += 4; if (!a) r += 8; return r; }
NI int both(double a, double b, int *p) { int v = a != b; *p = v; if (v) return 1; return a == b ? 2 : 3; }      /* the value is used too */
NI int land(double a, double b, double c) { return (a == b && b != c) || (a != c && c == c); }
NI int unord(double a, double b) { return __builtin_isunordered(a, b) ? 1 : a == b ? 2 : 4; }
NI double loop(const double *v, int n) { double s = 0; int i; for (i = 0; i < n && v[i] != 7.0; i++) if (v[i] == v[n - 1]) s += 1; else s += v[i] == v[i] ? 0.25 : 16; return s; }

/* 2. three ways by one pair of operands; memory that changes in between, or registers */
struct t { struct t *l, *r; int k; };
NI int find(struct t *p, int k) { int d = 0; while (p) { if (k < p->k) { p = p->l; d++; } else if (k > p->k) { p = p->r; d += 100; } else return d; } return -1 - d; }
NI int three(int a, int b) { if (a < b) return 1; if (a > b) return 2; return 3; }
NI int threeu(u32 a, u32 b, int *q) { if (a < b) return 1; *q += 1; if (a > b) return 2; if (a == b) return 7; return 3; }
NI int changes(int *p, int *q, int k) { if (*p > k) return 1; *q = k + 1; if (*p > k) return 2; return 3; }
NI int vol(volatile int *p, int k) { int r = 0; if (*p < k) r = 1; else if (*p > k) r = 2; return r + *p; }
NI int regs(int a, int b) { int r = 0; if (a < b) return 9; a -= 3; if (a < b) r = 4; if (a + 3 == b) r++; return r; }
NI int chars(const signed char *s, int c) { int r = 0; for (; *s; s++) { if (*s < c) r += 3; else if (*s == c) r += 5; else if (*s > c) r ^= 1; } return r; }

/* 3. loops with their test at the top or in the middle, `continue`, several exits, a test that several jumps lead to */
struct l { struct l *n; int v, m; };
NI int walk(struct l *p, int acc) { int s = 0; while ((p = p->n) != 0) { s += p->v; if (!acc) continue; p->v++; if (p->m & 1) { s ^= 3; continue; } p->m += s; } return s; }
NI int shell(int *a, int n) { int h, i, c = 0; for (h = n / 2; h > 0; h /= 2) for (i = h; i < n; i++) { int v = a[i], j = i; while (j >= h && a[j - h] > v) { a[j] = a[j - h]; j -= h; c++; } a[j] = v; } return c; }
NI int scan(const char *s, int *nw) { int in = 0, c, l = 0; while ((c = *s++) != 0) { if (c == ' ') { in = 0; continue; } if (c == '\n') { l++; in = 0; continue; } if (!in) { in = 1; ++*nw; } } return l; }
NI int heap(int *a, int n) { int i, k, c = 0; for (i = n / 2 - 1; i >= 0; i--) { k = i; while (2 * k + 1 < n) { int j = 2 * k + 1; if (j + 1 < n && a[j + 1] > a[j]) j++; if (a[k] >= a[j]) break; { int t = a[k]; a[k] = a[j]; a[j] = t; } k = j; c++; } } return c; }
NI int pack(const int *a, int n, int *o) { int i, m = 0; for (i = 0; i < n; i++) if (a[i] > 20) o[m++] = a[i]; return m; }
NI int two(int n) { int i = 0, j = 0, s = 0; for (;;) { if (i >= n) break; i += 2; s += i; for (j = i; j > 0; j -= 3) { if (j == 7) goto next; s += j & 5; } s++; next:; } return s; }
NI int dispatch(const unsigned char *p) { int a = 0, b = 1; for (;;) switch (*p++) { case 0: return a * 31 + b; case 1: a++; break; case 2: if (a > b) { b += 2; break; } a += b; break; case 3: if (!(b -= 1)) b = 9; break; case 4: a ^= b; break; case 5: while (a > 50) a -= 7; break; default: b++; } }

int main(void) {
    static const double D[] = {0.0, -0.0, 1.5, -1.5, 7.0, NAN, INFINITY, -INFINITY, 1e-310}; int i, j, q = 0, x, y; volatile int w = 4;
    for (i = 0; i < 9; i++) { mix(zero(D[i])); mix((u32)(4 * loop(D + i, 9 - i))); for (j = 0; j < 9; j++) { mix(ne(D[i], D[j])); mix(eq(D[i], D[j])); mix(nef((float)D[i], (float)D[j], 6)); mix(both(D[i], D[j], &q)); mix(q); mix(land(D[i], D[j], D[(i + j) % 9])); mix(unord(D[i], D[j])); } } show("fp");
    { struct t n[7]; for (i = 0; i < 7; i++) { n[i].l = 2 * i + 1 < 7 ? &n[2 * i + 1] : 0; n[i].r = 2 * i + 2 < 7 ? &n[2 * i + 2] : 0; } n[0].k = 40; n[1].k = 20; n[2].k = 60; n[3].k = 10; n[4].k = 30; n[5].k = 50; n[6].k = 70; for (i = 5; i < 75; i++) mix(find(n, i)); }
    for (i = -4; i < 5; i++) for (j = -4; j < 5; j++) { mix(three(i, j)); mix(threeu(i, j, &q)); x = i; y = j; mix(changes(&x, &x, j)); x = i; mix(changes(&x, &y, j)); mix(vol(&w, i)); mix(regs(i, j)); } mix(q);
    for (i = 90; i < 120; i++) mix(chars((const signed char *)"the quick brown fox jumps over the lazy dog\xf0\x81", i)); show("again");
    { struct l n[30]; for (i = 0; i < 30; i++) { n[i].n = i < 29 ? &n[i + 1] : 0; n[i].v = i * 7 % 11; n[i].m = i * 5 % 3; } mix(walk(n, 0)); mix(walk(n, 1)); mix(walk(n, 1)); for (i = 0; i < 30; i++) mix(n[i].v + n[i].m); }
    { int a[90], o[90]; for (i = 0; i < 90; i++) a[i] = i * 37 % 91; mix(pack(a, 90, o)); mix(o[5]); mix(heap(a, 90)); mix(shell(a, 90)); for (i = 0; i < 90; i++) mix(a[i]); q = 0; mix(scan("one two  three\nfour\n\n five ", &q)); mix(q); for (i = 0; i < 20; i++) mix(two(i)); }
    { unsigned char p[60]; for (j = 0; j < 20; j++) { for (i = 0; i < 59; i++) p[i] = 1 + (i * (j + 3) + j) % 6; p[59] = 0; mix(dispatch(p)); } } show("loops");
    return 0;
}
