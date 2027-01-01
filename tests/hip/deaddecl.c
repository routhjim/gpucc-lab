/* Declarations that control does not reach, in scope behind the next label. */
#include <stdio.h>
#define NI __attribute__((noinline))
NI int sw(int a) { switch (a) { case 1: a = 8; break; int z; case 2: z = a; a = z * 2; } return a; }
NI int first(int a) { switch (a) { int z; case 1: z = 5; a += z; break; default: z = a; a = z * 3; } return a; }
NI int out1(void) { int z0 = 4; goto out; int z; out: z = 1; return z + z0; }
NI int known(void) { const int q = 1; if (q) goto out; int z; out: z = 2; return z; }
NI int constif(void) { if (1) goto out; int z; out: z = 3; return z; }
NI int maybe(int q) { if (q) goto out; int z = 9; printf("z %d\n", z); out: z = q + 3; return z; }
NI int init(int a) { goto in; int z = a * 100, y[4] = {1, 2, 3, 4}; in: z = a; y[2] = z; return z + y[2]; }
NI int types(int a) { goto in; typedef struct { int k; char c[5]; } T; enum { E1 = 7, E2 }; struct loc { int t; long l; }; T t, u; struct loc w, *p; in: t.k = a; u = t; p = &w; p->t = u.k; p->l = E2; return p->t + (int)p->l + (int)sizeof(struct loc); }
NI int stat(void) { goto in; static int s = 5; extern int ext; in: s++; return s + ext; }
int ext = 100;
NI int shadow(int a) { int z = 50; { goto in; int z; in: z = a; a += z; } return a + z; }
NI int after_return(int a) { if (a > 3) { a--; goto l; return 0; int z; l: z = a; return z * 2; } return a; }
NI int loops(int n) { int s = 0; for (int i = 0; i < n; i++) { switch (i & 3) { case 0: s += 1; continue; int k; case 1: k = i; s += k; break; long m; default: m = i * 2L; k = (int)m; s += k; } } return s; }
NI int nested(int a) { switch (a) { case 1: return 1; int z; { int y; case 2: y = 6; z = y; a = z + y; } break; case 3: z = a; while (z < 9) { z++; if (z == 7) goto l; continue; int q; l: q = z * 10; a += q; } } return a; }
NI int expr(int a) { int r = ({ goto e; int z; e: z = a + 1; z; }); return r; }
NI int ptrs(int a) { void *t[2] = {&&x, &&y}; goto *t[a & 1]; int z, *p; x: p = &z; *p = 11; return z; y: z = 12; return z; }
NI int many(int a) { int b; switch (a) { case 0: return 7; int c, d; double f; float g; case 1: c = 1; d = 2; f = 1.5; g = 2.5f; b = (int)(c + d + f * 2 + g * 2); break; char s[8]; case 2: s[0] = 'a'; s[7] = 'b'; b = s[0] + s[7]; break; default: b = -1; } return b; }
extern int missing(void);                     /* never reached, no label behind it: must not need `missing` at the link */
NI int no_label(int a) { if (a) { return 1; int z = missing(); z++; } return 2; }
int main(void) {
  printf("%d %d %d\n", sw(1), sw(2), sw(3)); printf("%d %d\n", first(1), first(4)); printf("%d %d %d\n", out1(), known(), constif());
  printf("%d ", maybe(1)); printf("%d\n", maybe(0)); printf("%d %d\n", init(3), types(4)); printf("%d ", stat()); printf("%d\n", stat());
  printf("%d %d %d\n", shadow(2), after_return(9), after_return(1)); printf("%d\n", loops(20)); printf("%d %d %d\n", nested(1), nested(2), nested(3));
  printf("%d %d %d\n", expr(5), ptrs(0), ptrs(1)); printf("%d %d %d %d\n", many(0), many(1), many(2), many(3)); printf("%d %d\n", no_label(0), no_label(1));
  return 0;
}
