/* Arguments of inlined helpers: what an assignment that may not have run leaves behind. */
#include <stdio.h>
static int sq(int x) { return x * x; }
static int pick(int k, int a, int b) { if (k == 5) return a; return b + k; }
#define NI __attribute__((noinline))
NI int f1(int a) { int b = 7, c; (c = a) && (b = 5); return sq(b) + c; }
NI int f2(int a) { int b = 7, c; (c = a) || (b = 5); return sq(b) + c; }
NI int f3(int a) { int b = 7; a && (b = 5); return sq(b); }
NI int f4(int a) { int b = 7, c, d = 1; (c = a + 1) && (d = a) && (b = 5); return sq(b) + c * d; }
NI int f5(int a) { int b = 7, c; if ((c = a) && (b = 5)) return sq(b); return sq(b) + 100 * c; }
NI int f6(int a) { int b = 7, c; c = (c = a) ? (b = 5) : 2; return sq(b) + c; }
NI int f7(int a) { int b = 7, c = 0; (a++, c = a) && (b = 5, 1); return pick(b, 10, 20) + c; }
NI int f8(int a, int *p) { int b = 7; (*p = a) && (b = 5); return sq(b); }
NI int f9(int a) { int b = 7, c; int r = (c = a) && (b = 5); return sq(b) + r; }
NI int g1(int a) { int b = 7, c; ((c = a)) && ((b = 5)); return sq(b) + c; }
NI int g2(int a) { int b = 7, c; !(c = a) && (b = 5); return sq(b) + c; }
NI int g3(int a) { int b = 7, c; (c = a) && (b = 5) || (b = 6); return sq(b) + c; }
NI int g4(int a) { int b = 7, c; (c = a) && (b += 5); return sq(b) + c; }
NI int g5(int a) { int b = 7, c; (c = a) && b++; return sq(b) + c; }
NI int g6(int a) { int b = 7, c; for (int i = 0; i < 3; i++) { (c = a + i) && (b = i); a += sq(b); } return a; }
NI int g7(int a) { int b = 7, c; (c += 0, c = a) ? (void)(b = 5) : (void)0; return sq(b) + c; }
NI int g8(int a) { int b; (b = a) && (b = 5); return sq(b) + b; }
NI int g9(int a) { int b = 7, c; (c = a) && ({ b = 5; 1; }); return sq(b) + c; }
NI int h1(int a) { int b = 7, c; while ((c = a) && (b = 5)) a--; return sq(b) + c; }
NI int h2(int a) { int b = 7, c; do { if ((c = a) || (b = 4)) a = 0; } while (c); return sq(b) + c; }
int main(void) { int q; for (int a = -1; a < 3; a++) { printf("%d %d %d %d %d %d %d %d %d\n", f1(a), f2(a), f3(a), f4(a), f5(a), f6(a), f7(a), f8(a, &q), f9(a)); printf("%d %d %d %d %d %d %d %d %d\n", g1(a), g2(a), g3(a), g4(a), g5(a), g6(a), g7(a), g8(a), g9(a)); if (a >= 0) printf("%d %d\n", h1(a), h2(a)); } return 0; }
