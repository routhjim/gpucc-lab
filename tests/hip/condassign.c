// An assignment that may not run (behind && and ||, in ?:) does not make the variable a known constant.
#include <stdio.h>
static int sq(int x) { return x * x; }
static int pick(int k, int v) { return k == 5 ? v + 1 : v - 1; }
#define NI __attribute__((noinline))
NI int f1(int a) { int b = 7, c; (c = a) && (b = 5); return sq(b) + c; }
NI int f2(int a) { int b = 7, r; r = (a = a - 1) || (b = 5); return sq(b) + r; }
NI int f3(int a) { int b = 7, c; if ((c = a) && (b = 5)) c += 2; return sq(b) + c; }
NI int f4(int a) { int b = 7, c; (c = a) ? (b = 5) : (b = 6); return sq(b) + c; }
NI int f5(int a) { int b = 7, c; (c = a) ? (b = 5) : 0; return pick(b, c); }
NI int f6(int a, int d) { int b = 7, c; (c = a) && (d = 3) && (b = 5); return sq(b) + sq(d) + c; }
NI int f7(int a, int d) { int b = 7, c; ((c = a) || (b = 5)) && (d = 2); return sq(b) + sq(d) + c; }
NI int f8(int a) { int b = 7; a && (b = 5); return sq(b); }
NI int f9(int a) { int b = 7, c; while ((c = a) && (b = 5) && a--) ; return pick(b, c); }
NI int g1(int a) { int b = 7, c; (c = a) && (b += 1); return sq(b) + c; }
NI int g2(int a) { int b = 7, c; (c = a) && (b &= 0); return sq(b) + c; }
NI int g3(int a) { int b = 7, c; (c = a) && (b++, b = 5); return sq(b) + c; }
NI int g4(int a) { int b = 7, c = 1; c && (b = 5); return sq(b) + a; }
NI int g5(int a) { int b = 7, c = 0; c && (b = 5); return sq(b) + a; }
NI int g6(int a) { int b = 7, c; c = (b = a) && (b = 5); return sq(b) + c; }
NI int g7(int a) { int b; (b = 4, a) && (b = 5); return sq(b); }
int main(void) {
  for (int a = 0; a < 3; a++) printf("%d %d %d %d %d %d %d %d %d | %d %d %d %d %d %d %d\n", f1(a), f2(a), f3(a), f4(a), f5(a), f6(a, 9), f7(a, 9), f8(a), f9(a), g1(a), g2(a), g3(a), g4(a), g5(a), g6(a), g7(a));
  return 0;
}
