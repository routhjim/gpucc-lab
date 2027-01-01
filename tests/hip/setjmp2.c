// setjmp returns a second time after the stack below the frame has been used for other things: values pushed while an expression is evaluated, calls with arguments on the
// stack, arrays of variable length. Compared with gcc.
#include <setjmp.h>
#include <stdio.h>
#define NI __attribute__((noinline))
static jmp_buf jb, jc; static int thrown;
NI static long hop(long a) { if (a == 3 && !thrown++) longjmp(jb, 5); return a + 1; }
NI static long many(long a, long b, long c, long d, long e, long f, long g, long h, long i) { if (a == 2 && !thrown++) longjmp(jb, 6); return a + b * 2 + c * 3 + d * 4 + e * 5 + f * 6 + g * 7 + h * 8 + i * 9; }
NI static long temps(long x, long y, long z) { volatile long n = 1; int r = setjmp(jb); if (r) n += r; long s = n; for (long i = 0; i < 5; i++) s = (s + x) * ((y + i) * (z - hop(i) * (x ^ hop(i + 7)))) + hop(i) * 3; return s + n; }
NI static long stackargs(long x) { volatile long n = 2; int r = setjmp(jb); n += r; long s = 0; for (long i = 0; i < 4; i++) s += x * (i + many(i, x, n, 4, 5, 6, i * 3, hop(8), 9 - x)); return s ^ n; }
int x_dummy(int);
NI static long vla(int k) { volatile long n = 0; long *volatile q; if (_setjmp(jb)) return n + 100; long t[k]; for (int i = 0; i < k; i++) t[i] = i * k; q = t; n = q[k - 1] + (x_dummy(k), 0); return n + hop(3); }
int x_dummy(int k) { return k; }
NI static long nested(long a) { volatile long c = 0; int r = setjmp(jc); if (r) { c += r; if (c > 9) return c * a; } int q = setjmp(jb); if (q) longjmp(jc, q + (int)a); thrown = 0; return 7 * (a + (c - hop(3) * (a + hop(c)))); }
int main(void) {
  for (long i = 0; i < 4; i++) { thrown = 0; printf("%ld", temps(i, i * 3 + 1, 5 - i)); thrown = 0; printf(" %ld", stackargs(i + 1)); thrown = 0; printf(" %ld", vla((int)i + 2)); thrown = 0; printf(" %ld\n", nested(i + 1)); }
  return 0;
}
