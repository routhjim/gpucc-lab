/* __builtin_expect: the unlikely arm of an `if` is placed behind the function. Every shape of arm
   (plain, with else, nested, with loops, switches, gotos in and out, returns, calls) must still do
   what it says, whichever way the condition goes. Compared with gcc by tests/hip/regress.sh. */
#include <stdio.h>
#include <stdlib.h>
#define likely(x)   __builtin_expect(!!(x), 1)
#define unlikely(x) __builtin_expect(!!(x), 0)
#define NOINL __attribute__((noinline))
static int sink;
NOINL static void note(int x) { sink = sink * 31 + x; }
NOINL static int f1(int a, int b) { if (unlikely(a > b)) { note(a); a = b - 1; } return a + b; }
NOINL static int f2(int a, int b) { if (likely(a <= b)) a += 3; else { note(b); a -= 7; } return a * b; }
NOINL static int f3(int a, int b) { if (unlikely(a == b)) { note(1); b++; } else { a += 2; } return a - b; }
NOINL static int f4(int a) { if (!likely(a)) { note(4); return -1; } return a + 1; }
NOINL static int f5(const int *p, int n) {
    int s = 0, i;
    for (i = 0; i < n; i++) {
        if (unlikely(p[i] < 0)) { int j; for (j = 0; j < 3; j++) s -= p[i] * j; note(s); continue; }
        if (likely(p[i] != 7)) s += p[i]; else { s ^= 0x55; if (unlikely(s > 1000)) { note(-s); break; } }
    }
    return s;
}
NOINL static int f6(int a, int b) {
    int r = 0;
    if (unlikely(a < 0)) { if (unlikely(b < 0)) { r = 1; goto out; } r = 2; if (b == 5) goto mid; r += 10; }
    r += a;
    if (likely(b > 0)) { mid: r += 100; } else { r -= 100; if (a == 3) goto mid; }
out:
    return r * 3 + b;
}
NOINL static int f7(int a, int k) {
    if (unlikely(a > 90)) {
        switch (k) { case 0: a += 1; break; case 1: a += 20; break; case 2: a -= 5; break; case 3: a *= 2; break; case 4: a ^= 9; break; case 5: return -a; default: a = 0; }
        note(a);
    }
    return a + k;
}
NOINL static long f8(long x, long y) { return (unlikely(x > y) ? x - y : y - x) + (likely(x) ? 1 : 2); }
NOINL static int f9(int a, int b, int c) {
    if (unlikely(a)) { if (likely(b)) { c += 1; } else { c += 2; note(c); } c *= 3; }
    else if (unlikely(b)) c -= 4;
    else if (likely(c > 0)) c += 5; else { c = -c; note(c); }
    return c;
}
NOINL static int f10(int n) { int s = 0; while (n-- > 0) { if (unlikely((n & 15) == 3)) { s += n; if (unlikely(n == 19)) return s - 1000; } s++; } if (unlikely(s == 0)) s = 42; return s; }
NOINL static int f11(int a) { if (unlikely(a == 1)) note(11); if (likely(a != 2)) note(12); if (unlikely(a == 3)) { } if (__builtin_expect(a, 0) && a > 5) note(13); return sink; }
NOINL static double f12(double x, int a) { if (unlikely(a)) { x = x * 2.5 + a; note((int)x); } else x -= 1.0; return x; }
NOINL static int f13(int a) { do { if (unlikely(a > 5)) { a -= 3; continue; } a += 1; } while (unlikely(a > 5)); return a; }
NOINL static int f14(int a, int b) { if (__builtin_expect(a == b, 1)) return 1; if (__builtin_expect(a < b, 0)) { note(a); return 2; } if ((__builtin_expect((a > b + 10), 0))) return 3; return 4; }
struct big { int v[8]; };
NOINL static struct big f15(int a) { struct big r = {{0}}; int i; if (unlikely(a & 1)) { for (i = 0; i < 8; i++) r.v[i] = a * i; note(r.v[7]); } else if (likely(a & 2)) r.v[1] = a; else r.v[2] = -a; return r; }
int main(void) {
    static const int P[12] = {1, 2, -3, 7, 5, 7, 900, 7, -1, 4, 7, 3};
    int a, b, c; long t = 0;
    for (a = -3; a < 8; a++) for (b = -3; b < 8; b++) { t = t * 7 + f1(a, b); t += f2(a, b) * 3; t += f3(a, b) * 5; t += f6(a, b); t += f14(a, b); t += f8(a, b); }
    printf("t %ld %d\n", t, sink);
    for (a = -2; a < 4; a++) printf("f4 %d %d\n", a, f4(a));
    for (a = 0; a <= 12; a++) printf("f5 %d %d\n", a, f5(P, a));
    for (a = 85; a < 95; a++) for (b = 0; b < 7; b++) t = t * 3 + f7(a, b);
    printf("f7 %ld %d\n", t, sink);
    for (a = 0; a < 2; a++) for (b = 0; b < 2; b++) for (c = -2; c < 3; c++) printf("f9 %d\n", f9(a, b, c));
    for (a = 0; a < 40; a += 3) printf("f10 %d\n", f10(a));
    for (a = 0; a < 8; a++) { double d1, d2; b = f11(a); c = f13(a); d1 = f12(1.5 * a, a & 1); d2 = f12(-a, 0); printf("f11 %d f13 %d f12 %.3f %.3f\n", b, c, d1, d2); }
    for (a = 0; a < 5; a++) { struct big r = f15(a); b = sink; printf("f15 %d %d %d %d\n", r.v[1], r.v[2], r.v[7], b); }
    return 0;
}
