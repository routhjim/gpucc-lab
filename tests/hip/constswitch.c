// `switch` on a constant: only the chosen case is compiled. What it falls through to belongs to it, and forms whose
// other cases are needed all the same. The first three are the reduced programs of tests/hip/fuzz_ranges.py, seeds 91, 5, 99.
#include <stdio.h>
#include <string.h>
typedef unsigned long u64; typedef unsigned u32; typedef unsigned char u8;
#define NI __attribute__((noinline))
static long n; static void p(const char* s, long v) { printf("%s %ld\n", s, v); }
NI static long note(long x) { n = n * 3 + x; return x + 1; }
NI static u64 s91(u64 a) { u32 v = 11; switch (0) { case 0: { switch (0) { case 0: { if (a == 5) return 77; } case 2: { v = 10; } } } break; } return v; }
NI static u64 s5(u64 a) { int v = 11; switch (0 * 1) { case 0: { } if (a == 4) { return 1; } default: { v = 10; } } return v; }
NI static u64 s99(u64 a) { int v = 11; switch (0) { case 0: { switch (0) { case 0: { switch (1 & 7) { return a; } } default: { v = 10; } } } break; } return v; }
// a conditional break / continue / goto, then a fall-through; loops around and inside
NI static int cbreak(int a) { int v = 1; switch (3) { case 1: v = 100; break; case 3: if (a > 2) break; v = 5; case 4: v += 10; break; default: v = 99; } return v; }
NI static int cbreak2(int a) { int v = 1; switch (2) { case 2: { if (a & 1) { v = 7; break; } } case 5: v += 2; case 6: { v *= 3; if (a & 2) break; v++; } case 7: v += 100; } return v; }
NI static int cont(int a) { int s = 0; for (int i = 0; i < 6; i++) { switch (sizeof(int)) { case 8: s += 1000; case 4: if (i == a) continue; s += i; case 2: s += 10; } s += 100; } return s; }
NI static int gout(int a) { int v = 0; switch (1) { case 1: if (a) goto out; v = 3; case 2: v += 4; } v += 50; out: return v; }
NI static int inloop(int a) { int v = 0; switch (1) { case 1: while (1) { if (a-- <= 0) break; v += 2; } case 2: do { v++; if (v > 9) break; } while (v < 6); case 3: for (;;) { return v; } } return -1; }
NI static int both(int a) { switch (1) { case 1: if (a) return 1; else return 2; case 2: note(9); } return 3; }
NI static int nestlive(int a) { int v = 0; switch (1) { case 1: switch (a) { case 0: v = 1; break; case 1: v = 2; default: v += 3; } case 2: v += 10; } return v; }
// what is known about a local after a conditional break
NI static int known(int a) { int v = 1; switch (1) { case 1: if (a) break; v = 2; } if (v == 2) return 20; return v; }
NI static int known2(int a) { int v = 1, w = 0; switch (1) { case 1: v = 4; if (a) break; v = 2; case 2: w = v; } return v * 10 + w; }
// labels in blocks, declarations in front of the chosen case, goto into a case that is not chosen, statements without braces
NI static int duff(int a) { int v = 0, i = a; switch (2) { case 0: do { v += 1; case 3: v += 10; case 2: v += 100; case 1: v += 1000; } while (--i > 0); } return v; }
NI static int inif(int a) { int v = 0; switch (7) { case 1: if (a) { v = 1; case 7: v += 2; } else { v = 50; } v += 4; } return v; }
NI static int decl(int a) { switch (1) { int t; int u[2]; case 0: t = 3; case 1: t = a; u[1] = t + 1; return t + u[1]; } return 0; }
NI static int decl2(int a) { switch (2) { case 1:; int t = 9; note(t); case 2: t = a * 2; return t; } return 0; }
NI static int into(int a) { int v = 0; if (a) goto L; switch (1) { case 0: L: v += 5; case 1: v += 1; } return v; }
NI static int backin(int a) { int v = 0; switch (1) { case 0: again: v += 5; break; case 1: v += 1; } if (v < a) goto again; return v; }
// constants of other types: the case value is converted to the type of the controlling expression
NI static int uns(void) { int r = 0; switch (0xFFFFFFFFu) { case -1: r = 1; break; default: r = 2; } switch ((u8)300) { case 44: r += 10; break; case 300: r += 20; } switch (1ull << 40) { case 0: r += 100; break; case 1ull << 40: r += 200; } switch (-1) { case 0xFFFFFFFF: r += 1000; break; default: r += 2000; } return r; }
NI static int unsv(u32 u, int i, u64 l, u8 c) { int r = 0; switch (u) { case -1: r = 1; break; case 5: r = 3; break; default: r = 2; } switch (i) { case 0xFFFFFFFF: r += 10; break; case 0x80000000: r += 20; break; default: r += 30; }
    switch (l) { case -1: r += 100; break; case 0xFFFFFFFFul: r += 200; break; default: r += 300; } switch (c) { case 255: r += 1000; break; case -1: r += 2000; break; default: r += 3000; } return r; }
NI static int empt(u32 u, int i) { int r = 0; switch (u) { case -1 ... 1: r = 1; break; case 2 ... 4: r = 2; } switch (i) { case -1 ... 1: r += 10; break; case 2 ... 4: r += 20; } switch ((u32)1) { case -1 ... 1: r += 100; } switch (1) { case -1 ... 1: r += 1000; } return r; }
NI static int unsd(u32 u) { switch (u) { case -1: return 1; case -2: return 2; case -3: return 3; case -4: return 4; case 0: return 5; case 1: return 6; case 2: return 7; case 0x80000000: return 8; case 0x7fffffff: return 9; } return 0; }
NI static int none(int a) { int v = a; switch (9) { case 1: v = 1; break; case 2: v = 2; } switch (9) { } switch (4) { default: v += 1; case 1: v += 2; break; case 2: v = 0; } switch (5) { case 1 ... 4: v = -1; break; case 5 ... 9: if (v == 3) break; case 10: v += 1000; } return v; }
// a constant that comes from an inlined call or a local, and dead arms around case labels
static inline int width(int k, int x) { switch (k) { case 1: if (x < 0) return -1; case 2: x += 2; break; case 4: if (x == 7) break; x *= 4; default: x++; } return x; }
NI static int inl(int x) { const int k = 4; int r = 0; switch (k) { case 4: if (x > 5) break; r = 1; case 5: r += 2; } return r * 1000 + width(1, x) + width(2, x) * 3 + width(4, x) * 5 + width(8, x) * 7; }
NI static int deadif(int a) { int v = 0; switch (a) { case 0: v = 1; if (0) { case 1: v += 2; } if (1) { v += 8; } else { case 2: v += 16; } while (0) { case 3: v += 32; } v += 64; } return v; }
NI static int bare(int a) { int v = 0; switch (1) case 1: v = 3; switch (a) case 2: v += 4; switch (1) { case 0: ; case 1: ; } switch (1) { case 1: { } { if (a) break; } v = 9; case 8: ; } return v; }
int main(void) {
    for (int a = 0; a < 8; a++) {
        p("s91", s91(a)); p("s5", s5(a)); p("s99", s99(a)); p("cbreak", cbreak(a)); p("cbreak2", cbreak2(a)); p("cont", cont(a)); p("gout", gout(a)); p("inloop", inloop(a)); p("both", both(a));
        p("nestlive", nestlive(a)); p("known", known(a)); p("known2", known2(a)); p("duff", duff(a)); p("inif", inif(a)); p("decl", decl(a)); p("decl2", decl2(a)); p("into", into(a)); p("backin", backin(a));
        p("none", none(a)); p("inl", inl(a)); p("inl-", inl(-a)); p("deadif", deadif(a)); p("empt", empt(a - 2, a - 2)); p("bare", bare(a)); p("unsd", unsd(a - 4)); p("unsd2", unsd(0x80000000u - (a & 1)));
    }
    p("uns", uns()); p("unsv", unsv(-1, -1, -1, 255)); p("unsv", unsv(5, 0x80000000, 0xFFFFFFFFul, 3)); p("unsv", unsv(0, 0, 0, 0)); p("n", n); return 0;
}
