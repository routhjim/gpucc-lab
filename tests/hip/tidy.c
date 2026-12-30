// Patterns the "tidy" part of the dataflow optimizer rewrites (GPUCC_OPT2 bits 29-31): constants the
// code generator computes at run time, branches on materialised booleans, extensions and masks of
// values that are already small. Prints "name checksum" lines; compared with a gcc build.
#include <stdio.h>
#include <stdint.h>

typedef unsigned int Instruction;
typedef struct { long v; unsigned char tt; } TV;
#define MASK1(n,p) ((~((~(Instruction)0)<<(n)))<<(p))
#define MASK0(n,p) (~MASK1(n,p))
#define NOINLINE __attribute__((noinline))

static const long long edge[] = { 0, 1, -1, 2, 3, 7, 8, 127, 128, 255, 256, 257, 32767, 32768, 65535, 65536,
    0x7FFFFFFFLL, 0x80000000LL, 0xFFFFFFFFLL, 0x100000000LL, -2, -128, -129, -32768, -65536,
    -0x7FFFFFFFLL - 1, 0x7FFFFFFFFFFFFFFFLL, -0x7FFFFFFFFFFFFFFFLL - 1, 0x123456789ABCDEFLL, 0x00FF00FF00FF00FFLL };
#define NE ((int)(sizeof edge / sizeof edge[0]))

// ---- constants folded late ----
NOINLINE int geta(Instruction i) { return (int)((i >> 7) & MASK1(8,0)); }
NOINLINE int getk(Instruction i) { return (int)((i >> 15) & MASK1(1,0)); }
NOINLINE Instruction seta(Instruction i, int a) { return (i & MASK0(8,7)) | (((Instruction)a << 7) & MASK1(8,7)); }
NOINLINE TV* idx(TV* base, Instruction i) { return base + ((i >> 16) & MASK1(8,0)); }
NOINLINE long negc(long x) { long m = -(long)16; return x & m; }
NOINLINE unsigned long notc(unsigned long x) { return x ^ ~(unsigned long)0xF0; }
NOINLINE unsigned notc32(unsigned x) { return (~(unsigned)0 << 4) | (x & ~(~0u << 3)); }
NOINLINE int addc(int x) { int c = 1000; return c + x; }
NOINLINE long orc(long x) { long c = 0x70; return c | x; }
NOINLINE unsigned xorc(unsigned x) { unsigned c = 0xFFFFFFFFu; return c ^ x; }
NOINLINE long mul16(long x) { return x * 16; }
NOINLINE long mulneg(long x) { return x * -8; }
NOINLINE long mulbig(long x) { return x * 0x40000000L; }

// ---- booleans ----
NOINLINE int andand(int a, int b, int c) { if (a > 1 && b != 0 && !c) return 1; return 2; }
NOINLINE int oror(long a, long b, unsigned c) { if (a < b || !b || c > 5u) return 3; return 4; }
NOINLINE int notnot(TV* t) { if (!(t->tt == 3)) return 5; return 6; }
NOINLINE int notnot2(long a, long b) { return !!(a < b) + 2 * !(a == b) + 4 * !!!(a > b); }
NOINLINE int boolval(long a, long b, int c) { int r = (a < b); if (r != c) return 7; return r + 9; }
NOINLINE int booluse(unsigned a, unsigned b) { int r = a >= b; int s = 0; if (r) s += 10; if (!r) s += 100; return s + r; }
NOINLINE int boolsel(int a, int b, int x, int y) { return (a <= b) ? x : y; }
NOINLINE int boolsel2(double a, double b) { return !(a < b) ? 11 : 22; }
NOINLINE int trap(int t, int u) { int n = 0; if (t) n += 1; if (!u) n += 2; if (t && u) n += 4; if (t || u) n += 8; return n; }
NOINLINE int signs(int a, long b) { int n = 0; if (a < 0) n |= 1; if (a > 0) n |= 2; if (b <= 0) n |= 4; if ((long)a >= b) n |= 8; return n; }
NOINLINE int chain(int a, int b) { return ((a == b) == (a < 0)) != (b > 3); }
NOINLINE long cmpcopy(long a) { long lim = a; if (lim > 100) return lim - 100; if (lim == -1) return 77; return a; }

// ---- extensions and masks of small values ----
NOINLINE unsigned char ub(const unsigned char* p, int i) { return p[i] & 0x3f; }
NOINLINE long ext1(unsigned char c) { int x = c; long y = x; return y * 3; }
NOINLINE long ext2(unsigned short c, int k) { int x = c & 0xFFF; return (long)x + (long)(short)x + k; }
NOINLINE long ext3(unsigned long v) { int x = (int)(v >> 40); unsigned char y = (unsigned char)(v >> 60); return (long)x + y; }
NOINLINE long ext4(unsigned v) { int x = (int)(v >> 1); int y = (int)(v >> 0); return (long)x - (long)y; }
NOINLINE long ext5(long v) { int x = (int)(v & 0x7FFFFFFF); int y = (int)(v & 0xFFFFFFFFL); return (long)x ^ (long)y; }
NOINLINE unsigned ext6(unsigned a, unsigned b) { unsigned char x = (unsigned char)a; unsigned short y = (unsigned short)b; return (unsigned)(unsigned char)(x | 0x100) + (unsigned short)(y ^ x) + ((x & y) & 0xFF); }
NOINLINE long ext7(int a) { long r = (a & 0xFF) | 0x80000000u; return r + (long)(int)r; }
NOINLINE int tblidx(const int* t, unsigned char c, signed char d) { return t[c] + t[(c >> 1) & 127] + t[d & 15]; }

int main(void) {
    volatile long long sink = 0;
    unsigned long h;
    static TV tv[300]; static int tab[256]; static unsigned char bytes[64];
    for (int i = 0; i < 256; i++) tab[i] = i * 7919 - 1000;
    for (int i = 0; i < 64; i++) bytes[i] = (unsigned char)(i * 37 + 200);
#define RUN1(name, expr) h = 14695981039346656037UL; for (int i = 0; i < NE; i++) { long long a = edge[i] + sink; \
        h = (h ^ (unsigned long)(long long)(expr)) * 1099511628211UL; } printf(#name " %lu\n", h);
#define RUN2(name, expr) h = 14695981039346656037UL; for (int i = 0; i < NE; i++) for (int j = 0; j < NE; j++) { \
        long long a = edge[i] + sink, b = edge[j] + sink; h = (h ^ (unsigned long)(long long)(expr)) * 1099511628211UL; } printf(#name " %lu\n", h);
    RUN1(geta, geta((Instruction)a))
    RUN1(getk, getk((Instruction)a))
    RUN2(seta, seta((Instruction)a, (int)b))
    RUN1(idx, idx(tv, (Instruction)a) - tv)
    RUN1(negc, negc(a))
    RUN1(notc, notc((unsigned long)a))
    RUN1(notc32, notc32((unsigned)a))
    RUN1(addc, addc((int)a))
    RUN1(orc, orc(a))
    RUN1(xorc, xorc((unsigned)a))
    RUN1(mul16, mul16(a))
    RUN1(mulneg, mulneg(a))
    RUN1(mulbig, mulbig(a))
    RUN2(andand, andand((int)a, (int)b, (int)(a ^ b) & 1) + andand((int)b, (int)a, 0))
    RUN2(oror, oror(a, b, (unsigned)a))
    RUN1(notnot, (tv[0].tt = (unsigned char)a, notnot(tv)))
    RUN2(notnot2, notnot2(a, b))
    RUN2(boolval, boolval(a, b, (int)(a & 1)))
    RUN2(booluse, booluse((unsigned)a, (unsigned)b))
    RUN2(boolsel, boolsel((int)a, (int)b, 5, 6))
    RUN2(boolsel2, boolsel2((double)a, (double)b))
    RUN2(trap, trap((int)a, (int)b))
    RUN2(signs, signs((int)a, b))
    RUN2(chain, chain((int)a, (int)b))
    RUN1(cmpcopy, cmpcopy(a))
    RUN1(ub, ub(bytes, (int)(a & 63)))
    RUN1(ext1, ext1((unsigned char)a))
    RUN2(ext2, ext2((unsigned short)a, (int)b))
    RUN1(ext3, ext3((unsigned long)a))
    RUN1(ext4, ext4((unsigned)a))
    RUN1(ext5, ext5(a))
    RUN2(ext6, ext6((unsigned)a, (unsigned)b))
    RUN1(ext7, ext7((int)a))
    RUN2(tblidx, tblidx(tab, (unsigned char)a, (signed char)b))
    return 0;
}
