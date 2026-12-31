// Patterns the "tidy" part of the dataflow optimizer rewrites (GPUCC_OPT2 bits 29-31, and bit 17 for the constants): constants the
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
NOINLINE int addc(int x) { unsigned c = 1000; return (int)(c + (unsigned)x); }
NOINLINE long orc(long x) { long c = 0x70; return c | x; }
NOINLINE unsigned xorc(unsigned x) { unsigned c = 0xFFFFFFFFu; return c ^ x; }
NOINLINE long mul16(unsigned long x) { return (long)(x * 16); }
NOINLINE long mulneg(unsigned long x) { return (long)(x * -8L); }
NOINLINE long mulbig(unsigned long x) { return (long)(x * 0x40000000L); }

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

// ---- copies: a value computed in the accumulator and moved to where it is used ----
typedef struct Node { struct Node* next; long key; int cnt; unsigned char tag; short h; } Node;
NOINLINE long coal1(Node* p, long v) { p->key = (long)((unsigned long)v + 3); p->cnt = (int)v; p->tag = 7; p->h = (short)(v >> 2); return p->key - p->cnt; }
NOINLINE long coal2(Node* p) { long s = 0; while (p) { s += p->key * 3 + p->cnt; if (p->tag & 1) s ^= p->h; p = p->next; } return s; }
NOINLINE long coal3(long* a, long i, long j) { long* q = a + i; long* r = q + j; *q += 5; *r -= *q; return r[-1] + q[1]; }
NOINLINE long coal4(unsigned long a, unsigned long b, long c) { unsigned long t = a + 8; unsigned long u = t; t = b; if (c > 0) u -= 16; return (long)(u * 2 + t); }
NOINLINE long coal5(Node* p, int k) { Node* q = p + k; q->key += k; (q + 1)->key -= q->key; return (q - p) + q[1].key; }

// ---- pointer differences: exact division by the element size ----
typedef struct { char c[3]; } S3;   typedef struct { long a, b, c; } S24;   typedef struct { int a[10]; } S40;
typedef struct { char c[7]; } S7;   typedef struct { short s[50]; } S100;  typedef struct { long a[7]; } S56;
NOINLINE long pd1(const char* p, const char* q) { return p - q; }
NOINLINE long pd2(const short* p, const short* q) { return p - q; }
NOINLINE long pd16(const TV* p, const TV* q) { return p - q; }
NOINLINE long pd3(const S3* p, const S3* q) { return p - q; }
NOINLINE long pd7(const S7* p, const S7* q) { return p - q; }
NOINLINE long pd24(const S24* p, const S24* q) { return p - q; }
NOINLINE long pd40(const S40* p, const S40* q) { return p - q; }
NOINLINE long pd56(const S56* p, const S56* q) { return (p - q) * 3 + (q - p); }
NOINLINE long pd100(const S100* p, const S100* q) { return p - q; }
NOINLINE int pdint(const TV* top, const TV* func) { return (int)(top - func) - 1; }

// ---- dense switches: jump tables ----
NOINLINE int sw_dense(int x) {
    switch (x) { case 0: return 10; case 1: return 31; case 2: return 12; case 3: return 53; case 4: return 14;
                 case 5: return 75; case 6: return 16; case 7: return 97; case 8: return 18; case 9: return 2; default: return -1; }
}
NOINLINE int sw_holes(long x) {       // holes, negative minimum, no default, fall through
    int r = 1;
    switch (x) { case -3: r += 2; case -2: r *= 3; break; case 0: r = 40; break; case 2: case 3: r -= 9; break;
                 case 7: r = 70; case 8: r += 8; break; case 11: return 110; }
    return r;
}
NOINLINE int sw_five(unsigned char c) {
    switch (c) { case 'a': return 1; case 'c': return 2; case 'e': return 3; case 'g': return 4; case 'h': return 5; }
    return 0;
}
NOINLINE long sw_min(int x) {         // lowest case value is INT_MIN: the bias does not fit a negated immediate
    switch (x) { case -2147483647 - 1: return 1; case -2147483647: return 2; case -2147483646: return 3;
                 case -2147483645: return 4; case -2147483644: return 5; default: return 6; }
}
NOINLINE long sw_wide(long x) {       // 64-bit selector: values outside int must reach the default
    switch (x) { case 1: return 11; case 2: return 22; case 3: return 33; case 4: return 44; case 5: return 55; case 6: return 66; }
    return x == 0x100000002L ? -2 : -1;
}
NOINLINE int sw_sparse(int x) {       // too sparse for a table
    switch (x) { case 1: return 1; case 100: return 2; case 1000: return 3; case 10000: return 4;
                 case 100000: return 5; case 1000000: return 6; case -5: return 7; case 77: return 8; default: return 0; }
}
NOINLINE int sw_nested(int a, int b) {
    int r = 0;
    for (int i = 0; i < 3; i++) {
        switch (a + i) {
            case 0: r += 1; break;
            case 1: switch (b) { case 0: r += 10; break; case 1: r += 20; continue; case 2: r += 30; break;
                                 case 3: case 4: r += 40; break; case 5: r += 50; break; default: r += 60; }
                    r += 100; break;
            case 2: r += 2; continue;
            case 3: r += 3;
            case 4: r += 4; break;
            case 5: goto out;
            default: r += 7;
        }
        r *= 2;
    }
out:
    return r;
}
// a small interpreter: the shape of the dispatch loops this is for
NOINLINE long sw_vm(const unsigned char* code, int n, unsigned long acc) {
    unsigned long st[8]; int sp = 0;
    for (int pc = 0; pc < n; pc++) {
        switch (code[pc] & 15) {
            case 0: acc += 1; break;
            case 1: acc -= 3; break;
            case 2: acc *= 5; break;
            case 3: acc ^= acc >> 3; break;
            case 4: if (sp < 8) st[sp++] = acc; break;
            case 5: if (sp > 0) acc += st[--sp]; break;
            case 6: acc = -acc; break;
            case 7: if (acc & 1) pc++; break;
            case 8: acc |= 0x100; break;
            case 9: acc &= ~0x30UL; break;
            case 10: acc += pc; break;
            case 11: acc <<= 1; break;
            case 13: acc += sp; break;
            default: acc += 1000; break;
        }
    }
    return (long)acc;
}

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
    RUN1(geta, (unsigned long)geta((Instruction)a))
    RUN1(getk, (unsigned long)getk((Instruction)a))
    RUN2(seta, (unsigned long)seta((Instruction)a, (int)b))
    RUN1(idx, idx(tv, (Instruction)a) - tv)

    RUN1(negc, (unsigned long)negc(a))
    RUN1(notc, (unsigned long)notc((unsigned long)a))
    RUN1(notc32, (unsigned long)notc32((unsigned)a))
    RUN1(addc, (unsigned long)addc((int)a))
    RUN1(orc, (unsigned long)orc(a))
    RUN1(xorc, (unsigned long)xorc((unsigned)a))
    RUN1(mul16, (unsigned long)mul16(a))
    RUN1(mulneg, (unsigned long)mulneg(a))
    RUN1(mulbig, (unsigned long)mulbig(a))
    RUN2(andand, (unsigned long)andand((int)a, (int)b, (int)(a ^ b) & 1) + andand((int)b, (int)a, 0))
    RUN2(oror, (unsigned long)oror(a, b, (unsigned)a))
    RUN1(notnot, (tv[0].tt = (unsigned char)a, notnot(tv)))

    RUN2(notnot2, (unsigned long)notnot2(a, b))
    RUN2(boolval, (unsigned long)boolval(a, b, (int)(a & 1)))
    RUN2(booluse, (unsigned long)booluse((unsigned)a, (unsigned)b))
    RUN2(boolsel, (unsigned long)boolsel((int)a, (int)b, 5, 6))
    RUN2(boolsel2, (unsigned long)boolsel2((double)a, (double)b))
    RUN2(trap, (unsigned long)trap((int)a, (int)b))
    RUN2(signs, (unsigned long)signs((int)a, b))
    RUN2(chain, (unsigned long)chain((int)a, (int)b))
    RUN1(cmpcopy, (unsigned long)cmpcopy(a))
    RUN1(ub, (unsigned long)ub(bytes, (int)(a & 63)))
    RUN1(ext1, (unsigned long)ext1((unsigned char)a))
    RUN2(ext2, (unsigned long)ext2((unsigned short)a, (int)b))
    RUN1(ext3, (unsigned long)ext3((unsigned long)a))
    RUN1(ext4, (unsigned long)ext4((unsigned)a))
    RUN1(ext5, (unsigned long)ext5(a))
    RUN2(ext6, (unsigned long)ext6((unsigned)a, (unsigned)b))
    RUN1(ext7, (unsigned long)ext7((int)a))
    RUN2(tblidx, (unsigned long)tblidx(tab, (unsigned char)a, (signed char)b))
    RUN1(sw_dense, (unsigned long)sw_dense((int)a) + sw_dense((int)(a & 15) - 3))
    RUN1(sw_holes, (unsigned long)sw_holes(a) + 3 * sw_holes((a & 31) - 8))
    RUN1(sw_five, (unsigned long)sw_five((unsigned char)a) + sw_five((unsigned char)('a' + (a & 15))))
    RUN1(sw_min, (unsigned long)sw_min((int)a) + 7 * sw_min((int)(-2147483647 - 1 + (a & 7))))
    RUN1(sw_wide, (unsigned long)sw_wide(a) + sw_wide((long)((unsigned long)a + 0x100000000UL)) + sw_wide(a & 7))
    RUN1(sw_sparse, (unsigned long)sw_sparse((int)a) + sw_sparse((int)((unsigned)a * 100u)))
    RUN2(sw_nested, (unsigned long)sw_nested((int)(a & 7) - 1, (int)(b & 7) - 1))
    RUN1(sw_vm, (unsigned long)sw_vm(bytes, 64, a) + sw_vm(bytes + (a & 15), 40, a))
    {
        static Node nd[40]; static long la[64];
        h = 14695981039346656037UL;
        for (int i = 0; i < 40; i++) { nd[i].next = (i % 7 == 6) ? 0 : &nd[(i * 3 + 1) % 40 > i ? (i * 3 + 1) % 40 : i + 1 < 40 ? i + 1 : 0]; if (nd[i].next == &nd[0]) nd[i].next = 0; }
        for (int i = 0; i < NE; i++) {
            long a = (long)(edge[i] + sink) >> 8;
            unsigned long r = (unsigned long)coal1(&nd[i % 40], a);
            for (int j = 0; j < 64; j++) la[j] = (long)((unsigned long)a * (j + 1) + j) >> 8;
            r += 3UL * coal2(&nd[(i * 5) % 40]) + 5UL * coal3(la + 8, i % 9, (i * 3) % 11) + 7UL * coal4(a, a >> 3, a & 3 ? 1 : -1)
               + 11UL * coal5(nd + 2, i % 30);
            h = (h ^ (unsigned long)r) * 1099511628211UL;
        }
        printf("coalesce %lu\n", h);
    }
    {
        static char arena[1 << 16];
        static const int at[] = { 0, 1, 2, 5, 17, 100, 255, 256, 300, 511 };
        h = 14695981039346656037UL;
        for (int i = 0; i < 10; i++) for (int j = 0; j < 10; j++) {
            int x = at[i] + (int)sink, y = at[j] + (int)sink;
            unsigned long r = (unsigned long)pd1(arena + x, arena + y) + 3 * pd2((short*)arena + x, (short*)arena + y)
                   + 5 * pd16((TV*)arena + x, (TV*)arena + y) + 7 * pd3((S3*)arena + x, (S3*)arena + y)
                   + 11 * pd7((S7*)arena + x, (S7*)arena + y) + 13 * pd24((S24*)arena + x, (S24*)arena + y)
                   + 17 * pd40((S40*)arena + x, (S40*)arena + y) + 19 * pd56((S56*)arena + x, (S56*)arena + y)
                   + 23 * pd100((S100*)arena + x, (S100*)arena + y) + 29 * pdint((TV*)arena + x, (TV*)arena + y);
            h = (h ^ (unsigned long)r) * 1099511628211UL;
        }
        printf("ptrdiff %lu\n", h);
    }
    return 0;
}
