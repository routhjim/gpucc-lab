// Copies of 8 bytes into a local that is read in parts (gpu_ir_splitcopy.cuh), and what looks like one. The output must be gcc's.
#include <stdio.h>
#include <string.h>
typedef struct { int find; unsigned bits; } T;
typedef struct { short a, b; unsigned char c, d; unsigned short e; } Q;
typedef struct { float re, im; } C;
typedef struct { long x; T t; } N;
typedef struct { T a, b; } TT;
typedef union { struct { int lo, hi; } s; long l; double d; } U;
static T tab[16]; static Q qt[16]; static C ct[16]; static N nt[16]; static TT tt[16]; static U ut[16];
static volatile T vol = {5, 6};
static _Atomic long spin;
#define NI __attribute__((noinline))
NI long half(const T* p, const unsigned char* s, long n) { long v = 1; for (long i = 0; i < n; i++) { T const t = p[s[i]]; v += (v + t.bits) >> 3; v ^= t.find; } return v; }
NI long upper(const T* p, long i) { T t = p[i]; return t.bits * 3L; }
NI long lower(const T* p, long i) { T t = p[i]; return t.find * 3L; }
NI long same(T** p) { T t = **p; *p = (T*)(long)t.bits; return t.find - (long)t.bits; }                 // the register of the address is that of the copy
NI long between(T* p, int i) { T t = p[i]; p[i].bits = 77; p[i].find = -9; return t.bits * 10L + t.find; }   // the copy keeps the old value
NI long again(T* p, int i) { T t = p[i]; long r = t.bits - t.find; t = p[i + 1]; r = r * 31 + t.bits + t.find; t.find = (int)r; return r + t.find + t.bits; }
static void sink(T* t) { t->find += 3; t->bits ^= 9; }
NI void out(T* t);
NI long address(const T* p, int i) { T t = p[i]; out(&t); return t.bits + (long)t.find; }
NI long inl(const T* p, int i) { T t = p[i]; sink(&t); return t.bits + (long)t.find; }
NI T whole(const T* p, int i) { T t = p[i]; if (t.bits == 3) t.find = 1; return t; }                      // read whole as well
NI long small(const Q* p, int i) { Q q = p[i]; return q.a + 3L * q.b + 5L * q.c + 7L * q.d + 11L * q.e; }
NI float cplx(const C* p, int i, int j) { C a = p[i], b = p[j]; return a.re * b.im - a.im * b.re; }
NI long nested(const N* p, int i) { N n = p[i]; return n.x + n.t.bits * 2L + n.t.find; }
NI long two(const TT* p, int i, int j) { TT a = p[i]; T b = p[j].b; return a.a.bits * 2L + a.a.find + a.b.bits * 5L - b.find + b.bits; }
NI long uni(const U* p, int i) { U u = p[i]; return u.s.hi * 3L + u.s.lo; }
NI long uniw(const U* p, int i) { U u = p[i]; return u.s.hi * 3L + u.s.lo + (u.l >> 7); }
NI long vola(int k) { long r = 0; for (int i = 0; i < k; i++) { T t; t.find = vol.find; t.bits = vol.bits; volatile T w = t; r += w.find * 3L + w.bits; } return r; }
NI long arms(const T* p, int i, int k) { T t = p[i]; long r = 0; if (k & 1) r = t.bits; else if (k & 2) r = t.find; else { T u = p[i ^ 1]; r = u.bits - (long)t.find; } return r; }
NI long idx(const T* p, int i, int k) { T t[2]; t[0] = p[i]; t[1] = p[i + 1]; return t[k].bits * 3L + t[k ^ 1].find + t[1].bits; }
NI long bytes(const T* p, int i) { T t = p[i]; unsigned char b[8]; memcpy(b, &t, 8); return b[0] + 3L * b[5] + b[4] * 7L + t.bits; }
NI long ptr(T* p, T* q, int i) { T t = p[i]; *q = t; return t.bits + (long)q->find; }
NI void out(T* t) { t->find ^= 0x55; t->bits += 2; }
static long rng = 88172645463325252L;
static unsigned rnd(void) { rng ^= rng << 13; rng ^= (long)((unsigned long)rng >> 7); rng ^= rng << 17; return (unsigned)rng; }
int main(void) {
    unsigned char s[64]; long h = 0;
    for (int i = 0; i < 64; i++) s[i] = rnd() & 15;
    for (int i = 0; i < 16; i++) {
        tab[i].find = (int)rnd(); tab[i].bits = rnd(); qt[i] = (Q){(short)rnd(), (short)rnd(), rnd() & 255, rnd() & 255, rnd() & 65535}; ct[i].re = (int)rnd() / 65536.0f; ct[i].im = (int)rnd() / 65536.0f;
        nt[i].x = (long)rnd() << 20; nt[i].t.find = (int)rnd(); nt[i].t.bits = rnd(); tt[i].a.find = (int)rnd(); tt[i].a.bits = rnd(); tt[i].b.find = (int)rnd(); tt[i].b.bits = rnd(); ut[i].s.lo = (int)rnd(); ut[i].s.hi = (int)rnd();
    }
    printf("half %ld\n", half(tab, s, 64)); spin = 1;
    for (int i = 0; i < 14; i++) {
        T* p = &tab[i]; T q = {0, 0}; T w = whole(tab, i);
        printf("%d: %ld %ld %ld %ld %ld\n", i, upper(tab, i), lower(tab, i), same(&p), address(tab, i), inl(tab, i));
        printf("  %d %u %ld %.3f %ld %ld\n", w.find, w.bits, small(qt, i), cplx(ct, i, i + 1), nested(nt, i), two(tt, i, i + 1));
        printf("  %ld %ld %ld %ld %ld %ld %ld %ld\n", uni(ut, i), uniw(ut, i), vola(i), arms(tab, i, i), idx(tab, i, i & 1), bytes(tab, i), ptr(tab, &q, i), again(tab, i));
        h = h * 31 + between(tab, i); printf("  %ld %ld %d\n", h, (long)spin, tab[i].find);
    }
    return 0;
}
