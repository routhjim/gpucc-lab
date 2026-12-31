/* Slots that hold the address of a local (inlined pointer parameters, `T* p = &x;`): GPUCC_OPT2B bit 3
 * reads the address instead of the slot, which lets the object pointed to live in registers.
 * The cases that must NOT be treated that way are here too. Output must equal gcc's. */
#include <stdio.h>
#include <stdint.h>
#define NOINL __attribute__((noinline))
typedef struct { uint64_t c; unsigned pos; unsigned char* ptr; } BS;
static inline void bs_init(BS* s, unsigned char* p) { s->c = 0; s->pos = 0; s->ptr = p; }
static inline void bs_add(BS* s, uint64_t v, unsigned n) { s->c |= (v & ((1ull << n) - 1)) << s->pos; s->pos += n; }
static inline void bs_flush(BS* s) { unsigned nb = s->pos >> 3; for (unsigned i = 0; i < nb; i++) s->ptr[i] = (unsigned char)(s->c >> (8 * i)); s->ptr += nb; s->pos &= 7; s->c >>= nb * 8; }
typedef struct { long value; const unsigned short* tab; unsigned log; } ST;
static inline void st_init(ST* st, const unsigned short* t, unsigned log) { st->value = 1L << log; st->tab = t; st->log = log; }
static inline void st_enc(BS* s, ST* st, unsigned sym) { unsigned nb = (unsigned)((st->value + sym) >> st->log) & 7; bs_add(s, (uint64_t)st->value, nb); st->value = st->tab[(st->value >> nb) & 15] + sym; }
NOINL unsigned encode(const unsigned char* in, unsigned n, unsigned char* out, const unsigned short* tab) {
    BS bs; ST a, b, c;
    bs_init(&bs, out); st_init(&a, tab, 3); st_init(&b, tab + 4, 4); st_init(&c, tab + 8, 5);
    for (unsigned i = 0; i < n; i++) {
        st_enc(&bs, &a, in[i] & 3); st_enc(&bs, &b, (in[i] >> 2) & 7);
        if (in[i] & 0x80) st_enc(&bs, &c, in[i] >> 5);
        bs_add(&bs, in[i], 5);
        if (bs.pos > 24) bs_flush(&bs);
    }
    bs_add(&bs, (uint64_t)(a.value ^ b.value ^ c.value), 9); bs_flush(&bs);
    return (unsigned)(bs.ptr - out) * 8 + bs.pos;
}
/* a pointer variable that is re-pointed: not a constant */
NOINL long repoint(long x, long y, int n) {
    long a = x, b = y; long* p = &a; long s = 0;
    for (int i = 0; i < n; i++) { *p += i; s += *p; p = (i & 1) ? &a : &b; }
    return s + a * 3 + b;
}
/* the same address stored on every path, read after a join and in a loop */
NOINL long samejoin(long x, int k) {
    long v[4] = {x, x + 1, x + 2, x + 3}; long* p;
    if (k & 1) p = &v[1]; else p = &v[1];
    long s = 0;
    while (k-- > 0) { *p += k; s += p[1] - p[-1]; }
    return s + *p + v[1];
}
/* the pointer itself escapes: its slot is read through its own address */
NOINL long viaptr(long x) { long a = x; long* p = &a; long** pp = &p; **pp += 5; return a + *p; }
extern long sink(long* p);
NOINL long sink(long* p) { *p = *p * 2 + 1; return p[0]; }
/* the object really escapes (passed to a function that is not inlined) */
NOINL long escapes(long x, int n) { long a = x; long* p = &a; long s = 0; for (int i = 0; i < n; i++) { s += sink(p); a += i; } return s + a; }
int main(void) {
    unsigned char in[200], out[400]; unsigned short tab[64];
    for (int i = 0; i < 200; i++) in[i] = (unsigned char)(i * 73 + (i >> 3));
    for (int i = 0; i < 64; i++) tab[i] = (unsigned short)(i * 37 + 5);
    unsigned bits = encode(in, 200, out, tab); unsigned h = 0;
    for (unsigned i = 0; i < (bits + 7) / 8; i++) h = h * 31 + out[i];
    printf("encode %u %u\n", bits, h);
    printf("repoint %ld %ld\n", repoint(3, 100, 7), repoint(-5, 9, 0));
    printf("samejoin %ld %ld\n", samejoin(10, 5), samejoin(-3, 4));
    printf("viaptr %ld escapes %ld %ld\n", viaptr(37), escapes(2, 6), escapes(-1, 1));
    return 0;
}
