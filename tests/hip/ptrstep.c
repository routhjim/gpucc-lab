/* Pointer steps inside expressions: *d++ = *s++, *++p, *--p, x = *p++, several per statement and per
   straight run, across branches, with overlapping ranges, with the pointer itself read, stored or
   compared between two steps. Prints checksums; compared with gcc by tests/hip/regress.sh. */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#define NOINL __attribute__((noinline))
static unsigned char A[4096], B[4096];
static uint32_t fnv(const void *p, size_t n) { const unsigned char *c = p; uint32_t h = 2166136261u; while (n--) h = (h ^ *c++) * 16777619u; return h; }
static void fill(void) { unsigned i; uint32_t x = 12345; for (i = 0; i < 4096; i++) { x = x * 1103515245u + 12345u; A[i] = (unsigned char)(x >> 16); B[i] = (unsigned char)(x >> 24); } }
NOINL static void cp3(unsigned char *d, const unsigned char *s, unsigned n) { while (n > 2) { *d++ = *s++; *d++ = *s++; *d++ = *s++; n -= 3; } if (n) { *d++ = *s++; if (n > 1) *d++ = *s++; } }
NOINL static void cp_pre(unsigned char *d, const unsigned char *s, unsigned n) { --d; --s; while (n >= 4) { *++d = *++s; *++d = *++s; *++d = *++s; *++d = *++s; n -= 4; } while (n--) *++d = *++s; }
NOINL static void cp_back(unsigned char *d, const unsigned char *s, unsigned n) { d += n; s += n; while (n >= 2) { *--d = *--s; *--d = *--s; n -= 2; } if (n) *--d = *--s; }
NOINL static unsigned rd(const unsigned char **pp, int n) { const unsigned char *p = *pp; unsigned x = 0; while (n--) { x += *p++; x ^= (unsigned)*p++ << 8; x += (unsigned)*p++ << 16; } *pp = p; return x; }
NOINL static int match(const unsigned char *scan, const unsigned char *m, const unsigned char *end) {
    const unsigned char *s0 = scan;
    do { } while (*++scan == *++m && *++scan == *++m && *++scan == *++m && *++scan == *++m && scan < end);
    return (int)(scan - s0);
}
NOINL static void w16(uint16_t *d, const uint16_t *s, int n) { while (n > 0) { *d++ = (uint16_t)(*s++ + 1); *d++ = (uint16_t)(*s++ ^ 0x55); n -= 2; } }
NOINL static void w32(uint32_t *d, const uint32_t *s, int n) { while (n-- > 0) { uint32_t a = *s++, b = *s++; *d++ = a + b; *d++ = a - b; *d++ = a ^ b; } }
struct rec { int a; short b; char c; long d; };
NOINL static long recs(struct rec *r, int n) { long t = 0; while (n-- > 0) { t += r++->a; t += r++->b * 3; t ^= (r++)->d; t += (++r)->c; } return t; }
/* the pointer read as a value, stored, or compared between two steps */
NOINL static uintptr_t mixed(unsigned char *p, unsigned char **out, int n) {
    uintptr_t h = 0; unsigned char *base = p;
    while (n-- > 0) {
        *p++ = 1; h += (uintptr_t)(p - base); *p++ = 2; out[0] = p; *p++ = 3;
        if (p - base > 100) { *p++ = 9; h ^= 5; } *p++ = 4; h = h * 31 + *(p - 2);
        *p = (unsigned char)(uintptr_t)(p - base); p++; *p = (unsigned char)(p - base); ++p; *p++ = 7;
    }
    return h + (uintptr_t)(p - base);
}
/* overlapping: the copy reads what it wrote (as an LZ77 match copy does) */
NOINL static void lz(unsigned char *out, unsigned dist, unsigned len) { const unsigned char *from = out - dist; while (len > 2) { *out++ = *from++; *out++ = *from++; *out++ = *from++; len -= 3; } while (len--) *out++ = *from++; }
/* pointer to pointer, and a step whose value is the stored value */
NOINL static long pp(long **q, long *v, int n) { long t = 0; long **q0 = q; while (n-- > 0) { *q++ = v++; *q++ = v++; t += **(q - 1); } return t + (q - q0); }
NOINL static void self(void **p, int n) { while (n-- > 0) { *p = (void *)(p + 1); p++; *p = (void *)(p - 1); p++; } }
/* a call and a division between steps; steps of two pointers interleaved with a third that is in memory */
NOINL static int ident(int x) { return x; }
NOINL static unsigned calls(const unsigned char *s, unsigned char *d, unsigned char **keep, int n) {
    unsigned t = 0;
    while (n-- > 0) { t += *s++; t += (unsigned)ident(*s++); *d++ = (unsigned char)t; *keep = d; t += *s++ / 3; *d++ = (unsigned char)(t >> 3); (*keep)++; }
    return t;
}
/* constants stored and compared through the stepped pointer (memory operands with an immediate), and the
   pointer itself as the other operand of a compare with what it points to */
NOINL static unsigned char *hdr(unsigned char *d, unsigned v, int n) { while (n-- > 0) { *d++ = 0x1f; *d++ = 0x8b; *d++ = (unsigned char)v; *d++ = 0; *d++ = 0xff; } return d; }
NOINL static long wimm(long *d, unsigned short *s, int *w, int n) { long *d0 = d; while (n-- > 0) { *d++ = 7; *s++ = 9; *d++ = -3; *w++ = -100000; *s++ = 65535; *d++ = 1000000; *w++ = 5; } return d - d0; }
NOINL static int magic(const unsigned char *s, int n) { int r = 0; while (n-- > 0) { r = r * 3 + (*s++ == 0x1f); r += (*s++ == 0x8b) * 2; r ^= *s++ > 200; r += *s++ == 0; s++; } return r; }
NOINL static long selfcmp(long *p, int n) { long r = 0; while (n-- > 0) { p++; r = r * 2 + (*p == (long)p); p++; r = r * 2 + (*p == (long)p); p++; r += *p; } return r; }
int main(void) {
    static unsigned char D[4200]; static uint16_t W[600], V[600]; static uint32_t X[900], Y[900]; static struct rec R[400];
    static long LV[64]; static long *LP[64]; static void *SP[40]; unsigned char *o1 = 0, *k = 0; const unsigned char *p; unsigned i, n; int j;
    fill();
    for (n = 0; n < 40; n++) { memset(D, 0xEE, sizeof D); cp3(D + 8, A + n, n); printf("cp3 %u %08x\n", n, fnv(D, 64)); }
    for (n = 0; n < 40; n += 3) { memset(D, 0xEE, sizeof D); cp_pre(D + 8, B + n, n); cp_back(D + 80, A + 3 * n, n); printf("pre/back %u %08x\n", n, fnv(D, 160)); }
    p = A; n = rd(&p, 300); printf("rd %08x %ld\n", n, (long)(p - A));
    memcpy(D, A, 4096); memcpy(D + 2048, A, 300); D[2048 + 137] ^= 1;
    for (j = 0; j < 12; j++) printf("match %d %d\n", j, match(D + j, D + 2048 + j, D + j + 258));
    for (i = 0; i < 600; i++) V[i] = (uint16_t)(A[i] * 257 + B[i]);
    w16(W, V, 600); printf("w16 %08x\n", fnv(W, sizeof W));
    for (i = 0; i < 600; i++) X[i] = (uint32_t)A[i] << 20 | B[i];
    w32(Y, X, 300); printf("w32 %08x\n", fnv(Y, sizeof Y));
    for (i = 0; i < 400; i++) { R[i].a = A[i]; R[i].b = (short)(B[i] - 100); R[i].c = (char)A[i + 7]; R[i].d = (long)B[i] << 33 | A[i]; }
    printf("recs %ld\n", recs(R, 90));
    memset(D, 0, sizeof D); n = (unsigned)mixed(D, &o1, 30); printf("mixed %u %ld %08x\n", n, (long)(o1 - D), fnv(D, 256));
    for (n = 1; n < 12; n++) { memcpy(D, A, 64); lz(D + 16, n, 40 + n); printf("lz %u %08x\n", n, fnv(D, 80)); }
    for (i = 0; i < 64; i++) LV[i] = (long)A[i] * 1000 + i;
    n = (unsigned)pp(LP, LV, 30); printf("pp %u %d\n", n, (int)(LP[59] - LV));
    self(SP, 20); for (i = 0, n = 0; i < 40; i++) n = n * 7 + (unsigned)((void **)SP[i] - SP); printf("self %u\n", n);
    memset(D, 0, 256); k = 0; n = calls(A, D, &k, 60); printf("calls %u %ld %08x\n", n, (long)(k - D), fnv(D, 256));
    memset(D, 0xEE, 256); n = (unsigned)(hdr(D + 3, 77, 30) - D); printf("hdr %u %08x %d\n", n, fnv(D, 256), magic(D + 3, 30));
    memset(LV, 1, sizeof LV); memset(W, 1, sizeof W); memset(Y, 1, sizeof Y); i = (unsigned)wimm(LV, W, (int *)Y, 15); printf("wimm %u %08x %08x %08x\n", i, fnv(LV, sizeof LV), fnv(W, 128), fnv(Y, 256));
    for (i = 0; i < 64; i++) LV[i] = i % 3 == 0 ? (long)i : i % 5 == 0 ? 1 : (long)&LV[i]; printf("selfcmp %ld\n", selfcmp(LV, 20));
    return 0;
}
