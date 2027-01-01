// Subscripts whose index is a local variable plus or minus constants (code generator: c1_idx_split /
// c1_gen_index). Output is compared with gcc's. Unsigned index arithmetic wraps and must keep doing
// so; int and 64-bit arithmetic may be folded into the address.
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <limits.h>

#define R(t) (W[t] = W[(t) - 2] + W[(t) - 7] * 3u + W[(t) - 15] + (W[(t) - 16] ^ 0x5a5a5a5au))
static unsigned sched(unsigned seed) {
    uint32_t W[64];
    unsigned i;
    for (i = 0; i < 16; i++) W[i] = seed * (i + 1u) + (seed >> (i & 7));
    for (i = 16; i < 64; i += 8) {
        R(i + 0); R(i + 1); R(i + 2); R(i + 3); R(i + 4); R(i + 5); R(i + 6); R(i + 7);
    }
    unsigned h = 0;
    for (i = 0; i < 64; i++) h = h * 31u + W[i];
    return h;
}
struct S { int pad; short s[12]; long l[6]; struct { char c[5]; int v; } in[4]; };
static long fields(struct S *p, int i, long j, unsigned u, unsigned char b, short sh) {
    long r = 0;
    r += p->s[i + 1] + p->s[i - 1] + p->s[1 + i] + p->s[(i) + (2)] - p->s[(i + 3) - 4];
    r += p->l[j + 1] * 3 + p->l[j - 1] + p->l[(j - 2) + 2];
    r += p->s[u + 1] + p->s[u - 1] + p->s[(u + 5) - 5];
    r += p->s[b + 2] + p->s[b - 1] + p->l[sh + 1] + p->l[sh - 1];
    r += p->in[i - 1].v + p->in[i + 1].c[i + 2] + p->in[u - 1].c[u + 1];
    p->s[i + 2] = (short)(r & 0x7ff);
    p->l[j - 1] += r;
    p->in[u + 1].v ^= (int)r;
    p->in[i - 1].c[b + 1]++;
    return r;
}
/* unsigned wrap: index u + 1 with u == UINT_MAX is element 0; u - 1 + 2 with u == UINT_MAX is element 0 */
static int wrap_u(const int *a, unsigned u) { return a[u + 1] * 10 + a[(u - 1) + 2]; }
static int wrap_arr(unsigned u) { int a[4] = {11, 22, 33, 44}; return a[u + 1] + a[u + 3] * 100 + a[(u + 4) - 2] * 10000; }
static unsigned char wrap_u8(const unsigned char *t, unsigned char b) { return t[b + 1]; }   /* promoted: 255 + 1 == 256 */
static int neg_ptr(const int *mid, int i, long l) { return mid[i - 3] + mid[l - 2] * 7 + mid[-1 + i]; }
static int two_d(int n) {
    int g[6][7], s = 0;
    for (int i = 0; i < 6; i++) for (int j = 0; j < 7; j++) g[i][j] = i * 10 + j;
    for (int i = 1; i < 5; i++) for (int j = 1; j < 6; j++)
        s += g[i - 1][j + 1] - g[i + 1][j - 1] + g[i][(j + 1) - 1] * n;
    return s;
}
static long side(int *a, int i) { long r = a[i++ + 1]; r += a[i + 1]; r = r * 3 + a[i-- - 1]; return r + i; }
static int shadow(const int *a) { int k = 2; { int k2 = k + 1; long k = 1; return a[k + 1] * 10 + a[k2 - 1]; } }
static int big_off(const char *p, long j) { return p[j + 1000000] + p[j - 4]; }
static double fl(const double *d, int i) { return d[i + 1] - d[i - 1] + d[(i)]; }
static uint64_t K[20];
static uint64_t glob(unsigned i, int j) { return K[i + 3] ^ K[j + 3] ^ K[(i + 9) - 8] ^ K[j - 1]; }
// the number in front: 2[a], in every place an address is taken
struct Rev { int a, b; unsigned n : 3; }; static int ra[10]; static struct Rev rs[4]; static short rm[3][5];
static void reversed(int i, unsigned char c, struct Rev *q) {
    long l = 3; int *p = ra; printf("rev %d %d %d %d %d %d\n", (int)(&2[ra] - ra), (int)(&i[ra] - ra), (int)(&l[p] - ra), (int)(&c[rs] - rs), (int)(&i[rs].b - &rs[0].a), (int)((&(i + 1)[p] + 1) - ra));
    2[ra] = 5; i[p] += 2; l[ra] = 9; c[rs].b = 4; 7[ra]++; --c[p]; q->n[ra] = 11; 2[1[rm]] = 6; int *r = &c[rs].b; short *t = &3[2[rm]]; *t = 8; printf("rev %d %d %d %d %d %d %d %d %d\n", ra[2], ra[3], rs[1].b, *r, *&2[p], ra[7], ra[1], ra[5], rm[1][2] * 10 + rm[2][3]);
}
int main(void) {
    printf("sched %u %u\n", sched(1u), sched(0xdeadbeefu));
    struct S s; unsigned char *raw = (unsigned char *)&s;
    for (unsigned i = 0; i < sizeof s; i++) raw[i] = (unsigned char)(i * 7 + 3);
    printf("fields %ld", fields(&s, 2, 3, 2u, 3, 2));
    printf(" %ld\n", fields(&s, 1, 1, 1u, 1, 1));
    long sum = 0; for (unsigned i = 0; i < sizeof s; i++) sum = sum * 3 + raw[i];
    printf("fields mem %ld\n", sum);
    int a[4] = {5, 6, 7, 8};
    int b[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    printf("wrap %d %d %d\n", wrap_u(a, UINT_MAX), wrap_u(a + 1, 0u), wrap_arr(UINT_MAX));
    unsigned char *t = malloc(600); for (int i = 0; i < 600; i++) t[i] = (unsigned char)(i / 3);
    printf("u8 %d %d\n", wrap_u8(t, 255), wrap_u8(t, 0));
    printf("neg %d\n", neg_ptr(b + 4, 2, 1));
    printf("two_d %d %d\n", two_d(1), two_d(-3));
    printf("side %ld shadow %d\n", side(b, 2), shadow(b));
    char *big = malloc(1000100); for (int i = 0; i < 1000100; i++) big[i] = (char)(i % 113);
    printf("big %d\n", big_off(big, 8));
    double d[5] = {1.5, 2.25, -3.0, 4.125, 9.0};
    printf("fl %g\n", fl(d, 2));
    for (int i = 0; i < 20; i++) K[i] = 0x9e3779b97f4a7c15ull * (unsigned)(i + 1);
    printf("glob %llx %llx\n", (unsigned long long)glob(4u, 5), (unsigned long long)glob(0u, 1));
    { struct Rev q = { 0, 0, 5 }; reversed(2, 1, &q); }
    return 0;
}
