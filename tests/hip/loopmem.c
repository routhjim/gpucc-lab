// Memory that a loop reads again and again, in a register (src/gpu_ir_loopmem.cuh): fields counted up in loops of every form, with every
// width and sign; stores through other pointers that may and that do alias; loads that must not be made earlier (the page
// behind the object is not there); volatile and atomic look-alikes. Compiled with and without -fno-strict-aliasing.
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#define NI __attribute__((noinline))
typedef unsigned char u8; typedef signed char s8; typedef unsigned short u16; typedef short s16; typedef unsigned u32; typedef long s64; typedef unsigned long u64;
struct S { u8 a; s8 b; u16 c; s16 d; u32 pos, left; int sum; s64 tot; u64 big; void *p; u16 h[16]; double x; float y; volatile u32 v; union { u32 w; u8 b[4]; } un; u32 last; };
static u32 ext_n; NI static void ext(struct S *s) { s->pos++; ext_n++; }

NI void l_do(struct S *s, u32 lim) { do { if (++s->pos <= lim) s->h[s->pos & 15] = (u16)s->pos; } while (--s->left != 0); }
NI void l_while(struct S *s) { while (s->left) { s->left--; s->sum += (int)s->left; } }
NI void l_while2(struct S *s, u32 n) { while (s->left && n) { s->left--; n -= 2; if (n & 4) s->pos += n; } }
NI void l_sum(struct S *s, const int *a, int n) { for (int i = 0; i < n; i++) s->sum += a[i]; }
NI void l_cond(struct S *s, const int *a, int n) { for (int i = 0; i < n; i++) if (a[i] & 1) { s->tot += a[i]; s->pos++; } }
NI void l_u8(struct S *s, int n) { do { s->a += 7; s->b -= 5; if (s->a > 200) s->b ^= (s8)s->a; } while (--n); }
NI void l_u16(struct S *s, int n) { do { s->c = (u16)(s->c * 3 + 1); s->d = (s16)(s->d * 5 - 1); if (s->d < 0) s->c++; } while (--n); }
NI u64 l_mixw(struct S *s, int n) { u64 r = 0; do { s->sum = (int)((u32)s->sum - 1000000007u); r = r * 3 + (u64)(s64)s->sum; s->big = s->big * 7 + r; } while (--n); return r; }
NI double l_fp(struct S *s, const double *a, int n) { double m = 0; for (int i = 0; i < n; i++) { s->x = s->x * 0.5 + a[i]; s->y += (float)s->x; if (s->x > m) m = s->x; } return m; }
NI int l_break(struct S *s, const int *a, int n) { int i; for (i = 0; i < n; i++) { s->pos += (u32)a[i]; if (s->pos & 64) break; if (a[i] == 5) continue; s->left ^= s->pos; } return i; }
NI int l_ret(struct S *s, const int *a, int n) { for (int i = 0; i < n; i++) { s->pos += 3; if (a[i] == 9) return (int)s->pos; s->left += s->pos; } return -1; }
NI void l_ptr(struct S *s, char *q, int n) { char **pp = (char **)&s->p; *pp = q; do { *(*pp)++ = (char)n; } while (--n); }
NI void l_nest(struct S *s, int n, int m) { for (int i = 0; i < n; i++) { s->tot ^= i; for (int j = 0; j < m; j++) { s->pos += (u32)(i * j); s->left -= s->pos; } s->sum += (int)s->pos; } }
// stores that may overlap
NI void a_same(struct S *s, struct S *t, int n) { do { s->pos += 2; t->pos *= 3; s->left += s->pos; } while (--n); }
NI void a_u32(struct S *s, u32 *q, int n) { do { s->pos += 2; *q += 5; s->left ^= s->pos; } while (--n); }
NI void a_int(struct S *s, int *q, int n) { do { s->pos += 2; *q += 5; s->left ^= s->pos; } while (--n); }
NI void a_char(struct S *s, u8 *q, int n) { do { s->pos += 2; q[n & 3]++; s->left ^= s->pos; } while (--n); }
NI void a_other(struct S *s, u16 *q, int n) { do { s->pos += 2; *q += 5; s->left ^= s->pos; } while (--n); }   // (legal to keep: u16 is no u32)
NI u32 a_union(struct S *s, int n) { u32 r = 0; do { s->un.w += 0x01020304u; s->un.b[n & 3] ^= 0x55; r = r * 3 + s->un.w; } while (--n); return r; }
NI void a_call(struct S *s, int n) { do { s->pos += 2; ext(s); s->left ^= s->pos; } while (--n); }
NI void a_base(struct S *s, struct S *t, int n) { do { s->pos += 1; s = (n & 1) ? t : s; t->left += s->pos; } while (--n); }
NI void a_arr(struct S *s, int n) { u16 *h = s->h; do { h[3]++; s->h[n & 15] += h[3]; } while (--n); }
NI u32 a_frame(int n, int k) { u32 l[8] = {1, 2, 3, 4, 5, 6, 7, 8}, *q = &l[k & 7]; do { *q += 3; l[n & 7] ^= *q; } while (--n); return l[0] + l[k & 7] * 3 + l[5]; }
// what must stay a memory access every time
NI u32 v_vol(struct S *s, int n) { u32 r = 0; do { s->v++; r += s->v; s->pos += r; } while (--n); return r; }
NI u32 v_cast(struct S *s, int n) { u32 r = 0; do { *(volatile u32 *)&s->pos += 1; r += *(volatile u32 *)&s->pos; } while (--n); return r; }
// loads that the source makes only sometimes: the page they lie in may be missing
NI u32 t_cond(struct S *s, const int *a, int n) { u32 r = 0; for (int i = 0; i < n; i++) { r += s->pos; if (a[i] > 100) r += s->last + s->last; } return r; }
NI u32 t_null(struct S *s, const int *a, int n) { u32 r = 1; for (int i = 0; i < n; i++) { if (a[i] > 100) { r += s->pos; r ^= s->pos; } else r += 3; } return r; }
NI u32 t_late(struct S *s, int n) { u32 r = 0; for (;;) { if (--n < 0) return r; r++; if (n > 1000) { s->last += r; r += s->last; } } }
NI u32 t_zero(struct S *s, int n) { u32 r = 7; for (int i = 0; i < n; i++) { s->last += r; r += s->last; } return r; }
NI u32 t_low(struct S *s, const int *a, int n) { u32 r = 0; for (int i = 0; i < n; i++) { r += s->left; if (a[i] > 2) { s->a++; r += s->a; } } return r; }
// more places than registers, and loads alone
NI s64 r_many(struct S *s, int n) { s64 r = 0; do { s->pos += 1; s->left += s->pos; s->sum += (int)s->left; s->tot += s->sum; s->big ^= (u64)s->tot; s->a++; s->c += s->a; s->d ^= (s16)s->c; s->last += s->c; r += s->d + (s64)s->last; } while (--n); return r; }
struct T { const u8 *in; u8 *out; u32 mask, shift; const u16 *tab; };
NI u32 r_inv(const struct T *t, u32 n) { u32 h = 0; for (u32 i = 0; i < n; i++) { h = ((h << t->shift) ^ t->in[i]) & t->mask; h += t->tab[h & 7]; } return h; }
NI u32 r_out(struct T *t, u32 n) { u32 h = 0; for (u32 i = 0; i < n; i++) { t->out[i] = (u8)(t->in[i] + h); h += t->mask; } return h; }   // (out may point at t itself)

static u64 sum(const struct S *s) { u64 h = 17; const u8 *b = (const u8 *)s; (void)b;
    h = h * 31 + s->a; h = h * 31 + (u64)s->b; h = h * 31 + s->c; h = h * 31 + (u64)s->d; h = h * 31 + s->pos; h = h * 31 + s->left; h = h * 31 + (u64)s->sum; h = h * 31 + (u64)s->tot; h = h * 31 + s->big;
    for (int i = 0; i < 16; i++) h = h * 31 + s->h[i]; h = h * 31 + (u64)(s64)(s->x * 64); h = h * 31 + (u64)(s64)(s->y * 64); h = h * 31 + s->v; h = h * 31 + s->un.w; return h * 31 + s->last; }
static struct S A, B;
static void reset(int k) { memset(&A, 0, sizeof A); memset(&B, 0, sizeof B); A.a = (u8)(k * 37); A.b = (s8)(k * 51); A.c = (u16)(k * 9999); A.d = (s16)(k * 7777); A.pos = (u32)k * 77u; A.left = (u32)k + 3; A.sum = -k * 100; A.tot = k; A.big = (u64)k << 40; A.x = k * 0.25; A.v = (u32)k; A.un.w = 0x10203040u * (u32)k; A.last = 9; B = A; B.pos ^= 5; }
#define RUN(...) do { reset(k); __VA_ARGS__; printf(" %lx", (sum(&A) ^ sum(&B) * 3) & 0xFFFFFFFFul); } while (0)
int main(void) {
    static const int a[12] = {1, 4, 7, -3, 5, 12, 9, 33, 2, 8, -11, 6}; static const double d[6] = {0.5, 1.25, -3, 8, 0.125, 2};
    static const u16 tab[8] = {1, 2, 3, 5, 7, 11, 13, 17}; char buf[64]; u64 r = 0;
    for (int k = 1; k < 9; k++) {
        printf("%d:", k);
        RUN(l_do(&A, 80 * (u32)k)); RUN(l_while(&A)); RUN(A.left = 0; l_while(&A)); RUN(l_while2(&A, 20)); RUN(l_sum(&A, a, k)); RUN(l_cond(&A, a, 12)); RUN(l_u8(&A, k * 9)); RUN(l_u16(&A, k * 5));
        RUN(r += l_mixw(&A, k)); RUN(r += (u64)(s64)(l_fp(&A, d, 6) * 16)); RUN(r += (u64)l_break(&A, a, 12)); RUN(r += (u64)l_ret(&A, a, 12)); RUN(l_ptr(&A, buf, k); r += (u64)((char *)A.p - buf) + (u64)buf[0]; A.p = 0); RUN(l_nest(&A, k, 5));
        RUN(a_same(&A, &A, k)); RUN(a_same(&A, &B, k)); RUN(a_u32(&A, &A.pos, k)); RUN(a_u32(&A, &A.left, k)); RUN(a_u32(&A, &B.pos, k)); RUN(a_int(&A, (int *)&A.pos, k)); RUN(a_char(&A, (u8 *)&A.pos, k)); RUN(a_char(&A, &B.a, k));
        RUN(a_other(&A, &A.c, k)); RUN(r += a_union(&A, k)); RUN(a_call(&A, k)); RUN(a_base(&A, &B, k)); RUN(a_base(&A, &A, k)); RUN(a_arr(&A, k * 3)); RUN(r += a_frame(k * 5, k));
        RUN(r += v_vol(&A, k)); RUN(r += v_cast(&A, k)); RUN(r += (u64)r_many(&A, k * 4));
        struct T t = {(const u8 *)a, (u8 *)buf, 1023, 3, tab}; r = r * 3 + r_inv(&t, 40); t.mask = 5; r = r * 3 + r_out(&t, 20); t.out = (u8 *)&t.mask; r = r * 3 + r_out(&t, 4);
        printf(" %lx\n", r);
    }
    // the object ends, or does not begin, in front of a page that is not there
    char *pg = mmap(0, 8192, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); munmap(pg + 4096, 4096);
    struct S *e = (struct S *)(pg + 4096 - __builtin_offsetof(struct S, tot)); e->pos = 5; e->left = 2; e->a = 250;
    printf("%u %u %u %u %u\n", t_cond(e, a, 12), t_null(0, a, 12), t_late(0, 20), t_zero(0, 0), t_low(e, a, 12)); printf("%u %u\n", e->a, ext_n);
    return 0;
}
