/* Structure members in loops (docs/vectorize.md, "Structure members"): bounds, scalars, arrays and pointers, also where a store may
   hit the member itself. The output is compared with gcc's (-fno-strict-aliasing: some stores hit members of another type). */
#include <stdio.h>
#include <string.h>
#define NI __attribute__((noinline))
typedef struct { int n; float k; float *x; float a[64]; struct { int w; short *row; } in; union { int u; int v; }; unsigned bits : 5; } S;
struct tab { long n; double d[40]; struct tab *next; int m[6][16]; const S *s; volatile int vn; };
typedef struct tab Tab;
static S g;
NI void m_scale(S *s) { for (int i = 0; i < s->n; i++) s->x[i] *= s->k; }
NI void m_arr(S *s, const float *y) { for (int i = 0; i < 64; i++) s->a[i] = y[i] + s->a[i] * s->k; }
NI void m_dot(S s, float *o) { for (int i = 0; i < s.n; i++) o[i] = s.a[i] * s.k; }
NI double m_sum(Tab *t) { double r = 0; for (int i = 0; i < t->n; i++) r += t->d[i] * 2; return r; }
NI void m_glob(void) { for (int i = 0; i < g.n; i++) g.a[i] = g.x[i] - g.k; }
NI void m_deep(Tab *t, int j) { for (int i = 0; i < t->s->in.w; i++) t->next->m[j][i] += t->s->in.row[i]; }
NI void m_off(unsigned char d[][33], unsigned char (*h)[32], const S *p, int i) { for (unsigned long j = 0; j < 32; j++) d[i + p->n / 2][j + 1] = h[2 * i][j]; }
NI int m_union(S *s, int *a) { int r = 0; for (int i = 0; i < s->v; i++) r += a[i]; return r; }
/* the store may hit what the loop reads */
NI int h_bound(S *s, int *p, const int *q) { int i; for (i = 0; i < s->n; i++) p[i] = q[i]; return i; }
NI void h_scalar(S *s, float *p, const float *q) { for (int i = 0; i < 40; i++) p[i] = q[i] * s->k; }
NI void h_via(Tab *t, long *p, const long *q) { for (int i = 0; i < t->next->n; i++) p[i] = q[i] + 1; }
/* these stay as they are */
NI int n_vol(Tab *t, int *a) { int r = 0; for (int i = 0; i < t->vn; i++) r += a[i]; return r; }
NI int n_bits(S *s, int *a) { int r = 0; for (int i = 0; i < s->bits; i++) r += a[i]; return r; }
NI int n_cond(S *s, int *a, int n) { int r = 0; for (int i = 0; i < n; i++) if (a[i] > 50) r += s->n; return r; }     /* s may be null */
NI int n_list(Tab *t, int *a) { int r = 0; for (int i = 0; i < 9; i++) { r += a[i] * (int)t->n; t = t->next; } return r; }
NI void n_acc(S *s, int *a, int n) { for (int i = 0; i < n; i++) s->n += a[i]; }
NI int k_r(s, a, n) S *s; int *a; int n; { int i, r = 0; for (i = 0; i < n; i++) r += a[i] * s->n; return r; }
/* short loops over arrays whose elements are used one by one: every element gets a register of its own (the rounds of SHA-256) */
NI void n_rounds(Tab *t, unsigned *st) {
    struct { unsigned x, A[8]; } l; unsigned B[6];
    for (int i = 0; i < 8; i++) l.A[i] = st[i];
    for (int i = 0; i < 6; i++) B[i] = st[i] ^ 5;
    for (int r = 0; r < 20; r++) {
        l.x = l.A[7] + (l.A[4] ^ l.A[5]) + B[r % 2 ? 1 : 4] + (unsigned)t->n; l.A[7] = l.A[6]; l.A[6] = l.A[5]; l.A[5] = l.A[4]; l.A[4] = l.A[3] + l.x; l.A[3] = l.A[2]; l.A[2] = l.A[1]; l.A[1] = l.A[0]; l.A[0] = l.x * 3;
        B[0] += B[1]; B[1] ^= B[2] >> 3; B[2] += B[3]; B[4] += B[5]; B[5] = B[0] + 1;
    }
    for (int i = 0; i < 8; i++) st[i] += l.A[i];
    for (int i = 0; i < 6; i++) st[i] += B[i];
}
/* a nest whose bounds are globals  */
int gblock, gsize; static float ma[24][24], mb[24][24]; static union { float c[24][24]; int n[24 * 24]; } mc;
NI void g_nest(float (*c)[24], int I, int J, int K) { int i, j, k; for (i = I; i < I + gblock; i++) for (j = J; j < J + gblock; j++) for (k = K; k < K + gblock; k++) c[i][j] += ma[i][k] * mb[k][j]; }
NI float *g_row(float *d, float (*a)[24], const float *x) { for (int j = 0; j < gsize; j++) for (int k = 0; k < gsize; k++) d[j] += a[k][j] * x[k]; return d; }
#define HASH(p, n) { unsigned h = 0; const unsigned char *q = (const unsigned char *)(p); for (unsigned long j = 0; j < (n); j++) h = h * 31 + q[j]; printf("%x ", h); }
int main(void) {
    static float y[128], o[128]; static int a[128]; static long l[128]; static short r[64]; static unsigned char d[64][33], h[64][32];
    for (int n = 0; n < 64; n += n < 20 ? 3 : 11) {
        static S s; static Tab t, u; memset(&s, 0, sizeof s); memset(&t, 0, sizeof t); memset(&u, 0, sizeof u); memset(d, 0, sizeof d); memset(o, 0, sizeof o);
        for (int i = 0; i < 128; i++) { y[i] = i * 0.5f - 9; a[i] = i * 7 % 103; l[i] = i % 7 + 20; }
        for (int i = 0; i < 64; i++) { s.a[i] = i; r[i] = i * 3 - 70; } for (int i = 0; i < 40; i++) t.d[i] = i * 0.25;
        for (int i = 0; i < 64; i++) for (int j = 0; j < 32; j++) h[i][j] = i * j + n;
        s.n = n; s.k = 1.5f; s.x = y + 3; s.in.w = n % 17; s.in.row = r; s.v = n; s.bits = n & 31; t.n = n % 40; t.next = &u; u.n = n % 30; t.s = &s; t.vn = n; u.next = &t;
        m_scale(&s); m_arr(&s, y); m_dot(s, o); m_deep(&t, n % 6); m_off(d, h, &s, n % 9); printf("%d %g %d ", n, m_sum(&t), m_union(&s, a));
        g = s; g.x = o; m_glob(); HASH(y, sizeof y) HASH(s.a, sizeof s.a) HASH(o, sizeof o) HASH(u.m, sizeof u.m) HASH(d, sizeof d) HASH(g.a, sizeof g.a)
        printf("%d %d %d %d %d ", n_vol(&t, a), n_bits(&s, a), n_cond(0, a, 5), n_list(&t, a), k_r(&s, a, n)); n_acc(&s, a, n); printf("%d ", s.n);
        { static unsigned st[8]; for (int i = 0; i < 8; i++) st[i] = i * 77 + n; n_rounds(&t, st); HASH(st, 32) }
        for (int i = 0; i < 24 * 24; i++) { ma[0][i] = i % 7; mb[0][i] = i % 5 - 2; mc.c[0][i] = i; } gblock = n % 25; gsize = n % 23 + 1; g_nest(mc.c, 0, 0, 0); HASH(mc.c, sizeof mc.c) g_row(mc.c[3], ma, mb[2]); gsize = 8; HASH(mc.c, sizeof mc.c)
        /* stores into the bound, the factor and the pointer on the way */
        s.n = 60; printf("%d ", h_bound(&s, &s.n, a + 20)); { int k = s.n; printf("%d ", k); }
        memset(&s, 0, sizeof s); s.n = 44; printf("%d ", h_bound(&s, (int *)s.a, a)); s.k = 3; h_scalar(&s, &s.k, y); HASH(&s, 160)
        u.n = 40; h_via(&t, &u.n, l); HASH(&u.n, 200) printf("\n");
    }
    return 0;
}
