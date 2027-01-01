/* The frame is made where it is needed (src/gpu_ir_shrink.cuh): functions with a short way without calls and long ways with them.
   Prints results only; compare with another compiler. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define NI __attribute__((noinline))
static unsigned long H = 1469598103934665603ul;
NI static void mix(unsigned long x) { H = (H ^ x) * 1099511628211ul; }

/* an allocator: free list, then a block, then the slow way */
typedef struct Slot { struct Slot *next; } Slot;
typedef struct Db { Slot *freeS, *initS, *freeB; int stat[4]; unsigned short sz; char off, failed; char *lo, *mid, *end; long slow; } Db;
NI static void *slow_alloc(Db *d, unsigned long n) { d->slow += (long)n; mix(n); return calloc(1, n + 8); }
NI void *db_alloc(Db *d, unsigned long n) {
    Slot *p;
    if (n > d->sz) {
        if (!d->off) d->stat[1]++;
        else if (d->failed) return 0;
        return slow_alloc(d, n);
    }
    if (n <= 64) {
        if ((p = d->freeS) != 0) { d->freeS = p->next; d->stat[0]++; return p; }
        else if ((p = d->initS) != 0) { d->initS = p->next; d->stat[0]++; return p; }
    }
    if ((p = d->freeB) != 0) { d->freeB = p->next; d->stat[0]++; return p; }
    d->stat[2]++;
    if (d->failed) return 0;
    return slow_alloc(d, n);
}
NI void db_free(Db *d, void *p) {
    if ((char *)p < d->end) {
        if ((char *)p >= d->mid) { ((Slot *)p)->next = d->freeS; d->freeS = p; return; }
        if ((char *)p >= d->lo) { ((Slot *)p)->next = d->freeB; d->freeB = p; return; }
    }
    if (d->stat[3] > 1000000) { mix(d->stat[3]); return; }
    d->stat[3]++;
    free(p);
}
/* a growing array; the parameters live over the call */
typedef struct Op { unsigned char op; short f; int a, b, c; long z; } Op;
typedef struct Vec { Op *v; int n, cap; } Vec;
NI static int vgrow(Vec *v) { int c = v->cap ? v->cap * 2 : 3; Op *p = realloc(v->v, c * sizeof *p); if (!p) return 1; v->v = p; v->cap = c; mix(c); return 0; }
NI int add3(Vec *v, int op, int a, int b, int c) {
    int i = v->n; Op *o;
    if (v->cap <= i) { if (vgrow(v)) return 1; return add3(v, op, a, b, c); }
    v->n++; o = &v->v[i]; o->op = (unsigned char)op; o->f = 0; o->a = a; o->b = b; o->c = c; o->z = 0;
    return i;
}
/* a loop in the short part, left in the middle */
NI long scan(const int *a, int n, int key, long k2) {
    long s = 0;
    for (int i = 0; i < n; i++) {
        if (a[i] == key) return s + i;
        if (a[i] < 0) { mix((unsigned long)(s + k2)); return s * k2 - scan(a + i + 1, n - i - 1, key, k2 + 1); }
        s += a[i] ^ k2;
    }
    return s;
}
/* a switch in the short part, long arms */
NI long token(const unsigned char *z, int *t, long q, double d) {
    switch (z[0]) {
        case ' ': *t = 1; return 1;
        case '(': *t = 2; return 1;
        case ')': *t = 3; return 1;
        case ';': *t = 4; return 1;
        case '+': *t = 5; return 1;
        case '-': if (z[1] == '-') { *t = 6; mix(z[2]); return 2 + (long)strlen((const char *)z) + q; } *t = 7; return 1;
        case '*': *t = 8; return 1;
        case '/': if (z[1] != '*') { *t = 9; return 1; } *t = 10; mix((unsigned long)(d * 4)); return q + (long)(d * 2);
        case '%': *t = 11; return 1;
        default: break;
    }
    *t = z[0] & 15; printf("other %d %ld %.2f\n", z[0], q, d); return q + z[0];
}
/* floating-point parameters, kept in the frame over the call */
NI double blend(double a, double b, float c, int k) {
    if (k == 0) return a;
    if (k == 1) return a + b * c;
    mix((unsigned long)(k + (long)a));
    return a * 2 + b * 3 + c * k;
}
/* many parameters, two of them in memory; address taken on the long way only */
NI static void touch(long *p, long *q) { *p += 7; *q ^= *p; }
NI long many(long a, long b, long c, long d, long e, long f, long g, long h) {
    if (a > b) return c - d + g;
    if (e == f) return h;
    touch(&c, &h); touch(&g, &a);
    return a + b * 2 + c * 3 + d * 4 + e * 5 + f * 6 + g * 7 + h * 8;
}
/* the value compared is used on both ways; exits share their last ops */
NI int shared(int *p, int x, unsigned y) {
    int r = x * 3;
    if (!p) { r = -1; goto out; }
    if (*p > x) { r += (int)(y >> 3); goto out; }
    mix(y); r ^= *p;
    if (r & 1) { mix((unsigned)r); r += x; }
out:
    return r + (int)y;
}
NI int cold(const char *s, int n) {
    if (__builtin_expect(n < 0, 0)) { fprintf(stdout, "cold %s %d\n", s, n); n = -n; }
    if (__builtin_expect(n > 1000, 0)) { mix((unsigned)n); return n / 7; }
    return s[0] + n;
}
typedef struct T { struct T *l, *r; int k; } T;
NI long walk(T *t, long d) { if (!t) return d; if (t->k == 3) return t->k * d; long a = walk(t->l, d + 1); return a * 3 + walk(t->r, d + t->k); }
NI T *tree(int d, int k) { if (d == 0) return 0; T *t = malloc(sizeof *t); t->k = k % 11; t->l = tree(d - 1, k * 2); t->r = tree(d - 1, k * 2 + 1); return t; }
/* what the caller keeps in saved registers must survive all ways */
NI long keeper(Db *d, Vec *v, int n) {
    unsigned long a = n, b = n * 2, c = n * 3, e = n * 5, f = n * 7;
    for (int i = 0; i < n; i++) {
        void *p = db_alloc(d, (unsigned long)(i % 90)); if (p) { memset(p, 0, 8); if (i % 3) db_free(d, p); }
        a += add3(v, i, i + 1, i * 2, i * 3); b ^= a; c += b >> 3; e -= c; f ^= e + i;
    }
    return a ^ b ^ c ^ e ^ f;
}
int main(void) {
    static char pool[40 * 72] __attribute__((aligned(16)));
    Db d; memset(&d, 0, sizeof d); d.sz = 80; d.lo = pool; d.mid = pool + 20 * 72; d.end = pool + sizeof pool;
    for (int i = 0; i < 20; i++) { Slot *s = (Slot *)(pool + i * 72); s->next = d.freeB; d.freeB = s; s = (Slot *)(pool + (i + 20) * 72); if (i & 1) { s->next = d.freeS; d.freeS = s; } else { s->next = d.initS; d.initS = s; } }
    Vec v = {0, 0, 0};
    printf("%ld\n", keeper(&d, &v, 300)); d.failed = 1; printf("%d\n", db_alloc(&d, 79) == 0); d.off = 1; printf("%d\n", db_alloc(&d, 200) == 0);
    unsigned long s = 0; for (int i = 0; i < v.n; i++) s = s * 31 + v.v[i].op + v.v[i].a * 3 + v.v[i].b - v.v[i].c + v.v[i].f;
    printf("%ld %d %d %d %d %ld\n", s, d.stat[0], d.stat[1], d.stat[2], d.stat[3], d.slow);
    int a[40]; for (int i = 0; i < 40; i++) a[i] = i % 9 == 8 ? -i : i * 5 % 23;
    for (int k = -2; k < 24; k++) s += scan(a, 40, k, k * 3L);
    const char *z = " ();+-*/%-->/*ab"; for (int i = 0; z[i]; i++) { int t = 0; s += token((const unsigned char *)z + i, &t, s & 255, i * 1.25) * t; }
    for (int k = 0; k < 5; k++) { s += (long)(blend(k * 1.5, 2.25, 0.5f, k) * 8); s += many(k, 2, s, 4, k, 3, 7, 8); s += many(5, 2, k, 4, k, 3, s, 8); }
    for (int k = -3; k < 9; k++) { int q = k * 5; s = s * 3 + shared(k & 1 ? &q : 0, k, (unsigned)k * 77u); s += cold("xy", k * 300); }
    s += walk(tree(8, 1), 2);
    printf("%ld %lu\n", s, H); return 0;
}
