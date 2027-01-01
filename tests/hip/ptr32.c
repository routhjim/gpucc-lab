// 32-bit pointers (docs/ptr32.md): every form a marked pointer can be used in. Exit code 0 = right.
// Build: gpucc tests/hip/ptr32.c. Other compilers and -fno-ptr32 see ordinary pointers (sizes not checked).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stddef.h>
#include "gpucc_ptr32.h"
#if defined(__GPUCC__) && !defined(__GPUCC_NO_PTR32__)
#define MARKED 1
#else
#define MARKED 0
#endif
#if defined(__GPUCC_PTR32_4G__)
#define TOP (1UL << 32)
#define UNIT 1
#elif defined(__GPUCC_PTR32_10G__)
#define TOP (1UL << 34)
#define UNIT 4
#else
#define TOP (1UL << 36)
#define UNIT 16
#endif
// can p be stored? (in the overflow area only multiples of the unit can)
#define FITS(p) (!MARKED || (unsigned long)(p) >> 31 == 0 || (unsigned long)(p) % UNIT == 0)
static int bad;
#define CK(c) do { if (!(c)) { printf("line %d: %s\n", __LINE__, #c); bad++; } } while (0)
#define NI __attribute__((noinline))

struct node { struct node * GPUCC_PTR32 next; int key; };
struct tree { struct tree * GPUCC_PTR32 l, * GPUCC_PTR32 r; int v; };
struct plain { struct plain *next; int key; };
struct mix { char c; char * GPUCC_PTR32 s; double * GPUCC_PTR32 d; struct mix *full; void * GPUCC_PTR32 v; short t; };
struct arr { int n; struct node * GPUCC_PTR32 slot[5]; };
struct deep { struct node * GPUCC_PTR32 * tab; struct node ** GPUCC_PTR32 ptab; };
union un { struct node * GPUCC_PTR32 p; unsigned u; };
struct fn { int (* GPUCC_PTR32 f)(int); int k; };
struct outer { int a; struct { struct node * GPUCC_PTR32 in; int b; } s; struct node n; };
typedef struct node * GPUCC_PTR32 node_ref;
struct viatd { node_ref a, b; };

static struct node *ghead;                       // ordinary static pointer
static struct node * GPUCC_PTR32 gmark;          // marked static pointer
static struct node * GPUCC_PTR32 gtab[7];
static struct node * GPUCC_PTR32 gnull = 0;
static struct arr garr = {3, {0, 0}};
static struct viatd gv = {.b = NULL};

NI struct node *cons(int k, struct node *n) { struct node *p = malloc(sizeof *p); p->key = k; p->next = n; return p; }
NI int len(const struct node *p) { int n = 0; for (; p; p = p->next) n++; return n; }
NI struct node *rev(struct node *p) { struct node *r = 0; while (p) { struct node *t = p->next; p->next = r; r = p; p = t; } return r; }
NI struct tree *ins(struct tree *t, int v) {
    if (!t) { t = calloc(1, sizeof *t); t->v = v; return t; }
    if (v < t->v) t->l = ins(t->l, v); else t->r = ins(t->r, v);
    return t;
}
NI long sum(struct tree *t) { return t ? t->v + sum(t->l) + sum(t->r) : 0; }
NI struct node *ret_marked(struct arr *a, int i) { return a->slot[i]; }
NI node_ref ret_td(struct arr *a) { return a->slot[1]; }                      // the mark is dropped
NI long take_td(node_ref p, int d) { return p ? p->key + d : d; }             // here too
NI int take_old(a, j, b) node_ref a; register int j; struct node * GPUCC_PTR32 b; { return a->key * j + b->key; }   // and for parameters declared the old way
NI unsigned long num_old(a) node_ref a; { return (unsigned long)a; }
NI void put(struct node * GPUCC_PTR32 *where, struct node *v) { *where = v; }
NI int twice(int x) { return 2 * x; }
NI struct viatd by_value(struct viatd v) { struct node *t = v.a; v.a = v.b; v.b = t; return v; }
NI int cmp(struct viatd *v, struct node *p) { return (v->a == p) | (v->b == p) << 1 | (v->a == v->b) << 2 | (v->a < v->b) << 3 | (!v->a) << 4 | (v->a && v->b) << 5; }

int main(void) {
    struct node *h = 0;
    if (MARKED) {
        CK(sizeof(struct node) == 8); CK(sizeof(struct tree) == 12); CK(sizeof(struct arr) == 24);
        CK(sizeof(struct plain) == 16); CK(offsetof(struct mix, s) == 4); CK(offsetof(struct mix, d) == 8);
        CK(offsetof(struct mix, full) == 16); CK(offsetof(struct mix, v) == 24); CK(sizeof(struct mix) == 32);
        CK(sizeof(((struct node *)0)->next) == 4); CK(_Alignof(struct node) == 4); CK(sizeof(gtab) == 28);
        CK(sizeof(union un) == 4); CK(sizeof(struct deep) == 16); CK(sizeof(struct viatd) == 8);
    }
    for (int i = 0; i < 100; i++) h = cons(i, h);
    CK(len(h) == 100); CK(h->key == 99); CK(h->next->next->key == 97); CK(h->next->next->next->key == 96);
    h = rev(h); CK(h->key == 0); CK(len(h) == 100);

    struct tree *t = 0; unsigned s = 7; long want = 0;
    for (int i = 0; i < 500; i++) { s = s * 1103515245u + 12345u; int v = (s >> 8) % 1000; want += v; t = ins(t, v); }
    CK(sum(t) == want);

    // arrays of marked pointers, indexing through them, address of an element
    struct arr *a = calloc(1, sizeof *a);
    for (int i = 0; i < 5; i++) a->slot[i] = cons(10 + i, 0);
    for (int i = 0; i < 5; i++) CK(a->slot[i]->key == 10 + i);
    CK(ret_marked(a, 3)->key == 13); CK(ret_td(a)->key == 11); CK(take_td(a->slot[2], 5) == 17); CK(take_td(0, 5) == 5);
    put(&a->slot[4], h); CK(a->slot[4] == h);
    struct node * GPUCC_PTR32 *pp = a->slot; CK(pp[1]->key == 11); CK((*++pp)->key == 11); CK(pp - a->slot == 1);
    CK((char *)(pp + 1) - (char *)pp == (MARKED ? 4 : 8));
    struct node * GPUCC_PTR32 *link = &h->next; while (*link) link = &(*link)->next; *link = a->slot[0]; CK(len(h) == 101);

    // pointers of other kinds, interior pointers, arithmetic, compound assignment, increment
    struct mix m = {.c = 1}; double *dv = malloc(8 * sizeof *dv); char *str = malloc(64); strcpy(str, "hello");
    for (int i = 0; i < 8; i++) dv[i] = i * 0.5;
    m.s = str; m.d = dv; m.full = &m; m.v = FITS(str + 2) ? str + 2 : str; m.t = -3;
    if (!FITS(str + 1)) { m.s = m.s + 16; CK(m.s == str + 16); m.s -= 16; CK(*m.s == 'h'); m.d += 2; CK(m.d[-1] == 0.5); m.d = dv; m.d += FITS(dv + 1); CK(m.v == str); }
    else {
    CK(m.s[1] == 'e'); CK(*m.s++ == 'h'); CK(*m.s == 'e'); CK(*++m.s == 'l'); CK(m.s-- == str + 2); CK(*--m.s == 'h');
    m.s += 4; CK(*m.s == 'o'); m.s -= 1; CK(m.s - str == 3); CK(m.d[3] == 1.5); m.d++; CK(*m.d == 0.5); CK(m.d[-1] == 0.0);
    CK(*(char *)m.v == 'l'); CK(m.full == &m); CK(m.t == -3); CK(strlen(m.s) == 2);
    }
    m.s = 0; CK(!m.s); CK(m.s == NULL); if (m.s) CK(0);
    char *e = (m.s = str); CK(e == str); CK((m.s ? m.s : "x")[0] == 'h');
    void *vv = m.d; CK(vv == dv + FITS(dv + 1)); CK((unsigned long)m.d == (unsigned long)(dv + FITS(dv + 1)));

    // locals and typeof: ordinary pointers, so any address fits
    __typeof__(h->next) loc = (struct node *)&m; CK(sizeof loc == 8); CK((void *)loc == &m);
    node_ref l2 = (struct node *)&m; CK(l2 == loc);
    __auto_type l3 = h->next; CK(sizeof l3 == 8); CK(l3 == h->next);
    CK(_Generic(h->next, struct node *: 1, default: 2) == 1);

    // structures: copy, by value, compound literal, local initializer, nested, union
    struct viatd v = {h, a->slot[1]}, w = v; CK(w.a == h && w.b == a->slot[1]);
    w = by_value(v); CK(w.a == v.b && w.b == v.a);
    CK(cmp(&v, h) == ((h < v.b) << 3 | 1 | 32)); w.a = 0; CK((cmp(&w, h) & ~8) == (2 | 16));
    v = (struct viatd){.b = h}; CK(!v.a && v.b == h);
    struct node *arrl[2] = {h, a->slot[1]}; CK(arrl[1]->key == 11);
    struct node * GPUCC_PTR32 marr[3] = {h, 0, a->slot[2]}; CK(sizeof marr == (MARKED ? 12 : 24)); CK(marr[0] == h && !marr[1] && marr[2]->key == 12);
    struct outer *o = calloc(2, sizeof *o); if (FITS(&o[0].n) && FITS(&o[1].n)) { o[1].s.in = &o[0].n; o[0].n.key = 42; CK(o[1].s.in->key == 42); o[1].s.in->next = &o[1].n; CK(o[0].n.next == &o[1].n); }
    union un u; u.u = 0; CK(!u.p); u.p = h; CK(u.p == h); if (MARKED && !((unsigned long)h >> 31)) CK(u.u == (unsigned)(unsigned long)h);

    // chained assignment, conditional, comma, function pointers (code of a non-PIE program or of a PIE one: see below)
    v.a = v.b = a->slot[3]; CK(v.a == v.b && v.a->key == 13);
    v.a = h->key ? h : a->slot[1]; CK(v.a->key == 11); v.a = (h->key++, h); CK(v.a->key == 1);
    struct fn f; f.f = 0; f.k = 1; CK(!f.f);

    // static storage
    ghead = h; gmark = h; CK(gmark == ghead && gmark->key == 1); CK(gnull == 0); CK(garr.n == 3 && !garr.slot[1]); CK(!gv.a && !gv.b);
    for (int i = 0; i < 7; i++) gtab[i] = cons(i, gtab[i ? i - 1 : 0]);
    CK(gtab[6]->next->next->key == 4); gtab[2] = gtab[5]; CK(gtab[2]->key == 5);
    struct deep dp; dp.tab = gtab; dp.ptab = malloc(16); dp.ptab[1] = h; CK(dp.tab[6]->key == 6); CK(dp.ptab[1] == h);

    { struct node on; on.key = 7; on.next = 0; CK(take_old(&on, 3, &on) == 28); CK(num_old(&on) == (unsigned long)&on); }     // (an address on the stack does not fit in 4 bytes)

    // the allocator: sizes, alignment, realloc, reuse
    for (size_t n = 1; n < 3000000; n = n * 3 / 2 + 1) {
        unsigned char *p = malloc(n), *q = calloc(n, 1); CK((unsigned long)p % 16 == 0); if (MARKED) CK((unsigned long)p < TOP);
        memset(p, 0xAB, n); for (size_t i = 0; i < n; i += 1 + n / 50) CK(q[i] == 0); CK(q[n - 1] == 0);
        p = realloc(p, n * 2 + 1); CK(p[0] == 0xAB && p[n - 1] == 0xAB); free(p); memset(q, 1, n); free(q);
    }
    for (size_t al = 16; al <= 1 << 20; al *= 2) { void *p; CK(posix_memalign(&p, al, 100) == 0); CK((unsigned long)p % al == 0); memset(p, 1, 100); free(p); }
    if (!bad) puts("ptr32 ok");
    return bad != 0;
}
