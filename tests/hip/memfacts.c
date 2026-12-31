// Remembered loads, stored-value forwarding and dead stores through pointers (docs/facts.md, the
// o2m stage of the optimizer). Every function is called with arguments that alias and with arguments
// that do not; the output must equal gcc's. Functions are not static so that gpucc compiles each on
// its own, and nothing here is undefined under C's aliasing rules.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct S { int a; int b; short c; unsigned char d; signed char d2; double e; struct S *next; int arr[4]; unsigned short *tab; long l; };
struct T { long x; struct S s; int a; };
struct B { unsigned f : 3; unsigned g : 5; short s; int t; };
union U { int i; float f; unsigned char c[4]; struct { short lo, hi; } p; long l; };
struct W { int tag; union U u; int after; };
struct A1 { int n; int v[8]; };
struct A2 { int k; int n; };

int g1, g2;
struct S gs;
static unsigned long acc;
static void out(const char *name, long v) { printf("%s %ld\n", name, v); acc = acc * 31u + (unsigned long)v; }

// ---- the same location twice ----
int same2(struct S *p) { return p->a + p->b * p->a + p->a; }
int same_store_other_field(struct S *p, int v) { int x = p->a; p->b = v; return x + p->a + p->b; }
int same_store_same_field(struct S *p, struct S *q, int v) { int x = p->a; q->a = v; return x * 3 + p->a; }
int same_store_other_ptr_field(struct S *p, struct S *q, int v) { int x = p->a; q->b = v; return x * 3 + p->a + p->b; }
int same_store_int_ptr(struct S *p, int *ip, int v) { int x = p->a; *ip = v; return x * 5 + p->a + p->b; }
int same_store_short_ptr(struct S *p, short *sp, int v) { int x = p->a + p->c; *sp = (short)v; return x * 5 + p->a + p->c; }
int same_store_char_ptr(struct S *p, unsigned char *cp, int v) { int x = p->a; *cp = (unsigned char)v; return x * 7 + p->a; }
long same_store_long_ptr(struct S *p, long *lp, long v) { long x = p->l + p->a; *lp = v; return x * 3 + p->l + p->a; }
double same_store_double_ptr(struct S *p, double *dp, double v) { double x = p->e; *dp = v; return x * 2.0 + p->e + p->a; }
int same_store_ptr_ptr(struct S *p, struct S **pp, struct S *v) { struct S *n = p->next; *pp = v; return n->a + p->next->a; }
int same_many(struct S *p, int k) {
    int r = p->a + k; r ^= p->a << 1; r += p->b; r ^= p->a >> 1; r += p->b * 3; r -= p->a; r += p->arr[1] + p->arr[1];
    r ^= p->a + p->b + p->arr[1]; return r + p->a;
}
// ---- arrays inside a struct, elements of the same member ----
int arr_elems(struct S *p, int i, int j, int v) { int x = p->arr[i]; p->arr[j] = v; return x * 2 + p->arr[i]; }
int arr_vs_field(struct S *p, int i, int v) { int x = p->a; p->arr[i] = v; return x * 2 + p->a + p->arr[i]; }
int arr_two_structs(struct A1 *a, struct A2 *b, int i, int v) { int x = b->n; a->v[i] = v; return x * 2 + b->n + a->n; }
// ---- stored value forwarded ----
int fwd_int(struct S *p, int v) { p->a = v; return p->a + 1; }
int fwd_short(struct S *p, int v) { p->c = (short)v; return p->c + 1; }
int fwd_uchar(struct S *p, int v) { p->d = (unsigned char)v; return p->d + 1; }
int fwd_schar(struct S *p, int v) { p->d2 = (signed char)v; return p->d2 + 1; }
long fwd_long(struct S *p, long v) { p->l = v; return p->l + 1; }
double fwd_double(struct S *p, double v) { p->e = v; return p->e + 1.0; }
int fwd_reg_changes(struct S *p, int v) { p->a = v; v++; p->b = v; v += 10; return p->a * 100 + p->b + v; }
int fwd_then_other_store(struct S *p, int *ip, int v) { p->a = v; *ip = v + 1; return p->a; }
int fwd_narrow_wide(union U *u, int v) { u->i = v; return u->p.lo + u->p.hi + u->c[0] + u->c[3]; }
float fwd_union_float(union U *u, int v) { u->i = v; return u->f; }
int fwd_union_in_struct(struct W *w, int v) { w->tag = 1; w->u.i = v; w->after = 2; return w->u.c[1] + w->tag + w->after + w->u.p.hi; }
long fwd_union_long(union U *u, long v) { u->l = v; u->i = 5; return u->l; }
// ---- dead stores ----
void dse_plain(struct S *p, int v) { p->a = 1; p->a = v; }
void dse_read_between(struct S *p, int *q, int v) { p->a = 1; g1 = *q; p->a = v; }
void dse_store_between(struct S *p, int *q, int v) { p->a = 1; *q = 7; p->a = v; g1 = *q; }
int dse_exit_between(struct S *p, int c, int v) { p->a = 1; if (c) return 3; p->a = v; return 4; }
void use_gs(void) { g2 += gs.a; }
void dse_call_between(int v) { gs.a = 1; use_gs(); gs.a = v; }
void dse_narrower_second(union U *u, int v) { u->i = v; u->c[0] = 9; }
void dse_wider_second(union U *u, int v) { u->c[0] = 9; u->i = v; }
void dse_loop(struct S *p, int n) { for (int i = 0; i < n; i++) { p->a = i; p->b += p->a; } }
// ---- calls ----
void clobber_gs(int v) { gs.a = v; gs.b = v + 1; }
int call_between(struct S *p, int v) { int x = p->a; clobber_gs(v); return x * 3 + p->a + p->b; }
int pure_call_between(struct S *p, const char *s) { int x = p->a; int n = (int)strlen(s); return x * 3 + p->a + n; }
int memcpy_between(struct S *p, struct S *q) { int x = p->a + p->b; memcpy(p, q, sizeof *p); return x * 3 + p->a + p->b; }
int memset_between(struct S *p) { int x = p->c; memset(&p->c, 0x11, sizeof p->c); return x * 3 + p->c; }
// ---- control flow ----
int join_clean(struct S *p, int c) { int x = p->a; int y; if (c) y = p->b + 1; else y = p->b - 1; return x + p->a * 2 + y; }
int join_store_in_arm(struct S *p, int c, int v) { int x = p->a; if (c) p->a = v; return x * 10 + p->a; }
int join_store_in_else(struct S *p, int c, int v) { int x = p->a; int y = 0; if (c) y = 1; else p->a = v; return x * 10 + p->a + y; }
int join_alias_in_arm(struct S *p, int *ip, int c, int v) { int x = p->a; if (c) *ip = v; return x * 10 + p->a; }
int join_nested(struct S *p, int c, int d, int v) {
    int x = p->a; int y = 0;
    if (c) { if (d) y = p->b; else { p->b = v; y = 2; } } else y = p->a + 3;
    return x + p->a + p->b + y;
}
int loop_reload(struct S *p, int n) { int s = p->a; for (int i = 0; i < n; i++) { s += p->a; p->a = s & 0xFF; } return s + p->a; }
int loop_clean(struct S *p, int n) { int s = 0; for (int i = 0; i < n; i++) s += p->a + p->b + p->a; return s; }
int loop_alias(struct S *p, int *ip, int n) { int s = 0; for (int i = 0; i < n; i++) { s += p->a; *ip += 1; s += p->a; } return s; }
int sw(struct S *p, int k, int v) {
    int x = p->a;
    switch (k) { case 0: x += p->a; break; case 1: p->a = v; break; case 2: x += p->b; break; case 3: p->b = v; break; default: break; }
    return x * 10 + p->a + p->b;
}
int early_goto(struct S *p, int c, int v) { int x = p->a; if (c) goto done; p->a = v; x += p->a; done: return x + p->a; }
// ---- pointers that move ----
int bump_read(int *p) { int a = p[0]; p++; int b = p[-1]; p[-1] = 9; int c = p[-1]; p += 2; return a + b * 10 + c * 100 + p[-3]; }
int bump_store(int *p, int v) { *p++ = v; *p++ = v + 1; return p[-2] * 10 + p[-1]; }
long list_sum(struct S *p) { long s = 0; while (p) { s += p->a; p->a += 1; s += p->a + p->b; p = p->next; } return s; }
int pp_chain(struct S **pp, struct S *other) { struct S *q = *pp; int a = q->a; *pp = other; int b = (*pp)->a; return a * 10 + b + q->a; }
// ---- the frame and pointers into it ----
int frame_alias(int v) { int x = 1; int *q = &x; x = v; *q = x + 2; return x; }
int frame_array(int k, int v) { int a[4] = {1, 2, 3, 4}; int *q = a + k; a[1] = v; int t = *q; a[1] = v + 5; return t * 10 + *q; }
int frame_struct(struct S *p, int v) { struct S loc = *p; struct S *q = &loc; q->a = v; loc.b = q->a + 1; return loc.a + q->b + p->a; }
int frame_ptr_out(int **out, int v) { static int cell; int *q = &cell; *out = q; *q = v; cell = cell + 1; return *q; }
// ---- globals ----
int glob_alias(int *ip, int v) { g1 = v; *ip = v + 1; return g1; }
int glob_two(int v) { g1 = v; g2 = v + 1; return g1 * 10 + g2; }
// ---- nested structs: the same member reached two ways ----
int nested_same(struct T *t, struct S *p, int v) { int x = t->s.a; p->a = v; return x * 10 + t->s.a; }
int nested_other(struct T *t, struct S *p, int v) { int x = t->a; p->a = v; return x * 10 + t->a + t->s.a; }
// ---- bit-fields next to other members ----
int bits(struct B *p, int v) { p->s = (short)v; p->f = 5; int a = p->s; p->g = 9; p->t = v; return a + p->s + p->f + p->g + p->t; }
// ---- different extensions of one byte ----
union SC { unsigned char u; signed char s; };
int ext_mix(union SC *p, int v) { p->u = (unsigned char)v; int a = p->u; int b = p->s; return a * 1000 + b; }
int ext_reload(struct S *p) { int a = p->d; int b = p->d; int c = (signed char)p->d; return a + b * 2 + c * 3; }
// ---- xmm ----
double dbl_twice(struct S *p, int *ip) { double x = p->e; *ip = 3; return x + p->e * 2.0; }
double dbl_alias(double *a, double *b) { double x = *a; *b = x + 1.0; return x + *a; }
float flt_alias(float *a, float *b) { float x = *a; *b = x + 1.0f; return x + *a; }

// ---- the file's own function with the name of a library function that writes nothing ----
static struct S *gctp;
__attribute__((noinline)) static int isxdigit(int c) { gctp->a += c; return c & 1; }
int own_ctype(struct S *p, int n) { int t = 0; for (int i = 0; i < n; i++) { p->b = i; int x = p->a; t += isxdigit(i); t = t * 3 + x; t ^= x + p->a; } return t; }

int main(void) {
    struct S s, s2; struct T t; struct B b; union U u; struct W w; struct A1 a1; struct A2 a2; union SC sc;
    memset(&s, 0, sizeof s); memset(&s2, 0, sizeof s2); memset(&t, 0, sizeof t); memset(&b, 0, sizeof b);
    memset(&u, 0, sizeof u); memset(&w, 0, sizeof w); memset(&a1, 0, sizeof a1); memset(&a2, 0, sizeof a2);
    unsigned short tab[8] = {0};
#define RESET() do { s.a = 11; s.b = 22; s.c = 33; s.d = 200; s.d2 = -5; s.e = 1.5; s.next = &s2; s.l = 1000; s.tab = tab; \
                     for (int i_ = 0; i_ < 4; i_++) { s.arr[i_] = 40 + i_; s2.arr[i_] = 50 + i_; } \
                     s2.a = 111; s2.b = 222; s2.c = 333; s2.d = 100; s2.d2 = 7; s2.e = 2.5; s2.next = 0; s2.l = 2000; s2.tab = tab; \
                     t.x = 5; t.s = s; t.a = 77; g1 = 1; g2 = 2; gs = s; } while (0)
    RESET(); out("same2", same2(&s));
    RESET(); out("same_store_other_field", same_store_other_field(&s, 5));
    RESET(); out("same_store_same_field.alias", same_store_same_field(&s, &s, 5));
    RESET(); out("same_store_same_field.other", same_store_same_field(&s, &s2, 5));
    RESET(); out("same_store_other_ptr_field.alias", same_store_other_ptr_field(&s, &s, 5));
    RESET(); out("same_store_other_ptr_field.other", same_store_other_ptr_field(&s, &s2, 5));
    RESET(); out("same_store_int_ptr.a", same_store_int_ptr(&s, &s.a, 5));
    RESET(); out("same_store_int_ptr.b", same_store_int_ptr(&s, &s.b, 5));
    RESET(); out("same_store_int_ptr.arr", same_store_int_ptr(&s, &s.arr[2], 5));
    RESET(); out("same_store_int_ptr.g", same_store_int_ptr(&s, &g1, 5));
    RESET(); out("same_store_short_ptr.c", same_store_short_ptr(&s, &s.c, 5));
    RESET(); out("same_store_short_ptr.other", same_store_short_ptr(&s, &s2.c, 5));
    RESET(); out("same_store_char_ptr.a0", same_store_char_ptr(&s, (unsigned char *)&s.a, 5));
    RESET(); out("same_store_char_ptr.a1", same_store_char_ptr(&s, (unsigned char *)&s.a + 1, 5));
    RESET(); out("same_store_char_ptr.d", same_store_char_ptr(&s, &s.d, 5));
    RESET(); out("same_store_long_ptr.l", same_store_long_ptr(&s, &s.l, 5));
    RESET(); out("same_store_long_ptr.other", same_store_long_ptr(&s, &t.x, 5));
    RESET(); out("same_store_double_ptr.e", (long)(same_store_double_ptr(&s, &s.e, 5.25) * 8));
    RESET(); out("same_store_double_ptr.other", (long)(same_store_double_ptr(&s, &s2.e, 5.25) * 8));
    RESET(); out("same_store_ptr_ptr.next", same_store_ptr_ptr(&s, &s.next, &s));
    RESET(); out("same_store_ptr_ptr.other", same_store_ptr_ptr(&s, &s2.next, &s));
    RESET(); out("same_many", same_many(&s, 3));
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j += 3) { RESET(); out("arr_elems", arr_elems(&s, i, j, 99)); }
    RESET(); out("arr_vs_field", arr_vs_field(&s, 2, 9));
    a1.n = 3; a2.k = 4; a2.n = 5; out("arr_two_structs", arr_two_structs(&a1, &a2, 1, 6));
    RESET(); out("fwd_int", fwd_int(&s, -7));
    RESET(); out("fwd_short", fwd_short(&s, 0x18001)); out("fwd_short.mem", s.c);
    RESET(); out("fwd_uchar", fwd_uchar(&s, 0x1FF)); out("fwd_schar", fwd_schar(&s, 0x1F0));
    RESET(); out("fwd_long", fwd_long(&s, -5000000000L)); out("fwd_double", (long)(fwd_double(&s, 2.25) * 4));
    RESET(); out("fwd_reg_changes", fwd_reg_changes(&s, 4)); out("fwd_reg_changes.mem", s.a * 100 + s.b);
    RESET(); out("fwd_then_other_store.alias", fwd_then_other_store(&s, &s.a, 4));
    RESET(); out("fwd_then_other_store.other", fwd_then_other_store(&s, &s.b, 4));
    out("fwd_narrow_wide", fwd_narrow_wide(&u, 0x12345678)); out("fwd_union_float", (long)(fwd_union_float(&u, 0x40490fdb) * 1000));
    out("fwd_union_in_struct", fwd_union_in_struct(&w, 0x0a0b0c0d)); out("fwd_union_long", fwd_union_long(&u, 0x1122334455667788L));
    RESET(); dse_plain(&s, 6); out("dse_plain", s.a);
    RESET(); dse_read_between(&s, &s.a, 6); out("dse_read_between.alias", s.a * 10 + g1);
    RESET(); dse_read_between(&s, &s.b, 6); out("dse_read_between.other", s.a * 10 + g1);
    RESET(); dse_store_between(&s, &s.a, 6); out("dse_store_between.alias", s.a * 10 + g1);
    RESET(); dse_store_between(&s, &s.b, 6); out("dse_store_between.other", s.a * 10 + g1 + s.b);
    RESET(); out("dse_exit_between.1", dse_exit_between(&s, 1, 6) * 100 + s.a);
    RESET(); out("dse_exit_between.0", dse_exit_between(&s, 0, 6) * 100 + s.a);
    RESET(); dse_call_between(6); out("dse_call_between", gs.a * 100 + g2);
    u.i = 0; dse_narrower_second(&u, 0x01020304); out("dse_narrower_second", u.i);
    u.i = 0; dse_wider_second(&u, 0x01020304); out("dse_wider_second", u.i);
    RESET(); dse_loop(&s, 5); out("dse_loop", s.a * 1000 + s.b);
    RESET(); out("call_between.gs", call_between(&gs, 9)); out("call_between.s", call_between(&s, 9));
    RESET(); out("pure_call_between", pure_call_between(&s, "hello"));
    RESET(); out("memcpy_between", memcpy_between(&s, &s2));
    RESET(); out("memset_between", memset_between(&s));
    for (int c = 0; c < 2; c++) {
        RESET(); out("join_clean", join_clean(&s, c));
        RESET(); out("join_store_in_arm", join_store_in_arm(&s, c, 5));
        RESET(); out("join_store_in_else", join_store_in_else(&s, c, 5));
        RESET(); out("join_alias_in_arm.a", join_alias_in_arm(&s, &s.a, c, 5));
        RESET(); out("join_alias_in_arm.b", join_alias_in_arm(&s, &s.b, c, 5));
        for (int d = 0; d < 2; d++) { RESET(); out("join_nested", join_nested(&s, c, d, 5)); }
        RESET(); out("early_goto", early_goto(&s, c, 5));
    }
    RESET(); out("loop_reload", loop_reload(&s, 7)); out("loop_clean", loop_clean(&s, 7));
    RESET(); out("loop_alias.a", loop_alias(&s, &s.a, 7)); out("loop_alias.b", loop_alias(&s, &s.b, 7));
    for (int k = 0; k < 5; k++) { RESET(); out("sw", sw(&s, k, 5)); }
    { int v[6] = {1, 2, 3, 4, 5, 6}; out("bump_read", bump_read(v)); out("bump_store", bump_store(v + 2, 70)); out("bump.mem", v[0] + v[2] * 10 + v[3] * 100); }
    RESET(); out("list_sum", list_sum(&s)); out("list_sum.mem", s.a + s2.a);
    { RESET(); struct S *pp = &s; out("pp_chain", pp_chain(&pp, &s2)); }
    out("frame_alias", frame_alias(5));
    for (int k = 0; k < 4; k++) out("frame_array", frame_array(k, 30));
    RESET(); out("frame_struct", frame_struct(&s, 8));
    { int *o = 0; out("frame_ptr_out", frame_ptr_out(&o, 4) + *o * 10); }
    out("glob_alias.g1", glob_alias(&g1, 5)); out("glob_alias.g2", glob_alias(&g2, 5)); out("glob_two", glob_two(3));
    RESET(); out("nested_same.alias", nested_same(&t, &t.s, 5)); out("nested_same.other", nested_same(&t, &s, 6));
    RESET(); out("nested_other", nested_other(&t, &t.s, 5));
    out("bits", bits(&b, 0x1234)); out("bits.mem", b.s + b.f + b.g + b.t);
    out("ext_mix", ext_mix(&sc, 0xF0)); RESET(); out("ext_reload", ext_reload(&s));
    { RESET(); int z = 0; out("dbl_twice", (long)(dbl_twice(&s, &z) * 4)); double x = 1.25, y = 0; out("dbl_alias.same", (long)(dbl_alias(&x, &x) * 4));
      x = 1.25; out("dbl_alias.other", (long)(dbl_alias(&x, &y) * 4)); float f = 1.5f, h = 0; out("flt_alias.same", (long)(flt_alias(&f, &f) * 4));
      f = 1.5f; out("flt_alias.other", (long)(flt_alias(&f, &h) * 4)); }
    RESET(); gctp = &s; out("own_ctype", own_ctype(&s, 7));
    printf("memfacts %lu\n", acc);
    return 0;
}
