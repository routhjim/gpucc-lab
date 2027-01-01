// Address constants in static initialisers, in forms beyond `&x.f` and `a + 1`; an `extern` in a block that brings back the global
// behind a local of its name; side effects in the argument of __builtin_prefetch. Compared with gcc.
#include <stdio.h>
#include <stddef.h>
struct In { char c; int v[4]; }; struct S { int id; const char *name; struct In in[3]; struct S *self; };
struct S t[] = { { 1, "one" }, { 2, "two", { { 'a', { 1, 2, 3, 4 } }, { 'b', { 5, 6, 7, 8 } } }, t + 2 }, { 3, "three" } };
int arr[10] = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 }, mat[3][4] = { { 0, 1, 2, 3 }, { 4, 5, 6, 7 }, { 8, 9, 10, 11 } };
int *p1 = (int *)&((t + 1)->id), *p2 = (int *)&((t)->id), *p3 = &(t + 1)->in[1].v[2], *p4 = (t + 1)->in[0].v + 3, *p5 = &*&arr[4], *p6 = arr + 2 * 3 - 1, *p7 = 3 + arr;
int *p8 = (int *)((char *)arr + sizeof(int) * 2), *p9 = &mat[1][0] + 2, *p10 = *(mat + 2) + 1, *p11 = &(*(mat + 1))[3], *p12 = sizeof(int) == 4 ? arr + 7 : 0, *p13 = &2[arr], *p14 = mat[2];
int (*p15)[4] = mat + 1, (*p16)[4] = &mat[2]; char *c1 = (char *)&t[1].in[0].c, *c2 = (char *)(void *)(t + 1) + offsetof(struct S, in);
const char *s1 = "hello" + 1, *s2 = &"world"[2], *s3 = (const char *)("abc" + 1), *s4 = 0 ? "no" : "yes";
long d1 = (long)arr - (long)0 + 4; unsigned long d2 = (unsigned long)&arr[3]; ptrdiff_t d3 = &arr[7] - &arr[2], d4 = (char *)&t[1].in - (char *)&t[1];
static int fn(int x) { return x * 2; } int (*f1)(int) = &fn, (*f2)(int) = *fn, (*f3)(int) = (int (*)(int))(void *)fn; int (*ft[])(int) = { fn, &fn, 0 };
struct { int n; int *q; const char *s; } nest[2] = { { 1, &(t + 2)->id, "x" "yz" + 1 }, { .q = arr + 1 + 1, .s = &t[0].name == 0 ? 0 : "nz" } };
int v = 3;
static int scope(void) { int v = 4; { extern int v; if (v != 3) return 1; v = 7; } return v; }
static int scope2(int arr) { { extern int arr[]; arr[0] += 100; } return arr; }
static int pre(int *p, int i) { int *q, j; __builtin_prefetch(p++); __builtin_prefetch((q = p), 0, 0); __builtin_prefetch(&p[j = i], 1, 3); __builtin_prefetch(p); return *q * 100 + j; }
struct S2 { int a, b; } ss[4]; int *q1 = &arr[1] + 2, *q2 = &mat[1][0] + 2, *q3 = &arr[5] - 2; struct S2 *q4 = &ss[0] + 2, *q5 = &ss[3] - 1; char *q6 = (char *)&arr[1] + 2; int *q7 = (int *)ss + 3;
long q8 = (long)arr - 4 + 8; int *q9 = arr + 5 - 2, *q10 = arr - 1 + 3; char *q11 = (char *)arr + 3;
// ?: between addresses, NULL in it (the kernel's PTR_IF), tables
const char *c11 = 1 ? "yes" : "no", *c12[] = { sizeof(long) == 8 ? "64" : "32", "x" }; int *c13 = 0 ? &v : arr + 1, *c14 = (1) ? (arr) : ((void *)0), *c15 = (0) ? (arr) : ((void *)0), (*c16)(int) = 1 ? fn : 0;
struct ops { int (*a)(int), (*b)(int); } c17 = { .a = ((1) ? (fn) : ((void *)0)), .b = ((0) ? (fn) : ((void *)0)) };
int main(void) {
    printf("%s %s %s %d %d %d %d %d %d\n", c11, c12[0], c12[1], *c13, c14 == arr, c15 == 0, c16 == fn, c17.a == fn, c17.b == 0);
    static int *l1 = &(t + 1)->in[1].v[3], *l2 = arr + 2 + 3; static struct S ls[2] = { { 9 }, { 8, "l", { { 0 } }, ls + 1 } }, *l3 = (ls + 1)->in[0].v == 0 ? 0 : &(*(ls + 1));
    printf("%d %d %d %d %d %d %d\n", *p1, *p2, *p3, *p4, *p5, *p6, *p7);
    printf("%d %d %d %d %d %d %d\n", *p8, *p9, *p10, *p11, *p12, *p13, *p14);
    printf("%d %d %c %c\n", (*p15)[1], p16[0][3], *c1, *c2);
    printf("%s %s %s %s\n", s1, s2, s3, s4);
    printf("%d %d %td %td\n", d1 == (long)(arr) + 4, d2 == (unsigned long)(arr + 3), d3, d4);
    printf("%d %d %d %d %d\n", f1(1), f2(2), f3(3), ft[1](4), ft[2] == 0);
    printf("%d %s %d %s\n", *nest[0].q, nest[0].s, *nest[1].q, nest[1].s);
    printf("%d %d %d %d\n", *l1, *l2, l3->id, ls[1].self->id);
    { int a = scope(), b = v, c = scope2(5); printf("%d %d %d %d\n", a, b, c, arr[0]); }
    printf("%d %d %d %d %d %d %d %d %d %d %d\n", q1 == arr + 3, q2 == &mat[1][2], q3 == arr + 3, q4 == ss + 2, q5 == ss + 2, q6 == (char *)arr + 6, q7 == &ss[1].b, q8 == (long)arr + 4, q9 == arr + 3, q10 == arr + 2, q11 == (char *)arr + 3);
    printf("%d %d %s\n", pre(arr + 1, 3), t[1].self->id, (t + 1)->self->name);
    return 0;
}
