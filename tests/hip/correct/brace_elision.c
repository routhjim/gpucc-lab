// Initialisers with inner braces left out (`int m[2][3] = { 1, 2, 3, 4, 5, 6 };`): every element after the
// first of the list was dropped for static objects, and local ones crashed. Also: an unnamed
// bit-field takes no initialiser.
#include <stdio.h>
struct S { char f1; int f2[2]; };
struct T { int a; struct { int x, y; } p; int b[3]; int c; };
struct U { int a:4; int :4; int b:4; int c:4; };
struct V { char n[4]; int v; };
union W { struct { short lo, hi; } h; int whole; };
struct S o1 = { 'X', 8, 9 };
struct T o2 = { 1, 2, 3, 4, 5, 6, 7 };
struct T o3[2] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14 };
int m[2][3] = { 1, 2, 3, 4, 5, 6 };
int part[3][2] = { 1, 2, 3 };                         /* the rest is zero */
int mixed[3][2] = { { 1 }, 2, 3, { 4, 5 } };           /* braces for some rows only */
struct T des = { 1, 2, 3, .b = 7, 8, 9, .c = 10, };    /* a designator ends the elided part */
struct U x = { 2, 3, 4 };
struct V o4[2] = { "ab", 1, "cd", 2 };
union W w[2] = { 1, 2, 3, 4 };
static const double cube[2][2][2] = { 1, 2, 3, 4, 5, 6, 7, 8 };
static int sum_local(int k) {
    struct S l1 = { 'Y', k, k + 1 };
    struct T l2 = { 1, 2, 3, 4, 5, 6, 7 };
    int lm[2][3] = { 1, 2, 3, 4, 5, 6 };
    struct S copy = l1;
    struct { struct S s; int tail; } wrap = { copy, 99 };   /* an expression of the struct's type: no elision */
    struct U lu = { 1, 2, 3 };
    static struct T st[2] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    return l1.f2[0] + l1.f2[1] * 10 + l2.p.y * 100 + l2.b[2] * 1000 + lm[1][1] * 10000 + wrap.s.f2[1] * 100000 +
           wrap.tail + lu.b * 7 + lu.c * 11 + st[1].a * 13 + st[1].p.x * 17;
}
int main(void) {
    printf("%c %d %d\n", o1.f1, o1.f2[0], o1.f2[1]);
    printf("%d %d %d %d %d %d %d\n", o2.a, o2.p.x, o2.p.y, o2.b[0], o2.b[1], o2.b[2], o2.c);
    printf("%d %d %d %d\n", o3[0].c, o3[1].a, o3[1].b[2], o3[1].c);
    printf("%d %d %d | %d %d %d %d | %d %d %d %d %d %d\n", m[0][2], m[1][0], m[1][2], part[0][1], part[1][0], part[1][1], part[2][1],
           mixed[0][0], mixed[0][1], mixed[1][0], mixed[1][1], mixed[2][0], mixed[2][1]);
    printf("%d %d %d %d %d %d %d\n", des.a, des.p.x, des.p.y, des.b[0], des.b[1], des.b[2], des.c);
    printf("%d %d %d | %s %d %s %d | %d %d %d %d\n", x.a, x.b, x.c, o4[0].n, o4[0].v, o4[1].n, o4[1].v, w[0].h.lo, w[0].h.hi, w[1].h.lo, w[1].h.hi);
    printf("%g %g %g | %d %d\n", cube[0][1][1], cube[1][0][0], cube[1][1][1], sum_local(3), sum_local(-2));
    return 0;
}
