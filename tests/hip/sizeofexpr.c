// sizeof and _Alignof of expressions without (or with only some) parentheses, where a constant is needed: static
// initialisers, array lengths, enumerators, case labels. Compared with gcc.
#include <stdio.h>
struct S { char c; long v[3]; struct S *next; struct { short h[5]; } in; double d; };
static const unsigned long tab[] = { 0, 1, 2, 10 };
static struct S s, *p = &s, arr[7];
static char buf[13]; static short m[4][6];
double fn(int);
#define N(a) (sizeof a / sizeof *a)
int a1 = sizeof tab, a2 = sizeof *tab, a3 = sizeof tab[0], a4 = N(tab), a5 = sizeof tab / sizeof tab[0], a6 = N(m), a7 = sizeof *m, a8 = sizeof **m;
int b1 = sizeof s.v, b2 = sizeof p->next, b3 = sizeof p->in.h, b4 = sizeof *p, b5 = sizeof &s, b6 = sizeof s.v[1], b7 = sizeof arr[2].in, b8 = sizeof p->next->in.h[1];
int c1 = sizeof (tab)[0], c2 = sizeof (p)->in, c3 = sizeof (s).c, c4 = sizeof (int){ 1 }, c5 = sizeof (char[5]){ 1 }, c6 = sizeof (long) + 1, c7 = sizeof (char) * 3, c8 = sizeof (buf);
int d1 = sizeof -buf[0], d2 = sizeof +s.in.h[0], d3 = sizeof !tab[0], d4 = sizeof ~tab[0], d5 = sizeof (char)+1, d6 = sizeof sizeof buf, d7 = sizeof fn(1), d8 = sizeof "abcd", d9 = sizeof buf[0] + sizeof *tab * 2;
int e1[N(tab)], e2[sizeof *p], e3[sizeof s.v / sizeof s.v[0] + 1];
enum { E1 = sizeof *m / sizeof **m, E2 = N(arr), E3 = sizeof p->d };
int f1 = _Alignof(struct S), f2 = sizeof tab == 32 ? 5 : 6, f3 = (int)sizeof *p - 1;
static int loc(int x) {
    long y[9]; static int z[N(buf)]; static int q = sizeof y[0] + sizeof y; char *w[sizeof *y];
    switch (x) { case sizeof *y: return 1; case N(y): return 2; case sizeof z / sizeof z[0]: return 3; case sizeof w: return 4; default: return q; }
}
int main(void) {
    printf("%d %d %d %d %d %d %d %d\n", a1, a2, a3, a4, a5, a6, a7, a8);
    printf("%d %d %d %d %d %d %d %d\n", b1, b2, b3, b4, b5, b6, b7, b8);
    printf("%d %d %d %d %d %d %d %d\n", c1, c2, c3, c4, c5, c6, c7, c8);
    printf("%d %d %d %d %d %d %d %d %d\n", d1, d2, d3, d4, d5, d6, d7, d8, d9);
    printf("%zu %zu %zu %d %d %d %d %d %d\n", sizeof e1, sizeof e2, sizeof e3, E1, E2, E3, f1, f2, f3);
    printf("%d %d %d %d %d\n", loc(8), loc(9), loc(13), loc(64), loc(0));
    return 0;
}
