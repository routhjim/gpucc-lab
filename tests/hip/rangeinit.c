// Designators: ranges anywhere in a chain, what follows them without a designator, values given twice. Static and automatic.
#include <stdio.h>
#include <string.h>
enum { LO = 1, HI = 3 };
struct S { int k; int v[3]; char n[4]; }; struct B { unsigned x : 4, y : 9; int z; }; struct P { int a; struct { int b, c; }; union { int e; char d; }; const char *s; int *p; };
static int cnt; static int f(void) { return ++cnt; } static int g1, g2; static int fa(void) { return 1; } static int fb(void) { return 2; }
static void show(const char *n, const void *p, int w) { const int *q = p; printf("%s:", n); for (int i = 0; i < w; i++) printf(" %d", q[i]); puts(""); }
#define SHOW(x) show(#x, &x, sizeof x / 4)
#define OBJECTS(ST, X) \
    ST int X##1[3][2] = { [0 ... 1][1] = 5 }; \
    ST int X##2[4][4] = { [1 ... 2][1 ... 2] = 5, 6, 7 }; \
    ST int X##3[3][3] = { [1][0 ... 1] = 5, 6, 7 }; \
    ST struct S X##4[4] = { [0 ... 1].v[1 ... 2] = 7, [0 ... 2].k = 3, 4, 5 }; \
    ST struct S X##5[4] = { [LO ... HI] = { 1, { 2, 3, 4 }, "ab" }, [2] = { .k = 9 }, [HI].v[1] = 8, 6 }; \
    ST int X##6[8] = { [0 ... 6] = 1, [2 ... 4] = 2, 3, [LO] = 4, 5 }; \
    ST struct B X##7[4] = { [0 ... 3] = { 3, 5, 1 }, [1].y = 2, [0 ... 1].x = 1, [2 ... 3].y = 511, 7 }; \
    ST struct S X##8 = { .v[0 ... 1] = 5, 6, "xy" }; \
    ST int X##9[][2] = { 1, 2, 3, 4, [4 ... 5][0] = 7, 8, 9 }; \
    ST struct P X##10[3] = { [0 ... 2] = { 1, { 2, 3 }, { 4 }, "str", &g1 }, [1].p = 0, [2].b = 9, 8, 7, [0].p = &g2, [1].e = -1 }; \
    ST int (*X##11[6])(void) = { [0 ... 5] = fa, [2 ... 3] = fb, [5] = 0 }; \
    ST char X##12[5][4] = { [0 ... 1] = "ab", [3 ... 4] = { 'x', [2 ... 3] = 'y' }, [4][0] = 'z' }; \
    ST int X##13[2][2][3] = { [0 ... 1][LO][0 ... 1] = 4, 5 }; \
    ST struct { int a[2]; struct S s[2]; } X##14 = { .s[0 ... 1].v = { 1, 2 }, .a[1] = 3, 4, 5 };
#define PRINT(X) \
    SHOW(X##1); SHOW(X##2); SHOW(X##3); SHOW(X##4); SHOW(X##5); SHOW(X##6); SHOW(X##8); SHOW(X##9); SHOW(X##12); SHOW(X##13); SHOW(X##14); \
    for (int i = 0; i < 4; i++) printf("%d.%d.%d ", X##7[i].x, X##7[i].y, X##7[i].z); \
    for (int i = 0; i < 3; i++) printf("%d %d %d %d %s %d | ", X##10[i].a, X##10[i].b, X##10[i].c, X##10[i].e, X##10[i].s ? X##10[i].s : "-", X##10[i].p ? X##10[i].p == &g1 ? 1 : 2 : 0); \
    for (int i = 0; i < 6; i++) printf("%d ", X##11[i] ? X##11[i]() : 0); printf("%zu\n", sizeof X##9);
OBJECTS(static, file)
struct Z { int a : 3; int : 0; int c : 4; int : 7; int d : 5; } z0 = { 1, 2, 3 }, z1[] = { 1, 2, 3, 3, 2, 1, 1 };
static int big[9000] = { [0 ... 8999] = 3, [4500 ... 4600] = 4 };
static int rest(void) {
    int a[1000] = { [0 ... 999] = f() }; struct S s[3] = { [0 ... 2].v[1 ... 2] = f(), f() }; int m[4][3] = { [0 ... 3][1] = f(), [2] = { f(), [1] = f() } };
    struct B b[3] = { [0 ... 2].y = f(), f() }; int sum = 0; for (int i = 0; i < 1000; i++) sum += a[i];
    printf("%d %d\n", sum, cnt); SHOW(s); SHOW(m); printf("%d %d %d %d %d\n", b[0].y, b[1].y, b[2].y, b[2].z, cnt);
    struct S one = { 5, { 6 }, "q" }, t[3] = { [0 ... 1] = one, one }, u[] = { one, 1, 2, 3, 4, "r", one }; SHOW(t); printf("%zu %d %d %s\n", sizeof u / sizeof *u, u[1].v[2], u[2].k, u[1].n);
    sum = 0; for (int i = 0; i < 9000; i++) sum += big[i]; printf("%d\n", sum);
    { int x = 7; struct S w[3] = { x, 2, HI }, y = { x, { x + 1, x } }; struct P q = { x, LO, x, x }; SHOW(w); SHOW(y); printf("%d %d %d %d\n", q.a, q.b, q.c, q.e); }
    { int v = 2; struct Z z2 = { 1, v, 3 }; printf("%d %d %d %d %d %zu %d %d %d\n", z0.a, z0.c, z0.d, z1[1].c, z1[2].a, sizeof z1 / sizeof *z1, z2.a, z2.c, z2.d); }
    { int x = 4, c1[3] = { 1, { 2, }, { x, } }, c2 = { 3, }; printf("%d %d %d %d\n", c1[0], c1[1], c1[2], c2); }
    { struct B e[3] = { 1, { 4 }, 3, { }, 5, [1].x = { 7 }, { } }; struct B h = { { 2 }, { }, 9 }; for (int i = 0; i < 3; i++) printf("%d.%d.%d ", e[i].x, e[i].y, e[i].z); printf("%d.%d.%d\n", h.x, h.y, h.z); }
    show("literal", (int [4][2]){ [0 ... 2][1] = 5, 6 }, 8); return 0;
}
int main(void) {
    PRINT(file)
    { OBJECTS(static, loc) PRINT(loc) }
    { char dirt[3000]; memset(dirt, 0x55, sizeof dirt); __asm__ volatile("" : : "r"(dirt) : "memory"); }
    { OBJECTS(, aut) PRINT(aut) }
    return rest();
}
