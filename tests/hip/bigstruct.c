// Structures with more members than the parser's buffers hold (256; fewer in nested ones): every member counts.
#include <stdio.h>
#include <stddef.h>
#include <string.h>
#define T4(m, p) m(p##0) m(p##1) m(p##2) m(p##3)
#define T16(m, p) T4(m, p##0) T4(m, p##1) T4(m, p##2) T4(m, p##3)
#define T64(m, p) T16(m, p##0) T16(m, p##1) T16(m, p##2) T16(m, p##3)
#define T256(m, p) T64(m, p##0) T64(m, p##1) T64(m, p##2) T64(m, p##3)
#define T1024(m, p) T256(m, p##0) T256(m, p##1) T256(m, p##2) T256(m, p##3)
#define INT(n) int n;
#define COMMA(n) , n
#define BITS(n) unsigned n : 3;
#define PTR(n) int (*n)(int);
#define ARR(n) char n[3];
#define INIT(n) .n = sizeof(#n) + 1,
#define ENUM(n) n,
struct big { T256(INT, m) int last; };
struct exact { T256(INT, m) };
struct huge { char first; T1024(INT, a) T1024(INT, b) T1024(INT, c) long last; };
typedef struct { char z T256(COMMA, m) T64(COMMA, n), last; } commas;
struct bits { T1024(BITS, m) int last; };
struct ops { T1024(PTR, f) int (*last)(int); };
struct arrs { T256(ARR, a) T256(ARR, b) double last; };
union wide { T1024(INT, u) char last[99]; };
struct nested {
    int z;
    union { struct { T256(INT, p) T64(INT, q) }; long l; };
    struct { union { T256(INT, u) struct { struct { struct { T256(INT, deep) int deeper; }; T64(INT, d) }; int w; }; }; int v; } named;
    struct big in[2];
    int last;
};
enum e { T1024(ENUM, E) T1024(ENUM, F) T1024(ENUM, G) ELAST };
static int twice(int x) { return 2 * x; }
struct big g = { T256(INIT, m) .last = 7 };
struct ops o = { .last = twice, .f33333 = twice };
struct huge h = { .last = 77, .c33333 = 5 };
#define P(t, f) printf(#t " %zu " #f " %zu\n", sizeof(t), offsetof(t, f))
int main(void) {
    struct { T256(INT, l) T4(INT, k) short last; } loc;
    struct nested n;
    struct bits b;
    enum { T256(ENUM, X) T64(ENUM, Y) XLAST };
    memset(&n, 0, sizeof n); memset(&b, 0, sizeof b);
    P(struct big, last); P(struct exact, m3333); P(struct huge, last); P(commas, last); P(struct ops, last);
    P(struct arrs, last); P(union wide, last); P(struct nested, last); P(struct nested, named.deeper); P(struct nested, named.w);
    P(struct nested, named.v); P(struct nested, q333); P(struct nested, in[1].last);
    printf("%zu %zu\n", sizeof loc, (char *)&loc.last - (char *)&loc);
    n.last = 5; n.named.deeper = 6; n.named.w = 7; n.named.v = 8; n.q333 = 9; n.in[1].last = 10; loc.last = 11; loc.k3 = 12;
    b.last = 3; b.m33333 = 5; b.m20000 = 6;
    printf("%d %d %d %d %d %d %d %d\n", n.last, n.named.deeper, n.named.w, n.named.v, n.q333, n.in[1].last, loc.last, loc.k3);
    printf("%d %d %d %zu\n", b.last, b.m33333, b.m20000, sizeof b);
    printf("%d %d %d\n", ELAST, G33333, XLAST);
    printf("%d %d %d %d\n", g.last, g.m3333, o.last(4) + o.f33333(5), (int)h.last + h.c33333);
    return 0;
}
