/* Struct tags declared inside a function are local to that function. Many functions here define
   `struct rec` with different layouts; gpucc compiles them in parallel, and before tags were made
   function-local they shared one type through the TU's tag table, so sizes and offsets depended on
   which function was compiled first. Output: "<name> <checksum>" lines, compared with gcc. */
#include <stdio.h>
#include <string.h>

struct outer { int a; };              /* file-scope tag that functions shadow */

#define DEF(N, PAD)                                                          \
    static unsigned long f##N(unsigned long x) {                             \
        struct rec { char pad[PAD]; unsigned long v; int w; } r;             \
        struct rec *p = &r;                                                  \
        memset(&r, 0, sizeof r);                                             \
        p->v = x + N; p->w = (int)sizeof(struct rec);                        \
        return p->v * 31u + (unsigned long)p->w +                            \
               (unsigned long)((char *)&p->v - (char *)p) * 7u;              \
    }
DEF(0, 1)  DEF(1, 9)  DEF(2, 17) DEF(3, 25) DEF(4, 33) DEF(5, 41) DEF(6, 49) DEF(7, 57)
DEF(8, 3)  DEF(9, 11) DEF(10, 19) DEF(11, 27) DEF(12, 35) DEF(13, 43) DEF(14, 51) DEF(15, 59)
DEF(16, 5) DEF(17, 13) DEF(18, 21) DEF(19, 29) DEF(20, 37) DEF(21, 45) DEF(22, 53) DEF(23, 61)
DEF(24, 7) DEF(25, 15) DEF(26, 23) DEF(27, 31) DEF(28, 39) DEF(29, 47) DEF(30, 55) DEF(31, 63)

static unsigned long shadow(void) {
    struct outer { long a, b, c; } o;  /* not the file-scope `struct outer` */
    o.a = 1; o.b = 2; o.c = 3;
    return (unsigned long)sizeof(struct outer) * 100u + (unsigned long)(o.a + o.b + o.c);
}
static unsigned long file_scope(void) {
    struct outer o; o.a = 5;           /* the file-scope one */
    return (unsigned long)sizeof(struct outer) * 100u + (unsigned long)o.a;
}
static unsigned long forward(void) {
    struct node;                       /* local forward declaration, completed below */
    struct node *head = 0;
    struct node { struct node *next; long v; } a, b;
    a.next = head; a.v = 3; b.next = &a; b.v = 4; head = &b;
    unsigned long s = 0;
    for (struct node *n = head; n; n = n->next) s = s * 10u + (unsigned long)n->v;
    return s + (unsigned long)sizeof(struct node);
}
static unsigned long blocks(int k) {
    unsigned long s = 0;
    if (k) { struct t { char c[3]; } x; s += sizeof x; }
    { struct t { char c[11]; } y; s += sizeof y * 10u; }
    union u { int i; char c[9]; } z; s += sizeof z * 1000u;
    return s;
}

int main(void) {
    unsigned long (*fs[32])(unsigned long) = {
        f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15,
        f16, f17, f18, f19, f20, f21, f22, f23, f24, f25, f26, f27, f28, f29, f30, f31 };
    for (int i = 0; i < 32; i++) printf("f%d %lu\n", i, fs[i](1000u));
    printf("shadow %lu\n", shadow());
    printf("file_scope %lu\n", file_scope());
    printf("forward %lu\n", forward());
    printf("blocks %lu\n", blocks(1));
    return 0;
}
