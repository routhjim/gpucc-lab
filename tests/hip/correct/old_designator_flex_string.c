// Two gaps in static initialisers (LLVM test-suite 2006-01-23-UnionInit.c): the old GNU designator
// `field: value` was not understood, and a flexible array member initialised from a string got no bytes.
#include <stdio.h>
#include <string.h>
struct ts { char comm[16]; int prio; };
union tu { struct ts task; unsigned long stack[64]; };
union tu u1 = { { comm: "swapper" } };
struct ts s2 = { prio: 7, comm: "init" };
struct ts arr[3] = { { comm: "a", prio: 1 }, { prio: 2 }, { "c", 3 } };
struct pt { int x, y; struct { int lo, hi; } r; };
static const struct pt p3 = { y: 5, r: { hi: 9 }, x: 1 };
struct { char *inplace; char chunk_data[]; } f1 = { 0, "   xyzkasjdlf     " };
int guard1 = 0x11223344;
struct { int n; char d[]; } f2 = { 1, "abc" };
int guard2 = 0x55667788;
struct { int n; char d[]; } f3 = { .n = 2, .d = "designated" "-joined" };
int guard3 = 0x0badcafe;
static int local_static(void) {
    static struct { short n; char d[]; } f4 = { 3, "in a function" };
    static int after = 77;
    return (int)strlen(f4.d) + f4.n + after;
}
int main(void) {
    struct ts loc = { prio: 4, comm: "stack" };
    printf("%s %s/%d %s/%d %d %s/%d\n", u1.task.comm, s2.comm, s2.prio, arr[0].comm, arr[0].prio, arr[1].prio, arr[2].comm, arr[2].prio);
    printf("%d %d %d %d\n", p3.x, p3.y, p3.r.lo, p3.r.hi);
    printf("'%s' '%s' '%s' %x %x %x\n", f1.chunk_data, f2.d, f3.d, guard1, guard2, guard3);
    printf("%d %s/%d\n", local_static(), loc.comm, loc.prio);
    return 0;
}
