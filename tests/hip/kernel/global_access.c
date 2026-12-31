/* -mcmodel=kernel: loads and stores of globals are RIP-relative, addresses the program takes are absolute
 * (as gcc does; Linux early boot depends on both).  The two must agree at run time. */
#include <stdio.h>
struct pt { long x, y; int tag[3]; };
int counter = 5;
static long hidden = 40;
struct pt origin = { 1, 2, { 7, 8, 9 } };
char text[16] = "kernel";
extern int counter;
int *volatile pc = &counter;
struct pt *volatile po = &origin;
__attribute__((noinline)) static long bump(int n)
{
    static int calls;
    counter += n;
    hidden -= n;
    origin.y = origin.x + counter;
    origin.tag[1]++;
    return ++calls;
}
__attribute__((noinline)) static unsigned long addr_of_counter(void) { return (unsigned long)&counter; }
int main(void)
{
    long c1 = bump(3), c2 = bump(4);
    char *t = text;
    printf("%d %ld %ld %ld %d %ld %ld\n", counter, hidden, origin.x, origin.y, origin.tag[1], c1, c2);
    printf("%d %d %d %d\n", *pc == counter, po->y == origin.y, addr_of_counter() == (unsigned long)pc, t[1] == 'e');
    *pc = 100; po->tag[2] = 55;
    printf("%d %d %d\n", counter, origin.tag[2], (int)sizeof(text));
    return 0;
}
