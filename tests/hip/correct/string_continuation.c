// A backslash-newline inside a string literal of a macro body kept the newline in the string.
#include <stdio.h>
#define M "m1\
m2"
#define M2(a) a "x\
y\
z" a
#define P(x) puts(x)
#define C '\
c'
static const char *g = "g1\
g2";
static const char ga[] = "a1\
a2\
a3";
int main(void) {
    puts(M); puts(M2("-")); P("p1\
p2"); puts(g); puts(ga);
    printf("%d %d %c %d\n", (int)sizeof ga, (int)sizeof(M), C, 0);
    puts("tab\
	x");
    return 0;
}
