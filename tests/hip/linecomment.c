// A backslash at the end of a `//` comment: the next line belongs to the comment.
#include <stdio.h>
#include <limits.h>
static int a(int s) {
    s++; // one \
    return 3;
    return s;
}
static int b(int s) { // two \
    s = 7; \
    s = 8;
    return s;
}
static int c(int s) { // blanks behind it \   	
    s = 9;
    return s;
}
#define M(x) x + 1 // not the body \
    + 100
#define N(x) x + \   
    2
/* in a block comment // nothing \
   happens: */ static int d(int s) { s = s + 5; return s; }
static const char *e = "a // string \
too"; static int e1 = 4;
static const char *f = "\\"; // "quote \
static const char *f = "no";
static int g(int s) { char q = '"'; // ' \
    s = 1;
    return s + (q == '"'); }
#ifdef NOT_DEFINED
don't // care \
#endif
#endif
// x \\
int not_declared = nowhere;
// #define e1 77 \
#define e1 78
int main(void) { printf("%d %d %d %d %d %d %s %d %s %d %d\n", a(1), b(2), c(3), M(4), N(5), d(6), e, e1, f, g(7), INT_MAX); return 0; }
