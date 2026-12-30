/* DOS line endings (CR LF): a backslash before CR LF continues the line, in macros, directives,
   pragmas and comments. Keep the CR LF endings of this file. */
#include <stdio.h>
#define SUM 1 + \
    2 + \
    3
#define STR "ab" \
  "cd"
#if defined(SUM) && \
    SUM == 6
#define OK 1
#else
#define OK 0
#endif
static int f(int n) {
    int s = 0;
#pragma omp parallel for \
    shared(s) private(n) \
    firstprivate(s)
    for (int i = 0; i < n; i++) s += i;
    return s;
}
int main(void) { // comment ending in a backslash, then CR LF \
    this line is still comment
    printf("%d %s %d %d\n", SUM, STR, OK, f(10));
    return 0;
}
