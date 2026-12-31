// WRONG VALUE (silent, diagnostics only): a backslash-newline inside a string literal that is an
// argument of a function-like macro is not counted: __LINE__ after it is one too small.
// Expected output: 7 / gpucc: 6
#include <stdio.h>
#define P(x) puts(x)
int f(void) { P("a\
b"); return __LINE__; }
int main(void) { printf("%d\n", f()); return 0; }
