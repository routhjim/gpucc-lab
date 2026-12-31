// A declared function or extern variable that is never used must not appear in the object's symbol
// table (gpucc listed all of them: 98 for <stdio.h>, and ld warned about tempnam for every object).
#include <stdio.h>
#include <stdlib.h>
int declared_but_never_called(int);
extern int declared_but_never_read;
extern int used_var;
int used_fn(int);
static int (*const table[])(int) = { used_fn };
int main(void) { return table[0](used_var) + atoi("0"); }
