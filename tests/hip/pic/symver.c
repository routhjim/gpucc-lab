#include <stdio.h>
__asm__(".symver old_f, f@V1"); __asm__(".symver new_f, f@@V2"); __asm__(".symver only, g@@@V1\n\t.symver var2, var@@V2");
int old_f(int x) { return x + 1; } int new_f(int x) { return x * 2; } int only(int x) { return old_f(new_f(x)); } int var2 = 33;
