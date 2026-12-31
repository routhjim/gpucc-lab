// -fcommon: a tentative definition is a common symbol, so the same `int x;` in two files links
// (Olden bh). With an initialiser it stays a strong definition.
#include <stdio.h>
int shared_counter; double shared_d[3]; char shared_c; int strong_zero = 0; static int own;
void bump(void);
int main(void) { bump(); shared_counter++; own++; printf("%d %g %d %d\n", shared_counter, shared_d[1], shared_c, own + strong_zero); return 0; }
