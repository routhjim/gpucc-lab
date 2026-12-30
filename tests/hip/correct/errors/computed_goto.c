// ERROR: unsupported: computed goto
#include <stdio.h>
int main(void) { static void* tab[] = { &&a, &&b, &&c }; int i = 0, s = 0;
  goto *tab[i];
a: s += 1; i = 2; goto *tab[i];
b: s += 10; goto done;
c: s += 100; i = 1; goto *tab[i];
done: printf("%d\n", s); return 0; }
