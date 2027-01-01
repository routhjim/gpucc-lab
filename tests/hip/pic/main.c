#include <stdio.h>
#include "lib.h"
static int mine(int x) { return x + 100; }
#ifdef OVER
int twice(int x) { return 1000 + x; } int shared = 77;      /* the program's own: the library has to use them */
#endif
int main(void) {
  printf("%d %d %d %s\n", shared, table[2], answer, names[1]); shared = 11; table[1] = 20; pr.n = 4; pr.s = "four";
  int u5 = uses(5), u6 = uses(6); printf("%d %d %d\n", u5, u6, count() + count()); printf("%d %d\n", addr_shared() == &shared, addr_twice() == twice); printf("%d\n", where == &shared);
  int c3 = call_back(mine, 3), c4 = call_back(twice, 4), c5 = call_back(mine, 5); printf("%d %d %d\n", c3, c4, c5); handler = mine; printf("%d\n", call_back(mine, 6));
  for (int i = 0; i < 7; i++) printf("%s %d ", name(i), sw(i)); printf("%g %ld\n", half(3), sum(9)); say("end"); return 0; }
