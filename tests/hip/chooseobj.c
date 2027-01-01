// __builtin_choose_expr as an object: its address, assignments to it, members of it
#include <stdio.h>
struct S { int f, g; }; 
int main(int k, char **v) { int a = 5, b = 6; struct S s = { 1, 2 }, t = { 3, 4 }, *q = &t; long l = 9;
__builtin_choose_expr(1, a, b) = 11; printf("%d %d\n", a, b); int *p = &__builtin_choose_expr(0, b, s.g); *p += 1; printf("%d %d\n", s.g, p == &s.g);
__builtin_choose_expr(sizeof(s) == 8, s, t).f = 7; p = &__builtin_choose_expr(1, q, 0)->g; *p = 8; printf("%d %d %d\n", s.f, t.f, t.g); __builtin_choose_expr(0, a, b)++; __builtin_choose_expr(0, a, b) += 3; printf("%d %d\n", a, b);
return 0; }
