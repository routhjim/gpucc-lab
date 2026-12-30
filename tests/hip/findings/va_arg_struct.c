#include <stdio.h>
#include <stdarg.h>
typedef struct { int i; char c; } DW;
typedef struct { int i; double d; } QW;
typedef struct { int i; double d; DW* p; int j; } LS;
void f(int n, ...) { va_list ap; va_start(ap, n); DW a = va_arg(ap, DW); QW b = va_arg(ap, QW); LS c = va_arg(ap, LS); int z = va_arg(ap, int); va_end(ap);
  printf("%d %c | %d %g | %d %g %d | %d\n", a.i, a.c, b.i, b.d, c.i, c.d, c.j, z); }
int main(void) { DW a = {18, 'a'}; QW b = {19, 20.0}; LS c = {21, 22.0, &a, 23}; f(0, a, b, c, 7); return 0; }
