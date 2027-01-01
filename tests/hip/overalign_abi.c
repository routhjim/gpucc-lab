#include <stdarg.h>
#include <stdio.h>
#include "overalign_abi.h"
#if SIDE
#define ME(f) y_##f
#define TO(f) x_##f
#else
#define ME(f) x_##f
#define TO(f) y_##f
#endif
int ME(a)(int a, S64 s, char b, B32 t, P24a p, int c, int d, int e, int f, B8 u, S16 w, struct In in, long z) { return a + s.v[1] * 3 + s.c + b + t.v[7] * 5 + p.v[5] * 7 + c + d + e * 2 + f * 9 + u.v[3] * 11 + w.v[3] * 13 + (int)in.l * 17 + (int)z * 19; }
S64 ME(r)(int k, B32 t) { S64 s = { { k, t.v[0], t.v[7], 4 }, 'r' }; return s; }
int ME(v)(int n, ...) { va_list ap; va_start(ap, n); int r = va_arg(ap, int); r = r * 3 + va_arg(ap, B32).v[6]; r = r * 3 + va_arg(ap, P24a).v[1]; r = r * 3 + va_arg(ap, int); r = r * 3 + va_arg(ap, S64).v[2]; r = r * 3 + va_arg(ap, B8).v[5]; r = r * 3 + (int)va_arg(ap, struct In).l; r = r * 3 + va_arg(ap, int); va_end(ap); return r; }
int
#if SIDE
side1(int k)
#else
side0(int k)
#endif
{
    S64 s = { { k, 2, 3, 4 }, 'q' }; B32 t = { { 1, 2, 3, 4, 5, 6, 7, 8 } }; P24a p = { { 9, 8, 7, 6, 5, 4 } }; B8 u; u = *(B8 *)&t; u.v[3] = 77; S16 w = { { 1, 2, 3, 40 } }; struct In in = { 1, 99 };
    S64 g = TO(r)(k, t); int r = TO(a)(k, s, 5, t, p, 1, 2, 3, 4, u, w, in, 1000), v = TO(v)(8, k, t, p, 21, s, u, in, 31);
    printf("%d %d %d %d %d %d %c\n", r, v, g.v[0], g.v[1], g.v[2], g.v[3], g.c); return 0;
}
#if !SIDE
int side1(int); int main(void) { for (int k = 0; k < 3; k++) { side0(k); side1(k); } return 0; }
#endif
