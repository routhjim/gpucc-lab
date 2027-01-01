// Helpers with a `static const` table: the table's tokens do not count against the limits for inlining (docs/inlining.md). Look-alikes that must stay one object:
// a table whose address is seen, a table that is not const, a counter beside a table. Compared with gcc.
#include <stdio.h>
#include <string.h>
#define T16(a) a, a + 1, a + 2, a + 3, a + 4, a + 5, a + 6, a + 7, a + 8, a + 9, a + 10, a + 11, a + 12, a + 13, a + 14, a + 15
#define T64(a) T16(a), T16(a * 2), T16(a * 3), T16(a * 5)
static unsigned code(unsigned v) { static const unsigned char t[64] = {T64(7)}; return v > 63 ? v / 3 + 19 : t[v]; }
static int two(int v) { static const short a[2][16] = {{T16(3)}, {T16(-40)}}; static const int b[] = {T64(1000)}; return a[v & 1][v >> 1 & 15] + b[v & 63]; }
static double fl(int v) { static const double t[32] = {T16(1.5), T16(0.25)}; return t[v & 31]; }
static const int *ptr(int v) { static const int t[64] = {T64(11)}; return &t[v & 63]; }
static const int *arr(void) { static const int t[64] = {T64(12)}; return t; }
static int state(int v) { static int t[64] = {T64(13)}; return t[v & 63]++; }
static int count(int v) { static const int t[64] = {T64(14)}; static int n; return t[v & 63] + n++; }
static int shadow(int t) { int s = 0; for (int i = 0; i < 2; i++) { static const int u[64] = {T64(15)}; s += u[(t + i) & 63]; } { int u = t; s += u; } return s; }
static unsigned nest(unsigned v) { static const unsigned char t[64] = {T64(9)}; return code(t[v & 63] & 63) + t[(v + 1) & 63]; }
static const char *str(int v) { static const char *const t[] = {"a", "bc", "def", "ghij", "k", "lm", "nop", "qrst", "u", "vw", "xyz", "0123", "4", "56", "789", "...."}; return t[v & 15]; }
static unsigned wide(unsigned v) { static const struct { unsigned char a, b; unsigned short c; } t[16] = {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}, {10, 11, 12}, {13, 14, 15}, {16, 17, 18}, {19, 20, 21}, {22, 23, 24}, {25}, {.c = 7}}; return t[v & 15].a + t[v & 15].b * 3 + t[v & 15].c * 5; }
int main(void) {
  unsigned s = 0; double d = 0; int same = 1, x = 0; const int *p = ptr(5), *q = arr(); size_t len = 0;
  for (int i = 0; i < 300; i++) {
    s = s * 31 + code(i) + code(i * 7 & 63); s += two(i) + nest(i) + wide(i); d = d * 0.5 + fl(i) + fl(i + 9); same &= ptr(5) == p && arr() == q; x = x * 3 + state(i) + count(i) + shadow(i); len += strlen(str(i));
    for (int j = 0; j < 3; j++) s ^= code(i + j) << j, x += state(j);
  }
  printf("%u %.17g %d %d %zu %d\n", s, d, same, x, len, *p + q[3] + state(5) + (int)code(99));
  return 0;
}
