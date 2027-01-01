/* __attribute__((mode(...))) in every place of a declaration. */
#include <stdio.h>
#include <string.h>
#define M(x) __attribute__((mode(x)))
#define MM(x) __attribute__((__mode__(__##x##__)))
typedef int q M(QI); typedef unsigned uq MM(QI); typedef int h M(HI); typedef unsigned int uh M(HI); typedef int s M(SI); typedef int d MM(DI); typedef unsigned ud M(DI); typedef int t M(TI);
typedef float df M(DF); typedef double sf M(SF); typedef float f2 MM(DF); typedef int w M(word); typedef unsigned uw MM(word); typedef int b M(byte); typedef unsigned up MM(pointer); typedef long lq M(QI);
int M(QI) gq = 200; unsigned M(HI) gh = 70000, gh2 = 3; M(DI) int gd = 1; float M(DF) gf = 1.1; int arr_elem; q arr[3] = {1, 200, 3}; static unsigned int sv M(QI) = 300; extern int xv M(DI); int xv M(DI) = 1L << 40;
enum e { A, B }; typedef enum e eq M(QI); int *ptr M(DI);
struct m { int a M(QI); unsigned b M(HI), c M(QI); int M(DI) l; float f M(DF); int n; int M(QI) x, y; uq z; } gm = {-3, 65535, 255, 1L << 50, 1.1f, 5, 300, 7, 9};
union u { int M(DI) l; unsigned char c[2]; };
__attribute__((noinline)) int par(int x M(QI), unsigned M(HI) y, float z M(DF)) { return x + y + (int)(z * 10) + (int)sizeof z; }
typedef d (*fn)(d, q); __attribute__((noinline)) d add(d x, q y) { return x + y; }
int main(void) {
  printf("%zu %zu %zu %zu %zu %zu %zu %zu\n", sizeof(q), sizeof(uq), sizeof(h), sizeof(uh), sizeof(s), sizeof(d), sizeof(ud), sizeof(t)); printf("%zu %zu %zu %zu %zu %zu %zu %zu\n", sizeof(df), sizeof(sf), sizeof(f2), sizeof(w), sizeof(uw), sizeof(b), sizeof(up), sizeof(lq));
  printf("%d %d %d %d %d\n", (q)200, (uq)200, (h)40000, (uh)70000, (lq)200); printf("%d %d %d %ld %.17g %d %d %zu\n", gq, gh, gh2, (long)gd, gf, arr[1], sv, sizeof arr); printf("%ld %zu %zu %zu\n", (long)xv, sizeof gq, sizeof(eq), sizeof ptr);
  printf("%zu %d %d %d %ld %.17g %d %d %d %d\n", sizeof gm, gm.a, gm.b, gm.c, (long)gm.l, gm.f, gm.n, gm.x, gm.y, gm.z); printf("%zu %d\n", sizeof(union u), par(300, 65537, 1.25f));
  { int lq1 M(QI) = 200; unsigned M(HI) lh = 70000, lh2 = 65536; float lf M(DF) = 1.1; typedef int lt M(HI); lt v = 70000; struct { lt a; int M(DI) b; } st = {1, 2}; static int ss M(DI) = 1L << 33; df z = 1.1; sf y = 1.1; printf("%d %d %d %.17g %d %zu %zu %ld %.17g %.17g\n", lq1, lh, lh2, lf, v, sizeof v, sizeof st, (long)ss, z, (double)y); for (int i M(QI) = 0; i < 2; i++) printf("%zu ", sizeof i); }
  fn p = add; printf("%ld %zu\n", (long)p(1L << 35, 258), sizeof(int M(DI))); t big = (t)1 << 100; printf("%ld\n", (long)(big >> 98)); printf("%d\n", (int)((uq)-1 > 0) + ((q)-1 < 0)); return 0; }
