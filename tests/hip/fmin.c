/* Smallest / largest floating-point value with its place, without a branch (src/gpu_ir_fminmax.cuh): the value and the place must be
   the source's for NaNs, for 0.0 against -0.0 and for ties, whichever way round the compare is written; and the forms that keep their branch. */
#include <stdio.h>
#include <string.h>
#define NI __attribute__((noinline))
typedef struct node { double x, y; float f; struct node *nx; int k; } node;
static unsigned long bits(double d) { unsigned long u; if (d != d) return 1; memcpy(&u, &d, 8); return u; }
#define SEARCH(name, T, init, cond, upd) \
  NI static void name(const T *v, int n, T *out, int *at) { T best = init; int p = -1, i; for (i = 0; i < n; i++) { T x = v[i] * (T)1; if (cond) { upd } } *out = best; *at = p; }
#define ALL(T, S) \
  SEARCH(lt##S, T, v[0], x < best, best = x; p = i;) SEARCH(gt##S, T, v[0], x > best, best = x; p = i;) \
  SEARCH(lt2##S, T, v[0], best > x, p = i; best = x;) SEARCH(gt2##S, T, v[0], best < x, best = x; p = i;) \
  SEARCH(le##S, T, v[0], x <= best, best = x; p = i;) SEARCH(ge##S, T, v[0], x >= best, best = x; p = i;) \
  SEARCH(nlt##S, T, v[0], !(x >= best), best = x; p = i;) SEARCH(eq##S, T, v[0], x == best, best = x; p = i;) \
  SEARCH(only##S, T, v[0], x < best, best = x;) SEARCH(other##S, T, v[0], x < best, best = best; p = i;) \
  SEARCH(wrong##S, T, v[0], x < best, best = v[0]; p = i;) SEARCH(swap##S, T, v[0], x < best, p = i; best = x + 1;)
ALL(double, d) ALL(float, f)
/* in memory and across a call, as in the travelling salesman program */
NI static double dist(const node *a, const node *b) { return (a->x - b->x) * (a->x - b->x) + (a->y - b->y) * (a->y - b->y); }
NI static const node *near(const node *c, const node *t) { const node *m = c, *q; double d = dist(t, c), e; for (q = c->nx; q != c; q = q->nx) { e = dist(q, t); if (e < d) { d = e; m = q; } } return m; }
static inline double dist2(const node *a, const node *b) { return (a->x - b->x) * (a->x - b->x) + (a->y - b->y) * (a->y - b->y); }
NI static const node *near2(const node *c, const node *t) { const node *m = c, *q; double d = dist2(t, c), e; for (q = c->nx; q != c; q = q->nx) { e = dist2(q, t); if (e < d) { d = e; m = q; } } return m; }
/* the place is where the next step loads from: stays a branch */
NI static int descend(const node *t, int n, double k) { const node *p = t; double best = 1e9; int s = 0; for (int i = 0; i < n; i++) { double x = p->nx->x * k; if (x < best) { best = x; p = p->nx; } else p = p->nx->nx; s += p->k; } return s; }
NI static int chase(const node *t, int n) { const node *p = t, *q = t; double best = 1e9; int s = 0; for (int i = 0; i < n; i++) { double x = t[i].x; q = &t[(i * 5 + 1) % n]; if (x < best) { best = x; p = q; } s = s * 3 + p->k; } return s; }
/* three places, and the value wanted afterwards */
NI static double three(const double *v, int n, int *o) { double b = 1e300, x = 0; int p = 0, q = 0, r = 0, j = 7; for (int i = 0; i < n; i++, j += 3) { x = v[i] + 1; if (x < b) { b = x; p = i; q = j; r = n; } } o[0] = p; o[1] = q; o[2] = r; return b + x; }
/* a limit put on a value made in the same iteration: stays a branch */
NI static double limit(const double *v, int n, double k) { double s = 0; for (int i = 0; i < n; i++) { double t = v[i] * 3, m = k / (v[i] + 7); if (t > m) t = m; s += t * 0.5; } return s; }
NI static double once(double a, double b) { if (a < b) b = a; return b; }

#define RUN(T, S, arr) { void (*fn[])(const T *, int, T *, int *) = { lt##S, gt##S, lt2##S, gt2##S, le##S, ge##S, nlt##S, eq##S, only##S, other##S, wrong##S, swap##S }; \
  for (unsigned a = 0; a < sizeof arr / sizeof *arr; a++) for (unsigned k = 0; k < sizeof fn / sizeof *fn; k++) for (int s = 0; s < 3; s++) { T o; int p; fn[k](arr[a] + s, 8 - s, &o, &p); printf("%lx/%d ", bits(o), p); } puts(""); }
int main(void) {
  double z = 0, nan = z / z, inf = 1 / z;
  double d[][8] = { { 3, 1, 4, 1, 5, 9, 2, 6 }, { 0.0, -0.0, 0.0, -0.0, 0.0, 0.0, -0.0, 0.0 }, { -0.0, 0.0, -0.0, 0.0, 1, -1, -1, 1 }, { nan, 1, 0, nan, -1, 2, nan, 3 }, { 1, nan, 0, 2, nan, nan, 3, -4 }, { inf, -inf, nan, inf, -inf, 0, 1, 2 } };
  float f[6][8]; for (int a = 0; a < 6; a++) for (int i = 0; i < 8; i++) f[a][i] = (float)d[a][i];
  RUN(double, d, d) RUN(float, f, f)
  node t[11]; for (int i = 0; i < 11; i++) { t[i].x = (i * 7 % 11) * 0.5; t[i].y = (i * 5 % 11) * 0.25; t[i].f = (float)i; t[i].nx = &t[(i + 3) % 11]; t[i].k = i; }
  for (int i = 0; i < 11; i++) printf("%d %d ", near(&t[0], &t[i])->k, near2(t[i].nx, &t[i])->k);
  int o[3]; double r = three(d[0], 8, o); printf("\n%d %d %g %d %d %d %lx %lx\n", descend(t, 20, 0.5), chase(t, 11), r, o[0], o[1], o[2], bits(once(0.0, -0.0)), bits(once(nan, 2)));
  printf("%.10g\n", limit(d[0], 8, 20));
  return 0;
}
