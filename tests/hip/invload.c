/* Loads that give the same value in every iteration, moved in front of the loop (src/gpu_ir_invload.cuh), and the look-alikes that must
   stay: a store in the loop that may change them, a load the loop might not reach, a pointer that is NULL when the loop does not run. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define NI __attribute__((noinline))
typedef struct mat { unsigned m, n; double **me; int *ix; float *fl; struct mat *nx; } mat;
typedef struct node { struct node **to; struct node *nx; int k; double v; } node;
union pun { double *p; long l; };
static int calls;
NI static void swap_rows(mat *a) { double *t = a->me[0]; a->me[0] = a->me[1]; a->me[1] = t; calls++; }

/* ---- to be moved ---- */
NI static double rows(mat *a, mat *b, mat *c, mat *d, mat *e, mat *f, const int *up, int m, int n) {
  double s = 0; int i, j;
  for (i = 0; i < m; i++)
    for (j = 0; j < n; j++) {
      double v = a->me[i][j];
      b->me[i][j] = a->me[up[i]][j] - v; c->me[i][j] = a->me[i][up[j]] + v; d->me[i][j] = b->me[i][j] * c->me[i][j];
      e->me[i][j] = d->me[i][j] - v; f->me[i][j] = e->me[i][j] * 0.5; s += f->me[i][j];
    }
  return s;
}
NI static void with_call(mat *h, mat *z, double v) { for (unsigned i = 0; i < z->m; i++) for (unsigned j = 0; j < z->n; j++) h->me[i][j] = atan(z->me[i][j] * v) + 0.5; }
NI static int find(node *c, node *x, int n) { int k; for (k = 0; k < n; k++) if (x == c->to[k]) break; return k; }

/* ---- to be left ---- */
NI static double row_changes(mat *a, double *other, int n) { double s = 0; for (int j = 0; j < n; j++) { s += a->me[1][j]; if (j == 2) a->me[1] = other; } return s; }
NI static double table_changes(mat *a, mat *b, int n) { double s = 0; for (int j = 0; j < n; j++) { s += a->me[0][j]; a->me = b->me; } return s; }
#ifdef SMALL   /* (the bytes of a pointer in a structure: small pointers, which this variant is for, cannot follow that) */
NI static double by_char(mat *a, double **other, int n) { a->me = other; return n + a->me[0][n - 1]; }
#else
NI static double by_char(mat *a, double **other, int n) {
  double s = 0; char *w = (char *)&a->me, *r = (char *)&other;
  for (int j = 0; j < (int)sizeof a->me; j++) { s += (double)(a->me != 0); w[j] = r[j]; }
  return n + s * 0 + a->me[0][n - 1];
}
#endif
NI static int index_changes(mat *a, int *q, int n) { int s = 0; for (int j = 0; j < n; j++) { s += a->ix[a->ix[0]]; q[0] = j & 3; } return s; }
NI static double call_changes(mat *a, int n) { double s = 0; for (int j = 0; j < n; j++) { s = s * 3 + a->me[0][j]; swap_rows(a); } return s; }
NI static double not_reached(mat *a, int n, int lim) { double s = 0; for (int j = 0; j < n; j++) { if (j >= lim) break; s += a->nx->me[0][j]; } return s; }
NI static double in_arm(mat *a, int n, const int *f) { double s = 1; for (int j = 0; j < n; j++) if (f[j]) s += a->nx->me[0][j]; return s; }
NI static double no_trip(mat *a, int n) { double s = 2; for (int j = 0; j < n; j++) s += a->nx->me[0][j]; return s; }
NI static double behind_test(mat *a, int n) { double s = 3; int j = 0; while (j < n && a->nx) { s += a->nx->me[0][j]; j++; } return s; }
NI static long local_changes(int n) { double x[2] = {1, 2}, y[2] = {5, 7}, *p = x, **pp = &p; double s = 0; for (int j = 0; j < n; j++) { s = s * 2 + p[j & 1]; if (j == 3) *pp = y; } return (long)s; }
NI static long through_union(union pun *u, double *other, int n) { long s = 0; for (int j = 0; j < n; j++) { s = s * 2 + (long)u->p[j & 1]; if (j == 1) u->l = (long)other; } return s; }
NI static int volatile_one(int *const volatile *p, int n) { int s = 0; for (int j = 0; j < n; j++) s += (*p)[j]; return s; }
NI static long walk(node *c, int n) { long s = 0; for (int j = 0; j < n; j++) { s = s * 3 + c->to[j & 1]->k; c = c->nx; } return s; }
NI static long relink(node *c, node *o, int n) { long s = 0; for (int j = 0; j < n; j++) { s = s * 3 + c->to[0]->k; c->to[0] = o; } return s; }

static mat *mk(unsigned m, unsigned n, double k) {
  mat *a = calloc(1, sizeof *a); a->m = m; a->n = n; a->me = malloc(m * sizeof *a->me); a->ix = malloc(8 * sizeof(int));
  for (unsigned i = 0; i < m; i++) { a->me[i] = malloc(n * sizeof(double)); for (unsigned j = 0; j < n; j++) a->me[i][j] = (double)((i * 7 + j * 3) % 11) * k + 1; }
  for (int i = 0; i < 8; i++) a->ix[i] = i + 1;
  return a;
}
int main(void) {
  mat *M[6]; int up[9] = {0, 0, 1, 2, 3, 4, 5, 6, 7}, fl[6] = {0, 0, 0, 0, 0, 0}; double other[9] = {9, 8, 7, 6, 5, 4, 3, 2, 1};
  for (int i = 0; i < 6; i++) M[i] = mk(8, 9, 0.25 * (i + 1));
  printf("%.10g\n", rows(M[0], M[1], M[2], M[3], M[4], M[5], up, 8, 9)); printf("%.10g\n", rows(M[0], M[0], M[2], M[2], M[4], M[4], up, 8, 9));
  printf("%.10g\n", rows(0, 0, 0, 0, 0, 0, 0, 0, 9));
  with_call(M[1], M[3], 0.01); printf("%.10g %.10g\n", M[1]->me[7][8], M[1]->me[0][3]);
  node t[9]; node *tab[8]; for (int i = 0; i < 9; i++) { t[i].k = i * i; t[i].nx = &t[(i + 2) % 9]; t[i].to = tab; if (i < 8) tab[i] = &t[i]; }
  printf("%d %d %d\n", find(&t[0], &t[5], 8), find(&t[0], &t[8], 8), find(0, &t[1], 0));
  printf("%.10g ", row_changes(M[0], other, 9)); printf("%.10g ", table_changes(M[2], M[3], 9)); double *ot[2] = {other, other}; printf("%.10g\n", by_char(M[4], ot, 5));
  printf("%d ", index_changes(M[5], M[5]->ix, 9)); printf("%.10g", call_changes(M[5], 9)); printf(" %d\n", calls);
  printf("%.10g %.10g %.10g %.10g\n", not_reached(M[0], 5, 0), in_arm(M[0], 6, fl), no_trip(M[0], 0), behind_test(M[0], 4));
  M[0]->nx = M[1]; fl[3] = 1; printf("%.10g %.10g %.10g %.10g\n", not_reached(M[0], 5, 3), in_arm(M[0], 6, fl), no_trip(M[0], 7), behind_test(M[0], 4));
  double u0[2] = {1, 2}, u1[2] = {30, 40}; union pun u; u.p = u0; int ia[4] = {1, 2, 3, 4}; int *volatile ip = ia;
  printf("%ld ", local_changes(8)); printf("%ld %d\n", through_union(&u, u1, 6), volatile_one(&ip, 4));
  printf("%ld ", walk(&t[0], 12)); printf("%ld\n", relink(&t[1], &t[7], 4));
  return 0;
}
