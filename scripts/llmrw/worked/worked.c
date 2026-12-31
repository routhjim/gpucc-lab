/* Small functions written for the worked examples of prompt version 2 (scripts/llmrw/catalogue-v2.md).
   Not taken from any benchmark; MIT, as this repository. Every example reply in the prompt was
   verified on this file by `llmrw.py check` (units.json next to this file). */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#ifndef NR
#define NR 40
#endif
#ifndef NC
#define NC 52
#endif
#ifndef REAL
#define REAL double
#endif

typedef struct { REAL x, y, len; } Pt;

void ex_matvec(int nr, int nc, REAL A[NR][NC], REAL x[NC], REAL y[NR])
{
  int i, j;

  for (i = 0; i < nr; i++)
    {
      y[i] = 0;
      for (j = 0; j < nc; j++)
        y[i] += A[i][j] * x[j];
    }
}

void ex_colsum(int nr, int nc, REAL A[NR][NC], REAL s[NC])
{
  int i, j;

  for (j = 0; j < nc; j++)
    {
      s[j] = 0;
      for (i = 0; i < nr; i++)
        s[j] += A[i][j];
    }
}

void ex_dot_into(int n, const int *a, const int *b, long *total)
{
  int i;

  for (i = 0; i < n; i++)
    *total += (long)a[i] * b[i];
}

void ex_smooth(int n, REAL c, const REAL *in, REAL *out)
{
  int i;

  for (i = 1; i < n; i++)
    out[i] = c * out[i - 1] + in[i];
}

void ex_lengths(int n, Pt *p)
{
  int i;

  for (i = 0; i < n; i++)
    p[i].len = sqrt(p[i].x * p[i].x + p[i].y * p[i].y);
}

int ex_half_energy(int n, const int *v, int limit)
{
  int i, e = 0, first = -1;

  for (i = 0; i < n / 2; i++)
    e += v[i] * v[i];
  for (i = 0; i < n; i++)
    if (v[i] > limit)
      {
        first = i;
        break;
      }
  return e + first;
}

static REAL A[NR][NC], xs[NC], ys[NR], cs[NC], sm[NR * NC];
static int ia[NR * NC], ib[NR * NC];
static Pt pts[NR];

int main(void)
{
  int i, j;
  long total = 7;

  for (i = 0; i < NR; i++)
    for (j = 0; j < NC; j++)
      {
        A[i][j] = (REAL)((i * 37 + j * 11) % 23) / 7 - 1;
        ia[i * NC + j] = (i * 5 + j * 3) % 41 - 20;
        ib[i * NC + j] = (i * 7 + j) % 29 - 9;
      }
  for (j = 0; j < NC; j++)
    xs[j] = (REAL)(j % 9) / 3 - 1;
  for (i = 0; i < NR; i++)
    {
      pts[i].x = (REAL)(i % 5) / 3;
      pts[i].y = (REAL)(i % 7) / 5;
      pts[i].len = 0;
    }
  ex_matvec(NR, NC, A, xs, ys);
  ex_colsum(NR, NC, A, cs);
  ex_dot_into(NR * NC, ia, ib, &total);
  for (i = 0; i < NR * NC; i++)
    sm[i] = A[i / NC][i % NC];
  ex_smooth(NR * NC, (REAL)0.75, &A[0][0], sm);
  ex_lengths(NR, pts);
  for (i = 0; i < NR; i++)
    printf("y %d %.17g len %.17g\n", i, (double)ys[i], (double)pts[i].len);
  for (j = 0; j < NC; j++)
    printf("s %d %.17g\n", j, (double)cs[j]);
  for (i = 0; i < NR * NC; i += 7)
    printf("sm %d %.17g\n", i, (double)sm[i]);
  printf("total %ld energy %d %d\n", total, ex_half_energy(NR * NC, ia, 19), ex_half_energy(NR * NC - 1, ib, 100));
  return 0;
}
