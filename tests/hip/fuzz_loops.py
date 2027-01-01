#!/usr/bin/env python3
"""fuzz_loops.py <seed> [functions]: a random C program of loops over rows of matrices, where most of what an iteration loads is the same every time
and some of it is not: rows that are swapped, index tables written to, pointers followed to another object, loops left early, run zero
times or calling functions; and searches for a smallest or largest floating-point value with its place, with NaNs, both zeros and ties among the values.
Defined C throughout: two compilers must print the same (gcc with -ffp-contract=off)."""
import random, sys
R = random.Random(int(sys.argv[1])); NF = int(sys.argv[2]) if len(sys.argv) > 2 else 24
P = print; C = R.choice
P("""#include <math.h>
#include <stdio.h>
#include <string.h>
#define NI __attribute__((noinline))
typedef struct M { int m, n; double **me; int *ix; unsigned **u; struct M *nx; double sc; int k; float *fl; } M;
static double md[3][8][8]; static unsigned ud[3][8][8]; static double *mr[3][8]; static unsigned *ur[3][8]; static int ixd[3][8]; static float fd[3][8]; static M ms[3]; static int gq[8]; static int ncall;
NI static void touch(M *a) { double *t = a->me[1]; a->me[1] = a->me[2]; a->me[2] = t; a->ix[3] ^= 1; ncall++; }
NI static double val(double x) { return x + 1; }
static double fix(double v) { return v > -1e6 && v < 1e6 ? v : 1.0; }""")
class F:
    def __init__(s, n): s.inner = n
    def mat(s): return C(["a", "b", "c", "a", "b", "a->nx", "p"])
    def row(s, A): return C(["i", "i", "i", f"{A}->ix[i]", "0", "q[i & 3]", "1", "i ^ 1"])
    def col(s, A): return C(["j", "j", "j", "j", f"{A}->ix[j]", "q[j]", "j ^ 1", "7 - j"])
    def rd(s):
        A = s.mat()
        return C([lambda: f"{A}->me[{s.row(A)}][{s.col(A)}]"] * 5 + [lambda: f"(double){A}->u[{s.row(A)}][{s.col(A)}]", lambda: f"{A}->sc", lambda: f"(double){A}->fl[j]", lambda: f"(double){A}->ix[j]", lambda: "s", lambda: f"(double){A}->k"])()
    def ex(s):
        k = R.randrange(7); a, b = s.rd(), s.rd()
        return a if k < 2 else f"{a} {C(['+', '-'])} {b}" if k < 5 else f"{a} * 0.25 + {b}" if k == 5 else C([f"sqrt(fabs({a}))", f"fabs({a}) * 0.5"])
    def st(s, T):
        k = R.randrange(26); A = s.mat()
        if k < 8: P(f"{T}{A}->me[{s.row(A)}][{s.col(A)}] = fix({s.ex()});")
        elif k < 13: P(f"{T}s = fix(s * 0.5 + {s.ex()});")
        elif k == 13: P(f"{T}{A}->u[{s.row(A)}][{s.col(A)}] ^= (unsigned)(j * 5 + 1);")
        elif k == 14: P(f"{T}{A}->ix[{C(['i', 'j', '0'])}] = (j * 3 + i) & 7;")
        elif k == 15: P(f"{T}q[{C(['j', 'i & 3', '2'])}] = (i + j * 5) & 7;")
        elif k == 16: P(f"{T}if (j == {R.randrange(8)}) {A}->me[{s.row(A)}] = {C(['a', 'b', 'c'])}->me[{R.randrange(8)}];")
        elif k == 17: P(f"{T}if (i == {R.randrange(4)} && j == 3) {C(['a->me = b->me', 'b->u = c->u', 'p = p->nx', 'a->nx = c', 'c->ix = a->ix'])};")
        elif k == 18: P(f"{T}if ({s.rd()} > {R.randrange(-3, 12)}) {C(['break', 'continue'])};")
        elif k < 21:
            P(f"{T}if ({s.rd()} {C(['<', '>', '<=', '!='])} {s.rd()}) {{"); s.st(T + "  ")
            if R.random() < .4: P(f"{T}}} else {{"); s.st(T + "  ")
            P(f"{T}}}")
        elif k == 21: P(f"{T}{C([f'touch({A});', 's = fix(val(s));', 's = fix(s);'])}")
        elif k == 22: P(f"{T}p = {C(['p->nx', 'a', 'b'])};")
        elif k == 23: P(f"{T}{A}->sc = fix({A}->sc * 0.5 + 1.0);")
        elif k == 24: P(f"{T}{A}->fl[j] = (float)({A}->k + j);")
        else: P(f"{T}{A}->k += {R.randrange(1, 9)};")
def minmax(f):
    """smallest / largest with its place; t: element type"""
    global TY; t = TY = C(["double", "double", "float"]); op = C(["<", "<", ">", ">", "<=", ">="]); who = C(["pos = i;", "pos = i;", "", "pos = i; oth = i * 3;", "w = v + i;", "cnt++; pos = i;"])
    lhs, rhs = ("x", "best") if R.random() < .6 else ("best", "x")
    upd = C([f"best = x; {who}", f"{who} best = x;"]); pick = C(["v[i]", "v[i] * k", "(v[i] - k) * (v[i] - k)", "v[i] + v[(i + 1) & 15]"])
    P(f"NI static double f{f}(const {t} *v, int n, {t} k) {{\n  {t} best = {C(['v[0]', 'k', '1e30', '-1e30', '0.0', '-0.0', '(v[0] - v[0]) / (v[0] - v[0])'])}; int pos = -1, oth = 0, cnt = 0, i; const {t} *w = v;")
    P(f"  for (i = {R.randrange(2)}; i < n; i++) {{ {t} x = {pick}; if ({lhs} {op} {rhs}) {{ {upd} }}{C(['', ' else oth++;', '', ' oth += (int)*w > 3;'])} }}")
    P("  unsigned long bits; double r = best; memcpy(&bits, &r, 8); if (r != r) bits = 1;\n  return (double)(bits >> 40) + (double)(bits & 0xffffff) + pos * 64.0 + oth * 7.0 + cnt + (double)(w - v) * 3.0;\n}")
kinds = []
for f in range(NF):
    if R.random() < .3: minmax(f); kinds.append('vf' if TY == 'float' else 'vd'); continue
    kinds.append(''); g = F(f)
    P(f"NI static double f{f}(M *a, M *b, M *c, int *q, int m, int n) {{\n  double s = 1; M *p = b; int i, j;\n  for (i = 0; i < m; i++) {{")
    if R.random() < .3: P("    j = i;"); g.st("    ")
    P(C(["    for (j = 0; j < n; j++) {", "    for (j = 0; j < n; j++) {", "    for (j = n - 1; j >= 0; j--) {", "    for (j = 0; j < n && a->nx; j++) {"]))
    for _ in range(R.randrange(1, 7)): g.st("      ")
    P("    }\n  }\n  return s;\n}")
P("""static void reset(void) { unsigned h = 99u; int x, i, j; for (x = 0; x < 3; x++) { M *a = &ms[x]; a->m = a->n = 8; a->me = mr[x]; a->u = ur[x]; a->ix = ixd[x]; a->fl = fd[x]; a->nx = &ms[(x + 1) % 3]; a->sc = x + 0.5; a->k = x * 5;
  for (i = 0; i < 8; i++) { mr[x][i] = md[x][i]; ur[x][i] = ud[x][i]; ixd[x][i] = (i * 5 + x) & 7; fd[x][i] = (float)(i - x); gq[i] = (i * 3) & 7; for (j = 0; j < 8; j++) { h = h * 1103515245u + 12345u; md[x][i][j] = (double)(int)(h >> 20) / 64 - 20; ud[x][i][j] = h >> 25; } } } ncall = 0; }
static double sum(void) { double r = ncall; int x, i, j; for (x = 0; x < 3; x++) { r = r * 0.5 + ms[x].sc + ms[x].k; for (i = 0; i < 8; i++) { r = r * 0.75 + ixd[x][i] + fd[x][i] + gq[i]; for (j = 0; j < 8; j++) r = r * 0.875 + md[x][i][j] + ud[x][i][j]; } } return r; }
int main(void) { int k; double r; double vd[3][16]; float vf[3][16]; const double nan = (vd[0][0] = 0.0, vd[0][0] / vd[0][0]);
  for (k = 0; k < 16; k++) { vd[0][k] = (k * 7 % 16) - 5; vd[1][k] = k % 5 == 2 ? nan : k & 1 ? 0.0 : -0.0; vd[2][k] = k % 6 == 1 ? nan : (k * 5 % 7) * 0.5 - 1; }
  for (k = 0; k < 48; k++) vf[k / 16][k % 16] = (float)vd[k / 16][k % 16];""")
for f, v in enumerate(kinds):
    if v: P(f'  for (k = 0; k < 9; k++) printf("{f} %d %.17g\\n", k, f{f}({v}[k % 3], k < 6 ? 16 - k : k - 6, (k >> 1) - 1));')
    else: P(f'  for (k = 0; k < 5; k++) {{ reset(); r = f{f}(&ms[0], &ms[k & 1], &ms[k >> 1 & 1], k & 1 ? gq : ixd[2], k == 4 ? 0 : 8 - k, 8 - (k >> 1) * 3); printf("{f} %d %.17g %.17g\\n", k, r, sum()); }}')
P("  return 0; }")
