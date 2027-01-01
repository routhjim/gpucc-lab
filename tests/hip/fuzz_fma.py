#!/usr/bin/env python3
"""fuzz_fma.py <seed>: a random C program around a*b+c. Every value is a small whole number, so each operation is exact and fusing it
changes nothing: the output must be the same with and without -ffp-contract=fast, with and without FMA, and with gcc."""
import random, sys
r = random.Random(int(sys.argv[1])); o = []
def expr(t, dp, leaf):
    """(text, bound of the absolute value); products stay below 2**20 for float and 2**40 for double"""
    lim = 2**20 if t == 'float' else 2**40
    if dp == 0 or r.random() < .12: return r.choice(leaf), 8
    k = r.random(); a, x = expr(t, dp - 1, leaf); b, y = expr(t, dp - 1, leaf)
    if k < .08: return f"(-{a})", x
    if k < .22 and x * y * 2 < lim:
        c, z = expr(t, dp - 1, leaf); f = 'fmaf' if t == 'float' else 'fma'
        s = [r.choice(['', '', '-']) for _ in range(3)]
        return f"{r.choice(['', '__builtin_'])}{f}({s[0]}{a}, {s[1]}{b}, {s[2]}{c})", x * y + z
    if k < .32: return f"({a} {r.choice('+-')} {b})", x + y
    if x * y * 2 >= lim: return f"({a} - {b})", x + y
    if k < .42: return f"({a} * {b})", x * y
    c, z = expr(t, dp - 1, leaf); m = f"{a} * {b}"
    return r.choice([f"({m} + {c})", f"({c} + {m})", f"({m} - {c})", f"({c} - {m})", f"(-({m}) - {c})", f"(-({m}) + {c})"]), x * y + z
o.append('#include <math.h>\n#include <stdio.h>\n#define NI __attribute__((noinline))\nstatic double wd(double x) { return (double)((long)x % 9); }\nstatic float wf(float x) { return (float)((int)x % 9); }')
o.append('struct S { float f; double d; double a[4]; } gs = {2, -3, {1, -5, 4, 7}}; double gd = 5; float gf = -4; NI double opq(double x) { gd = -gd; return x; }')
main = []
for n in range(7):
    t = r.choice(['double', 'double', 'float']); w = 'wf' if t == 'float' else 'wd'; s = 'f' if t == 'float' else ''
    g = ['gs.f', 'gf'] if s else ['gs.d', 'gd', 'gs.a[i & 3]']
    lits = [f'1.0{s}', f'(-2.0{s})', f'3.0{s}', f'0.0{s}', f'7.0{s}']; arr = ['A[i]', 'B[i]', 'A[i + 1]', 'p[0]', 'p[i]']
    o.append(f'NI {t} f{n}({t} a, {t} b, {t} c, {t} d, const {t}* restrict A, const {t}* restrict B, {t}* restrict C, {t}* p, int m) {{\n  int i = m & 7; {t} u = a, v = b, s = 0, q = 1;')
    loc = ['a', 'b', 'c', 'd', 'u', 'v', 's', 'q']
    def stmts(ind, lst, dp):
        for _ in range(r.randint(2, 5)):
            e, _b = expr(t, dp, lst); x = r.choice(['u', 'v', 's', 'q', 'u', 'v', 'p[i]', 'C[i]'])
            k = r.random()
            if k < .15: o.append(f'{ind}{{ {t} t = {e}; C[i + 2] = {w}(t); {x} = {w}(t + {r.choice(lst)}); }}')
            elif k < .25: o.append(f'{ind}if ({r.choice(loc)} > {r.choice(loc)}) {x} = {w}({e});')
            elif k < .3 and not s: o.append(f'{ind}{x} = {w}(opq({e}) + {r.choice(loc)} * {r.choice(loc)});')
            else: o.append(f'{ind}{x} = {w}({e});')
    stmts('  ', loc + lits + g + arr, 2 if s else 3)
    for _ in range(r.randint(1, 3)):
        k = r.random(); z = ['A[i]', 'B[i]', 'a', 'b', 'c', 'D[i]'.replace('D', 'C')] + lits
        if k < .45: o.append(f'  for (i = 0; i < m; i++) C[i] = {expr(t, 2, z)[0]};\n  for (i = 0; i < m; i++) C[i] = {w}(C[i]);')
        elif k < .7: o.append(f'  s = 0; for (i = 0; i < m; i++) s {r.choice(["+=", "-="])} {expr(t, 1, z)[0]}; s = {w}(s);')
        else: o.append('  for (i = 0; i < (m & 7); i++) {'); stmts('    ', loc + lits + g + arr, 2); o.append('  }')
        o.append('  i = m & 7;')
    o.append(f'  return {w}({expr(t, 2, loc)[0]}) + 10 * s + 100 * u + 1000 * v + 10000 * q;\n}}')
    main.append(f'  {{ static {t} A[80], B[80], C[80], P[80]; for (int k = 0; k < 9; k++) {{ for (int i = 0; i < 80; i++) {{ A[i] = (i * 7 + k) % 17 - 8; B[i] = (i * 5 + k * 3) % 15 - 7; C[i] = i % 9 - 4; P[i] = i % 7 - 3; }}\n'
                f'    int m = (int[]){{0, 1, 3, 8, 17, 31, 40, 63, 70}}[k]; printf("{n} %d %.17g", k, (double)f{n}(k - 4, 3 - k, k % 3, -k / 2, A, B, C, P, m)); double h = 0; for (int i = 0; i < 80; i++) h = (double)((long)(h * 31 + C[i] + 3 * P[i]) % 1000003); printf(" %.17g %g\\n", h, gd); }} }}')
o.append('int main(void) {\n' + '\n'.join(main) + '\n  return 0;\n}')
print('\n'.join(o))
