#!/usr/bin/env python3
"""Random programs around floating-point locals: fuzz_fp.py SEED > prog.c
Doubles and floats that live across loops, branches, calls, address-taking and vectorisable loops.
Every operation keeps values bounded; the output (bit patterns) must be what gcc -O0 prints."""
import random, sys
r = random.Random(int(sys.argv[1]))
out = []
def func(k):
    nd, nf = r.randint(2, 18), r.randint(0, 5)
    D = ['d%d' % i for i in range(nd)]; F = ['f%d' % i for i in range(nf)]
    V = D + F
    addr = [v for v in D if r.random() < 0.12]
    arr = r.random() < 0.4
    L = ['static __attribute__((noinline)) double fn%d(int n, double *p, double *q, float *w) {' % k]
    big = r.choice([4, 40, 400])
    if arr: L.append('  double loc[%d]; for (int i = 0; i < %d; i++) loc[i] = i * 0.5;' % (big, big))
    for i, v in enumerate(V): L.append('  %s %s = %s;' % ('double' if v[0] == 'd' else 'float', v, r.choice(['%d.25' % i, 'p[%d]' % (i % 8), 'w[%d]' % (i % 8)])))
    lv = []
    def atom():
        c = r.random()
        if c < .6: return r.choice(V)
        if c < .7: return '%d.5' % r.randint(-3, 3)
        ix = r.choice(lv) if lv else str(r.randint(0, 7))
        if arr and c < .78: return 'loc[%s %% %d]' % (ix, big)
        return r.choice(['p[%s]', 'q[%s]', 'w[%s]']) % ix
    def expr(): return r.choice(['%s * 0.5 + %s', '%s - %s * 0.25', '(%s + %s) * 0.375', '0.5 * %s + 0.125 * %s', '-(%s) * 0.75 + %s']) % (atom(), atom())
    def stmt(ind, depth):
        c = r.random(); pad = '  ' * ind
        if c < .55: v = r.choice(V); L.append('%s%s = (%s) * 0.5;' % (pad, v, expr()))
        elif c < .62: L.append('%s{ double t = %s; %s = %s; %s = t * 0.5; }' % (pad, r.choice(V), r.choice(V), r.choice(V), r.choice(V)))
        elif c < .68 and addr: L.append('%stouch(&%s);' % (pad, r.choice(addr)))
        elif c < .72: L.append('%s%s = ext(%s);' % (pad, r.choice(V), atom()))
        elif c < .75: u = r.choice(V); L.append('%s%s = (%s < 1e6 && %s > -1e6) ? (int)(%s * 8) : 3;' % (pad, r.choice(V), u, u, u))
        elif c < .86 and depth < 4:
            L.append('%sif (%s %s %s) {' % (pad, atom(), r.choice('<>'), atom()))
            for _ in range(r.randint(1, 3)): stmt(ind + 1, depth + 1)
            if r.random() < .5:
                L.append(pad + '} else {')
                for _ in range(r.randint(1, 3)): stmt(ind + 1, depth + 1)
            L.append(pad + '}')
        elif len(lv) < 2 and depth < 4:
            i = 'i%d' % len(L)
            L.append('%sfor (int %s = 0; %s < %s; %s++) {' % (pad, i, i, r.choice(['n', '7', 'n / 2']), i)); lv.append(i)
            for _ in range(r.randint(1, 4)): stmt(ind + 1, depth + 1)
            if r.random() < .15: L.append('%s  if (%s > 100) break;' % (pad, r.choice(V)))
            lv.pop(); L.append(pad + '}')
        else: L.append('%sfor (int i = 0; i < n; i++) q[i] = (q[i] + p[i] * 0.5) * 0.5;' % pad)
    for _ in range(r.randint(5, 14)): stmt(1, 0)
    L.append('  return ' + ' + '.join('%s * %d' % (v, i + 1) for i, v in enumerate(V)) + ';\n}')
    out.extend(L)
NF = 6
for k in range(NF): func(k)
print('#include <stdio.h>\n#include <string.h>\nstatic double P[64], Q[64]; static float W[64];\n'
      'static __attribute__((noinline)) double ext(double v) { return v * 0.5 + 0.25; }\n'
      'static __attribute__((noinline)) void touch(double *p) { *p = *p * 0.5 - 1.0; }')
print('\n'.join(out))
print('int main(void) { for (int i = 0; i < 64; i++) { P[i] = (i * 13 % 11) * 0.3 - 1; Q[i] = i * 0.07; W[i] = 1.0f / (i + 1); }\n'
      '  double (*f[])(int, double *, double *, float *) = {' + ', '.join('fn%d' % k for k in range(NF)) + '};\n'
      '  for (int n = 0; n < 40; n += 13) for (int k = 0; k < %d; k++) { double v = f[k](n, P, Q, W); unsigned long u; memcpy(&u, &v, 8); printf("%%d %%d %%lx\\n", n, k, u); }\n'
      '  double s = 0; for (int i = 0; i < 64; i++) s = s * 0.5 + Q[i]; printf("%%.17g\\n", s); return 0; }' % NF)
