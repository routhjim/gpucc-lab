#!/usr/bin/env python3
# fuzz_tight.py <seed> [functions]: one C program of random loops with constant trip counts inside another loop,
# and loops that count down to zero (docs/vectorize.md, "Constant trip counts"). Every function returns or stores all it computed.
import random, sys
R = random.Random(int(sys.argv[1])); K = int(sys.argv[2]) if len(sys.argv) > 2 else 12
ALL = {'u8': 'unsigned char', 'i16': 'short', 'u16': 'unsigned short', 'i32': 'int', 'u32': 'unsigned', 'i64': 'long', 'f32': 'float', 'f64': 'double'}


def nest(n):
    t = R.choice(['i32', 'u32', 'f32', 'f64', 'i64', 'u8', 'i16']); T = ALL[t]; fp = t[0] == 'f'
    w = R.choice([4, 6, 8, 8, 12, 16, 16, 16, 20, 24, 32, 64]); h = R.choice(['8', '3', '1', 'h', 'h'])
    at = 'int' if t in ('u8', 'i16') else T
    row = R.choice(['acc', 'acc + 4', 'acc + w0']); op = R.choice(['+=', '-=', '+=', '^=' if not fp else '+='])
    src = R.choice(['p[x]', 'p[x] * q[x]' if t != 'i64' else 'p[x] - q[x]', 'p[x] - q[x]', '(p[x] + %s)' % R.choice(['y0', '3', 'k']), 'q[y * 2 + x]', 'p[x] * q[y]' if t != 'i64' else 'q[y]'])
    b, pre, post = [], '', ''
    if R.random() < .6 and t in ('u8', 'i32', 'u32', 'i16', 'i64'):
        b.append('s %s %s;' % (R.choice(['+=', '-=']), 'abs(p[x] - q[x])' if t == 'u8' else src.replace('y0', 'k')))
    if R.random() < .6 or not b:
        b.append('%s[%sx] %s %s;' % (R.choice(['acc', 'acc', 'acc', 'o']), R.choice(['', '', '4 + ', 'w0 + ', 'y + ']), op, src.replace('y0', 'k')))
    if t in ('i32', 'u32', 'i64', 'f32', 'f64') and R.random() < .25: b.append(R.choice(['if (p[x] > m) m = p[x];', 'm = p[x] < m ? p[x] : m;']))
    if R.random() < .15: b.append('o[x] = acc[x];')
    tail = R.choice(['', 'p += sp; q += sq;', 'p += sp;', 'p += sp; k++;', 'p += k & 3; k += 2;', 's += k;', 'w0 ^= 1;'])
    yh = 'for (int y = 0; y < %s; y++)' % h
    return ('NI long f%d(%s *p, %s *q, %s *o, int sp, int sq, int h, int k, int w0) { %s acc[128]; %s s = 1; %s m = 3; for (int j = 0; j < 128; j++) acc[j] = (%s)(j %% 7);\n  %s { for (int x = 0; x < %d; x++) { %s } %s }\n'
            '  double r = 0; for (int j = 0; j < 128; j++) r = r * 0.9 + (double)acc[j]; return (long)s * 31 + (long)r + (long)m; }' % (n, T, T, T, at if not fp else T, 'int' if t in ('u8', 'i16') else 'long' if fp else T, T, at if not fp else T, yh, w, ' '.join(b), tail), t,
            'f%d(A_%s + o1, B_%s + o2, C_%s, 5, 9, n %% 9, 3, 2)' % (n, t, t, t))


def down(n):
    t = R.choice(['u16', 'i16', 'i32', 'u32', 'u8', 'f32']); T = ALL[t]; M = 'float' if t == 'f32' else R.choice(['int', 'unsigned'])
    e = R.choice(['m >= w ? m - w : 0', 'm + w', 'm * 3 - w', 'm < w ? w : m', '(m & w) | 1' if t != 'f32' else 'm * w', 'w'])
    b = 'm = *--p; *p = (%s)(%s);' % (T, e) if R.random() < .85 else '*--p = %s;' % e.replace('m', 'w')
    return ('NI long f%d(%s *p, %s n, %s w) { %s m = 0; do { %s } while (--n); return (long)m * 9 + *p + (long)n; }' % (n, T, R.choice(['int', 'unsigned', 'long']), M, M, b), t, 'f%d(A_%s + o1 + n + 1, n + 1, 11)' % (n, t))


F = [R.choice([nest, nest, down])(i) for i in range(K)]
print('#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n#define NI __attribute__((noinline))')
for f in F: print(f[0])
print('static unsigned rs = 9; static int rnd(void) { rs = rs * 1664525u + 1013904223u; return (int)(rs >> 9) % 41 - 20; }')
ts = sorted(set(f[1] for f in F))
for t in ts: print('static %s A_%s[1000], B_%s[1000], C_%s[1000];' % (ALL[t], t, t, t))
print('int main(void) { for (int n = 0; n < 90; n += n < 20 ? 1 : 17) { int o1 = n % 5, o2 = n % 3;')
for f in F:
    t = f[1]
    print('  for (int j = 0; j < 1000; j++) { A_%s[j] = (%s)rnd(); B_%s[j] = (%s)rnd(); C_%s[j] = 0; }' % (t, ALL[t], t, ALL[t], t))
    print('  { long r = %s; unsigned long h = 0, q = 0; for (int j = 0; j < 1000; j++) { memcpy(&q, &A_%s[j], sizeof A_%s[j]); h = h * 1099511628211ul ^ q; memcpy(&q, &C_%s[j], sizeof C_%s[j]); h = h * 31 ^ q; } printf("%s %%d %%ld %%lx\\n", n, r, h); }' % (f[2], t, t, t, t, f[2][:f[2].index('(')]))
print('} return 0; }')
