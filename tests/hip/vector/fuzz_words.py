#!/usr/bin/env python3
"""Random loops over bytes and words for the lanes of 16 bits (src/gpu_vec_word.hpp): shifts, clips, sums of products, factors known at run time, rows.
  fuzz_words.py <gpucc> [first seed] [seeds]      each seed: one file of 16 functions, gpucc against gcc -O1 -fwrapv
  fuzz_words.py --write <seed> <file>             only writes the program
Values are drawn from the ends of the types; counts run from 0 to 70; some calls overlap. Reports how many loops went to lanes of 16 bits."""
import random, subprocess, sys, os, tempfile
NF = 16
def program(seed):
    R = random.Random(seed); ch = R.choice
    o = ['#include <stdint.h>', '#include <stdio.h>', '#include <string.h>', 'typedef uint8_t u8; typedef int8_t s8; typedef uint16_t u16; typedef int16_t s16; typedef uint32_t u32;', '#define NI __attribute__((noinline))',
         'static inline u8 cl1(int x) { return (x & ~255) ? (-x) >> 31 & 255 : x; } static u8 cl2(int x) { return x < 0 ? 0 : x > 255 ? 255 : x; } static inline u8 cl3(int v) { return v >= 256 ? 255 : 0 <= v ? v : 0; }',
         'static int cl4(int v) { return v > 255 ? 255 : v <= 0 ? 0 : v; } static u8 no1(int x) { return x < 0 ? 0 : x > 255 ? 254 : x; } static u8 no2(int x) { return x < -1 ? 0 : x > 255 ? 255 : x; }',
         'static inline int mix2(int a, int b) { return (a * 3 - b) >> 1; } static u32 H = 1; static void mix(const void *p, int n) { const u8 *q = p; for (int i = 0; i < n; i++) H = H * 16777619u ^ q[i]; }']
    calls = []
    for f in range(NF):
        ta, tb = ch(['u8', 'u8', 'u8', 's8', 's16', 'u16']), ch(['u8', 'u8', 's8', 's16', 'u16'])
        small = ta in ('u8', 's8') and tb in ('u8', 's8')
        K = [1, 2, 3, 5, 20, 64, 127, 128] if small else [1, 2, 3, 5]
        rowed = R.random() < .4; V = 'x'
        two = ta == 'u8' and tb == 'u8' and not rowed and R.random() < .15
        def el(two_ok=True):
            a = ch(['a', 'b'])
            if two and a == 'a': return '(a[2 * x] - a[2 * x + 1])' if R.random() < .5 else '(a[2 * x] + a[2 * x + 1])'
            e = '%s[x%s]' % (a, ch(['', '', ' + 1', ' + 2', ' - 1']))
            r = R.random()
            if r < .1: e = '(%s >> %d)' % (e, R.randrange(1, 9))
            elif r < .17: e = '(%s & %d)' % (e, ch([15, 255, 127, 0x7fff]))
            elif r < .2: e = '(short)%s' % e
            elif r < .24: e = '(~%s)' % e
            return e
        def lin():
            t = []
            for _ in range(ch([1, 2, 2, 3, 4])):
                r = R.random(); k = ch(K)
                t.append('%d * %s' % (k, el()) if r < .5 else '%s * f' % el() if r < .6 else '%s * f + %s * g' % (el(), el()) if r < .68 else '(%s << %d)' % (el(), R.randrange(0, 8)) if r < .76 else el())
            e = t[0]
            for x in t[1:]: e += ch([' + ', ' + ', ' - ']) + x
            return e
        kind = R.random(); n = 'n'; fixed = None
        if R.random() < .25: fixed = ch([8, 12, 16, 20, 24, 31, 32, 40, 64]); n = str(fixed)
        sig = 'const %s *a, const %s *b, int n, int f, int g' % (ta, tb)
        if kind < .4:
            ty = ch(['int', 'u32', 'int', 'long'])
            prod = lambda: '%s * %s' % (el(), el()) if R.random() < .7 else '(%s) * %d' % (el(), ch([1, 7, -3, 32767, -32768, 32768]))
            d = R.random()
            if d < .35: body = 'int d = %s - %s; s += d * d;' % (el(), el())
            elif d < .6: body = 's += %s;' % prod()
            elif d < .8: body = 's %s= %s %s %s;' % (ch('+-'), prod(), ch('+-'), prod())
            else: body = 's += %s; t += %s;' % (prod(), el())
            if rowed: o.append('NI %s f%d(%s, int h) { %s s = 1; u32 t = 0; for (int y = 0; y < h; y++) { for (int x = 0; x < %s; x++) { %s } a += n; b += 3; } return s + t; }' % (ty, f, sig, ty, n, body))
            else: o.append('NI %s f%d(%s, int h) { %s s = 1; u32 t = 0; for (int x = 0; x < %s; x++) { %s } return s + t; }' % (ty, f, sig, ty, n, body))
            calls.append('{ long r = f%d((const %s *)(A + 64), (const %s *)(B + 64), n, F[i %% 9], F[(i + n) %% 9], n %% 5); mix(&r, 8); }' % (f, ta, tb))
        else:
            td = ch(['u8', 'u8', 'u8', 's16', 'u16', 's8'])
            r = R.random(); sh = R.randrange(0, 11); e = lin()
            if r < .5: e = '(%s + %d) >> %d' % (e, ch([0, 1 << sh >> 1, 16]), sh)
            elif r < .6: e = '(%s) >> (g & 7)' % e
            elif r < .68: e = 'mix2(%s, %s)' % (e, el())
            if td == 'u8' and R.random() < .6: e = '%s(%s)' % (ch(['cl1', 'cl2', 'cl3', 'cl4', 'no1', 'no2']), e)
            elif R.random() < .1: e = '(u8)(%s)' % e
            if R.random() < .2 and not rowed: st = 'int v = %s; d[x] = v; c[x] = (v + 3) >> 2;' % e
            elif R.random() < .2 and not rowed: st = 'd[x] = %s; s += %s;' % (e, ch(['a[x] * b[x]', 'a[x] + f2', '(b[x + 1] + f2) * 3', 'a[x] - b[x]']))
            else: st = 'd[x] = %s;' % e
            if rowed and R.random() < .5: lp = 'for (int y = 0; y < h; y++, d += n + 5, a += n, b += 9) for (int x = 0; x < %s; x++) %s' % (n, st)
            elif rowed: lp = 'for (int y = 0; y < h; y++) { for (int x = 0; x < %s; x++) { %s } d += 70; %s }' % (n, st, ch(['a += 5; b += n;', 'a = b_; b_ += 11;' if ta == tb else 'a += 11;']))
            else: lp = 'for (int x = 0; x < %s; x++) { %s }' % (n, st)
            o.append('NI void f%d(%s *d, s16 *c, %s, int h) { const %s *b_ = b; short f2 = f; int s = 0; %s c[-1] = s; c[-2] = s >> 16; }' % (f, td, sig, tb, lp))
            over = ch(['(%s *)(D + 64)' % td] * 4 + ['(%s *)(A + 64)' % td, '(%s *)(A + 64 + %d)' % (td, ch([2, 4, 8, 16, 32, 66])), '(%s *)(B + 62)' % td])
            calls.append('{ memcpy(A, A0, sizeof A); memcpy(B, B0, sizeof B); memset(D, 5, sizeof D); memset(C, 5, sizeof C); f%d(%s, (s16 *)(C + 64), (const %s *)(A + 64), (const %s *)(B + 64), n, F[i %% 9], F[(i + n) %% 9], n %% 6); mix(A, sizeof A); mix(B, sizeof B); mix(C, sizeof C); mix(D, sizeof D); }' % (f, over, ta, tb))
    o.append('static int F[9] = {0, 1, 64, 100, 156, 256, -7, 300, 70000}; static _Alignas(8) u8 A[1400], B[1400], C[1400], D[1400], A0[1400], B0[1400];')
    o.append('int main(void) { u32 r = %d; for (int i = 0; i < 8; i++) { for (int j = 0; j < 1400; j++) { r = r * 1103515245 + 12345; u32 v = r >> 16; A0[j] = i == 0 ? 255 : i == 1 ? 0x80 * (j & 1) : i == 2 ? (v & 1 ? 255 : 0) : i == 3 ? (j & 1 ? 0x7f : 0xff) : v; B0[j] = i == 0 ? 0 : i == 1 ? 0x80 * (j & 1) : i == 2 ? (v & 2 ? 255 : 0) : i == 4 ? 255 : v >> 5; }' % (seed * 7 + 1))
    o.append('  memcpy(A, A0, sizeof A); memcpy(B, B0, sizeof B); for (int n = 0; n < 70; n += n < 36 ? 1 : 11) {')
    o += ['    ' + c + (' if (n == 33) printf("%%d %d %%08x\\n", i, H);' % k) for k, c in enumerate(calls)]
    o.append('  } } printf("%08x\\n", H); return 0; }')
    return '\n'.join(o) + '\n'
if __name__ == '__main__':
    if sys.argv[1] == '--write': open(sys.argv[3], 'w').write(program(int(sys.argv[2]))); sys.exit()
    g, a, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1, int(sys.argv[3]) if len(sys.argv) > 3 else 20
    bad = words = loops = 0
    with tempfile.TemporaryDirectory() as W:
        for s in range(a, a + n):
            p = W + '/%d' % s; open(p + '.c', 'w').write(program(s))
            subprocess.run(['gcc', '-O1', '-fwrapv', '-w', p + '.c', '-o', p + '.g'], check=True)
            r = subprocess.run([g, '-w', '-fvectorize-report', p + '.c', '-o', p + '.n'], capture_output=True, text=True)
            words += r.stderr.count('lanes of 16 bits'); loops += r.stderr.count('elements per vector')
            x = subprocess.run([p + '.g'], capture_output=True).stdout
            try: y = subprocess.run([p + '.n'], capture_output=True, timeout=60).stdout
            except Exception as e: y = str(e).encode()
            if x != y:
                bad += 1; i = next((k for k, (u, v) in enumerate(zip(x.split(b'\n'), y.split(b'\n'))) if u != v), -1)
                print('WRONG seed %d: %s (%s)' % (s, x.split(b'\n')[i].decode(), r.stderr[-300:] if r.returncode else 'output'), flush=True)
    print('%d programs, %d vector loops, %d in lanes of 16 bits, %d wrong' % (n, loops, words, bad)); sys.exit(bad > 0)
