#!/usr/bin/env python3
"""Random straight-line code for the vectors of 4 (src/gpu_block_vec.hpp): small local arrays, short loops, butterflies, helpers, neighbouring stores.
  fuzz_block.py <gpucc> [first seed] [seeds]      each seed: one file of 12 functions, gpucc against gcc -O1 -fwrapv
  fuzz_block.py --write <seed> <file>             only writes the program
Reports how many functions became vectors."""
import random, subprocess, sys, os, tempfile
NF = 12
def program(seed):
    R = random.Random(seed); out = ['#include <stdint.h>', '#include <stdio.h>', '#include <string.h>',
        'typedef uint8_t u8; typedef int8_t s8; typedef uint16_t u16; typedef int16_t s16; typedef uint32_t u32; typedef int32_t i32;', '#define NI __attribute__((noinline))',
        'static inline u32 abs2(u32 a) { u32 s = ((a >> 15) & (((u32)1 << 16) + 1)) * ((u16)-1); return (a + s) ^ s; }',
        'static inline int half(int x) { int y = x >> 1; y += x; return y; } static inline s16 cut(int x) { return x * 3; } static inline u8 cub(u32 x) { u32 k = x + 1; return k; }',
        'static void fill(s16 *d, int n, const u8 *p, int ip, const u8 *q, int iq) { for (int y = 0; y < n; y++) { for (int x = 0; x < n; x++) d[x + y * n] = p[x] - q[x]; p += ip; q += iq; } }']
    for f in range(NF):
        ek = R.choice(['u32', 'int', 'int', 's16', 'u16']); ik = R.choice(['u8', 'u8', 's8', 's16', 'u16', 'int', 'u32']); ok = R.choice(['int', 'u32', 's16', 'u16'])
        n = R.choice([4, 4, 4, 8]); flat = R.random() < .5; c = lambda: R.choice(['2', '3', '5', '-1', '7', '1', '0x10001u', '65535'])
        el = lambda a, i, j: '%s[%s * %d + %s]' % (a, i, 4, j) if flat else '%s[%s][%s]' % (a, i, j)
        b = ['NI %s f%d(%s *o, const %s *p, long ip, const %s *q, %s iq, int k) {' % (R.choice(['int', 'u32', 'u16', 'long']), f, ok, ik, ik, R.choice(['long', 'int']))]
        b.append('  %s t[%s], v[%s]; %s a0, a1, a2, a3; u32 sum = 0, sum2 = %s;' % (ek, str(4 * n) if flat else '%d][4' % n, str(4 * n) if flat else '%d][4' % n, R.choice(['u32', 'int', ek]), R.choice(['0', '5', 'k'])))
        helper = flat and n == 4 and ik == 'u8' and ek == 's16' and R.random() < .6
        def term(j):
            r = R.random
            x = 'p[%s]' % j if R.random() < .9 else 'p[%s + 1]' % j
            s = shape
            if s == 0: return '%s - q[%s]' % (x, j)
            if s == 1: return '(u32)(%s - q[%s]) + ((u32)(p[%s + 4] - q[%s + 4]) << %d)' % (x, j, j, j, sh)
            if s == 2: return '%s * %s + q[%s]' % (x, c1, j)
            if s == 3: return '(%s ^ q[%s]) & %s' % (x, j, c1)
            if s == 4: return '(%s)(%s + (q[%s] >> 1))' % (R.choice(['s16', 'u16', 'u32']) if False else cast, x, j)
            if s == 5: return '(p[2 * %s] + p[2 * %s + 1]) + ((u32)(p[2 * %s] - p[2 * %s + 1]) << 16)' % (j, j, j, j)
            return '%s + k' % x
        shape, sh, c1, cast = R.randrange(7), R.choice([16, 8, 1]), c(), R.choice(['s16', 'u16', 'u32', 's8'])
        fly = lambda d, s: R.choice([
            '{ u32 t0 = %s + %s, t1 = %s - %s, t2 = %s + %s, t3 = %s - %s; %s = t0 + t2; %s = t0 - t2; %s = t1 + t3; %s = t1 - t3; }' % (s[0], s[1], s[0], s[1], s[2], s[3], s[2], s[3], d[0], d[2], d[1], d[3]),
            '{ int x = %s + %s, y = %s + %s, z = %s - %s, w = %s - %s; %s = x + y; %s = 2*z + w; %s = x - y; %s = z - 2*w; }' % (s[0], s[3], s[1], s[2], s[0], s[3], s[1], s[2], d[0], d[1], d[2], d[3]),
            '{ int x = %s + %s, y = %s - %s, z = (%s >> 1) - %s, w = %s + (%s >> 1); %s = x + w; %s = y + z; %s = y - z; %s = x - w; }' % (s[0], s[2], s[0], s[2], s[1], s[3], s[1], s[3], d[0], d[1], d[2], d[3])])
        if helper: b.append('  fill(t, 4, p, 16, q, 32);')
        else:
            st = R.random()
            hd = '  for (int i = 0; i < %d; i++, p += ip, q += iq) {' % n if st < .6 else '  for (int i = 0; i < %d; i++) {' % n
            tl = ' }' if st < .6 else R.choice([' p += ip; q += iq; }', ' p = p + ip; q += iq; }'])
            if R.random() < .5: b.append(hd + ' a0 = %s; a1 = %s; a2 = %s; a3 = %s; ' % tuple(term(j) for j in range(4)) + fly([el('t', 'i', j) for j in range(4)], ['a0', 'a1', 'a2', 'a3']) + tl)
            else: b.append(hd + ' for (int j = 0; j < 4; j++) %s = %s;' % (el('t', 'i', 'j'), term('j')) + tl)
        src = 't'
        for _ in range(R.choice([0, 1, 1, 2])):
            dst = 'v' if src == 't' else 't'; w = R.random()
            if n == 4 and w < .7:
                a, d = (0, 1) if R.random() < .5 else (1, 0)
                g = lambda A, tr: [el(A, 'i', j) if tr else el(A, j, 'i') for j in range(4)]
                b.append('  for (int i = 0; i < 4; i++) ' + fly(g(dst, a), g(src, d)))
            elif w < .85: b.append('  for (int i = 0; i < %d; i++) for (int j = 0; j < 4; j++) %s = %s * %s %s %s;' % (n, el(dst, 'i', 'j'), el(src, 'i', 'j'), c(), R.choice(['+', '-', '^', '&', '|']), R.choice(['k', c(), el(src, 'i', '3 - j')])))
            else: b.append('  for (int i = 0; i < %d; i++) { %s }' % (n, fly([el(dst, 'i', j) for j in range(4)], [el(src, 'i', j) for j in range(4)])))
            src = dst
        red = R.choice(['abs2(%s)', '%s', '%s * 3', 'half(%s)', '(u32)cut(%s)', 'cub(%s)', '(%s ^ 5)', '(%s >> 3)'])
        kind = R.randrange(4)
        if kind in (0, 2):
            x = R.random()
            if n == 4 and x < .5: b.append('  for (int i = 0; i < 4; i++) { ' + fly(['a0', 'a1', 'a2', 'a3'], [el(src, j, 'i') for j in range(4)]) + ' sum += %s; }' % ' + '.join(red % ('a%d' % j) for j in range(4)))
            else: b.append('  for (int i = 0; i < %d; i++) for (int j = 0; j < 4; j++) { sum += %s; %s }' % (n, red % el(src, 'i', 'j'), 'sum2 %s= %s;' % (R.choice('+-^'), el(src, 'i', 'j')) if R.random() < .3 else ''))
        if kind in (1, 2):
            tr = n == 4 and R.random() < .5; e = el(src, 'j', 'i') if tr else el(src, 'i', 'j'); off = R.choice(['', ' + 2'])
            b.append('  for (int i = 0; i < %d; i++) for (int j = 0; j < 4; j++) o[i * %d + j%s] = %s;' % (n, R.choice([4, 4, 4, 6]), off, R.choice(['%s', '%s + 1', '(%s + 32) >> 6', '%s * 2 - k']) % e))
        if kind == 3: b.append('  for (int i = 0; i < 4; i++) { o[i] += %s; o[i + 4] = o[i] - %s; }' % (el(src, 'i', 1), el(src, 'i', 2)))
        if R.random() < .15: b.append('  if (k > 3) { o[1] ^= sum; sum += %s; }' % (el(src, 1, 2) if R.random() < .4 else 'k'))
        b.append('  return %s; }' % R.choice(['sum + (sum2 << 1)', '(((u16)sum) + (sum >> 16)) >> 1', 'sum ^ sum2', '(u16)sum - sum2 + (p - q > 0)*0']))
        out.append('\n'.join(b))
    out.append('static u32 A[700], B[700], O[300]; static unsigned long h = 11; static void hash(const void *p, int n) { const u8 *c = p; while (n--) h = h * 1000003 + *c++; }')
    out.append('static void reset(int s) { for (int i = 0; i < 700; i++) { A[i] = (i + s) * 2654435761u; B[i] = (i * 7 + s) * 40503u * 65599u; } for (int i = 0; i < 300; i++) O[i] = i * 77777u + s; }')
    out.append('int main(void) { for (int s = 0; s < 24; s++) { int a = s & 3, k = s * 5 - 20;')
    for f in range(NF):
        out.append('  reset(s); h = h * 31 + (unsigned long)f%d((void *)(O + 8), (void *)((char *)A + 400 + a * 4), s %% 3 ? 16 : -5, (void *)((char *)B + 400 + a * 8), 9 + a, k); hash(O, sizeof O);' % f)
        out.append('  reset(s); h = h * 31 + (unsigned long)f%d((void *)(A + 30 + s), (void *)(A + 32), 12, (void *)(A + 36 + a), 20, k); hash(A, sizeof A); if (s > 21) printf("f%d %%lx\\n", h);' % (f, f))
    out.append('} printf("%lx\\n", h); return 0; }')
    return '\n'.join(out) + '\n'
def main():
    if sys.argv[1] == '--write': open(sys.argv[3], 'w').write(program(int(sys.argv[2]))); return 0
    g, s0, ns = os.path.abspath(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 1, int(sys.argv[3]) if len(sys.argv) > 3 else 10
    W = tempfile.mkdtemp(prefix='gpucc-block-'); taken = bad = 0; run = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'grun.sh')
    for s in range(s0, s0 + ns):
        c = '%s/b%d.c' % (W, s); open(c, 'w').write(program(s))
        subprocess.run(['gcc', '-O1', '-fwrapv', '-w', c, '-o', W + '/g'], check=True); want = subprocess.run([W + '/g'], capture_output=True, text=True).stdout
        r = subprocess.run([run, '60', g, '-fvectorize-report', '-w', c, '-o', W + '/n'], capture_output=True, text=True); taken += r.stderr.count('straight-line code') + r.stdout.count('straight-line code')
        got = subprocess.run([W + '/n'], capture_output=True, text=True).stdout if r.returncode == 0 else 'no program: ' + r.stderr[-300:]
        if got != want: bad += 1; print('seed %d %s: %s' % (s, 'differs' if r.returncode == 0 else 'NOT COMPILED, exit status %d, %s' % (r.returncode, got[:200]), c)); continue
        os.unlink(c)
    print('%d programs, %d of %d functions in vectors, %d wrong' % (ns, taken, ns * NF, bad)); return 1 if bad else 0
if __name__ == '__main__': sys.exit(main())
