#!/usr/bin/env python3
# fuzz_walk.py <seed> [functions]: one C program of random loops that step pointers, use structure members and plain char
# (docs/vectorize.md, "Stepped pointers", "Structure members"). Pointers overlap in part of the calls. Built by gcc with -fwrapv -fno-strict-aliasing.
import random, sys
R = random.Random(int(sys.argv[1])); K = int(sys.argv[2]) if len(sys.argv) > 2 else 14
ALL = {'c': 'char', 'u8': 'unsigned char', 'i16': 'short', 'i32': 'int', 'u32': 'unsigned', 'i64': 'long', 'f32': 'float', 'f64': 'double'}


def expr(e, fp, d=0):
    r = R.random()
    if d > 1 or r < .45: return R.choice(e)
    if r < .55: return str(R.randint(1, 9))
    return '(%s %s %s)' % (expr(e, fp, d + 1), R.choice(['+', '-', '*'] + ([] if fp else ['^', '&', '|'])), expr(e, fp, d + 1))


def walk(n):
    t = R.choice(list(ALL)); T = ALL[t]; fp = t[0] == 'f'; u = R.choice([t, t, t, 'c' if not fp else t]); U = ALL[u]; cnt = R.choice(['int', 'int', 'long', 'unsigned'])
    form = R.choice(['head', 'body', 'dec', 'pre', 'gt', 'do', 'end', 'forgt']); op = R.choice(['=', '=', '+=', '-=']); acc = R.random() < .3 and not fp
    head = form == 'head'; i = 'i' if form in ('head', 'body') else None
    if head: st = '*d %s %s;' % (op, expr(['*s', 's[1]', '*(s + 2)', 'k', '*d'], fp)); step = ''
    else:
        ord_ = R.randint(0, 3)
        if ord_ == 0 and op == '=': st, step = '*d++ = %s;' % expr(['k', '3'], fp).replace('3', '*s++', 1), None
        else: st, step = '*d %s %s;' % (op, expr(['*s', 's[1]', 'k', '*d'], fp)), 1
        if step is None and '*s++' not in st: st += ' s++;'
        if step: st += R.choice([' d++; s++;', ' s++; d++;', ' d += 1; ++s;'])
        if step and R.random() < .25: st = st.replace(' s++;', '').replace('++s;', ''); st = 's++; ' + st if 's++' not in st else st
    if acc: st = 'r += *%s; ' % ('d' if head or not st.startswith('s++') else 'd') + st if not st.startswith('*d++') else st
    loop = {'head': 'int i; for (i = %d; i < n; i++, d++, s++) { %s }' % (R.randint(0, 2), st), 'body': 'for (int i = 0; i %s n; i++) { %s }' % (R.choice(['<', '<=']), st),
            'dec': 'while (n%s--) { %s }' % ('', st), 'pre': 'while (--n %s 0) { %s }' % ('>=' if cnt != 'unsigned' else '!=', st), 'gt': 'while (n > 0) { %s n--; }' % st, 'do': 'do { %s } while (--n);' % st,
            'end': '%s *e = d + n; while (d < e) { %s }' % (T, st), 'forgt': 'for (; n > 0; n--) { %s }' % st}[form]
    return ('NI long f%d(%s *d, %s *s, %s n, %s k) { %s *d0 = d; %s *s0 = s; long r = 0; %s return r * 3 + (d - d0) * 1000 + (s - s0) * 7 + (long)n; }' % (n, T, U, cnt, 'int' if not fp else T, T, U, loop), t, u, 'N + 1' if form in ('do', 'pre') else 'N', 0)


def const(v):
    """The number v, often as an expression (`150-7`)."""
    a = R.randint(1, 9); return R.choice(['%d' % v, '%d-%d' % (v + a, a), '(%d + %d)' % (v // 2, v - v // 2), '%d * %d + %d' % (v // a, a, v % a), '%d - %d %% %d / 2' % (v + 3, 7 + 10 * a, 10), '%d - (%d - 1)' % (v + a, a + 1)])


def ahead(n):
    """Loads and stores of one array (and of a second that may overlap it) at different distances, in every order."""
    t = R.choice(list(ALL)); T = ALL[t]; fp = t[0] == 'f'; far = R.choice([1, 1, 2, 3, 9])
    at = lambda: 'i' if R.random() < .5 else 'i + %d' % R.randint(1, far)
    val = lambda: R.choice(['d[%s]', 'd[%s]', 's[%s]']) % at() if R.random() < .85 else 'k'
    def st():
        l = '%s[%s]' % (R.choice('ddds'), 'i' if R.random() < .85 else at()); r = R.random()
        if r < .45: return '%s = %s;' % (l, val())
        if r < .6: return '%s = %d;' % (l, R.randint(-1, 300))
        if r < .7: return '%s += %s;' % (l, val())
        if r < .8: return '{ %s t = %s; %s = t %s %s; }' % (T, val(), l, R.choice('+-'), val())
        return '%s = %s %s %s;' % (l, val(), R.choice('+-' if fp else '+-*^&'), val())
    b = ' '.join(st() for _ in range(R.choice([1, 1, 1, 2, 2, 3]))) + (' r += d[%s];' % at() if R.random() < .15 and not fp else '')
    return ('NI long f%d(%s *d, %s *s, int n, %s k) { long r = 0; for (int i = 0; i < %s; i++) { %s } return r; }' % (n, T, T, T, 'n' if R.random() < .6 else const(R.choice([5, 9, 17, 31, 33, 45, 64, 100])), b), t, t, 'N', 0)


def short(n):
    """Constant trip counts of every size, several stores, elements read in pairs."""
    t = R.choice(list(ALL)); T = ALL[t]; fp = t[0] == 'f'; u = R.choice([t, 'u8', 'c', 'i16']) if not fp else t; U = ALL[u]; N = R.choice([5, 9, 17, 20, 21, 31, 33, 45, 63, 100, 143])
    src = ['s[i]', 's[i + 1]', 'k'] + (['s[2 * i]', 's[2 * i + 1]'] if R.random() < .5 and not fp else []) + (['i'] if R.random() < .2 else [])
    b = 'd[i%s] = %s;' % (R.choice(['', '', ' + 1', ' + o']), expr(src, fp)) + (' e[i] = %s;' % expr(src, fp) if R.random() < .4 else '') + (' r += s[i];' if R.random() < .15 and not fp else '')
    return ('NI long f%d(%s *d, %s *s, int o, %s k) { %s *e = d + 150; long r = 0; for (int i = %d; i < %s; i++) { %s } return r; }' % (n, T, U, 'int' if not fp else T, T, R.choice([0, 0, 1]), const(N), b), t, u, 'o', 0)


def member(n):
    t = R.choice(list(ALL)); T = ALL[t]; fp = t[0] == 'f'
    lhs = R.choice(['s->x[i]', 's->a[i]', 's->in.y[i]', 'p[i]', 'p[i + s->o / 2]', 's->q->a[i]']); b = R.choice(['s->n', 's->q->n', 's->n / 2', 'n'])
    st = '%s %s %s;' % (lhs, R.choice(['=', '=', '+=', '-=']), expr(['i', 's->x[i]', 'p[i]', 's->k', 's->a[i]', 's->a[i + 1]', 's->in.y[i]', 's->q->k'], fp))
    if R.random() < .3 and not fp: st += ' r += %s;' % R.choice(['p[i]', 's->a[i]', 's->n'])
    return 'struct S%d { int n; %s k; %s *x; int o; %s a[130]; struct { int z; %s *y; } in; struct S%d *q; };\nNI long f%d(struct S%d *s, %s *p, int n) { long r = 0; %s for (i = 0; i < %s; i++) { %s } return r * 3 + i; }' % (n, T, T, T, T, n, n, n, T, 'int i;' if R.random() < .7 else 'long i;', b, st), t, t, n, 1


F = [R.choice([walk, member, short, ahead])(i) for i in range(K)]
print('#include <stdio.h>\n#include <string.h>\n#define NI __attribute__((noinline))\nstatic unsigned rs = 9; static int rnd(void) { rs = rs * 1664525u + 1013904223u; return (int)(rs >> 9) % 41 - 20; }')
print('static unsigned long H; static void hash(const void *p, unsigned long n) { const unsigned char *q = p; while (n-- > 0) H = H * 1099511628211ul ^ *q++; }')
for f in F: print(f[0])
print('static long A[700], B[700];\nint main(void) { for (int N = 0; N < 125; N += N < 36 ? 1 : 22) for (int o = 0; o < 4; o++) {')
for x, (src, t, u, a, m) in enumerate(F):
    T, U = ALL[t], ALL[u]
    print(' { H = 5; %s *d = (%s *)A + 3; %s *s = (%s *)B + 4; for (int j = 0; j < 300; j++) { ((%s *)A)[j] = (%s)rnd(); ((%s *)B)[j] = (%s)rnd(); }' % (T, T, U, U, T, T, U, U))
    if m:
        print('   static struct S%d z, y; memset(&z, 0, sizeof z); memset(&y, 0, sizeof y); for (int j = 0; j < 130; j++) { z.a[j] = (%s)rnd(); y.a[j] = (%s)rnd(); } z.n = N; z.k = (%s)3; z.x = d; z.o = o; z.in.y = s; z.q = &y; y.n = N; y.k = (%s)2; y.x = d; y.q = &z; y.in.y = s;' % (x, T, T, T, T))
        print('   if (o == 1) z.in.y = d + 2; if (o == 2) z.x = z.a; if (o == 3) { z.q = &z; z.x = y.a + 1; }')
        print('   long r = f%d(&z, o == 2 ? z.a + 3 : s, N); hash(z.a, sizeof z.a); hash(y.a, sizeof y.a); printf("%d %%d %%d %%ld %%d " , N, o, r, z.n); ' % (x, x))
    else:
        print('   long r = f%d(d, o == 1 ? (%s *)d + 1 : o == 2 ? (%s *)d - 2 : s, %s, 3); printf("%d %%d %%d %%ld ", N, o, r);' % (x, U, U, a, x))
    print('   hash(A, sizeof(%s) * 300); hash(B, sizeof(%s) * 300); printf("%%lx\\n", H); }' % (T, U))
print('} return 0; }')
