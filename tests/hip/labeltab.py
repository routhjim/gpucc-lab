#!/usr/bin/env python3
# Prints a C program: `goto *tab[i]` through tables that are known when the code is made (gen_computed_goto, cg_table) and tables
# that are not: changed, passed on, read elsewhere, with two dimensions, with a number beside a label. A large interpreter
# (more jumps than get a table of their own) uses the shared dispatch. Output is compared with gcc's.
import random, sys
R = random.Random(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
print(r'''#include <stdio.h>
#define NOINL __attribute__((noinline))
typedef unsigned char u8;
enum { A, B, C, D, E, N };
static void *volatile sink;
NOINL static void touch(void **t) { void *x = t[0]; t[0] = t[1]; t[1] = x; }
NOINL static long plain(const u8 *p) { static const void *const t[N] = { &&a, &&b, &&c, &&d, &&e }; long r = 1; goto *t[*p++];
 a: r += 3; goto *t[*p++]; b: r *= 5; goto *t[*p++]; c: r ^= 77; goto *t[*p++]; d: r -= *p++; goto *t[*p++]; e: return r; }
NOINL static long desig(const u8 *p) { static void *t[] = { [E] = &&e, [A] = &&a, &&b, [D] = &&d, [C] = &&c }; long r = 1; goto *(t[*p++]);
 a: r += 3; goto *t[*p++]; b: r *= 5; goto *((t[*p++])); c: r ^= 77; goto *t[*p++]; d: r -= *p++; goto *t[*p++]; e: return r; }
NOINL static long range(const u8 *p) { static void *t[256] = { [0 ... 255] = &&bad, [A] = &&a, [B ... C] = &&b, [D] = &&d, [E] = &&e, }; long r = 1;
 goto *t[p[0]]; a: r += 3; goto *t[*++p]; b: r *= 5; goto *t[*++p]; d: r -= *++p; goto *t[*++p]; bad: r ^= *p << 4; goto *t[*++p]; e: return r; }
NOINL static long autotab(const u8 *p) { void *t[] = { &&a, &&b, &&c, &&d, &&e }; long r = 1; signed char i = *p++; goto *t[i];
 a: r += 3; goto *t[*p++]; b: r *= 5; goto *t[*p++]; c: r ^= 77; goto *t[*p++]; d: r -= *p++; goto *t[*p++]; e: return r; }
NOINL static long hole(const u8 *p, unsigned long k) { static void *t[16] = { &&a, &&b, [7] = &&c, [9] = &&d, [15] = &&e }; static const u8 m[N] = { 0, 1, 7, 9, 15 }; long r = 1;
 goto *t[m[*p++]]; a: r += 3; goto *t[m[*p++]]; b: r *= 5; goto *t[m[*p++] + k]; c: r ^= 77; goto *t[(unsigned)(m[*p++] - 3) + 3 + k]; d: r -= *p++; goto *t[m[*p++] % 16u]; e: return r; }
NOINL static long two(const u8 *p) { static void *t[] = { &&a, &&b, &&c, &&d, &&e }, *const v[] = { &&b, &&a, &&d2, &&c, &&e }; long r = 1; goto *t[*p++];
 a: r += 3; goto *v[*p++]; b: r *= 5; goto *t[*p++]; c: r ^= 77; goto *v[*p++]; d: r -= *p++; goto *t[*p++]; d2: r -= 9; goto *t[*p++]; e: return r; }
/* tables that change or are seen elsewhere */
NOINL static long changed(const u8 *p) { void *t[] = { &&a, &&b, &&c, &&d, &&e }; long r = 1; t[C] = &&a; goto *t[*p++];
 a: r += 3; goto *t[*p++]; b: r *= 5; goto *t[*p++]; c: r ^= 77; goto *t[*p++]; d: r -= *p++; goto *t[*p++]; e: return r; }
NOINL static long passed(const u8 *p) { void *t[] = { &&a, &&b, &&c, &&d, &&e }; long r = 1; touch(t); goto *t[*p++];
 a: r += 3; goto *t[*p++]; b: r *= 5; goto *t[*p++]; c: r ^= 77; goto *t[*p++]; d: r -= *p++; goto *t[*p++]; e: return r; }
NOINL static long byptr(const u8 *p) { static void *t[] = { &&a, &&b, &&c, &&d, &&e }; void **q = t; long r = 1; q[B] = q[C]; goto *t[*p++];
 a: r += 3; goto *t[*p++]; b: r *= 5; goto *t[*p++]; c: r ^= 77; goto *t[*p++]; d: r -= *p++; goto *t[*p++]; e: return r; }
NOINL static long square(const u8 *p, int s) { static void *t[2][N] = { { &&a, &&b, &&c, &&d, &&e }, { &&b, &&a, &&d, &&c, &&e } }; long r = 1; goto *t[s][*p++];
 a: r += 3; goto *t[s][*p++]; b: r *= 5; goto *t[!s][*p++]; c: r ^= 77; goto *t[s][*p++]; d: r -= 2; goto *t[s][*p++]; e: return r; }
NOINL static long inner(const u8 *p) { static void *t[] = { &&a, &&b, &&c, &&d, &&e }; long r = 1; { void *t[] = { &&b, &&a, &&d, &&c, &&e }; goto *t[*p++]; }
 a: r += 3; goto *t[*p++]; b: r *= 5; goto *t[*p++]; c: r ^= 77; goto *t[*p++]; d: r -= *p++; goto *t[*p++]; e: return r; }
NOINL static long ready(const u8 *p) { static void *t[] = { &&a, &&b, &&c, &&d, &&e }; static const int off[] = { 0, 1, 2, 3, 4 }; long r = 1; if (t[0] == t[1]) r = 100; goto *t[off[*p++]];
 a: r += 3; goto *t[*p++]; b: r *= 5; goto *t[*p++]; c: r ^= 77; goto *t[*p++]; d: r -= *p++; goto *t[*p++]; e: return r; }
NOINL static long inloop(const u8 *p, int n) { static void *t[] = { &&a, &&b, &&c, &&d, &&e }; long r = 1; for (int i = 0; i < n; i++) { const u8 *q = p + i % 3; r += i; goto *t[*q++];
 a: r += 3; goto *t[*q++]; b: r *= 5; continue; c: r ^= 77; goto *t[*q++]; d: r -= *q; continue; e: if (r > 1000000) break; } return r; }''')
ops = 70
print('NOINL static long big(const u8 *p, long *m) { static const void *const t[%d] = { %s }; long r = 7, q = 3;\n#define NEXT goto *t[(int)(*p++ & 127)]\n NEXT;' % (ops + 1, ', '.join('&&L%d' % i for i in range(ops + 1))))
for i in range(ops):
    k = R.randrange(7)
    print(' L%d: %s NEXT;' % (i, ['r += %d + q;', 'r ^= m[%d & 15];', 'm[%d & 15] += r;', 'q = (q * 31 + %d) & 0xffff;', 'if (r & 1) { r += %d; NEXT; } r >>= 1;', 'r = r * 3 - %d;', 'for (int i = 0; i < 16; i++) r += m[i] & %d;'][k] % R.randrange(1, 99)))
print(' L%d: return r + q; }' % ops)
print(r'''int main(void) {
 static u8 c[400]; unsigned s = 12345; long m[16]; for (int i = 0; i < 16; i++) m[i] = i * i;
 for (int k = 0; k < 40; k++) { for (int i = 0; i < 300; i++) { s = s * 1103515245 + 12345; c[i] = (s >> 16) % 4; } for (int i = 250; i < 400; i++) c[i] = E;
  for (int i = 0; i < 3; i++) printf("%ld %ld %ld %ld %ld ", plain(c + i), desig(c + i), autotab(c + i), hole(c + i, 0), two(c + i));
  printf("%ld %ld %ld %ld %ld %ld %ld %ld\n", changed(c), passed(c), byptr(c), square(c, k & 1), inner(c), ready(c), inloop(c, 50), range(c));
  c[9] = 200; printf("%ld\n", range(c)); for (int i = 0; i < 399; i++) { s = s * 1103515245 + 12345; c[i] = (s >> 16) % ''' + str(ops) + '; } c[399] = ' + str(ops) + r'''; printf("%ld\n", big(c, m)); }
 return 0; }''')
