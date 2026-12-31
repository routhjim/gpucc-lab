#!/usr/bin/env python3
"""gen_limits.py: print a program whose functions hold more cases, breaks, continues, returns and else-ifs than the code
generator's tables have room for. gen_limits.py labels: one with more labels than that (gpucc may refuse it, not miscompile it)."""
import sys
P = print
P('#include <stdio.h>\n#define NI __attribute__((noinline))\ntypedef unsigned u32; typedef unsigned long u64; typedef unsigned char u8;')
if len(sys.argv) > 1:
    P('NI static int f(int a) { int r = 0, n = 5; again: if (--n < 0) return r; switch (a % 700) {')
    for i in range(700): P(f'case {i}: goto l{i};')
    P('} return -1;')
    for i in range(700): P(f'l{i}: r = r * 3 + {i}; a += {i % 13}; goto again;')
    P('}\nint main(void) { long s = 0; for (int i = 0; i < 3000; i++) s = s * 31 + f(i); printf("%ld\\n", s); return 0; }'); sys.exit()
P('NI static int ranges(int a) { switch (a) { case 0 ... 1500: return 1; case 1501 ... 3000: return 2; case 4000: return 3; case 5000 ... 0x7ffffff0: return 4; case -3000 ... -1000: return 5; } return 0; }')
P('NI static int uranges(u32 a) { switch (a) { case 10 ... 2000: return 1; case 0x7fffff00 ... 0x80000100: return 2; case 0xfffff000 ... 0xffffffff: return 3; default: return 4; case 5: return 5; } }')
P('NI static int lranges(long a) { switch (a) { case -5000000000 ... -4999990000: return 1; case 1l << 40: return 2; case 0 ... 300: return 3; } return 0; }')
for n, d in (('many', 3), ('dense', 1)):
    P(f'NI static int {n}(int a) {{ int r = 0; switch (a) {{')
    for i in range(2600):
        P(f'case {i * d}: r += {i}; ' + ('break;' if i % 7 else '') + (' default: r += 5; break;' if i == 1801 else ''))
    P('} return r; }')
P('NI static int nested(int a, int b) { int r = 0; switch (a) {')
for i in range(900): P(f'case {i}: r += {i}; break;')
P('case 900: switch (b) {')
for i in range(900): P(f'case {i * 2}: r -= {i}; break;')
P('default: r = 7; } r++; break;')
for i in range(901, 1300): P(f'case {i}: r += {i} * b; break;')
P('} return r; }')
P('NI static long loops(int a) { long s = 0; for (int i = 0; i < 40; i++) { s++;')
for i in range(1500): P(f'if ((s ^ a) % {i + 2000} == {i % 50}) {{ s += {i}; ' + ('break; }' if i % 3 == 0 else 'continue; }'))
P('s = s * 3 + i; } return s; }')
P('NI static long rets(long a) {')
for i in range(1200): P(f'if (a % {i + 3} == {(i * 7) % (i + 3)}) return a + {i}; a += {i % 5};')
P('return a; }')
P('NI static int chain(int a) { int r; if (a == 0) r = 5;')
for i in range(1, 700): P(f'else if (a == {i}) r = {i * 3 % 101};')
P('else r = -1; return r * 2 + 1; }')
P('int main(void) { long s = 0; for (int i = -4000; i < 9000; i++) { s = s * 31 + ranges(i); s = s * 31 + uranges(i); s = s * 31 + uranges(0x80000000u + i); s = s * 31 + lranges(i); s = s * 31 + lranges(-4999995000 + i); }')
P('printf("%ld %d %d\\n", s, ranges(0x7fffffff), lranges(1l << 40)); for (int i = -5; i < 8000; i++) s = s * 31 + many(i) + 7 * dense(i); printf("%ld\\n", s);')
P('for (int i = -5; i < 1305; i++) for (int j = 0; j < 40; j++) s = s * 31 + nested(i, j * 47); printf("%ld\\n", s);')
P('for (int i = 0; i < 300; i++) s = s * 31 + loops(i * 77) + rets(i * 1237) + chain(i * 3 - 2); printf("%ld\\n", s); return 0; }')
