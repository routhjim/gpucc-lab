#!/usr/bin/env python3
"""gen_localgoto.py: functions so large that gpucc compiles them in parts, with gotos into and out of the parts, two of them to
labels declared with `__label__` in the function's own block. Compared with gcc."""
import random
R = random.Random(5); P = print
P('#include <stdio.h>\n#define NI __attribute__((noinline))')
for f in range(3):
    P(f'NI static long f{f}(long a, int k) {{ ' + ('__label__ end, mid; ' if f else '') + 'long s = a;')
    for i in range(700):
        P(f'  {{ long t{i} = s * {R.randrange(3, 99)} + {i}; if ((t{i} & 1023) == {R.randrange(1024)}) goto {"mid" if i < 350 and i % 3 else "end"}; s ^= t{i} >> {R.randrange(1, 9)}; s += k * {i}; }}')
        if i == 350: P('mid: s += 11;')
    P('end: return s; }')
P('int main(void) { for (int f = 0; f < 40; f++) printf("%ld %ld %ld\\n", f0(f * 7919, f), f1(f * 104729, f), f2(f, f * 3)); return 0; }')
