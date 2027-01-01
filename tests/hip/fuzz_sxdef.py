#!/usr/bin/env python3
"""fuzz_sxdef.py <seed> [functions]: a random C program whose `int` and `unsigned` locals are changed in few places and read in many, as subscripts, as 64-bit
values of either sign, in comparisons and as arguments (GPUCC_SXDEF, src/gpu_ir_sxdef.cuh). Arithmetic is done in `unsigned`, so nothing overflows."""
import random, sys
seed = int(sys.argv[1]); nf = int(sys.argv[2]) if len(sys.argv) > 2 else 12; R = random.Random(seed)
NV = 4
def v(): return "v%d" % R.randrange(NV)
def use():
    x, k = v(), R.randrange(9)
    return ["s += m[%s & 255];" % x, "s += m[(%s & 127) + %d];" % (x, R.randrange(9)), "s ^= (long)(int)%s;" % x, "s += (long)(int)%s >> %d;" % (x, R.randrange(1, 9)),
            "s += (unsigned long)(unsigned)%s;" % x, "s += (long)(int)%s * %d;" % (x, R.randrange(3, 99)), "if ((int)%s < (int)%s) s++;" % (x, v()),
            "m[(%s & 63) + 64] += (int)%s;" % (x, v()), "s -= q[(long)(int)%s %% 50 + 50];" % x][k]
def deff():
    x, k, c = v(), R.randrange(10), R.choice([1, 2, 4, 7, 0x40000000, 0x7FFFFFFF, 0x80000001, 0xFFFFFFFF])
    return ["%s = (unsigned)%s + %uu;" % (x, x, c), "%s = (unsigned)%s + (unsigned)%s;" % (x, x, v()), "%s = %s;" % (x, v()), "%s = m[%s & 255];" % (x, v()),
            "%s = (unsigned)%s * %uu;" % (x, v(), c), "%s = (int)s;" % x, "%s = f0(%s, %d);" % (x, v(), c & 255), "%s = -(unsigned)%s;" % (x, x),
            "%s = (int)%s >> %d;" % (x, v(), R.randrange(1, 31)), "%s = %s ^ %d;" % (x, v(), c & 0xFFFF)][k] % () if k not in (0, 4) else \
           ("%s = (unsigned)%s + %du;" % (x, x, c) if k == 0 else "%s = (unsigned)%s * %du;" % (x, v(), c))
def body(d, n):
    o = []
    for _ in range(n):
        r = R.random()
        if r < 0.62: o.append(use())
        elif r < 0.8: o.append(deff())
        elif d < 3 and r < 0.9:
            o.append("if (%s & %d) { %s } else { %s }" % (v(), 1 << R.randrange(8), body(d + 1, R.randrange(1, 5)), body(d + 1, R.randrange(0, 4))))
        elif d < 2: o.append("for (t%d = 0; t%d < %d; t%d++) { %s }" % (d, d, R.randrange(2, 9), d, body(d + 1, R.randrange(3, 14))))
        elif d and r > 0.97: o.append("if (s & 64) break;" if d else ";")
    return "\n  ".join(o)
print('#include <stdio.h>\nstatic int m[320]; static long q[100];\n__attribute__((noinline)) int f0(int a, int b) { return (int)((unsigned)a * 31u + (unsigned)b); }')
for f in range(nf):
    ty = [R.choice(["int", "int", "int", "unsigned"]) for _ in range(NV)]; na = R.randrange(NV + 1)
    print("__attribute__((noinline)) long g%d(long s%s) {\n  int t0, t1, t2;" % (f, "".join(", %s v%d" % (ty[i], i) for i in range(na))))
    for i in range(na, NV): print("  %s v%d = %s;" % (ty[i], i, R.choice(["s", "3", "-7", "m[9]"])))
    print("  for (t0 = 0; t0 < %d; t0++) {\n  %s }\n  %s\n  return s%s;\n}" % (R.randrange(3, 30), body(1, R.randrange(4, 22)), use(), "".join(" + v%d" % i for i in range(NV))))
    print("#define C%d g%d(k%s)" % (f, f, "".join(", (int)(k * %du + %du)" % (R.choice([1, 77, 0x10000001, 0x90000001]), R.randrange(1 << 32)) for _ in range(na))))
print("int main(void) { long k, h = 0; int i; for (i = 0; i < 320; i++) m[i] = (int)((unsigned)i * 2654435761u) >> (i & 15); for (i = 0; i < 100; i++) q[i] = i * 12345678901L;")
print("  for (k = -3; k < 9; k++) {")
for f in range(nf): print('    h = h * 31 + C%d;' % f)
print('    printf("%ld\\n", h); }\n  for (i = 0; i < 320; i++) h = h * 33 + m[i];\n  printf("%ld\\n", h); return 0; }')
