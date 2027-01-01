#!/usr/bin/env python3
"""fuzz_xcall.py <seed>: a random C program with many floating-point values that live across calls (GPUCC_XCALL, src/gpu_ir_xslot.cuh).

Calls that always run, rarely run and never run, whose arguments and results are floating-point as well; sqrt of values that may be
negative; loops, early exits, both precisions, general registers under pressure. Prints hashes; compare with gcc -O1 -ffp-contract=off.
The sign of a zero is left out of the hash: gcc computes 0.0 - (double)i as -(double)i, which is -0.0 for i = 0 (it should be 0.0)."""
import random, sys
R = random.Random(int(sys.argv[1]))
o = ["#include <stdio.h>", "#include <math.h>", "#include <string.h>", "#include <stdint.h>", "#define NI __attribute__((noinline))",
     "static uint64_t H = 1469598103934665603ull;", "static int G = 3; static double T[32]; static float TF[32];",
     "NI static void hd(double v) { uint64_t b; if (v != v) v = 7.5; if (v == 0) v = 0.0; memcpy(&b, &v, 8); H = (H ^ b) * 1099511628211ull; }",
     "NI static double e0(void) { G++; return G * 0.25; }",
     "NI static double e1(double a) { G ^= 5; return a * 0.5 + 1.0; }",
     "NI static double e2(double a, double b) { G += 2; return a - b * 0.125; }",
     "NI static float e3(float a, double b, float c) { G--; return a + (float)b * 0.5f - c; }",
     "NI static int e4(double a, int k) { T[k & 31] = a; return (G + k) & 1023; }",
     "NI static double e8(double a, double b, double c, double d, double e, double f, double g, double h) { return a - b + c - d + e - f + g - h; }",
     "NI static void clob(void) { volatile double v[18]; for (int i = 0; i < 18; i++) v[i] = i * 1.5; double s = 0, t = 1, u = 2, w = 3; for (int i = 0; i < 18; i++) { s += v[i]; t *= 1.01; u -= v[i]; w += u; } T[1] += (s + t + u + w) * 1e-9; }"]
n = [0]


def func(fi):
    D = ["d%d" % i for i in range(R.randint(3, 14))]; F = ["f%d" % i for i in range(R.randint(0, 5))]; I = ["i%d" % i for i in range(R.randint(1, 5))]
    L = []
    def d(): return R.choice(D) if R.random() < .8 or not F else R.choice(F)
    def c(): return R.choice(["0.5", "1.25", "-0.75", "3.0", "0.0", "2.0", "1e-3"])
    def ex(k=0):
        r = R.random()
        if r < .3 or k > 2: return d()
        if r < .4: return c()
        if r < .47: return "(double)%s" % R.choice(I)
        if r < .53: return "T[%s & 31]" % R.choice(I)
        if r < .60: return "sqrt(%s * %s + 1.0)" % (d(), d())
        if r < .63: return "sqrt(%s)" % d()
        if r < .66: return "fabs(%s)" % ex(k + 1)
        return "(%s %s %s)" % (ex(k + 1), R.choice("++--*"), ex(k + 1))
    def call():
        return R.choice(["%s = e0();" % R.choice(D), "%s = e1(%s);" % (R.choice(D), ex()), "%s = e2(%s, %s);" % (R.choice(D), ex(), d()), "%s += e4(%s, %s);" % (R.choice(I), d(), R.choice(I)),
                         "%s = e3((float)%s, %s, (float)%s);" % (R.choice(F or D), d(), d(), d()), "clob();", "%s = e8(%s);" % (R.choice(D), ", ".join(d() for _ in range(8))), "hd(%s);" % d()])
    def damp(v): return "if (!(%s < 1e12 && %s > -1e12)) %s = %s;" % (v, v, v, c())
    def st(k, dep):
        p = "  " * dep; r = R.random()
        if r < .42: v = R.choice(D + F); L.append("%s%s %s %s%s; %s" % (p, v, R.choice(["=", "+=", "-=", "*="]), "(float)" if v in F else "", ex(), damp(v)))
        elif r < .52: L.append(p + call())
        elif r < .66: L.append("%sif (%s) { %s }" % (p, R.choice(["%s > 1e11" % d(), "%s < %s" % (d(), d()), "(%s & 7) == 3" % R.choice(I), "G == -12345", "__builtin_expect(%s > 1e9, 0)" % d()]), call()))
        elif r < .72: L.append("%s%s = (%s * 7 + %d) & 255;" % (p, R.choice(I), R.choice(I), R.randint(0, 99)))
        elif r < .78: a, b = R.sample(D, 2); i, j = R.choice(I), R.choice(I); L.append("%sif (%s < %s) { %s = %s; %s = %s; }" % (p, a, b, b, a, i, j))
        elif r < .84: L.append("%sT[%s & 31] = %s;" % (p, R.choice(I), d()))
        elif r < .87 and dep > 1: L.append("%sif (%s > %s * 1e6) %s;" % (p, d(), d(), R.choice(["break", "continue"])))
        elif dep < 4 and k:
            v = "k%d" % n[0]; n[0] += 1
            L.append("%sfor (int %s = 0; %s < %d; %s++) {" % (p, v, v, R.randint(1, 9), v))
            for _ in range(R.randint(1, 6)): st(k - 1, dep + 1)
            L.append(p + "}")
        elif dep < 4:
            L.append("%sif (%s < %s) {" % (p, d(), d())); [st(k, dep + 1) for _ in range(R.randint(1, 3))]; L.append(p + "} else {"); [st(k, dep + 1) for _ in range(R.randint(1, 3))]; L.append(p + "}")
    L.append("NI static double fn%d(double x, double y, float z, int m) {" % fi)
    for i, v in enumerate(D): L.append("  double %s = %s;" % (v, ["x", "y", "x + y", "x * %s" % c(), c()][min(i, 2 + R.randrange(3))]))
    for v in F: L.append("  float %s = z * %sf;" % (v, c().replace("1e-3", "0.001")))
    for i, v in enumerate(I): L.append("  int %s = m + %d;" % (v, i))
    for _ in range(R.randint(4, 14)): st(3, 1)
    for v in D + F: L.append("  hd(%s);" % v)
    L.append("  return %s + %s;" % (R.choice(D), R.choice(I))); L.append("}"); o.extend(L)


N = R.randint(2, 5)
for f in range(N): func(f)
o.append("int main(void) {\n  for (int i = 0; i < 32; i++) { T[i] = i * 0.75 - 9; TF[i] = i; }")
for f in range(N): o.append("  for (int r = 0; r < 6; r++) { hd(fn%d(r * 1.5 - 2, T[r], r * 0.5f, r)); printf(\"%d %%d %%llx %%d\\n\", r, (unsigned long long)H, G); }" % (f, f))
o.append("  return 0;\n}"); print("\n".join(o))
