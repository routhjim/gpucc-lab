#!/usr/bin/env python3
"""fuzz_ahead.py <seed> [functions]: a random C program of loops that read and store the same memory at a distance: pointers into one array at random
places, constant distances, several statements, rows through pointers, steps that are a variable, short trip counts, sums and local copies in between
(GPUCC_VECTOR_NEAR, order_need() and unit_step() in src/gpu_vec_rewrite.hpp). Every loop runs for many lengths and distances. Defined C with
-fno-strict-aliasing: any two compilers print the same."""
import random, sys
R = random.Random(int(sys.argv[1])); NF = int(sys.argv[2]) if len(sys.argv) > 2 else 24
TY = [("int", "A"), ("int", "A"), ("float", "F"), ("double", "D"), ("short", "S"), ("unsigned char", "C"), ("long", "L")]
print("""#include <stdio.h>
#define NI __attribute__((noinline))
static int A[700]; static float F[700]; static double D[700]; static short S[700]; static unsigned char C[700]; static long L[700];
static unsigned h; static void hs(const void *p, unsigned long n) { const unsigned char *c = p; for (unsigned long i = 0; i < n; i++) h = (h ^ c[i]) * 16777619u; }
static void init(void) { for (int i = 0; i < 700; i++) { A[i] = i * 7919 % 1013 - 500; F[i] = A[i] * .25f; D[i] = A[i] * .5; S[i] = A[i] * 9; C[i] = A[i]; L[i] = A[i] * 3l; } }""")
calls = []
for f in range(NF):
    t, g = R.choice(TY); rows = R.random() < 0.25; var = not rows and R.random() < 0.25; fp = t in ("float", "double"); np = R.randrange(1, 4); ps = "pqr"[:np]
    off = lambda: R.choice(["", "", "", " + 1", " + 1", " - 1", " + 2", " - 2", " + 3", " + 9", " - 8", " + 17"])
    def el(p, st=False):
        if rows: return "%s[%s][i%s]" % (p, R.choice(["k", "k", "k + 1", "1"]), off())
        if var and R.random() < 0.6: return "%s[i * s%s]" % (p, off())
        return "%s[i%s]" % (p, off())
    def ex(loc):
        e = R.choice([el(R.choice(ps)), el(R.choice(ps)), "%d" % R.randrange(1, 9), "w"] + loc)
        for _ in range(R.randrange(3)): e = "%s %s %s" % (e, R.choice("+-" if t in ("short", "unsigned char") else "+-*"), R.choice([el(R.choice(ps)), "%d" % R.randrange(1, 4)] + loc))
        return e.replace("* ", "* ") if not fp else "(%s) * 0.25" % e if t == "double" else "(%s) * 0.25f" % e
    body, loc = [], []; red = R.random() < 0.3 and not fp
    for k in range(R.randrange(1, 5)):
        r = R.random()
        if r < 0.15 and t in ("int", "long", "float", "double"): body.append("%s x%d = %s;" % (t, k, ex(loc))); loc.append("x%d" % k)
        elif r < 0.25 and red: body.append("z += %s;" % el(R.choice(ps)))
        elif r < 0.35 and t == "int": body.append("if (%s > w) %s = %s; else %s = 1;" % (el(ps[0]), "%s[%si]" % (ps[0], "k][" if rows else ""), ex(loc), "%s[%si]" % (ps[0], "k][" if rows else "")))
        else: body.append("%s %s %s;" % (el(R.choice(ps), True), R.choice(["=", "=", "=", "+="]), ex(loc)))
    step = "i += s" if var and R.random() < 0.5 else "i++"
    rs = " restrict" if False else ""
    print("NI long f%d(%s, int n, int s, int k, %s w) { long z = 0; for (int i = 0; i < n; %s) { %s } return z; }" % (f, ", ".join("%s %s%s%s" % (t, "**" if rows else "*", rs, p) for p in ps), t, step, " ".join(body)))
    pos = ["200", "%d + o" % R.choice([180, 190, 200]), "%d - o" % R.choice([200, 215, 240])]
    print("static void c%d(void) { for (int n = 0; n < 75; n += n < 20 ? 1 : 7) for (int o = 0; o < 36; o += 1 + (o > 20) * 4) for (int s = 1; s < %d; s++) { init(); %s long z = f%d(%s, n, s, %d, %d); hs(&z, 8); hs(%s, sizeof %s); } printf(\"f%d %%08x\\n\", h); }" % (
        f, 4 if var else 2, "%s *m[4] = {%s + 200, %s + 200 + o, %s + 220 - o, %s + 260};" % (t, g, g, g, g) if rows else "", f,
        ", ".join("m" if rows else "%s + %s" % (g, pos[j]) for j in range(np)), R.randrange(3), R.randrange(5), g, g, f))
    calls.append("c%d();" % f)
print("int main(void) { h = 2166136261u; %s return 0; }" % " ".join(calls))
