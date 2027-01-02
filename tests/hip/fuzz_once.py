#!/usr/bin/env python3
"""fuzz_once.py <seed>: a random C program of static functions, most of them with one call place: loops, early returns, switches, arrays, addresses, recursion around them (inlining, docs/inlining.md)."""
import random, sys
R = random.Random(int(sys.argv[1])); N = R.randint(10, 18); T = ["int", "unsigned", "short", "unsigned char", "long", "signed char", "_Bool"]
print('#include <stdio.h>\nstatic unsigned H = 1, G[8] = {3, 1, 4, 1, 5, 9, 2, 6}; static volatile int V = 2; typedef struct { int a, f1, f2; short b[5]; } S;\nstatic void out(long x) { H = (H ^ (unsigned)x) * 16777619u; }')
F = []; free = []                              # every function: name, parameter kinds; free: those not called yet
def ex(v, d=0):
    r = R.random()
    if d > 2 or r < .45: return R.choice(v + [str(R.randint(-9, 99)), "G[%d]" % R.randint(0, 7), "(int)V"])
    a, b = ex(v, d + 1), ex(v, d + 1)
    return R.choice(["(%s + %s)", "(%s - %s)", "(%s ^ %s)", "(%s & %s)", "(int)((unsigned)%s * (unsigned)%s)", "(%s < %s)", "(%s == %s)", "(%s && %s)"]) % (a, b)
def call(v):
    f = free.pop(R.randrange(len(free))) if free and R.random() < .85 else R.choice(F); a = []
    for k in f[1]: a.append({"i": ex(v), "s": "s", "p": "G" if R.random() < .6 else "G + 1", "n": str(R.randint(0, 9)) if R.random() < .5 else "(%s & 7)" % R.choice(v)}[k])
    return "%s(%s)" % (f[0], ", ".join(a))
for n in range(N):
    ps = [R.choice("iiinsp") for _ in range(R.randint(1, 4))]; v = ["x", "y"]; d = []
    for i, k in enumerate(ps): d.append({"i": R.choice(T) + " q%d" % i, "s": "S s" if "s" not in ps[:i] else "S u%d" % i, "p": "unsigned *q%d" % i, "n": "int q%d" % i}[k]); v += {"i": ["q%d" % i], "n": ["q%d" % i], "p": ["q%d[2]" % i, "q%d[0]" % i], "s": []}[k]
    if "s" in ps: v += ["s.a", "s.f1", "s.b[2]"]
    rt = R.choice(T + ["int", "int", "void"]); ret = "return;" if rt == "void" else None
    L = ["static %s f%d(%s) { int x = %d, y = %d, t[6] = {1, 2, 3};" % (rt, n, ", ".join(d), R.randint(0, 9), R.randint(0, 9)) + ("" if "s" in ps else " S s = {1, 2, 3, {4, 5}};")]
    rr = lambda: ret or "return %s;" % ex(v)
    def st(dep, loop):
        for _ in range(R.randint(1, 3)):
            r = R.random(); p = "  " * dep; i = "i%d" % dep
            if r < .25: L.append(p + "%s %s %s;" % (R.choice(["x", "y", "s.a", "s.b[1]", "t[%d]" % R.randint(0, 5), "G[%d]" % R.randint(0, 7)]), R.choice(["=", "^=", "+="]) if R.random() < .5 else "=", "(int)((unsigned)%s + 1u)" % ex(v)))
            elif r < .4 and F: L.append(p + "x ^= %s;" % call(v))
            elif r < .52: L.append(p + "if (%s) %s" % (ex(v), R.choice([rr(), rr()] + (["break;", "continue;"] if loop else []))))
            elif r < .6: L.append(p + "{ int *p = &x; *p = (int)((unsigned)*p * 3u + (unsigned)y); if (*p & 1) p = &y; *p ^= 5; }")
            elif r < .7 and dep < 3:
                L.append(p + "switch (%s & 3) {" % ex(v)); L.append(p + "case 0: %s" % rr()); L.append(p + "case 1:"); st(dep + 1, False); L.append(p + "  break;"); L.append(p + "case 2: y++; default: x ^= 9; }")
            elif dep < 3:
                c = R.choice([str(R.randint(1, 6)), "(%s & 7)" % R.choice(v)]); k = R.random()
                L.append(p + ("for (int %s = 0, n%s = %s; %s < n%s; %s++) {" % (i, i, c, i, i, i) if k < .6 else "{ int %s = %s; while (%s-- > 0) {" % (i, c, i) if k < .8 else "{ int %s = %s; do {" % (i, c)))
                v.append(i); st(dep + 1, True); L.append(p + "  t[%s & 3] += x;" % i); v.remove(i); L.append(p + ("}" if k < .6 else "}}" if k < .8 else "} while (%s-- > 0); }" % i))
            else: L.append(p + "out(x + t[%d]);" % R.randint(0, 5))
    def block():                               # names of loops are unique per block
        L.append("  {"); st(2, False); L.append("  }")
    for _ in range(R.randint(1, 3)): block()
    L.append("  out(y ^ t[1] ^ s.a);" + ("" if rt == "void" else " return x ^ t[2];") + " }")
    print("\n".join(L)); print("static int g%d(%s) { %s }" % (n, ", ".join(d), "f%d(%s); return 1;" % (n, ", ".join(x.split()[-1].lstrip("*") for x in d)) if rt == "void" else "return f%d(%s);" % (n, ", ".join(x.split()[-1].lstrip("*") for x in d))))
    F.append(("g%d" % n if rt == "void" or R.random() < .3 else "f%d" % n, ps)); free.append(F[-1])
print("static int rec(int n, int x, int y) { S s = {n, x, y}; if (n <= 0) return x; x ^= rec(n - 1, y, x + 1); x ^= %s; if (n & 1) y = rec(n - 2, x, 3); return x + y; }" % call(["n", "x", "y"]))
print("int main(void) { for (int x = 0; x < 9; x++) { int y = x * 7 - 20; S s = {x, y}; out(rec(x, x, y));")
while free: print("  out(%s);" % call(["x", "y"]))
print("  for (int i = 0; i < 8; i++) out(G[i]); } printf(\"%u\\n\", H); return 0; }")
