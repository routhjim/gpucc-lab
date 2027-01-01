#!/usr/bin/env python3
"""fuzz_onecall.py <seed>: a random C program full of calls to functions that read memory, in loops that may or may not write (src/onecall_rewrite.hpp)."""
import random, sys
R = random.Random(int(sys.argv[1]))
print('''#include <stdio.h>
#include <string.h>
typedef struct T { int v, w; struct T *n; short a[4]; } T;
static T P[8]; static int G0 = 3, G1 = 5, A[16]; static char S[24] = "hello, world";
static unsigned H = 1; static void out(int x) { H = H * 31 + (unsigned)x; }''')
F = []                                         # name, kinds of its parameters (p: T *, a: int *, s: char *, i: small int)
def val(kinds, v):
    c = [k for k in v if v[k] in kinds]; return R.choice(c)
def rd(v):                                     # something that only reads
    o = ["%d" % R.randint(0, 9), "G0", "G1", "A[%d]" % R.randint(0, 15), "P[%d].w" % R.randint(0, 7)]
    for k, t in v.items():
        o += {"p": [k + "->v", k + "->w", k + "->a[%d]" % R.randint(0, 3)], "a": [k + "[%d]" % R.randint(0, 3)], "s": [k + "[%d]" % R.randint(0, 3)], "i": [k, k]}[t]
    return R.choice(o)
def arg(t, v):
    c = [k for k in v if v[k] == t]
    if t == "p": return R.choice(c + ["&P[%d]" % R.randint(0, 7)] + [k + "->n" for k in c][:0])
    if t == "a": return R.choice(c + ["A", "A + %d" % R.randint(1, 12)])
    if t == "s": return R.choice(c + ["S", "S + 1"])
    return R.choice(["%d" % R.randint(0, 5)] + ["(%s & 7)" % k for k in c] + ["(%s & 3)" % rd(v)])
def call(v):
    if R.random() < .2 or not F: return "(int)strlen(%s)" % arg("s", v)
    f = R.choice(F); return "%s(%s)" % (f[0], ", ".join(arg(t, v) for t in f[1]))
for k in range(R.randint(3, 5)):
    ps = [R.choice("pasi") for _ in range(R.randint(1, 3))]; v = {"p%d" % i: t for i, t in enumerate(ps)}
    print("static %s f%d(%s) { int r = %s;" % (R.choice(["int", "short", "unsigned char", "long"]), k, ", ".join({"p": "T *", "a": "int *", "s": "char *", "i": "int "}[t] + n for n, t in v.items()), rd(v)))
    if R.random() < .15: print("  %s++;" % R.choice(["G0", "A[3]", "P[2].w"]))            # one that writes
    print("  for (int i = 0; i < %d; i++) { r = r * 3 + %s%s; }" % (R.randint(1, 6), rd(v), " + A[i]" if R.random() < .4 else ""))
    if F and R.random() < .5: print("  r ^= %s;" % call(v))
    print("  return r; }"); F.append(("f%d" % k, ps))
n = 0
def stmts(v, L, dep):
    global n
    for _ in range(R.randint(1, 3)):
        p = "  " * dep; r = R.random()
        if r < .45: print("%s%s %s %s;" % (p, R.choice(L), R.choice(["+=", "^=", "="]), call(v) + R.choice(["", " + " + rd(v)])))
        elif r < .55: print("%sif (%s > %d) %s += %s;" % (p, rd(v), R.randint(0, 9), R.choice(L), call(v)))
        elif r < .68: print("%s%s;" % (p, R.choice(["G0 = %s & 15" % rd(v), "A[%d] ^= %s & 7" % (R.randint(0, 15), rd(v)), "P[%d].v++" % R.randint(0, 7), "S[%d] = 0" % R.randint(4, 9), "q->w += 1", "i0 = (i0 + 1) & 7", "q = &P[%d]" % R.randint(0, 7), "out(%s)" % R.choice(L), "la[1]++"])))
        elif r < .74 and dep > 2: print("%sif (%s == %d) %s;" % (p, rd(v), R.randint(0, 5), R.choice(["break", "continue"])))
        elif dep < 5:
            k = "k%d" % n; n += 1; w = dict(v); w[k] = "i"; c = R.randint(1, 5)
            if R.random() < .7: print("%sfor (int %s = 0; %s < %s; %s++) {" % (p, k, k, R.choice([str(c), str(c), "(%s & 3)" % call(v)]), k))
            else: print("%sfor (int %s = %d; %s-- > 0;) {" % (p, k, c, k))
            stmts(w, L, dep + 1); print(p + "}")
for g in range(3):
    print("__attribute__((noinline)) static int g%d(T *q, int i0) { int x = 1, y = 2; int la[4] = {1, 2, 3, 4};" % g)
    stmts({"q": "p", "i0": "i", "la": "a"}, ["x", "y"], 1); stmts({"q": "p", "i0": "i", "la": "a"}, ["x", "y"], 1)
    print("  for (int i = 0; i < 4; i++) { x += %s; y ^= %s + i; }" % (call({"q": "p", "i0": "i"}), call({"q": "p", "la": "a"}))); print("  return x * 7 + y + la[1]; }")
print('''int main(void) { for (int i = 0; i < 8; i++) { P[i].v = i * 3; P[i].w = i ^ 5; P[i].n = &P[(i * 3) & 7]; P[i].a[i & 3] = i; } for (int i = 0; i < 16; i++) A[i] = i * 5 % 11;
  for (int i = 0; i < 4; i++) { out(g0(&P[i], i)); out(g1(&P[i + 2], i + 1)); out(g2(&P[7 - i], 2)); }
  for (int i = 0; i < 16; i++) out(A[i]); for (int i = 0; i < 8; i++) out(P[i].v + P[i].w); printf("%u %d %d %s\\n", H, G0, G1, S); return 0; }''')
