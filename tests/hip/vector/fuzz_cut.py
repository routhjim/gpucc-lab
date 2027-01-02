#!/usr/bin/env python3
"""fuzz_cut.py <seed> [functions]: a C program of random loops with questions about their counters (src/gpu_range_cut.hpp): clamped and skipped borders, groups with
a last one that is not full, unsigned tricks, counters of every width, steps, several counters, breaks, inner loops. Prints one hash per call: compare with gcc."""
import random, sys
R = random.Random(int(sys.argv[1])); NF = int(sys.argv[2]) if len(sys.argv) > 2 else 30
T = ["int", "int", "int", "unsigned", "long", "unsigned long", "short", "unsigned short", "unsigned char", "signed char"]
pick = R.choice; cnt = [0]
def uid(): cnt[0] += 1; return cnt[0]
REL = ["<", "<=", ">", ">=", "==", "!="]
def lit(): return str(pick([0, 0, 1, 1, 2, 3, 5, 8, 17, 31]))
def inv(): return pick(["n", "n", "n - 1", "n - %s" % lit(), "m", "m + %s" % lit(), "(m / 2)", "r", "n + r", "(n >> 1)", "n - r", lit(), lit(), "-" + pick("123")])
def val(vs):
    v = pick(vs); k = R.random()
    if k < .3: return v
    if k < .5: return "%s %s %s" % (v, pick("+-"), lit())
    if k < .7 and len(vs) > 1: return "%s %s %s" % (v, pick("+-"), pick(vs))
    if k < .8: return "%s %s r" % (v, pick("+-"))
    if k < .88: return "%s * %s + %s" % (v, pick("234"), lit())
    if k < .94: return "(unsigned)(%s - %s)" % (v, lit())
    return "(%s)(%s + %s)" % (pick(["short", "long", "unsigned char", "unsigned", "unsigned long"]), v, lit())
def q1(vs):
    a, b = val(vs), inv()
    return "%s %s %s" % ((a, pick(REL), b) if R.random() < .85 else (b, pick(REL), a))
def cond(vs):
    k = R.random()
    if k < .55: return q1(vs)
    if k < .7: return "%s && %s" % (q1(vs), q1(vs))
    if k < .85: return "%s || %s" % (q1(vs), q1(vs))
    if k < .9: return "!(%s)" % q1(vs)
    if k < .95: return "%s && a[x & 127] > %s" % (q1(vs), lit())
    return pick(vs)
def act(vs, d, brk):
    k = R.random()
    if k < .3: return "x += a[(%s) & 127];" % val(vs)
    if k < .45: return "b[(%s) & 127] = x + %s;" % (val(vs), lit())
    if k < .55: return "f += g[(%s) & 127] * 1.25f;" % val(vs)
    if k < .62: return "x = x * 3 + (%s);" % val(vs)
    if k < .66: return "c++;"
    if k < .70: return "{ c += 2; x ^= c; }"
    if k < .73 and brk: return "break;"
    if k < .76 and brk: return "continue;"
    if k < .78: return "return x + (int)f;"
    if k < .88 and d < 2: return "if (%s) %s else %s" % (cond(vs), act(vs, d + 1, brk), act(vs, d + 1, brk))
    return "x += %s ? a[(%s) & 127] : %s;" % (cond(vs), val(vs), pick(["a[3]", "7", "x & 1"]))
def body(vs, d, moved):
    o = []; vs = list(vs)
    for _ in range(R.randint(1, 4)):
        k = R.random(); j = "j%d" % uid()
        if k < .3: o.append("if (%s) %s" % (cond(vs), act(vs, 0, True)) + (" else " + act(vs, 1, True) if R.random() < .5 else ""))
        elif k < .5:             # a clamp, in one of its spellings
            e = val(vs).replace("unsigned char", "int"); lo = "0"; hi = pick(["n - 1", "m", "n - 2"])
            t = pick(["int", "int", "long", "short"])
            o.append(pick(["%s %s = %s; if (%s < %s) %s = %s; if (%s > %s) %s = %s;" % (t, j, e, j, lo, j, lo, j, hi, j, hi),
                           "%s %s = (%s) < %s ? %s : (%s) > %s ? %s : (%s);" % (t, j, e, lo, lo, e, hi, hi, e),
                           "%s %s = %s; %s = %s < %s ? %s : %s; if (%s >= n) %s = n - 1;" % (t, j, e, j, j, lo, lo, j, j, j)]))
            o.append("x += a[%s & 127]; " % j + pick(["", "b[%s & 127] += 1;" % j, "f += g[%s & 127];" % j])); vs.append(j)
        elif k < .62 and d < 2:
            y = "k%d" % uid(); t = pick(["int", "int", "short", "unsigned", "long"]); up = R.random() < .8 or t == "unsigned"
            lo, hi = pick([("0", "3"), ("0", "r"), ("-r", "r"), ("-1", "1"), ("0", "4")]); st = pick(["1", "1", "1", "2"])
            if t == "unsigned": lo = "0"
            w = ""; vv = vs + [y]
            if R.random() < .3: w = ", w++" if "w" in vs else ""
            h = "for (%s %s = %s; %s <= %s; %s += %s%s)" % (t, y, lo, y, hi, y, st, w) if up else "for (%s %s = %s; %s >= %s; %s--%s)" % (t, y, hi, y, lo, y, w)
            o.append("%s { %s }" % (h, body(vv, d + 1, moved)))
        else: o.append(act(vs, 0, True))
    return " ".join(o)
def fn(i):
    t = pick(T); small = {"unsigned char": 200, "signed char": 100}.get(t, 300); uns = t.startswith("unsigned"); decl = "int w = r; unsigned short z = 3; "
    k = R.random()
    if k < .62:
        up = R.random() < .8; st = pick([1, 1, 1, 1, 2, 3, 4]); a = pick(["0", "0", "0", "1", "r", "2"] + ([] if uns else ["-3", "-r"])); more = ""; vs = ["i"]
        if R.random() < .4: more = pick([", w++", ", w += 2", ", w--", ", z++", ", w += %d" % st]); vs += ["w"] if "w" in more else ["z"]
        if up: h = "for (%si = %s; i %s %s; %s%s)" % (pick(["", t + " "]), a, pick(["<", "<", "<="]), pick(["n", "n", "n" if uns else "n - 1", "m", "n + 2", "40"]), "i++" if st == 1 else "i += %d" % st, more)
        else: h = "for (i = n; i %s; i%s%s)" % (pick(["> 0", "> 2"] if uns else ["> 0", ">= 0", "> 2", "> r"]), "--" if st == 1 else " -= %d" % (st if not uns else 1), more)
        b = body(vs, 0, "i")
        if R.random() < .15: b += " w += 2;"
        loop = "%s { %s }" % (h, b)
    elif k < .85:                # groups
        st = pick([2, 3, 4, 8]); qs = " ".join("if (i %s %d) %s" % (pick([">=", ">", ">="]), R.randint(1, st), act(["w", "i"], 1, False)) for _ in range(R.randint(1, 4)))
        if uns: loop = "i = n; while (i %s) { %s if (i < %d) break; i -= %d; w++; }" % (pick(["> 0", "!= 0"]), qs, st, st)
        else: loop = pick(["i = n; while (i > 0) { QS i -= ST; w++; }", "for (i = n; i > 0; i -= ST, w++) { QS }", "i = n; while (i > 0 && w < 60) { QS w += 2; i -= ST; }"]).replace("QS", qs).replace("ST", str(st))
    else:                        # the question takes the step itself
        st = pick([1, 2, 3]); decl += "long l = n; " if R.random() < .3 else "int l = n; "
        loop = "for (;;) { %s }" % " ".join("if ((l -= %d) %s) break; %s w++;" % (st, pick(["< 0", "<= 0", "< 2"]), act(["l", "w"], 1, False)) for _ in range(R.randint(1, 4))); decl += "i = 0; "
    return "NI int f%d(%s n_, int m, int r, int *a, int *b, float *g) { %s n = n_; int x = 1, c = 0; float f = 0; %s i; %s %s return x + c * 7 + (int)f + (int)i + w * 3 + z; }" % (i, "int", pick(["int", t]), t, decl if "i = 0" not in decl else decl.replace("i = 0; ", ""), ("i = 0; " if "i = 0" in decl else "i = 0; ") + loop), small
out = ["#include <stdio.h>", "#include <string.h>", "#define NI __attribute__((noinline))", "static int A[128], B[128]; static float G[128];",
       "static unsigned H(void) { unsigned h = 17; for (int i = 0; i < 128; i++) h = h * 31 + A[i] * 7 + B[i]; return h; }",
       "static void S(void) { for (int i = 0; i < 128; i++) { A[i] = (i * 37) % 101 - 30; B[i] = i * 3; G[i] = (i * 13 % 50) * 0.5f; } }"]
fs = [fn(i) for i in range(NF)]; out += [f[0] for f in fs]
out.append("int main(void) { static const int N[] = {0, 1, 2, 3, 4, 7, 8, 9, 10, 15, 16, 17, 24, 31, 33, 64, 97, 100, 127, 200, 300};")
for i, (_, small) in enumerate(fs):
    out.append("for (int q = 0; q < 21; q++) for (int r = 0; r < 4; r++) for (int z = 0; z < 2; z++) if (N[q] <= %d && N[q] + 2 <= %d) { S(); int n = N[q], m = q & 1 ? n + r : n / 2; int e = f%d(n, m < %d ? m : %d, r, A, z ? A : B, G); printf(\"%d %%d %%d %%d: %%d %%u\\n\", n, r, z, e, H()); }" % (small, small, i, small, small, i))
out.append("return 0; }"); print("\n".join(out))
