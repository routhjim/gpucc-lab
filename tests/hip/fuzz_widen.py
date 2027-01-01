#!/usr/bin/env python3
"""Negative numbers of 32, 16 and 8 bits that become 64 bits wide under a condition: `long r = 1; if (c) r = w; return r;`.
   fuzz_widen.py SEED N > prog.c     N small functions, one line of results each; compare with gcc's output.
Small on purpose. The fault this was written for (the sign extension became a 32-bit move in front of a cmov) needs a register whose upper half nobody else in the
whole function reads. The other generators write long functions, where every register is read as 64 bits somewhere, so none of them could find it."""
import random, sys
R = random.Random(int(sys.argv[1])); n = int(sys.argv[2])
S = ["int", "int", "int", "short", "signed char", "unsigned", "unsigned char"]; W = ["long", "unsigned long", "long long"]
def src():
    k = R.random()
    if k < .5: return R.choice(["x", "y"])
    if k < .62: return "a[%s]" % R.choice(["0", "1", "k & 3"])
    if k < .74: return "%s %s %s" % (R.choice("xy"), R.choice("+-*^|&"), R.choice(["y", "3", "1", "-7"]))
    if k < .8: return "-%s" % R.choice("xy")
    if k < .86: return "~%s" % R.choice("xy")
    if k < .93: return "(%s)%s" % (R.choice(["short", "signed char", "int"]), R.choice("xyk"))
    return "%s >> %d" % (R.choice("xy"), R.randrange(1, 9))
def cond(): return R.choice(["c", "!c", "c > 1", "k < 0", "x < y", "x < 0", "(unsigned)x > 9u", "a[1] < y", "c & 2", "k == 3", "x != y", "r > x", "r < y"])
def use(t):
    return R.choice(["return r;"] * 4 + ["*o = r; return 0;", "*o = r; return r;", "return ext(r);", "return ext(r) + 1;", "return r + k;", "return r * 3;", "return r >> 3;", "return r / 7;", "return r < 0;", "return r > k;",
                     "return (long)(b + r) - (long)b;", "return (long)&b[r] - (long)b;", "return b[r & 7];", "return r == -5;", "return r ? r : 9;", "return (double)r * 2;", "return r ^ (r >> 32);", "return (r << 1) | 1;",
                     "return (long)(unsigned)r + (r >> 40);", "return -r;", "return r % 1000;", "k += r; return k;", "return (r & 0xffffffff00000000) != 0;"])
def func(i):
    t = R.choice(W); s, s2 = R.choice(S), R.choice(S); init = R.choice(["1", "0", "k", "-1", "x", "7", "y", "a[2]"]); form = R.randrange(9); b = ""
    if form <= 2: b = "if (%s) r = %s;" % (cond(), src())
    elif form == 3: b = "if (%s) r = %s; else r = %s;" % (cond(), src(), R.choice([src(), "k", "5"]))
    elif form == 4: b = "r = %s ? %s : %s;" % (cond(), R.choice([src(), "(%s)(%s)" % (t, src())]), R.choice([src(), "k", "7L"]))
    elif form == 5: b = "for (int i = 0; i < 4; i++) if (a[i] %s r) r = a[i];" % R.choice("<>")
    elif form == 6: b = "for (int i = 0; i < (c & 7); i++) { if (%s) r = %s; x++; }" % (cond(), src())
    elif form == 7: b = "if (%s) r = %s; if (%s) r = %s;" % (cond(), src(), cond(), src())
    else: b = "%s q = %s; if (%s) q = %s; if (%s) r %s q;" % (R.choice(W + ["int"]), R.choice(["2", "x", "k"]), cond(), src(), cond(), R.choice(["=", "+=", "-=", "^="]))
    return "NI long f%d(%s x, %s y, int c, long k, const %s *a, const char *b, long *o) { %s r = %s; %s %s }" % (i, s, s2, s, t, init, b, use(t)), s
out, main = ["#include <stdio.h>\n#define NI __attribute__((noinline))\nNI long ext(long v) { return v ^ 21; }\nstatic const char buf[64] = \"abcdefghijklmnopqrstuvwxyz\";"], []
for i in range(n):
    f, s = func(i); out.append(f)
    main.append("  { static const %s a[4] = {%s}; h = 1; for (int p = 0; p < 36; p++) { long o = 4; long v = f%d(V[p %% 6], V[p / 6], p %% 5, K[p %% 4], a, buf, &o); h = (h ^ v) * 1099511628211ul; h ^= h >> 31; h = (h ^ o) * 1099511628211ul; h ^= h >> 29; } printf(\"%d %%lx\\n\", h); }" %
                (s, ", ".join(str(R.choice([-5, -1, 3, 100, -128, 0, 77])) for _ in range(4)), i, i))
print("\n".join(out)); print("static const int V[6] = {-5, 3, -2147483647, 0, 100000, -129}; static const long K[4] = {3, -7, 1L << 40, 0};\nint main(void) { unsigned long h;\n" + "\n".join(main) + "\n  return 0; }")
