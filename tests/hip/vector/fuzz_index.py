#!/usr/bin/env python3
"""fuzz_index.py SEED N: a C program with N random loops whose subscripts go through temporaries (`k = i + n * j + 3;`) or that count down, over overlapping
ranges of one buffer per element type, with short and long trip counts, narrow elements that wrap, and variables that live on. Prints one checksum per call."""
import random, sys
R = random.Random(int(sys.argv[1])); N = int(sys.argv[2])
TY = ["int", "unsigned", "short", "unsigned char", "signed char", "long", "float", "double"]
print("""#include <stdio.h>
#define NI __attribute__((noinline))
static union { int i[2048]; unsigned u[2048]; short s[2048]; unsigned char b[2048]; signed char c[2048]; long l[2048]; float f[2048]; double d[2048]; } M;
static unsigned long H;
static void mix(const void *p, unsigned long n) { const unsigned char *q = p; while (n--) H = (H ^ *q++) * 1099511628211ul; }""")
mem = dict(zip(TY, ["i", "u", "s", "b", "c", "l", "f", "d"])); calls = []
for f in range(N):
    t = R.choice(TY); fp = t in ("float", "double"); down = R.random() < .45; ct = R.choice(["int", "int", "int", "long"]); outer = R.random() < .5
    body = []; temps = []; ret = ["0"]
    idx = lambda: "%s%s" % (R.choice(temps or ["i"]) if R.random() < .85 else "i", R.choice(["", "", " + 1", " - 1", " + w", " - w", " + 5", " + 40"]))
    if not down or R.random() < .1:
        for k in range(R.choice([1, 1, 2])):
            e = R.choice(["i + j * w", "j + i", "i - w", "(i + 2) + (j + 1) * w", "j * w + i + 3", "i - 1 + w", "w * 2 + i", "-j + i", "i * 2 - j", "i * j", "i"]) if not temps or R.random() < .5 else "k0 + %s" % R.choice(["1", "w", "j * 2"])
            kt = R.choice([ct, ct, ct, "int", "long", "short"]); o = R.random() < .5
            body.append("%sk%d = %s;" % ("" if o else kt + " ", k, e)); temps.append("k%d" % k)
            if o: body.insert(0, (kt, "k%d" % k)); ret.append("(long)k%d" % k)
    pre = [b for b in body if isinstance(b, tuple)]; body = [b for b in body if not isinstance(b, tuple)]
    red = R.random() < .3; lit = R.choice(["3", "100", "7"]) + (".5" if fp and R.random() < .5 else "")
    val = lambda: R.choice(["b[%s]", "a[%s]", "b[%s] * " + lit, "(b[%s] + x)"]) % idx()
    for s in range(R.choice([1, 1, 2])):
        r = R.random()
        if r < .12 and not fp: body.append("{ %s z = %s; a[%s] = z + %s; }" % (t, val(), idx(), lit))
        elif r < .2: body.append("t = %s;" % val()); ret.append("(long)t")
        elif r < .25 and temps: body.append("%s += 1;" % temps[-1])
        else: body.append("a[%s] %s %s %s %s;" % (idx(), R.choice(["=", "=", "+="]), val(), R.choice("+-"), val()))
        if R.random() < .1: body[-1] = "if (b[i] > 2) { " + body[-1] + " }"
    if red: body.append("s %s %s;" % (R.choice(["+=", "-="] + ([] if fp else ["^=", "|="])), val())); ret.append("(long)s")
    lo, hi = R.choice([("0", "n"), ("1", "n"), ("j", "n"), ("0 - j", "n")]); c = R.choice(["<", "<="])
    if down: h = "for (%si = %s%s; i %s %s; %s)" % ("" if outer else ct + " ", hi, R.choice(["", " - 1", " + 1"]), R.choice([">", ">="]), lo, R.choice(["i--", "--i", "i -= 1"]))
    else: h = "for (%si = %s; i %s %s; %s)" % ("" if outer else ct + " ", lo, c, hi, R.choice(["i++", "++i", "i += 1"]))
    if outer: ret.append("(long)i")
    print("NI long f%d(%s *a, %s *b, int n, int j, int w, %s x) { %s i = 0; %s s = 1, t = 0; %s %s { %s } return %s; }"
          % (f, t, t, t, ct, "double" if fp else R.choice(["int", "long", "unsigned char"]), " ".join("%s %s = 11;" % p for p in pre), h, " ".join(body), " + 31 * ".join(ret)))
    calls.append((f, mem[t], t))
print("""static void fill(int fp) { int i; if (fp == 1) for (i = 0; i < 2048; i++) M.f[i] = (i * 37) % 101 - 50; else if (fp == 2) for (i = 0; i < 2048; i++) M.d[i] = (i * 37) % 101 - 50; else for (i = 0; i < 2048; i++) M.l[i] = i * 0x9E3779B97F4A7C15ul; }
#define GO(f, m, k) for (q = 0; q < 24; q++) for (o = 0; o < 6; o++) { static const int of[] = {0, 1, -1, 8, 37, 700}; fill(k); H = 7; r = f(M.m + 600, M.m + 600 + of[o], q < 20 ? q - 1 : q * 7 - 60, q % 4, 3 + o * 5, 3); mix(&M, sizeof M); mix(&r, sizeof r); G = G * 31 + H; }
int main(void) { int q, o; long r; unsigned long G = 0;""")
for f, m, t in calls: print('  G = 0; GO(f%d, %s, %d) printf("f%d %%016lx\\n", G);' % (f, m, {"float": 1, "double": 2}.get(t, 0), f))
print("  return 0; }")
