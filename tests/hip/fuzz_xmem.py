#!/usr/bin/env python3
"""fuzz_xmem.py <seed>: a random C program with float / double objects in the frame whose addresses are known elsewhere (GPUCC_XMEM, o2m_stage).

Direct and indexed accesses, stores through pointers that may or cannot reach them, unions, block copies, calls that change or only
read them, loops, joins, volatile objects. Prints hashes of the bits; compare with gcc -O1 -ffp-contract=off."""
import random, sys
R = random.Random(int(sys.argv[1]))
print("""#include <stdio.h>
#include <string.h>
#include <stdint.h>
#define NI __attribute__((noinline))
typedef union { double d[2]; float f[4]; uint32_t u[4]; } U; typedef struct { double a, b; float c, d; int e; } S;
static uint64_t H = 1469598103934665603ull; static double *P; static float *Q; static U *V; static S *W; static int G = 3; static double T[8]; static float TF[8]; static int TI[8];
NI static void hd(double v) { uint64_t b; if (v != v) v = 7.5; memcpy(&b, &v, 8); H = (H ^ b) * 1099511628211ull; }
NI static void set(double* p, float* q, U* v, S* w) { P = p; Q = q; V = v; W = w; }
NI static void chg(int k) { P[k & 3] += 0.5; Q[k & 3] -= 1; W->b = W->a + 1; V->f[k & 3] = k; G++; }
NI static double rd(int k) { return P[k & 3] + Q[k & 3] + W->a + W->c; }
NI static double rdp(const double* p, int k) { return p[k & 1] * 0.5; }
NI static void out(double* p, double x) { p[0] = x; p[1] = -x; }""")
n = [0]


def func(fi):
    L = []; x = ["x%d" % i for i in range(R.randint(2, 9))]; y = ["y%d" % i for i in range(R.randint(1, 4))]; c = R.choice
    def lv():
        r = R.random()
        if r < .45: return "a[%d]" % R.randrange(4)
        if r < .65: return "f[%d]" % R.randrange(4)
        if r < .80: return "s." + c("abcd")
        if r < .86: return c(["u.d[0]", "u.d[1]", "u.f[0]", "u.f[3]"])
        if r < .90: return "a[(i + %d) & 3]" % R.randrange(4)
        if r < .93: return "v[%d]" % R.randrange(2)
        if r < .96: return "P[%s]" % c(["i & 3", "1"])
        return c(["T[i & 7]", "TF[i & 7]", "Q[i & 3]", "*p"])
    def at(): return c(x) if R.random() < .45 else c(y) if R.random() < .1 else lv()
    def ex(k=0):
        r = R.random()
        if r < .35 or k > 2: return at()
        if r < .42: return c(["0.5", "-1.25", "2.0", "0.0", "-0.0"])
        return "(%s %s %s)" % (ex(k + 1), c("++-*"), ex(k + 1))
    def asg(v): return "%s = %s; if (!(%s < 1e9 && %s > -1e9)) %s = %s;" % (v, ex(), v, v, v, c(["0.5", "-2.0", "1.5"]))
    def st(k, dep):
        p = "  " * dep; r = R.random()
        if r < .35: v = lv(); L.append("%s%s = %s;" % (p, v, c(x + y)))
        elif r < .62: L.append(p + asg(c(x + x + y)))
        elif r < .72: L.append(p + c(["chg(i);", "%s = rd(i);" % c(x), "%s = rdp(a, i);" % c(x), "out(&s.a, %s);" % c(x), "hd(%s);" % at(), "p = &a[%d];" % R.randrange(4), "p = &s.b;"]))
        elif r < .80: L.append(p + c(["TI[i & 7] = i;", "((unsigned char*)P)[i & 31] ^= 64;", "u.u[%d] ^= 0x80000000u;" % R.randrange(4), "u.u[i & 1] = %d;" % R.randrange(99), "memcpy(&a[0], &a[2], 8);", "{ uint64_t b; memcpy(&b, &a[1], 8); b ^= 1ull << 63; memcpy(&a[1], &b, 8); }",
                                      "s = *W;", "{ S t = {1, 2, 3, 4, i}; s = t; }", "memset(f, 0, 8);", "{ S t = s; *W = t; }", "G ^= s.e;", "s.e = i;"]))
        elif r < .90 and dep < 4: L.append("%sif (%s < %s) {" % (p, at(), at())); [st(k, dep + 1) for _ in range(R.randint(1, 4))]; L.append(p + ("} else {" if R.random() < .5 else "}")); L[-1][-1] == "{" and ([st(k, dep + 1) for _ in range(R.randint(1, 4))], L.append(p + "}"))
        elif k and dep < 4:
            v = "k%d" % n[0]; n[0] += 1; L.append("%sfor (int %s = 0; %s < %d; %s++) { i += %s;" % (p, v, v, R.randint(1, 7), v, v)); [st(k - 1, dep + 1) for _ in range(R.randint(2, 9))]
            if R.random() < .3: L.append("%s  if (%s > 1e3) %s;" % (p, at(), c(["break", "continue"])))
            L.append(p + "}")
    L.append("NI static double fn%d(double m, float z, int i) {\n  double a[4] = {m, 1, m + 2, 3}; float f[4] = {z, 1, 2, z - 1}; U u; S s = {m, 2, z, 4, 5}; volatile double v[2]; double* p = &a[1]; u.d[0] = m; u.d[1] = z; v[0] = m; v[1] = 2; set(a, f, &u, &s);%s" % (fi, c(["", " P = (double*)&v[0] - 0; P = a;"])))
    for i, w in enumerate(x): L.append("  double %s = m * %d + %d;" % (w, i % 3, i))
    for i, w in enumerate(y): L.append("  float %s = z + %d;" % (w, i))
    for _ in range(R.randint(6, 26)): st(2, 1)
    for w in x + y + ["a[0]", "a[1]", "a[2]", "a[3]", "f[0]", "f[1]", "f[2]", "f[3]", "s.a", "s.b", "s.c", "s.d", "v[0]", "v[1]", "u.f[0]", "u.f[1]", "u.d[1]"]: L.append("  hd(%s);" % w)
    L.append("  return %s;\n}" % at()); print("\n".join(L))


N = R.randint(2, 5)
for f in range(N): func(f)
print("int main(void) {\n  for (int i = 0; i < 8; i++) { T[i] = i * 0.75 - 2; TF[i] = i; }")
for f in range(N): print("  for (int r = 0; r < 5; r++) { hd(fn%d(r * 1.5 - 2, r * 0.5f, r)); printf(\"%d %%d %%llx %%d\\n\", r, (unsigned long long)H, G); }" % (f, f))
print("  return 0;\n}")
