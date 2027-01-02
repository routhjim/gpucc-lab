#!/usr/bin/env python3
"""fuzz_globmem.py <seed> [functions]: a random C program whose functions load and store named objects of all types, members, elements of named arrays,
aliases, unions and pointers to them, in straight code, conditions and loops (GPUCC_GLOBMEM; tests/hip/globmem.c). Defined C, so any two compilers print
the same, with one exception: gcc from -O1 on (seen with 16) may miss that an alias and its target are one object. For such a compiler
-DNO_ALIAS makes the second name a macro, which means the same: compare `gcc -DNO_ALIAS` with gpucc without it."""
import random, re, sys
R = random.Random(int(sys.argv[1])); NF = int(sys.argv[2]) if len(sys.argv) > 2 else 24
T = ["unsigned", "unsigned short", "short", "unsigned char", "signed char", "unsigned long", "double", "float"]
G = [("g%d" % i, R.choice(T), R.random() < 0.4) for i in range(12)]; A = [("a%d" % i, R.choice(T[:6])) for i in range(4)]
print("#include <stdio.h>\n#define NI __attribute__((noinline))")
for n, t, s in G: print("%s%s %s = %d;" % ("static " if s else "", t, n, R.randrange(100)))
for n, t in A: print("%s %s[16] = {%s};" % (t, n, ", ".join(str(R.randrange(100)) for _ in range(16))))
ND = [g for g in G if not g[2]] or G[:1]
AL = [("e%d" % i,) + g[1:] + (g[0],) for i, g in enumerate(R.sample(ND, min(2, len(ND)))) if not g[2]]
for n, t, _, o in AL: print('#ifdef NO_ALIAS\n#define %s %s\n#else\nextern %s %s __attribute__((alias("%s")));\n#endif' % (n, o, t, n, o))
print("struct S { unsigned x; short y; double z; unsigned v[4]; } s0 = {1, 2, 3, {4, 5, 6, 7}}, s1;\nunion U { unsigned i; unsigned short h[4]; unsigned char c[8]; unsigned long l; } u0 = {5};")
PT = [(g[0], g[1]) for g in R.sample(G, 4)]
for i, (n, t) in enumerate(PT): print("%s *p%d = &%s;" % (t, i, n))
print("struct L { struct L *next; unsigned v; unsigned char *s; } l0, l1, l2, *hd = &l0, *cu = &l1, *sp;\nunsigned char buf[64], *c0 = buf + 8, *c1 = buf + 20, *cs;")
print("unsigned char *pb = (unsigned char *)&%s;\nvolatile unsigned vv;" % G[0][0])
def lv(ix):
    k = R.random()
    if k < 0.5: return R.choice(G)[:2]
    if k < 0.58 and AL: return R.choice(AL)[:2]
    if k < 0.68: i = R.randrange(4); return ("(*p%d)" % i, PT[i][1])
    if k < 0.83: n, t = R.choice(A); return ("%s[%s]" % (n, R.choice([str(R.randrange(16)), ix + " & 15", "(%s + 1) & 15" % ix])), t)
    if k < 0.87: return R.choice([("u0.i", "unsigned"), ("u0.h[%s & 3]" % ix, "unsigned short"), ("u0.h[1]", "unsigned short"), ("u0.c[%s & 7]" % ix, "unsigned char"), ("u0.c[2]", "unsigned char"), ("u0.l", "unsigned long")])
    if k < 0.96: m, t = R.choice([("x", "unsigned"), ("y", "short"), ("z", "double"), ("v[%d]" % R.randrange(4), "unsigned"), ("v[%s & 3]" % ix, "unsigned")]); return (R.choice(["s0.", "s1."]) + m, t)
    return ("vv", "unsigned")
IX = next((i for i, g in enumerate(G) if not g[1] in ("double", "float")), 0)
fp = lambda t: t in ("double", "float")
def rd(ix):      # a value as unsigned; floating-point ones stay below 2^20
    n, t = lv(ix); return "(unsigned)(int)%s" % n if fp(t) else "(unsigned)%s" % n
def ex(ix, d=2):
    if d == 0 or R.random() < 0.3: return R.choice([rd(ix), rd(ix), ix, "%du" % R.randrange(300)])   # (unsigned: a product of four does not overflow)
    return "(%s %s %s)" % (ex(ix, d - 1), R.choice("+-*^&|"), ex(ix, d - 1))
def one(e, seen=0):      # at most one access to the volatile object in an expression: the order of two is not defined
    n = [seen]
    def f(m): n[0] += 1; return "vv" if n[0] == 1 else "7u"
    return re.sub(r"\bvv\b", f, e)
def loc(ix, ind):      # a local is copied, then changed, and a loop brings the change back to the copy; what it holds goes to the globals
    c = lambda: R.randrange(-3, 9); t = R.choice(["int", "short", "unsigned char", "signed char", "long"]); g = lambda: R.choice([n for n, t_, _ in G if not fp(t_)] or ["buf[0]"]); q = "q%d" % ind
    step = R.choice(["y = x; x = %d;" % c(), "y = x; x = z; z = y;", "y = x--; if (y == %d) x = %d;" % (c(), c()), "y = x; if (%s & 1) x = %d; else x = %d;" % (ix, c(), c())])
    return "{ %s x = %d, y = %d, z = %d; unsigned %s = %s & 7; do { %s %s %s } while (%s-- > 0); %s = y; %s ^= (x + z) & 255; }" % (
        t, c(), c(), c(), q, ix, step, R.choice(["", "%s += y & 7;" % g(), "if (y == %d) %s;" % (c(), R.choice(["break", "continue"])), "if (y & 1) %s = y;" % g()]), R.choice(["", "%s ^= y & 255;" % g()]), q, g(), g())
def st(ix, d, ind, loop):
    k = R.random(); p = "    " * ind
    if k < 0.6 or d == 0:
        n, t = lv(ix); op = R.randrange(4); e = one(ex(ix), n == "vv" and op != 0)
        if fp(t): return p + R.choice(["%s = (int)(%s & 1023) * 0.5;" % (n, e), "%s = %s * 0.5 + (int)(%s & 255);" % (n, n, e)])
        return p + ["%s = %s;" % (n, e), "%s += %s;" % (n, e), "%s++;" % n, "%s ^= %s;" % (n, e)][op]
    if k < 0.63: return p + R.choice(["cu->v += %s; cu = cu->next;" % rd(ix), "sp = hd; hd = cu; cu = sp; hd->v ^= cu->v + %s;" % ix, "cs = c0; c0 = c1; c1 = cs; *c0 += c1[1] + %s; c1[2] = *cs;" % rd(ix),
        "hd->next->v = hd->v + cu->v; hd = hd->next; %s ^= hd->v;" % G[IX][0], "cu->s[%s & 7]++; %s += cu->s[2] + hd->s[1] + cu->v;" % (ix, G[IX][0]), "if (*c0++ & 1) c1[3]++; else *c1 += c0[-1]; if (c0 > buf + 40) c0 = buf + 8;"])
    if 0.66 <= k < 0.74 and d: return p + loc(ix, ind)
    if k < 0.66: return p + R.choice(["ext(%s);" % ix, "pb[0] = %s;" % ix, '__asm__ volatile("" : : : "memory");', "s1 = s0;"])
    if k < 0.84: return p + "if (%s & %d) {\n%s\n%s}" % (rd(ix), R.choice([1, 2, 4]), body(ix, d - 1, ind + 1, loop), p) + (" else {\n%s\n%s}" % (body(ix, d - 1, ind + 1, loop), p) if R.random() < 0.5 else "")
    if k < 0.88 and loop: return p + "if (%s %% 7 == 3) %s;" % (ix, R.choice(["break", "continue"]))
    v = "jk"[d & 1] + str(ind); return p + "for (unsigned %s = 0; %s < %s; %s++) {\n%s\n%s}" % (v, v, R.choice(["n & 31", "9", "20"]), v, body(v, d - 1, ind + 1, True), p)
def body(ix, d, ind, loop): return "\n".join(st(ix, d, ind, loop) for _ in range(R.randrange(2, 7)))
print("NI void ext(unsigned n) { g1 += n & 3; a0[n & 15]++; }")
for f in range(NF): print("NI unsigned f%d(unsigned n) {\n%s\n    return %s;\n}" % (f, body("n", 2, 1, False), one(ex("n"))))
print("static void show(int f, unsigned r) {\n    printf(\"%d %u:\", f, r);")
for n, t, _ in G: print("    printf(\" %%g\", (double)%s);" % n)
print("    unsigned long h = 0; for (int i = 0; i < 16; i++) h = h * 31 + %s;" % " + ".join("%s[i]" % a for a, _ in A))
print("    for (int i = 0; i < 64; i++) h = h * 31 + buf[i]; h += l0.v * 3 + l1.v * 5 + l2.v * 7 + (hd == &l1) + (hd == &l2) * 2 + (cu == &l1) * 11 + (cu == &l2) * 22 + (c0 - buf) * 13 + (c1 - buf) * 17;\n    printf(\" %lu %lx %u %d %g %u %u | %u %d %g %u\\n\", h, u0.l, s0.x, s0.y, s0.z, s0.v[1], s0.v[3], s1.x, s1.y, s1.z, s1.v[2]);\n}\nint main(void) {\n    l0.next = &l1; l1.next = &l2; l2.next = &l0; l0.s = buf; l1.s = buf + 9; l2.s = buf + 30; for (int i = 0; i < 64; i++) buf[i] = i * 7;\n    for (unsigned n = 1; n < 60; n += 13) {")
for f in range(NF): print("        show(%d, f%d(n));" % (f, f))
print("    }\n    return 0;\n}")
