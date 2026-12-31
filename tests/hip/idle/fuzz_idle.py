#!/usr/bin/env python3
"""Random programs for -fidle-cores: functions over a tree that write only their locals, with calls, assignments, declarations,
?:, loops and returns mixed at random. usage: fuzz_idle.py SEED > prog.c    The program prints its results."""
import random, sys
R = random.Random(int(sys.argv[1])); TY = ["int", "unsigned", "long", "double", "float", "short"]
class G:
    def __init__(s, k): s.k, s.vars, s.nv, s.heavy = k, [("a", "int"), ("b", "double")], 0, 0
    def atom(s, vs): return R.choice([lambda: R.choice(vs)[0]] * 3 + [lambda: "t->v", lambda: "t->d", lambda: str(R.randint(-9, 99)), lambda: "%.3f" % R.uniform(-2, 2), lambda: "g[%d]" % R.randint(0, 7)])()
    def expr(s, d, vs):
        if d <= 0: return s.atom(vs)
        c = R.random()
        if c < .5: return "(%s %s %s)" % (s.expr(d - 1, vs), R.choice(["+", "-", "*", "<", "=="]), s.expr(d - 1, vs))
        if c < .6: return "(%s ? %s : %s)" % (s.expr(d - 1, vs), s.expr(d - 1, vs), s.expr(d - 1, vs))
        if c < .7: return "small(%s)" % s.expr(d - 1, vs)
        if c < .75: return "(%s)(%s)" % (R.choice(TY[:5]), s.expr(d - 1, vs))
        return s.atom(vs)
    def call(s, vs):
        f = s.k
        if s.k and not s.heavy and R.random() < .3: f = R.randrange(s.k); s.heavy = 1
        return "f%d(%s, %s, %s)" % (f, R.choice(["t->l", "t->r"]) if f == s.k else R.choice(["t->l->l", "t->r->r"]), clampi(s.expr(1, vs)), s.expr(1, vs))
    def rhs(s, vs, calls):
        c = R.random()
        if calls and c < .55: return "%s %s %s" % (s.call(vs), R.choice(["+", "-", "*"]), s.expr(1, vs)) if R.random() < .5 else s.call(vs)
        if calls > 1 and c < .7: return "%s %s %s" % (s.call(vs), R.choice(["+", "-"]), s.call(vs))
        if calls and c < .76: return "%s ? %s : %s" % (s.expr(1, vs), s.call(vs), s.expr(1, vs))
        return s.expr(2, vs)
    def block(s, n, vs, ind, budget):
        o, vs = [], list(vs)
        for _ in range(n):
            c = R.random(); p = "    " * ind
            calls = 2 if budget[0] > 1 else budget[0]
            if c < .3:
                s.nv += 1; ty = R.choice(TY); r = s.rhs(vs, calls); budget[0] -= r.count("f"); v = "v%d" % s.nv
                if R.random() < .15 and len(vs) > 2: v = R.choice(vs[2:])[0] if ind > 1 and "%s = " % v not in r else v
                if any(v == x for x, _ in vs) and ind <= 1: v = "v%d" % s.nv
                if R.random() < .2: r2 = s.expr(1, vs); o.append("%s%s %s = %s, w%d = %s;" % (p, ty, v, r, s.nv, r2)); vs.append(("w%d" % s.nv, ty))
                elif v in r.replace("(", " ").replace(")", " ").split(): continue
                else: o.append("%s%s %s = %s;" % (p, ty, v, r))
                vs = [x for x in vs if x[0] != v] + [(v, ty)]
            elif c < .8:
                v, ty = R.choice(vs); r = s.rhs(vs, calls); budget[0] -= r.count("f"); o.append("%s%s %s %s;" % (p, v, R.choice(["=", "=", "+=", "-=", "*="]), r))
            elif c < .9: o.append("%sif (%s) {\n%s\n%s}%s" % (p, s.expr(1, vs), s.block(R.randint(1, 3), vs, ind + 1, budget), p, (" else {\n%s\n%s}" % (s.block(R.randint(1, 3), vs, ind + 1, budget), p)) if R.random() < .5 else ""))
            elif c < .95: o.append("%sfor (int i%d = 0; i%d < %d; i%d++) { %s += i%d * %s; }" % (p, ind, ind, R.randint(1, 4), ind, R.choice(vs)[0], ind, s.atom(vs)))
            else: o.append(p + ";")
        s.last = vs
        return "\n".join(o)
def clampi(e): return "(int)small(%s)" % e
print("#include <stdio.h>\n#include <stdlib.h>\ntypedef struct node { struct node *l, *r; int v; double d; } node;\nstatic int g[8] = { 3, 1, 4, 1, 5, 9, 2, 6 };\nstatic node leaf;")
print("static node *mk(int d, unsigned *s) { node *n = calloc(1, sizeof *n); if (!d) { n->l = n->r = n; return n; } *s ^= *s << 13; *s ^= *s >> 17; *s ^= *s << 5; n->v = (int)(*s % 41) - 20; n->d = (*s >> 8) % 1000 * 0.001; n->l = mk(d - 1, s); n->r = mk(d - 1, s); return n; }")
print("static double small(double x) { return x > -1e6 && x < 1e6 ? x * 0.5 : 1.0; }")
N = R.randint(1, 4); rt = []
for k in range(N):
    g = G(k); ty = R.choice(TY[:5]); rt.append(ty); body = g.block(R.randint(3, 9), g.vars, 1, [R.randint(2, 4)]); vs = g.last; c = R.random()
    ret = "small(%s) + %s" % (g.expr(1, vs), " + ".join(v for v, _ in vs)) if c < .6 else "%s + %s * 0.5" % (g.expr(1, vs), vs[-1][0])
    # everything is folded into a bounded value, so that no conversion overflows
    print("%s%s f%d(node *t, int a, double b)\n{\n    if (t->l == t) return (%s)small(a + b);\n%s\n    return (%s)small(%s);\n}" % (R.choice(["static ", ""]), ty, k, ty, body, ty, ret))
print("int main(void)\n{\n    unsigned s = %d; node *t = mk(%d, &s); (void)leaf;" % (R.randint(1, 9999), R.randint(5, 8)))
for k in range(N): print("    { %s x = f%d(t, 3, 0.5), y = f%d(t->l, -2, 1.5); printf(\"%%a %%a\\n\", (double)x, (double)y); }" % (rt[k], k, k))
print("    return 0;\n}")
