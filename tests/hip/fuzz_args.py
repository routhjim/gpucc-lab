#!/usr/bin/env python3
"""fuzz_args.py <seed> [functions]: a random C program of functions that take structs, integers and doubles by value, more than fit in registers:
fields read, written, indexed, pointed at, in loops, passed on by value and returned. Two compilers must print the same (and may be mixed:
-DHALF=1 and -DHALF=2 split the functions between two objects)."""
import random, sys
R = random.Random(int(sys.argv[1])); NF = int(sys.argv[2]) if len(sys.argv) > 2 else 16
P = print; C = R.choice
P("#include <stdio.h>\n#include <string.h>\n#define NI __attribute__((noinline))\ntypedef unsigned u32;\nstatic double fix(double v) { return v > -1e5 && v < 1e5 ? v : 1.5; }")
ST = []
for k in range(5):
    fl = []
    for j in range(R.randrange(3, 8)):
        t = C(["int", "int", "long", "double", "double", "short", "char", "float", "u32"]); n = C([0, 0, 0, 2, 4])
        fl.append((t, f"m{j}", n))
    if R.random() < .2: fl.insert(0, ("_Alignas(16) double", "al", 0))
    P(f"typedef struct {{ {' '.join(f'{t} {n}' + (f'[{a}]' if a else '') + ';' for t, n, a in fl)} }} S{k};"); ST.append(fl)
fp = lambda t: "double" in t or t == "float"
def lit(k): return "{ " + ", ".join("{ " + ", ".join(str(R.randrange(-50, 90)) for _ in range(a)) + " }" if a else str(R.randrange(-50, 90)) for t, n, a in ST[k]) + " }"
sigs = []
for f in range(NF):
    ps = [C(["int", "int", "long", "double", "double", 0, 1, 2, 3, 4, 0, 1]) for _ in range(R.randrange(2, 11))]
    ret = C(["double", "double", C(range(5))]); sigs.append((ps, ret))
    P(f"{'double' if ret == 'double' else f'S{ret}'} f{f}({', '.join((f'S{p}' if isinstance(p, int) else p) + f' p{i}' for i, p in enumerate(ps))});")
for f, (ps, ret) in enumerate(sigs):
    P(f"#if HALF != {1 + f % 2}\n{'double' if ret == 'double' else f'S{ret}'} f{f}({', '.join((f'S{p}' if isinstance(p, int) else p) + f' p{i}' for i, p in enumerate(ps))}) {{\n  double s = {f}; int i;")
    def lv(rd=True):
        i = R.randrange(len(ps)); p = ps[i]
        if not isinstance(p, int): return f"p{i}", p
        t, n, a = C(ST[p]); return f"p{i}.{n}" + (f"[{C(['0', '1', 'i & 1', str(a - 1)])}]" if a else ""), t
    def ex(): a, b = lv()[0], lv()[0]; return C([f"{a}", f"{a} + {b}", f"{a} - {b}", f"{a} * 0.5 + {b}"])
    def st(T, d=0):
        k = R.randrange(13); v, t = lv()
        val = f"fix({ex()})" if fp(t) else f"({t})((int)fix({ex()}) & {C([63, 127, 31])})"
        if k < 4: P(f"{T}{v} = {val};")
        elif k < 7: P(f"{T}s = fix(s * 0.5 + {ex()});")
        elif k == 7: P(f"{T}{{ {t.replace('_Alignas(16) ', '')} *q = &{v}; *q {C(['+=', '-='])} {R.randrange(1, 9)}; s += *q > 100 ? 1 : 2; if (*q > 1000 || *q < -1000) *q = 1; }}")
        elif k == 8 and d < 2: P(f"{T}if ({ex()} > {R.randrange(-20, 60)}) {{"); st(T + "  ", d + 1); P(f"{T}}}")
        elif k == 9 and d < 1:
            P(f"{T}for (i = 0; i < {R.randrange(2, 7)}; i++) {{"); [st(T + "  ", d + 1) for _ in range(R.randrange(1, 4))]; P(f"{T}}} i = 0;")
        elif k >= 10 and f and d < 2:
            g = R.randrange(f); gp, gr = sigs[g]; args = []
            for p in gp:
                c = [f"p{i}" for i, q in enumerate(ps) if q == p and isinstance(p, int)]
                args.append(C(c) if c and R.random() < .8 else f"g{p}" if isinstance(p, int) else C([f"{p}".strip() and f"({p})fix({ex()})", str(R.randrange(99))]))
            call = f"f{g}({', '.join(args)})"; h = [f"p{i}" for i, q in enumerate(ps) if q == gr and isinstance(gr, int)]
            if gr == "double": P(f"{T}s = fix(s + {call});")
            elif h: P(f"{T}{C(h)} = {call};")
            else: P(f"{T}s = fix(s + {call}.{[n + ('[1]' if a else '') for t, n, a in ST[gr]][-1]});")
        else: P(f"{T}s += {v} > 3;")
    for i in range(5): P(f"  extern S{i} g{i};") if i == 0 else P(f"  extern S{i} g{i};")
    P("  i = 0;"); [st("  ") for _ in range(R.randrange(3, 9))]
    tot = " + ".join(f"(double)p{i}.{n}" + ("[1]" if a else "") for i, p in enumerate(ps) if isinstance(p, int) for t, n, a in ST[p]) or "0"
    r = [f"p{i}" for i, q in enumerate(ps) if q == ret and isinstance(ret, int)]
    P(f"  return fix(s + ({tot}) * 0.01);" if ret == "double" else f"  return {C(r) if r else f'g{ret}'};"); P("}\n#endif")
P("#if HALF != 2\n" + "\n".join(f"S{k} g{k} = {lit(k)};" for k in range(5)))
P("int main(void) { int k;" + "".join(f" S{k} v{k} = {lit(k)};" for k in range(5)))
for f, (ps, ret) in enumerate(sigs):
    a = ", ".join(f"{C('gv')}{p}" if isinstance(p, int) else f"k * {R.randrange(1, 9)} + {R.randrange(9)}" for p in ps)
    if ret == "double": P(f'  for (k = 0; k < 4; k++) printf("{f} %.10g\\n", f{f}({a}));')
    else: P(f'  for (k = 0; k < 4; k++) {{ S{ret} r = f{f}({a}); printf("{f}' + " %.10g" * len(ST[ret]) + '\\n", ' + ", ".join(f"(double)r.{n}" + ("[1]" if x else "") for t, n, x in ST[ret]) + "); }")
P("  return " + " + ".join(f"(v{k}.{ST[k][-1][1]}{'[0]' if ST[k][-1][2] else ''} > 1000)" for k in range(5)) + "; }\n#endif")
