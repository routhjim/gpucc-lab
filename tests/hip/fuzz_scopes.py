#!/usr/bin/env python3
"""Random programs about names of types in blocks: typedefs, tags and enumerators of a few names that hide each other in nested and
neighbouring blocks, loops, switches, statement expressions and inlined functions, used in structures, unions, casts, sizeof,
compound literals, function types. Prints a program for a seed: fuzz_scopes.py SEED [functions]."""
import random, sys
r = random.Random(int(sys.argv[1])); NF = int(sys.argv[2]) if len(sys.argv) > 2 else 6
SC = ["char", "short", "int", "long", "unsigned char", "unsigned short", "unsigned", "unsigned long", "float", "double"]
TN, TG = ["T", "U", "V"], ["s", "t", "e"]
class Scope:
    def __init__(s, up=None): s.up, s.td, s.tag, s.own = up, {}, {}, set()
    def look(s, kind, n):
        while s:
            d = getattr(s, kind)
            if n in d: return d[n]
            s = s.up
    def all(s, kind):
        o = {}
        while s:
            for n, v in getattr(s, kind).items(): o.setdefault(n, v)
            s = s.up
        return o
glob = Scope(); uid = 0; out = []
# a type is ('sc') a scalar, ('agg', fields) or ('arr', elem, n) or ('ptr',); what it is called at a place is found by name
def name(p="v"):
    global uid; uid += 1; return f"{p}{uid}"
def pick(sc, agg=True):
    """-> (specifier text, type)"""
    c = [(n, t) for n, t in sc.all("td").items() if agg or t[0] == "sc"]; g = [(k, t) for k, t in sc.all("tag").items() if t] if agg else []
    x = r.random()
    if c and x < .55: return r.choice(c)
    if g and x < .8:
        n, t = r.choice(g); return f"{t[2]} {n}", t
    s = r.choice(SC); return s, ("sc", s)
def fields(sc, me=None):
    f = []; txt = ""
    for _ in range(r.randint(1, 4)):
        n = name("f"); s, t = pick(sc); k = r.random()
        if k < .15 and t[0] != "arr": m = r.randint(1, 4); txt += f"{s} {n}[{m}]; "; f.append((n, ("arr", t, m)))
        elif k < .28: txt += f"{s} *{n}; "; f.append((n, ("ptr",)))
        elif k < .36: txt += f"int (*{n})({s} *, {s} *); "; f.append((n, ("ptr",)))
        elif k < .44 and me: txt += f"{me} *{n}; "; f.append((n, ("ptr",)))
        elif k < .5: txt += f"struct {{ {s} a, b; }} {n}; "; f.append((n, ("agg", [("a", t), ("b", t)], "struct")))
        elif k < .57 and t[0] == "sc" and t[1] not in ("float", "double"): txt += f"{s} {n} : {r.randint(3, 7)}; "; f.append((n, ("bit",)))
        else: txt += f"{s} {n}; "; f.append((n, t))
    return txt, f
def leaf(path, t):
    while True:
        if t[0] == "sc": return path, t
        if t[0] == "arr": path += f"[{r.randrange(t[2])}]"; t = t[1]
        elif t[0] == "agg": n, t = r.choice(t[1]); path += "." + n
        elif t[0] == "bit": return path, ("sc", "int")
        else: return None, None
def decls(sc, o, ind):
    """some declarations at the start or in the middle of a block"""
    for _ in range(r.randint(1, 3)):
        k = r.random(); avail = [n for n in TN if ("td", n) not in sc.own]; tags = [n for n in TG if ("tag", n) not in sc.own]
        if k < .45 and avail:
            n = r.choice(avail); s, t = pick(sc); x = r.random()
            if x < .2 and t[0] != "arr": m = r.randint(1, 4); o.append(f"{ind}typedef {s} {n}[{m}];"); t = ("arr", t, m)
            elif x < .3: o.append(f"{ind}typedef {s} *{n};"); t = ("ptr",)
            elif x < .45: tx, f = fields(sc); o.append(f"{ind}typedef struct {{ {tx}}} {n};"); t = ("agg", f, "struct")
            else: o.append(f"{ind}typedef {s} {n};")
            sc.own.add(("td", n)); sc.td[n] = t
        elif k < .9 and tags:
            n = r.choice(tags); u = r.choice(["struct", "struct", "struct", "union"])
            if r.random() < .2: o.append(f"{ind}{u} {n};")
            # (inside its own body the tag already names the new type: only pointers to it there, and nothing else by that name)
            sc.own.add(("tag", n)); sc.tag[n] = None; tx, f = fields(sc, f"{u} {n}"); o.append(f"{ind}{u} {n} {{ {tx}}};"); sc.tag[n] = ("agg", f, u)
        elif k > .9 and "E" not in sc.own:
            sc.own.add("E"); o.append(f"{ind}enum {{ E1 = {r.randint(-9, 99)}, E2 }};")
def use(sc, o, ind):
    s, t = pick(sc); k = r.random()
    if k < .3: o.append(f"{ind}h(sizeof({s}{r.choice(['', '', '[3]', ' *'])}));")
    elif k < .4 and t[0] == "sc": o.append(f"{ind}h((long)(({s})(x * {r.choice(['1000', '-77', '3'])})));")
    elif k < .5: o.append(f"{ind}h(E1 + E2 * 2);")
    elif k < .6: o.append(f"{ind}h(_Alignof({s}) * 10 + sizeof(struct {{ char c; {s} v; }}));")
    elif k < .7: o.append(f"{ind}h(({{ typedef {s} W; struct q {{ W a; char b; }}; sizeof(struct q); }}));")
    elif k < .78 and t[0] == "sc": o.append(f"{ind}h((long)((struct {{ {s} a, b; }}){{1, x + 2}}).b);")
    else:
        v = name(); o.append(f"{ind}{{ {s} {v}; h(sizeof {v}); memset(&{v}, 0, sizeof {v});"); p, q = leaf(v, t)
        if p: w = name("w"); o.append(f"{ind}  {p} = x * {r.randint(1, 50)}; h((long){p}); __typeof__({v}) {w}; memcpy(&{w}, &{v}, sizeof {v}); h((long){p.replace(v, w, 1)} + 1);")
        o.append(f"{ind}}}")
def block(sc, o, d, ind):
    decls(sc, o, ind)
    for _ in range(r.randint(1, 4)):
        k = r.random()
        if k < .4 or d > 3: use(sc, o, ind)
        elif k < .5: decls(sc, o, ind)
        else:
            x = r.random(); h = "{" if x < .5 else f"for (int i{d} = 0; i{d} < 2; i{d}++) {{" if x < .7 else f"if (x > {r.randint(0, 4)}) {{" if x < .85 else f"switch (x & 1) {{ case 0: h(1); break; default: {{"
            o.append(ind + h); block(Scope(sc), o, d + 1, ind + "  "); o.append(ind + ("} }" if "switch" in h else "}"))
    use(sc, o, ind)
o = []; glob.own.add("E"); decls(glob, o, ""); decls(glob, o, ""); fs = []
for i in range(NF):
    q = r.choice(["__attribute__((noinline)) ", "static inline ", "static "]); f = [f"{q}void fn{i}(int x) {{"]; block(Scope(glob), f, 0, "  ")
    for j in range(i):
        if r.random() < .25: f.append(f"  fn{j}(x + 1);")
    use(Scope(glob), f, "  ") if False else None
    fs += f + ["}"]
print("#include <stdio.h>\n#include <string.h>\nenum { E1 = 3, E2 };\nstatic unsigned long H; static int N; __attribute__((noinline)) void h(long v) { H = H * 31 + (unsigned long)v; if (N++ < 4000) printf(\"%ld \", v); }")
print("\n".join(o + fs)); print("int main(void) { " + " ".join(f"fn{i}({i % 5}); printf(\"\\n%d: \", {i});" for i in range(NF)) + ' printf("%lu\\n", H); return 0; }')
