#!/usr/bin/env python3
"""Random time loops for the GPU nest pass (src/gpu_nest_rewrite.hpp): gpucc's program, with everything that may
go to the GPU sent there, must print what gcc's prints (every byte of every array, hashed, and the counters);
where a loop ends in NaNs, what gpucc's own loops print.

    tests/hip/offload/fuzz_nest.py [gpucc] [first seed] [seeds]

One program holds 12 time loops over 1- to 3-dimensional arrays (declared dimensions, pointers to rows, flat
subscripts a[i*n + j]), with stencils, in-place updates, recurrences, loops that run down, temporaries,
pointer swaps, integers and mixed types, conditions, neighbours that may not exist, calls, sums, minima and
maxima, do loops, and sums that have to run in order; the other
half has bounds that depend on the step or on each other, factorisation steps, and nests by themselves. About a third of the loops have a dependence that forbids running
them in parallel: the pass must see that. Every subscript stays inside its array. Prints how many loops ran
on the GPU; exit status 1 on any difference."""
import os, random, re, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(HERE + "/../../..")
G = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else ROOT + "/build-hip/gpucc"
FIRST = int(sys.argv[2]) if len(sys.argv) > 2 else 1
COUNT = int(sys.argv[3]) if len(sys.argv) > 3 else 6
GRUN = HERE + "/../grun.sh"
SZ = [61, 47, 23]                       # one size per dimension

def loop(r, k):
    nd = r.choice([1, 2, 2, 2, 3]); style = r.choice(["dim", "row", "flat", "flat", "const"]) if nd > 1 else r.choice(["dim", "flat"])
    ty = r.choice(["double", "double", "float", "int", "unsigned", "long"]); fp = ty in ("double", "float")
    na = r.randint(2, 3); arr = [f"a{x}" for x in range(na)]
    dims = SZ[:nd]; names = ["n0", "n1", "n2"][:nd]; ct = r.choice(["int", "int", "long", "unsigned", "size_t"]); decl = r.random() < 0.5
    def ref(a, ix):
        if style in ("dim", "row"): return a + "".join(f"[{x}]" for x in ix)
        st = [str(d) for d in dims] if style == "const" else names
        e = ix[0]
        for d in range(1, nd): e = f"({e})*{st[d]} + {ix[d]}" if r.random() < 0.7 else f"{ix[d]} + {st[d]}*({e})"
        return f"{a}[{e}]"
    def off(v, m=1):
        o = r.choice([0, 0, 0, 1, -1, m, -m]); return v if o == 0 else f"{v} {'+' if o > 0 else '-'} {abs(o)}" if r.random() < 0.8 else f"{o} + {v}"
    V = ["i", "j", "k"][:nd]
    def lit(): return (f"{r.uniform(-1, 1):.3f}" + ("f" if ty == "float" and r.random() < 0.8 else "")) if fp else str(r.randint(1, 9))
    def expr(srcs, vars_, extra=()):
        t = []
        for _ in range(r.randint(1, 5)):
            q = ref(r.choice(srcs), [off(v, 2) for v in vars_]); c = r.random()
            if c < 0.4: q = f"{lit()} * {q}"
            elif c < 0.5 and fp: q = f"{q} / {r.choice(['3.7', 's0', '(1.5 + s1)'])}"
            elif c < 0.6 and fp: q = f"fabs({q})"
            elif c < 0.7: q = f"-{q}" if not t else q
            t.append(q)
        if r.random() < 0.15: t.append(edge(r.choice(srcs)))
        if r.random() < 0.08 and fp: t.append(f"sqrt{'f' if ty == 'float' else ''}(fabs{'f' if ty == 'float' else ''}({ref(r.choice(srcs), vars_)}))")
        if r.random() < 0.08 and not fp and ty != "unsigned": t.append(f"{ref(r.choice(srcs), vars_)} % 7 / 2")
        t += [e for e in extra if r.random() < 0.6]
        if r.random() < 0.3: t.append("t")
        if r.random() < 0.3 and fp: t.append("s1")
        e = t[0]
        for x in t[1:]: e += r.choice([" + ", " + ", " - "]) + x
        if r.random() < 0.3 and len(t) > 1: e = f"{'0.25' if fp else '3'} * ({e})"
        return e
    def cond(srcs):
        v = r.choice(V); n = names[V.index(v)]; x = ref(r.choice(srcs), V)
        q = r.choice([f"{v} == 2", f"{v} < {n} - 5", f"{v} % 3 != 1", f"{x} > {lit()}", f"{v} > 7 && {x} < {lit()}", f"!({v} & 1) || {x} >= 0"])
        return q
    def edge(a):                                         # a neighbour that may not exist
        v = r.choice(V); k = V.index(v); n = names[k]; lo = r.random() < 0.5; q = list(V); q[k] = f"{v} {'-' if lo else '+'} 1"
        return f"({v} {'>' if lo else '<'} {'0' if lo else n + ' - 1'} ? {ref(a, q)} : {ref(a, V)})"
    def nest(dst, srcs):
        depth = nd; order = list(range(nd))
        if r.random() < 0.2: r.shuffle(order)
        down = [r.random() < 0.15 for _ in range(nd)]; head = []
        for d in order:
            v, n = V[d], names[d] if style != "const" or r.random() < 0.5 else str(dims[d]); q = f"{ct} " if decl else ""
            if down[d] and ct not in ("unsigned", "size_t"): head.append(f"for ({q}{v} = {n} - 3; {v} {r.choice(['>= 2', '> 1'])}; {r.choice([v + '--', '--' + v, v + ' -= 1'])})")
            else: head.append(f"for ({q}{v} = 2; {v} {r.choice(['< ' + n + ' - 2', '<= ' + n + ' - 3'])}; {r.choice([v + '++', '++' + v, v + ' += 1'])})")
        body = []; at = [off(v) if r.random() < 0.15 else v for v in V]
        c = r.random()
        if c < 0.25: body.append(f"{ty} q = {expr(srcs, V)};"); body.append(f"{ref(dst, at)} = q{' * q' if fp and r.random() < .3 else ''};")
        elif c < 0.45: body.append(f"{ref(dst, at)} {r.choice(['+=', '-=', '*=' if not fp else '+='])} {expr(srcs, V)};")
        else: body.append(f"{ref(dst, at)} = {expr(srcs, V)};")
        c = r.random()
        if c < 0.12:                                     # two sides
            alt = f"{ref(dst, at)} = {expr(srcs, V)};"
            body[-1:] = [f"if ({cond(srcs)}) {{ {' '.join(body)} }} else {{ {alt} }}"] if len(body) == 1 else body[-1:]
        elif c < 0.24 and len(body) == 1: body = [f"if ({cond(srcs)}) {body[0]}"]                  # stored sometimes
        elif c < 0.34 and len(body) == 1: body = [f"if ({cond(srcs)}) continue;", body[0]]
        if r.random() < 0.2:                             # results of the whole nest
            q = r.choice(["cnt += {i};", "cnt -= {i} * 3;", "if ({e} > top) top = {e};", "if (low > {e}) low = {e};", "{{ {ty} z = {e}; if (z > top) top = z; }}"])
            e = ref(dst, at); body.append(q.format(i="1" if fp else e, e=e, ty=ty))
        if r.random() < 0.2 and len(srcs) > 1: body.append(f"{ref(srcs[-1], V)} = {expr([dst], V)};")
        if r.random() < 0.5 or len(body) > 1: return " ".join(head) + " { " + " ".join(body) + " }"
        return "\n      ".join(head) + " " + body[0]
    nests = []; bad = r.random()
    if style in ("flat", "const") and nd > 0 and na >= 2 and r.random() < 0.4 and ty != "unsigned":
        nests = [nest("a1", ["a0"] + (["a2"] if na > 2 else []))]
        tail = r.choice([f"{ty}* tmp = a0; a0 = a1; a1 = tmp;", "w = a0; a0 = a1; a1 = w;"])
    else:
        tail = ""
        for _ in range(r.randint(1, 3)):
            d = r.choice(arr); srcs = [a for a in arr if a != d]
            if bad < 0.35: srcs.append(d)                    # reads its own neighbours: mostly not parallel
            nests.append(nest(d, srcs))
        if nd == 2 and r.random() < 0.4:                       # rows in parallel, a recurrence along each
            d = arr[0]; q = f"{ct} " if decl else ""
            nests.append(f"for ({q}i = 1; i < n0 - 1; i++) {{ {ref(d, ['i', '0'])} = {ref(arr[1], ['i', '1'])}; for ({q}j = 1; j < n1; j++) {ref(d, ['i', 'j'])} = {lit()} * {ref(d, ['i', 'j - 1'])} + {ref(arr[1], ['i', 'j'])}; }}")
    def par(a): 
        if style == "dim": return f"{ty} {a}" + "".join(f"[{d}]" for d in dims)
        if style == "row": return f"{ty} (*{a})" + "".join(f"[{d}]" for d in dims[1:])
        return f"{ty} *{r.choice(['', 'restrict '])}{a}"
    # a sum in the source's order, which stays on the host, and what is made of it
    pre = ""
    if r.random() < 0.15 and fp and not tail:
        a = r.choice(arr); q = f"{ct} " if decl else ""
        heads = " ".join(f"for ({q}{V[d]} = 0; {V[d]} < {names[d]}; {V[d]}++)" for d in range(nd))
        pre = f"sum = 0; {heads} sum += {ref(a, V)}; mean = sum / 1000;"
        nests.append(nest(arr[0], arr[1:]).replace("s1", "mean"))
    # some nests move into functions
    helpers = ""
    if not decl and r.random() < 0.35 and not pre:
        k2 = r.randrange(len(nests))
        if all(w not in nests[k2] for w in ("cnt", "top", "low")):
            ps = ", ".join(par(a) for a in arr) + "".join(f", {ct} n{d}" for d in range(3)) + ", double s0, float s1, int t"
            helpers = f"static void h{k}({ps}) {{ {ct} i, j, k; {nests[k2]} }}\n"
            nests[k2] = f"h{k}({', '.join(arr)}, n0, n1, n2, s0, s1, t);"
    tdecl = r.random() < 0.5; steps = r.choice(["for (%st = 0; t < steps; t++)", "for (%st = 1; t <= steps; ++t)"]) % ("int " if tdecl else "")
    vars_ = "" if decl else f"{ct} i = -7, j = -7, k = -7;"
    loop_ = r.random() < 0.25 and not tdecl
    src = helpers + f"static void f{k}(int steps, " + ", ".join(par(a) for a in arr) + "".join(f", {ct} n{d}" for d in range(3)) + f", double s0, float s1, long* out) {{\n  {vars_} {'' if tdecl else 'int t = -7;'} {ty}* w = 0; {ty} top = 0, low = 0; long cnt = 0; {ty} sum = 0, mean = 0;\n"
    src += ("#pragma omp parallel\n" if r.random() < 0.1 else "") + ("  t = 0; do {\n    " if loop_ else f"  {steps} {{\n    ") + (pre + "\n    " if pre else "") + "\n    ".join(nests) + (f"\n    {tail}" if tail else "") + ("\n    t++;\n  } while (t < steps);\n" if loop_ else "\n  }\n")
    if not decl: src += "  out[0] = i; out[1] = j; out[2] = k;\n"
    src += "  out[7] = cnt; buf[219990] = top; buf[219991] = low; buf[219992] = sum; buf[219993] = mean;\n"
    if not tdecl: src += "  out[3] = t;\n"
    src += f"  out[4] = (long)((char*)a0 - (char*)buf); out[5] = (long)((char*)a1 - (char*)buf); out[6] = w ? (long)((char*)w - (char*)buf) : -1;\n  (void)w; (void)n0; (void)n1; (void)n2;\n}}\n"
    cells = 1
    for d in dims: cells *= d
    cast = {"dim": f"({ty} (*)" + "".join(f"[{d}]" for d in dims[1:]) + ")", "row": f"({ty} (*)" + "".join(f"[{d}]" for d in dims[1:]) + ")"}.get(style, f"({ty}*)")
    call = f"  fill_{ty}(({ty}*)buf, {na * (cells + 8)}); memset(out, 0, sizeof out);\n  f{k}({r.randint(2, 9)}, " + ", ".join(f"{cast}(({ty}*)buf + {x * (cells + 8)})" for x in range(na))
    call += f", {SZ[0]}, {SZ[1]}, {SZ[2]}, 2.3, 0.7f, out);\n  show({k}, sizeof({ty}) * {na * (cells + 8)}, {2 if ty == 'double' else 1 if ty == 'float' else 0});\n"
    return src, call

def triangle(r, k):
    """Loops whose bounds depend on the step or on each other, factorisation steps, sums over a third loop."""
    n = 41; ty = r.choice(["double", "double", "float", "int", "long"]); fp = ty in ("double", "float"); style = r.choice(["dim", "flat", "row"]); ct = r.choice(["int", "int", "long"])
    A = [f"a{x}" for x in range(3)]
    def el(a, i, j): return f"{a}[({i})*n + {j}]" if style == "flat" else f"{a}[{i}][{j}]"
    def lit(): return f"{r.uniform(-1, 1):.2f}{'f' if ty == 'float' else ''}" if fp else str(r.randint(1, 5))
    def rng(v, outs):                                    # a loop over v whose bounds may use the counters in outs
        o = r.choice(outs) if outs and r.random() < 0.75 else None
        lo, hi = r.choice([("0", "n"), (o, "n"), (f"{o} + 1", "n"), ("0", o), ("0", f"{o} + 1"), ("1", f"{o}")]) if o else r.choice([("0", "n"), ("0", "n"), ("1", "n - 1")])
        d = f"{ct} " if decl else ""
        if r.random() < 0.15: return f"for ({d}{v} = {hi} - 1; {v} >= {lo}; {v}--)"
        return f"for ({d}{v} = {lo}; {v} < {hi}; {v}++)"
    decl = r.random() < 0.6; kind = r.choice(["step", "step", "dense", "dense", "slice", "lu", "min", "holes", "holes", "holes", "wave", "wave", "wave"]); S = f"for (t = 0; t < {'n' if kind in ('step', 'lu', 'min') else '1'}; t++)"
    ix = lambda vs: r.choice(vs)
    if kind == "step":                                   # nests at every step t, over parts of the arrays that depend on it
        body = []
        for _ in range(r.randint(1, 3)):
            d = r.choice(A); src = lambda vs: el(r.choice(A), ix(vs), ix(vs))
            if r.random() < 0.2: body.append(f"{el(d, 't', r.choice(['t', '0']))} = {lit()} * {el(r.choice(A), 't', 't')};"); continue
            hi, hj = rng("i", ["t"]), rng("j", ["t", "i"])
            rhs = f"{lit()} * {el(d, 'i', 't') if r.random() < .6 else src(['i', 't'])}{' * ' if fp else ' + '}{el(d, 't', 'j') if r.random() < .6 else src(['t', 'j'])}"
            body.append(f"{hi} {hj} {el(d, 'i', 'j')} {r.choice(['=', '+=', '-='])} {rhs};" if r.random() < .75 else f"{hi} {{ {ty} s = {lit()}; {hj} s += {src(['i', 'j', 't'])} * {lit()}; {el(d, 'i', r.choice(['t', 't', '0']))} = s; }}")
        nest = " ".join(body)
    elif kind == "lu":
        c = r.choice([" + 1", " + 1", ""]); c2 = r.choice([" + 1", ""]) if c else c; d = f"{ct} " if decl else ""
        nest = f"for ({d}i = t + 1; i < n; i++) {el('a0', 'i', 't')} = {el('a0', 'i', 't')} {'/ (' + el('a0', 't', 't') + ' + 3)' if fp else '+ ' + el('a0', 't', 't')}; for ({d}i = t{c}; i < n; i++) for ({d}j = t{c2}; j < n; j++) {el('a0', 'i', 'j')} -= {'0.1f * ' if ty == 'float' else '0.1 * ' if fp else ''}{el('a0', 'i', 't')} * {el('a0', 't', 'j')};"
    elif kind == "min":                                  # shortest paths; negative numbers make it depend on the order
        x = f"{el('a0', 'i', 't')} + {el('a0', 't', 'j')}"; y = el('a0', 'i', 'j'); d = f"{ct} " if decl else ""
        nest = f"for ({d}i = 0; i < n; i++) for ({d}j = 0; j < n; j++) " + r.choice([f"{y} = {y} < {x} ? {y} : {x};", f"if ({x} < {y}) {y} = {x};"])
    elif kind == "holes":                                # stores under conditions around loops that run for some, all or no elements
        hi, hj = rng("i", []), r.choice([f"for ({f'{ct} ' if decl else ''}j = {lo}; j < n; j++)" for lo in ("0", "1")])
        def inner():
            lo, hi_ = r.choice([("i + 1", "j"), ("j", "i"), ("j + 2", "n"), ("i", "n - 20"), ("0", "i - j"), ("30", "j"), ("0", "n"), ("i + j", "n")]); d = f"{ct} " if decl else ""
            w = r.choice(["a1", "a1", "a2"]); x = el(w, "i", "j"); y = el("a0", *r.choice([("i", "k"), ("k", "j")]))
            return f"for ({d}k = {lo}; k < {hi_}; k++) {x} = {x} {'* 0.5' + ('f' if ty == 'float' else '') if fp else '* 3'} + {y};"
        def cond():
            w = r.choice(["a1", "a1", "a2"]); c = r.choice([f"{el('a0', 'i', 'j')} < {lit()}", f"{el(w, 'i', 'j')} > {el('a0', 'i', 'j')}", "(i + j) % 3 == 0", "j <= i + 1", "i == j", "j > 0"]); x = el(w, "i", "j"); v = r.choice([f"old + {lit()}", f"{el('a0', 'i', 'j')} * {lit()}"])
            return f"if ({c}) {x} = {v};" + (r.choice([f" else {el(r.choice(['a1', 'a2']), 'i', 'j')} = {lit()};", ""]))
        parts = [inner() if r.random() < 0.5 else cond() for _ in range(r.randint(1, 3))]; parts.insert(r.randint(0, len(parts)), cond()); parts.insert(r.randint(0, len(parts)), inner())
        # (all of both arrays is read for certain, so that all of it is copied and a lost store cannot hide behind a fallback)
        nest = f"{hi} {hj} {{ const {ty} old = {el('a1', 'i', 'j')} {'-' if fp else '^'} {el('a2', 'i', 'j')}; {' '.join(parts)} (void)old; }}"
    elif kind == "wave":                                 # elements that depend on neighbours stored a moment ago, in any direction; sweeps or one pass
        d = f"{ct} " if decl else ""; form = r.choice(["sweep", "sweep", "table", "line"]); nest = ""
        def go(v, lo, hi, down): return f"for ({d}{v} = {hi} - 1; {v} >= {lo}; {v}--)" if down else f"for ({d}{v} = {lo}; {v} < {hi}; {v}++)"
        if form == "table":                              # a triangle filled from the diagonal, with a loop over what lies between
            lo = r.choice(["i + 1", "i + 2", "i"]); x = el("a0", "i", "j"); up = r.random() < 0.85
            t = f"{el('a0', 'i', 'k')} {r.choice(['+', '-'])} {el('a0', r.choice(['k', 'k + 1']), 'j')}"
            inner = f"for ({d}k = i + 1; k < j; k++) " + r.choice([f"{x} = {x} > {t} ? {x} : {t};", f"if ({t} < {x}) {x} = {t};", f"{x} = {x} * {'0.25' + ('f' if ty == 'float' else '') if fp else '3'} + ({t});"])
            extra = r.choice(["", f"if (i + 1 < n && j > 0) {x} = {el('a0', 'i + 1', 'j - 1')} + {el('a1', 'i', 'j')};", f"if (j - 1 >= 0) {x} = {x} + {el('a0', 'i', 'j - 1')};", f"{x} = {lit()};"])
            nest = f"{go('i', 0, 'n', up)} {go('j', lo, 'n', False)} {{ {extra} {inner} }}"
        elif form == "line":
            o = lambda: r.randint(-3, 3); q = lambda k: f"a0[2][i{f' + {k}' if k >= 0 else f' - {-k}'}]" if style != "flat" else f"a0[2*n + i{f' + {k}' if k >= 0 else f' - {-k}'}]"
            nest = f"{go('i', 3, 'n - 3', r.random() < .4)} {q(0)} = {' + '.join(f'{lit()} * {q(o())}' for _ in range(r.randint(1, 3)))};"
        else:
            o = lambda m: (lambda k: f"{m} + {k}" if k >= 0 else f"{m} - {-k}")(r.choice([-2, -1, -1, 0, 0, 1, 1, 2])); two = r.random() < 0.3
            body = " ".join(f"{el(w, 'i', 'j')} = {' + '.join(f'{lit()} * {el(r.choice([w, w, other]), o(chr(105)), o(chr(106)))}' for _ in range(r.randint(1, 4)))};" for w, other in ([("a0", "a1"), ("a1", "a0")] if two else [("a0", "a1")]))
            if r.random() < 0.25: body = f"if ({el('a2', 'i', 'j')} > {lit()}) {{ {body} }}"
            nest = f"{go('i', 2, 'n - 2', r.random() < .4)} {go('j', r.choice([2, 2, 'i']) if r.random() < .8 else 3, 'n - 2', r.random() < .3)} {{ {body} }}"
            nest = nest.replace("= i; j < n - 2", "= i; j < n - 2")
        if form != "table": S = "for (t = 0; t < 9; t++)"
    elif kind == "dense":
        hi, hj, hk = rng("i", []), rng("j", ["i"]), rng("k", ["i", "j"])
        t = f"{el('a0', *r.choice([('i', 'k'), ('k', 'i')]))} * {el('a1', *r.choice([('j', 'k'), ('k', 'j')]))}"
        st = r.choice([f"{ty} s = 0; {hk} s += {t}; {el('a2', 'i', 'j')} {r.choice(['=', '+='])} s;", f"{hk} {el('a2', 'i', 'j')} -= {t};", f"{el('a2', 'i', 'j')} = {lit()}; {hk} {el('a2', 'i', 'j')} += {t}; {el('a2', 'j', 'i')} = {el('a2', 'i', 'j')};", f"{hk} {el('a2', 'i', 'j')} += {el('a0', 'k', 'i')} * {el('a2', 'k', 'j')};"])
        nest = f"{hi} {hj} {{ {st} }}"
    else:
        hi = rng("i", []); hj = rng("j", ["i"]); d = f"{ct} " if decl else ""
        nest = f"{hi} {{ {hj} {el('a2', 'i', 'j')} *= {lit()}; for ({d}k = 0; k < n; k++) {{ {ty} q = {lit()} * {el('a0', 'i', 'k')}; {hj} {el('a2', 'i', 'j')} += q * {el('a1', 'j', 'k')}; }} }}"
    if S.endswith(" 1; t++)"): S = ""
    par = lambda a: f"{ty} *{a}" if style == "flat" else f"{ty} (*{a})[{n}]" if style == "row" else f"{ty} {a}[{n}][{n}]"
    src = f"static void f{k}({ct} n, {', '.join(par(a) for a in A)}) {{ {ct} t = 0{'' if decl else ', i = 0, j = 0, k = 0'}; (void)t; {S} {{ {nest} }} {'' if decl else '(void)i; (void)j; (void)k; '}}}\n"
    member = r.random() < 0.35                           # the arrays, and often the bound, are members of a structure, written out in the loop
    if member:
        word = lambda t, k, v: re.sub(rf"\b{k}\b", v, t); own = r.random() < 0.3; op = "." if own else "->"; body = nest
        for a in A: body = word(body, a, f"st{op}{a}")
        head, far = S, r.random() < 0.6
        if far: body, head = word(body, "n", f"st{op}n"), word(head, "n", f"st{op}n")
        fields = [f"{ct} n;"] + [(par(a) if style == "flat" else f"{ty} (*{a})[{n}]") + ";" for a in A]; r.shuffle(fields)
        src = f"struct S{k} {{ char tag; {' '.join(fields)} }}; static void f{k}({f'struct S{k} st' if own else f'struct S{k} *st'}{'' if far else f', {ct} n'}) {{ {ct} t = 0{'' if decl else ', i = 0, j = 0, k = 0'}; (void)t; {head} {{ {body} }} {'' if decl else '(void)i; (void)j; (void)k; '}}}\n"
    cells = n * n; cast = f"({ty}*)" if style == "flat" else f"({ty} (*)[{n}])"
    call = f"  fill_{ty}(({ty}*)buf, {3 * cells});{f' for (int q = 0; q < {3 * cells}; q++) if ((({ty}*)buf)[q] < 0) (({ty}*)buf)[q] = -(({ty}*)buf)[q];' if kind == 'min' and r.random() < .6 else ''} memset(out, 0, sizeof out);\n  f{k}({n}, " + ", ".join(f"{cast}(({ty}*)buf + {x * cells})" for x in range(3))
    if member: call = call[:call.rindex(f"  f{k}(") if f"  f{k}(" in call else call.index(f"f{k}(")] + f"{{ struct S{k} s = {{0}}; s.n = {n}; " + " ".join(f"s.a{x} = {cast}(({ty}*)buf + {x * cells});" for x in range(3)) + f" f{k}({'s' if own else '&s'}{'' if far else f', {n}'}"
    call += f"){'; }' if member else ''};\n  show({k}, sizeof({ty}) * {3 * cells}, {2 if ty == 'double' else 1 if ty == 'float' else 0});\n"
    return src, call

def program(seed):
    r = random.Random(seed); fs, cs = [], []
    for k in range(12):
        f, c = (triangle if r.random() < 0.5 else loop)(r, k); fs.append(f); cs.append(c)
    fills = "".join(f"static void fill_{t}({t}* p, int n) {{ for (int q = 0; q < n; q++) p[q] = ({t})({e}); }}\n" for t, e in
                    [("double", "(rnd() - 500000) * 1e-6 * (rnd() % 50 ? 1 : 1e-306)"), ("float", "(rnd() - 500000) * 1e-6 * (rnd() % 50 ? 1 : 1e-38)"), ("int", "rnd() % 100 - 50"), ("unsigned", "rnd()"), ("long", "rnd() - 500000")])
    return ("#include <math.h>\n#include <stdio.h>\n#include <string.h>\nstatic double buf[220000]; static long out[8]; static unsigned sd = 7;\n"
            "static int rnd(void) { sd = sd * 1103515245u + 12345u; return (int)(sd >> 8) % 1000000; }\n" + fills +
            "static void show(int k, long n, int fp) { unsigned long h = 1469598103934665603ul; for (long q = 0; q < n; q++) { h ^= ((unsigned char*)buf)[q]; h *= 1099511628211ul; }\n"
            "  long bad = 0; if (fp == 2) for (long q = 0; q < n / 8; q++) bad += buf[q] != buf[q]; if (fp == 1) for (long q = 0; q < n / 4; q++) bad += ((float*)buf)[q] != ((float*)buf)[q];\n"
            "  printf(\"%d %016lx nan %ld\", k, h, bad); for (int q = 0; q < 8; q++) printf(\" %ld\", out[q]); printf(\" %.17g %.17g %.17g %.17g\\n\", buf[219990], buf[219991], buf[219992], buf[219993]); buf[219990] = buf[219991] = buf[219992] = buf[219993] = 0; }\n" + "".join(fs) + "int main(void) {\n" + "".join(cs) + "  return 0;\n}\n")

bad = ran = taken = nans = 0
with tempfile.TemporaryDirectory(prefix="gpucc-nest-") as W:
    for seed in range(FIRST, FIRST + COUNT):
        c = f"{W}/p{seed}.c"; open(c, "w").write(program(seed))
        subprocess.run(["gcc", "-O1", "-w", "-fwrapv", "-ffp-contract=off", c, "-o", W + "/ref", "-lm"], check=True)
        b = subprocess.run([GRUN, "120", G, "-fgpu-offload-report", c, "-o", W + "/gpu", "-lm"], capture_output=True, text=True)
        if b.returncode: print(f"FAIL seed {seed}: gpucc: {b.stderr[-300:]}"); bad += 1; continue
        taken += b.stderr.count("parallel over")
        want = subprocess.run([W + "/ref"], capture_output=True, text=True).stdout
        env = dict(os.environ, GPUCC_OFFLOAD_MIN="1", GPUCC_OFFLOAD_MIN_FIRST="1", GPUCC_OFFLOAD_VERBOSE="1")
        g = subprocess.run([GRUN, "120", W + "/gpu"], capture_output=True, text=True, env=env)
        off = subprocess.run([W + "/gpu"], capture_output=True, text=True, env=dict(os.environ, GPUCC_OFFLOAD="0"))
        ran += g.stderr.count("ran on the GPU")
        # Which NaN a loop leaves depends on the compiler: lines with NaNs are compared with gpucc's own loops only.
        W1, O1 = want.splitlines(), off.stdout.splitlines()
        if len(W1) == len(O1): want = "".join((o if " nan 0 " not in w else w) + "\n" for w, o in zip(W1, O1))
        nans += sum(" nan 0 " not in w for w in W1)
        for name, got in (("GPU", g), ("own loops", off)):
            if got.stdout != want:
                bad += 1; d = [x.split()[0] for x, y in zip(want.splitlines(), got.stdout.splitlines()) if x != y]
                print(f"FAIL seed {seed}, {name}: loops {' '.join(d) or '(output cut short)'} rc {got.returncode}")
                if os.environ.get("KEEP"): open(f"{os.environ['KEEP']}/p{seed}.c", "w").write(program(seed))
print(f"{'FAIL' if bad else 'ok'}: {COUNT} programs of 12 time loops, {taken} taken, {ran} ran on the GPU, {nans} with NaNs, {bad} differences")
sys.exit(bad != 0)
