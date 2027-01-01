#!/usr/bin/env python3
"""The shape of functions, as numbers: what docs/gpu-offload.md, "Kinds and shapes" builds its rules on. A study tool: it takes its facts from
clang's syntax tree; the compiler would take the same facts from its own. No names and no text go into a feature.
    gpushape.features.functions(unit, names) -> {name: (features, source text)}"""
import json, os, re, subprocess
CLANG = os.environ["ROCM"] + "/lib/llvm/bin/clang"; ENV = {k: v for k, v in os.environ.items() if k != "LD_PRELOAD"}
LIBM = set("sqrt fabs exp log sin cos tan pow floor ceil atan atan2 fmod exp2 log2 log10 sqrtf fabsf expf logf sinf cosf powf acos asin sinh cosh tanh rint round trunc cbrt fmin fmax abs labs".split())
EXACT = {"sqrt", "fabs", "floor", "ceil", "sqrtf", "fabsf", "rint", "trunc", "abs", "labs"}      # same last bit on the GPU as in the C library
LOOPS = ("ForStmt", "WhileStmt", "DoStmt"); SKIP = ("ImplicitCastExpr", "ParenExpr", "CStyleCastExpr", "ConstantExpr")


def decls(u, name):
    r = subprocess.run([CLANG, "-fsyntax-only", "-w", "-Wno-everything", "-Xclang", "-ast-dump=json", "-Xclang", "-ast-dump-filter=" + name, u["src"]] + [f for f in u["flags"] if f != "-fpermissive"], cwd=u["cwd"], env=ENV, capture_output=True, text=True, errors="replace")
    t, i, out, d = r.stdout, 0, [], json.JSONDecoder()
    while True:
        i = t.find("{", i)
        if i < 0: return out
        try: x, i = d.raw_decode(t, i)
        except ValueError: return out
        out.append(x)


def kids(n): return [k for k in n.get("inner", []) if k]
def strip(n):
    while n and n.get("kind") in SKIP and kids(n): n = kids(n)[-1]
    return n or {}
def walk(n):
    yield n
    for k in kids(n): yield from walk(k)
def var(n):
    n = strip(n); return n["referencedDecl"]["id"] if n.get("kind") == "DeclRefExpr" and "referencedDecl" in n else None
def ty(n): t = n.get("type", {}); return t.get("desugaredQualType", t.get("qualType", ""))
def isfp(n): return bool(re.match(r"(const |volatile )*(float|double|long double)$", ty(n)))
def isptr(n): return "*" in ty(n) or "[" in ty(n)


class Fn:
    def __init__(self, tree, unit, db, level=0):
        self.t, self.unit, self.db, self.level = tree, unit, db, level
        self.params = {k["id"] for k in kids(tree) if k.get("kind") == "ParmVarDecl"}
        self.body = next((k for k in kids(tree) if k.get("kind") == "CompoundStmt"), {})
        self.local = {k["id"]: k for k in walk(self.body) if k.get("kind") == "VarDecl" and k.get("storageClass") != "static"}

    def callee(self, c):
        """What a call does: dict(pure, libm, unknown, loops, fn)"""
        f = strip(kids(c)[0]) if kids(c) else {}
        name = f.get("referencedDecl", {}).get("name", "") if f.get("kind") == "DeclRefExpr" and f.get("referencedDecl", {}).get("kind") == "FunctionDecl" else ""
        name = name.replace("__builtin_", "")
        if name in LIBM: return dict(pure=True, libm=name not in EXACT, unknown=False, fn=None)
        if not name: return dict(pure=False, libm=False, unknown=True, fn=None)
        if name == self.t.get("name"): return dict(pure=False, libm=False, unknown=False, fn=None, recursion=True)
        g = self.db(name) if self.level < 3 else None
        if not g: return dict(pure=False, libm=False, unknown=True, fn=None)
        g = Fn(g, self.unit, self.db, self.level + 1); e = g.effects()
        return dict(e, fn=g)

    def effects(self):
        """Of the whole function, its callees included: is anything written beyond its own variables?"""
        w = p = u = l = rec = False
        for n in walk(self.body):
            for target in self.targets(n):
                b = self.base(target)
                if b[0] is None or b[0] not in self.local or b[1]: w = True
                if b[0] not in self.local and b[0] not in self.params: p = True      # a global
            if n.get("kind") == "CallExpr":
                e = self.callee(n); w |= not e["pure"]; u |= e["unknown"]; l |= e["libm"]; rec |= e.get("recursion", False)
                if e.get("globals"): p = True
        return dict(pure=not w, libm=l, unknown=u, recursion=rec, globals=p)

    @staticmethod
    def targets(n):
        k = n.get("kind")
        if k in ("BinaryOperator", "CompoundAssignOperator") and n.get("opcode", "").endswith("=") and n["opcode"] not in ("==", "!=", "<=", ">="): return [kids(n)[0]]
        if k == "UnaryOperator" and n.get("opcode") in ("++", "--"): return [kids(n)[0]]
        return []

    def base(self, n):
        """(variable the access starts from, steps through memory, index expressions, member?)"""
        ix, deref, member = [], 0, False
        n = strip(n)
        while True:
            k = n.get("kind")
            if k == "ArraySubscriptExpr":
                a, b = kids(n)[:2]; ix.append(b); n = strip(a); deref += 1 if "[" not in ty(n) else 0; deref += 0
                if n.get("kind") == "DeclRefExpr" and "[" in ty(n): deref = max(deref, 1)
            elif k == "UnaryOperator" and n.get("opcode") == "*": deref += 1; n = strip(kids(n)[0])
            elif k == "MemberExpr": member = True; deref += 1 if n.get("isArrow") else 0; n = strip(kids(n)[0])
            elif k == "BinaryOperator" and n.get("opcode") in ("+", "-") and isptr(n): a, b = kids(n)[:2]; a, b = (a, b) if isptr(a) else (b, a); ix.append(b); n = strip(a)
            elif k == "UnaryOperator" and n.get("opcode") in ("++", "--", "&"): ix += [n] if n["opcode"] != "&" else []; n = strip(kids(n)[0])
            else: break
        return (n["referencedDecl"]["id"] if n.get("kind") == "DeclRefExpr" and "referencedDecl" in n else None, deref, ix, member)

    def features(self):
        """The best loop to spread over threads, and what surrounds it. Inner calls count with their bodies."""
        loops = []
        def visit(f, n, up, inrounds):
            if n.get("kind") in LOOPS:
                loops.append((f, n, up)); up = up + [(f, n)]
            for k in kids(n): visit(f, k, up, inrounds)
            if n.get("kind") == "CallExpr" and len(up) < 8:
                e = f.callee(n)
                if e.get("fn"): visit(e["fn"], e["fn"].body, up, inrounds)
        visit(self, self.body, [], 0)
        whole = self.mix([self.body])
        r = dict(loops=len(loops), depth=max([len(u) + 1 for _, _, u in loops] or [0]))
        best = None
        for f, n, up in loops:
            x = f.loop(n); x["rounds"] = len(up); x["inner"] = max([len(u) - len(up) for _, m, u in loops if any(y[1] is n for y in u)] or [0])
            score = (x["carried"] == 0, x["inner"], x["ops"])
            if best is None or score > best[0]: best = (score, x)
        if best: r.update(best[1])
        else: r.update({k: 0 for k in ("carried", "red_int", "red_fp", "written", "indirect_w", "indirect_r", "chase", "struct", "rank", "near", "trip_const", "exits", "escape", "rounds", "inner")}); r.update(whole)
        return r

    def mix(self, ns):
        c = dict(ops=0, fp=0, div=0, branches=0, mem=0, unknown=0, libm=0, impure=0, recursion=0)
        def go(f, n, w):
            k = n.get("kind"); op = n.get("opcode", "")
            if k in LOOPS: w = min(w * 10, 10000)
            if k in ("BinaryOperator", "CompoundAssignOperator") and op not in ("=", ","):
                if not isptr(n): c["ops"] += w; c["fp"] += w if isfp(n) or isfp(strip(kids(n)[0])) else 0
                if op[0] in "/%": c["div"] += w
            if k in ("IfStmt", "ConditionalOperator", "SwitchStmt"): c["branches"] += w
            if k == "ArraySubscriptExpr" or k == "UnaryOperator" and op == "*" or k == "MemberExpr" and n.get("isArrow"): c["mem"] += w
            for x in kids(n): go(f, x, w)
            if k == "CallExpr":
                e = f.callee(n); c["unknown"] += e["unknown"]; c["libm"] += e["libm"]; c["impure"] += not e["pure"]; c["recursion"] += e.get("recursion", False)
                if e.get("fn") and f.level < 3: go(e["fn"], e["fn"].body, w)
        for n in ns: go(self, n, 1)
        return c

    def loop(self, n):
        """The facts of one loop as a parallel loop: carried = things one iteration hands to the next."""
        body = kids(n); nodes = [x for k in body for x in walk(k)]
        declared = {x["id"] for x in nodes if x.get("kind") == "VarDecl"}
        sets, adds = {}, {}                          # scalars: every write; those that only accumulate
        for x in nodes:
            for t in self.targets(x):
                v = var(t)
                if v: sets.setdefault(v, []).append(x)
        inc = kids(n)[-2] if n["kind"] == "ForStmt" and len(kids(n)) >= 2 else {}
        steps = {var(t) for x in walk(inc) for t in self.targets(x)} - {None}
        if n["kind"] != "ForStmt" or not steps: steps = set()
        # moving with the counter: temporaries computed from it, and variables that only step
        moving = set(steps)
        for v, xs in sets.items():
            if all(x["kind"] == "UnaryOperator" or x.get("opcode") in ("+=", "-=") and not isfp(x) for x in xs) and v not in declared and (isptr(strip(kids(xs[0])[0]))): moving.add(v)
        for _ in range(3):
            for x in nodes:
                src = None
                if x.get("kind") == "VarDecl" and kids(x): v, src = x["id"], kids(x)[-1]
                elif x.get("kind") == "BinaryOperator" and x.get("opcode") == "=": v, src = var(kids(x)[0]), kids(x)[1]
                if src and v and any(var(y) in moving for y in walk(src) if y.get("kind") == "DeclRefExpr"): moving.add(v)
        r = dict(carried=0, red_int=0, red_fp=0, written=0, indirect_w=0, indirect_r=0, chase=0, struct=0, rank=0, near=0, trip_const=0, exits=0, escape=0)
        first = {}
        for x in nodes:                                # the first mention of a scalar in the body decides: set before used = private
            if x.get("kind") == "BinaryOperator" and x.get("opcode") == "=" and var(kids(x)[0]):
                for y in walk(kids(x)[1]):
                    if y.get("kind") == "DeclRefExpr": first.setdefault(var(y), "r")
                first.setdefault(var(kids(x)[0]), "w")
            elif x.get("kind") == "DeclRefExpr": first.setdefault(var(x), "r")
        for v, xs in sets.items():
            if v in declared or v in steps: continue
            uses = sum(1 for x in nodes if x.get("kind") == "DeclRefExpr" and var(x) == v)
            if any(x["kind"] == "UnaryOperator" or x.get("opcode") in ("+=", "-=", "|=", "^=", "&=", "*=") for x in xs) and uses == len(xs):
                if v in moving: continue
                r["red_fp" if isfp(strip(kids(xs[0])[0])) else "red_int"] += 1
            elif first.get(v) != "w":
                if any(y.get("kind") == "MemberExpr" and y.get("isArrow") or y.get("kind") == "UnaryOperator" and y.get("opcode") == "*" for x in xs for y in walk(x)) and isptr(strip(kids(xs[0])[0])): r["chase"] += 1
                r["carried"] += 1
        acc = {}                                       # memory: (base) -> list of (written, index expressions that move, text)
        wr = {id(strip(t)) for x in nodes for t in self.targets(x)}
        inner = {id(strip(kids(x)[0])) for x in nodes if x.get("kind") in ("ArraySubscriptExpr", "MemberExpr") and kids(x)}
        for x in nodes:
            if x.get("kind") not in ("ArraySubscriptExpr", "MemberExpr", "UnaryOperator") or x.get("kind") == "UnaryOperator" and x.get("opcode") != "*": continue
            if id(x) in inner and id(x) not in wr: continue
            b, deref, ix, mem = self.base(x)
            if b in declared and not isptr(self.local.get(b, {})) : continue
            mv = [i for i in ix if any(var(y) in moving for y in walk(i) if y.get("kind") == "DeclRefExpr")] + ([1] if b in moving else [])
            ind = any(y.get("kind") in ("ArraySubscriptExpr",) for i in ix for y in walk(i))
            if ind: r["indirect_w" if id(x) in wr else "indirect_r"] += 1
            r["struct"] |= int(mem); r["rank"] = max(r["rank"], len(ix))
            key = re.sub(r'"(id|begin|end|range|loc|offset|line|col|tokLen)": *("[^"]*"|\d+|\{[^{}]*\}),?', "", json.dumps([json.loads(json.dumps(i)) if i != 1 else 1 for i in mv]))
            acc.setdefault(b, []).append((id(x) in wr, bool(mv), ind, self.shape(ix)))
        for b, l in acc.items():
            if not any(w for w, *_ in l) or b in declared: continue
            r["written"] += 1
            if any(w and not m for w, m, *_ in l): r["carried"] += 1              # every iteration stores to the same place
            elif any(w and i for w, _, i, _ in l): r["carried"] += 1              # places nobody can tell apart
            elif len({s for *_, s in l}) > 1: r["near"] += 1                      # the same array at other places: neighbours
        m = self.mix(body); r.update(m)
        depth = [0]
        for x in nodes:
            if x.get("kind") in ("ReturnStmt", "GotoStmt"): r["exits"] += 1
        def brk(k, top=True):
            for y in kids(k):
                if y.get("kind") == "BreakStmt" : r["exits"] += 1
                elif y.get("kind") not in LOOPS + ("SwitchStmt",): brk(y)
        for k in body: brk(k)
        r["escape"] = int(n["kind"] != "ForStmt" or not steps)                     # the number of rounds is not known in front
        c = kids(n)[2] if n["kind"] == "ForStmt" and len(n.get("inner", [])) >= 4 and n["inner"][2] else {}
        r["trip_const"] = int(strip(kids(strip(n["inner"][2]))[1]).get("kind") == "IntegerLiteral") if n["kind"] == "ForStmt" and len(n["inner"]) > 2 and n["inner"][2] and len(kids(strip(n["inner"][2]))) > 1 else 0
        return r

    def shape(self, ix):
        def s(n):
            n = strip(n); k = n.get("kind", "")
            if k == "DeclRefExpr": return n.get("referencedDecl", {}).get("id", "?")
            return k + n.get("opcode", "") + str(n.get("value", "")) + "(" + ",".join(s(x) for x in kids(n)) + ")"
        return "|".join(s(i) for i in ix)


def functions(units, names):
    text = {}
    for u in units:
        try: text[u["src"]] = open(u["src"], errors="replace").read()
        except OSError: pass
    cache = {}
    def db(name, anywhere=False):
        if name in cache and not anywhere: return cache[name]
        cache[name] = None
        for u in units:
            t = text.get(u["src"], "")
            if not anywhere and not re.search(r"(?m)^[^\n;#]*\b%s\s*\([^;]*?\{" % re.escape(name), t): continue
            for d in decls(u, name):
                if d.get("kind") == "FunctionDecl" and d.get("name") == name and any(k.get("kind") == "CompoundStmt" for k in kids(d)):
                    cache[name] = d; where[name] = (u, d); return d
        return None
    where, out = {}, {}
    for n in names:
        d = db(n) or db(n, True)           # (old declarations, and files that are included)
        if not d: continue
        u = where[n][0]; f = Fn(d, u, db); a, b = d["range"]["begin"], d["range"]["end"]
        out[n] = (f.features(), open(a["file"] if "file" in a else u["src"], errors="replace").read()[a["offset"]:b["offset"] + 1] if "offset" in a and "offset" in b else "")
    return out
