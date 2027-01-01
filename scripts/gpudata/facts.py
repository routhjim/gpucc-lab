#!/usr/bin/env python3
"""What a compiler could check about the functions that somebody moved to a GPU, and what the present offload says about them.
    facts.py SOURCES CORPUS OUT.jsonl SURVEY [moved|stayed]       SURVEY: tests/hip/offload/survey_filter.cpp, built (the recogniser itself, with its reasons)
Only the training part. Every function is put back into its file's surroundings first: macros and scalar typedefs of its program, bodies of the
functions it calls. `needs` is the set of abilities without which its loop cannot be proved or moved; `worth` what is known about work against data."""
import collections, json, os, re, subprocess, sys
import extract as X
LOOP = X.LOOP; EXACT = set("sqrt sqrtf fabs fabsf abs labs floor ceil floorf ceilf trunc truncf rint rintf fmin fmax fminf fmaxf min max MIN MAX copysign fma fmaf isnan isinf __min __max".split())
LIBM = set("exp expf log logf log2 log10 sin cos tan sinf cosf tanf pow powf atan atan2 atanf atan2f asin acos acosf asinf sinh cosh tanh tanhf exp2 cbrt erf erfc erff hypot fmod fmodf expm1 log1p lgamma tgamma round roundf".split())
IO = re.compile(r"^(f?printf|puts|fputs|putchar|scanf|fscanf|f(open|close|read|write|gets|flush)|exit|abort|assert|cout|cerr|perror|gettimeofday|clock|time|omp_get_wtime|MPI_\w+|memcpy_s)$"); ALLOC = re.compile(r"(alloc|free|new|delete)$", re.I); MEM = {"memcpy", "memset", "memmove"}
T = lambda n: n.text.decode(errors="replace")


STD = "typedef unsigned long size_t; typedef long ssize_t; typedef long ptrdiff_t; typedef _Bool bool;\n" + "".join("typedef %s %sint%d_t; " % (s + {8: "char", 16: "short", 32: "int", 64: "long"}[w], "u" if s[0] == "u" else "", w) for w in (8, 16, 32, 64) for s in ("signed ", "unsigned ")).replace("signed int int32_t", "int int32_t").replace("signed long int64_t", "long int64_t").replace("unint", "unsigned int") + "\n"


class Program:
    """Functions, macros, typedefs and the calls inside loops, of all files a program has."""
    def __init__(self): self.fn, self.macro, self.types, self.looped, self.var = {}, {}, {}, set(), {}
    def add(self, path):
        raw = open(path, "rb").read()
        if len(raw) > 700000: return
        t = raw.decode(errors="replace")
        for m in re.finditer(r"^[ \t]*#[ \t]*define[ \t]+(\w+)(\([^)\n]*\))?[ \t]*((?:[^\n]*\\\r?\n)*[^\n]*)", t, re.M): self.macro.setdefault(m[1], "#define " + m[1] + (m[2] or "") + " " + re.sub(r"//[^\n]*", "", re.sub(r"\\\r?\n", " ", m[3])))
        for m in re.finditer(r"\btypedef\s+((?:unsigned |signed |const )*(?:float|double|int|long|short|char|bool|size_t)(?: int| long| double)?)\s*(\**)\s*(?:RESTRICT|restrict|__restrict)?\s*(\w+)\s*;|\busing\s+(\w+)\s*=\s*((?:unsigned )?(?:float|double|int|long|short|char))\s*;", t):
            if m[3]: self.types.setdefault(m[3], "typedef %s %s%s;" % (m[1], m[2], m[3]))
            else: self.types.setdefault(m[4], "typedef %s %s;" % (m[5], m[4]))
        for d in X.walk(X.P.parse(X.blank(raw, X.QUAL)).root_node, ("function_definition", "class_specifier", "struct_specifier", "template_declaration")):
            if d.type != "declaration" or "(" in T(d).split("=")[0] and "[" not in T(d): continue
            ty = d.child_by_field_name("type")
            if ty is None or len(T(ty)) > 60: continue
            for x in d.children:
                y = x.child_by_field_name("declarator") if x.type == "init_declarator" else x; m = y is not None and re.fullmatch(r"([*\s]*)(\w+)((?:\s*\[[^\]]*\])*)", T(y))
                if m and x != ty and x.is_named and x.type in ("init_declarator", "identifier", "pointer_declarator", "array_declarator"): self.var.setdefault(m[2], "%s %s%s%s%s;" % (T(ty), m[1], m[2], m[3], " = " + T(x.child_by_field_name("value")) if x.type == "init_declarator" and "const" in T(d) and not m[3] else ""))
        for f in X.functions(path):
            s = f["raw"][f["f"].start_byte:f["f"].end_byte]
            if not f["kernel"] and not f["device"]: self.fn.setdefault(f["name"], []).append((path, X.clean(s, [], 0)[0], [(h.start_byte - f["f"].start_byte, h.end_byte) for h in f["hit"]], s))
            st = [(f["body"], False)]
            while st:
                n, inl = st.pop()
                if n.type in LOOP: inl = True
                if inl and n.type == "call_expression": self.looped.add(f["b"][n.children[0].start_byte:n.children[0].end_byte].decode(errors="replace").split("<")[0])
                st += [(c, inl) for c in n.children]


def cpp(text):
    r = subprocess.run(["gcc", "-E", "-P", "-undef", "-nostdinc", "-w", "-x", "c", "-"], input=text.encode(), capture_output=True, timeout=20, env={k: v for k, v in os.environ.items() if k != "LD_PRELOAD"})
    return r.stdout.decode(errors="replace")


def restore(r, prog):
    """The function in preprocessed form with what it needs in front; the places of the moved loops as markers."""
    src = r["src"]; loops = r["loops"]; path = r["path"]; whole = None
    if re.match(r"\s*(for|while|do)\b", src):                                       # a phase: back into its function
        key = re.sub(r"\s+", "", src)
        for l in prog.fn.values():
            for p, s, _, _ in l:
                if p.endswith(path):
                    at = [m.start() for m in re.finditer(re.escape(src[:30]), s)]
                    for a in at:
                        if re.sub(r"\s+", "", s[a:])[:len(key)] == key: whole = s[:a] + "GDMARK_ " + s[a:]; break
                if whole: break
            if whole: break
    if whole is None:
        whole, off = src.encode(), 0
        for a, e, p in sorted(loops, reverse=True):
            if p or not r["ported"]: whole = whole[:a] + b"GDMARK_ " + whole[a:]
        whole = whole.decode(errors="replace")
    whole = re.sub(r"\btemplate\s*<[^<>{}]*>", "", whole); tnames = set(re.findall(r"\b(?:typename|class)\s+(\w+)", src)); whole = X.QUAL.sub(b" ", whole.encode()).decode(errors="replace")
    need, todo, helpers, outside = {}, [whole], [], set(); name = r["name"].split("::")[-1]; seen = {name}
    while todo:
        t = todo.pop()
        for w in dict.fromkeys(re.findall(r"[A-Za-z_]\w*", t)):
            if w in need or w in X.WORDS: continue
            if w in prog.macro and w != "GDMARK_": need[w] = prog.macro[w]; todo.append(prog.macro[w])
            elif w in prog.types: need[w] = prog.types[w]
            elif w in prog.var and not re.search(r"[\w*&]\s+[*&\s]*%s\s*[,;=)\[]" % w, whole): need[w] = prog.var[w]; todo.append(prog.var[w])
            elif w in prog.fn and w not in seen and re.search(r"\b%s\s*\(" % w, t) and len(helpers) < 12 and w not in EXACT:
                seen.add(w); same = [f for f in prog.fn[w] if f[0].endswith(path)]; f = (same or prog.fn[w])[0]
                if len(f[1]) < 20000: helpers.append((w, f[1], bool(same))); todo.append(f[1])
                if not same: outside.add(w)
    if r["program"].startswith("RAJAPerf"):
        ps = re.findall(r"\b((?:Real|Int|Index)_(?:ptr|type))\s+(\w+)\s*=", " ".join(v for k, v in prog.macro.items() if k.endswith("DATA_SETUP"))); need.update({k: prog.types[k] for k, _ in ps if k in prog.types}); need["Index_type"] = prog.types["Index_type"]
        whole = re.sub(r"\(void\)", "(" + ", ".join("%s %s" % x for x in ps + [("Index_type", "ibegin"), ("Index_type", "iend")]) + ")", whole, count=1)
    for t in tnames: need.setdefault(t, "typedef float %s;" % t)
    text = "\n".join(sorted(need.values(), key=lambda v: 0 if v.startswith("#") else 1 if v.startswith("typedef") else 2)) + "\n" + "\n".join(h[1] for h in reversed(helpers)) + "\n" + re.sub(r"(?m)^[ \t]*#[ \t]*(include|error|warning|line|pragma)[^\n]*", "", whole)
    known = set(re.findall(r"[A-Za-z_]\w*", " ".join(need))); caps = {w for w in re.findall(r"\b[A-Z][A-Z0-9_]{1,}\b(?!\s*\()", whole) if w not in known and w != "GDMARK_" and not re.search(r"[\w*&]\s+\**%s\s*[,;=)\[]" % w, whole)}
    return cpp("".join("#define %s 1024\n" % c for c in caps) + STD + re.sub(r"\bconstexpr\b", "const", re.sub(r"\bstd::|static_cast\s*<\s*(\w+)\s*>", lambda m: "(%s)" % m[1] if m[1] else "", text))), outside


class Loops:
    """The facts of the nest at a loop: for every level, can its iterations run at the same time, and what is needed to know that."""
    def __init__(self, fn, prog, outside):
        self.fn, self.prog, self.outside = fn, prog, outside; self.ty = {}
        for n in X.walk(fn):
            if n.type in ("declaration", "parameter_declaration"):
                t = n.child_by_field_name("type"); tt = T(t) if t else ""
                for d in X.walk(n):
                    if d.type == "identifier" and d.parent.type in ("init_declarator", "pointer_declarator", "array_declarator", "declaration", "parameter_declaration", "reference_declarator") and not (d.parent.type == "init_declarator" and d.parent.child_by_field_name("declarator") != d):
                        x, k = d.parent, 0
                        while x is not None and x != n: k += x.type in ("pointer_declarator", "array_declarator"); x = x.parent
                        self.ty.setdefault(T(d), (tt, k, n.type == "parameter_declaration", n.start_byte))

    def base(self, n):
        """(name of the array, subscripts, through a member?)"""
        ix, mem = [], False
        while True:
            if n.type == "subscript_expression":
                k = n.child_by_field_name("indices") or n.children[-1]; k = k.named_children[0] if k.type == "subscript_argument_list" and k.named_children else k; ix.append(k); n = n.child_by_field_name("argument") or n.children[0]
            elif n.type == "field_expression": mem = True; n = n.child_by_field_name("argument") or n.children[0]
            elif n.type == "parenthesized_expression": n = n.children[1]
            elif n.type == "pointer_expression": n = n.child_by_field_name("argument") or n.children[-1]; ix.append(n)
            elif n.type == "cast_expression": n = n.child_by_field_name("value") or n.children[-1]
            elif n.type == "binary_expression": n = n.children[0]
            else: break
        return (T(n) if n.type in ("identifier", "this") else None), ix, mem

    def header(self, l):
        """(counter, trip: const, run, or None) of a counted loop."""
        if l.type != "for_statement": return None, None
        i, c, u = (l.child_by_field_name(k) for k in ("initializer", "condition", "update")); v = None
        if u is None or c is None: return None, None
        m = re.match(r"^(?:\+\+|--)\s*(\w+)$|^(\w+)\s*(?:\+\+|--|\+=|-=)|^(\w+)\s*=\s*\3\s*[-+]", T(u).strip()); v = m and (m[1] or m[2] or m[3])
        if not v or not re.search(r"\b%s\b" % v, T(c)) or not re.search(r"[<>]|!=", T(c)): return None, None
        b = re.sub(r"\b%s\b" % v, "", T(c))
        return v, "const" if not re.search(r"[A-Za-z_]", b) else "array" if "[" in b else "run"

    def level(self, l):
        v, trip = self.header(l); need, r = set(), dict(trip=trip, red=None); body = l.child_by_field_name("body")
        if v is None: need.add("loop without a counter")
        nodes = list(X.walk(body)); own = {T(d) for n in nodes if n.type == "declaration" for d in X.walk(n) if d.type == "identifier" and d.parent.type in ("init_declarator", "pointer_declarator", "array_declarator", "declaration")}
        inner = {self.header(n)[0] for n in nodes if n.type in LOOP} - {None}
        move = {v} if v else set()                                                  # what moves with the counter
        for _ in range(3):
            for n in nodes:
                if n.type == "init_declarator": a, b = n.child_by_field_name("declarator"), n.child_by_field_name("value")
                elif n.type == "assignment_expression": a, b = n.child_by_field_name("left"), n.child_by_field_name("right")
                else: continue
                if a is not None and b is not None and re.fullmatch(r"[*\s]*(\w+)", T(a)) and move & set(re.findall(r"[A-Za-z_]\w*", T(b))): move.add(re.fullmatch(r"[*\s]*(\w+)", T(a))[1])
        first, writes, reads, adds = {}, [], [], collections.defaultdict(list)
        for n in nodes:
            if n.type == "assignment_expression" or n.type == "update_expression":
                a = n.child_by_field_name("left") or n.child_by_field_name("argument"); op = next((T(c) for c in n.children if not c.is_named), "=")
                if a is None: continue
                if a.type == "identifier":
                    x = T(a); b = n.child_by_field_name("right")
                    if x in own or x in inner or x == v: continue
                    acc = op in ("+=", "-=", "++", "--", "|=", "&=", "^=", "*=") or (b is not None and re.match(r"^%s\s*[+]|^f?(?:min|max|MIN|MAX)f?\s*\(.*\b%s\b" % (x, x), T(b), re.S))
                    g = n.parent
                    while g is not None and g.type in ("expression_statement", "compound_statement"): g = g.parent
                    if not acc and g is not None and g.type == "if_statement" and re.search(r"[<>]", T(g.children[1]) if len(g.children) > 1 else "") and re.search(r"\b%s\b" % x, T(g.children[1]) if len(g.children) > 1 else ""): acc = "minmax"
                    adds[x].append(acc)
                    if b is not None and not acc:
                        for w in re.findall(r"[A-Za-z_]\w*", T(b)): first.setdefault(w, "r")
                    first.setdefault(x, "r" if acc else "w")
                else: writes.append((a, op))
            elif n.type == "identifier" and n.parent.type not in ("init_declarator",) and not (n.parent.type == "assignment_expression" and n.parent.child_by_field_name("left") == n): first.setdefault(T(n), "r")
        for x, l_ in adds.items():
            uses = sum(1 for n in nodes if n.type == "identifier" and T(n) == x); t = self.ty.get(x, ("?", 0))
            if first.get(x) == "w": continue
            if t[1]: need.add("pointer that walks"); continue
            if all(l_) and (uses <= 2 * len(l_) or "minmax" in l_):
                fp = bool(re.search(r"float|double|real|Real|scalar|Scalar|^T$", t[0])) and "minmax" not in l_; r["red"] = "float" if fp or r["red"] == "float" else "int"; need.add("sum of floats in order" if fp else "sum of integers, minimum, maximum")
            else: need.add("value handed to the next iteration")
        ws = collections.defaultdict(list)
        wn = {(a.start_byte, a.end_byte) for a, _ in writes}
        for a, op in writes:
            b, ix, mem = self.base(a); ids = [set(re.findall(r"[A-Za-z_]\w*", T(i))) for i in ix]
            if mem: need.add("members of structures")
            if b in own and not (self.ty.get(b, ("", 0))[1] and ix and "*" in "") :
                if self.ty.get(b, ("", 0))[1] and ix and not re.search(r"\[", "") and b in move: pass
                else: continue
            if not ix and mem: need.add("value handed to the next iteration" if op == "=" else "sum of floats in order"); continue
            ind = any("[" in T(i) for i in ix) or any(w in move and w != v and w not in inner and self.loaded(nodes, w) for s in ids for w in s)
            if not any(s & move for s in ids) and b not in move:
                need.add(("sum of floats in order" if re.search(r"float|double|real|Real|^T$", self.ty.get(b, ("?",))[0]) else "sum of integers, minimum, maximum") if op in ("+=", "-=", "++") else "all iterations write one place")
            elif ind: need.add("adds at looked-up places" if op in ("+=", "-=", "++", "--", "|=") else "writes at looked-up places")
            ws[b].append(tuple(re.sub(r"\s+", "", T(i)) for i in ix))
        for n in nodes:
            if n.type not in ("subscript_expression", "pointer_expression") or n.parent.type == "subscript_expression" and n.parent.children[0] == n: continue
            if n.type == "pointer_expression" and T(n).startswith("&"): continue
            b, ix, mem = self.base(n)
            if (n.start_byte, n.end_byte) in wn and n.parent.type == "assignment_expression" and T(n.parent.children[1]) == "=": continue
            if b in own and not self.ty.get(b, ("", 0))[1]: continue
            reads.append((b, ix)); key = tuple(re.sub(r"\s+", "", T(i)) for i in ix)
            if mem: need.add("members of structures")
            if any("[" in T(i) for i in ix) or any(w in move and w != v and w not in inner and self.loaded(nodes, w) for i in ix for w in re.findall(r"[A-Za-z_]\w*", T(i))): r["ind"] = 1
            if b in ws and b not in own and key not in ws[b] and "writes at looked-up places" not in need: need.add("same array read at other places")
        for n in nodes:
            if n.type == "call_expression":
                f = T(n.children[0]); g = f.split("<")[0].split("::")[-1]
                if g in EXACT: continue
                if g in LIBM: need.add("last bit of the C library")
                elif n.children[0].type in ("field_expression", "parenthesized_expression", "subscript_expression") or "." in f or "->" in f: need.add("call of a method or through a pointer")
                elif IO.match(g): need.add("input, output, time or exit")
                elif ALLOC.search(g): need.add("allocates memory")
                elif g in MEM: need.add("memcpy or memset")
                elif g in self.prog.fn: need.add("effects of a function in another file" if g in self.outside else "effects of a function in the same file")
                elif re.match(r"^[A-Z]\w*$", f) or g in ("float", "double", "int"): pass
                else: need.add("call without a body to see")
            elif n.type in ("return_statement", "goto_statement"): need.add("leaves the loop early")
            elif n.type == "break_statement":
                p = n.parent
                while p.type not in LOOP + ("switch_statement",): p = p.parent
                if p == l: need.add("leaves the loop early")
            elif n.type in ("new_expression", "delete_expression"): need.add("allocates memory")
            elif n.type == "lambda_expression": need.add("call of a method or through a pointer")
        r.update(need=need, arrays=len({b for b, _ in reads} | set(ws)), written=len(ws), v=v, ops=self.ops(body), rank=max([len({w for i in ix for w in re.findall(r"[A-Za-z_]\w*", T(i))} & (inner | {v})) for _, ix in reads] + [len({w for i in k for w in re.findall(r"[A-Za-z_]\w*", i)} & (inner | {v})) for k_ in ws.values() for k in k_] + [0]))
        ds = self.deep(l); r["depth"] = len(ds); r["inner_const"] = sum(1 for t in ds[1:] if t == "const"); r["offsets"] = any(re.search(r"\b%s\s*[-+]\s*\d|[-+]\s*1\b" % (v or "@"), T(i)) for _, ix in reads for i in ix) and len(reads) > 2; r["near"] = "same array read at other places" in need
        r["alias"] = len({b for b in set(ws) | {b for b, _ in reads} if b and self.ty.get(b, ("", 0, 0))[1] and self.ty.get(b, ("", 0, 0))[2]}) > 1
        return r

    def loaded(self, nodes, w):
        for n in nodes:
            a = n.child_by_field_name("declarator") if n.type == "init_declarator" else n.child_by_field_name("left") if n.type == "assignment_expression" else None
            b = n.child_by_field_name("value") or n.child_by_field_name("right") if a is not None else None
            if b is not None and T(a).strip("* ") == w and "[" in T(b) and not self.ty.get(w, ("", 0))[1]: return True
        return False

    def ops(self, n): return sum(1 for x in X.walk(n) if x.type == "binary_expression" and x.children[1].type in "+-*/%^&|<<>>" and not any(p == "subscript_argument_list" for p in self.up(x, n)))
    def up(self, x, top):
        k = 0
        while x is not None and x != top and k < 6: yield x.type; x = x.parent; k += 1
    def deep(self, l):
        best = []
        for x in X.outer_loops(l.child_by_field_name("body")):
            d = self.deep(x)
            if len(d) > len(best): best = d
        return [self.header(l)[1]] + best


HARD = {"value handed to the next iteration", "all iterations write one place", "loop without a counter", "input, output, time or exit", "allocates memory", "leaves the loop early", "pointer that walks", "same array read at other places", "call without a body to see"}
def analyse(pp, prog, outside, name):
    text = pp.encode(); marks = [m.start() for m in re.finditer(rb"GDMARK_ ?", text)]; clean = re.sub(rb"GDMARK_ ?", b"", text); at = [m - 8 * k for k, m in enumerate(marks)]
    tree = X.P.parse(clean); fns = [f for f in X.walk(tree.root_node, ("function_definition",)) if f.type == "function_definition" and any(f.start_byte <= a < f.end_byte for a in at)]
    if not fns: return None, clean
    L = Loops(fns[-1], prog, outside); cand = []
    for x in X.walk(fns[-1]):
        if x.type not in LOOP: continue
        up, p = 0, x.parent
        while p is not None and p != fns[-1]: up += p.type in LOOP; p = p.parent
        if any(x.start_byte <= a < x.end_byte or abs(x.start_byte - a) < 3 for a in at) or any(any(y.type in LOOP and abs(y.start_byte - a) < 3 for a in at) for y in L_up(x, fns[-1])):
            r = L.level(x); r["rounds"] = up; r["line"] = x.start_byte; cand.append(r)
    if not cand: return None, clean
    best = min(cand, key=lambda r: (len(r["need"] & HARD), r["rounds"], len(r["need"]), -r["ops"])); best["need"] = sorted(best["need"]); tops = [r for r in cand if r["rounds"] == min(c["rounds"] for c in cand)]; x = next(y for y in X.walk(fns[-1]) if y.type in LOOP and y.start_byte == tops[0]["line"]); best["outer"] = (x.start_byte, x.end_byte); best["levels"] = len(cand); return best, clean
def L_up(x, top):
    while x is not None and x != top: yield x; x = x.parent


def kind(f):
    n = set(f["need"])
    if "adds at looked-up places" in n: return "histogram, adds at looked-up places"
    if "writes at looked-up places" in n: return "scatter"
    if not f["written"] and f["red"]: return "only a sum, minimum or maximum"
    if f["depth"] > f["rank"] and f["depth"] - f["inner_const"] > f["rank"] - 0 and f["rank"]: return "work grows faster than the data (products, all pairs, tables)"
    if f.get("ind"): return "sparse or gather"
    if f["offsets"]: return "stencil"
    if f["ops"] >= 40: return "heavy items"
    return "light map"


def main():
    S, corpus, out, survey = sys.argv[1:5]; which = 0 if "stayed" in sys.argv else 1; E = [json.loads(l) for l in open(corpus)]; E = [r for r in E if r["part"] == "train" and r["ported"] == which]
    if not which: E = [r for r in E if int(r["id"], 16) % 5 == 0]                    # a fifth of those that stayed
    fam = {l.split("\t")[1]: l.split("\t")[2] for l in open(S + "/commits.tsv")}; todo = collections.defaultdict(list); progs = {}
    for r in E: todo[r["program"]].append(r)
    repos = {r["repo"] for r in E}
    for repo in sorted(repos):
        root = S + "/" + repo.replace("/", "__")
        for d, ds, fs in os.walk(root):
            ds[:] = sorted(x for x in ds if x != ".git")
            for f in sorted(fs):
                if not f.endswith(X.EXT) or os.path.islink(d + "/" + f): continue
                rel = os.path.relpath(d + "/" + f, root); p = "RAJAPerf/" + f.split("-")[0].split(".")[0].lower() if repo.endswith("RAJAPerf") else X.group(repo, fam[repo], rel)[0]
                if p in todo:
                    try: progs.setdefault(p, Program()).add(d + "/" + f)
                    except RecursionError: pass
    o = open(out, "w"); lost = collections.Counter()
    for p, l in sorted(todo.items()):
        prog = progs.get(p) or Program()
        if p.startswith("RAJAPerf"):                                                # the suite's own names for its types and pointers
            prog.types.update({k: "typedef %s %s;" % (v, k) for k, v in dict(Real_type="double", Index_type="long", Int_type="int", Real_ptr="double*", Int_ptr="int*").items()})
        for r in l:
            try:
                pp, outside = restore(r, prog); f, clean = analyse(pp, prog, outside, r["name"])
            except (RecursionError, subprocess.TimeoutExpired, IndexError) as e: lost[type(e).__name__] += 1; continue
            if f is None: lost["no loop found again"] += 1; continue
            q = subprocess.run([survey], input=clean, capture_output=True, timeout=60, env={k: v for k, v in os.environ.items() if k != "LD_PRELOAD"}); rows = [x.split("\t") for x in q.stdout.decode(errors="replace").splitlines()]
            f["line_no"] = clean[:f["line"]].count(b"\n"); f["kind"] = kind(f); f["worth"] = "rounds here" if f["rounds"] else "rounds in the caller" if r["name"] in prog.looped else "one pass"; f["today"], f["today_why"] = today(clean, rows, f, q.returncode)
            outer = f.pop("outer"); w = clean[:outer[0]] + b"for (int gd_r = 0; gd_r < 100000; gd_r++) { " + clean[outer[0]:outer[1]] + b" }" + clean[outer[1]:]     # would the proof go through if the loop ran in rounds?
            q = subprocess.run([survey], input=w, capture_output=True, timeout=60, env={k: v for k, v in os.environ.items() if k != "LD_PRELOAD"}); g = dict(line=outer[0]); ok, why = today(w, [x.split("\t") for x in q.stdout.decode(errors="replace").splitlines()], g, q.returncode)
            why = re.sub(r".*steps: ", "", why or ""); why = why.split(" | ")[0]; f["proved"] = ok or why.startswith(("a single pass", "too little work")); f["proof_why"] = why; m_ = re.match(r"the type of `(\w+)`", why); f["untyped"] = next((l_.strip()[:90] for l_ in w.decode(errors="replace").splitlines() if re.search(r"[\w>*&]\s+[*&\s]*%s\s*[,;=)\[]" % m_[1], l_)), "not declared: " + m_[1]) if m_ else None
            o.write(json.dumps(dict(id=r["id"], repo=r["repo"], program=r["program"], family=r["family"], name=r["name"], how=r["how"], ported=r["ported"], facts=f)) + "\n")
    print(sum(1 for _ in open(out)), "functions;", dict(lost))


def today(clean, rows, f, rc):
    """What the present recogniser says: the loop itself or one that holds or is held by it."""
    if rc: return False, "the recogniser stopped"
    toks = [m.start() for m in re.finditer(rb"[A-Za-z_]\w*|\.?\d(?:[\w.]|[eEpP][-+])*|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'|<<=|>>=|\.\.\.|[-+*/%&|^=!<>]=|&&|\|\||<<|>>|\+\+|--|->|\S", clean)]
    why, taken = None, False
    for x in rows:
        a, b = int(x[3]), int(x[4])
        if a >= len(toks): continue
        s, e = toks[a], toks[min(b, len(toks) - 1)]
        if s <= f["line"] <= e or f["line"] <= s < f["line"] + 1:
            if x[5].startswith("taken"): taken = True
            if abs(s - f["line"]) < 2: why = x[5]
    return taken, why


if __name__ == "__main__": main()
