#!/usr/bin/env python3
"""The examples: functions of real programs, and whether somebody moved them to a GPU.
    extract.py SOURCES OUT       SOURCES as fetch.sh leaves it; OUT gets examples.jsonl, table.md, stats.json   (needs tree-sitter with C++)
Everything is only read and parsed. An example is one function (or, in a very long function or main, the outermost loop around the work):
  src      the CPU text, without comments and without OpenMP and OpenACC lines: nothing in it says what the label is
  ported   1: loops of it carry an offload directive in the source (how = directive), or a kernel of the same program has the same text inside
           (how = kernel; `kernel` holds it), or both versions of a suite's kernel (how = suite).  0: has loops and stayed on the CPU although other parts
           of the program moved.  -1: an ordinary program without any GPU version: nobody is known to have looked
  loops    the outermost loops of src: [first byte, last byte, ported]
  licence, free (1: permissive or public domain, 0: copyleft), origin, family (the unit of the split), part (train or test)
Files whose licence cannot be told are left out and counted."""
import collections, hashlib, json, os, re, sys
import tree_sitter, tree_sitter_cpp
P = tree_sitter.Parser(tree_sitter.Language(tree_sitter_cpp.language()))
HERE = os.path.dirname(os.path.abspath(__file__))
EXT = (".c", ".cc", ".cpp", ".cxx", ".C", ".h", ".hpp", ".hh", ".hxx", ".inl", ".inc", ".cu", ".cuh", ".hip", ".cl")
LOOP = ("for_statement", "while_statement", "do_statement", "for_range_loop")
OFF = re.compile(rb"#[ \t]*pragma[ \t]+(?:omp[ \t](?=(?:[^\n]*\\\r?\n)*[^\n]*\btarget\b)(?!(?:[^\n]*\\\r?\n)*[^\n]*\b(?:declare|end)[ \t]+target)(?!(?:[^\n]*\btarget[ \t]+(?:enter|exit|update|data)\b))|acc[ \t]+(?:parallel|kernels|serial)\b)(?:[^\n]*\\\r?\n)*[^\n]*")
DIRECTIVE = re.compile(rb"[ \t]*#[ \t]*pragma[ \t]+(?:omp|acc|ivdep|simd|vector|unroll|GCC|clang|loop)\b(?:[^\n]*\\\r?\n)*[^\n]*\n?")
QUAL = re.compile(rb"\b(__global__|__device__|__host__|__kernel|__forceinline__|__launch_bounds__\([^)]*\)|kernel(?=\s+void)|__global|__local|__constant|__private|__restrict__|__restrict|restrict)\b")
# what the compiler is tuned on stays out of the training part, also where other collections carry it
RODINIA = set("backprop bfs b+tree bplustree btree cfd dwt2d gaussian heartwall hotspot hotspot3d huffman hybridsort kmeans lavamd leukocyte lud mummergpu myocyte nn nw needle particlefilter particle-filter pathfinder srad streamcluster sc euler".split())
POLY = set("2mm 3mm adi atax bicg cholesky correlation covariance doitgen durbin fdtd fdtd2d fdtd-2d fdtd-apml floyd-warshall gemm gemver gesummv gramschmidt jacobi-1d jacobi-2d jacobi1d jacobi2d lu ludcmp mvt seidel symm syr2k syrk trisolv trmm heat3d heat-3d".split())


def licence(t):
    """(name, free) or None of a licence text or file head."""
    t = re.sub(r"[\s*/#;!]+", " ", t)
    if re.search(r"^.{0,300}Apache License,? *Version 2", t) and not re.search(r"GNU (?:LESSER |AFFERO )?GENERAL PUBLIC LICENSE Version", t): return ("Apache-2.0", 1)
    if re.search(r"GNU (?:AFFERO |LESSER |LIBRARY )?(?:GENERAL PUBLIC|GPL)|\bL?GPL(?:v[23]|-[23])|SPDX-License-Identifier: [AL]?GPL", t, re.I): return ("LGPL" if re.search(r"lesser|library general|LGPL", t, re.I) else "GPL", 0)
    for name, r in (("Apache-2.0", r"Apache License,? *(?:Version)? *2|Apache-2\.0|www\.apache\.org/licenses/LICENSE-2"), ("MIT", r"Permission is hereby granted, free of charge.*(?:without restriction|deal with)|SPDX-License-Identifier: MIT|\bMIT License\b"),
                    ("BSD", r"OPEN SOURCE LICENSE BSD-3|Redistribution and use in source and binary forms|SPDX-License-Identifier: BSD|BSD[- ][23][- ]Clause|(?:under|the) (?:the )?(?:modified )?BSD licen[sc]e"), ("BSL-1.0", r"Boost Software License"), ("public domain", r"public domain|CC0|unlicense|YOLO LICENSE"),
                    ("ISC", r"Permission to use, copy, modify, and/?(?: or)? distribute this software for any purpose with or without fee"), ("zlib", r"This software is provided 'as-is', without any express"), ("libpng", r"PNG Reference Library License")):
        if re.search(r, t, re.I): return (name, 1)
    return None


class Repo:
    def __init__(self, root, name):
        self.root, self.name, self.dirs = root, name, {}

    def of_dir(self, d):
        if d not in self.dirs:
            r = None
            for f in sorted(os.listdir(d)):
                if re.match(r"(licen[sc]e|copying|copyright)", f, re.I) and os.path.isfile(d + "/" + f):
                    r = licence(open(d + "/" + f, errors="replace").read(60000)) or r
                    if r and not r[1]: break
            self.dirs[d] = r or (self.of_dir(os.path.dirname(d)) if d != self.root else None)
        return self.dirs[d]


def text(n, b): return b[n.start_byte:n.end_byte]
def walk(n, stop=()):
    st = [n]
    while st:
        x = st.pop(); yield x
        if x is n or x.type not in stop: st += reversed(x.children)


def blank(b, regex):
    return regex.sub(lambda m: re.sub(rb"[^\n]", b" ", m.group(0)), b)


def clean(b, loops, base):
    """Text without comments, directives and empty lines; the loops' places in the new text."""
    drop = [(m.start(), m.end()) for m in re.finditer(rb'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|//[^\n]*|/\*.*?\*/', b, re.S) if b[m.start():m.start() + 1] == b"/"] + [(m.start(), m.end()) for m in DIRECTIVE.finditer(b)]
    keep = bytearray(b"\1" * len(b))
    for s, e in drop: keep[s:e] = b"\0" * (e - s)
    out, at, line = bytearray(), [0] * (len(b) + 1), 0
    for i, c in enumerate(b):
        at[i] = len(out)
        if not keep[i] or c == 13: continue
        if c == 10:
            while out and out[-1] in b" \t": out.pop()
            if not out or out[-1] == 10: continue
        out.append(c)
    at[len(b)] = len(out)
    for _ in range(3):                                                        # conditions around nothing, left by a directive
        for m in reversed(list(re.finditer(rb"(?m)^[ \t]*#[ \t]*if[^\n]*\n(?:[ \t]*#[ \t]*(?:else|elif)[^\n]*\n)*[ \t]*#[ \t]*endif[^\n]*\n", out))):
            n = m.end() - m.start(); del out[m.start():m.end()]; at = [x if x <= m.start() else max(m.start(), x - n) for x in at]
    return bytes(out).decode(errors="replace"), [[min(at[s - base], len(out)), min(at[e - base], len(out)), p] for s, e, p in loops]


def name_of(f, b):
    d = f.child_by_field_name("declarator")
    while d is not None and d.type != "function_declarator": d = d.child_by_field_name("declarator") or next((c for c in d.children if "declarator" in c.type), None)
    d = d and d.child_by_field_name("declarator")
    return text(d, b).decode(errors="replace").split("::")[-1].strip() if d is not None else ""


def outer_loops(n):
    for x in walk(n, LOOP):
        if x is not n and x.type in LOOP: yield x


def functions(path):
    raw = open(path, "rb").read()
    if len(raw) > 700000 or b"\0" in raw: return
    b = blank(raw, QUAL); tree = P.parse(b); cm = re.compile(rb"(?:\s|//[^\n]*\n|/\*.*?\*/|#[ \t]*pragma(?:[^\n]*\\\r?\n)*[^\n]*\n|#[ \t]*(?:if|ifdef|ifndef|else|elif|endif)[^\n]*\n)*", re.S)
    marks = [(m.start(), cm.match(b, m.end()).end()) for m in OFF.finditer(raw)]
    for f in walk(tree.root_node, ("function_definition",)):
        if f.type != "function_definition": continue
        body = f.child_by_field_name("body")
        if body is None or body.type != "compound_statement": continue
        q = raw[max(0, f.start_byte - 200):body.start_byte]; q = re.sub(rb"//[^\n]*|/\*.*?\*/", b"", q[max(q.rfind(b"}"), q.rfind(b";")) + 1:], flags=re.S)
        kernel = bool(re.search(rb"\b__global__\b|\b__kernel\b|\bkernel\s+void", q)); device = b"__device__" in q and b"__host__" not in q
        mine = [(s, e) for s, e in marks if f.start_byte <= s < f.end_byte]; hit = []
        if mine:
            starts = {e for _, e in mine}
            for x in walk(body):
                if x.start_byte in starts:
                    if x.type in LOOP: hit.append(x)
                    elif x.type == "compound_statement" and x is not body: hit += list(outer_loops(x))
        yield dict(name=name_of(f, b), raw=raw, b=b, f=f, body=body, kernel=kernel, device=device, hit=hit, marked=len(mine), err=f.has_error)


def units(fn):
    """The function, or in main and very long ones the outermost loops that hold the work."""
    f, raw, hit = fn["f"], fn["raw"], fn["hit"]; spans = [(h.start_byte, h.end_byte) for h in hit]
    inside = lambda n: [h for h in spans if n.start_byte <= h[0] and h[1] <= n.end_byte]
    def loops(n, top):
        return [(x.start_byte, x.end_byte, int(bool(inside(x)))) for x in ([n] if not top else outer_loops(n))]
    lines = raw[f.start_byte:f.end_byte].count(b"\n") + 1
    if fn["name"] != "main" and lines <= 200:
        l = loops(fn["body"], True)
        if l: yield f.start_byte, f.end_byte, l, bool(spans)
        return
    for x in outer_loops(fn["body"]):
        k = inside(x)
        if raw[x.start_byte:x.end_byte].count(b"\n") <= 200: yield x.start_byte, x.end_byte, loops(x, False), bool(k)
        else:
            for h in k: yield h[0], h[1], [(h[0], h[1], 1)], True


TOK = re.compile(r"[A-Za-z_]\w*|0[xX][0-9a-fA-F]+|\d[\w.]*|\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'|[-+*/%&|^<>=!]=|<<|>>|&&|\|\||->|\+\+|--|\S")
WORDS = set("for while do if else return break continue switch case default goto sizeof struct union enum static const int long short char float double unsigned signed void size_t bool".split())
def tokens(s): return TOK.findall(s)
def shingles(toks, n, names):
    t = toks if names else ["i" if re.match(r"[A-Za-z_]", x) and x not in WORDS else "0" if x[0].isdigit() else x for x in toks]
    return {hash(tuple(t[i:i + n])) for i in range(len(t) - n + 1)}
def plain(name): return re.sub(r"(?i)(^|_)(gpu|cuda|hip|cl|ocl|kernel|knl|dev|device|k|d|cpu|host|ref|reference|gold|serial|omp|seq|compute)(?=_|\d*$)|gpu|cuda|kernel|gold|cpu|host|device|serial|_", "", name).lower()


def group(repo, family, rel):
    """(program, family): the directory a program lives in, its GPU variants taken together."""
    p = rel.split("/")
    if family != "*": return family, family
    if repo.endswith("HeCBench"): x = re.sub(r"-(cuda|omp|hip|sycl|acc|usm|openmp).*$", "", p[1] if p[0] == "src" and len(p) > 2 else p[0])
    elif repo.endswith("altis"): x = next((q for q in p[:-1] if q not in ("src", "cuda", "sycl", "level0", "level1", "level2", "common", "data")), p[0])
    elif repo.endswith(("Parboil", "shoc")): x = next((q for q in p[:-1] if q.lower() not in ("src", "benchmarks", "opencl", "cuda", "level0", "level1", "level2", "datasets")), p[0])
    elif repo.endswith("cuda-samples"): x = p[2] if len(p) > 3 else p[0]
    elif repo.endswith("rocm-examples"): x = "/".join(p[1:3]) if len(p) > 3 else p[0]
    else: x = p[0]
    x = x.lower()
    return repo.split("/")[1] + "/" + x, x


def rajaperf(root, lic):
    """Every kernel of the suite: the sequential version with its macros put in, if there is a CUDA version beside it."""
    for d, _, fs in os.walk(root + "/src"):
        for f in sorted(fs):
            if not f.endswith("-Seq.cpp"): continue
            k = f[:-8]; cuda = os.path.exists("%s/%s-Cuda.cpp" % (d, k)) and "Base_CUDA" in open("%s/%s-Cuda.cpp" % (d, k)).read()
            t = open(d + "/" + f).read(); i = t.find("case Base_Seq"); j = t.find("break;", i)
            if i < 0 or not os.path.exists("%s/%s.hpp" % (d, k)): continue
            h = re.sub(r"//[^\n]*", "", open("%s/%s.hpp" % (d, k)).read()); macro = {m[1]: m[2].replace("\\\n", "\n") for m in re.finditer(r"#define[ \t]+(\w+)[ \t]*((?:[^\n]*\\\n)*[^\n]*)", h)}
            s = t[t.index(":", i) + 1:j]; s = s[s.find("{") + 1:] if s.lstrip().startswith("{") else s; s = re.sub(r"(start|stop)Timer\(\);", "", s)
            s = re.sub(r"RP_CALI_\w+\([^()]*\);|for \(RepIndex_type irep[^\n{]*\)(?=\s*\{)", "", s)
            for _ in range(3): s = re.sub(r"\b(%s)\b;?" % "|".join(sorted(map(re.escape, macro), key=len, reverse=True)), lambda m: macro[m[1]], s) if macro else s
            s = "void %s(void) {\n%s}\n" % (k.lower(), s[:s.rfind("}") + 1] if s.count("}") > s.count("{") else s + "\n")
            b = s.encode(); tree = P.parse(b); l = [(x.start_byte, x.end_byte, int(cuda)) for x in outer_loops(tree.root_node)]
            if l: src, l = clean(b, l, 0); fam = os.path.basename(d) + "/" + k.lower(); yield dict(name=k.lower(), src=src, loops=l, ported=int(cuda), how="suite" if cuda else "", path=os.path.relpath(d + "/" + f, root), program="RAJAPerf/" + k.lower(), family="polybench" if "olybench" in d else fam)


def main():
    S, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True); rows, count = [], collections.defaultdict(collections.Counter)
    progs = collections.defaultdict(lambda: dict(moved=False, kernels=[], names=set(), made=[]))
    for line in open(S + "/commits.tsv"):
        part, repo, family, commit = line.rstrip("\n").split("\t"); root = S + "/" + repo.replace("/", "__"); R = Repo(root, repo); c = count[repo]
        if repo.endswith("RAJAPerf"):
            for r in rajaperf(root, None): r.update(repo=repo, commit=commit[:12], licence="BSD", free=1, kind0="port"); rows.append(r); c["functions"] += 1
            continue
        for d, ds, fs in os.walk(root):
            ds[:] = sorted(x for x in ds if x not in (".git", "third_party", "third-party", "thirdparty", "extern", "external", "deps", "googletest"))
            for f in sorted(fs):
                p = d + "/" + f
                if not f.endswith(EXT) or os.path.islink(p): continue
                rel = os.path.relpath(p, root); head = open(p, "rb").read(6000).decode(errors="replace"); c["files"] += 1
                lic = licence(head) or R.of_dir(d)
                if re.search(r"NVIDIA (?:CORPORATION|Corporation)[^\n]*\n[^\n]*(?:retain all intellectual property|proprietary)|strictly prohibited", head): lic = None
                if not lic: c["no licence"] += 1; continue
                prog, fam = group(repo, family, rel); G = progs[prog, fam]
                for fn in functions(p):
                    whole = fn["raw"][fn["f"].start_byte:fn["f"].end_byte]; G["moved"] |= bool(fn["hit"])
                    if fn["kernel"]:
                        k, _ = clean(whole, [], 0); t = tokens(k[k.find("{"):]); c["kernels"] += 1; G["names"].add(plain(fn["name"]))
                        if len(t) >= 25: G["kernels"].append((fn["name"], k, shingles(t, 3, True), rel, repo))
                        continue
                    if re.search(r"(?i)gpu|cuda|device|hip|sycl|opencl", fn["name"]) or b"<<<" in whole: G["names"].add(plain(fn["name"]))
                    if fn["device"] or not fn["name"] or fn["name"].startswith("~"): continue
                    if re.search(rb"<<<|cudaMalloc|hipMalloc|clEnqueue|clCreate|clSetKernelArg|q\.submit|\bcuda[A-Z]\w+\(|\bhip[A-Z]\w+\(", whole): c["host side of a kernel"] += 1; continue
                    if re.search(rb"\bget_(?:global|local|group)_id\b|\bnd_item\b|\bsycl::|\b(?:thread|block)Idx\b|\b__shared__\b|\bKokkos::|\bRAJA::|\bparallel_for\b", whole): c["code for a GPU without a mark"] += 1; G["names"].add(plain(fn["name"])); continue
                    for a, e, loops, ported in units(fn):
                        src, loops = clean(fn["raw"][a:e], loops, a); nt = len(tokens(src))
                        if nt < 30 or nt > 6000: c["too small or large"] += 1; continue
                        if fn["marked"] and not ported: c["directive without a loop found"] += 1; continue
                        r = dict(repo=repo, commit=commit[:12], path=rel, name=fn["name"], program=prog, family=fam, licence=lic[0], free=lic[1], kind0=part, src=src, loops=loops, ported=int(ported), how="directive" if ported else "")
                        if part == "race": r["race"] = int(bool(re.search(r"-yes\.", f)))
                        G["made"].append(r)
    for G in progs.values():
        cpu, index, made = [], collections.defaultdict(list), G["made"]
        for j, r in enumerate(made):
            rs = shingles(tokens(r["src"]), 3, True); cpu.append((r, rs))
            for s in rs: index[s].append(j)
        for kn, k, ks, krel, krepo in G["kernels"]:                           # the CPU function that holds most of the kernel's text
            best, score, hits = None, 0, collections.Counter(j for s in ks for j in index.get(s, ()))
            for j, n in hits.items():
                s = n / len(ks) + (0.25 if plain(kn) and plain(kn) == plain(made[j]["name"]) else 0)
                if s > score: best, score = made[j], s
            c = count[krepo]
            if best is not None and score >= 0.45:
                if not best["ported"]: best.update(ported=1, how="kernel", score=round(score, 2)); best["loops"] = [[a, e, 1 if len(best["loops"]) == 1 else 2] for a, e, _ in best["loops"]]
                if k not in best.setdefault("kernels", []): best["kernels"].append(k); best.setdefault("kernel_paths", []).append(krel)
            else: c["kernels without a CPU version"] += 1
        G["names"].discard("")
        for r in made:
            c = count[r["repo"]]
            if not r["ported"]:
                if not (G["moved"] or G["kernels"]): r["ported"] = -1
                elif plain(r["name"]) in G["names"]: c["name of a kernel, other text"] += 1; continue
            rows.append(r); c["functions"] += 1
    for r in rows:                                                            # which part
        x = r["family"].split("/")[-1].lower()
        if r["kind0"] == "test" or x in RODINIA or x in POLY or r["family"] == "polybench": r["part"] = "test"; r["family"] = "polybench" if x in POLY else "rodinia" if x in RODINIA else r["family"]
        else: r["part"] = "train"
    # duplicates: the same text but for names and numbers (80% of the pieces of 5 tokens in common), found by 24 x 4 min-hashes
    import random
    rnd = random.Random(1); M = (1 << 61) - 1; H = [(rnd.randrange(1, M), rnd.randrange(M)) for _ in range(96)]
    parent = list(range(len(rows)))
    def find(i):
        while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
        return i
    import numpy as np
    A = np.array([h[0] >> 30 | 1 for h in H], dtype=np.uint64); B = np.array([h[1] for h in H], dtype=np.uint64); sh, bucket = [], collections.defaultdict(list)
    for i, r in enumerate(rows):
        s = shingles(tokens(r["src"]), 5, False); sh.append(s); v = np.array([x & (1 << 62) - 1 for x in s] or [0], dtype=np.uint64)
        m = ((v[:, None] * A + B) >> np.uint64(7)).min(axis=0)
        for k in range(24): bucket[k, tuple(m[4 * k:4 * k + 4])].append(i)
    for l in bucket.values():
        for i in l[1:]:
            a, b = find(l[0]), find(i)
            if a != b and len(sh[l[0]] & sh[i]) >= 0.8 * len(sh[l[0]] | sh[i]): parent[max(a, b)] = min(a, b)
    G = collections.defaultdict(list)
    for i in range(len(rows)): G[find(i)].append(i)
    final = []
    for g in G.values():
        rs = [rows[i] for i in g]; best = max(rs, key=lambda r: (r["ported"], r["free"], r["part"] == "test", len(r.get("kernels", []))))
        if any(r["part"] == "test" for r in rs) and best["part"] != "test": best = dict(max((r for r in rs if r["part"] == "test"), key=lambda r: r["free"]), ported=best["ported"], how=best["how"])
        best["copies"] = len(rs); best["also"] = sorted({r["program"] for r in rs} - {best["program"]})[:9]; final.append(best)
        if len({r["ported"] for r in rs if r["ported"] >= 0}) > 1: count["(all)"]["copies with both labels"] += 1
    with open(out + "/examples.jsonl", "w") as o:
        for i, r in enumerate(final):
            r.pop("kind0"); r["id"] = hashlib.sha1((r["repo"] + r["path"] + r["name"] + r["src"]).encode()).hexdigest()[:12]; r["tokens"] = len(tokens(r["src"])); o.write(json.dumps(r) + "\n")
    before = collections.Counter((r["repo"], r["ported"]) for r in rows); after = collections.Counter((r["repo"], r["ported"]) for r in final)
    lic = collections.defaultdict(collections.Counter)
    for r in rows: lic[r["repo"]][r["licence"]] += 1
    with open(out + "/table.md", "w") as o:
        o.write("| source | licences of the files used | kernels | pairs | stayed on the CPU | pairs without duplicates | files without a licence |\n|---|---|---:|---:|---:|---:|---:|\n")
        for line in open(S + "/commits.tsv"):
            repo = line.split("\t")[1]; c = count[repo]
            o.write("| %s | %s | %d | %d | %d | %d | %d |\n" % (repo, ", ".join("%s %d" % x for x in lic[repo].most_common(3)), c["kernels"], before[repo, 1], before[repo, 0] + before[repo, -1], after[repo, 1], c["no licence"]))
    json.dump({k: dict(v) for k, v in count.items()}, open(out + "/stats.json", "w"), indent=1)
    print(len(rows), "functions,", len(final), "without duplicates")
    for key in (("part", "ported"), ("free", "ported"), ("how",), ("licence", "ported")): print(key, sorted(collections.Counter(tuple(r[k] for k in key) for r in final).items(), key=str))


if __name__ == "__main__": main()
