#!/usr/bin/env python3
"""The same functions compiled by gpucc and by gcc: what differs, how often it runs, and the code side by side.

  funcdiff.py <program> [-f function] [-n functions] [-b blocks] [-l ours,gcc]     one program
  funcdiff.py all [-n 20] [-l ours,gcc]                                            the functions with the largest differences of all programs
  funcdiff.py measure <label> ...                                                  sample first (ONLY=program,... limits it)

Programs and builds are those of gapclass.py (`gapclass.py build <label> <compiler> [-- flags]`); default labels: new, gcc.

One function here is a group. The compilers inline differently, so a function that only one of the builds runs is added to the caller that both
have (through the calls that run most often); `+name` shows it. Names are compared without gcc's suffixes (.constprop, .isra, .part, .cold).
Instructions: samples of retired instructions, spread over basic blocks. Cycles: samples of cycles, which land a few instructions late, so they are given by function only.
Classes as in gapclass.py. Blocks are paired by what both compilers must keep: constants, offsets in structures, callees, the operations, and how often they run."""
import bisect, collections, json, os, re, subprocess, sys
import gapclass as G
W = G.W; CYC = 400003


def base(f): return re.sub(r"_(body|bmi2|default)$", "", re.sub(r"(\.(constprop|isra|part|cold|lto_priv)(\.\d+)?)+$", "", f))   # (the second: zstd's names for copies of one function)


def measure(n, l):
    """instruction and cycle samples of one build -> <program>.<label>.fd.json"""
    fs, wt = G.sample(n, l); exe = W + "/%s.%s" % (n, l); tool = W + "/esamp"
    if not os.path.exists(tool): G.sh(["gcc", "-O2", "-w", G.HERE + "/esamp.c", "-o", tool])
    os.environ["EV"] = "76"; f = exe + ".cy"; G.launch(n, l, [tool, str(CYC), f])
    off = 0x555555554000 if b"DYN" in subprocess.run(["readelf", "-h", exe], stdout=-1).stdout else 0
    st = [(q[0].a, k) for k, (_, q) in enumerate(fs) if q]; A = [a for a, _ in st]; end = max(q[-1].a for _, q in fs if q) + 8; cy = collections.Counter()
    for x in open(f):
        a = int(x, 16) - off; cy[st[bisect.bisect_right(A, a) - 1][1] if A[0] <= a < end else -1] += CYC / 1e6
    F = []
    for k, (name, q) in enumerate(fs):
        if name.startswith(("_start", "__do_global", "frame_dummy", "register_tm", "deregister_tm")): continue
        w = wt.get(k, [0.0] * len(q)); bl = []
        for b, e in G.blocks(q)[1]:
            if w[b]: bl.append((w[b], [(x.mn, ", ".join(x.ops), x.cls or "", x.sym or "") for x in q[b:e]]))
        calls = collections.Counter()
        for i, x in enumerate(q):
            if x.sym and (x.mn == "call" or x.mn[0] == "j") and "+" not in x.sym and "@" not in x.sym and x.sym != name: calls[x.sym] += w[i] + 1e-6   # (also where no sample fell)
        F.append(dict(name=name, cyc=cy[k], ins=sum(w), blocks=bl, calls=calls))
    json.dump(dict(f=F, lib=cy[-1], cyc=sum(cy.values()), ins=G.get(n, l)["total"]), open(exe + ".fd.json", "w"))


def load(n, l):
    p = W + "/%s.%s.fd.json" % (n, l)
    if not os.path.exists(p) or os.path.getmtime(p) < os.path.getmtime(W + "/%s.%s" % (n, l)): measure(n, l)
    return json.load(open(p))


def groups(X, Y):
    """[(name, [ours], [gcc's])]: functions both have; one without a counterpart goes to the caller that runs it most, and so on up"""
    res = {}; ran = [{base(f["name"]) for f in Z["f"] if f["ins"] or f["cyc"]} for Z in (X, Y)]; target = ran[0] & ran[1]
    for s, Z in enumerate((X, Y)):      # ours first: where they end is where gcc's may end too
        callers = collections.defaultdict(collections.Counter)
        for f in Z["f"]:
            for c, v in f["calls"].items():
                if base(c) != base(f["name"]): callers[base(c)][base(f["name"])] += v
        ok = target if s else target | ran[1]
        for f in Z["f"]:
            if not f["ins"] and not f["cyc"]: continue
            b = base(f["name"]); seen = set()
            while b not in ok and b not in seen and callers[b]: seen.add(b); b = max(callers[b].items(), key=lambda t: (t[1] > .01, t[0] in ok, t[1]))[0]
            if not s: target.add(b)
            res.setdefault(b, ([], []))[s].append(f)
    return [(b, x, y) for b, (x, y) in res.items()]


def classes(fs):
    c = collections.Counter()
    for f in fs:
        for w, q in f["blocks"]:
            for x in q: c[x[2]] += w
    return c


def rows(n, lx, ly):
    X, Y = load(n, lx), load(n, ly); R = []
    for b, x, y in groups(X, Y):
        s = lambda fs, k: sum(f[k] for f in fs)
        R.append(dict(prog=n, name=b, x=x, y=y, ix=s(x, "ins"), iy=s(y, "ins"), cx=s(x, "cyc"), cy=s(y, "cyc"), TI=Y["ins"], TC=Y["cyc"]))
    return X, Y, R


def extra(r):
    return " ".join("+" + f["name"] for f in sorted(r["x"], key=lambda f: -f["ins"]) if base(f["name"]) != r["name"] and f["ins"] > .02 * r["ix"])


def diffs(r, lim=.6):
    a, b = classes(r["x"]), classes(r["y"]); d = {k: 100 * (a[k] - b[k]) / r["TI"] for k in set(a) | set(b)}
    return ", ".join("%s %+.1f" % (k, v) for k, v in sorted(d.items(), key=lambda t: -abs(t[1])) if abs(v) >= lim)


def key(q):
    """what a block must do in any compiler's code"""
    c = collections.Counter()
    for mn, ops, cls, sym in q:
        if mn in ("call",): c["call " + sym.split("@")[0]] += 3
        elif sym and "+" not in sym and "rip" in ops: c["sym " + sym] += 3
        for v in re.findall(r"(?<![\w*])0x[0-9a-f]+", ops):
            if int(v, 16) > 1: c[v] += 2
        if cls not in ("frame", "move", "const", "nop", "branch"): c[re.sub(r"^v(?=\w)", "", re.sub(r"(x|sx|zx|sxd|abs|aps|apd|ups|upd)$", "", mn))] += 1
    return c


def pair(r, nb):
    bx = sorted(((w, q, f["name"]) for f in r["x"] for w, q in f["blocks"]), key=lambda t: -t[0] * len(t[1])); by = [(w, q, f["name"]) for f in r["y"] for w, q in f["blocks"]]
    by.sort(key=lambda t: -t[0] * len(t[1])); by = by[:60]; free = set(range(len(by))); out = []
    for w, q, f in bx[:nb]:
        k = key(q); best = None
        for j in free:
            v = key(by[j][1]); inter = sum((k & v).values()); s = 2 * inter / (sum(k.values()) + sum(v.values()) or 1); s *= 1 - .4 * abs(w - by[j][0]) / max(w, by[j][0])
            if best is None or s > best[0]: best = (s, j)
        if best and best[0] > .25: free.discard(best[1]); out.append(((w, q, f), by[best[1]], best[0]))
        else: out.append(((w, q, f), None, 0))
    return out, [by[j] for j in sorted(free) if by[j][0] * len(by[j][1]) > .03 * r["iy"]][:4]


def side(r, nb):
    P, rest = pair(r, nb)
    t = lambda x: "%-7s %-8s %s%s" % (x[2][:7], x[0], re.sub(r"(XMM|YMM|ZMM|[QD]|)WORD PTR |BYTE PTR ", "", x[1])[:34], " <%s>" % x[3][:16] if x[3] and ("call" in x[0] or "rip" in x[1]) else "")
    for (w, q, f), g, s in P:
        print("\n   %-62s | %s" % ("ours: %s, %.1f M times, %d instr." % (f[:30], w, len(q)), "gcc: %s, %.1f M times, %d instr." % (g[2][:30], g[0], len(g[1])) if g else "gcc: no block like it"))
        L = [t(x) for x in q]; M = [t(x) for x in g[1]] if g else []
        for i in range(min(max(len(L), len(M)), 70)): print("   %-62s | %s" % (L[i][:62] if i < len(L) else "", M[i][:62] if i < len(M) else ""))
    for w, q, f in rest: print("\n   only gcc: %s, %.1f M times\n" % (f, w) + "\n".join("   %-62s | %s" % ("", t(x)) for x in q[:40]))


def table(R):
    print("| program | function | instr. ours | gcc | cycles ours | gcc | gap, % of the program's cycles | extra instructions by class, % of the program's |\n|---|---|---:|---:|---:|---:|---:|---|")
    for r in R: print("| %s | `%s`%s | %.0f | %.0f | %.0f | %.0f | %+.1f | %s |" % (r["prog"], r["name"], (" " + extra(r)).rstrip(), r["ix"], r["iy"], r["cx"], r["cy"], 100 * (r["cx"] - r["cy"]) / r["TC"], diffs(r)))


def main():
    a = sys.argv[1:]; o = dict(n=8, b=3, l="new,gcc", f=None); p = []
    while a:
        x = a.pop(0)
        if x[:1] == "-" and x[1:] in o: o[x[1:]] = a.pop(0)
        else: p.append(x)
    lx, ly = o["l"].split(",")
    if p[0] == "measure":
        for n in G.ONLY:
            for l in p[1:]: measure(n, l); d = load(n, l); print("%-15s %-6s %8.0f M instr. %8.0f M cycles" % (n, l, d["ins"], d["cyc"]), flush=True)
    elif p[0] == "all":
        R = []; print("| program | instr. ours / gcc | cycles ours / gcc |\n|---|---:|---:|")
        for n in G.ONLY: X, Y, r = rows(n, lx, ly); R += r; print("| %s | %.2f | %.2f |" % (n, X["ins"] / Y["ins"], X["cyc"] / Y["cyc"]))
        print(); table(sorted(R, key=lambda r: -(r["ix"] - r["iy"]) / r["TI"])[:int(o["n"])])
    else:
        X, Y, R = rows(p[0], lx, ly); R.sort(key=lambda r: -abs(r["cx"] - r["cy"]))
        print("%s: %.0f M instructions, %.0f M cycles; gcc %.0f, %.0f. Outside the program: %.0f, gcc %.0f M cycles\n" % (p[0], X["ins"], X["cyc"], Y["ins"], Y["cyc"], X["lib"], Y["lib"]))
        if o["f"]: R = [r for r in R if r["name"] == o["f"]] or sys.exit("no such function")
        table(R[:int(o["n"])])
        for r in R[:1 if not o["f"] else 9]: print("\n`%s`" % r["name"]); side(r, int(o["b"]))


if __name__ == "__main__": main()
