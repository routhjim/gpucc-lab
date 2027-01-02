#!/usr/bin/env python3
"""What calls cost in executed instructions, side by side: entry and exit of functions, and values kept in the frame across a call.

  calls.py build <label> <compiler> [-- extra flags]     calls.py table <label> ...     calls.py funcs <label> <label> <program> [n]
ONLY=name,name limits the programs. Samples of retired instructions as in gapclass.py (same work directory). Columns, million instructions:
  entry   push, pop and frame moves of callee-saved registers, setting up and leaving the frame
  across  frame loads whose value was stored in front of a call (on some path), and stores whose value is read behind one
  frame   every other access to the frame
  calls   call and ret"""
import collections, glob, os, sys
import gapclass as G
T = G.B + "/llvm-test-suite/"; S = T + "SingleSource/Benchmarks/"; M = T + "MultiSource/Benchmarks/"
EXTRA = {"recursive": (S + "BenchmarkGame/recursive.c", []), "perm": (S + "Stanford/Perm.c", []), "towers": (S + "Stanford/Towers.c", []), "treesort": (S + "Stanford/Treesort.c", []),
         "quicksort": (S + "Stanford/Quicksort.c", []), "ackermann": (S + "Shootout/ackermann.c", ["11"]), "chomp": (S + "McGill/chomp.c", []), "queens": (S + "McGill/queens.c", []), "richards": (S + "Misc/richards_benchmark.c", []),
         "evalloop": (S + "Misc/evalloop.c", []), "health": (M + "Olden/health", ["9", "20", "1"]), "perimeter": (M + "Olden/perimeter", ["11"]), "voronoi": (M + "Olden/voronoi", ["100000", "20", "32", "7"]),
         "treeadd": (M + "Olden/treeadd", ["22"]), "fourinarow": (M + "FreeBench/fourinarow", [M + "FreeBench/fourinarow/test.in"])}
old = G.program
def program(n):
    if n not in EXTRA: return old(n)
    p, a = EXTRA[n]; d = not p.endswith(".c")
    return dict(src=sorted(glob.glob(p + "/*.c")) if d else [p], fl=["-fcommon"] + ([] if "evalloop" in p else ["-std=gnu89"]) + ["-I" + (p if d else os.path.dirname(p))] + (["-DTORONTO"] if "Olden" in p else []) + (["-DVERSION=\"1\"", "-DCOMPDATE=\"1\"", "-DCFLAGS=\"1\"", "-DHOSTNAME=\"1\""] if "FreeBench" in p else []), args=a)
G.program = program
for n in EXTRA: G.OARGS.setdefault(n, [])
G.ONLY = os.environ["ONLY"].split(",") if os.environ.get("ONLY") else ["sqlite", "lua"] + list(EXTRA)
CS = ("rbx", "r12", "r13", "r14", "r15", "rbp")


def split(q, w, tag=None):
    """tag: a list as long as q, receives calls, entry, across or frame for every such instruction"""
    at, bl, preds, succ = G.blocks(q); r = collections.Counter(); save = set(); written = set()
    for i, x in enumerate(q[:80]):                                   # where callee-saved registers go at the entry
        if x.mn == "mov" and x.store() and x.mem.stack and not x.mem.idx and x.ops[1] in CS and x.ops[1] not in written: save.add((x.mem.base, x.mem.disp))
        written |= set(x.wr)
    frame = lambda x: x.mem and x.mem.stack and not x.mn.startswith(("lea", "nop"))
    key = lambda x: (x.mem.base, x.mem.disp)
    def reach(fwd):                                                  # a pass over the blocks: slots that have (backward: will have) an access with a call in between
        st = [dict() for _ in bl]; res = {}; ch = True; n = 0
        while ch and n < 30:
            ch = False; n += 1
            for k in (range(len(bl)) if fwd else range(len(bl) - 1, -1, -1)):
                cur = {}
                for j in (preds[k] if fwd else succ[k]):
                    for a, v in st[j].items(): cur[a] = cur.get(a, 0) | v
                b, e = bl[k]
                for i in (range(b, e) if fwd else range(e - 1, b - 1, -1)):
                    x = q[i]
                    if x.mn == "call": cur = {a: 1 for a in cur}
                    elif frame(x):
                        res[i] = cur.get(key(x), 0)
                        if fwd or not x.store(): cur[key(x)] = 0 if fwd or not cur.get(key(x)) else 1
                        if not fwd and x.store(): cur.pop(key(x), None)
                if cur != st[k]: st[k] = cur; ch = True
        return res
    hot = any(frame(x) for x in q); f = reach(True) if hot and len(bl) < 3000 else {}; b = reach(False) if hot and len(bl) < 3000 else {}
    for i, x in enumerate(q):
        if not w[i]: continue
        t = None
        if x.mn in ("call", "ret"): t = "calls"
        elif x.mn in ("push", "pop", "leave") or x.ops[:1] == ["rsp"] or x.ops == ["rbp", "rsp"] or (frame(x) and key(x) in save and x.mn == "mov"): t = "entry"
        elif frame(x): t = "across" if (b.get(i) if x.store() else f.get(i)) else "frame"
        if t: r[t] += w[i]
        if t and tag: tag[i] = t
        r["all"] += w[i]
    return r


C = ["all", "entry", "across", "frame", "calls"]
def profile(n, l):
    fs, wt = G.sample(n, l); R = {}
    for k, w in wt.items(): R.setdefault(fs[k][0].split(".")[0], collections.Counter()).update(split(fs[k][1], w))
    return R


def main():
    a = sys.argv[1:]
    if a[0] == "build": return G.build(a[1], a[2], a[4:] if a[3:4] == ["--"] else [])
    if a[0] == "table":
        print("%-11s" % "" + "".join("| %-34s" % l for l in a[1:])); print("%-11s" % "" + ("| " + "".join("%6s " % c for c in C) + "%") * 0 + "".join("|" + "".join("%7s" % c for c in C) for _ in a[1:]))
        for n in G.ONLY:
            s = "%-11s" % n
            for l in a[1:]:
                t = sum(profile(n, l).values(), collections.Counter()); s += "|" + "".join("%7.0f" % t[c] for c in C)
            print(s, flush=True)
    if a[0] == "funcs":
        A, B = profile(a[3], a[1]), profile(a[3], a[2]); z = collections.Counter()
        for f in sorted(set(A) | set(B), key=lambda f: -(A.get(f, z)["all"] + B.get(f, z)["all"]))[:int((a[4:] or ["15"])[0])]:
            print("%-28s" % f[:28] + "|".join("".join("%7.0f" % R.get(f, z)[c] for c in C) for R in (A, B)))


if __name__ == "__main__": main()
