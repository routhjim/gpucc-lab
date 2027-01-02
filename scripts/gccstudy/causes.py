#!/usr/bin/env python3
"""The extra instructions of gpucc's code by cause, over the whole set of programs.

  causes.py run GPUCC DIR [-j N] [program ...]    build each program with gcc -O3 and gpucc, sample both once (opsamp.c), write DIR/<program>.json
  causes.py table DIR                             cause, mean extra % per program, where it is the largest cause
  causes.py prog DIR program ...                  one line of causes per program and its functions with the largest difference
  causes.py list DIR program gcc|gpucc function [least share in %]      hot blocks with the class of each instruction
  causes.py detail DIR [n]                        finer reasons (why a move, which arithmetic, what is repeated), programs without vectors
  causes.py hot DIR cause [n]                     the functions with most of one cause, weighted as in the table

Every program weighs the same: its figures are % of the instructions gcc's build executes. An operation sampled precisely gives the block it ran in;
the samples of a block are divided by its operations, and the whole is scaled to the exact instruction count. Classes: gapclass.py and calls.py.
Environment: CAUSES_SET (programs.json), CAUSES_LLMRW (scripts/llmrw to use), CAUSES_NAMES (a .jsonl with the names), LLMRW_TMP as for llmrw."""
import bisect, collections, glob, json, os, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.environ.setdefault("GAPCLASS_WORK", tempfile.gettempdir()); os.environ.setdefault("ONLY", "none")
import gapclass as G, calls as C
CL = ["across", "frame load", "frame store", "entry", "call", "jcc", "jmp", "compare", "cmov set", "move", "extend", "address", "constant", "repeat", "in loop", "load", "store", "arith", "fp", "vector", "nop", "library"]
NAME = {"call": "call", "branch": "jcc", "cond": "compare", "addr": "address", "lea": "address", "const": "constant", "invar": "in loop", "simd": "vector"}


def cls(q, w):
    """one class per instruction"""
    G.classify(q); tag = [None] * len(q); C.split(q, w, tag); r = []
    for x, t in zip(q, tag):
        c = x.cls
        if t == "calls": c = "call"
        elif t == "entry": c = "entry"
        elif x.mem and x.mem.stack and not x.mn.startswith(("lea", "nop")):
            if x.mn.startswith("mov"): c = "across" if t == "across" else "frame store" if x.store() else "frame load"
            else: x.mem.stack = False; c = G.plain(x); x.mem.stack = True; c = NAME.get(c, c)         # an operand taken from the frame costs no instruction
        elif x.mn == "jmp": c = "jmp"
        if c in ("cond", "compare"): c = "compare" if x.mn.startswith(("cmp", "test", "bt", "ucomi", "comi", "vucomi", "vcomi")) else "cmov set"
        r.append(NAME.get(c, c))
    return r


def ops(q, b, e):
    """operations of a block: a compare and the jump behind it are one, divisions and calls through memory two"""
    n = 0
    for i in range(b, e):
        x = q[i]
        if x.mn[0] == "j" and x.mn != "jmp" and i > b and q[i - 1].mn in ("cmp", "test", "sub", "add", "and", "or", "xor", "inc", "dec"): continue
        n += 2 if x.mn in ("div", "idiv", "call", "mul", "xchg") else 1
    return n


def weigh(exe, ips, total):
    fs = G.disasm(exe); A = []; where = []; hits = collections.Counter(); lib = 0; wt = {}
    for k, (_, q) in enumerate(fs): A += [x.a for x in q]; where += [(k, i) for i in range(len(q))]
    for a in ips:
        if A[0] <= a < A[-1] + 8: hits[where[bisect.bisect_right(A, a) - 1]] += 1
        else: lib += 1
    for k in {k for k, _ in hits}:
        q = fs[k][1]; w = wt[k] = [0.0] * len(q)
        for b, e in G.blocks(q)[1]:
            t = sum(hits[k, i] for i in range(b, e))
            if t: w[b:e] = [t / ops(q, b, e)] * (e - b)
    s = sum(map(sum, wt.values())) + lib; f = total / s if s else 0
    for w in wt.values(): w[:] = [v * f for v in w]
    return fs, wt, lib * f, s / max(len(ips), 1)


def child(name, g, d):
    sys.path.insert(0, os.environ["CAUSES_LLMRW"])
    import llmrw as L, branchy as B
    B.L = L; L.GPUCC = g; p = list(B.load_programs(os.environ["CAUSES_SET"], [name]))[0]; r = dict(name=name); tool = os.environ["OPSAMP"]
    for k in ("gcc3", "gpucc"):
        e = p.build_all(k) or p.link(k, p.scratch("h." + k), extra=["-no-pie"])
        if e and k == "gcc3" and "gnu89" in " ".join(p.gcc_flags):
            p.gcc_flags = [f.replace("gnu89", "gnu17") for f in p.gcc_flags]; e = p.build_all(k) or p.link(k, p.scratch("h." + k), extra=["-no-pie"])
        if e: return dict(r, fail=k + ": " + e[:200])
    B.ev_bin = lambda: tool
    for k in ("gcc3", "gpucc"):
        l = "gcc" if k == "gcc3" else k; exe = d + "/" + name + "." + l; n0 = d + "/" + name + "." + l + ".ip"; steps = []; per = 65536
        while 1:
            for f in steps: os.unlink(f)
            steps = []; head = lambda i: (steps.append(n0 + str(i)), [str(per), n0 + str(i)])[1]
            o = B.run_ev(p, p.scratch("h." + k), head, "hc"); total = sum(int(x) for x in o); got = sum(1 for f in steps for _ in open(f))
            if got >= 8000 or per <= 4096: break          # short program: again, closer together
            per = max(4096, int(per * got / 16000) & ~15)
        ips = [int(x, 16) for f in steps for x in open(f)]; [os.unlink(f) for f in steps]; open(n0, "w").write("\n".join("%x" % x for x in ips)); subprocess.run(["cp", p.scratch("h." + k), exe])
        fs, wt, lib, q = weigh(exe, ips, total); F = {}
        for j, w in wt.items():
            c = F.setdefault(fs[j][0].split(".")[0], collections.Counter())
            for t, v in zip(cls(fs[j][1], w), w): c[t] += v
        r[l] = dict(total=total, samples=len(ips), scale=q, lib=lib, f=F)
    return r


def load(d): return [r for r in (json.load(open(f)) for f in sorted(glob.glob(d + "/*.json"))) if "gcc" in r and "gpucc" in r]
def tot(s):
    c = sum((collections.Counter(f) for f in s["f"].values()), collections.Counter()); c["library"] = s["lib"]; return c
def extra(r):
    a, b = tot(r["gcc"]), tot(r["gpucc"]); n = r["gcc"]["total"]; return {c: 100 * (b[c] - a[c]) / n for c in CL}
def vectorised(r): return any(tot(r[l])["vector"] > 0.05 * r[l]["total"] for l in ("gcc", "gpucc"))


def table(d):
    R = load(d); short = lambda n: n.replace("SingleSource_", "").split("/")[-1][-24:]
    for t, S in (("all programs", R), ("without vectorised programs", [r for r in R if not vectorised(r)])):
        E = {r["name"]: extra(r) for r in S}; top = collections.Counter(max(e, key=e.get) for e in E.values() if sum(e.values()) > 3)
        print("%s: %d, mean extra %.1f%%, more than 10%%: %d" % (t, len(S), sum(sum(e.values()) for e in E.values()) / len(S), sum(sum(e.values()) > 10 for e in E.values())))
        m = {c: sum(e[c] for e in E.values()) / len(S) for c in CL}; cap = {c: sum(max(-30, min(30, e[c])) for e in E.values()) / len(S) for c in CL}
        med = {c: sorted(e[c] for e in E.values())[len(S) // 2] for c in CL}; share = {c: [sum(tot(r[l])[c] / r["gcc"]["total"] for r in S) * 100 / len(S) for l in ("gcc", "gpucc")] for c in CL}
        print("%-12s %7s %7s %7s %7s | %6s %6s  %s" % ("cause", "mean", "cut30", "median", "largest", "gcc", "gpucc", "examples"))
        for c in sorted(CL, key=lambda c: -m[c]):
            print("%-12s %+7.2f %+7.2f %+7.2f %7d | %6.1f %6.1f  %s" % (c, m[c], cap[c], med[c], top[c], *share[c], ", ".join("%s %+.0f" % (short(n), E[n][c]) for n in sorted(E, key=lambda n: -E[n][c])[:4])))


def prog(d, names):
    for r in load(d):
        if r["name"] not in names: continue
        n = r["gcc"]["total"]; e = extra(r); print("%s: gcc %.0f M, gpucc %+.1f%%: " % (r["name"], n / 1e6, sum(e.values())) + ", ".join("%s %+.1f" % (c, e[c]) for c in sorted(CL, key=lambda c: -abs(e[c])) if abs(e[c]) >= .5))
        A, Z = r["gcc"]["f"], r["gpucc"]["f"]; D = lambda f: sum(Z.get(f, {}).values()) - sum(A.get(f, {}).values())
        for f in sorted(set(A) | set(Z), key=lambda f: -abs(D(f)))[:8]:
            x = {c: 100 * (Z.get(f, {}).get(c, 0) - A.get(f, {}).get(c, 0)) / n for c in CL}
            print("   %-28s %5.1f -> %5.1f  " % (f[:28], 100 * sum(A.get(f, {}).values()) / n, 100 * sum(Z.get(f, {}).values()) / n) + ", ".join("%s %+.1f" % (c, x[c]) for c in sorted(CL, key=lambda c: -abs(x[c]))[:6]))


def hot(d, c, n=25):
    L = []
    for r in load(d):
        for f, x in r["gpucc"]["f"].items(): L.append((100 * (x.get(c, 0) - r["gcc"]["f"].get(f, {}).get(c, 0)) / r["gcc"]["total"], r["name"], f))
    for v, p, f in sorted(L, reverse=True)[:n]: print("%+6.1f  %-36s %s" % (v, p, f))


def lst(d, name, l, fn, mn=1.0):
    exe = d + "/" + name + "." + l; r = json.load(open(d + "/" + name + ".json")); fs, wt, _, _ = weigh(exe, [int(x, 16) for x in open(exe + ".ip")], r[l]["total"]); n = r["gcc"]["total"]
    for k, w in wt.items():
        if fs[k][0].split(".")[0] != fn: continue
        q = fs[k][1]; c = cls(q, w); gap = False
        for b, e in G.blocks(q)[1]:
            if 100 * w[b] * (e - b) / n < mn: gap = True; continue
            if gap: print("  ...")
            gap = False; print("-- %x  once per %.2f%%" % (q[b].a, 100 * w[b] / n))
            for i in range(b, e): print("   %-12s %-7s %s%s" % (c[i], q[i].mn, ", ".join(q[i].ops), "  <" + q[i].sym + ">" if q[i].sym else ""))


def user(q, i, e, r, out):
    """what the address in r, made by instruction i, is used for"""
    n = 0
    for y in q[i + 1:e]:
        if r in y.rd:
            if y.mem and not y.mn.startswith("lea") and r in [G.REG[z][0] for z in (y.mem.base, y.mem.idx) if z in G.REG] and not any(o in G.REG and G.REG[o][0] == r and o is not y.ops[0] for o in y.ops): n += 1
            else: return "argument" if y.mn == "call" else "sum or value: " + y.mn
        if r in y.wr: return "base of accesses only" if n else "unused"
    return "used in another block" if r in out else "base of accesses only" if n else "unused"


def why(q, w, c):
    """a finer reason per instruction, for the classes that need one"""
    at, bl, preds, succ = G.blocks(q); use = []; df = []; r = [""] * len(q); up = {}
    for b, e in bl:
        u, d = set(), set()
        for x in q[b:e]: u |= set(x.rd) - d; d |= set(x.wr)
        use.append(u); df.append(d)
    live = [set() for _ in bl]; ch = True                 # live behind each block
    while ch:
        ch = False
        for k in range(len(bl) - 1, -1, -1):
            o = set().union(*(use[s] | (live[s] - df[s]) for s in succ[k])) if succ[k] else ({"rax", "rdx", "x0", "x1"} if q[bl[k][1] - 1].mn == "ret" else G.ALL)
            if o != live[k]: live[k] = o; ch = True
    for k, (b, e) in enumerate(bl):
        if not w[b]: continue
        back = any(bl[s][0] <= b for s in succ[k]) and len(succ[k]) > 0
        for i in range(b, e):
            x = q[i]; mn = x.mn
            if c[i] == "move":
                d, s = x.wr[0] if x.wr else None, x.rd[0] if x.rd else None; sz = G.REG.get(x.ops[0], ("", 0))[1]
                if d == s: r[i] = "to itself (zero-extends)"; continue
                rest = q[i + 1:e]
                def alive(v):
                    for y in rest:
                        if v in y.rd: return True
                        if v in y.wr: return False
                    return v in live[k]
                if not alive(d): r[i] = "result never read"; continue
                sl = alive(s); n = next((y for y in rest if d in y.rd or d in y.wr), None)
                if n is not None and n.mn == "call": r[i] = "argument"
                elif n is None: r[i] = ("source dies, " if not sl else "source lives, ") + ("loop end" if back else "read in another block")
                elif d in n.wr and d in n.rd: r[i] = "source dies, then changed" if not sl else "copy for a two-address " + ("operation, source lives")
                else: r[i] = "source dies, read in the block" if not sl else "source lives, read in the block"
                if s == "rax" and any(y.mn == "call" for y in q[max(b, i - 3):i]) or i == b and s == "rax" and b and q[b - 1].mn == "call": r[i] = "result of a call"
                if k == 0 and s in ("rdi", "rsi", "rdx", "rcx", "r8", "r9") and not any(s in y.wr for y in q[b:i]): r[i] = "parameter at the entry"
            elif G.plain(x) == "lea" and x.mem: r[i] = "lea of a global, " + user(q, i, e, x.wr[0], live[k]) if x.mem.base == "rip" else "lea of a local" if x.mem.stack else "lea scaled" if x.mem.idx and x.mem.scale > 1 else "lea sum" if x.mem.idx else "lea + constant"
            elif c[i] in ("arith", "extend", "address", "constant", "cmov set"): r[i] = mn + (" mem" if x.mem and mn != "lea" else " imm" if len(x.ops) > 1 and x.ops[-1] not in G.REG else "")
            elif c[i] in ("repeat", "in loop"):
                r[i] = NAME.get(G.plain(x), G.plain(x)) + (" frame" if x.mem and x.mem.stack else "") + (" " + mn if G.plain(x) in ("arith",) else "")
            elif c[i] in ("across", "load"): r[i] = "store" if x.store() else ("load")
            elif c[i] == "compare": r[i] = mn + (" mem" if x.mem else "") + (" 0" if mn == "test" or x.ops[-1] in ("0x0", "0") else "")
    return r


def detail1(a):
    f, d = a; r = json.load(open(f)); o = {}
    if "gpucc" not in r: return None
    for l in ("gcc", "gpucc"):
        exe = d + "/" + r["name"] + "." + l; fs, wt, _, _ = weigh(exe, [int(x, 16) for x in open(exe + ".ip")], r[l]["total"]); t = collections.Counter()
        for k, w in wt.items():
            q = fs[k][1]; c = cls(q, w)
            for i, y in enumerate(why(q, w, c)): t[c[i] + ": " + y] += 100 * w[i] / r["gcc"]["total"]
        o[l] = t
    return r["name"], o["gcc"], o["gpucc"], vectorised(r)


def detail(d, n=45):
    """the same with the finer reasons, over the programs without vectors"""
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(3) as e: R = [x for x in e.map(detail1, [(f, d) for f in sorted(glob.glob(d + "/*.json"))]) if x and not x[3]]
    K = set().union(*(set(a) | set(b) for _, a, b, _ in R)); m = {k: sum(b[k] - a[k] for _, a, b, _ in R) / len(R) for k in K}
    for k in sorted(K, key=lambda k: -m[k])[:n]:
        T = sorted(R, key=lambda x: x[1][k] - x[2][k])[:4]
        print("%-52s %+6.2f  gcc %5.2f  in %3d programs > 1%%   %s" % (k, m[k], sum(a[k] for _, a, _, _ in R) / len(R), sum(b[k] - a[k] > 1 for _, a, b, _ in R), ", ".join("%s %+.0f" % (x[0][-20:], x[2][k] - x[1][k]) for x in T)))


def run(a):
    J = 3
    if "-j" in a: i = a.index("-j"); J = int(a[i + 1]); del a[i:i + 2]
    g, d = map(os.path.abspath, a[:2]); os.makedirs(d, exist_ok=True); names = a[2:] or [r["name"] for r in map(json.loads, open(os.environ["CAUSES_NAMES"])) if r.get("ratio")]
    subprocess.run(["gcc", "-O2", HERE + "/opsamp.c", "-o", d + "/opsamp"], check=True); S = os.environ["LLMRW_TMP"]
    def one(n):
        w = tempfile.mkdtemp(prefix="causes-"); [os.symlink(S + "/" + x, w + "/" + x) for x in os.listdir(S) if not x.startswith("b_") and not x.endswith(".o")]
        x = subprocess.run([sys.executable, os.path.abspath(__file__), "child", n, g, d], capture_output=True, text=True, env=dict(os.environ, LLMRW_TMP=w, OPSAMP=d + "/opsamp")); subprocess.run(["rm", "-rf", w])
        if x.returncode or not os.path.exists(d + "/" + n + ".json"): print(n, "failed:", (x.stderr or x.stdout)[-300:].replace("\n", " "), flush=True)
    with ThreadPoolExecutor(J) as e: list(e.map(one, names))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "run": run(a[1:])
    elif a[0] == "child":
        r = child(a[1], a[2], a[3]); json.dump(r, open(a[3] + "/" + a[1] + ".json", "w")); "fail" in r and print(a[1], r["fail"]); sys.exit("fail" in r)
    elif a[0] == "table": table(a[1])
    elif a[0] == "detail": detail(a[1], *map(int, a[2:]))
    elif a[0] == "prog": prog(a[1], a[2:])
    elif a[0] == "hot": hot(a[1], a[2], *map(int, a[3:]))
    elif a[0] == "list": lst(a[1], a[2], a[3], a[4], *map(float, a[5:]))
