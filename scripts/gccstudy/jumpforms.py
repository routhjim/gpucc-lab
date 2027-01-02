#!/usr/bin/env python3
"""Forms of compares and jumps in the code of both compilers that cost an instruction too many, over a directory causes.py has filled.

  jumpforms.py DIR                     per form: mean % of gcc's instructions (gpucc, gcc), programs over 0.3%, largest
  jumpforms.py DIR form [n]            the places with most of it
Forms are judged in straight code only (a block and the one it falls into)."""
import collections, glob, json, os, sys
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import causes as K, gapclass as G
FL = {"add", "sub", "and", "or", "xor", "inc", "dec", "neg", "shl", "shr", "sar", "sal", "cmp", "test", "imul", "mul", "div", "idiv", "bt", "adc", "sbb", "rol", "ror", "popcnt", "tzcnt", "lzcnt", "bsr", "bsf", "andn", "blsr", "bzhi", "shld", "shrd", "blsi", "blsmsk"}
ZF = {"add", "sub", "and", "or", "xor", "inc", "dec", "neg", "andn", "blsr", "bzhi", "shl", "shr", "sar"}
P = {}
for i, r in enumerate("ax cx dx bx sp bp si di".split()):
    for n in ("r" + r, "e" + r, r, r[0] + "l" if i < 4 else r + "l"): P[n] = i
for i in range(8, 16):
    for s in ("", "d", "w", "b"): P["r%d%s" % (i, s)] = i
def jcc(x): return x.mn[0] == "j" and x.mn != "jmp"
def fl(x): return x.mn in FL or "comis" in x.mn or x.mn == "call" or x.mn == "vptest"
def writes(x):
    """registers an instruction writes (by number); calls: everything a callee may"""
    if x.mn == "call": return {0, 1, 2, 6, 7, 8, 9, 10, 11}
    if x.mn in ("cmp", "test", "bt", "push", "nop", "ret", "leave") or x.mn[0] == "j" or "comis" in x.mn: return {4} if x.mn == "push" else set()
    r = set()
    if x.ops and x.ops[0] in P: r.add(P[x.ops[0]])
    if x.mn in ("mul", "div", "idiv") or x.mn == "imul" and len(x.ops) == 1: r |= {0, 2}
    if x.mn in ("cdq", "cqo"): r.add(2)
    if x.mn in ("cdqe", "cwde"): r.add(0)
    if x.mn == "xchg": r |= {P[o] for o in x.ops if o in P}
    if x.mn.startswith(("rep", "stos", "movs", "lods")) and x.mn[:5] not in ("movss", "movsd", "movsx"): r |= {1, 6, 7}
    return r
def regs(x):
    r = {P[o] for o in x.ops if o in P}
    if x.mem: r |= {P[v] for v in (x.mem.base, x.mem.idx) if v in P}
    return r
def mw(x): return x.mn == "call" or x.mem is not None and x.ops and "[" in x.ops[0] and x.mn not in ("cmp", "test", "bt", "push", "lea", "mul", "div", "idiv", "jmp") or x.mn.startswith(("rep", "stos"))
def forms(q, w):
    at = {x.a: i for i, x in enumerate(q)}; tg = {x.tgt for x in q if x.tgt}; n = len(q)
    for i, x in enumerate(q):
        if not w[i]: continue
        y = q[i + 1] if i + 1 < n else None
        if x.mn in ("cmp", "test"):
            # the same compare (or the same operands turned round) in front of it, nothing changed since; or its operand just computed
            k = i; rg = regs(x); m = x.mem is not None; clean = True
            while k > 0 and i - k < 24 and q[k].a not in tg and q[k - 1].mn not in ("jmp", "ret"):
                k -= 1; p = q[k]
                if p.mn in ("cmp", "test") and p.mn == x.mn and (p.ops == x.ops or p.ops == x.ops[::-1]): yield i, "same compare again" if clean else "same compare, flags lost"; break
                if p.mn == "cmp" == x.mn and p.ops[0] == x.ops[0] and len(rg) == 1 and not m and clean and p.ops[1] not in P and "[" not in p.ops[1]: yield i, "other constant, neighbour" if abs(int(p.ops[1], 0) - int(x.ops[1], 0)) == 1 else "other constant"; break
                wr = writes(p)
                if x.mn == "test" and x.ops[0] == x.ops[1] and not m and wr & rg:
                    if p.mn in ZF and p.ops[0] == x.ops[0] and clean: yield i, "test of a result"
                    elif p.mn in ZF and p.ops[0] == x.ops[0]: yield i, "test of a result, flags lost"
                    elif p.mn in ZF and P.get(p.ops[0]) == P.get(x.ops[0]): yield i, "test of a result, other width"
                    elif p.mn == "movzx" and k > 0 and q[k - 1].mn.startswith("set"): yield i, "test of 0/1"
                    elif p.mn.startswith("set"): yield i, "test of 0/1"
                    elif p.mn == "mov" and p.ops[1] in P: yield i, "test of a copy"
                    elif p.mn in ("mov", "movzx", "movsx", "movsxd") and p.mem:
                        r = P[x.ops[0]]; e = i + 1; used = False
                        while e < n and e < i + 12:
                            if r in regs(q[e]): used = not (r in writes(q[e]) and q[e].mn.startswith("mov") and q[e].ops[-1] not in P and not (q[e].mem and P.get(q[e].mem.base) == r)); break
                            e += 1
                        yield i, "test of a loaded value" + (", used later" if used else "")
                    break
                if wr & rg or (m and mw(p)): break
                if fl(p): clean = False
            # an operand that was extended, or loaded, for this compare alone
            for o in set(x.ops):
                if o not in P or x.mn == "test" and x.ops[0] != x.ops[1]: continue
                r = P[o]
                for k in range(i - 1, max(i - 8, -1), -1):
                    if q[k + 1].a in tg or q[k].mn in ("jmp", "ret"): break
                    p = q[k]
                    if r in writes(p):
                        if p.mn[:4] in ("movs", "movz") and p.ops[0] in P and len(p.ops) == 2 or p.mn == "mov" and p.mem and "[" not in p.ops[0]:
                            dead = r in writes(p)
                            for e in list(range(i + 1, min(i + 14, n))):
                                if r in regs(q[e]):
                                    dead = r in writes(q[e]) and q[e].mn[:3] in ("mov", "lea", "xor") and not (q[e].mem and r in {P.get(q[e].mem.base), P.get(q[e].mem.idx)}) and (q[e].mn == "xor" and q[e].ops[0] == q[e].ops[1] or P.get(q[e].ops[-1]) != r); break
                                if q[e].mn == "ret": dead = r != 0; break
                            else: dead = False
                            if dead: yield i, ("extension" if p.mn != "mov" else "load") + " for a compare alone, " + ("register" if p.mem is None else "memory")
                        break
                    if r in regs(p): break
        if x.mn == "jmp" and x.tgt is not None:
            if i and jcc(q[i - 1]) and y is not None and q[i - 1].tgt == y.a: yield i, "jump over a jump"
            t = at.get(x.tgt)
            if t is not None:
                if q[t].mn == "jmp": yield i, "jump to a jump"
                elif q[t].mn in ("cmp", "test") and t + 1 < n and jcc(q[t + 1]): yield i, "jump to a test" + (", back" if t < i else "")
                elif q[t].mn in ("ret",): yield i, "jump to ret"
                else: yield i, "jump, back" if t < i else "jump, forward"
        if jcc(x) and x.tgt in at:
            if q[at[x.tgt]].mn == "jmp": yield i, "branch to a jump"
            if y is not None and y.mn == "jmp" and x.tgt != y.a: yield i, "branch, then a jump"
        if x.mn.startswith("set"): yield i, "setcc"
        if x.mn.startswith("cmov"): yield i, "cmov"
        if jcc(x): yield i, "branch"
        if x.mn in ("cmp", "test"): yield i, "compare"
def one(a):
    d, name = a; r = json.load(open(d + "/" + name + ".json")); o = {}
    for l in ("gpucc", "gcc"):
        exe = d + "/" + name + "." + l; fs, wt, _, _ = K.weigh(exe, [int(x, 16) for x in open(exe + ".ip")], r[l]["total"]); c = collections.Counter(); pl = collections.Counter()
        for k, w in wt.items():
            for i, f in forms(fs[k][1], w): c[f] += w[i]; pl[f, fs[k][0], fs[k][1][i].a] += w[i]
        n = r["gcc"]["total"] / 100; o[l] = {f: v / n for f, v in c.items()}; o[l + "p"] = [(f, fn, a, v / n) for (f, fn, a), v in pl.items() if v / n > 0.15]
    return name, K.vectorised(r), o
def main():
    d = sys.argv[1]; J = [(d, r["name"]) for r in K.load(d)]
    with ProcessPoolExecutor(6) as ex: R = [r for r in ex.map(one, J) if not r[1]]
    if len(sys.argv) > 2:
        z = sorted(((v, r[0], fn, a) for r in R for f, fn, a, v in r[2]["gpuccp"] if f == sys.argv[2]), reverse=True)
        for v, p, fn, a in z[: int(sys.argv[3]) if len(sys.argv) > 3 else 25]: print("%5.1f%%  %-34s %-30s %x" % (v, p, fn, a))
        return
    F = {f for r in R for l in ("gpucc", "gcc") for f in r[2][l]}; print("%d programs without vectors%19s gpucc   gcc  over 0.3%%" % (len(R), ""))
    for f in sorted(F, key=lambda f: -sum(r[2]["gpucc"].get(f, 0) for r in R)):
        g, c = (sum(r[2][l].get(f, 0) for r in R) / len(R) for l in ("gpucc", "gcc")); z = sorted(((r[2]["gpucc"].get(f, 0), r[0]) for r in R), reverse=True)
        print("%-36s %9.2f %5.2f %6d   %s" % (f, g, c, sum(v > 0.3 for v, _ in z), ", ".join("%s %.1f" % (p[:22], v) for v, p in z[:4])))
if __name__ == "__main__": main()
