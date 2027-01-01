#!/usr/bin/env python3
"""saves.py <label> <program> ...: what saving callee-saved registers costs, and how much of it lies on paths that do not need it.

For every function and saved register: how often the function is entered, and how often at least one block runs that uses the register for more than
taking a parameter over at the entry (the most frequent such block, at most once per entry: a lower bound of what must be saved). The rest could go
if saves and the copies of parameters moved down to where they are needed. Samples, so functions that hardly run are noise."""
import sys
import gapclass as G
CS = ["rbx", "r12", "r13", "r14", "r15", "rbp"]


def function(q, w):
    """[(register, entries, entries that need it)] and the executed saves and restores"""
    at, bl, preds, succ = G.blocks(q); ent = w[0]; ops = 0.0; res = []; saved = {}; rbpf = any(x.mn == "mov" and x.ops == ["rbp", "rsp"] for x in q[:14]); slot = {}
    for i, x in enumerate(q[:60]):
        if x.mn == "push" and x.ops[0] in CS and not (rbpf and x.ops[0] == "rbp"): saved[x.ops[0]] = i
        elif x.mn == "mov" and x.store() and x.mem.stack and not x.mem.idx and len(x.ops) == 2 and x.ops[1] in CS[:5] and not any(x.ops[1] in y.wr for y in q[:i]): saved[x.ops[1]] = i; slot[x.ops[1]] = (x.mem.base, x.mem.disp)
    for r, s in saved.items():
        skip = {s}
        for i, x in enumerate(q):
            if x.mn == "pop" and x.ops[0] == r or x.mn == "mov" and x.wr == [r] and x.mem and (x.mem.base, x.mem.disp) == slot.get(r): skip.add(i)
        for i, x in enumerate(q[:min(60, bl[0][1])]):       # taken over from a parameter's register (or the frame) in the first block
            if x.mn == "mov" and x.wr == [r] and i not in skip and all(z in ("rdi", "rsi", "rdx", "rcx", "r8", "r9", "rbp", "rsp") for z in x.rd): skip.add(i); break
        need = 0.0
        for b, e in bl:
            if any(i not in skip and r in q[i].rd + q[i].wr for i in range(b, e)): need = max(need, w[b])
        ops += sum(w[i] for i in skip if q[i].mn in ("push", "pop") or q[i].mem)
        res.append((r, ent, min(need, ent)))
    return res, ops


def main():
    l = sys.argv[1]
    for n in sys.argv[2:]:
        fs, wt = G.sample(n, l); T = G.get(n, l)["total"]; tot = free = 0.0; R = []
        for k, w in wt.items():
            if not w or len(fs[k][1]) < 4: continue
            res, ops = function(fs[k][1], w); f = sum(2 * (e - d) for _, e, d in res); tot += ops; free += f
            R.append((f, ops, fs[k][0], w[0], " ".join("%s:%.0f%%" % (r, 100 * d / (e or 1)) for r, e, d in res)))
        print("%s %s: saves and restores %.0f M, %.1f%% of %.0f M; not needed on the path taken: at most %.0f M" % (n, l, tot, 100 * tot / T, T, free))
        for f, o, name, e, t in sorted(R, reverse=True)[:16]: print("   %-30s %5.1f M of %5.1f M; %4.1f M entries; needed: %s" % (name[:30], f, o, e, t))


if __name__ == "__main__": main()
