#!/usr/bin/env python3
"""Which functions one build still calls and the other does not, by executed calls (SQLite).

  whocalls.py <label> <base label> [n]      samples as in calls.py (same work directory)
Environment: CYG=<file> exact calls in the source, lines `callee caller count` of a build with -finstrument-functions; TRACE=<file> output of GPUCC_INLINE_TRACE=1.
Columns: calls in millions (label, base, source), entry + call + ret of the function in M instructions, its instructions without these per call, callers that run / call places, tokens, facts."""
import collections, os, re, sys
import gapclass as G, calls as C
def cnt(l):
    fs, wt = G.sample("sqlite", l); c = collections.Counter()
    for k, w in wt.items():
        for i, x in enumerate(fs[k][1]):
            if w[i] and x.mn in ("call", "jmp") and x.sym and "+" not in x.sym: c[x.sym.split(".")[0].split("@")[0]] += w[i]
    return c
def main():
    a, b = sys.argv[1:3]; n = int((sys.argv[3:] or ["60"])[0]); A, B = cnt(a), cnt(b); P = C.profile("sqlite", a)
    E = collections.Counter(); who = collections.defaultdict(collections.Counter); T = {}
    if os.environ.get("CYG"):
        for l in open(os.environ["CYG"]):
            f, c, k = l.split(); E[f] += int(k) / 1e6; who[f][c] += int(k) / 1e6
    if os.environ.get("TRACE"):
        for l in open(os.environ["TRACE"]):
            m = re.match(r"\[INLINE\] tu=\d+ (\S+) toks=(\d+) class=(\d+) facts=(\S+)", l)
            if m: T[m[1]] = (int(m[2]), m[3], int(m[4], 16))
    R = []
    for f in set(A) | set(P):
        p = P.get(f); 
        if not p: continue
        ov = p["entry"] + p["calls"]; R.append((ov * max(0, A[f] - B[f]) / max(A[f], 1e-9), f, A[f], B[f], E[f], ov, (p["all"] - ov) / max(E[f] or A[f], 1e-3)))
    R.sort(reverse=True); print("%-28s %6s %6s %6s %6s %6s %7s %5s %5s  facts, callers" % ("", a, b, "source", "entry", "saved", "body/c", "calrs", "toks")); s = 0
    for sv, f, x, y, e, ov, bd in R[:n]:
        t = T.get(f, (0, "", 0)); s += sv
        print("%-28s %6.2f %6.2f %6.2f %6.0f %6.0f %7.0f %5d %5d  %s %s" % (f[:28], x, y, e, ov, sv, bd, len(who[f]), t[0], "".join(c for c, m in (("L", 0x2000), ("s", 0x100 >> 1), ("S", 0x20), ("g", 0x40), ("R", 0x400), ("E", 1)) if t[2] & m), " ".join("%s:%.1f" % q for q in who[f].most_common(3))))
    print("sum of saved %.0f" % s)
main()
