#!/usr/bin/env python3
"""The columns of calls.py from exact counts (step.c) instead of samples, which put too much weight on the first instructions of a function.

  exact.py <scale> <program> <small.cnt> <large.cnt> [<program> <small.cnt> <large.cnt>]
Counts of a small and a larger run of the same program (linked with -no-pie); the difference times <scale> stands for the whole benchmark.
SQLite: runs with 100 and 500 rows, scale 750 (300000 rows), about a minute each."""
import collections, os, sys
os.environ.setdefault("ONLY", "sqlite")
import gapclass as G, calls as C
def prof(exe, small, large, scale):
    a, b = ({int(x.split()[0], 16): int(x.split()[1]) for x in open(f)} for f in (small, large)); R = {}
    for f, q in G.disasm(exe):
        w = [max(0, (b.get(x.a, 0) - a.get(x.a, 0)) * scale / 1e6) for x in q]
        if any(w): R.setdefault(f.split(".")[0], collections.Counter()).update(C.split(q, w))
    return R
def main():
    s = float(sys.argv[1]); P = [prof(*sys.argv[i:i + 3], s) for i in range(2, len(sys.argv), 3)]; z = collections.Counter()
    row = lambda n, L: print("%-28s" % n[:28] + "|".join("".join("%7.0f" % r[c] for c in C.C) for r in L))
    print(" " * 28 + "|".join("".join("%7s" % c for c in C.C) for _ in P)); row("all", [sum(p.values(), collections.Counter()) for p in P])
    ov = lambda p, f: p.get(f, z)["entry"] + p.get(f, z)["calls"]
    for f in sorted(set().union(*P), key=lambda f: ov(P[0], f) - ov(P[-1], f) if len(P) > 1 else -ov(P[0], f))[:25]: row(f, [p.get(f, z) for p in P])
main()
