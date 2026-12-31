#!/usr/bin/env python3
"""Markdown tables for docs/llm-rewrite.md from the files the other commands leave behind.

  report.py UNITS.json [--bench bench.json]

Reads each unit's inventory.json and check.json (and the output of bench.py) and prints: loops
accepted before and after, speed, what the checks rejected, attempts, kinds of rewrite.
"""
import collections, json, os, sys
import llmrw as L


def f2(x, nd=2):
    if x is None:
        return "-"
    if nd == 3 and x < 0.1:
        return "%.4f" % x        # millisecond kernels keep two significant digits
    return "%.*f" % (nd, x)


def main():
    args = sys.argv[1:]
    bench = {}
    if "--bench" in args:
        i = args.index("--bench")
        for p in args[i + 1].split(","):
            for r in json.load(open(p)):
                bench[r["unit"]] = r
        del args[i:i + 2]
    units = L.load_units(args[0], args[1:])
    rows, checks = [], []
    for u in units:
        ip, cp = u.path("inventory.json"), u.path("check.json")
        if not os.path.exists(ip):
            continue
        inv = [f for f in json.load(open(ip)) if f["name"] not in u.skip]
        foc = [f for f in inv if u.focus is None or f["name"] in u.focus]
        n = sum(len(L.innermost(f)) for f in foc)
        a = sum(L.accepted(f, False) for f in foc)
        ar = sum(L.accepted(f, True) for f in foc)
        ck = json.load(open(cp)) if os.path.exists(cp) else []
        checks += ck
        n2, a2, ar2 = n, a, ar
        for c in ck:
            if c["result"] == "accepted":
                b, af = c["info"]["before"], c["info"]["after"]
                n2 += af[0] - b[0]; a2 += af[1] - b[1]; ar2 += af[2] - b[2]
        rows.append((u.name, sum(len(L.innermost(f)) for f in inv), n, a, ar, n2, a2, ar2, ck))

    print("### Loops accepted, before and after\n")
    print("| program | innermost loops in the file | in the hot functions | accepted as is | with fp-reassoc | after rewrites: loops | accepted | with fp-reassoc | replies: rewrite accepted / none / rejected |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    T = [0] * 7
    for (name, nall, n, a, ar, n2, a2, ar2, ck) in rows:
        acc = sum(1 for c in ck if c["result"] == "accepted"); non = sum(1 for c in ck if c["result"] == "none")
        rej = sum(1 for c in ck if c["result"] == "rejected")
        print("| %s | %d | %d | %d | %d | %d | %d | %d | %d / %d / %d |" % (name, nall, n, a, ar, n2, a2, ar2, acc, non, rej))
        for i, v in enumerate((nall, n, a, ar, n2, a2, ar2)):
            T[i] += v
    print("| **total** | %d | %d | %d | %d | %d | %d | %d | |" % tuple(T))

    if bench:
        print("\n### Speed with the rewrites applied\n")
        print("| program | data | reassoc switch | gcc -O3 s | gpucc s | gpucc + rewrites s | speed-up | of gcc -O3 before | after | gap closed | instructions before | after | time in the rewritten functions (before) | rewrite alone, recognisers off s | gcc -O3 on the rewritten source s |")
        print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for name, r in bench.items():
            if "results" not in r:
                print("| %s | failed: %s |" % (name, r.get("error", "")[:80])); continue
            R = r["results"]
            b, w, g = R["base"], R["rewritten"], R["gcc-O3"]
            share = b.get("share_in_rewritten_functions")
            if name.startswith("polybench/") and b.get("wall"):
                share = b["time"] / b["wall"]
            gc = r.get("gap_closed")
            print("| %s | %s | %s | %s | %s | %s | %sx | %sx | %sx | %s | %s | %s | %s | %s | %s |" % (
                name, r.get("dataset", "own"), "on" if r["fp_reassoc"] else "off", f2(g["time"], 3), f2(b["time"], 3), f2(w["time"], 3),
                f2(r.get("speedup")), f2(r.get("gap_before")), f2(r.get("gap_after")),
                "-" if gc is None else ("%d%%" % round(100 * gc) if gc <= 1 else "all (now faster than gcc -O3)"),
                "%.2fe9" % (b["instr"] / 1e9) if b.get("instr") else "-", "%.2fe9" % (w["instr"] / 1e9) if w.get("instr") else "-",
                "-" if share is None else "%d%%" % round(100 * share),
                f2(R.get("rewritten-novec", {}).get("time"), 3), f2(R.get("gcc-O3-rewritten", {}).get("time"), 3)))

    print("\n### What the checks did\n")
    by = collections.Counter()
    att = collections.Counter()
    kinds = collections.Counter()
    for c in checks:
        if c["result"] == "rejected":
            by[c["check"]] += 1
        if c["result"] == "accepted":
            att[c["attempt"]] += 1
            for k in c["kinds"]:
                kinds[k] += 1
    fns = set((c["unit"], c["fn"]) for c in checks)
    print("- functions with a reply: %d; replies read: %d" % (len(fns), len(checks)))
    print("- no rewrite proposed: %d" % sum(1 for c in checks if c["result"] == "none"))
    print("- rewrites accepted: %d (%s)" % (sum(att.values()), ", ".join("%d on attempt %d" % (v, k) for k, v in sorted(att.items()))))
    print("- replies rejected: %d (%s)" % (sum(by.values()), ", ".join("%s: %d" % kv for kv in by.most_common()) or "-"))
    print("\n| kind of rewrite | accepted rewrites using it |\n|---|---:|")
    for k, v in kinds.most_common():
        print("| %s | %d |" % (k, v))


if __name__ == "__main__":
    main()
