#!/usr/bin/env python3
"""Three recognisers on the same labelled functions: today's matcher, the rules, and a decision tree trained without the program it is asked about.
    recognise.py FEATURES.jsonl SURVEY.jsonl      (one line per function: prog, fn, sec, feat; and what gpu_survey.py writes)"""
import collections, json, sys
from labels import Y, label


def rules(f):
    """A kind, or nothing. The facts are those of the best loop to spread over threads (features.py)."""
    if not f["loops"] or f["carried"] or f["escape"] or f["unknown"] or f["recursion"] or f["libm"] or f["chase"]: return None
    if f["exits"] > 0: return None
    if f["red_fp"] and f["ops"] < 40: return None                                    # a cheap sum in order
    work = f["inner"] + (1 if f["rounds"] else 0)                                    # times every element is used: loops inside, and rounds around
    if f["indirect_r"] and work: return "rows or items through an index"
    if f["near"] and f["rounds"]: return "stencil, rounds"
    if f["inner"] >= 1 and f["rank"] <= f["inner"] + 1 and f["ops"] >= 20: return "dense algebra or items"
    if f["rounds"] and f["written"] and not f["trip_const"]: return "map, rounds"
    if f["ops"] >= 100 and f["written"]: return "heavy map"
    return None


def tree(rows, keys, depth=3, least=3):
    n, p = len(rows), sum(y for _, y in rows)
    if depth == 0 or p == 0 or p == n or n < 2 * least: return p / max(n, 1)
    w = lambda r: 4.0 if r else 1.0                                                   # the few true ones count four times
    def gini(rs):
        a = sum(w(1) for _, y in rs if y); b = sum(1 for _, y in rs if not y); return 2 * a * b / (a + b) if a + b else 0
    best = None
    for k in keys:
        for c in sorted({f[k] for f, _ in rows})[:-1]:
            l, r = [x for x in rows if x[0][k] <= c], [x for x in rows if x[0][k] > c]
            if len(l) < least or len(r) < least: continue
            g = gini(l) + gini(r)
            if best is None or g < best[0]: best = (g, k, c, l, r)
    if not best: return p / n
    return (best[1], best[2], tree(best[3], keys, depth - 1, least), tree(best[4], keys, depth - 1, least))
def ask(t, f):
    while isinstance(t, tuple): t = t[2] if f[t[0]] <= t[1] else t[3]
    return t >= 0.25                                                                  # (the same weight of four)


if __name__ == "__main__":
    L = [json.loads(l) for l in open(sys.argv[1])]; S = {r["name"]: r for r in map(json.loads, open(sys.argv[2]))}
    real = sorted((x for x in L if not x["prog"].startswith("poly/")), key=lambda x: -x["sec"])[:150]
    for x in real:
        x["y"] = label(x["prog"], x["fn"]); share = dict(map(tuple, S[x["prog"]]["fns"])).get(x["fn"], 0)
        x["today"] = any(h["why"].startswith("taken") and h["share"] >= 0.5 * share and h["in"] == x["fn"] for h in S[x["prog"]].get("loops", []) if "in" in h)
    missing = [k for k in Y if k not in {(x["prog"], x["fn"]) for x in real}]
    if missing: print("labelled but not in the set:", missing)
    use = [x for x in real if x["y"] != "i"]; keys = sorted(use[0]["feat"])
    for x in use:
        x["rules"] = rules(x["feat"]) is not None
        x["tree"] = ask(tree([(z["feat"], z["y"] == "y") for z in use if z["prog"] != x["prog"]], keys), x["feat"])
    print(len(real), "functions,", collections.Counter(x["y"] for x in real))
    print("%-8s %6s %6s %6s %9s" % ("", "found", "missed", "false", "seconds"))
    for c in ("today", "rules", "tree"):
        t = [x for x in use if x[c]]
        print("%-8s %6d %6d %6d %9.1f" % (c, sum(x["y"] == "y" for x in t), sum(x["y"] == "y" and not x[c] for x in use), sum(x["y"] != "y" for x in t), sum(Y[x["prog"], x["fn"]][1] for x in t if x["y"] == "y")))
    print("all", "%.1f" % sum(v[1] for v in Y.values()))
    for x in use:
        if x["y"] == "y" or x["rules"] or x["tree"]: print(x["y"], "TRM"[0] if x["today"] else "-", "R" if x["rules"] else "-", "M" if x["tree"] else "-", x["prog"] + ":" + x["fn"], x["sec"], {k: v for k, v in x["feat"].items() if v})
    print(tree([(z["feat"], z["y"] == "y") for z in use], keys))
