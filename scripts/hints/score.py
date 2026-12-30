#!/usr/bin/env python3
"""Grade a hints file against a measured profile (both in the format of docs/profile.md).

  score.py HINTS MEASURED [--top 20] [--json]

Heat is computed for each file the way the compiler does it (src/prof.hpp): a function's weight is
everything counted inside it, loops rank by iterations; the largest that make up 90 % of the total
are hot, up to 99 % warm.

  recall        of the measured top-N functions (loops), the share the hints rank hot or warm
  precision     of the functions (loops) the hints rank hot or warm, the share that measured hot or warm
  cold-miss     functions the hints call never-run (entries=0) that did run: how many, and the share of
                all measured weight they hold (what a compiler that trusts "cold" would get wrong)
  trip error    loops in both files, measured entries > 0: predicted over measured average trip count
                as a ratio >= 1 (median, and the share within 2x and 10x)
  calls error   the same for function entry counts
  bias          ifs in both files reached at least --min-reach times: share that fall in the same
                class (taken < 20 %, 20..80 %, > 80 %), and the mean absolute difference of the taken share
"""
import argparse, json, statistics, sys


def load(path, want_src):
    recs = {}
    unver = False
    for raw in open(path):
        w = raw.split()
        if not w or w[0].startswith("#"):
            continue
        if w[0].startswith("["):
            unver = w[0] == "[unverified]"
            continue
        if unver or w[0] not in ("fn", "loop", "if"):
            continue
        kv = dict(x.split("=", 1) for x in w if "=" in x)
        if kv.get("src", "measured") != want_src:
            continue
        if w[0] == "fn":
            key = ("fn", w[1], w[2], 0, 0)
            c0, c1 = int(kv.get("entries", 0)), 0
        else:
            pos = w[3].lstrip("+").split(".")
            key = (w[0], w[1], w[2], int(pos[0]), int(pos[1]) if len(pos) > 1 else 0)
            c0 = int(kv.get("entries" if w[0] == "loop" else "reached", 0))
            c1 = int(kv.get("iters" if w[0] == "loop" else "taken", 0))
        o = recs.get(key, (0, 0))
        recs[key] = (o[0] + c0, o[1] + c1)
    return recs


def heat(recs):
    """key -> 4 hot, 3 warm, 2 cold, 1 never; and key -> weight"""
    fn_w = {}
    for k, (c0, c1) in recs.items():
        fn_w[(k[1], k[2])] = fn_w.get((k[1], k[2]), 0) + (c0 + c1 if k[0] == "loop" else c0)
    out, weight = {}, {}
    for kind in ("fn", "loop", "if"):
        v = []
        for k, (c0, c1) in recs.items():
            if k[0] == kind:
                v.append((fn_w[(k[1], k[2])] if kind == "fn" else (c1 if kind == "loop" else c0), k))
        v.sort(key=lambda x: (-x[0], x[1]))
        total, acc = sum(x[0] for x in v), 0
        for wt, k in v:
            out[k] = 1 if wt == 0 else (4 if acc < 0.90 * total else (3 if acc < 0.99 * total else 2))
            weight[k] = wt
            acc += wt
    return out, weight


def ratio(a, b):
    a, b = max(a, 1e-9), max(b, 1e-9)
    return max(a / b, b / a)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("hints")
    ap.add_argument("measured")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--min-reach", type=int, default=100)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--list", action="store_true", help="also print the measured top-N with what the hints say")
    a = ap.parse_args()
    H, M = load(a.hints, "predicted"), load(a.measured, "measured")
    hh, hw = heat(H)
    mh, mw = heat(M)
    # (a function that nothing references is never compiled and so has no line in a measured profile)
    res = {"hint_records": len(H), "hint_keys_not_in_profile": sum(1 for k in H if k not in M),
           "hint_sites_not_in_profile": sum(1 for k in H if k not in M and k[0] != "fn" and ("fn", k[1], k[2], 0, 0) in M)}
    for kind in ("fn", "loop"):
        top = sorted((k for k in M if k[0] == kind and mw[k] > 0), key=lambda k: -mw[k])[:a.top]
        pred_hot = [k for k in H if k[0] == kind and hh[k] >= 3]
        res[kind + "_top"] = len(top)
        res[kind + "_recall"] = sum(1 for k in top if hh.get(k, 0) >= 3) / len(top) if top else None
        res[kind + "_recall_known"] = sum(1 for k in top if k in H) / len(top) if top else None
        res[kind + "_pred_hot"] = len(pred_hot)
        res[kind + "_precision"] = sum(1 for k in pred_hot if mh.get(k, 0) >= 3) / len(pred_hot) if pred_hot else None
        # share of all measured weight that sits in records the hints rank hot or warm
        tot = sum(mw[k] for k in M if k[0] == kind)
        res[kind + "_weight_covered"] = sum(mw[k] for k in M if k[0] == kind and hh.get(k, 0) >= 3) / tot if tot else None
    cold = [k for k in H if k[0] == "fn" and H[k][0] == 0]
    ran = [k for k in cold if M.get(k, (0, 0))[0] > 0]
    tot = sum(mw[k] for k in M if k[0] == "fn")
    res["cold_predicted"] = len(cold)
    res["cold_miss"] = len(ran)
    res["cold_miss_weight"] = sum(mw[k] for k in ran) / tot if tot else 0.0
    res["cold_miss_hot"] = sum(1 for k in ran if mh[k] >= 3)
    tr = [ratio(H[k][1] / H[k][0], M[k][1] / M[k][0]) for k in H if k[0] == "loop" and k in M and M[k][0] > 0 and H[k][0] > 0]
    res["trip_n"] = len(tr)
    if tr:
        res["trip_median_ratio"] = statistics.median(tr)
        res["trip_within_2x"] = sum(1 for r in tr if r <= 2) / len(tr)
        res["trip_within_10x"] = sum(1 for r in tr if r <= 10) / len(tr)
    cr = [ratio(H[k][0], M[k][0]) for k in H if k[0] == "fn" and k in M and M[k][0] > 0 and H[k][0] > 0]
    res["calls_n"] = len(cr)
    if cr:
        res["calls_median_ratio"] = statistics.median(cr)
        res["calls_within_10x"] = sum(1 for r in cr if r <= 10) / len(cr)
    cls = lambda p: 0 if p < 0.2 else (2 if p > 0.8 else 1)
    br = [(H[k][1] / H[k][0], M[k][1] / M[k][0]) for k in H
          if k[0] == "if" and k in M and M[k][0] >= a.min_reach and H[k][0] > 0]
    res["bias_n"] = len(br)
    if br:
        res["bias_same_class"] = sum(1 for p, m in br if cls(p) == cls(m)) / len(br)
        res["bias_mean_abs_diff"] = sum(abs(p - m) for p, m in br) / len(br)
        res["bias_opposite"] = sum(1 for p, m in br if abs(cls(p) - cls(m)) == 2) / len(br)
    if a.json:
        print(json.dumps(res))
        return
    if a.list:
        hn = {4: "hot", 3: "warm", 2: "cold", 1: "never", 0: "-"}
        for kind in ("fn", "loop"):
            tot = sum(mw[k] for k in M if k[0] == kind) or 1
            print(f"measured top {a.top} {kind}s: share of weight, measured counts, predicted counts, predicted heat")
            for k in sorted((k for k in M if k[0] == kind and mw[k] > 0), key=lambda k: -mw[k])[:a.top]:
                name = f"{k[1]}:{k[2]}" + (f" +{k[3]}.{k[4]}" if kind != "fn" else "")
                print(f"  {100 * mw[k] / tot:5.1f}%  {name:58} {str(M[k]):28} {str(H.get(k, '-')):26} {hn[hh.get(k, 0)]}")
    f = lambda x: "-" if x is None else f"{x:.2f}"
    print(f"hint records {res['hint_records']}; not in the measured profile: {res['hint_keys_not_in_profile']} "
          f"(loops/ifs of functions that are in it: {res['hint_sites_not_in_profile']})")
    for kind, name in (("fn", "functions"), ("loop", "loops")):
        print(f"{name:9}: recall {f(res[kind + '_recall'])} of measured top {res[kind + '_top']} (hints mention {f(res[kind + '_recall_known'])}); "
              f"precision {f(res[kind + '_precision'])} of {res[kind + '_pred_hot']} predicted hot/warm; "
              f"measured weight under predicted hot/warm {f(res[kind + '_weight_covered'])}")
    print(f"cold     : {res['cold_predicted']} predicted never-run, {res['cold_miss']} of them ran "
          f"({res['cold_miss_hot']} measured hot/warm), holding {100 * res['cold_miss_weight']:.2f} % of measured weight")
    if tr:
        print(f"trip     : {len(tr)} loops, median ratio {res['trip_median_ratio']:.2f}x, within 2x {f(res['trip_within_2x'])}, within 10x {f(res['trip_within_10x'])}")
    if cr:
        print(f"calls    : {len(cr)} functions, median ratio {res['calls_median_ratio']:.2f}x, within 10x {f(res['calls_within_10x'])}")
    if br:
        print(f"bias     : {len(br)} ifs, same class {f(res['bias_same_class'])}, opposite class {f(res['bias_opposite'])}, mean |diff| {res['bias_mean_abs_diff']:.2f}")


if __name__ == "__main__":
    main()
