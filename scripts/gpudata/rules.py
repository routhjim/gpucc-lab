#!/usr/bin/env python3
"""From facts.py to rules: what each ability would let through, counted in programs, and where a boosted model on the same facts sees more.
    rules.py FACTS_MOVED FACTS_STAYED       (training part only; needs scikit-learn)"""
import collections, json, re, sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeClassifier, export_text
load = lambda p: [json.loads(l) for l in open(p)]
LOST = "(not judged: a type was lost when the function was lifted out)"
NEVER = {"value handed to the next iteration", "all iterations write one place", "loop without a counter", "input, output, time or exit", "allocates memory", "leaves the loop early", "pointer that walks"}


def needs(f):
    if f["proved"] or f["today"]: return set()
    n = set(f["need"]) - {"sum of integers, minimum, maximum"}                      # (present)
    return n or {form(f)}


def form(f):
    """No need was found by facts.py, yet the recogniser refuses: its own reason, grouped."""
    w = f["proof_why"]; u = f.get("untyped") or ""
    if w.startswith("the type of"): return LOST if u.startswith("not declared") or len(u) < 12 else "form: structures, vectors, templates, auto as types"
    if w.startswith("a call of"): return "effects of a function in the same file"
    if w == "": return "form: refused without a reason"
    if re.match(r"`(const|auto|float|double|unsigned|constexpr|int|short|bool|typename|\(|\*|\{|-|&)`$", w) or w.startswith(("a declaration", "a statement that", "an expression")): return "form: declarations, casts and statements not parsed"
    if "other subscripts than dimensions" in w or "not a sum of counters" in w or w.startswith("a subscript"): return "form: subscripts that are no sum of counters"
    if w.startswith(("loop step", "loop header", "loop condition", "a floating-point bound", "a loop bound", "bounds of", "the time loop")) or " loop inside" in w: return "form: loop steps other than 1, other headers and bounds"
    if "depend on each other" in w or "no nest that can" in w: return "same array read at other places"
    if "accessed for certain" in w or "before it is set" in w or "under a condition" in w: return "form: accesses only under a condition"
    return "form: other"


def worth(f):
    """What can be said about the gain without knowing a size."""
    if f["rounds"]: return "rounds in the function"
    if f["kind"].startswith("work grows"): return "work grows faster than the data"
    if f["worth"] == "rounds in the caller": return "called in a loop"
    return "one pass"


def main():
    M, N = load(sys.argv[1]), load(sys.argv[2])
    for r in M + N: r["need"] = needs(r["facts"]); r["worth"] = worth(r["facts"])
    small = lambda L: [r for r in L if r["repo"].split("/")[1] not in ("HeCBench", "OpenMP_VV")]
    progs = lambda L: len({r["program"] for r in L})
    for title, L in (("all", M), ("without HeCBench and OpenMP_VV", small(M))):
        print("\n## %s: %d functions, %d programs" % (title, len(L), progs(L)))
        print("| kind | functions | programs | taken today | provable today | main reason against a proof | pays: rounds here / called in a loop / work grows / one pass |\n|---|---:|---:|---:|---:|---|---|")
        for k, n in collections.Counter(r["facts"]["kind"] for r in L).most_common():
            g = [r for r in L if r["facts"]["kind"] == k]; c = collections.Counter(x for r in g for x in r["need"]); w = collections.Counter(r["worth"] for r in g); top = c.most_common(1)
            print("| %s | %d | %d | %d (%.0f%%) | %d (%.0f%%) | %s (%d) | %d / %d / %d / %d |" % (k, n, progs(g), sum(r["facts"]["today"] for r in g), 100 * sum(r["facts"]["today"] for r in g) / n, sum(not r["need"] for r in g), 100 * sum(not r["need"] for r in g) / n, *(top[0] if top else ("none", 0)), w["rounds in the function"], w["called in a loop"], w["work grows faster than the data"], w["one pass"]))
        print("taken today: %d functions in %d programs; provable today: %d in %d" % (sum(r["facts"]["today"] for r in L), progs([r for r in L if r["facts"]["today"]]), sum(not r["need"] for r in L), progs([r for r in L if not r["need"]])))
        print("not judged: %d functions" % sum(LOST in r["need"] for r in L)); have, got = set(), {r["program"] for r in L if not r["need"]}; allneeds = {x for r in L for x in r["need"]} - NEVER - {LOST}
        print("rules one after the other, each time the one that opens most programs (any function of it provable; in brackets: with more than a light single pass):")
        pays = lambda r: r["worth"] != "one pass" or r["facts"]["kind"] in ("heavy items", "work grows faster than the data (products, all pairs, tables)")
        for _ in range(14):
            best = max(sorted(allneeds - have), key=lambda a: (len({r["program"] for r in L if r["need"] <= have | {a}} - got), sum(a in r["need"] for r in L)), default=None)
            if best is None: break
            have.add(best); new = {r["program"] for r in L if r["need"] <= have}; fn = [r for r in L if r["need"] <= have]
            print("  + %-48s programs %3d -> %3d   functions %4d   (programs %3d)   stayed functions let through too: %.0f%%" % (best, len(got), len(new), len(fn), progs([r for r in fn if pays(r)]), 100 * sum(r["need"] <= have for r in N) / len(N))); got = new
    # the model: moved or stayed, from the same facts
    A = M + N; y = np.array([r["ported"] for r in A]); g = np.array([r["family"] for r in A]); names = sorted({x for r in A for x in r["facts"]["need"]}) ; kinds = sorted({r["facts"]["kind"] for r in A})
    cols = names + kinds + ["depth", "rank", "ops", "arrays", "written", "rounds", "trip const", "trip array", "sum of floats", "sum of ints", "alias", "levels", "looped", "proved"]
    X = np.array([[x in r["facts"]["need"] for x in names] + [r["facts"]["kind"] == k for k in kinds] + [r["facts"]["depth"], r["facts"]["rank"], r["facts"]["ops"], r["facts"]["arrays"], r["facts"]["written"], r["facts"]["rounds"], r["facts"]["trip"] == "const", r["facts"]["trip"] == "array", r["facts"]["red"] == "float", r["facts"]["red"] == "int", r["facts"]["alias"], r["facts"]["levels"], r["worth"] == "called in a loop", r["facts"]["proved"]] for r in A], float)
    rule = {"provable today": np.array([not r["need"] for r in A]), "with the first 6 rules": None}
    have = set()
    for _ in range(6):
        got = {r["program"] for r in M if r["need"] <= have}; have.add(max(sorted({x for r in M for x in r["need"]} - NEVER - {LOST} - have), key=lambda a: len({r["program"] for r in M if r["need"] <= have | {a}} - got)))
    rule["with the first 6 rules"] = np.array([r["need"] <= have for r in A])
    for title, keep in (("all", np.ones(len(A), bool)), ("without HeCBench and OpenMP_VV", np.array([r["repo"].split("/")[1] not in ("HeCBench", "OpenMP_VV") for r in A]))):
        ix = np.where(keep)[0]; s = np.zeros(len(A))
        for a, b in GroupKFold(5).split(ix, groups=g[ix]):
            a, b = ix[a], ix[b]; w = np.where(y[a], (1 - y[a]).sum() / y[a].sum(), 1); s[b] = HGB(max_iter=150, learning_rate=.06).fit(X[a], y[a], sample_weight=w).predict_proba(X[b])[:, 1]
        print("\n## moved or stayed, %s: %d moved, %d stayed (a fifth)" % (title, y[ix].sum(), (1 - y[ix]).sum())); P = np.array([r["program"] for r in A])
        for n, q in rule.items():
            k = int(q[ix].sum()); top = ix[np.argsort(-s[ix])[:k]]; t = ix[q[ix]]
            print("  %-24s proposes %4d: %4d moved, %3d programs   |  model, as many: %4d moved, %3d programs" % (n, k, y[t].sum(), len(set(P[t[y[t] == 1]])), y[top].sum(), len(set(P[top[y[top] == 1]]))))
        if title == "all":
            q = rule["with the first 6 rules"]; k = int(q.sum()); m = np.zeros(len(A), bool); m[np.argsort(-s)[:k]] = True; only = m & ~q & (y == 1); wrong = q & ~m & (y == 0)
            print("  only the model, rightly: %d functions, needs: %s" % (only.sum(), collections.Counter(x for r, o in zip(A, only) if o for x in r["need"]).most_common(7)))
            print("  rules let through, stayed, model says no: %d: %s" % (wrong.sum(), collections.Counter((r["facts"]["kind"], r["worth"]) for r, o in zip(A, wrong) if o).most_common(5)))
            t = DecisionTreeClassifier(max_depth=4, min_samples_leaf=40, class_weight="balanced").fit(X[q], y[q]); print("  inside what the rules let through, what tells moved from stayed:\n" + export_text(t, feature_names=cols, show_weights=True))


if __name__ == "__main__": main()
