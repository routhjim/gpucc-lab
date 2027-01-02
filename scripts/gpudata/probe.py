#!/usr/bin/env python3
"""Is there a signal in the PORTED label, and do more examples help? A first look, not the study: counts from the syntax tree and boosted trees, families kept whole.
    probe.py examples.jsonl [--test]       (needs tree-sitter, scikit-learn)"""
import collections, json, re, sys, time
import numpy as np, tree_sitter, tree_sitter_cpp
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as AP, roc_auc_score as AUC
from sklearn.model_selection import GroupKFold
P = tree_sitter.Parser(tree_sitter.Language(tree_sitter_cpp.language())); LOOP = {"for_statement", "while_statement", "do_statement"}
KEYS = "loops depth for while tokens assign compound sub sub2 call call_in_loop if if_in_loop ret_in_loop break_ deref field div float_ ptr_params params update opener_const nest_ops math alloc string bitop cast decl".split()


def features(src):
    c = collections.Counter(); names = []; b = src.encode()
    def go(n, d, parent):
        t = n.type
        if t == "compound_statement" and n.parent is not None and n.parent.type in ("compound_statement", "translation_unit") or t.startswith("preproc") or t == "ERROR":      # what a removed directive leaves behind would give the label away
            for x in n.children: go(x, d, parent)
            return
        if n.is_named: names.append(parent + ">" + t)
        if t in LOOP: d += 1; c["loops"] += 1; c["depth"] = max(c["depth"], d); c["for" if t == "for_statement" else "while"] += 1
        w = min(10 ** d, 1000)
        if t == "assignment_expression": c["compound" if n.children[1].type != "=" else "assign"] += 1
        elif t == "subscript_expression": c["sub"] += 1; c["sub2"] += any(x.type == "subscript_expression" for x in n.children[1:] for x in x.children)
        elif t == "call_expression":
            c["call"] += 1; c["call_in_loop"] += d > 0; f = b[n.children[0].start_byte:n.children[0].end_byte].decode(errors="replace")
            c["math"] += bool(re.match(r"(std::)?(exp|log|sin|cos|pow|sqrt|fabs|atan|tan)", f)); c["alloc"] += bool(re.search(r"alloc|free", f))
        elif t == "if_statement": c["if"] += 1; c["if_in_loop"] += d > 0
        elif t == "return_statement": c["ret_in_loop"] += d > 0
        elif t in ("break_statement", "goto_statement"): c["break_"] += d > 0
        elif t == "pointer_expression": c["deref"] += 1
        elif t == "field_expression": c["field"] += 1
        elif t == "binary_expression":
            op = n.children[1].type; c["nest_ops"] += w; c["div"] += op in "/%"; c["bitop"] += op in ("&", "|", "^", "<<", ">>")
        elif t == "parameter_declaration": c["params"] += 1; c["ptr_params"] += b"*" in b[n.start_byte:n.end_byte] or b"[" in b[n.start_byte:n.end_byte]
        elif t == "primitive_type": c["float_"] += b[n.start_byte:n.end_byte] in (b"float", b"double")
        elif t == "update_expression": c["update"] += 1
        elif t == "string_literal": c["string"] += 1
        elif t == "cast_expression": c["cast"] += 1
        elif t == "declaration": c["decl"] += 1
        if n.child_count == 0: c["tokens"] += 1
        for x in n.children: go(x, d, t if n.is_named else parent)
    go(P.parse(b).root_node, 0, ""); bag = collections.Counter(names); bag.update(a + "|" + b_ for a, b_ in zip(names, names[1:]))
    return [c[k] for k in KEYS], bag


def main():
    sys.setrecursionlimit(10000); L = [json.loads(l) for l in open(sys.argv[1])]; L = [r for r in L if r["ported"] >= 0 and r["free"] and r["tokens"] < 3000]
    F = [features(r["src"]) for r in L]; X = np.array([f for f, _ in F], float); y = np.array([r["ported"] for r in L]); g = np.array([r["family"] for r in L]); test = np.array([r["part"] == "test" for r in L]); B = FeatureHasher(1 << 16).transform([{k: np.log1p(v) for k, v in b.items()} for _, b in F])
    hec = np.array(["HeCBench" in r["repo"] for r in L]); toy = np.array([r["family"] in ("ompvv", "openacc-course", "openacc-book", "epcc") for r in L]); rng = np.random.default_rng(1)
    def report(name, y, s): k = int(y.sum()); top = np.argsort(-s)[:k]; print("%-46s AUC %.3f  average precision %.3f (chance %.3f)  right among the first %d: %d" % (name, AUC(y, s), AP(y, s), y.mean(), k, y[top].sum()))
    tr = np.where(~test)[0]; s = np.zeros(len(L)); s2 = np.zeros(len(L)); t0 = time.time()
    for a, b in GroupKFold(5).split(tr, groups=g[tr]):
        a, b = tr[a], tr[b]; w = np.where(y[a], (1 - y[a]).sum() / y[a].sum(), 1); s[b] = HGB(max_iter=200, learning_rate=.06).fit(X[a], y[a], sample_weight=w).predict_proba(X[b])[:, 1]; s2[b] = LogisticRegression(C=.3, max_iter=300, class_weight="balanced").fit(B[a], y[a]).predict_proba(B[b])[:, 1]
    print("%d functions, %d moved, five times trained in %.0f s" % (len(L), y.sum(), time.time() - t0))
    size = X[:, KEYS.index("loops")] * 1.0
    for nm, sc in (("only the number of loops", size), ("boosted trees on 30 counts", s), ("linear on pairs of tree nodes", s2), ("both", s + s2)):
        report(nm + ", unseen families", y[tr], sc[tr]); m = tr[hec[tr]]; report(nm + ", HeCBench only", y[m], sc[m]); m = tr[~toy[tr]]; report(nm + ", without toy tests", y[m], sc[m])
    fam = np.array(sorted(set(g[tr]))); te = np.where(test)[0]
    if "--test" not in sys.argv: return                                          # the held-out part: only once the rules are fixed
    for share in (.06, .12, .25, .5, 1):
        r = []
        for k in range(5 if share < 1 else 1):
            f = set(rng.choice(fam, int(len(fam) * share), replace=False)); a = np.array([i for i in tr if g[i] in f]); w = np.where(y[a], (1 - y[a]).sum() / y[a].sum(), 1); p = HGB(max_iter=200, learning_rate=.06, random_state=k).fit(X[a], y[a], sample_weight=w).predict_proba(X[te])[:, 1]; r.append((y[a].sum(), AUC(y[te], p), AP(y[te], p)))
        print("test part (Rodinia, PolyBench), %4d moved functions in training: AUC %.3f  average precision %.3f (chance %.3f)" % (*np.mean(r, axis=0), y[te].mean()))


if __name__ == "__main__": main()
