#!/usr/bin/env python3
"""collect.py SURVEY.jsonl FEATURES.jsonl SURVEY2.jsonl     features of every function gpu_survey.py found to cost 0.05 s or more, and the survey
with the name of the function each loop is in. PROGRAMS, ROCM as for gpu_survey.py. Then: recognise.py FEATURES.jsonl SURVEY2.jsonl"""
import collections, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..", "suites")]
os.environ.setdefault("FILTER", ""); os.environ.setdefault("EV", "")
import features as F, gpu_survey as G
S = [json.loads(l) for l in open(sys.argv[1])]; P = {p["name"]: p for p in G.programs()}; out = open(sys.argv[2], "w")
for r in S:
    l = [(f, s * r["user"]) for f, s in r.get("fns", []) if f not in ("??", "[libraries]", "init_array") and s * r["user"] >= .05]
    if "TSVC" in r["name"] or not l: continue
    q = F.functions(P[r["name"]]["units"], [f for f, _ in l]); at = []
    for f, s in l:
        if f not in q: print("not found:", r["name"], f); continue
        out.write(json.dumps(dict(prog=r["name"], fn=f, sec=round(s, 3), feat=q[f][0], src=q[f][1])) + "\n"); at.append((f, q[f][1]))
    for h in r.get("loops", []):
        for u in P[r["name"]]["units"]:
            if os.path.basename(u["src"]) != h["file"]: continue
            t = open(u["src"], errors="replace").read()
            for f, src in at:
                i = t.find(src[:400]) if src else -1; a = t.count("\n", 0, i) + 1
                if i >= 0 and a <= h["a"] <= a + src.count("\n"): h["in"] = f
open(sys.argv[3], "w").writelines(json.dumps(r) + "\n" for r in S)
