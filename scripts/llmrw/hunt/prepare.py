#!/usr/bin/env python3
"""Fills sender.py's queue without anybody watching:  prepare.py PROGRAMS.json QUEUE
Runs sweep.py over all programs (QUEUE/sweep.jsonl; what is in there is not run again), takes every function that costs at least 5% of its program's
gcc cycles more than in gcc's build, largest relative gap first, and has prompts.py write one prompt per function and angle."""
import json, os, subprocess, sys
H = os.path.dirname(os.path.abspath(__file__)); units, Q = sys.argv[1:3]; out = Q + "/sweep.jsonl"
subprocess.run([sys.executable, H + "/sweep.py", units, out])
best = []
for l in open(out):
    r = json.loads(l)
    if r.get("ratio", 0) < 1.12 or not r.get("fns") or len(set(r.get("status", [0, 0]))) > 1: continue
    for f, src, a, inc, exc, sym in r["fns"]:
        gap = (a - max(exc, sym)) / (r["gcc"][0] / 1e6)
        if gap >= 0.05 and not f.startswith(("[", "_init")): best.append((gap, r["name"], f))
best.sort(reverse=True); print(len(best), "functions", flush=True)
seen = set(tuple(f.split(".")[1:4]) for d in ("todo", "sent") if os.path.isdir(Q + "/" + d) for f in os.listdir(Q + "/" + d))
n = 200
for angle in "123":
    for gap, prog, fn in best:
        if (prog, fn, angle) in seen or os.path.exists(Q + "/stop"): continue
        n += 1; subprocess.run([sys.executable, H + "/prompts.py", units, Q, str(n), prog + ":" + fn], env=dict(os.environ, ANGLE=angle))
print("prepared", n - 200, flush=True)
