#!/usr/bin/env python3
"""Prompts for sender.py: prompts.py PROGRAMS.json QUEUE ORDER program:function[,function ..] ...   (files are found by themselves)
FACTS.json next to QUEUE/log.jsonl, {function: text}, is added to the prompts."""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import llmrw as L, branchy as B; B.L = L
# one difference per prompt; ANGLE chooses what to look for, and is the attempt's number in the file name
ASK = {"1": "Find ONE step that this compiler's code does in the hot loop and gcc's does not: a load or store that is repeated, a value computed twice, an address, a call, one element at a time instead of several. "
            "Write the function so that this step disappears from the source itself, and begin the `note:` with `left out: ` and its name. If gcc's code does the same steps, answer `verdict: none`.",
       "2": "Look only at what each pass of the hot loop has to WAIT for: a value of the pass before, a load whose address comes from another load, a store that is read back. Find the longest such chain that the source "
            "does not need, and write the loop so that it is shorter or split in independent parts. Begin the `note:` with `chain: ` and name its links. If the source needs all of it, answer `verdict: none`.",
       "3": "Look only at the branches of the hot loop. Which of them is decided the same way in every pass, or asks something that an earlier one has answered, or chooses between two values that could both be computed? "
            "Write the function without that ONE branch, and begin the `note:` with `branch: ` and its condition. If none of them is like that, answer `verdict: none`."}
angle = os.environ.get("ANGLE", "1")
units, Q, order = sys.argv[1:4]; facts = json.load(open(Q + "/facts.json")) if os.path.exists(Q + "/facts.json") else {}
os.makedirs(Q + "/todo", exist_ok=True); n = int(order)
for a in sys.argv[4:]:
    name, fns = a.split(":"); p = B.load_programs(units, [name])[0]
    try:
        for kind in ("gpucc", "gcc3"):
            e = p.build_all(kind)
            if e: raise RuntimeError(e[:200])
        pg, p3 = B.profile_exe(p, "gpucc", "gpucc"), B.profile_exe(p, "gcc3", "gcc3")
    except RuntimeError as x: print(name, "skipped:", str(x)[:200]); continue
    g3 = {re.sub(r"\..*", "", f): v for (f, _), v in p3["fns"].items()}; mc = lambda g, f, k="samples", t="total", i=0: g["cnt"][i] / 1e6 * f[k] / g[t]; top = []
    for (f, src), v in pg["fns"].items():
        ins = B.disasm(pg["exe"], v["lo"], v["hi"]) if v["hi"] and f in fns.split(",") else []; g = g3.get(f)
        top.append(dict(fn=f, file=src, share=100.0 * v["samples"] / pg["total"], instr=len(ins), stack=sum(1 for _, t in ins if "(%rsp)" in t or "(%rbp)" in t), calls=sum(1 for _, t in ins if t.startswith("call")),
                        mcyc=mc(pg, v), mmiss=mc(pg, v, "misses", "mtotal", 2), gcc3_mcyc=mc(p3, g) if g else None, gcc3_mmiss=mc(p3, g, "misses", "mtotal", 2) if g else None))
    prof = dict(gpucc=pg["cnt"], gcc3=p3["cnt"], top=top); by = {r["fn"]: r["file"] for r in top}
    for f in fns.split(","):
        if not by.get(f): print(name, f, "has no samples"); continue
        src = next((t["src"] for t in p.tus if t["src"].endswith("/" + by[f]) or os.path.basename(t["src"]) == os.path.basename(by[f])), None); tg = dict(file=src or by[f], fn=f); p.targets = [dict(tg)]
        try: parts = B.prompt_parts(p, tg, pg, prof)
        except Exception as x: print(name, f, "tool:", str(x)[:100]); continue
        if parts is None or parts[0].count("\n") > 400: print(name, f, "not found as written, or too long"); continue
        g = g3.get(f); k = B.hot_windows(p3, g["lo"], g["hi"], n=2) if g and g["hi"] else ""
        if k: parts = parts[:3] + (parts[3] + "\n\n## The question\n\nBelow is the hottest machine code that gcc -O3 makes of the same function (%.0f million cycles; this compiler's takes %.0f). %s\n\n```\n%s\n```" % (
            p3["cnt"][0] / 1e6 * g["samples"] / p3["total"], next(r["mcyc"] for r in top if r["fn"] == f), ASK[angle], k),)
        tg["file"] = os.path.basename(src); t = B.scrub(B.prompt_text(p, tg, *parts[:3], parts[3] + ("\n\n" + facts[f] if f in facts else "")))
        open("%s/todo/%04d.%s.%s.%s.txt" % (Q, n, name, f, angle), "w").write(t); print("%03d %s %s %d bytes, %.0f M cycles" % (n, name, f, len(t), next(r["mcyc"] for r in top if r["fn"] == f)), flush=True); n += 1
