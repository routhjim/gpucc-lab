#!/usr/bin/env python3
"""The C programs of LLVM's MultiSource as programs of scripts/llmrw (hunt/programs.json is not stored: it is written here).
    LLMRW_TMP=<scratch> suite.py            writes <scratch>/hunt/programs.json and the lists of files it refers to"""
import json, os, re, shlex, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
TMP = os.path.abspath(os.environ["LLMRW_TMP"]); out = os.path.join(TMP, "hunt"); os.makedirs(os.path.join(out, "db"), exist_ok=True)
t = open(os.path.join(ROOT, "scripts", "suites", "multisource.py")).read()
ns = {"__file__": os.path.join(ROOT, "scripts", "suites", "multisource.py")}
argv, sys.argv = sys.argv, ["x"]
exec(compile(t[:t.index("def sh(")], "multisource", "exec"), ns)       # its reader of CMakeLists.txt
sys.argv = argv
MS = ns["MS"]; progs = []
ns["read"](MS + "/CMakeLists.txt", {}, progs)
res = []
for p in progs:
    if not p["src"] or any(not s.endswith(".c") for s in p["src"]): continue
    name = re.sub(r"[^A-Za-z0-9]+", "_", p["name"].replace("Benchmarks/", "").replace("Applications/", "")); w = shlex.split(p["run"]); args, stdin, k = [], None, 0
    while k < len(w):
        if w[k] == "<": stdin = os.path.join(p["dir"], w[k + 1]); k += 2; continue
        if w[k] in (">", "2>"): k += 2; continue
        args.append(w[k]); k += 1
    json.dump([dict(src=s, cwd=p["dir"], flags=p["flags"]) for s in p["src"]], open(os.path.join(out, "db", name + ".json"), "w"))
    res.append(dict(name=name, local=True, db="hunt/db/%s.json" % name, src_dir=p["dir"], libs=["-Wl,-z,muldefs"] + sorted(set(p["ld"] + ["-lm"])), gcc_flags=["-std=gnu89", "-fcommon", "-fpermissive", "-w"], gpucc_flags=["-fpermissive"],
                    inputs=[dict(name="bench", bench=True, sanitize=False, args=args, stdin=stdin, timeout=60)], tol=p["tol"], targets=[]))
S = os.path.join(os.path.dirname(MS), "SingleSource", "Benchmarks")
for d in ("BenchmarkGame", "CoyoteBench", "Dhrystone", "Linpack", "McGill", "Misc", "Shootout", "Stanford"):
    for f in sorted(os.listdir(os.path.join(S, d))):
        if not f.endswith(".c"): continue
        name = "S_" + re.sub(r"[^A-Za-z0-9]+", "_", d + "_" + f[:-2])
        json.dump([dict(src=os.path.join(S, d, f), cwd=os.path.join(S, d), flags=[])], open(os.path.join(out, "db", name + ".json"), "w"))
        res.append(dict(name=name, local=True, db="hunt/db/%s.json" % name, libs=["-lm"], gcc_flags=["-std=gnu89", "-fcommon", "-fpermissive", "-w"], gpucc_flags=["-fpermissive"],
                        inputs=[dict(name="bench", bench=True, sanitize=False, args=[], timeout=60)], tol=0, targets=[]))
json.dump(res, open(os.path.join(out, "programs.json"), "w"), indent=1)
print(len(res), "programs")
