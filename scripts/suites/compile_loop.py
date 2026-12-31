#!/usr/bin/env python3
"""Compile the same files again and again with gpucc and report every run that was not clean.

Usage: scripts/suites/compile_loop.py [--runs N] [--allow-retry] [kernel ...]
Set: the PolyBench/C kernels (benchmarks/PolyBenchC-4.2.1), each compiled N times (default 20) with
the correctness flags of polybench.py, one gpucc process per compile. Nothing is run or linked.

Per kernel: how many compiles were ok / refused / crashed / timed out, and how many different
`.text` sections the ok ones produced (more than one = the generated code is not reproducible).
Every process is logged (common.py: invocations.jsonl); the exit status is 3 when a gpucc process
crashed or timed out unless --allow-retry is given, 1 when code differed between runs.
"""
import hashlib, os, subprocess, sys
import common as C
import polybench as P


def text_hash(obj):
    p = subprocess.run(["objcopy", "-O", "binary", "--only-section=.text", obj, "/dev/stdout"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    return hashlib.md5(p.stdout).hexdigest()[:10] if p.returncode == 0 and p.stdout else "no-text"


def one(src, W, runs):
    name = os.path.basename(src)[:-2]
    fl = P.flags(src, ["-DPOLYBENCH_DUMP_ARRAYS", "-DSMALL_DATASET"])
    r = {"name": name, "ok": 0, "fail": 0, "crash": 0, "timeout": 0, "hashes": {}, "bad": []}
    obj = os.path.join(W, name + ".o")
    for i in range(runs):
        st, msg = C.gpucc_compile(src, obj, fl)
        r[st] += 1
        if st == "ok":
            h = text_hash(obj)
            r["hashes"][h] = r["hashes"].get(h, 0) + 1
        else:
            r["bad"].append("run %d: %s: %s" % (i + 1, C.describe(), " ".join(msg.split())[-300:]))
    return r


def main():
    args = [a for a in sys.argv[1:] if a != "--allow-retry"]
    runs = 20
    if "--runs" in args:
        i = args.index("--runs"); runs = int(args[i + 1]); del args[i:i + 2]
    ks = [k for k in P.kernels() if not args or os.path.basename(k)[:-2] in args]
    W = C.workdir("compile-loop")
    res = C.pmap(lambda k: one(k, W, runs), ks, min(C.JOBS, 4))
    md = ["| kernel | compiles | ok | refused | crashed | timed out | different .text |", "|---|---:|---:|---:|---:|---:|---:|"]
    for r in res:
        md.append("| %s | %d | %d | %d | %d | %d | %d |" % (r["name"], runs, r["ok"], r["fail"], r["crash"], r["timeout"], len(r["hashes"])))
    tot = lambda k: sum(r[k] for r in res)
    varying = [r["name"] for r in res if len(r["hashes"]) > 1]
    md += ["", "Total: %d compiles, %d ok, %d refused, %d crashed, %d timed out; kernels whose code differed between runs: %s."
           % (runs * len(res), tot("ok"), tot("fail"), tot("crash"), tot("timeout"), ", ".join(varying) or "none")]
    for r in res:
        for b in r["bad"]:
            md.append("- %s, %s" % (r["name"], b))
        if len(r["hashes"]) > 1:
            md.append("- %s: .text variants %s" % (r["name"], ", ".join("%s x%d" % kv for kv in sorted(r["hashes"].items()))))
    text = "\n".join(md)
    print(text)
    C.save("compile-loop.json", res)
    C.save("compile-loop.md", text)
    sys.exit(C.finish(1 if varying else 0))


if __name__ == "__main__":
    main()
