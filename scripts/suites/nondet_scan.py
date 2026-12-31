#!/usr/bin/env python3
"""Find single-file programs that gpucc compiles differently from run to run.

Usage: scripts/suites/nondet_scan.py [N] [--only SUBSTRING]
Takes the llvm_ts.py default file set, compiles every file N times (default 6), one gpucc process
each, and reports the files whose object bytes differ between compiles, with how many of the N
programs printed the gcc -O1 result. Small reproducers for the nondeterminism bug come from here.
"""
import collections, hashlib, os, sys
import common as C
import llvm_ts as L


def scan(ref, W, n):
    rel = ref["file"]
    c, objs = collections.Counter(), collections.Counter()
    for _ in range(n):
        st, _msg = L.attempt(rel, ref, W, 0)
        c[st] += 1
        o = os.path.join(L.tdir(W, rel), "g0.o")
        if st not in ("compile-fail", "crash", "timeout") and os.path.exists(o):
            objs[hashlib.md5(open(o, "rb").read()).hexdigest()] += 1
    return {"file": rel, "outcomes": dict(c), "distinct_objects": len(objs), "lines": sum(1 for _ in open(os.path.join(L.ROOT, rel), "rb"))}


def main():
    args = sys.argv[1:]
    n = int(args[0]) if args and args[0].isdigit() else 6
    only = args[args.index("--only") + 1] if "--only" in args else None
    files, _ = L.collect(["SingleSource/Benchmarks", "SingleSource/UnitTests"])
    if only:
        files = [f for f in files if only in f]
    W = C.workdir("nondet")
    refs = [r for r in C.pmap(lambda f: L.reference(f, W), files) if "skip" not in r]
    res = C.pmap(lambda r: scan(r, W, n), refs, 6)
    multi = [r for r in res if r["distinct_objects"] > 1]
    mixed = [r for r in res if len(r["outcomes"]) > 1]
    md = ["%d files, %d compiles each: %d files gave more than one distinct object, %d gave more than one outcome." % (len(res), n, len(multi), len(mixed)),
          "", "| file | lines | distinct objects | outcomes over %d compiles |" % n, "|---|---:|---:|---|"]
    for r in sorted(multi + [m for m in mixed if m not in multi], key=lambda r: (len(r["outcomes"]) < 2, r["lines"])):
        md.append("| %s | %d | %d | %s |" % (r["file"], r["lines"], r["distinct_objects"], ", ".join("%s %d" % kv for kv in sorted(r["outcomes"].items()))))
    text = "\n".join(md) + "\n"
    print(text)
    C.save("nondet-scan.json", res)
    C.save("nondet-scan.md", text)
    sys.exit(C.finish(0))


if __name__ == "__main__":
    main()
