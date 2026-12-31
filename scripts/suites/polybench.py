#!/usr/bin/env python3
"""PolyBench/C 4.2.1 with gpucc: correctness against gcc -O1, then kernel time against gcc -O1/-O3.

Usage: scripts/suites/polybench.py [--no-time] [--allow-retry] [kernel ...]
Data root: benchmarks/PolyBenchC-4.2.1. Prints two markdown tables; raw data goes to results/suites.

Correctness: -DPOLYBENCH_DUMP_ARRAYS -DSMALL_DATASET, the array dump (stderr) must be byte-identical.
Speed: -DPOLYBENCH_TIME, LARGE_DATASET when gcc -O3 needs under LARGE_LIMIT seconds, else MEDIUM;
the program prints its own kernel time. TIME_JOBS programs are timed at once (default 2).

A kernel that only passes on a later attempt is reported with what the earlier attempts were (wrong
output, compiler crash with its signal, compiler timeout); every gpucc process is logged (common.py),
and the exit status is 3 when one aborted or timed out unless --allow-retry is given, 1 when a kernel
failed.
"""
import hashlib, os, subprocess, sys
import common as C

ROOT = os.path.join(C.BENCH, "PolyBenchC-4.2.1")
LARGE_LIMIT = float(os.environ.get("LARGE_LIMIT", "10"))
TIME_JOBS = int(os.environ.get("TIME_JOBS", "2"))
RUN_TIMEOUT = 900


def kernels():
    out = []
    for line in open(os.path.join(ROOT, "utilities", "benchmark_list")):
        line = line.strip()
        if line:
            out.append(os.path.normpath(os.path.join(ROOT, line)))
    return out


def flags(src, extra):
    return ["-I", os.path.join(ROOT, "utilities"), "-I", os.path.dirname(src)] + extra


def srcs(src):
    return [src, os.path.join(ROOT, "utilities", "polybench.c")]


def correctness(src, W):
    name = os.path.basename(src)[:-2]
    fl = flags(src, ["-DPOLYBENCH_DUMP_ARRAYS", "-DSMALL_DATASET"])
    ref = os.path.join(W, name + ".gcc")
    ok, err = C.gcc_build(srcs(src), ref, fl)
    if not ok:
        return {"name": name, "result": "gcc-fail", "detail": err[-300:]}
    rrc, _, rerr, _ = C.run([ref], 120)
    tries = []
    first = []
    detail = ""
    for attempt in range(C.RETRIES):
        exe = os.path.join(W, "%s.gpu%d" % (name, attempt))
        st, msg = C.gpucc_build(srcs(src), exe, fl, os.path.join(W, "%s.o%d" % (name, attempt)))
        if st != "ok":
            # which kind of failure: the compiler's own record (signal, exit status, times)
            tries.append("compile-" + st if st in ("crash", "timeout") else st)
            detail = msg[-300:]
            first.append("attempt %d: gpucc %s: %s" % (attempt + 1, C.describe(), " ".join(msg.split())[-200:]))
            if st == "fail":
                break
            C.note("retry", what="polybench " + name, attempt=attempt + 1, why="gpucc " + C.describe())
            continue
        rc, _, err, _ = C.run([exe], 120)
        good = rc == rrc and err == rerr
        tries.append("match" if good else ("run-timeout" if rc == 124 else "run-crash" if rc < 0 else "wrong"))
        if good:
            break
        first.append("attempt %d: program %s (exit %d, reference %d)" % (attempt + 1, tries[-1], rc, rrc))
        if attempt + 1 < C.RETRIES:
            C.note("retry", what="polybench " + name, attempt=attempt + 1, why="program " + tries[-1])
    if tries[-1] == "match":
        result = "pass" if len(tries) == 1 else "flaky"
    else:
        result = tries[-1]
    return {"name": name, "result": result, "tries": tries, "detail": detail, "failed_attempts": first}


def kernel_time(exe):
    """Run a -DPOLYBENCH_TIME -DPOLYBENCH_DUMP_ARRAYS binary: (seconds printed on stdout, md5 of the dump)."""
    dump = exe + ".dump"
    with open(dump, "wb") as f:
        try:
            p = subprocess.run([exe], stdout=subprocess.PIPE, stderr=f, stdin=subprocess.DEVNULL, timeout=RUN_TIMEOUT)
        except subprocess.TimeoutExpired:
            return None, None
    h = hashlib.md5()
    with open(dump, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    os.unlink(dump)
    try:
        return (float(p.stdout.split()[-1]) if p.returncode == 0 else None), h.hexdigest()
    except (ValueError, IndexError):
        return None, None


def timing(src, W):
    """The timing binaries also dump their arrays (outside the timed region), so the gpucc result at
    the timing size is checked against gcc -O3; a mismatch is rebuilt up to RETRIES times."""
    name = os.path.basename(src)[:-2]
    r = {"name": name}
    data = "LARGE"
    for ds in ("LARGE", "MEDIUM"):
        fl = flags(src, ["-DPOLYBENCH_TIME", "-D%s_DATASET" % ds])
        e3 = os.path.join(W, "%s.t.O3.%s" % (name, ds))
        C.gcc_build(srcs(src), e3, fl, opt="-O3")
        rc, out, _, wall = C.run([e3], LARGE_LIMIT if ds == "LARGE" else RUN_TIMEOUT)
        data = ds
        if rc == 0:
            break
    r["dataset"] = data
    fl = flags(src, ["-DPOLYBENCH_TIME", "-DPOLYBENCH_DUMP_ARRAYS", "-D%s_DATASET" % data])
    e1 = os.path.join(W, name + ".t.O1")
    C.gcc_build(srcs(src), e1, fl, opt="-O1")
    C.gcc_build(srcs(src), e3, fl, opt="-O3")
    r["gcc_O1"], h1 = kernel_time(e1)
    r["gcc_O3"], h3 = kernel_time(e3)
    r["gpucc"] = None; r["tries"] = []
    for attempt in range(C.RETRIES):
        eg = os.path.join(W, name + ".t.gpu")
        st, msg = C.gpucc_build(srcs(src), eg, fl, os.path.join(W, name + ".t.o"))
        if st != "ok":
            r["tries"].append("compile-" + st if st in ("crash", "timeout") else st)
            C.note("retry", what="polybench timing " + name, attempt=attempt + 1, why="gpucc " + C.describe())
            continue
        t, hg = kernel_time(eg)
        good = t is not None and hg == h3
        r["tries"].append("match" if good else "wrong")
        if not good and attempt + 1 < C.RETRIES:
            C.note("retry", what="polybench timing " + name, attempt=attempt + 1, why="wrong output or no time")
        if good:
            r["gpucc"] = t
            break
    r["gcc_O1_matches_O3"] = h1 == h3
    return r


def fmt(x):
    return "-" if x is None else "%.4f" % x


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    C.need(ROOT, "PolyBench/C")
    ks = [k for k in kernels() if not args or os.path.basename(k)[:-2] in args]
    W = C.workdir("polybench")
    corr = [correctness(k, W) for k in ks]          # gpucc is serialized anyway
    md = ["| kernel | result | attempts |", "|---|---|---|"]
    for r in corr:
        md.append("| %s | %s | %s |" % (r["name"], r["result"], " ".join(r.get("tries", []))))
    n = lambda k: sum(1 for r in corr if r["result"] == k)
    md.append("")
    md.append("Summary: %d kernels, %d pass first time, %d pass after a retry (failed sometimes), %d failed every time."
              % (len(corr), n("pass"), n("flaky"), len(corr) - n("pass") - n("flaky")))
    kinds = {}
    for r in corr:
        for t in r.get("tries", [])[:-1] if r["result"] == "flaky" else []:
            kinds[t] = kinds.get(t, 0) + 1
    if kinds:
        md.append("Failed attempts of the kernels that passed after a retry: " + ", ".join("%d %s" % (v, k) for k, v in sorted(kinds.items()))
                  + " (wrong = the program ran and printed something else; compile-crash / compile-timeout = gpucc itself).")
    for r in corr:
        for line in r.get("failed_attempts", []):
            md.append("- %s, %s" % (r["name"], line))
    out = {"correctness": corr}
    if "--no-time" not in sys.argv:
        tm = C.pmap(lambda k: timing(k, W), ks, TIME_JOBS)
        out["timing"] = tm
        md += ["", "| kernel | dataset | gcc -O1 s | gcc -O3 s | gpucc s | gpucc / gcc -O3 | gpucc / gcc -O1 | gpucc output vs gcc -O3 |", "|---|---|---:|---:|---:|---:|---:|---|"]
        r3 = []; r1 = []
        for r in tm:
            a, b, g = r["gcc_O1"], r["gcc_O3"], r["gpucc"]
            q3 = g / b if g and b else None; q1 = g / a if g and a else None
            if q3: r3.append(q3)
            if q1: r1.append(q1)
            md.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (r["name"], r["dataset"], fmt(a), fmt(b), fmt(g),
                      "-" if q3 is None else "%.2f" % q3, "-" if q1 is None else "%.2f" % q1, " ".join(r["tries"])))
        gm = lambda v: (__import__("math").exp(sum(__import__("math").log(x) for x in v) / len(v))) if v else float("nan")
        md += ["", "Geometric mean of gpucc time over gcc -O3: %.2f; over gcc -O1: %.2f (%d kernels)." % (gm(r3), gm(r1), len(r3))]
    text = "\n".join(md) + "\n"
    print(text)
    C.save("polybench.json", out)
    C.save("polybench.md", text)
    sys.exit(C.finish(0 if all(r["result"] in ("pass", "flaky") for r in corr) else 1))


if __name__ == "__main__":
    main()
