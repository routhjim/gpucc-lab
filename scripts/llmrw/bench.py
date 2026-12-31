#!/usr/bin/env python3
"""What the accepted rewrites are worth: each unit that has a sidecar, compiled by gpucc with and
without its rewrites (same compiler, same flags), next to gcc -O3.

  bench.py UNITS.json [unit ...] [--out results.json]

Variants per unit:
  gcc-O3     gcc -O3 (and gcc -O3 -ffast-math when the unit has fp-reassoc rewrites)
  base       gpucc -fvectorize                      [-fvectorize-fp-reassoc when the unit has fp-reassoc rewrites]
  rewritten  the same flags, source from `llmrw.py apply`
  rewritten-novec    gpucc without -fvectorize on the rewritten source (what the rewrite alone does)
  gcc-O3-rewritten   gcc -O3 on the rewritten source (what the rewrite is worth to gcc)

Measured: executed instructions and cycles (user mode; the perf_event launcher named by CNT), wall
time as the minimum of ROUNDS (default 5) pinned runs with all variants alternating under the
timing lock, and the share of the base variant's samples that falls in the rewritten functions
(tests/hip/sampling_prof.c). PolyBench units run -DPOLYBENCH_TIME with the LARGE data set when
gcc -O3 needs less than LARGE_LIMIT seconds (default 4), else MEDIUM; every other unit runs its
own workload.

Environment: as llmrw.py, plus BENCH_MARCH (e.g. znver4: adds the variant gcc-O3-<march>),
BENCH_ONLY_BASE=1 (gcc and `base` only: for measuring a compiler that needs no rewrites),
BENCH_NO_PROF=1 (no sampling run), CNT (launcher printing `CNT instr N cycles N ...` on stderr; without
it no counts), BENCH_CPU (core to pin to, default 5), ROUNDS, LARGE_LIMIT, GPUCC_TIMING_LOCK.
"""
import fcntl, json, os, re, shutil, subprocess, sys, time
import llmrw as L

CPU = os.environ.get("BENCH_CPU", "5")
ROUNDS = int(os.environ.get("ROUNDS", "5"))
LARGE_LIMIT = float(os.environ.get("LARGE_LIMIT", "4"))
CNT = os.environ.get("CNT")
LOCK = os.environ.get("GPUCC_TIMING_LOCK", os.path.join(os.path.expanduser("~"), ".cache", "gpucc-timing.lock"))
MARCH = os.environ.get("BENCH_MARCH")              # also gcc -O3 -march=<this> on the original source
ONLY_BASE = os.environ.get("BENCH_ONLY_BASE") == "1"
NO_PROF = os.environ.get("BENCH_NO_PROF") == "1"
PROF = os.path.join(L.ROOT, "tests", "hip", "sampling_prof.c")


def build_gcc(u, src, fl, exe, opt):
    rc, _, err = L.run([L.GCC] + opt + ["-w"] + u.std + fl + [src] + u.others + ["-o", exe] + u.libs, cwd=u.cwd, env=L.clean_env())
    return "" if rc == 0 else err.decode(errors="replace")[-400:]


def build_gpucc(u, src, fl, exe, vflags, prof=False):
    od = exe + ".objs"
    os.makedirs(od, exist_ok=True)
    objs = []
    for i, s in enumerate([src] + u.others):
        o = os.path.join(od, "%d.o" % i)
        rc, out, err = L.gpucc_run(["-c"] + (vflags if i == 0 else []) + fl + [s, "-o", o], cwd=u.cwd)
        if rc != 0 or not os.path.exists(o):
            return "gpucc rc=%d %s" % (rc, (err + out).decode(errors="replace")[-400:])
        objs.append(o)
    rc, _, err = L.run([L.GCC] + objs + ["-o", exe] + u.libs, cwd=u.cwd, env=L.clean_env())
    if rc == 0 and prof:
        # the profiled copy is compiled without inlining, so that samples carry the function's own name
        pobjs = []
        os.environ["GPUCC_INLINE_SMALL"] = "0"
        try:
            for i, s in enumerate([src] + u.others):
                o = os.path.join(od, "p%d.o" % i)
                L.gpucc_run(["-c"] + (vflags if i == 0 else []) + fl + [s, "-o", o], cwd=u.cwd)
                pobjs.append(o)
        finally:
            del os.environ["GPUCC_INLINE_SMALL"]
        rc, _, err = L.run([L.GCC, "-no-pie", "-O1", PROF] + pobjs + ["-o", exe + ".prof"] + u.libs, cwd=u.cwd, env=L.clean_env())
    return "" if rc == 0 else err.decode(errors="replace")[-400:]


def run_once(u, exe, inp, tag, pre=(), env_extra=None):
    """(rc, stdout, stderr, wall seconds) of one run in a fresh directory."""
    top = u.scratch("bench." + tag)
    shutil.rmtree(top, ignore_errors=True)
    cwd = os.path.join(top, u.d.get("rundir", "."))
    os.makedirs(cwd)
    for name, target in u.d.get("links", {}).items():
        if target == "@rodinia-data":
            d1 = os.environ.get("RODINIA_DATA") or os.path.join(L.BENCH, "gpu-rodinia", "data")
            target = d1 if os.path.isdir(d1) and [x for x in os.listdir(d1) if not x.startswith(".")] else os.path.join(L.BENCH, "rodinia-data")
        os.symlink(os.path.join(L.BENCH, target), os.path.join(top, name))
    for f in u.d.get("copy", []):
        shutil.copy(os.path.join(u.cwd, f), cwd)
    env = L.clean_env()
    env.update(env_extra or {})
    t0 = time.time()
    p = subprocess.run(list(pre) + [exe] + inp.get("args", u.d.get("args", [])), cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    wall = time.time() - t0
    shutil.rmtree(top, ignore_errors=True)
    return p.returncode, p.stdout, p.stderr, wall


def symbols(exe):
    out = subprocess.run(["nm", "-n", "--defined-only", exe], stdout=subprocess.PIPE, env=L.clean_env()).stdout.decode()
    syms = []
    for ln in out.split("\n"):
        w = ln.split()
        if len(w) == 3 and w[1] in "tT":
            syms.append((int(w[0], 16), w[2]))
    return syms


def share_in(exe, samples, names):
    """Fraction of the samples that fall in functions whose name starts with one of `names`."""
    import bisect
    syms = symbols(exe)
    addrs = [a for a, _ in syms]
    hit = tot = 0
    for ln in open(samples):
        try:
            ip = int(ln, 16)
        except ValueError:
            continue
        tot += 1
        i = bisect.bisect_right(addrs, ip) - 1
        if i >= 0 and any(syms[i][1] == n or syms[i][1].startswith(n + "__llmrw") for n in names):
            hit += 1
    return hit / tot if tot else None


def one(u):
    hp = L.hints_path(u)
    if not os.path.exists(hp):
        return None
    ents = L.read_hints(hp)
    reassoc = any(e["fp_reassoc"] for e in ents)
    names = [e["name"] for e in ents]
    r = dict(unit=u.name, functions=names, fp_reassoc=reassoc)
    poly = u.name.startswith("polybench/")
    inp = dict(u.inputs[0])
    if poly:
        inp = dict(name="time", flags=["-DPOLYBENCH_TIME", "-DLARGE_DATASET"])
    fl = u.iflags(inp)
    text, applied, skipped = L.apply_hints(u.abs_src(), hp, reassoc=reassoc)
    patched = u.scratch("bench_" + os.path.basename(u.src))
    open(patched, "w").write(text)
    r["applied"] = applied
    vflags = ["-fvectorize"] + (["-fvectorize-fp-reassoc"] if reassoc else [])
    exes = {}

    def builds(fl):
        errs = []
        exes["gcc-O3"] = u.scratch("b.gccO3")
        errs.append(build_gcc(u, u.src, fl, exes["gcc-O3"], ["-O3"]))
        if MARCH:
            exes["gcc-O3-" + MARCH] = u.scratch("b.gccO3m")
            errs.append(build_gcc(u, u.src, fl, exes["gcc-O3-" + MARCH], ["-O3", "-march=" + MARCH]))
        if ONLY_BASE:      # one gpucc variant only: the original source (BENCH_ONLY_BASE=1)
            exes["base"] = u.scratch("b.base")
            errs.append(build_gpucc(u, u.src, fl, exes["base"], vflags))
            return [e for e in errs if e]
        if reassoc:
            exes["gcc-O3-fast-math"] = u.scratch("b.gccO3fm")
            errs.append(build_gcc(u, u.src, fl, exes["gcc-O3-fast-math"], ["-O3", "-ffast-math"]))
        exes["base"] = u.scratch("b.base")
        errs.append(build_gpucc(u, u.src, fl, exes["base"], vflags, prof=True))
        exes["rewritten"] = u.scratch("b.rw")
        errs.append(build_gpucc(u, patched, fl, exes["rewritten"], vflags, prof=True))
        exes["rewritten-novec"] = u.scratch("b.rwnv")      # the rewrite alone, recognisers off
        errs.append(build_gpucc(u, patched, fl, exes["rewritten-novec"], []))
        exes["gcc-O3-rewritten"] = u.scratch("b.gccO3rw")   # what the rewrite is worth to gcc
        errs.append(build_gcc(u, patched, fl, exes["gcc-O3-rewritten"], ["-O3"]))
        return [e for e in errs if e]
    e = builds(fl)
    if e:
        r["error"] = e[0]; return r
    if poly:
        _, out, _, _ = run_once(u, exes["gcc-O3"], inp, "probe")
        try:
            t = float(out.split()[-1])
        except (ValueError, IndexError):
            t = 0
        r["dataset"] = "LARGE"
        if t > LARGE_LIMIT:
            r["dataset"] = "MEDIUM"
            inp = dict(name="time", flags=["-DPOLYBENCH_TIME", "-DMEDIUM_DATASET"])
            e = builds(u.iflags(inp))
            if e:
                r["error"] = e[0]; return r

    def metric(out, wall):
        if poly:
            try:
                return float(out.split()[-1])
            except (ValueError, IndexError):
                return None
        hot = u.d.get("hot")
        if hot:
            m = re.findall(hot[0], out.decode(errors="replace"))
            if m:
                return sum(float(x) for x in m) * hot[1]
        if u.name == "loops":
            return sum(float(l.split()[-1]) for l in out.decode().split("\n") if l.strip()) / 1000.0
        return wall
    res = {k: dict(time=None, wall=None) for k in exes}
    with open(LOCK, "a") as lf:
        for rnd in range(ROUNDS):
            fcntl.flock(lf, fcntl.LOCK_EX)
            for k, exe in exes.items():
                rc, out, err, wall = run_once(u, exe, inp, k, pre=["taskset", "-c", CPU])
                t = metric(out, wall)
                if rc == 0 and t is not None:
                    res[k]["time"] = t if res[k]["time"] is None else min(res[k]["time"], t)
                    res[k]["wall"] = wall if res[k]["wall"] is None else min(res[k]["wall"], wall)
                if u.name == "loops" and rnd == 0:
                    res[k]["kernels"] = {l.split()[0]: float(l.split()[-1]) for l in out.decode().split("\n") if l.strip()}
                elif u.name == "loops":
                    for l in out.decode().split("\n"):
                        if l.strip():
                            res[k]["kernels"][l.split()[0]] = min(res[k]["kernels"][l.split()[0]], float(l.split()[-1]))
            fcntl.flock(lf, fcntl.LOCK_UN)
    if CNT:
        for k, exe in exes.items():
            rc, out, err, wall = run_once(u, exe, inp, k + ".cnt", pre=["taskset", "-c", CPU, CNT])
            m = re.search(rb"CNT instr (\d+) cycles (\d+)", err)
            if m:
                res[k]["instr"], res[k]["cycles"] = int(m.group(1)), int(m.group(2))
    for k in (() if ONLY_BASE or NO_PROF else ("base", "rewritten")):
        samp = u.scratch("samples." + k)
        run_once(u, exes[k] + ".prof", inp, k + ".prof", pre=["taskset", "-c", CPU], env_extra={"PROF_OUT": samp})
        if os.path.exists(samp):
            res[k]["share_in_rewritten_functions"] = share_in(exes[k] + ".prof", samp, names)
    r["results"] = res
    b, w, g = res["base"]["time"], res.get("rewritten", {}).get("time"), res["gcc-O3"]["time"]
    if b and w and g:
        r["speedup"] = b / w
        r["gap_before"] = b / g
        r["gap_after"] = w / g
        r["gap_closed"] = (b - w) / (b - g) if b > g else None
    return r


def main():
    args = [a for a in sys.argv[1:]]
    out = None
    if "--out" in args:
        i = args.index("--out"); out = args[i + 1]; del args[i:i + 2]
    res = []
    for u in L.load_units(args[0], args[1:]):
        r = one(u)
        if r is None:
            continue
        res.append(r)
        print(json.dumps({k: v for k, v in r.items() if k != "results"}), flush=True)
        if out:
            json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
