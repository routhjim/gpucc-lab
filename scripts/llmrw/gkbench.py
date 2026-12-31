#!/usr/bin/env python3
"""gkbench: wall time of a unit's function with and without its GPU kernels (docs/llm-gpu-kernels.md).

    gkbench.py UNITS.json [unit ...] --out bench.json [--rounds 5]

Per unit and size, one program per variant, each calling the function `reps` times on the same
data and printing the time of every call:

    gcc-O3, gcc-znver4, gpucc, gpucc-vec       the original source
    gk-timeloop, gk-sweep                      gpucc -fgpu-kernels=<the unit's sidecar>

A size under another preprocessor configuration than the ones `llmgk.py check` verified gets
its sidecar entry the way `llmgk.py addkey` makes one, in a scratch copy, and the result of every
variant (a hash over all arrays after the last call) must agree with gcc -O3's or the size is
reported as failed. GPU variants run with the thresholds off (GPUCC_OFFLOAD_KMIN=1,
GPUCC_OFFLOAD_MIN_FIRST=1), so that the table shows where the crossover is.

A round runs every variant once, in turn, the CPU variants pinned (BENCH_CPU, default 3) and the
GPU variants not (BENCH_GPU_PIN to pin them), holding the machine's GPU lock and timing lock (GPUCC_GPU_LOCK, GPUCC_TIMING_LOCK); no program may run longer than BENCH_LIMIT
seconds (default 40; a variant that does is reported as failed for that size). Reported: first call of a process (for the GPU
variants that includes starting HIP and loading the kernel), and the minimum over all rounds of
the later calls; for the GPU variants also the split of that best call into copy to the device,
kernel, copy back.
"""
import argparse, fcntl, json, os, re, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import llmgk as K  # noqa: E402

CPU = int(os.environ.get("BENCH_CPU", "3"))
LIMIT = int(os.environ.get("BENCH_LIMIT", "40"))   # seconds one program may run
HOLD = float(os.environ.get("BENCH_HOLD", "8"))    # seconds after which the locks are given up between two programs
GPU_PIN = os.environ.get("BENCH_GPU_PIN", "")      # CPUs for the GPU variants (default: not pinned)
TLOCK = os.environ.get("GPUCC_TIMING_LOCK", os.path.expanduser("~/.cache/gpucc-timing.lock"))

BENCH_MAIN = r'''
extern long syscall(long, ...); extern int atoi(const char*); extern int printf(const char*, ...);
static double gk_now(void) { long t[2]; syscall(228L /* clock_gettime */, 1L /* CLOCK_MONOTONIC */, t); return t[0] * 1e3 + t[1] / 1e6; }
int main(int gk_argc, char** gk_argv) {
    int gk_reps = gk_argc > 1 ? atoi(gk_argv[1]) : 3, gk_r, ds = 0, ci = 0;
    unsigned long gk_h = 1469598103934665603ul;
    %(case)s
    %(alloc)s
    for (gk_r = 0; gk_r < gk_reps; gk_r++) {
        gk_s = 0x9e3779b97f4a7c15ul;
        %(fill)s
        gk_mark(gk_r, 0);
        double gk_t0 = gk_now();
        %(call)s
        printf("call %%d %%.4f\n", gk_r, gk_now() - gk_t0);
    }
    %(hash)s
    printf("hash %%016lx\n", gk_h);
    (void)ds; (void)ci;
    return 0;
}
'''


def bench_text(u, case):
    al, fi, ha = [], [], []
    for a in u.arrays:
        kind = a.get("kind") or K.KINDS[a["type"]]
        lo, hi = a.get("range", [0, 100])
        al.append("long gk_n_%s = (long)(%s) * (long)sizeof(%s); %s* %s = malloc((unsigned long)gk_n_%s + 64); if (!%s) return 9;"
                  % (a["name"], a["count"], a["type"], a["type"], a["name"], a["name"], a["name"]))
        fi.append("gk_fill(%s, gk_n_%s, %d, 0, %d, %d);" % (a["name"], a["name"], K.KIND_CODE[kind], lo, hi))
        ha.append("{ long gk_i; const unsigned char* gk_p = (const unsigned char*)%s; for (gk_i = 0; gk_i < gk_n_%s; gk_i++) { gk_h ^= gk_p[gk_i]; gk_h *= 1099511628211ul; } }" % (a["name"], a["name"]))
    if u.d.get("post_fill"):
        fi.append(u.d["post_fill"])
    return K.HARNESS_HEAD + u.d.get("decls", "") + BENCH_MAIN % {"case": case, "alloc": "\n    ".join(al), "fill": "\n        ".join(fi),
                                                                "call": u.d["call"], "hash": "\n    ".join(ha)}


def lock(path):
    if not path:
        return None
    f = open(path, "a")
    fcntl.flock(f, fcntl.LOCK_EX)
    return f


def parse(out, err):
    calls = [float(m.group(1)) for m in re.finditer(r"call \d+ ([\d.]+)", out)]
    m = re.search(r"hash (\w+)", out)
    # per call: sums of the run-time library's three phases, and how many kernel calls ran / were refused
    per, cur = [], None
    for line in err.splitlines():
        if line.startswith("gk-case"):
            cur = {"in": 0.0, "k": 0.0, "out": 0.0, "ran": 0, "refused": 0}
            per.append(cur)
        elif cur is not None:
            t = re.search(r"kernel timing.*: to GPU ([\d.]+) ms, compute ([\d.]+) ms, back ([\d.]+) ms", line)
            if t:
                cur["in"] += float(t.group(1)); cur["k"] += float(t.group(2)); cur["out"] += float(t.group(3))
            elif "ran on the GPU" in line:
                cur["ran"] += 1
            elif "gpucc-offload: kernel" in line:
                cur["refused"] += 1
    return calls, (m.group(1) if m else None), per


def bench_unit(u, rounds, log):
    spec = u.d.get("bench")
    if not spec:
        return None
    res = {"unit": u.name, "function": u.fn, "sizes": []}
    hints = {v: K.read_hints(K.hints_path(u, None if v == "default" else v)) for v in ("default", "sweep")}
    default_variant = hints["default"][0]["variant"] if hints["default"] else None
    for sz in spec["sizes"]:
        flags = [f.format(**sz) for f in spec.get("flags", [])]
        case = spec["case"].format(**sz)
        label = spec["label"].format(**sz)
        tag = "b_" + re.sub(r"\W", "_", label)
        w = u.scratch(tag + ".c")
        open(w, "w").write(K.wrapped_source(u) + bench_text(u, case))
        fl = u.flags + flags
        b = {"w": w, "fl": fl}
        exes, notes = {}, []
        for name, cmd in (("gcc-O3", [K.GCC, "-O3", "-w"]), ("gcc-znver4", [K.GCC, "-O3", "-march=znver4", "-w"])):
            exe = u.scratch(tag + "." + name)
            rc, _, err = K.run(cmd + fl + [w] + u.others + ["-o", exe] + u.libs, cwd=u.cwd, env=K.clean_env())
            if rc == 0:
                exes[name] = exe
            else:
                notes.append("%s: build failed" % name)
        keyline = None
        for name, extra in (("gpucc", ["-fgpu-kernels-keys"]), ("gpucc-vec", ["-fvectorize"])):
            exe = u.scratch(tag + "." + name)
            if os.path.exists(exe):
                os.remove(exe)
            rc, _, err = K.gpucc_run(extra + fl + [w] + u.others + ["-o", exe] + u.libs, cwd=u.cwd)
            if rc == 0 and os.path.exists(exe):
                exes[name] = exe
                m = re.search(r"gpu-kernels: input \d+: fn %s ppkey=([0-9a-f]+)" % re.escape(u.fn), err.decode(errors="replace"))
                keyline = keyline or (m.group(1) if m else None)
            else:
                notes.append("%s: build failed" % name)
        for v in ("default", "sweep"):
            ents = hints[v]
            if not ents or not keyline:
                continue
            name = "gk-" + ents[0]["variant"]
            b["pp_fn"] = K.pp_function_of(u, w, fl)
            texts = [K.texts(u, b, e["fields"])[0] for e in ents]
            trial = u.scratch(tag + "." + name + ".gpucc-hints")
            K.entries_file(trial, [(u.fn, e["id"], int(e["nest"]), [keyline], t.replace("@GKDIR@", u.dir), None) for e, t in zip(ents, texts)])
            exe = u.scratch(tag + "." + name)
            if os.path.exists(exe):
                os.remove(exe)
            rc, _, err = K.gpucc_run(["-fgpu-offload-report", "-fgpu-kernels=" + trial] + fl + [w] + u.others + ["-o", exe] + u.libs, cwd=u.cwd)
            n = len(re.findall(r"gpu-kernels: input \d+: kernel ", err.decode(errors="replace")))
            if rc == 0 and os.path.exists(exe) and n == len(ents):
                exes[name] = exe
            else:
                notes.append("%s: build failed or entries not applied (%d of %d)" % (name, n, len(ents)))
        reps = sz.get("reps", spec.get("reps", 3))
        rec = {"label": label, "size": sz, "variants": {}, "notes": notes}
        data = {n: {"first": [], "steady": [], "best": None, "hash": None} for n in exes}
        for rnd in range(rounds):
            # Both locks for the whole round: a gpucc compile running beside a timing would disturb
            # it, and waiting for the locks once per program made a round take minutes on a busy
            # machine. Every program is bounded (BENCH_LIMIT), so the round is too.
            g, t = lock(K.LOCK), lock(TLOCK)
            held = time.time()
            try:
                for name, exe in exes.items():
                    gk = name.startswith("gk-")
                    d = data[name]
                    if d.get("failed"):
                        continue
                    if time.time() - held > HOLD:      # let the others in between two programs
                        t.close(); g.close()
                        time.sleep(1.0)                # (flock is not a queue: without the pause this process wins again)
                        g, t = lock(K.LOCK), lock(TLOCK)
                        held = time.time()
                    env = K.clean_env({"GPUCC_OFFLOAD_KMIN": "1", "GPUCC_OFFLOAD_MIN_FIRST": "1", "GPUCC_OFFLOAD_VERBOSE": "2"} if gk else None)
                    # The GPU variants are not pinned: pinned to one or two CPUs, the HIP runtime of this
                    # machine now and then aborts or hangs while it starts (docs/llm-gpu-kernels.md).
                    cmd = ["timeout", "-k", "5", str(LIMIT)] + ([] if gk and not GPU_PIN else ["taskset", "-c", GPU_PIN if gk else str(CPU)]) + [exe, str(reps)]
                    for attempt in range(3 if gk else 1):
                        rc, out, err = K.run(cmd, env=env, timeout=LIMIT + 30)
                        calls, h, per = parse(out.decode(errors="replace"), err.decode(errors="replace"))
                        if rc == 0 and len(calls) == reps:
                            break
                        d["crashes"] = d.get("crashes", 0) + 1
                        d.setdefault("crash_status", []).append(rc)
                    d["runs"] = d.get("runs", 0) + 1
                    if rc or len(calls) != reps:
                        d["failed"] = "status %d" % rc
                        continue
                    d["hash"] = h if d["hash"] in (None, h) else "UNSTABLE"
                    d["first"].append(calls[0])
                    if reps > 1:
                        i = min(range(1, reps), key=lambda k: calls[k])
                        d["steady"].append(calls[i])
                        if gk and (d["best"] is None or calls[i] < d["best"]["ms"]):
                            d["best"] = dict(per[i], ms=calls[i]) if i < len(per) else None
                        if gk and per:
                            d["first_split"] = per[0]
            finally:
                if t: t.close()
                if g: g.close()
            time.sleep(1.0)
        ref = data.get("gcc-O3", {}).get("hash")
        for name, d in data.items():
            v = {"first_ms": min(d["first"]) if d["first"] else None, "steady_ms": min(d["steady"]) if d["steady"] else None,
                 "same_result": d["hash"] == ref and ref is not None}
            if d.get("failed"):
                v["failed"] = d["failed"]
            if d.get("crashes"):
                v["crashes"] = d["crashes"]; v["crash_status"] = d["crash_status"]
            v["runs"] = d.get("runs", 0)
            if d["best"]:
                v.update(copy_in_ms=d["best"]["in"], kernel_ms=d["best"]["k"], copy_out_ms=d["best"]["out"], gpu_calls=d["best"]["ran"], refused=d["best"]["refused"])
            rec["variants"][name] = v
        res["sizes"].append(rec)
        log("%-20s %-14s " % (u.name, label) + "  ".join("%s %s%s" % (n, ("%.3f" % v["steady_ms"]) if v["steady_ms"] is not None else "-", "" if v["same_result"] else "(!)")
                                                          for n, v in rec["variants"].items()))
    res["default_variant"] = default_variant
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("units"); ap.add_argument("names", nargs="*")
    ap.add_argument("--out", required=True); ap.add_argument("--rounds", type=int, default=5)
    a = ap.parse_args()
    os.makedirs(K.TMP, exist_ok=True)
    allres = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for u in K.load_units(a.units, a.names):
        r = bench_unit(u, a.rounds, lambda s: print(s, flush=True))
        if r:
            allres[u.name] = r
            json.dump(allres, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
