#!/usr/bin/env python3
"""Search gpucc's inlining limits (and, for comparison, placement rules and optimizer passes) on a
whole program: zstd 1.5.6 compressing and decompressing. One knob at a time from the current best
setting; the best single change is kept when it gains more than twice the noise (measured in every
step by running the current setting under three labels), and the search repeats from there. Every setting is one gpucc process that compiles all of zstd.

Needs benchmarks/zstd-1.5.6 (scripts/fetch_benchmarks.sh). Run after sourcing the gpucc environment.
"""
import argparse
import glob
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from autotune import KNOBS, OPT2_BITS, OPT2_ALL, Timer, ekey, TimingLock, pinned_run  # noqa: E402

Z = os.path.join(ROOT, "benchmarks", "zstd-1.5.6", "lib")
ZFLAGS = ["-I" + Z, "-I" + Z + "/common", "-DZSTD_DISABLE_ASM", "-DXXH_NAMESPACE=ZSTD_"]
GNUC = ["-D__GNUC__=4", "-D__GNUC_MINOR__=8", "-D__float128=long double", "-D_Float128=long double"]  # as scripts/bench_runtime_hip.py

# knob -> values to try (the default is listed first and is what an unset variable means)
SPACE = {
    "GPUCC_INLINE_MAX_TOKS": [96, 32, 64, 128, 160, 192, 256, 384, 512, 1024],
    "GPUCC_INLINE_LOOPS": [0, 1],
    "GPUCC_INLINE_COLD_TOKS": [96, 32, 64, 192, 512],
    "GPUCC_INLINE_BUDGET": [4096, 256, 1024, 2048, 8192, 16384],
    "GPUCC_INLINE_GROWTH": [4, 1, 2, 3, 5, 6, 7],
    "GPUCC_FUNC_ALIGN": [16, 32, 64],
    "GPUCC_LOOP_ALIGN": [0, 1, 16, 32, 64],     # 1 = "fit": only loops that would lie across a 64-byte line
}


class Zstd:
    def __init__(self, a):
        self.a = a
        self.timer = Timer()
        self.files = sorted(f for f in glob.glob(Z + "/**/*.c", recursive=True) if "/legacy/" not in f)
        self.base_env = {k: v for k, v in os.environ.items() if k not in KNOBS}
        self.exes = {}
        self.text = {}
        os.makedirs(a.work, exist_ok=True)
        self.bench_o = os.path.join(a.work, "zstd_bench.o")
        subprocess.run(["gcc", "-O1", "-w", "-I" + Z, "-c", os.path.join(HERE, "zstd_bench.c"), "-o", self.bench_o], check=True)
        d = os.path.join(a.work, "gcc_O3")
        os.makedirs(d, exist_ok=True)
        self.gcc = os.path.join(d, "exe")
        if not os.path.exists(self.gcc):
            ps = [subprocess.Popen(["gcc", "-O3", "-w", "-std=c99"] + ZFLAGS + ["-c", f, "-o", os.path.join(d, os.path.basename(f)[:-2] + ".o")]) for f in self.files]
            assert all(p.wait() == 0 for p in ps)
            subprocess.run(["gcc", self.bench_o] + sorted(glob.glob(d + "/*.o")) + ["-lpthread", "-o", self.gcc], check=True)
        self.ref = {}

    def build(self, env):
        k = ekey(env)
        if k in self.exes:
            return self.exes[k]
        d = os.path.join(self.a.work, "v" + hashlib.sha1(k.encode()).hexdigest()[:12])
        os.makedirs(d, exist_ok=True)
        for attempt in range(3):
            for o in glob.glob(d + "/*.o"):
                os.remove(o)
            t0 = time.perf_counter()
            subprocess.run(["timeout", "300", self.a.gpucc, "--outdir", d] + ZFLAGS + GNUC + self.files,
                           env={**self.base_env, **{k2: str(v) for k2, v in env.items()}}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.timer.add("compile (gpucc)", time.perf_counter() - t0)
            objs = glob.glob(d + "/*.o")
            if len(objs) == len(self.files) and all(os.path.getsize(o) > 0 for o in objs):   # gpucc leaves an empty object for a file it gave up on
                break
        else:
            self.exes[k] = None
            return None
        self.timer.add("translation units", 0.0, len(self.files))
        t0 = time.perf_counter()
        exe = os.path.join(d, "exe")
        r = subprocess.run(["gcc", self.bench_o] + sorted(glob.glob(d + "/*.o")) + ["-lpthread", "-o", exe], stderr=subprocess.DEVNULL)
        size = sum(int(subprocess.check_output(["size", o], text=True).splitlines()[1].split()[0]) for o in glob.glob(d + "/*.o"))
        self.timer.add("link (gcc/ld)", time.perf_counter() - t0)
        self.exes[k] = exe if r.returncode == 0 else None
        self.text[k] = size
        return self.exes[k]

    def run(self, exe, inp):
        r = pinned_run(self.a.core, [exe] + inp, self.timer, timeout=300)
        p = r.stdout.split() if r else []
        if r is None or r.returncode != 0 or len(p) != 6:
            return None
        col = 2 if self.a.metric == "mcycles" else 4
        return (p[0], p[1]), float(p[col]), float(p[col + 1])

    def measure(self, envs, inp, rounds, seed=1):
        """envs: {label: env}. Returns {label: (compress, decompress) minima, or None if it failed or was wrong}."""
        key = " ".join(inp)
        if key not in self.ref:
            with TimingLock(self.a.lock, self.timer):
                self.ref[key] = self.run(self.gcc, inp)[0]
        exes = {lab: env if isinstance(env, str) else self.build(env) for lab, env in envs.items()}   # a string is a ready program
        res = {lab: ([], []) if exe else None for lab, exe in exes.items()}
        rng = random.Random(seed)
        labs = [lab for lab in exes if exes[lab]]
        outs = []
        with TimingLock(self.a.lock, self.timer):
            for _ in range(rounds):
                rng.shuffle(labs)
                outs += [(lab, self.run(exes[lab], inp)) for lab in labs]
        for lab, out in outs:
            if res[lab] is None:
                continue
            if out is None or out[0] != self.ref[key]:
                res[lab] = None
            else:
                res[lab][0].append(out[1])
                res[lab][1].append(out[2])
        return {lab: (min(v[0]), min(v[1])) if v else None for lab, v in res.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpucc", default=os.environ.get("GPUCC", os.path.join(ROOT, "build-hip", "gpucc")))
    ap.add_argument("--work", default=None)
    ap.add_argument("--out", default=None, help="result JSON file")
    ap.add_argument("--core", default="15")
    ap.add_argument("--lock", default=os.path.expanduser("~/.cache/gpucc-timing.lock"))
    ap.add_argument("--metric", choices=["ms", "mcycles"], default="mcycles")
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--final-rounds", type=int, default=10)
    ap.add_argument("--steps", type=int, default=3, help="at most this many accepted changes")
    ap.add_argument("--noise", type=float, default=0.01)
    ap.add_argument("--passes", action="store_true", help="also try dropping each optimizer pass")
    ap.add_argument("--start", default="", help='setting to start from instead of the default, e.g. "GPUCC_INLINE_MAX_TOKS=384"')
    a = ap.parse_args()
    a.work = a.work or tempfile.mkdtemp(prefix="gpucc-autotune-zstd-")
    unit = {"ms": "ms", "mcycles": "Mcycles"}[a.metric]
    inp_a = ["synthetic", str(4 << 20), "3", "40"]                      # the data of scripts/bench_runtime_hip.py
    inp_b = [os.path.join(ROOT, "benchmarks", "sqlite-amalgamation-3470200", "sqlite3.c"), str(8 << 20), "3", "5"]   # C source text
    inp_c = [inp_b[0], str(8 << 20), "9", "1"]
    zs = Zstd(a)
    t0 = time.perf_counter()

    cur, log = {p.split("=")[0]: int(p.split("=")[1]) for p in a.start.split()}, []
    for step in range(a.steps):
        # The current setting three times over: the spread of the three minima is the noise of this step.
        cand = {"keep": dict(cur), "keep (2)": dict(cur), "keep (3)": dict(cur)}
        for knob, vals in SPACE.items():
            for v in vals:
                env = dict(cur)
                if v == vals[0]:
                    env.pop(knob, None)
                else:
                    env[knob] = v
                if knob == "GPUCC_LOOP_ALIGN" and v != 0 and v != 16:
                    env["GPUCC_FUNC_ALIGN"] = max(64 if v == 1 else v, int(env.get("GPUCC_FUNC_ALIGN", 16)))
                if ekey(env) != ekey(cur):
                    cand[ekey(env) or "(default)"] = env
        if "GPUCC_INLINE_SMALL" not in cur:
            cand["INLINE_SMALL=0"] = {**cur, "GPUCC_INLINE_SMALL": 0}
        if a.passes:
            mask = int(cur.get("GPUCC_OPT2", OPT2_ALL))
            for b in range(len(OPT2_BITS)):
                if mask & (1 << b):
                    cand[f"{ekey(cur)} drop:{OPT2_BITS[b]}".strip()] = {**cur, "GPUCC_OPT2": mask & ~(1 << b)}
        res = zs.measure(cand, inp_b, a.rounds, seed=10 + step)
        keeps = sorted(sum(res[lab]) for lab in ("keep", "keep (2)", "keep (3)"))
        keep, noise = keeps[1], (keeps[2] - keeps[0]) / keeps[0]
        thr = 2.0 * max(noise, a.noise)
        rows = sorted(((sum(v) if v else None, lab) for lab, v in res.items()), key=lambda r: (r[0] is None, r[0]))
        log.append({"from": ekey(cur), "noise": noise, "results": {lab: res[lab] for lab in res}, "text_bytes": {lab: zs.text.get(ekey(cand[lab])) for lab in cand}})
        print(f"\nStep {step + 1}: from [{ekey(cur) or 'default'}], input B (8 MB of C source, level 3), min of {a.rounds} interleaved runs, {unit}. "
              f"The three 'keep' rows are the same binary: their minima differ by {100 * noise:.1f}%; 'vs current' is against their median.")
        print("| setting | compress | decompress | total | vs current | .text KB |\n|---|---:|---:|---:|---:|---:|")
        for tot_, lab in rows:
            kb = zs.text.get(ekey(cand[lab]), 0) // 1024
            if tot_ is None:
                print(f"| {lab} | failed or wrong output | | | | {kb} |")
            else:
                print(f"| {lab} | {res[lab][0]:.0f} | {res[lab][1]:.0f} | {tot_:.0f} | {tot_ / keep:.3f} | {kb} |")
        good = [(t, lab) for t, lab in rows if t is not None and not lab.startswith("keep")]
        if not good or good[0][0] >= keep * (1.0 - thr):
            print(f"no single change gains more than {100 * thr:.1f}%: stop")
            break
        cur = cand[good[0][1]]
        print(f"accepted: {good[0][1]} ({keep / good[0][0]:.3f}x)")

    # confirmation, three inputs; the default is measured under two labels to show the noise
    final = {}
    print(f"\nConfirmation: default against the best found [{ekey(cur) or 'default'}] and gcc -O3, min of {a.final_rounds} interleaved runs, {unit} (compress + decompress)")
    print("| input | gcc -O3 | gpucc default | same binary again | gpucc tuned | speedup | default / gcc | tuned / gcc |\n|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, inp in (("A: 4 MB synthetic, level 3", inp_a), ("B: 8 MB C source, level 3", inp_b), ("C: 8 MB C source, level 9", inp_c)):
        r = zs.measure({"default": {}, "default (2)": {}, "tuned": cur, "gcc": zs.gcc}, inp, a.final_rounds, seed=99)
        gm, d, d2 = sum(r["gcc"]), sum(r["default"]), sum(r["default (2)"])
        t = sum(r["tuned"]) if r["tuned"] else None
        final[name] = {"gcc_O3": gm, "default": d, "default_again": d2, "tuned": t}
        print(f"| {name} | {gm:.0f} | {d:.0f} | {d2:.0f} | {t if t is None else round(t)} | {min(d, d2) / t if t else 0:.3f} | {min(d, d2) / gm:.2f} | {t / gm if t else 0:.2f} |")
    out = {"metric": a.metric, "best": ekey(cur), "steps": log, "final": final, "time": zs.timer.report(),
           "wall_seconds": round(time.perf_counter() - t0, 1)}
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)
    print(f"\nWhere the time went ({out['wall_seconds']} s wall):")
    for k, v in out["time"].items():
        print(f"  {k:22s} {v['seconds']:8.1f} s  {v['count']:5d}x  {100 * v['share']:5.1f}%")


if __name__ == "__main__":
    main()
