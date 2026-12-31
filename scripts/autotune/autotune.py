#!/usr/bin/env python3
"""Measurement-driven tuning for gpucc: build many variants of the hot code, time each on this
machine, keep the fastest. See README.md in this directory and docs/autotune.md.

A project is a directory with driver.c and one C file per kernel (kernels/ here). The driver
prints one line per kernel: name (the kernel's file stem), checksum, milliseconds. A variant is a
kernel object compiled under a set of gpucc environment knobs; a program is the driver plus one
variant of every kernel. Variants whose checksum differs from the gcc reference are rejected.

Run after `. ~/.config/gpucc/env.sh` (or whatever puts the gpucc toolchain in the environment).
"""
import argparse
import fcntl
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
KNOBS = ("GPUCC_FUNC_ALIGN", "GPUCC_FUNC_PAD", "GPUCC_LOOP_ALIGN", "GPUCC_OPT2", "GPUCC_INLINE_SMALL",
         "GPUCC_INLINE_MAX_TOKS", "GPUCC_INLINE_LOOPS", "GPUCC_INLINE_COLD_TOKS", "GPUCC_INLINE_BUDGET",
         "GPUCC_INLINE_GROWTH")
OPT2_BITS = ["push/pop", "copy propagation", "dead code", "jump-to-next", "narrowing", "loop inversion",
             "indexed addressing", "XMM copy cleanup", "branch threading", "if-conversion",
             "return-value registers", "rotates"]
UNIT = "ms"                  # set from --metric
OPT2_ALL = 0xFFFFFFFF        # the compiler's default mask: every pass on. The search drops the twelve passes named
                             # above one at a time; the passes of the higher bits (docs/daemon.md) stay on.
INPUTS = {                   # driver arguments: N M W NB seed
    "A": [],                                              # 2^20 elements: arrays of 1 to 8 MB
    "B": ["131072", "128", "384", "512", "777"],          # an eighth of that, other data: fits the 1 MB L2
}


def ekey(env):
    """Canonical text of a knob setting: '' is the compiler's default."""
    return " ".join(f"{k[6:]}={env[k]}" for k in sorted(env))


class Timer:
    def __init__(self):
        self.t = {}
        self.n = {}

    def add(self, what, dt, count=1):
        self.t[what] = self.t.get(what, 0.0) + dt
        self.n[what] = self.n.get(what, 0) + count

    def report(self):
        tot = sum(self.t.values()) or 1.0
        return {k: {"seconds": round(v, 2), "count": self.n[k], "share": round(v / tot, 3)} for k, v in self.t.items()}


class TimingLock:
    """The machine-wide timing lock: the flock(2) lock that `flock <lockfile> <cmd>` takes, so that two
    timing runs never overlap. Held for all rounds of one measurement: other jobs hold it for whole
    benchmark scripts, and taking it run by run leaves a search waiting behind each of them, run after run."""
    def __init__(self, path, timer):
        self.path, self.timer = path, timer

    def __enter__(self):
        t0 = time.perf_counter()
        self.f = open(self.path, "a")
        fcntl.flock(self.f, fcntl.LOCK_EX)
        self.timer.add("wait for timing lock", time.perf_counter() - t0)

    def __exit__(self, *exc):
        self.f.close()


def pinned_run(core, cmd, timer, timeout=600):
    """Run cmd pinned to one core (call with the timing lock held)."""
    t0 = time.perf_counter()
    try:
        r = subprocess.run(["taskset", "-c", str(core)] + cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        r = None
    timer.add("run (timing)", time.perf_counter() - t0)
    return r


class Project:
    def __init__(self, src, work, gpucc, core, lock, metric="ms", verbose=False):
        self.src, self.work, self.gpucc, self.core, self.lock, self.verbose = src, work, gpucc, str(core), lock, verbose
        self.col = {"ms": 0, "mcycles": 1}[metric]   # which of the driver's two measurements counts
        self.kernels = sorted(f[:-2] for f in os.listdir(src) if f.endswith(".c") and f != "driver.c")
        self.timer = Timer()
        self.objs = {}       # (stem, ekey) -> object path
        self.exes = {}       # config key -> exe path
        self.ref = {}        # input name -> {kernel: checksum}
        self.base_env = {k: v for k, v in os.environ.items() if k not in KNOBS}
        os.makedirs(work, exist_ok=True)
        os.makedirs(os.path.dirname(lock) or ".", exist_ok=True)

    # ---- compiling: one gpucc process per distinct knob setting, all files that need it in one batch
    def compile(self, wanted):
        """wanted: iterable of (stem, env dict). Compiles what is missing."""
        groups = {}
        for stem, env in wanted:
            k = ekey(env)
            if (stem, k) not in self.objs:
                groups.setdefault(k, (env, set()))[1].add(stem)
        for k, (env, stems) in groups.items():
            d = os.path.join(self.work, "obj", hashlib.sha1(k.encode()).hexdigest()[:12])
            os.makedirs(d, exist_ok=True)
            files = [os.path.join(self.src, s + ".c") for s in sorted(stems)]
            cmd = ["timeout", "120", self.gpucc, "--outdir", d, "-I" + self.src] + files
            for attempt in range(3):   # gpucc occasionally aborts when the GPU is contended; retry
                for s in stems:
                    p = os.path.join(d, s + ".o")
                    if os.path.exists(p):
                        os.remove(p)
                t0 = time.perf_counter()
                r = subprocess.run(cmd, env={**self.base_env, **env}, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
                self.timer.add("compile (gpucc)", time.perf_counter() - t0)
                if all(os.path.exists(os.path.join(d, s + ".o")) for s in stems):
                    break
            else:
                sys.exit(f"gpucc failed three times for [{k}]:\n{r.stderr[-2000:]}")
            self.timer.add("translation units", 0.0, len(stems))
            for s in stems:
                self.objs[(s, k)] = os.path.join(d, s + ".o")

    def link(self, config, name=None):
        """config: {kernel: env}; kernels not named get the default. Returns the program path."""
        full = {k: config.get(k, {}) for k in self.kernels}
        key = ";".join(f"{k}:{ekey(e)}" for k, e in sorted(full.items()))
        if key in self.exes:
            return self.exes[key]
        self.compile(list(full.items()))
        exe = os.path.join(self.work, "exe", name or hashlib.sha1(key.encode()).hexdigest()[:12])
        os.makedirs(os.path.dirname(exe), exist_ok=True)
        t0 = time.perf_counter()
        subprocess.run(["gcc", self.driver()] + [self.objs[(k, ekey(full[k]))] for k in self.kernels] +
                       ["-lm", "-o", exe], check=True, stderr=subprocess.DEVNULL)
        self.timer.add("link (gcc/ld)", time.perf_counter() - t0)
        self.exes[key] = exe
        return exe

    def driver(self):
        """The driver only times and checks; it is built once with gcc and shared by every program."""
        o = os.path.join(self.work, "obj", "driver.o")
        if not os.path.exists(o):
            os.makedirs(os.path.dirname(o), exist_ok=True)
            subprocess.run(["gcc", "-O1", "-w", "-c", os.path.join(self.src, "driver.c"), "-o", o], check=True)
        return o

    def gcc_exe(self, name, flags):
        exe = os.path.join(self.work, "exe", name)
        if not os.path.exists(exe):
            d = os.path.join(self.work, "obj", name)
            os.makedirs(d, exist_ok=True)
            os.makedirs(os.path.dirname(exe), exist_ok=True)
            objs = [self.driver()]
            for s in self.kernels:   # one file at a time, like the gpucc build: no cross-file inlining
                objs.append(os.path.join(d, s + ".o"))
                subprocess.run(["gcc", "-w"] + flags + ["-c", os.path.join(self.src, s + ".c"), "-o", objs[-1]], check=True)
            subprocess.run(["gcc"] + objs + ["-lm", "-o", exe], check=True)
        return exe

    # ---- running
    def run_once(self, exe, args):
        r = pinned_run(self.core, [exe] + args, self.timer)
        if r is None:
            return {}
        out = {}
        for line in r.stdout.splitlines():
            p = line.split()
            if len(p) == 4:
                out[p[0]] = (p[1], float(p[2 + self.col]))
        return out if r.returncode == 0 else {}

    def reference(self, inp):
        if inp not in self.ref:
            exe = self.gcc_exe("gcc_ref", ["-O1", "-ffp-contract=off"])
            with TimingLock(self.lock, self.timer):
                out = self.run_once(exe, INPUTS[inp])
            assert set(out) == set(self.kernels), f"driver output does not name every kernel: {sorted(out)}"
            self.ref[inp] = {k: v[0] for k, v in out.items()}
        return self.ref[inp]

    def measure(self, exes, inp="A", rounds=5, seed=1):
        """exes: {label: path}. Every round runs every program once, in a new random order.
        Returns {label: {kernel: [ms per round] or None when a checksum was wrong}}."""
        ref = self.reference(inp)
        res = {lab: {k: [] for k in self.kernels} for lab in exes}
        rng = random.Random(seed)
        labs = list(exes)
        with TimingLock(self.lock, self.timer):
            for rd in range(rounds):
                rng.shuffle(labs)
                for lab in labs:
                    out = self.run_once(exes[lab], INPUTS[inp])
                    for k in self.kernels:
                        if res[lab][k] is None:
                            continue
                        if k not in out or out[k][0] != ref[k]:
                            res[lab][k] = None
                        else:
                            res[lab][k].append(out[k][1])
                if self.verbose:
                    print(f"  round {rd + 1}/{rounds} done ({len(labs)} programs)", file=sys.stderr, flush=True)
        return res

    # ---- where did the loops land
    def loops(self, exe):
        """{kernel: (head address of the innermost loop, its length in bytes)} from the linked program.
        A loop is a backward jump; the innermost one is the shortest."""
        t0 = time.perf_counter()
        owner = {}
        for k in self.kernels:
            src_obj = [p for (s, _), p in self.objs.items() if s == k][0]
            for line in subprocess.check_output(["nm", "--defined-only", src_obj], text=True).splitlines():
                p = line.split()
                if len(p) == 3 and p[1] == "T":
                    owner[p[2]] = k
        dis = subprocess.check_output(["objdump", "-d", "--no-show-raw-insn", exe], text=True)
        out, cur, prev = {}, None, None
        for line in dis.splitlines():
            m = re.match(r"^[0-9a-f]+ <(\w+)>:", line)
            if m:
                cur, prev = owner.get(m.group(1)), None
                continue
            m = re.match(r"^\s*([0-9a-f]+):\s+(\S+)\s*(.*)", line)
            if not m or cur is None:
                continue
            addr = int(m.group(1), 16)
            if prev is not None:   # prev = (addr of a jump, its target): this line gives the jump's end
                jaddr, tgt = prev
                if tgt <= jaddr and (cur not in out or addr - tgt < out[cur][1]):
                    out[cur] = (tgt, addr - tgt)
                prev = None
            if m.group(2).startswith("j"):
                t = re.match(r"([0-9a-f]+) <", m.group(3))
                if t:
                    prev = (addr, int(t.group(1), 16))
        self.timer.add("analysis (objdump)", time.perf_counter() - t0)
        return out


def best(xs):
    return min(xs) if xs else None


def fmt(x, nd=1):
    return "rejected" if x is None else f"{x:.{nd}f}"


def lines_touched(head, length):
    return (head + length - 1) // 64 - head // 64 + 1


# ============================================================ experiments
def exp_noise(P, a):
    """The same program, copied four times and measured as if the copies were four variants."""
    exe = P.link({})
    exes = {}
    for i in range(4):
        exes[f"copy{i}"] = exe + f".copy{i}"
        shutil.copy2(exe, exes[f"copy{i}"])
    res = P.measure(exes, "A", a.rounds * 2)
    rows = {}
    for k in P.kernels:
        mins = [min(res[c][k][:a.rounds]) for c in exes] + [min(res[c][k][a.rounds:]) for c in exes]
        allr = sorted(x for c in exes for x in res[c][k])
        rows[k] = {"min_ms": min(mins), "spread_of_minima": (max(mins) - min(mins)) / min(mins),
                   "median_over_min": allr[len(allr) // 2] / allr[0], "max_over_min": allr[-1] / allr[0]}
    print(f"\nNoise: one unchanged binary, 8 groups of {a.rounds} interleaved runs. 'spread' = largest minus smallest group minimum.")
    print(f"| kernel | best {UNIT} | spread of group minima | median run / best | worst run / best |\n|---|---:|---:|---:|---:|")
    for k, r in rows.items():
        print(f"| {k} | {r['min_ms']:.1f} | {100 * r['spread_of_minima']:.1f}% | {r['median_over_min']:.3f} | {r['max_over_min']:.2f} |")
    return {"rounds": a.rounds, "kernels": rows}


def exp_placement(P, a):
    """Every start offset of the function within a 64-byte line, and three loop-alignment rules."""
    variants = {"default": {}}
    for pad in range(0, 64, a.pad_step):
        variants[f"pad{pad}"] = {"GPUCC_FUNC_ALIGN": "64", "GPUCC_FUNC_PAD": str(pad)}
    for la in (16, 32, 64):
        variants[f"loop{la}"] = {"GPUCC_FUNC_ALIGN": "64", "GPUCC_LOOP_ALIGN": str(la)}
    exes = {lab: P.link({k: env for k in P.kernels}) for lab, env in variants.items()}
    res = P.measure(exes, "A", a.rounds)
    where = {lab: P.loops(exe) for lab, exe in exes.items()}
    out = {"rounds": a.rounds, "variants": {lab: ekey(e) for lab, e in variants.items()}, "kernels": {}}
    print(f"\nPlacement: min of {a.rounds} interleaved runs per variant, {UNIT}. 'head' = address of the innermost loop mod 64, +length in bytes.")
    print("| kernel | default (head) | best offset (head) | worst offset (head) | worst / best | loop16 | loop32 | loop64 |\n|---|---:|---:|---:|---:|---:|---:|---:|")
    for k in P.kernels:
        t = {lab: best(res[lab][k]) if res[lab][k] else None for lab in variants}
        pads = {lab: v for lab, v in t.items() if lab.startswith("pad") and v is not None}
        b, w = min(pads, key=pads.get), max(pads, key=pads.get)

        def hd(lab):
            h = where[lab].get(k)
            return f"{h[0] % 64}+{h[1]}" if h else "?"
        out["kernels"][k] = {"ms": t, "best": b, "worst": w, "spread": pads[w] / pads[b],
                             "loop": {lab: where[lab].get(k) for lab in variants}}
        print(f"| {k} | {fmt(t['default'])} ({hd('default')}) | {b[3:]}: {pads[b]:.1f} ({hd(b)}) | {w[3:]}: {pads[w]:.1f} ({hd(w)}) | "
              f"{pads[w] / pads[b]:.2f} | {fmt(t['loop16'])} | {fmt(t['loop32'])} | {fmt(t['loop64'])} |")
    return out


def exp_opt2(P, a):
    """Greedy drop-one search over the optimizer's pass mask, per kernel. A mask is scored at the best
    of several placements, so that a pass is neither credited nor blamed for moving a loop."""
    pads = [int(x) for x in a.opt2_pads.split(",")]
    noise = a.noise

    def score(masks_by_label):
        """masks_by_label: {label: {kernel: mask}} -> {label: {kernel: best ms over pads or None}}"""
        exes = {}
        for lab, masks in masks_by_label.items():
            for pad in pads:
                cfg = {k: {"GPUCC_FUNC_ALIGN": "64", "GPUCC_FUNC_PAD": str(pad), **({} if m == OPT2_ALL else {"GPUCC_OPT2": str(m)})}
                       for k, m in masks.items()}
                exes[(lab, pad)] = P.link(cfg)
        res = P.measure(exes, "A", a.rounds)
        sc = {}
        for lab, masks in masks_by_label.items():
            sc[lab] = {}
            for k in masks:
                ts = [res[(lab, pad)][k] for pad in pads]
                sc[lab][k] = None if any(t is None for t in ts) else min(min(t) for t in ts)
        return sc

    cur = {k: OPT2_ALL for k in P.kernels}
    active = set(P.kernels)
    log = {k: [] for k in P.kernels}
    base = None
    for rnd in range(a.opt2_rounds):
        if not active:
            break
        cand = {"keep": {k: cur[k] for k in active}}
        for b in range(len(OPT2_BITS)):
            ks = {k: cur[k] & ~(1 << b) for k in active if cur[k] & (1 << b)}
            if ks:
                cand[f"drop{b}"] = ks
        sc = score(cand)
        if base is None:
            base = dict(sc["keep"])
        for k in sorted(active):
            keep = sc["keep"][k]
            opts = {lab: s[k] for lab, s in sc.items() if lab != "keep" and k in s}
            log[k].append({"mask": cur[k], "keep_ms": keep, "drops": opts})
            good = {lab: v for lab, v in opts.items() if v is not None}
            lab = min(good, key=good.get)
            if good[lab] < keep * (1.0 - 2.0 * noise):
                cur[k] &= ~(1 << int(lab[4:]))
            else:
                active.discard(k)
    print(f"\nOptimizer passes: greedy drop-one, each mask scored at its best of {len(pads)} placements, min of {a.rounds} runs. "
          f"A drop is accepted when it gains more than {200 * noise:.0f}%.")
    print(f"| kernel | all passes {UNIT} | passes dropped | {UNIT} after | most costly pass to lose (x slower) |\n|---|---:|---|---:|---|")
    out = {"rounds": a.rounds, "pads": pads, "kernels": {}}
    for k in P.kernels:
        first = log[k][0]
        worst = max((v, lab) for lab, v in first["drops"].items() if v is not None)
        dropped = [OPT2_BITS[b] for b in range(len(OPT2_BITS)) if not cur[k] & (1 << b)]
        last = log[k][-1]
        after = last["keep_ms"] if cur[k] == last["mask"] else min(v for v in last["drops"].values() if v is not None)
        rej = [OPT2_BITS[int(lab[4:])] for lab, v in first["drops"].items() if v is None]
        out["kernels"][k] = {"mask": cur[k], "base_ms": base[k], "ms": after, "dropped": dropped, "log": log[k], "wrong_checksum_without": rej}
        print(f"| {k} | {base[k]:.1f} | {', '.join(dropped) or '-'} | {after:.1f} | {OPT2_BITS[int(worst[1][4:])]} ({worst[0] / first['keep_ms']:.2f}) |")
    return out


def exp_final(P, a):
    """Per kernel: the best placement, and the best pass mask at its best placement, against the default
    and gcc, measured again from scratch on input A and on a second input B."""
    with open(os.path.join(a.out, "placement.json")) as f:
        pl = json.load(f)
    opt2 = None
    if os.path.exists(os.path.join(a.out, "opt2.json")):
        with open(os.path.join(a.out, "opt2.json")) as f:
            opt2 = json.load(f)

    def env_of(text):
        return {"GPUCC_" + p.split("=")[0]: p.split("=")[1] for p in text.split()}
    placed, tuned, cands = {}, {}, {}
    for k in P.kernels:
        ms = {lab: v for lab, v in pl["kernels"][k]["ms"].items() if v is not None and lab != "default"}
        lab = min(ms, key=ms.get)
        placed[k] = env_of(pl["variants"][lab])
        tuned[k] = dict(placed[k])
        if opt2 and opt2["kernels"][k]["mask"] != OPT2_ALL:
            tuned[k] = None   # decided below: needs the placement search repeated under the new mask
    # A changed pass mask changes the code, so its best placement has to be searched again.
    todo = [k for k in P.kernels if tuned[k] is None]
    if todo:
        exes = {}
        for pad in range(0, 64, a.pad_step):
            exes[pad] = P.link({k: {"GPUCC_FUNC_ALIGN": "64", "GPUCC_FUNC_PAD": str(pad), "GPUCC_OPT2": str(opt2["kernels"][k]["mask"])} for k in todo})
        res = P.measure(exes, "A", a.rounds)
        for k in todo:
            ms = {pad: min(res[pad][k]) for pad in exes if res[pad][k]}
            pad = min(ms, key=ms.get)
            tuned[k] = {"GPUCC_FUNC_ALIGN": "64", "GPUCC_FUNC_PAD": str(pad), "GPUCC_OPT2": str(opt2["kernels"][k]["mask"])}
    exes = {"default": P.link({}), "placed": P.link(placed), "tuned": P.link(tuned),
            "gcc_O3": P.gcc_exe("gcc_O3", ["-O3", "-ffp-contract=off"]),
            "gcc_O3_native": P.gcc_exe("gcc_O3_native", ["-O3", "-march=native", "-ffp-contract=off"])}
    out = {"rounds": a.final_rounds, "placed": {k: ekey(v) for k, v in placed.items()}, "tuned": {k: ekey(v) for k, v in tuned.items()}, "inputs": {}}
    t = {}
    for inp in ("A", "B"):
        res = P.measure(exes, inp, a.final_rounds, seed=7)
        t[inp] = {lab: {k: best(res[lab][k]) if res[lab][k] else None for k in P.kernels} for lab in exes}
        out["inputs"][inp] = t[inp]
    # the winner per kernel: placement alone, or placement plus pass mask, whichever was faster on A
    win = {k: ("tuned" if t["A"]["tuned"][k] is not None and t["A"]["tuned"][k] < t["A"]["placed"][k] * (1.0 - 2.0 * a.noise) else "placed")
           for k in P.kernels}
    out["winner"] = {k: ekey((tuned if win[k] == "tuned" else placed)[k]) for k in P.kernels}
    thr = 1.0 + 2.0 * a.noise
    print(f"\nConfirmation: default against the best found, measured again, min of {a.final_rounds} interleaved runs, {UNIT}. "
          f"Input A is the one the search used, B is the second input. 'confirmed' = faster by more than {200 * a.noise:.0f}% on both.")
    print("| kernel | A default | A tuned | A speedup | B default | B tuned | B speedup | confirmed | winning settings |\n|---|---:|---:|---:|---:|---:|---:|---|---|")
    for k in P.kernels:
        sa, sb = (t[i]["default"][k] / t[i][win[k]][k] for i in ("A", "B"))
        ok = sa > thr and sb > thr
        out.setdefault("confirmed", {})[k] = ok
        print(f"| {k} | {t['A']['default'][k]:.1f} | {t['A'][win[k]][k]:.1f} | {sa:.2f} | {t['B']['default'][k]:.1f} | {t['B'][win[k]][k]:.1f} | {sb:.2f} | "
              f"{'yes' if ok else 'no'} | {out['winner'][k] if ok else 'keep the default (best tried: ' + out['winner'][k] + ')'} |")
    print(f"\nAgainst gcc (kernels compiled one file at a time, -ffp-contract=off), input A, {UNIT} and ratio to gcc:")
    print("| kernel | gcc -O3 | gcc -O3 -march=native | default / O3 | tuned / O3 | default / native | tuned / native |\n|---|---:|---:|---:|---:|---:|---:|")
    for k in P.kernels:
        d, u, g, n = t["A"]["default"][k], t["A"][win[k]][k], t["A"]["gcc_O3"][k], t["A"]["gcc_O3_native"][k]
        print(f"| {k} | {g:.1f} | {n:.1f} | {d / g:.2f} | {u / g:.2f} | {d / n:.2f} | {u / n:.2f} |")
    return out


def exp_rules(P, a):
    """General placement rules against the per-kernel search: is one rule for every loop as good as
    searching each kernel's best offset? Needs placement.json for the per-kernel offsets."""
    with open(os.path.join(a.out, "placement.json")) as f:
        pl = json.load(f)
    searched = {}
    for k in P.kernels:
        ms = {lab: v for lab, v in pl["kernels"][k]["ms"].items() if v is not None and lab.startswith("pad")}
        searched[k] = {"GPUCC_FUNC_ALIGN": "64", "GPUCC_FUNC_PAD": min(ms, key=ms.get)[3:]}
    rules = {"default": {}, "func64": {"GPUCC_FUNC_ALIGN": "64"},
             "loop16": {"GPUCC_FUNC_ALIGN": "64", "GPUCC_LOOP_ALIGN": "16"},
             "loop32": {"GPUCC_FUNC_ALIGN": "64", "GPUCC_LOOP_ALIGN": "32"},
             "loop64": {"GPUCC_FUNC_ALIGN": "64", "GPUCC_LOOP_ALIGN": "64"},
             "fit": {"GPUCC_FUNC_ALIGN": "64", "GPUCC_LOOP_ALIGN": "1"}}
    exes = {lab: P.link({k: env for k in P.kernels}) for lab, env in rules.items()}
    exes["searched"] = P.link(searched)
    out = {"rounds": a.final_rounds, "rules": {lab: ekey(e) for lab, e in rules.items()}, "searched": {k: ekey(e) for k, e in searched.items()}, "inputs": {}}
    for inp in ("A", "B"):
        res = P.measure(exes, inp, a.final_rounds, seed=11)
        t = {lab: {k: best(res[lab][k]) if res[lab][k] else None for k in P.kernels} for lab in exes}
        out["inputs"][inp] = t
        print(f"\nPlacement rules on input {inp}: min of {a.final_rounds} interleaved runs, {UNIT}; the rule columns are speedups over the default.")
        print("| kernel | default | func 64 | loops 16 | loops 32 | loops 64 | fit | searched offset |\n|---|---:|---:|---:|---:|---:|---:|---:|")
        for k in P.kernels:
            d = t["default"][k]
            print(f"| {k} | {d:.1f} | " + " | ".join("rejected" if t[lab][k] is None else f"{d / t[lab][k]:.2f}"
                                                     for lab in ("func64", "loop16", "loop32", "loop64", "fit", "searched")) + " |")
        geo = {}
        for lab in ("func64", "loop16", "loop32", "loop64", "fit", "searched"):
            g = 1.0
            for k in P.kernels:
                g *= t["default"][k] / t[lab][k]
            geo[lab] = g ** (1.0 / len(P.kernels))
        print("| geometric mean | | " + " | ".join(f"{geo[lab]:.3f}" for lab in geo) + " |")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", choices=["noise", "placement", "opt2", "final", "rules"])
    ap.add_argument("--src", default=os.path.join(HERE, "kernels"), help="project directory: driver.c and one C file per kernel")
    ap.add_argument("--gpucc", default=os.environ.get("GPUCC", os.path.join(ROOT, "build-hip", "gpucc")))
    ap.add_argument("--work", default=None, help="scratch directory (default: a new private directory under $TMPDIR)")
    ap.add_argument("--out", default=None, help="directory for the result JSON files (default: <work>/results)")
    ap.add_argument("--core", default="15", help="CPU the timing runs are pinned to")
    ap.add_argument("--lock", default=os.path.expanduser("~/.cache/gpucc-timing.lock"), help="timing runs take this lock")
    ap.add_argument("--rounds", type=int, default=5, help="runs per variant in a search step (the minimum counts)")
    ap.add_argument("--final-rounds", type=int, default=10)
    ap.add_argument("--pad-step", type=int, default=1, help="placement: try start offsets 0, step, 2*step, ... below 64")
    ap.add_argument("--opt2-pads", default="0,11,22,33,44,55", help="opt2: each mask is scored at the best of these start offsets")
    ap.add_argument("--opt2-rounds", type=int, default=3, help="opt2: at most this many passes dropped per kernel")
    ap.add_argument("--noise", type=float, default=0.01, help="relative run-to-run noise of a minimum (from the noise experiment); "
                    "a gain below twice this is not accepted")
    ap.add_argument("--metric", choices=["ms", "mcycles"], default="mcycles", help="what to minimise: wall milliseconds, or millions "
                    "of user-mode CPU cycles (steadier on a busy machine; needs perf_event_paranoid <= 2)")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    global UNIT
    UNIT = {"ms": "ms", "mcycles": "Mcycles"}[a.metric]
    a.work = a.work or tempfile.mkdtemp(prefix="gpucc-autotune-")
    a.out = a.out or os.path.join(a.work, "results")
    os.makedirs(a.out, exist_ok=True)
    P = Project(a.src, a.work, a.gpucc, a.core, a.lock, a.metric, a.verbose)
    t0 = time.perf_counter()
    res = {"noise": exp_noise, "placement": exp_placement, "opt2": exp_opt2, "final": exp_final, "rules": exp_rules}[a.experiment](P, a)
    res["metric"] = a.metric
    res["time"] = P.timer.report()
    res["wall_seconds"] = round(time.perf_counter() - t0, 1)
    with open(os.path.join(a.out, a.experiment + ".json"), "w") as f:
        json.dump(res, f, indent=1)
    print(f"\nWhere the time went ({res['wall_seconds']} s wall):")
    for k, v in res["time"].items():
        if k == "translation units":
            print(f"  {k:22s} {v['count']:8d}")
        else:
            print(f"  {k:22s} {v['seconds']:8.1f} s  {v['count']:5d}x  {100 * v['share']:5.1f}%")
    print(f"results: {os.path.join(a.out, a.experiment + '.json')}")


if __name__ == "__main__":
    main()
