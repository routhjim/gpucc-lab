#!/usr/bin/env python3
"""User-mode cycles and instructions of the five benchmark programs, independent of where the linker puts them.

    scripts/bench_cycles.py [--shifts N] [--runs R] [--cpu C] [--only zlib,lua] [--json FILE] label=compiler[;VAR=value...] ...

compiler: a path to gpucc, `gcc` (-O3) or `gcc-znver4` (-O3 -march=znver4). The programs and workloads are
those of scripts/bench_runtime_hip.py.

Why not one binary: the branch predictor hashes absolute addresses, and one unlucky address costs a program up to
twice its cycles at the same instruction count (Lua, seen on Zen 4: one always-taken branch of the
dispatch loop mispredicted 30 million times in one link of an object set and in none of 15 others that differ
only in where .text starts). So every program is linked N times with 64 * k bytes of padding in front of
its code; each link runs R times pinned to one CPU, the compilers taking turns, and counts with its minimum. Printed: the median over
the links, the lowest and highest link, and the instructions.
"""
import argparse, json, os, statistics, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
ap = argparse.ArgumentParser()
ap.add_argument("--shifts", type=int, default=8); ap.add_argument("--runs", type=int, default=3); ap.add_argument("--cpu", default="6")
ap.add_argument("--only", default=""); ap.add_argument("--json"); ap.add_argument("--work"); ap.add_argument("cc", nargs="+")
A = ap.parse_args()
W = A.work or tempfile.mkdtemp(prefix="gpucc-cycles-"); os.makedirs(W, exist_ok=True)
os.environ["GPUCC_BENCH_WORK"] = W; sys.path.insert(0, HERE)
import bench_runtime_hip as B
SHIFTS = [0, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987][:A.shifts]
subprocess.run(["gcc", "-O1", "-w", ROOT + "/tests/hip/icount.c", "-o", W + "/icount"], check=True)
for k in SHIFTS:
    src = ".text\n.p2align 6\n.globl gpucc_bench_pad\ngpucc_bench_pad:\n" + (f".skip {64 * k}, 0x90\n" if k else "") + ".section .note.GNU-stack,\"\"\n"
    open(f"{W}/pad{k}.s", "w").write(src); subprocess.run(["gcc", "-c", f"{W}/pad{k}.s", "-o", f"{W}/pad{k}.o"], check=True)
open(W + "/gccz4", "w").write('#!/bin/sh\nexec gcc -march=znver4 "$@"\n'); os.chmod(W + "/gccz4", 0o755)
only = set(A.only.split(",")) if A.only else None
runs = {}      # program -> label -> (command, stdin)
class Sub:     # the build of bench_runtime_hip.py, with every link repeated per shift
    PIPE = subprocess.PIPE; check_output = staticmethod(subprocess.check_output)
    def run(self, cmd, **kw):
        if "-o" in cmd and "/rt_exe_" in cmd[-1]:
            for k in SHIFTS: subprocess.run([cmd[0], f"{W}/pad{k}.o"] + cmd[1:-1] + [f"{W}/{label}.{cmd[-1].split('/rt_exe_')[1].split('_')[0]}.{k}"], check=True, stderr=subprocess.DEVNULL)
            return None
        return subprocess.run(cmd, **kw)
def captured(cmd, input_str=None, reps=1):
    name = cmd[0].split("/rt_exe_")[1].split("_")[0]
    runs.setdefault(name, {})[label] = (cmd[1:], input_str)
    return 0.0, ""
B.subprocess = Sub(); B.run_timed = captured; B.RESULTS_DIR = W; B.print = lambda *a, **k: None
labels = []
for spec in A.cc:
    label, rest = spec.split("=", 1); comp, *env = rest.split(";"); labels.append(label)
    old = dict(os.environ)
    for e in env: k, v = e.split("=", 1); os.environ[k] = v
    if comp == "gcc": os.environ["MODES"] = "gcc_-O3"
    elif comp == "gcc-znver4": os.environ["MODES"] = "gccz4_-O3"; os.environ["PATH"] = W + ":" + os.environ["PATH"]
    else: os.environ["MODES"] = "gpu_D"; B.GPUCC = os.path.abspath(comp)
    B.main(); os.environ.clear(); os.environ.update(old)
res = {}
for name, by in runs.items():
    if only and name not in only: continue
    best = {l: {} for l in labels}; ins = {}; out = {}
    for k in SHIFTS:
        for _ in range(A.runs):
            for l in labels:
                cmd, inp = by[l]
                r = subprocess.run(["taskset", "-c", A.cpu, W + "/icount", "-c", f"{W}/{l}.{name}.{k}"] + cmd, input=inp, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                if r.returncode: sys.exit(f"{l} {name}: exit {r.returncode}")
                c, n = map(int, r.stderr.strip().splitlines()[-1].split())
                best[l][k] = min(best[l].get(k, c), c); ins[l] = n
                if out.setdefault(name, r.stdout) != r.stdout: sys.exit(f"{l} {name}: output differs")
    res[name] = {l: {"cycles_median": int(statistics.median(best[l].values())), "cycles_min": min(best[l].values()), "cycles_max": max(best[l].values()), "instructions": ins[l]} for l in labels}
    for l in labels:
        x = res[name][l]; f = res[name][labels[0]]
        print(f"{name:8s} {l:12s} cycles {x['cycles_median']/1e9:7.3f} G ({x['cycles_median']/f['cycles_median']*100-100:+5.1f}%)  [{x['cycles_min']/1e9:.3f} .. {x['cycles_max']/1e9:.3f}]"
              f"   instructions {x['instructions']/1e9:7.3f} G ({x['instructions']/f['instructions']*100-100:+5.1f}%)", flush=True)
if A.json: json.dump(res, open(A.json, "w"), indent=1)
if not A.work: subprocess.run(["rm", "-rf", W])
