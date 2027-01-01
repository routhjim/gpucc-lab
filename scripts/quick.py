#!/usr/bin/env python3
"""The big picture in about a minute: one gpucc against gcc -O3, and against another gpucc if given.

    scripts/quick.py [new-compiler] [old-compiler]      (default: build-hip/gpucc)

Five programs (user-mode cycles, instructions), zstd on real text (a line of its own, not in the mean) and the 30 PolyBench kernels at MEDIUM size (seconds), minimum
of 3 runs each, four at a time on separate physical cores. gcc's programs are built once and kept in
~/.cache/gpucc-quick; they run again every time. Good to about 3% on a mean and 5 to 10% on one program: Lua can be
off by more, because its cycles depend on where the linker puts it. For smaller differences: scripts/bench_cycles.py.
Holds the timing lock shared: quick runs may overlap each other, not an exclusive measurement.
"""
import concurrent.futures as cf, fcntl, hashlib, math, os, queue, shutil, subprocess, sys, tempfile, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); os.chdir(ROOT); sys.path.insert(0, HERE)
W = tempfile.mkdtemp(prefix="gpucc-quick-"); os.environ["GPUCC_BENCH_WORK"] = W
import bench_runtime_hip as B
CACHE = os.path.expanduser("~/.cache/gpucc-quick/" + hashlib.sha1(subprocess.check_output(["gcc", "--version"])).hexdigest()[:10])
os.makedirs(CACHE, exist_ok=True)
P = ROOT + "/benchmarks/PolyBenchC-4.2.1"
KS = [l.strip()[2:-2] for l in open(P + "/utilities/benchmark_list") if l.strip()]
run = lambda c, **k: subprocess.run(c, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **k)
gm = lambda v: math.exp(sum(map(math.log, v)) / len(v))
t0 = time.time(); args = [os.path.abspath(a) for a in sys.argv[1:]] or [ROOT + "/build-hip/gpucc"]
comps = {"gcc": None, "new": args[0]}
if len(args) > 1: comps["old"] = args[1]
run(["gcc", "-O1", "-w", "tests/hip/icount.c", "-o", W + "/icount"], check=True)
jobs = {}   # (program, compiler) -> command, stdin

def keep(label, d):      # bench_runtime_hip.py builds the programs; its timing step becomes "keep the program"
    def f(cmd, input_str=None, reps=1):
        n = cmd[0].split("/rt_exe_")[1].split("_")[0]; exe = f"{d}/{label}.{n}"
        shutil.copy(cmd[0], exe); jobs[n, label] = ([exe] + cmd[1:], input_str); return 0.0, ""
    return f
B.print = lambda *a, **k: None; B.RESULTS_DIR = W
for l, c in comps.items():
    d = W if c else CACHE; os.environ["MODES"] = "gpu_D" if c else "gcc_-O3"; B.GPUCC = c; B.run_timed = keep(l, d)
    if c or not os.path.exists(CACHE + "/complete"): B.main(); continue
    real, B.subprocess = B.subprocess, type("S", (), {"run": staticmethod(lambda *a, **k: None), "PIPE": -1})   # cached: only collect the commands
    bo, B.build_objs = B.build_objs, lambda *a: (W + '/none', 0)
    B.run_timed = lambda cmd, input_str=None, reps=1: (jobs.__setitem__((cmd[0].split("/rt_exe_")[1].split("_")[0], "gcc"), ([CACHE + "/gcc." + cmd[0].split("/rt_exe_")[1].split("_")[0]] + cmd[1:], input_str)), (0.0, ""))[1]
    B.main(); B.subprocess, B.build_objs = real, bo

def poly(a):
    k, l = a; n = os.path.basename(k); exe = f"{W if comps[l] else CACHE}/{l}.{n}"
    if comps[l] or not os.path.exists(CACHE + "/complete"):
        f = ["-I" + P + "/utilities", "-I" + P + "/" + os.path.dirname(k), "-DPOLYBENCH_TIME", "-DMEDIUM_DATASET"]
        run(([comps[l]] if comps[l] else ["gcc", "-O3"]) + f + ["-c", f"{P}/{k}.c", "-o", f"{W}/{l}.{n}.o"], check=True)
        run(["gcc", "-O2"] + f + [f"{W}/{l}.{n}.o", P + "/utilities/polybench.c", "-lm", "-o", exe], check=True)
    jobs[n, l] = ([exe], None)
TEXT = "zstd-text"       # zstd on real text (sqlite3.c, 4 MB, levels 5, 7, 12), a line of its own outside the mean: the zstd above compresses a short pattern
def text(l):
    exe = f"{W if comps[l] else CACHE}/{l}.{TEXT}"; z = ROOT + "/benchmarks/zstd-1.5.6/lib"; d = f"{W}/text.{l}"
    if comps[l] or not os.path.exists(exe):
        os.makedirs(d, exist_ok=True); src = [f"{z}/{s}/{n}" for s in ("common", "compress", "decompress") for n in sorted(os.listdir(f"{z}/{s}")) if n.endswith(".c")]
        open(d + "/m.c", "w").write('''#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "zstd.h"
int main(int c, char** v) { size_t n = 4000000, m = ZSTD_compressBound(n); char *b = malloc(n), *o = malloc(m), *d = malloc(n); FILE* f = fopen(v[1], "rb"); int bad = !f; n = fread(b, 1, n, f);
  for (int i = 2; i < c; i++) { size_t k = ZSTD_compress(o, m, b, n, atoi(v[i])); bad |= ZSTD_isError(k) || ZSTD_decompress(d, n, o, k) != n || memcmp(d, b, n); } return bad; }''')
        fl = ["-w", "-DZSTD_DISABLE_ASM=1", "-I" + z, "-I" + z + "/common"]
        if comps[l]: run([comps[l]] + fl + ["-std=c99", "-D__GNUC__=4", "-D__GNUC_MINOR__=8", "--outdir", d] + src, check=True)
        else:
            with cf.ThreadPoolExecutor(6) as ex: list(ex.map(lambda f: run(["gcc", "-O3"] + fl + ["-c", f, "-o", d + "/" + os.path.basename(f)[:-2] + ".o"], check=True), src))
        run(["gcc", "-O3"] + fl + [d + "/m.c"] + [d + "/" + n for n in os.listdir(d) if n.endswith(".o")] + ["-o", exe], check=True)
    jobs[TEXT, l] = ([exe, ROOT + "/benchmarks/sqlite-amalgamation-3470200/sqlite3.c", "5", "7", "12"], None)
for l in comps: text(l)
with cf.ThreadPoolExecutor(6) as ex: list(ex.map(poly, [(k, l) for k in KS for l in comps]))
open(CACHE + "/complete", "w").close(); t1 = time.time()
lock = open(os.path.expanduser("~/.cache/gpucc-timing.lock"), "a"); fcntl.flock(lock, fcntl.LOCK_SH); t2 = time.time()
cpus = queue.Queue(); [cpus.put(c) for c in ("1", "3", "5", "7")]; main5 = ["zlib", "lua", "zstd", "mbedtls", "sqlite"]
def measure(n):          # one program: its compilers take turns on one core
    c = cpus.get(); best = {}
    for _ in range(3):
        for l in comps:
            cmd, inp = jobs[n, l]
            r = run(["taskset", "-c", c] + ([W + "/icount", "-c"] if n in main5 + [TEXT] else []) + cmd, input=inp, text=True)
            if r.returncode: sys.exit(f"{n} built by {l}: exit {r.returncode}")
            v = tuple(map(int, r.stderr.split()[-2:])) if n in main5 + [TEXT] else (float(r.stdout.split()[-1]), 1)
            best[l] = min(best.get(l, v), v)
    cpus.put(c); return n, best
with cf.ThreadPoolExecutor(4) as ex: R = dict(ex.map(measure, main5 + [TEXT] + [os.path.basename(k) for k in KS]))
ls = [l for l in comps if l != "gcc"]; q = lambda n, l, i=0: R[n][l][i] / R[n]["gcc"][i]
print("over gcc -O3".ljust(16), *[f"{l+' cycles':>12s} {l+' instr':>10s}" for l in ls])
for n in main5: print(n.ljust(16), *[f"{q(n,l):12.2f} {q(n,l,1):10.2f}" for l in ls])
print("five, mean".ljust(16), *[f"{gm([q(n,l) for n in main5]):12.2f} {gm([q(n,l,1) for n in main5]):10.2f}" for l in ls])
K = [n for n in R if n not in main5 + [TEXT]]; print(TEXT.ljust(16), *[f"{q(TEXT,l):12.2f} {q(TEXT,l,1):10.2f}" for l in ls]); print("PolyBench, mean".ljust(16), *[f"{gm([q(n,l) for n in K]):12.2f} {'':10s}" for l in ls])
if "old" in comps:
    ch = sorted((R[n]["new"][0] / R[n]["old"][0], n) for n in R); print("changed over 7% (new/old):", ", ".join(f"{n} {x:.2f}" for x, n in ch if abs(x - 1) > .07) or "none")
print(f"build {t1-t0:.0f} s, waited {t2-t1:.0f} s, measured {time.time()-t2:.0f} s; slowest:", ", ".join(f"{n} {q(n,'new'):.1f}" for n in sorted(K, key=lambda n: -q(n, "new"))[:6])); subprocess.run(["rm", "-rf", W])
