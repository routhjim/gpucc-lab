#!/usr/bin/env python3
"""Look for places where running a side of a branch early could pay at all: calls of 1 us or longer whose result
decides a branch (docs/idle-cores.md). Every program is built with gcc -O3 -finstrument-functions and calls.c.

  IH_WORK=dir longcalls.py [five] [xz] [x264] [olden] [rodinia]
Prints, per call site holding 1% or more of the program in calls >= 1 us: calls, mean us, share, source line.
A line is marked `?` when the source at the call site tests the value (if, while, for, switch, ?:, &&, ||)
or stores it in a variable that is tested within the next five lines.
"""
import os, re, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); S = os.path.join(HERE, "../suites"); W = os.environ["IH_WORK"] + "/calls"
os.makedirs(W + "/bin", exist_ok=True)
subprocess.run(["gcc", "-O2", "-c", HERE + "/calls.c", "-o", W + "/calls.o"], check=True)
open(W + "/bin/gcc", "w").write(f"""#!/bin/sh
l={W}/calls.o; for a in "$@"; do case "$a" in -c|-E|-S|-M|-MM|--version|-v|-print*|-dump*) l=;; esac; done
exec /usr/bin/gcc -g -w -finstrument-functions "$@" $l
"""); os.chmod(W + "/bin/gcc", 0o755)
os.environ["PATH"] = W + "/bin:" + os.environ["PATH"]; os.environ["SUITES_WORK"] = W; os.environ["GPUCC_BENCH_WORK"] = W
sys.path[:0] = [S, os.path.join(HERE, "..")]
TEST = re.compile(r"\b(if|while|for|switch)\b|\?|&&|\|\||==|!=")

def report(name, exe, cmds, cwd=None):
    out = W + "/" + name + ".calls"
    if os.path.exists(out) and not os.environ.get("REUSE"): os.unlink(out)
    for c, inp in cmds if not os.path.exists(out) else []: subprocess.run([exe] + c, input=inp, text=True, cwd=cwd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=dict(os.environ, CALLS_OUT=out))
    rows, tot = {}, 0
    for l in open(out):
        p = l.split()
        if p[0] == "total": tot += int(p[1]); continue
        a = rows.setdefault((p[0], p[1]), [0, 0, 0, 0]); a[:] = [x + int(y) for x, y in zip(a, p[2:])]
    big = sorted(((v[3], k, v) for k, v in rows.items() if v[3] > 0.01 * tot), reverse=True)
    base = 0
    if b"EXEC" in subprocess.check_output(["readelf", "-h", exe]): base = int([l for l in subprocess.check_output(["nm", exe], text=True).splitlines() if l.endswith(" __executable_start")][0].split()[0], 16)
    adr = [hex(int(x, 16) + base) for _, k, _ in big for x in k]
    r = subprocess.run(["addr2line", "-f", "-e", exe] + adr, stdout=subprocess.PIPE, text=True, cwd=cwd).stdout.splitlines() if adr else []
    print(f"\n## {name}: {tot / 2.5e9:.2f} s, {sum(v[0] for v in rows.values())} calls from {len(rows)} sites with a call >= 1 us")
    for i, (t, k, v) in enumerate(big):
        fn = r[4 * i]; site = r[4 * i + 3].split(" (")[0]; f, _, ln = site.rpartition(":"); src = ""
        try:
            L = open(f, errors="replace").read().split("\n"); n = int(ln); src = L[n - 1].strip(); m = re.search(r"([\w>.-]+)\s*[|+-]?=[^=]", src); q = bool(TEST.search(src)) or "_IF" in src
            if m: q |= any(re.search(r"\b" + re.escape(m[1]) + r"\b", x) and (TEST.search(x) or "_IF" in x or "isError" in x) for x in L[n:n + 5])
        except (OSError, ValueError): q = False
        print(f"{'?' if q else ' '} {fn:32.32s} n {v[0]:9d} long {v[2]:8d} mean-long {v[3] / v[2] / 2500:10.1f} us share {100 * v[3] / tot:5.1f}%  {os.path.basename(f)}:{ln} {src[:110]}")
    sys.stdout.flush()

def five():
    os.environ["MODES"] = "gcc_-O3"; import bench_runtime_hip as B
    B.RESULTS_DIR = W; B.print = lambda *a, **k: None
    def cap(cmd, input_str=None, reps=1): report(cmd[0].split("/rt_exe_")[1].split("_")[0], cmd[0], [(cmd[1:], input_str)]); return 0.0, ""
    B.run_timed = cap; B.main()

def spec(names):
    import speclike as SL
    real = SL.make_build
    SL.make_build = lambda tree, mode, *a, **k: real(tree, mode, *a, **k) if mode == "gcc" else {"ok": False}
    def fin(r, steps, *a): report(r["name"], r["exe_gcc"], [(c[1:], None) for c, o, _ in steps(r["exe_gcc"], "gcc")]); return r
    def step_out(steps):                       # xz reads its own output back
        return steps
    SL.finish = fin; SL.batched_compile = lambda *a: (0, 0, True)
    def simple(name, srcs, d, f, w):
        exe = f"{w}/{name}"; subprocess.run(["gcc", "-O3"] + d + f + srcs + ["-o", exe, "-lm"], check=True); return exe, None, [], dict(files=0, gpucc=0, by_gcc=[])
    SL.simple_build = simple
    if "xz" in names:
        def fx(r, steps, *a):
            st = steps(r["exe_gcc"], "gcc"); subprocess.run(st[0][0], stdout=open(st[0][1], "w")); report("xz", r["exe_gcc"], [(c[1:], None) for c, _, _ in st]); return r
        SL.finish = fx; SL.xz(W, False); SL.finish = fin
    if "x264" in names: SL.x264(W, False)
    if "olden" in names:
        SL.OLDEN_ARGS["treeadd"] = ["20"]
        for p in SL.OLDEN_ARGS: SL.olden(p, W, False)

def rodinia():
    import rodinia as R, shutil
    subprocess.run(["/usr/bin/gcc", "-w", "-O1", "-c", R.STUB + "/omp_stub.c", "-o", W + "/omp_stub.o"], check=True)
    for n, p in R.P.items():
        exe = f"{W}/rod.{n}"; srcs = R.prep_myocyte(W) if p.get("prep") else p["src"]
        r = subprocess.run(["gcc", "-O3", p.get("std", "-std=gnu17"), "-fpermissive", "-I", R.STUB] + p.get("flags", []) + srcs + [W + "/omp_stub.o", "-o", exe, "-lm"], cwd=R.SRC, stderr=subprocess.PIPE, text=True)
        if r.returncode: print("\n##", n, "does not build:", r.stderr[-300:]); continue
        top = f"{W}/run.{n}"; cwd = os.path.join(top, "openmp", p.get("rundir", n)); shutil.rmtree(top, ignore_errors=True); os.makedirs(cwd); os.symlink(R.data_root(), top + "/data")
        for f in p.get("copy", []): shutil.copy(os.path.join(R.SRC, f), cwd)
        try: report(n, exe, [(p["args"], None)], cwd)
        except Exception as e: print("##", n, e)

w = sys.argv[1:] or ["five", "xz", "x264", "olden", "rodinia"]
if "five" in w: five()
if {"xz", "x264", "olden"} & set(w): spec(w)
if "rodinia" in w: rodinia()
