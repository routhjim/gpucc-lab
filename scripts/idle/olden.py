#!/usr/bin/env python3
"""Olden programs with prefetching, read-ahead helpers and parallel halves (docs/idle-cores.md).

  olden.py build [--tsan]             build every variant with gcc -O3 (and gpucc if GPUCC is set)
  olden.py check [--reps N]           small inputs: every variant must print what the shipped program prints
  olden.py busy [--only ...]          one helper whose core is not free, with and without IH_WATCH
  olden.py time [--rounds N] [--only treeadd,mst] [--json FILE] [--cc gcc,gpucc] [--cpus main,h1,h2,h3]
Work directory: IH_WORK. `time` and `busy` take no lock: run them under the machine's timing slot. Variants take turns.
"""
import argparse, json, os, resource, shutil, statistics, subprocess, sys, time
import olden_src as O
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
SRC = os.path.join(ROOT, "benchmarks/llvm-test-suite/MultiSource/Benchmarks/Olden")
W = os.environ.get("IH_WORK") or sys.exit("set IH_WORK"); os.makedirs(W, exist_ok=True)
GPUCC = os.environ.get("GPUCC")
GNUC = ["-D__GNUC__=7", "-D__GNUC_MINOR__=5", "-D__USER_LABEL_PREFIX__=", "-D_Float128=long double", "-D__builtin_isfinite(x)=((x)-(x)==0)"]
ORDER = ["treeadd", "treeadd-sc", "perimeter", "bisort", "health", "mst", "em3d", "bh", "power", "tsp", "voronoi"]
VARS = ["base", "pf", "ra", "par"]

def run(cmd, **kw):
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **kw)
    if r.returncode: print("FAILED", " ".join(cmd), r.stdout[-1500:], file=sys.stderr)
    return r.returncode == 0

def build(prog, var, cc, tsan=False):
    d = O.V[prog]
    if var not in d: return None
    out = f"{W}/{prog}.{var}.{cc}" + (".tsan" if tsan else ""); dd = out + ".src"
    shutil.rmtree(dd, ignore_errors=True); shutil.copytree(f"{SRC}/{d.get('dir', prog)}", dd)
    edits, (tail, text) = O.sources(prog, var)
    files = {}
    for f, a, b in edits:
        t = files.get(f) or open(f"{dd}/{f}", encoding="latin-1").read()
        if t.count(a) != 1: sys.exit(f"{prog}/{var}: {t.count(a)} matches in {f} for: {a[:70]!r}")
        files[f] = t.replace(a, b)
    files[tail] = (files.get(tail) or open(f"{dd}/{tail}", encoding="latin-1").read()) + "\n" + text
    for f, t in files.items(): open(f"{dd}/{f}", "w", encoding="latin-1").write(t)
    opt = ["-DTORONTO", "-I", dd, "-I", HERE] + (["-fcommon"] if prog == "bh" else [])
    objs, ok = [], True
    units = [(c, c, []) for c in sorted(os.listdir(dd)) if c.endswith(".c")]
    if "clones" in d and var == "par":
        f, names = d["clones"]
        for k in "123": units.append((f, f"{f[:-2]}_{k}.c", ["-DCLONE"] + [f"-D{n}={n}_{k}" for n in names]))
    for c, name, extra in units:
        o = f"{dd}/{name[:-2]}.o"; objs.append(o)
        if cc == "gcc": ok &= run(["gcc", "-O3", "-w", "-std=gnu89", "-c"] + (["-g", "-fsanitize=thread"] if tsan else []) + opt + extra + [f"{dd}/{c}", "-o", o])
        else: ok &= run([GPUCC, "-c", "-DIH_VOLATILE"] + GNUC + opt + extra + [f"{dd}/{c}", "-o", o])
    san = ["-g", "-fsanitize=thread"] if tsan else []
    lib = ["-L" + os.environ["TSAN_LIB"], "-Wl,-rpath," + os.environ["TSAN_LIB"]] if tsan and "TSAN_LIB" in os.environ else []
    ok = ok and run(["gcc", "-O2", *san, "-c", f"{HERE}/rt.c", "-o", f"{dd}/rt.o"]) and run(["gcc", *san] + objs + [f"{dd}/rt.o", "-o", out, "-lm", "-lpthread", *lib])
    return out if ok else None

def once(exe, args, helpers=0, cpus=None, env=None):
    e = dict(os.environ, IH_HELPERS=str(helpers), **(env or {}))
    if cpus: e["IH_CPUS"] = cpus
    t = time.monotonic(); p = subprocess.Popen([exe] + args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=e)
    import threading; err = []; th = threading.Thread(target=lambda: err.append(p.stderr.read())); th.start()
    out = p.stdout.read(); th.join(); _, st, ru = os.wait4(p.pid, 0); p.returncode = st; t = time.monotonic() - t
    marks = {}
    for l in err[0].decode(errors="replace").splitlines():
        if l.startswith("@"): k, v = l[1:].split(); marks[k] = marks.get(k, 0) + float(v)
    return dict(out=out, st=st, wall=t, cpu=ru.ru_utime + ru.ru_stime, err=err[0].decode(errors="replace"), region=marks.get("main", t), marks=marks)

def exe(p, v, cc, tsan=False): return f"{W}/{p}.{v}.{cc}" + (".tsan" if tsan else "")
def load(): return open("/proc/loadavg").read().split()[0]
def cpu_busy():
    r = {}
    for l in open("/proc/stat"):
        if l.startswith("cpu") and l[3].isdigit(): v = l.split(); x = list(map(int, v[1:8])); r[int(v[0][3:])] = (sum(x) - x[3] - x[4], sum(x))
    return r
def busy_on(cpus, a, b):
    """busy share of the chosen cores' SMT siblings: what the measurement was disturbed by"""
    s = 0
    for c in cpus:
        for q in map(int, open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list").read().replace("-", ",").split(",")):
            if q != c: s += (b[q][0] - a[q][0]) / max(1, b[q][1] - a[q][1])
    return s / len(cpus)

def quiet(n=4, secs=1.0):
    """the chiplet whose physical cores are the most idle just now, idlest cores first"""
    a = cpu_busy(); time.sleep(secs); b = cpu_busy(); groups = {}
    for c in a:
        sib = tuple(sorted(map(int, open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list").read().replace("-", ",").split(","))))
        l3 = open(f"/sys/devices/system/cpu/cpu{c}/cache/index3/shared_cpu_list").read().strip()
        groups.setdefault(l3, {})[sib[0]] = sum((b[q][0] - a[q][0]) / max(1, b[q][1] - a[q][1]) for q in sib)
    best = min((sorted((v, k) for k, v in g.items())[:n] for g in groups.values()), key=lambda x: sum(v for v, _ in x))
    return [k for _, k in best]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("what"); ap.add_argument("--only", default=",".join(ORDER)); ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--reps", type=int, default=20); ap.add_argument("--json"); ap.add_argument("--cc", default="gcc" + (",gpucc" if GPUCC else "")); ap.add_argument("--cpus", default="auto")
    ap.add_argument("--watch", default="0,1"); ap.add_argument("--tsan", action="store_true"); ap.add_argument("--helpers", default="1,3"); ap.add_argument("--vars", default=",".join(VARS)); A = ap.parse_args()
    progs = A.only.split(","); ccs = A.cc.split(","); vs = A.vars.split(",")
    if A.what == "cpus": print(",".join(map(str, quiet())))
    if A.what == "build":
        for p in progs:
            for cc in ccs: print(p, cc, [v for v in vs if v in O.V[p] and build(p, v, cc, A.tsan)], flush=True)
    if A.what == "check":
        bad = 0
        for p in progs:
            ref = once(exe(p, "base", "gcc"), O.V[p]["small"])
            for cc in ccs:
                for v in vs:
                    if v not in O.V[p] or not os.path.exists(exe(p, v, cc, A.tsan)): continue
                    for h in ([0] if v in ("base", "pf") else [0, 1, 2, 3]):
                        f = r_ = 0; note = ""
                        for i in range(A.reps if h else 1):
                            r = once(exe(p, v, cc, A.tsan), O.V[p]["small"], h, env={"IH_SPIN": str([50, 0, 1000][i % 3])}); f += r["st"] not in ((0, 66 << 8) if A.tsan else (0,)) or r["out"] != ref["out"]
                            if "WARNING: ThreadSanitizer" in r["err"]: r_ += 1; note = [l.strip() for l in r["err"].splitlines() if "SUMMARY" in l][0][:150]
                        bad += bool(f); print(f"{p:10s} {cc:5s} {v:4s} helpers={h} wrong={f} races={r_} {note}", flush=True)
        print("ALL SAME" if not bad else f"{bad} DIFFER")
    if A.what == "busy":     # one helper: what is lost when its core is not free. The competing load is one spinning process.
        for p in progs:
            q = quiet(); sib = lambda c: [x for x in map(int, open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list").read().replace("-", ",").split(",")) if x != c][0]
            m, h = q[0], q[1]; far = [c for c in sorted(cpu_busy()) if open(f"/sys/devices/system/cpu/cpu{c}/cache/index3/shared_cpu_list").read() != open(f"/sys/devices/system/cpu/cpu{m}/cache/index3/shared_cpu_list").read()][0]
            conds = [("plain", "base", 0, m, None), ("free core", "par", 1, h, None), ("helper on main's SMT sibling", "par", 1, sib(m), None), ("helper on the other chiplet", "par", 1, far, None),
                     ("helper's sibling busy", "par", 1, h, sib(h)), ("helper's CPU taken", "par", 1, h, h), ("helper on main's own CPU", "par", 1, m, None)]
            rows = {}
            for i in range(A.rounds):
                for name, v, n, hc, spin in conds:
                    for w in A.watch.split(",") if n else ("0",):
                        sp = subprocess.Popen(["taskset", "-c", str(spin), "sh", "-c", "while :; do :; done"]) if spin is not None else None
                        try: r = once(exe(p, v, "gcc"), O.V[p]["args"], n, f"{m},{hc}", {"IH_WATCH": w})
                        finally:
                            if sp: sp.kill(); sp.wait()
                        rows.setdefault((name, w), []).append((r["region"], r["cpu"], float(load())))
            b = min(rows[("plain", "0")])[0]
            for (name, w), x in rows.items(): x.sort(); print(f"{p:10s} {name:32s} watch={w} region {x[0][0]:7.3f} med {x[len(x) // 2][0]:7.3f} speed-up {b / x[0][0]:5.2f} (med {b / x[len(x) // 2][0]:5.2f}) load {x[0][2]:.1f}", flush=True)
    if A.what == "time":
        res = {}
        for p in progs:
            cfg = []; cp = quiet() if A.cpus == "auto" else [int(x) for x in A.cpus.split(",")]; print("# cpus", cp, time.strftime("%H:%M"), "load", load(), flush=True)
            for cc in ccs:
                for v in vs:
                    if v in O.V[p] and os.path.exists(exe(p, v, cc)):
                        cfg += [(cc, v, h) for h in ([0] if v in ("base", "pf") else [int(x) for x in A.helpers.split(",")])]
            rows = {c: [] for c in cfg}; ref = None
            for i in range(A.rounds):
                for c in cfg if i % 2 == 0 else cfg[::-1]:
                    b0 = cpu_busy(); r = once(exe(p, c[1], c[0]), O.V[p]["args"], c[2], ",".join(map(str, cp))); b1 = cpu_busy()
                    ref = ref or r["out"]
                    if r["out"] != ref or r["st"]: print("!!! OUTPUT DIFFERS", p, c, r["st"], flush=True)
                    rows[c].append((r["wall"], r["region"], r["cpu"], busy_on(cp[:c[2] + 1], b0, b1), float(load())))
            for c, x in rows.items():
                b = rows[(c[0], "base", 0)]; m = lambda k, y=x: min(z[k] for z in y); med = lambda k, y=x: statistics.median(z[k] for z in y)
                res[f"{p}/{c[0]}/{c[1]}/{c[2]}"] = x
                print(f"{p:10s} {c[0]:5s} {c[1]:4s} h={c[2]} wall {m(0):7.3f} (med {med(0):7.3f}) x{m(0, b) / m(0):5.2f} | region {m(1):7.3f} (med {med(1):7.3f}) x{m(1, b) / m(1):5.2f} x{med(1, b) / med(1):5.2f} | cpu {m(2):7.3f} x{m(2) / m(2, b):5.2f} | sib busy {med(3):.2f} load {med(4):.1f}", flush=True)
            if A.json: json.dump(res, open(A.json, "w"))
main()
