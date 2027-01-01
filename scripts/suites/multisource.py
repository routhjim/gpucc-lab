#!/usr/bin/env python3
"""The C programs of the LLVM test-suite's MultiSource part: built by gpucc and by gcc -O1, run once each, compared.

    scripts/suites/multisource.py [--gpucc build-hip/gpucc] [--only REGEX] [--jobs 3] [--time 60] [--keep DIR]

Reads the suite's CMakeLists.txt files itself (sources, defines, include paths, run options; every if() counts as
false, except around add_subdirectory), so that no cmake is needed. A program counts as `same` when exit status and standard output agree with gcc's
build; with a floating-point tolerance in the CMakeLists numbers may differ by it. `ref` = gcc cannot build or run it
here, or its own two builds (-O0, -O2) disagree: nothing to compare with.
"""
import argparse, concurrent.futures as cf, glob, os, re, shlex, shutil, subprocess, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TS = os.path.realpath(ROOT + "/benchmarks/llvm-test-suite"); MS = TS + "/MultiSource"
ap = argparse.ArgumentParser()
ap.add_argument("--gpucc", default=ROOT + "/build-hip/gpucc"); ap.add_argument("--only", default=""); ap.add_argument("--jobs", type=int, default=3)
ap.add_argument("--time", type=int, default=60); ap.add_argument("--keep")
A = ap.parse_args(); G = os.path.abspath(A.gpucc)

def commands(path):
    t = re.sub(r"(?m)#.*$", "", open(path, errors="replace").read())
    for m in re.finditer(r"([A-Za-z_]\w*)\s*\(((?:[^()]|\([^()]*\))*)\)", t): yield m[1].lower(), m[2]

def read(path, V, progs):
    d = os.path.dirname(path); V = dict(V, CMAKE_CURRENT_SOURCE_DIR=d, CMAKE_CURRENT_BINARY_DIR=d, CMAKE_SOURCE_DIR=TS); off = 0; subs = []
    def ex(s):
        for _ in range(4): s = re.sub(r"\$\{(\w+)\}", lambda m: V.get(m[1], ""), s)
        return s
    def words(s):   # as cmake splits: quotes inside a word are part of it (-DVERSION="1.0")
        return [w[1:-1].replace('\\"', '"') if re.fullmatch(r'"[^"]*"', w) else w for w in re.findall(r'"(?:[^"\\]|\\.)*"(?=\s|$)|(?:[^\s"]|"[^"]*")+', ex(s))]
    for c, a in commands(path):
        if c == "if": off += 1; continue
        if c in ("else", "elseif") and off == 1 and c == "else": off = 0; V["_else"] = "1"; continue
        if c == "endif": off = max(0, off - 1); continue
        if c == "add_subdirectory": subs.append(words(a)[0]); continue   # (also behind an if: those ask for the target)
        if off: continue
        if c == "set": w = ex(a).split(None, 1); V[w[0]] = w[1].strip() if len(w) > 1 else ""
        elif c == "list":
            w = ex(a).split(None, 2)
            if w[0] == "APPEND" and len(w) > 2: V[w[1]] = (V.get(w[1], "") + " " + w[2]).strip()
        elif c == "include_directories": V["CPPFLAGS"] = V.get("CPPFLAGS", "") + "".join(" -I" + os.path.join(d, w) for w in words(a) if w not in ("BEFORE", "SYSTEM"))
        elif c == "add_definitions": V["CPPFLAGS"] = V.get("CPPFLAGS", "") + " " + ex(a)
        elif c == "file" and a.split()[0] == "GLOB": w = words(a); V[w[1]] = " ".join(f for p in w[2:] for f in sorted(glob.glob(os.path.join(d, p))))
        elif c == "llvm_multisource":
            w = words(a); src = w[1:] or V.get("Source", "").split() or sorted(f for e in ("c", "cpp", "cc", "C") for f in glob.glob(f"{d}/*.{e}"))
            fl = [("-I" + os.path.normpath(os.path.join(d, f[2:]))) if f.startswith("-I") else f for f in words(V.get("CPPFLAGS", "") + " " + V.get("CFLAGS", "")) if re.match(r"-[IDU]", f)]
            progs.append(dict(name=os.path.relpath(d, MS) + ("" if os.path.basename(d) == w[0] else ":" + w[0]), dir=d, src=[os.path.join(d, s) for s in src if not s.endswith((".h", ".y", ".l"))],
                              flags=fl, ld=[f for f in words(V.get("LDFLAGS", "")) if f.startswith("-l")], run=ex(V.get("RUN_OPTIONS", "")), tol=float(V.get("FP_TOLERANCE", 0) or 0)))
    for s in dict.fromkeys(subs):
        if os.path.exists(f"{d}/{s}/CMakeLists.txt"): read(f"{d}/{s}/CMakeLists.txt", V, progs)

def sh(cmd, cwd=None, t=600):
    try: r = subprocess.run(cmd, cwd=cwd, shell=isinstance(cmd, str), stdin=subprocess.DEVNULL, capture_output=True, timeout=t); return r.returncode, r.stdout, r.stderr.decode("utf-8", "replace")
    except subprocess.TimeoutExpired: return "time", b"", "timeout"

def alike(a, b, tol):
    if a == b: return True
    if not tol: return False
    x, y = a.split(), b.split()
    if len(x) != len(y): return False
    for p, q in zip(x, y):
        if p == q: continue
        try: p, q = float(p), float(q)
        except ValueError: return False
        if abs(p - q) > tol * max(abs(p), abs(q), 1): return False
    return True

def one(p):
    if any(not s.endswith(".c") for s in p["src"]): return p["name"], "c++", ""
    if not p["src"] or any(not os.path.exists(s) for s in p["src"]): return p["name"], "ref", "sources missing"
    W = tempfile.mkdtemp(prefix="ms-", dir=os.environ.get("TMPDIR")); out = {}
    try:
        inc = p["flags"] + ["-I" + p["dir"]]
        def build(label, how):
            os.makedirs(f"{W}/{label}.o")
            if how: # gcc: file by file, like gpucc
                for i, s in enumerate(p["src"]):
                    for std in ("gnu17", "gnu89"):
                        r = sh(["gcc", how, "-std=" + std, "-w", "-fpermissive", "-fcommon", "-ffp-contract=off"] + inc + ["-c", s, "-o", f"{W}/{label}.o/{i}.o"], p["dir"])
                        if not r[0]: break
                    if r[0]: return next((l for l in r[2].splitlines() if "error" in l), r[2][-200:])
            else:
                r = sh([G, "--outdir", f"{W}/{label}.o", "-fpermissive"] + inc + p["src"], p["dir"])
                if r[0]: return r[2][-300:] or f"status {r[0]}"
            r = sh(["gcc", "-Wl,-z,muldefs"] + sorted(glob.glob(f"{W}/{label}.o/*.o")) + ["-o", f"{W}/{label}", "-lm"] + p["ld"])
            return r[2][-300:] if r[0] else None
        def run(label):
            cwd = f"{W}/run.{label}"; shutil.copytree(p["dir"], cwd, symlinks=True)
            shutil.copy(f"{W}/{label}", f"{W}/prog")   # (the same argv[0] for all)
            r = sh(f"ulimit -s 65536; exec ../prog {p['run']}", cwd, A.time); return r[0], r[1]
        for l, h in (("g0", "-O0"), ("g2", "-O2")):
            e = build(l, h)
            if e: return p["name"], "ref", "gcc: " + e.strip().splitlines()[0][:150]
            out[l] = run(l)
        if out["g0"][0] == "time" or out["g0"][0] != out["g2"][0] or not alike(out["g0"][1], out["g2"][1], p["tol"]): return p["name"], "ref", f"gcc -O0 / -O2: {out['g0'][0]} / {out['g2'][0]}, {len(out['g0'][1])} / {len(out['g2'][1])} bytes"
        e = build("n", None)
        if e: return p["name"], "NOBUILD", " | ".join(e.strip().splitlines()[-2:])[:300]
        r = run("n")
        if r[0] != out["g0"][0]: return p["name"], "DIFFERS", f"exit {r[0]}, gcc {out['g0'][0]}"
        if not alike(r[1], out["g0"][1], p["tol"]):
            a, b = out["g0"][1].splitlines(), r[1].splitlines(); k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            return p["name"], "DIFFERS", f"line {k + 1}: gcc {a[k][:60] if k < len(a) else None!r} gpucc {b[k][:60] if k < len(b) else None!r}"
        return p["name"], "same", ""
    finally:
        if A.keep: shutil.copytree(W, os.path.join(A.keep, p["name"].replace("/", "_")), dirs_exist_ok=True)
        shutil.rmtree(W, ignore_errors=True)

progs = []; read(MS + "/CMakeLists.txt", {"ARCH": "x86", "ENDIAN": "little", "TARGET_OS": "Linux"}, progs)
progs = [p for p in progs if re.search(A.only, p["name"])]; n = {}
with cf.ThreadPoolExecutor(A.jobs) as ex:
    for name, st, why in ex.map(one, progs):
        n[st] = n.get(st, 0) + 1
        if st != "c++": print(f"{st:8s} {name}  {why}", flush=True)
print("total:", ", ".join(f"{v} {k}" for k, v in sorted(n.items())))
sys.exit(1 if n.get("DIFFERS") or n.get("NOBUILD") else 0)
