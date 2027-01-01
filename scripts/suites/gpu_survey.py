#!/usr/bin/env python3
"""Where the time of numerical programs goes: the measured half of docs/gpu-offload.md, "Survey". The other half, which functions form
a phase (computations one after the other on the same arrays) and what each computes, is read from the sources.
    gpu_survey.py OUT.jsonl [name ...]      programs already in OUT.jsonl are skipped; a name may be a regular expression
Every program once: gcc -O3 -g, one sampled run. Per program: wall and processor seconds, largest memory in use, the
functions (inlined ones by their own name) with 3% of the samples or more, and for the loops with that much what the offload pass says today.
PROGRAMS: a programs.json of scripts/llmrw/hunt/suite.py. FILTER, EV: the built tests/hip/offload/survey_filter.cpp and scripts/llmrw/ev.c."""
import collections, json, os, re, shutil, subprocess, sys, tempfile, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, "..", "..")); B = os.path.join(ROOT, "benchmarks")
W = os.path.abspath(os.environ.get("SUITES_WORK") or tempfile.mkdtemp(prefix="gpusurvey-")); os.makedirs(W, exist_ok=True)
FILTER, EV = os.environ["FILTER"], os.environ["EV"]
ENV = {k: v for k, v in os.environ.items() if k != "LD_PRELOAD"}


def programs():
    r = []
    P = B + "/PolyBenchC-4.2.1"
    for l in open(P + "/utilities/benchmark_list"):
        f = os.path.normpath(os.path.join(P, l.strip())); fl = ["-DLARGE_DATASET", "-I", P + "/utilities"]
        r.append(dict(name="poly/" + os.path.basename(f)[:-2], units=[dict(src=f, cwd=os.path.dirname(f), flags=fl), dict(src=P + "/utilities/polybench.c", cwd=P, flags=fl)], args=[], libs=[]))
    sys.path.insert(0, HERE); import rodinia as R
    for n, p in R.P.items():
        if n == "myocyte": continue
        stub = [dict(src=os.path.join(R.STUB, "omp_stub.c"), cwd=R.STUB, flags=["-I", R.STUB])]
        r.append(dict(name="rodinia/" + n, units=[dict(src=os.path.join(R.SRC, s), cwd=R.SRC, flags=[p.get("std", "-std=gnu17"), "-I", R.STUB] + p.get("flags", [])) for s in p["src"]] + stub, args=p["args"], libs=[], rod=(n, p, R.SRC, R.data_root())))
    f = HERE + "/speclike_lbm.c"; r.append(dict(name="speclike/lbm", units=[dict(src=f, cwd=HERE, flags=[])], args=[], libs=[]))
    for p in json.load(open(os.environ["PROGRAMS"])):
        i = p["inputs"][0]; u = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.environ["PROGRAMS"])), p["db"])))
        for x in u: x["flags"] = p["gcc_flags"] + (["-std=gnu17"] if re.match("DOE|TSVC|Rodinia|S_Misc", p["name"]) else []) + x["flags"]
        r.append(dict(name=p["name"], units=u, args=i["args"], stdin=i.get("stdin"), libs=p["libs"], copy=p.get("src_dir")))
    return r


def one(p):
    d = os.path.join(W, re.sub(r"\W", "_", p["name"])); shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    objs, jobs = [], []
    for k, u in enumerate(p["units"]):
        o = "%s/%d.o" % (d, k); objs.append(o)
        jobs.append(subprocess.Popen(["gcc", "-O3", "-g", "-w", "-fpermissive", "-c", u["src"], "-o", o] + u["flags"], cwd=u["cwd"], env=ENV, stderr=subprocess.DEVNULL))
        if len(jobs) >= 3: jobs.pop(0).wait()
    for j in jobs: j.wait()
    exe = d + "/exe"
    q = subprocess.run(["gcc", "-no-pie"] + objs + ["-o", exe] + p["libs"] + ["-lm", "-lpthread"], env=ENV, capture_output=True, text=True)
    if q.returncode: return dict(name=p["name"], error="build: " + q.stderr[-200:])
    cwd = d + "/run"
    if p.get("rod"):
        n, rp, src, data = p["rod"]; cwd = os.path.join(d, "run/openmp", rp.get("rundir", n)); os.makedirs(cwd)
        os.symlink(data, d + "/run/data")
        for f in rp.get("copy", []): shutil.copy(os.path.join(src, f), cwd)
    elif p.get("copy"): shutil.copytree(p["copy"], cwd)
    else: os.makedirs(cwd)
    t0 = time.time()
    try: pid = subprocess.Popen(["taskset", "-c", os.environ.get("BENCH_CPU", "5"), "timeout", "60", EV, "cycles", "1000003", d + "/samples", exe] + p["args"], cwd=cwd, env=ENV, stdin=open(p["stdin"]) if p.get("stdin") else subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError as e: return dict(name=p["name"], error=str(e))
    _, st, ru = os.wait4(pid.pid, 0); wall = time.time() - t0
    if os.waitstatus_to_exitcode(st) == 124: shutil.rmtree(d); return dict(name=p["name"], error="60 s are not enough")
    ad = [l.strip() for l in open(d + "/samples") if l.strip()] if os.path.exists(d + "/samples") else []
    r = dict(name=p["name"], wall=round(wall, 3), user=round(ru.ru_utime, 3), mb=ru.ru_maxrss >> 10, rc=os.waitstatus_to_exitcode(st))
    if ru.ru_utime < 0.1 or not ad: shutil.rmtree(d); return r
    c = collections.Counter(ad)
    out = subprocess.run(["addr2line", "-f", "-e", exe], input="\n".join(c), capture_output=True, text=True).stdout.split("\n")
    at, fns = collections.Counter(), collections.Counter()
    for k, a in enumerate(c):
        m = re.match(r"(.*):(\d+)", out[2 * k + 1]) if 2 * k + 1 < len(out) else None
        fns[out[2 * k] if m else "[libraries]"] += c[a]
        if m: at[(os.path.realpath(m[1]), int(m[2]))] += c[a]
    r["fns"] = [[f, round(v / len(ad), 3)] for f, v in fns.most_common() if v >= 0.03 * len(ad)]
    hot, seen, files = [], set(), {g for g, _ in at}
    for u in p["units"]:
        if os.path.realpath(u["src"]) not in files: continue
        pp = subprocess.run(["gcc", "-E", u["src"]] + u["flags"], cwd=u["cwd"], env=ENV, capture_output=True).stdout
        try: ls = subprocess.run([FILTER], input=pp, capture_output=True, timeout=60).stdout.decode("latin1").split("\n")
        except subprocess.TimeoutExpired: continue
        for l in ls:
            w = l.split("\t")
            if len(w) < 6: continue
            f = os.path.realpath(os.path.join(u["cwd"], w[0])); a, b = int(w[1]), int(w[2])
            if (f, a, b) in seen: continue
            seen.add((f, a, b)); n = sum(v for (g, k), v in at.items() if g == f and a <= k <= b)
            if n >= 0.03 * len(ad): hot.append(dict(file=os.path.basename(f), a=a, b=b, share=round(n / len(ad), 3), why=w[5]))
    r["loops"] = hot
    shutil.rmtree(d, ignore_errors=True)
    return r


if __name__ == "__main__":
    out = sys.argv[1]; names = sys.argv[2:]
    done = {json.loads(l)["name"] for l in open(out)} if os.path.exists(out) else set()
    for p in programs():
        if p["name"] in done or (names and not any(re.fullmatch(n, p["name"]) for n in names)): continue
        r = one(p); open(out, "a").write(json.dumps(r) + "\n")
        print(r["name"], r.get("error") or "%.2f s" % r["user"], flush=True)
