#!/usr/bin/env python3
"""Rodinia 3.1 openmp/ C programs with gpucc, built WITHOUT OpenMP (single-threaded).

Usage: scripts/suites/rodinia.py [program ...]
Sources: benchmarks/gpu-rodinia/openmp. Data: $RODINIA_DATA, else benchmarks/gpu-rodinia/data when it
is populated, else benchmarks/rodinia-data (see scripts/suites/README.md for how to fetch it).

Per program: gcc -O1 gives the reference output (stdout without its timing lines, plus every file the
program writes), gcc -O3 and gpucc are timed (whole-program wall time, and the hot region the program
itself reports where it prints one). <omp.h> resolves to scripts/suites/rodinia_stub. Three programs need help to be comparable at all:
lavaMD and particlefilter seed rand() from time() (a fixed time() is linked in), and myocyte prints
no results (its own commented-out result print is enabled in a scratch copy of the source).
The C++ programs (bfs, cfd, hotspot, nw, pathfinder, streamcluster, mummergpu, srad_v2) are skipped.
"""
import glob, os, re, shutil, sys
import common as C

SRC = os.path.join(C.BENCH, "gpu-rodinia", "openmp")
STUB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rodinia_stub")
TIMING_LINE = re.compile(rb"(?i)time|took|seconds| s,|^\s*[0-9.]+ s\s*$")
RUN_TIMEOUT = 900


def data_root():
    d = os.environ.get("RODINIA_DATA")
    if d:
        return os.path.abspath(d)
    d = os.path.join(C.BENCH, "gpu-rodinia", "data")
    if os.path.isdir(d) and [x for x in os.listdir(d) if not x.startswith(".")]:
        return d
    return os.path.join(C.BENCH, "rodinia-data")


def meschach():
    mk = open(os.path.join(SRC, "leukocyte", "meschach_lib", "makefile")).read()
    part = mk[mk.index("\nLIST1"):mk.index("\nALL_LISTS")]
    return sorted(set("leukocyte/meschach_lib/" + o[:-2] + ".c" for o in re.findall(r"[a-z0-9]+\.o", part)))


# name: sources (relative to openmp/), flags, run arguments, data files needed (relative to the data
# root), files copied into the run directory, (regex, scale to seconds) of the hot region or None.
P = {
 "backprop": dict(src=["backprop/backprop.c", "backprop/facetrain.c", "backprop/imagenet.c", "backprop/backprop_kernel.c"],
                  args=["65536"]),
 "b+tree": dict(src=["b+tree/main.c", "b+tree/kernel/kernel_cpu.c", "b+tree/kernel/kernel_cpu_2.c",
                     "b+tree/util/timer/timer.c", "b+tree/util/num/num.c"],
                args=["core", "2", "file", "../../data/b+tree/mil.txt", "command", "../../data/b+tree/command.txt"],
                data=["b+tree/mil.txt", "b+tree/command.txt"], hot=(r"([0-9.]+) s,.*CPU/MCPU: KERNEL", 1)),
 "heartwall": dict(src=["heartwall/main.c", "heartwall/AVI/avilib.c", "heartwall/AVI/avimod.c"],
                   flags=["-DOUTPUT", "-I", "heartwall/AVI"], args=["../../data/heartwall/test.avi", "20", "4"],
                   data=["heartwall/test.avi"]),
 "hotspot3D": dict(src=["hotspot3D/3D.c"], data=["hotspot3D/power_512x8", "hotspot3D/temp_512x8"],
                   args=["512", "8", "100", "../../data/hotspot3D/power_512x8", "../../data/hotspot3D/temp_512x8", "output.out"],
                   hot=(r"Time: ([0-9.]+) \(s\)", 1)),
 "kmeans": dict(src=["kmeans/kmeans_openmp/cluster.c", "kmeans/kmeans_openmp/getopt.c", "kmeans/kmeans_openmp/kmeans.c",
                     "kmeans/kmeans_openmp/kmeans_clustering.c"],
                args=["-n", "4", "-i", "../../data/kmeans/kdd_cup"], data=["kmeans/kdd_cup"],
                hot=(r"Time for process: ([0-9.]+)", 1)),
 "lavaMD": dict(src=["lavaMD/main.c", "lavaMD/kernel/kernel_cpu.c", "lavaMD/util/num/num.c", "lavaMD/util/timer/timer.c"],
                flags=["-DOUTPUT"], fixed_time=True, args=["-cores", "4", "-boxes1d", "10"], hot=(r"([0-9.]+) s,.*CPU/MCPU: KERNEL", 1)),
 "leukocyte": dict(src=["leukocyte/OpenMP/detect_main.c", "leukocyte/OpenMP/avilib.c", "leukocyte/OpenMP/find_ellipse.c",
                        "leukocyte/OpenMP/track_ellipse.c", "leukocyte/OpenMP/misc_math.c"] + meschach(),
                   flags=["-DOUTPUT", "-DHAVE_CONFIG_H", "-I", "leukocyte/meschach_lib"], std="-std=gnu89",
                   args=["5", "4", "../../data/leukocyte/testfile.avi"], data=["leukocyte/testfile.avi"],
                   hot=(r"(?:GICOV computation|MGVF computation): ([0-9.]+) seconds", 1)),
 "lud": dict(src=["lud/omp/lud.c", "lud/omp/lud_omp.c", "lud/common/common.c"], flags=["-I", "lud/common"],
             args=["-i", "../../data/lud/2048.dat"], data=["lud/2048.dat"], hot=(r"Time consumed\(ms\): ([0-9.]+)", 1e-3)),
 "myocyte": dict(src=["myocyte/main.c"], prep="myocyte", args=["100", "1", "0", "4"], data=["myocyte/y.txt", "myocyte/params.txt"],
                 hot=(r"([0-9.]+) s,.*RUN COMPUTATION", 1)),
 "nn": dict(src=["nn/nn_openmp.c"], args=["filelist_4", "5", "30", "90"], copy=["nn/filelist_4"],
            data=["nn/cane4_0.db", "nn/cane4_1.db", "nn/cane4_2.db", "nn/cane4_3.db"], hot=(r"total time :\s*([0-9.]+) s", 1)),
 "particlefilter": dict(src=["particlefilter/ex_particle_OPENMP_seq.c"], fixed_time=True, args=["-x", "128", "-y", "128", "-z", "10", "-np", "10000"],
                        hot=(r"PARTICLE FILTER TOOK ([0-9.]+)", 1)),
 "srad_v1": dict(src=["srad/srad_v1/main.c"], rundir="srad/srad_v1", args=["100", "0.5", "502", "458", "4"], data=["srad/image.pgm"],
                 hot=(r"([0-9.]+) s,.*: COMPUTE", 1)),
}
CXX = ["bfs", "cfd", "hotspot", "nw", "pathfinder", "streamcluster", "mummergpu", "srad_v2"]


def execute(name, p, exe, tag, W):
    """Run in a fresh W/tag/openmp/name directory (the run commands use ../../data).
    Returns (rc, comparable output, wall seconds, hot-region seconds or None)."""
    top = os.path.join(W, name + "." + tag)
    cwd = os.path.join(top, "openmp", p.get("rundir", name))
    shutil.rmtree(top, ignore_errors=True)
    os.makedirs(cwd)
    os.symlink(data_root(), os.path.join(top, "data"))
    for f in p.get("copy", []):
        shutil.copy(os.path.join(SRC, f), cwd)
    rc, out, err, wall = C.run([exe] + p["args"], RUN_TIMEOUT, cwd=cwd)
    keep = b"\n".join(l for l in out.split(b"\n") if not TIMING_LINE.search(l))
    files = {}
    for f in sorted(os.listdir(cwd)):
        if f not in [os.path.basename(c) for c in p.get("copy", [])]:
            files[f] = open(os.path.join(cwd, f), "rb").read()
    hot = None
    if p.get("hot"):
        m = re.findall(p["hot"][0], out.decode("utf-8", "replace"))
        if m:
            hot = sum(float(x) for x in m) * p["hot"][1]
    shutil.rmtree(top, ignore_errors=True)
    return rc, (keep, files), wall, hot


def prep_myocyte(W):
    """Scratch copy of myocyte with the suite's own (commented-out) result print switched on."""
    d = os.path.join(W, "myocyte.src")
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(os.path.join(SRC, "myocyte"), d)
    lines = open(os.path.join(d, "main.c"), errors="replace").read().split("\n")
    a = next(i for i, l in enumerate(lines) if "// // print results" in l)
    b = next(i for i, l in enumerate(lines) if i > a and "time4 = get_time" in l)
    for i in range(a, b):
        lines[i] = re.sub(r"^(\s*)// ", r"\1", lines[i])
    open(os.path.join(d, "main.c"), "w").write("\n".join(lines))
    return [os.path.join(d, "main.c")]


def one(name, W):
    p = P[name]
    r = {"name": name, "files": len(p["src"])}
    srcs = prep_myocyte(W) if p.get("prep") == "myocyte" else p["src"]
    flags = ["-I", STUB] + p.get("flags", [])
    stub = os.path.join(W, "fixed_time.o" if p.get("fixed_time") else "omp_stub.o")
    gflags = [p.get("std", "-std=gnu17"), "-fpermissive", "-ffp-contract=off"] + flags
    exe = {}
    for opt in ("-O1", "-O3"):
        exe[opt] = os.path.join(W, name + ".gcc" + opt)
        ok, err = C.gcc_build(srcs + [stub], exe[opt], gflags, opt=opt, cwd=SRC)
        if not ok:
            r.update(result="gcc-fail", detail=err[-400:])
            return r
    # gpucc: build first, so a program without data still gets a build verdict
    eg = os.path.join(W, name + ".gpu")
    st, msg = C.gpucc_build(srcs, eg, ["-fpermissive"] + flags, os.path.join(W, name + ".o"), libs=[stub, "-lm"], cwd=SRC)
    r["build"] = st
    if st != "ok":
        r.update(result="gpucc-" + st, detail=msg[-600:])
    missing = [d for d in p.get("data", []) if not os.path.exists(os.path.join(data_root(), d))]
    if missing:
        r["result"] = r.get("result", "built, not run (no data)")
        return r
    rc1, ref, _, _ = execute(name, p, exe["-O1"], "gccO1", W)
    rc3, out3, w3, h3 = execute(name, p, exe["-O3"], "gccO3", W)
    _, _, w3b, h3b = execute(name, p, exe["-O3"], "gccO3", W)
    r.update(gcc_O3_wall=min(w3, w3b), gcc_O3_hot=min(h3, h3b) if h3 is not None and h3b is not None else None,
             gcc_O3_same_as_O1=out3 == ref)
    if st != "ok":
        return r
    comparable = out3 == ref
    tries = []
    for attempt in range(C.RETRIES):
        if attempt:
            st, msg = C.gpucc_build(srcs, eg, ["-fpermissive"] + flags, os.path.join(W, name + ".o"), libs=[stub, "-lm"], cwd=SRC)
            if st != "ok":
                tries.append("compile-" + st if st in ("crash", "timeout") else st)
                C.note("retry", what="rodinia " + name, attempt=attempt + 1, why="gpucc " + C.describe())
                continue
        rc, out, wg, hg = execute(name, p, eg, "gpucc", W)
        good = out == ref and rc >= 0 and rc != 124
        r["exit_codes"] = "same" if rc == rc1 else "gcc %d, gpucc %d" % (rc1, rc)
        tries.append("match" if good else "run-timeout" if rc == 124 else "run-crash" if rc < 0 else "wrong")
        if not good and attempt + 1 < C.RETRIES:
            C.note("retry", what="rodinia " + name, attempt=attempt + 1, why="program " + tries[-1])
        if good or attempt == C.RETRIES - 1:
            _, _, wg2, hg2 = execute(name, p, eg, "gpucc", W)
            r.update(gpucc_wall=min(wg, wg2), gpucc_hot=min(hg, hg2) if hg is not None and hg2 is not None else None)
            break
    r["tries"] = tries
    r["result"] = ("pass" if len(tries) == 1 else "flaky") if tries[-1] == "match" else tries[-1]
    if not comparable and tries[-1] == "wrong":
        r["result"] = "not comparable"      # the program's output depends on the compiler (undefined behaviour)
    return r


def f(x, nd=3):
    return "-" if x is None else "%.*f" % (nd, x)


def main():
    C.need(SRC, "gpu-rodinia")
    names = [a for a in sys.argv[1:] if a in P] or sorted(P)
    W = C.workdir("rodinia")
    C.run([C.GCC, "-O2", "-c", os.path.join(STUB, "omp_stub.c"), "-o", os.path.join(W, "omp_only.o")], 60)
    C.run([C.GCC, "-O2", "-c", os.path.join(STUB, "fixed_time.c"), "-o", os.path.join(W, "time_only.o")], 60)
    C.run(["ld", "-r", os.path.join(W, "omp_only.o"), "-o", os.path.join(W, "omp_stub.o")], 60)
    C.run(["ld", "-r", os.path.join(W, "omp_only.o"), os.path.join(W, "time_only.o"), "-o", os.path.join(W, "fixed_time.o")], 60)
    res = [one(n, W) for n in names]
    md = ["| program | C files | gpucc build | output vs gcc -O1 | attempts | exit code | gcc -O3 s | gpucc s | ratio | hot region gcc -O3 s | hot region gpucc s | hot ratio |",
          "|---|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in res:
        a, g = r.get("gcc_O3_wall"), r.get("gpucc_wall")
        ha, hg = r.get("gcc_O3_hot"), r.get("gpucc_hot")
        md.append("| %s | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            r["name"], r["files"], r.get("build", "-"), r["result"], " ".join(r.get("tries", [])), r.get("exit_codes", "-"), f(a), f(g),
            f(g / a if a and g else None, 2), f(ha, 4), f(hg, 4), f(hg / ha if ha and hg else None, 2)))
    md += ["", "Not attempted (C++): " + ", ".join(CXX) + "."]
    for r in res:
        if r.get("detail"):
            md += ["", "%s: `%s`" % (r["name"], " ".join(r["detail"].split())[:400])]
        if r.get("gcc_O3_same_as_O1") is False:
            md += ["", "%s: gcc -O3 output differs from gcc -O1, so the output depends on the compiler and is no correctness check." % r["name"]]
    text = "\n".join(md) + "\n"
    print(text)
    C.save("rodinia.json", res)
    C.save("rodinia.md", text)
    sys.exit(C.finish(0))


if __name__ == "__main__":
    main()
