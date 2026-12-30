#!/usr/bin/env python3
"""Writes units.json for the experiment of docs/llm-rewrite.md: tests/hip/loops.c, the 30 PolyBench/C
kernels and the Rodinia C programs (the tables of scripts/suites/). Usage: make_units.py > units.json"""
import json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
BENCH = os.path.abspath(os.environ.get("GPUCC_BENCH", os.path.join(ROOT, "benchmarks")))
sys.path.insert(0, os.path.join(ROOT, "scripts", "suites"))

units = [dict(name="loops", root="@repo", src="tests/hip/loops.c", licence="MIT (this repository)",
              strip=r"[ \t]+[0-9.]+$",      # the milliseconds column
              inputs=[dict(name="own")], skip=["main", "now_ms"])]

PB = os.path.join(BENCH, "PolyBenchC-4.2.1")
ODD = [7, 9, 5, 11, 13, 3]
for line in open(os.path.join(PB, "utilities", "benchmark_list")):
    rel = os.path.normpath(line.strip())
    if not rel:
        continue
    name = os.path.basename(rel)[:-2]
    hdr = open(os.path.join(PB, rel[:-2] + ".h")).read()
    mini = hdr[hdr.index("ifdef MINI_DATASET"):hdr.index("ifdef SMALL_DATASET")]
    dims = re.findall(r"define\s+(\w+)\s+\d+", mini)
    odd = ["-D%s=%d" % (d, 4 if d == "TSTEPS" else ODD[i % len(ODD)]) for i, d in enumerate(dims)]
    tiny = ["-D%s=%d" % (d, 1) for d in dims]
    base = ["-DPOLYBENCH_DUMP_ARRAYS"]
    units.append(dict(
        name="polybench/" + name, root="PolyBenchC-4.2.1", src=rel, others=["utilities/polybench.c"], flags=["-I", "utilities"],
        licence="PolyBench/C 4.2.1 licence (BSD-style, Ohio State University; see its LICENSE.txt)",
        focus=["kernel_" + name.replace("-", "_")],
        inputs=[dict(name="mini", flags=base + ["-DMINI_DATASET"], fuzz=True),
                dict(name="small", flags=base + ["-DSMALL_DATASET"]),
                dict(name="odd", flags=base + odd),
                dict(name="tiny", flags=base + tiny),
                dict(name="large", flags=base + ["-DLARGE_DATASET"], sanitize=False, timeout=900)]))

import rodinia as R
HOT = {  # the file holding each program's hot loops, and the functions in it worth a prompt (None: all)
    "backprop": ("backprop/backprop.c", None), "b+tree": ("b+tree/kernel/kernel_cpu.c", None),
    "heartwall": ("heartwall/main.c", None), "hotspot3D": ("hotspot3D/3D.c", None),
    "kmeans": ("kmeans/kmeans_openmp/kmeans_clustering.c", None), "lavaMD": ("lavaMD/kernel/kernel_cpu.c", None),
    "leukocyte": ("leukocyte/OpenMP/find_ellipse.c", None), "lud": ("lud/omp/lud_omp.c", None),
    "myocyte": ("myocyte/main.c", None), "nn": ("nn/nn_openmp.c", None),
    "particlefilter": ("particlefilter/ex_particle_OPENMP_seq.c", None), "srad_v1": ("srad/srad_v1/main.c", None),
}
for name, p in sorted(R.P.items()):
    src, focus = HOT[name]
    others = [s for s in p["src"] if s != src]
    units.append(dict(
        name="rodinia/" + name.replace("+", "p"), root="gpu-rodinia/openmp", src=src, others=others,
        stubs=["rodinia_stub/omp_stub.c"] + (["rodinia_stub/fixed_time.c"] if p.get("fixed_time") else []),
        flags=["-I", "@suites/rodinia_stub"] + p.get("flags", []), std=[p.get("std", "-std=gnu17"), "-fpermissive"],
        licence="Rodinia 3.1 licence (BSD-style, University of Virginia; see its LICENSE)",
        focus=focus, rundir=os.path.join("openmp", p.get("rundir", name)), links={"data": "@rodinia-data"},
        copy=p.get("copy", []), args=p["args"], ignore=R.TIMING_LINE.pattern.decode(), inputs=[dict(name="own", sanitize=True)]))
json.dump(units, sys.stdout, indent=1)
