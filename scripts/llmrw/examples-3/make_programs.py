#!/usr/bin/env python3
"""Writes programs.json for docs/llm-rewrite-3.md: four programs of the second round and four of Rodinia 3.1."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
T = json.load(open(os.path.join(HERE, "targets.json"))) if os.path.exists(os.path.join(HERE, "targets.json")) else {}
GNUC4 = ["-D__GNUC__=4", "-D__GNUC_MINOR__=8"]
out = []
for p in json.load(open(os.path.join(HERE, "..", "examples-branchy", "programs.json"))):
    if p["name"] in ("zlib", "zstd", "sqlite", "x264"):
        p.update(base="../examples-branchy", targets=T.get(p["name"], []))
        p["gpucc_flags"] = [f for f in p.get("gpucc_flags", []) if "loat128=" not in f]
        out.append(p)
R = "gpu-rodinia/openmp"
TIMES = r"(?i)time|took|seconds| s,|^\s*[0-9.]+ s\s*$"


def rod(name, files, args, inputs, flags=()):
    out.append(dict(name=name, root=R, files=files, licence="Rodinia (BSD style)", ignore=TIMES, harness="harness/stub.c",
                    flags=["-I@repo/scripts/suites/rodinia_stub"] + list(flags), gcc_flags=["-std=gnu17", "-fpermissive"], gpucc_flags=["-fpermissive"],
                    libs=["-lm"], targets=T.get(name, []),
                    inputs=[dict(name="bench", args=args, bench=True, sanitize=False)] + [dict(name="in%d" % k, args=a) for k, a in enumerate(inputs)]))


D = "@repo/benchmarks/rodinia-data/"
rod("particlefilter", ["particlefilter/ex_particle_OPENMP_seq.c"], "-x 128 -y 128 -z 10 -np 10000".split(),
    ["-x 32 -y 48 -z 5 -np 1000".split(), "-x 16 -y 16 -z 3 -np 7".split()])
rod("kmeans", ["kmeans/kmeans_openmp/*.c"], ["-n", "4", "-i", D + "kmeans/kdd_cup"], [["-n", "1", "-i", D + "kmeans/100"]])
rod("lavaMD", ["lavaMD/main.c", "lavaMD/kernel/kernel_cpu.c", "lavaMD/util/num/num.c", "lavaMD/util/timer/timer.c"],
    "-cores 4 -boxes1d 10".split(), ["-cores 1 -boxes1d 2".split()], ["-DOUTPUT"])
rod("lud", ["lud/omp/lud.c", "lud/omp/lud_omp.c", "lud/common/common.c"], ["-i", D + "lud/2048.dat"], ["-s 64 -v".split(), "-s 208 -v".split()], ["-I@root/lud/common"])
for p in out:
    p["local"] = True
json.dump(out, sys.stdout, indent=1)
