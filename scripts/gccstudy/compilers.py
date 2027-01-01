#!/usr/bin/env python3
"""Several compilers on all our programs: cycles and instructions of one run each, over gcc -O3.

  compilers.py build <label> ...     labels: gcc (-O3), gccz (-O3 -march=znver4), clang (-O3), clangz (-O3 -march=znver4), gpucc
  compilers.py run <label> ...       <work>/compilers.json; a program's builds run one after the other, in one timing slot
  compilers.py table                 ratios to gcc, and where a compiler beats all others

CLANG: a clang that compiles for x86-64 (the one of the ROCm toolchain does). GPUCC: default build-hip/gpucc. ONLY=program,... limits all.
The programs are those of gapclass.py and the rest of Olden and Rodinia, xz, mbedtls and PolyBench (PB_SIZE, default MEDIUM).
Contraction to FMA is off everywhere, so results are equal; outputs are compared (`differs` in the table)."""
import collections, glob, hashlib, json, math, os, re, shutil, subprocess, sys
import gapclass as G
import rodinia as R, speclike as S
HERE, W, B = G.HERE, G.W, G.B
CLANG = os.environ.get("CLANG", "clang"); GPUCC = os.environ.get("GPUCC", G.ROOT + "/build-hip/gpucc")
NOWARN = ["-w"] + ["-Wno-" + x for x in ("implicit-function-declaration", "implicit-int", "int-conversion", "incompatible-pointer-types", "return-type", "return-mismatch", "incompatible-function-pointer-types")]
C = {"gcc": ["gcc", "-O3"], "gccz": ["gcc", "-O3", "-march=znver4"], "clang": [CLANG] + NOWARN + ["-O3"], "clangz": [CLANG] + NOWARN + ["-O3", "-march=znver4"], "gpucc": None}
G.OARGS.update(health=["9", "30", "1"], mst=["2500"], perimeter=["10"], treeadd=["22"], voronoi=["300000", "20", "32", "7"])
PB = B + "/PolyBenchC-4.2.1"; KS = {os.path.basename(l.strip())[:-2]: l.strip()[2:] for l in open(PB + "/utilities/benchmark_list") if l.strip()}
ROD = [n for n in R.P if n not in ("myocyte",)]
NAMES = ["zlib", "zstd", "lua", "sqlite", "mbedtls", "x264", "xz", "lbm"] + list(G.OARGS) + ROD + list(KS)
ONLY = os.environ["ONLY"].split(",") if os.environ.get("ONLY") else NAMES


def program(n):
    if n in KS:
        d = ["-DPOLYBENCH_DUMP_ARRAYS"] if os.environ.get("PB_DUMP") else []
        return dict(src=[PB + "/" + KS[n]], fl=["-I" + PB + "/utilities", "-I" + PB + "/" + os.path.dirname(KS[n]), "-D%s_DATASET" % os.environ.get("PB_SIZE", "MEDIUM")] + d, h=["-I" + PB + "/utilities", PB + "/utilities/polybench.c"], args=[])
    if n == "lbm": return dict(src=[S.HERE + "/speclike_lbm.c"], fl=[], args=[])
    if n == "mbedtls":
        G.program("zlib"); I = "-I" + B + "/mbedtls-2.28.9/"
        return dict(src=sorted(glob.glob(B + "/mbedtls-2.28.9/library/*.c")), fl=[I + "include", I + "library", "-D_POSIX_C_SOURCE=200112L"], gf=["-std=c99"], h=[I + "include", W + "/rt_mbed_bench.c"], args=[])
    return G.program(n)


def tree(n, l):
    """x264 and xz: configured with gcc, compiled by a wrapper"""
    wrap = W + "/cc-" + l; exe = W + "/%s.%s" % (n, l); t = exe + ".tree"
    if C[l]:
        open(wrap, "w").write("#!/bin/bash\nfor a; do [ \"$a\" = -c ] && exec %s \"$@\" -ffp-contract=off %s; done\nexec gcc \"$@\"\n" % (" ".join(C[l][:1] + C[l][1:-1 if l in ("gcc", "clang") else None]), "")); os.chmod(wrap, 0o755); S.C.GCC = os.environ["GCC"] = wrap
    else: S.C.GPUCC = os.environ["GPUCC"] = GPUCC
    def post(d):
        if n != "x264": return
        q = d + "/config.h"; s = open(q).read().replace("#define HAVE_VECTOREXT 1", "#define HAVE_VECTOREXT 0"); open(q, "w").write(s)
        q = d + "/config.mak"; s = open(q).read().split("\n"); open(q, "w").write("\n".join(re.sub(r" -(ffast-math|fno-tree-vectorize|mpreferred-stack-boundary=\d)", "", x) if x.startswith("CFLAGS=") else x for x in s))
    v = {"x264": [S.ROOT + "/x264/x264-" + S.X264_COMMIT + "/configure", "--disable-asm", "--disable-opencl", "--disable-thread", "--disable-avs", "--disable-swscale", "--disable-lavf", "--disable-ffms",
                  "--disable-gpac", "--disable-lsmash", "--disable-interlaced", "--enable-static"],
         "xz": [S.ROOT + "/xz/xz-" + S.XZ_VER + "/configure", "--disable-shared", "--disable-nls", "--disable-assembler", "--disable-clmul-crc", "--enable-threads=no", "--disable-xzdec", "--disable-lzmadec", "--disable-lzmainfo",
                "--disable-scripts", "--disable-doc", "--enable-sandbox=no", "--disable-dependency-tracking", "ac_cv_header_immintrin_h=no", "ac_cv_header_cpuid_h=no", "CFLAGS=-O3", "CPPFLAGS=-DLZMA_RANGE_DECODER_CONFIG=0"]}[n]
    r = S.make_build(t, "gcc" if C[l] else "gpucc", v, post); os.environ.pop("GCC", None)
    if not r["ok"] or r.get("by_gcc"): print("  ", n, l, r.get("detail"), r.get("by_gcc"))
    if r["ok"]: shutil.copy(t + ("/x264" if n == "x264" else "/src/xz/xz"), exe)


def build(n, l):
    exe = W + "/%s.%s" % (n, l)
    if os.path.exists(exe): os.remove(exe)
    if n in ("x264", "xz"): return tree(n, l)
    p = program(n); od = exe + ".o"; shutil.rmtree(od, ignore_errors=True); os.makedirs(od); q = None
    if C[l]:
        ps = []; rc = 0
        for i, s in enumerate(p["src"]):
            f = [x for x in p.get("gf", []) if x != "-fpermissive" or l.startswith("gcc")]
            ps.append(subprocess.Popen(C[l] + ["-w", "-ffp-contract=off"] + p["fl"] + f + ["-c", s, "-o", "%s/%03d.o" % (od, i)], stderr=subprocess.PIPE))
            if len(ps) >= 3: e = ps.pop(0); q = e.communicate()[1]; rc |= e.returncode
            if rc: break
        for e in ps: t = e.communicate()[1]; rc |= e.returncode; q = t if e.returncode else q
    elif not (p.get("h") or p.get("stdin") or n == "lua"):
        r = subprocess.run([GPUCC, "-w"] + p["fl"] + p.get("pf", []) + p["src"] + G.stubs(p) + ["-lm", "-o", exe], stderr=subprocess.PIPE); rc, q = r.returncode, r.stderr
    else: r = subprocess.run([GPUCC, "-w", "--outdir", od] + p["fl"] + p.get("pf", []) + p["src"], stderr=subprocess.PIPE); rc, q = r.returncode, r.stderr
    if not rc and not os.path.exists(exe):
        r = subprocess.run(["gcc", "-O2", "-w"] + p.get("h", []) + G.stubs(p) + sorted(glob.glob(od + "/*.o")) + ["-o", exe, "-lm", "-lpthread", "-ldl"], stderr=subprocess.PIPE); rc, q = r.returncode, r.stderr
    shutil.rmtree(od, ignore_errors=True)
    if rc: print("  ", n, l, "FAILED", (q or b"").decode(errors="replace")[-300:].replace("\n", " | "))


def launch(n, l, pre):
    exe = W + "/%s.%s" % (n, l)
    if n == "xz":
        inp = W + "/xz.in"
        if not os.path.exists(inp): S.gen_xz_input(inp, 4)
        return subprocess.run(["taskset", "-c", G.CPU] + pre + [exe, "-6", "-T1", "-c", inp], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if n in KS or n in ("lbm", "mbedtls"): return subprocess.run(["timeout", "90", "setarch", "-R", "taskset", "-c", G.CPU] + pre + [exe], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return G.launch(n, l, pre)


G_program = G.program
G.program = lambda n: program(n) if n in KS or n in ("lbm", "mbedtls") else G_program(n)


def one(n, ls):
    tool = W + "/cnt"; out = {}
    if not os.path.exists(tool): G.sh(["gcc", "-O2", "-w", S.HERE + "/cnt.c", "-o", tool])
    for l in ls:
        if not os.path.exists(W + "/%s.%s" % (n, l)): continue
        r = launch(n, l, [tool]); m = re.search(rb"CNT instr (\d+) cycles (\d+) branches (\d+) brmiss (\d+) l1dmiss (\d+)", r.stderr)
        o = b"\n".join(x for x in r.stdout.split(b"\n") if not R.TIMING_LINE.search(x))
        if n == "x264": o = open(W + "/x264.%s.264" % l, "rb").read()
        out[l] = dict(zip(("ins", "cyc", "br", "brmiss", "l1d"), map(int, m.groups()))) if m else {}
        out[l].update(rc=r.returncode, out=hashlib.sha1(o).hexdigest()[:10])
    p = W + "/compilers.json"; d = json.load(open(p)) if os.path.exists(p) else {}; d.setdefault(n, {}).update(out); json.dump(d, open(p, "w"), indent=1)
    print("%-14s" % n, "  ".join("%s %d/%d%s" % (l, v.get("cyc", 0) / 1e6, v.get("ins", 0) / 1e6, " rc %d" % v["rc"] if v["rc"] else "") for l, v in out.items()), flush=True)


def table():
    d = json.load(open(W + "/compilers.json")); ls = [l for l in C if l != "gcc"]; gm = lambda v: math.exp(sum(map(math.log, v)) / len(v)) if v else 0
    print("| program | gcc -O3, M cycles | " + " | ".join(l + s for s in (", cycles", ", instr.") for l in ls) + " |\n|---|" + "---:|" * (1 + 2 * len(ls)))
    acc = collections.defaultdict(list)
    for n in NAMES:
        if n not in d or not d[n].get("gcc", {}).get("cyc"): continue
        g = d[n]["gcc"]; row = []
        for k in ("cyc", "ins"):
            for l in ls:
                v = d[n].get(l)
                if not v or v["rc"] or not v.get("cyc"): row.append("-"); continue
                q = v[k] / g[k]; row.append("%.2f%s" % (q, " differs" if v["out"] != g["out"] and k == "cyc" else "")); acc["PolyBench" if n in KS else "others", k, l].append(q)
        print("| %s | %.0f | %s |" % (n, g["cyc"] / 1e6, " | ".join(row)))
    for s in ("others", "PolyBench"): print("| **%s, mean** | | %s |" % (s, " | ".join("%.2f" % gm(acc[s, k, l]) for k in ("cyc", "ins") for l in ls)))


def main():
    a = sys.argv[1:]
    if a[0] == "build":
        open(W + "/stub.c", "w").write("double omp_get_wtime(void){return 0;}\nvoid omp_set_num_threads(int n){}\nint omp_get_thread_num(void){return 0;}\nint omp_get_num_threads(void){return 1;}\nint omp_get_max_threads(void){return 1;}\n")
        open(W + "/stubt.c", "w").write("long time(long*t){if(t)*t=1;return 1;}\n")
        for n in ONLY:
            for l in a[1:]: build(n, l)
            print(n, flush=True)
    elif a[0] == "one": one(a[1], a[2:])
    elif a[0] == "run":
        slot = os.path.expanduser("~/src/gpucc-wt/tools/timeit.sh"); pre = [slot] if os.path.exists(slot) else []
        for n in ONLY: subprocess.run(pre + [sys.executable, __file__, "one", n] + a[1:])
    else: table()


if __name__ == "__main__": main()
