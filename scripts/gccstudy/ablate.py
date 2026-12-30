#!/usr/bin/env python3
"""GCC ablation driver: build the benchmark workloads with one compiler variant and read hardware counters.

  ablate.py one   <variant-name> <cpu> <compiler flags...>     build + run one variant, CSV rows on stdout
  ablate.py gpucc <variant-name> <cpu> [gpucc flags...]        the same workloads compiled by gpucc
  ablate.py sweep <variants.txt> <out.csv> [--cpus 8-13] [--measure-cpus 14,15] [--reps 3]
                                                               many variants: builds on --cpus, counter runs
                                                               on --measure-cpus (kept free of builds)
  ablate.py build <name> <cpu> <flags...> / measure <name> <cpu>   the two halves of "one"

variants.txt: one variant per line, "name<TAB or spaces>flags"; '#' starts a comment.
A variant whose name is already in out.csv is skipped, so a sweep can be resumed or extended.

Workloads (sources under benchmarks/, same files, defines and drivers as scripts/bench_runtime_hip.py):
  zlib, zstd, mbedtls (SHA-256), lua (fib 35), lua_mix (tests/hip/lua_mix.lua), sqlite (300k-row script),
  sqlite_mix (tests/hip/sqlite_mix.sql), loops:<kernel> (tests/hip/loops.c, twelve kernels),
  pb:<kernel> (PolyBench/C kernels, timed region only).
Only the files that execute in the benchmark are rebuilt per variant ("hot" files); files that are linked
but never run (zstd's lazy/opt/ldm/mt strategies, sqlite's shell.c front end, the test drivers) are compiled
once with gcc -O2 and shared by every variant, gpucc included.

Counters: user-mode instructions, cycles, branches, branch misses, L1D read misses (cnt.c); for loops and
PolyBench the per-kernel instruction and cycle counts come from kclock.c (an LD_PRELOAD shim that samples
the counters at the program's own timer calls).

Environment: GCCSTUDY_WORK (scratch directory, required), GCC (default gcc), GPUCC (path of the gpucc
binary for the gpucc mode), GCCSTUDY_PB (PolyBench dataset per kernel, default below).
"""
import glob, hashlib, os, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", ".."))
BENCH = os.path.join(REPO, "benchmarks")
WORK = os.environ.get("GCCSTUDY_WORK")
GCC = os.environ.get("GCC", "gcc")
GPUCC = os.environ.get("GPUCC", os.path.join(REPO, "build-hip", "gpucc"))
HDR = "variant,workload,instr,cycles,branches,brmiss,l1dmiss,text_bytes,ok,flags"

PB = {  # kernel -> (directory under PolyBenchC-4.2.1, dataset)
    "gemm": ("linear-algebra/blas/gemm", "LARGE"),
    "heat-3d": ("stencils/heat-3d", "MEDIUM"),
    "lu": ("linear-algebra/solvers/lu", "MEDIUM"),
    "fdtd-2d": ("stencils/fdtd-2d", "MEDIUM"),
    "floyd-warshall": ("medley/floyd-warshall", "MEDIUM"),
    "jacobi-2d": ("stencils/jacobi-2d", "MEDIUM"),
}
LOOP_KERNELS = ["sum_u32", "dot_i32", "saxpy_f32", "dot_f64", "matmul_f64", "stencil_f32", "histogram",
                "prefix_sum", "xorshift_mix", "count_if", "byte_scale", "nbody_f64"]

ZLIB_HARNESS = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include "zlib.h"
int main(void) {
    size_t N = 4 * 1024 * 1024;
    unsigned char *src = malloc(N), *dst = malloc(N + 65536), *chk = malloc(N);
    for (size_t i = 0; i < N; i++) src[i] = (unsigned char)((i * 31 + (i >> 7)) & 0x3F);
    uLongf dlen = (uLongf)(N + 65536), clen = (uLongf)N;
    for (int rep = 0; rep < 20; rep++) {
    dlen = (uLongf)(N + 65536); clen = (uLongf)N;
    assert(compress2(dst, &dlen, src, (uLong)N, 6) == Z_OK);
    assert(uncompress(chk, &clen, dst, dlen) == Z_OK);
    }
    assert(clen == N && memcmp(src, chk, N) == 0);
    printf("zlib 4MB->%lu OK\n", (unsigned long)dlen);
    return 0;
}
"""
ZSTD_HARNESS = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include "zstd.h"
int main(void) {
    size_t N = 4 * 1024 * 1024;
    unsigned char *src = malloc(N), *dst = malloc(N + 65536), *chk = malloc(N);
    for (size_t i = 0; i < N; i++) src[i] = (unsigned char)((i * 31 + (i >> 7)) & 0x3F);
    size_t csz = 0, dsz = 0;
    for (int rep = 0; rep < 60; rep++) {
    csz = ZSTD_compress(dst, N + 65536, src, N, 3);
    assert(!ZSTD_isError(csz));
    dsz = ZSTD_decompress(chk, N, dst, csz);
    }
    assert(dsz == N && memcmp(src, chk, N) == 0);
    printf("zstd 4MB->%zu OK\n", csz);
    return 0;
}
"""
MBED_HARNESS = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include "mbedtls/sha256.h"
int main(void) {
    size_t N = 64 * 1024 * 1024;
    unsigned char *buf = malloc(N);
    for (size_t i = 0; i < N; i++) buf[i] = (unsigned char)(i & 0xFF);
    unsigned char out[32];
    assert(mbedtls_sha256_ret(buf, N, out, 0) == 0);
    printf("sha256_16MB=%02x%02x%02x%02x OK\n", out[0], out[1], out[2], out[3]);
    return 0;
}
"""
LUA_FIB = "local function fib(n) if n<2 then return n end return fib(n-1)+fib(n-2) end print(fib(35))"


def sqlite_script():
    return ("CREATE TABLE t(id INTEGER PRIMARY KEY, k INTEGER, v TEXT);\nBEGIN;\n"
            + "".join("INSERT INTO t VALUES(%d,%d,'row_%d');\n" % (i, (i * 37) % 1000, i) for i in range(300000))
            + "COMMIT;\nSELECT COUNT(*), SUM(k), AVG(k) FROM t WHERE k > 250;\n"
            "SELECT k, COUNT(*) FROM t GROUP BY k ORDER BY COUNT(*) DESC LIMIT 5;\n")


def programs():
    """name -> dict(hot=[files], cold=[files], flags=[...], gpu_flags=[...], libs=[...])"""
    z = BENCH + "/zlib-1.3.1"
    zs = BENCH + "/zstd-1.5.6/lib"
    mb = BENCH + "/mbedtls-2.28.9"
    sq = BENCH + "/sqlite-amalgamation-3470200"
    lu = BENCH + "/lua-5.4.7/src"
    zstd_all = sorted(f for d in ("common", "compress", "decompress") for f in glob.glob("%s/%s/*.c" % (zs, d)))
    zstd_cold = [f for f in zstd_all if os.path.basename(f) in
                 ("zstd_lazy.c", "zstd_opt.c", "zstd_ldm.c", "zstdmt_compress.c", "pool.c", "threading.c", "debug.c")]
    P = {}
    P["zlib"] = dict(hot=sorted(f for f in glob.glob(z + "/*.c") if os.path.basename(f) not in ("example.c", "minigzip.c")),
                     cold=[], flags=["-I" + z, "-DHAVE_UNISTD_H", "-D_LARGEFILE64_SOURCE=1"], harness=ZLIB_HARNESS, libs=[])
    P["zstd"] = dict(hot=[f for f in zstd_all if f not in zstd_cold], cold=zstd_cold,
                     flags=["-I" + zs, "-I" + zs + "/common", "-DZSTD_DISABLE_ASM", "-DXXH_NAMESPACE=ZSTD_"],
                     gpu_flags=["-D__GNUC__=4", "-D__GNUC_MINOR__=8", "-D__float128=long double", "-D_Float128=long double"],
                     harness=ZSTD_HARNESS, libs=["-lpthread"])
    P["mbedtls"] = dict(hot=[mb + "/library/sha256.c", mb + "/library/platform_util.c"], cold=[],
                        flags=["-I" + mb + "/include", "-I" + mb + "/library", "-D_POSIX_C_SOURCE=200112L"],
                        harness=MBED_HARNESS, libs=[])
    P["lua"] = dict(hot=sorted(f for f in glob.glob(lu + "/*.c") if os.path.basename(f) != "luac.c"), cold=[],
                    flags=["-I" + lu, "-DLUA_USE_POSIX"], harness=None, libs=["-lm"])
    P["sqlite"] = dict(hot=[sq + "/sqlite3.c"], cold=[sq + "/shell.c"],
                       flags=["-I" + sq, "-D_GNU_SOURCE", "-DSQLITE_THREADSAFE=1", "-DSQLITE_OMIT_LOAD_EXTENSION"],
                       harness=None, libs=["-lm", "-lpthread", "-ldl"])
    return P


def sh(cmd, **kw):
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kw)


def text_bytes(objs):
    t = 0
    for o in objs:
        t += int(subprocess.check_output(["size", o], text=True).splitlines()[1].split()[0])
    return t


def tools():
    d = os.path.join(WORK, "tools")
    os.makedirs(d, exist_ok=True)
    cnt, kc = os.path.join(d, "cnt"), os.path.join(d, "kclock.so")
    if not os.path.exists(cnt):
        subprocess.check_call([GCC, "-O2", "-o", cnt + ".tmp%d" % os.getpid(), os.path.join(HERE, "cnt.c")])
        os.replace(cnt + ".tmp%d" % os.getpid(), cnt)
    if not os.path.exists(kc):
        subprocess.check_call([GCC, "-O2", "-shared", "-fPIC", "-o", kc + ".tmp%d" % os.getpid(), os.path.join(HERE, "kclock.c")])
        os.replace(kc + ".tmp%d" % os.getpid(), kc)
    return cnt, kc


def cold_objs(name, prog):
    """Objects shared by all variants: never-executed files and the test driver, gcc -O2."""
    d = os.path.join(WORK, "cold", name)
    done = os.path.join(d, "DONE")
    if not os.path.exists(done):
        tmp = d + ".tmp%d" % os.getpid()
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        srcs = list(prog["cold"])
        if prog["harness"]:
            h = os.path.join(tmp, "harness_%s.c" % name)
            open(h, "w").write(prog["harness"])
            srcs.append(h)
        for s in srcs:
            subprocess.check_call([GCC, "-std=gnu99", "-O2", "-w", "-c"] + prog["flags"] + [s, "-o",
                                  os.path.join(tmp, "cold_" + os.path.basename(s)[:-2] + ".o")])
        open(os.path.join(tmp, "DONE"), "w").write("ok")
        os.makedirs(os.path.dirname(d), exist_ok=True)
        try:
            os.rename(tmp, d)
        except OSError:
            shutil.rmtree(tmp, ignore_errors=True)   # another job got there first
    return sorted(glob.glob(os.path.join(d, "*.o")))


def compile_hot(mode, cflags, prog, srcs, odir, cpu, std="-std=c99"):
    """Returns list of objects or None on failure."""
    os.makedirs(odir, exist_ok=True)
    objs = []
    if mode == "gpucc":
        env = dict(os.environ)
        for s in srcs:   # one file per gpucc process
            o = os.path.join(odir, os.path.basename(s)[:-2] + ".o")
            r = sh(["timeout", "300", GPUCC, "-c"] + cflags + prog["flags"] + prog.get("gpu_flags", []) + [s, "-o", o], env=env)
            if (r.returncode != 0 or not os.path.exists(o)) and prog.get("gpu_flags"):
                sys.stderr.write("GPUCC-RETRY-PLAIN %s: %s\n" % (os.path.basename(s), r.stderr.decode("utf-8", "replace")[-200:]))
                r = sh(["timeout", "300", GPUCC, "-c"] + cflags + prog["flags"] + [s, "-o", o], env=env)
            if r.returncode != 0 or not os.path.exists(o):
                # reported, then the file is taken from gcc -O2 so the program still links (say so in the tables)
                sys.stderr.write("GPUCC-FALLBACK-GCC %s: %s\n" % (os.path.basename(s), r.stderr.decode("utf-8", "replace")[-200:]))
                if sh([GCC, "-std=c99", "-O2", "-w", "-c"] + prog["flags"] + [s, "-o", o]).returncode != 0:
                    return None
            objs.append(o)
        return objs
    for s in srcs:
        o = os.path.join(odir, os.path.basename(s)[:-2] + ".o")
        r = sh(["taskset", "-c", str(cpu), GCC, std, "-w", "-c"] + cflags + prog["flags"] + [s, "-o", o])
        if r.returncode != 0:
            sys.stderr.write("gcc failed on %s: %s\n" % (s, r.stderr.decode("utf-8", "replace")[-300:]))
            return None
        objs.append(o)
    return objs


def counted(cmd, cpu, cnt, stdin=None, preload=None, timeout=1200, split_dump=False):
    """Run cmd pinned to cpu under cnt. Returns ([instr, cycles, branches, brmiss, l1dmiss] or None,
    output bytes, [(instr, cycles) per timer pair]). With split_dump the returned output is the
    program's stderr without the counter lines (PolyBench dumps its arrays there)."""
    env = dict(os.environ)
    env.pop("LD_PRELOAD", None)
    if preload:
        env["LD_PRELOAD"] = preload
    try:
        # The shim's two counters plus cnt's five would exceed the six counters of a Zen core and the
        # kernel would time-share them, so a shim run is not wrapped in cnt.
        r = subprocess.run(["taskset", "-c", str(cpu)] + ([] if preload else [cnt]) + cmd, input=stdin, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, env=env, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, b"", []
    c, k, rest = None, [], []
    for line in r.stderr.split(b"\n"):
        w = line.split()
        if w[:1] == [b"CNT"]:
            c = [int(w[2]), int(w[4]), int(w[6]), int(w[8]), int(w[10])]
        elif w[:1] == [b"KCLK"]:
            k.append((int(w[2]), int(w[3])))
        elif split_dump:
            rest.append(line)
    if preload and k:
        c = [sum(x[0] for x in k), sum(x[1] for x in k), "", "", ""]   # timed regions only
    if r.returncode != 0:
        c = None
    return c, (b"\n".join(rest) if split_dump else r.stdout), k


def digest(b):
    return hashlib.md5(b).hexdigest()[:12]


def build_variant(name, cpu, cflags, mode="gcc", only=None):
    """Compile and link every workload of one variant into WORK/keep/<name>/ (executables only;
    the objects are deleted). Writes sizes.txt (workload program -> hot .text bytes, or BUILDFAIL)."""
    K = os.path.join(WORK, "keep", name)
    V = os.path.join(WORK, "v", name)
    shutil.rmtree(V, ignore_errors=True)
    shutil.rmtree(K, ignore_errors=True)
    os.makedirs(V)
    os.makedirs(K)
    sizes = {}

    def link(key, objs, extra, libs):
        exe = os.path.join(K, key + ".exe")
        if objs is None or sh([GCC] + objs + extra + libs + ["-s", "-o", exe]).returncode != 0:
            sizes[key] = "BUILDFAIL"
        else:
            sizes[key] = text_bytes(objs)

    for pn, prog in programs().items():
        if only and pn not in only:
            continue
        cold = cold_objs(pn, prog)
        link(pn, compile_hot(mode, cflags, prog, prog["hot"], os.path.join(V, pn), cpu), cold, prog["libs"])
        shutil.rmtree(os.path.join(V, pn), ignore_errors=True)
    if not only or "loops" in only:
        link("loops", compile_hot(mode, cflags, dict(flags=[]), [os.path.join(REPO, "tests/hip/loops.c")],
                                  os.path.join(V, "loops"), cpu, std="-std=gnu99"), [], ["-lm"])
    pbroot = os.path.join(BENCH, "PolyBenchC-4.2.1")
    util = os.path.join(pbroot, "utilities")
    pbcold = dict(cold=[os.path.join(util, "polybench.c")], harness=None, flags=["-I" + util, "-DPOLYBENCH_TIME"])
    for kn, (kd, ds) in PB.items():
        if only and "pb" not in only:
            continue
        src = os.path.join(pbroot, kd, kn + ".c")
        prog = dict(flags=["-I" + util, "-I" + os.path.dirname(src), "-DPOLYBENCH_TIME", "-DPOLYBENCH_DUMP_ARRAYS", "-D%s_DATASET" % ds])
        link("pb_" + kn, compile_hot(mode, cflags, prog, [src], os.path.join(V, "pb_" + kn), cpu, std="-std=gnu99"),
             cold_objs("polybench", pbcold), ["-lm"])
    shutil.rmtree(V, ignore_errors=True)
    with open(os.path.join(K, "sizes.txt"), "w") as f:
        f.write(" ".join(cflags) + "\n")
        for k, v in sizes.items():
            f.write("%s %s\n" % (k, v))


def measure_variant(name, cpu, reps=3):
    """Run the kept executables of a variant `reps` times under the counters. Returns CSV rows.
    Instructions, branches and misses are those of the run with the fewest cycles; cycles is that
    minimum (other jobs on the machine can only add cycles); see best() for the stopping rule. 'ok' is an md5 prefix of the program
    output, to be compared with the reference variant; FAIL / BUILDFAIL otherwise."""
    cnt, kc = tools()
    K = os.path.join(WORK, "keep", name)
    lines = open(os.path.join(K, "sizes.txt")).read().splitlines()
    fl = lines[0]
    sizes = dict(l.split() for l in lines[1:])
    rows = []

    def row(w, c, tb, ok):
        c = c or ["", "", "", "", ""]
        rows.append("%s,%s,%s,%s,%s,%s,%s,%s,%s,%s" % (name, w, c[0], c[1], c[2], c[3], c[4], tb, ok, fl))

    def best(cmd, stdin=None, preload=None, split_dump=False):
        """At least `reps` runs, then more (up to 3 * reps) until the two lowest cycle counts agree
        within 1.5%: a burst of interference from another job cannot pass as a result."""
        bc, bout, bk, cyc = None, b"", None, []
        for it in range(3 * reps):
            c, out, k = counted(cmd, cpu, cnt, stdin=stdin, preload=preload, split_dump=split_dump)
            if c is None:
                return None, b"", []
            cyc.append(c[1])
            if bc is None or c[1] < bc[1]:
                bc, bout = c, out
            bk = k if bk is None or len(bk) != len(k) else [(a[0], min(a[1], b[1])) for a, b in zip(k, bk)]
            cyc.sort()
            if it + 1 >= reps and cyc[1] <= cyc[0] * 1.015:
                break
        return bc, bout, bk

    runs = [("zlib", "zlib", [], None), ("zstd", "zstd", [], None), ("mbedtls", "mbedtls", [], None),
            ("lua", "lua", ["-e", LUA_FIB], None),
            ("lua", "lua_mix", [os.path.join(REPO, "tests/hip/lua_mix.lua")], None),
            ("sqlite", "sqlite", [":memory:"], sqlite_script().encode()),
            ("sqlite", "sqlite_mix", [":memory:"], open(os.path.join(REPO, "tests/hip/sqlite_mix.sql"), "rb").read())]
    for key, w, args, stdin in runs:
        if key not in sizes:
            continue
        if sizes[key] == "BUILDFAIL":
            row(w, None, "", "BUILDFAIL")
            continue
        c, out, _ = best([os.path.join(K, key + ".exe")] + args, stdin=stdin)
        row(w, c, sizes[key], digest(out) if c else "FAIL")
    if "loops" in sizes:
        if sizes["loops"] == "BUILDFAIL":
            row("loops", None, "", "BUILDFAIL")
        else:
            c, out, k = best([os.path.join(K, "loops.exe")], preload=kc)
            ls = out.decode("utf-8", "replace").splitlines()
            sums = {l.split()[0]: l.split()[1] for l in ls if len(l.split()) == 3}
            row("loops", c, sizes["loops"], digest(" ".join(sums.get(n, "?") for n in LOOP_KERNELS).encode()) if c else "FAIL")
            if c and len(k) == len(LOOP_KERNELS):
                for n, (i, cy) in zip(LOOP_KERNELS, k):
                    row("loops:" + n, [i, cy, "", "", ""], "", sums.get(n, "?"))
    for kn in PB:
        key = "pb_" + kn
        if key not in sizes:
            continue
        if sizes[key] == "BUILDFAIL":
            row("pb:" + kn, None, "", "BUILDFAIL")
            continue
        c, out, k = best([os.path.join(K, key + ".exe")], preload=kc, split_dump=True)   # out = array dump
        if c and k:
            row("pb:" + kn, [k[0][0], k[0][1], "", "", ""], sizes[key], digest(out))
        else:
            row("pb:" + kn, None, "", "FAIL")
    return rows


def parse_cpus(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def sweep(vfile, outcsv, build_cpus, meas_cpus, reps):
    """Builds run one per build CPU; finished variants queue for the measuring CPUs, which run
    nothing else, so the cycle counts are taken on otherwise idle cores."""
    import queue, threading
    done = set()
    if os.path.exists(outcsv):
        for l in open(outcsv):
            done.add(l.split(",")[0])
    else:
        open(outcsv, "w").write(HDR + "\n")
    todo = []
    for l in open(vfile):
        l = l.split("#")[0].strip()
        if not l:
            continue
        w = l.split()
        if w[0] not in done:
            todo.append((w[0], w[1:]))
    free = list(build_cpus)
    lock = threading.Lock()
    q = queue.Queue()
    me = os.path.abspath(__file__)

    def measurer(cpu):
        while True:
            name = q.get()
            if name is None:
                return
            p = subprocess.run([sys.executable, me, "measure", name, str(cpu), "--reps", str(reps)],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            with lock:
                with open(outcsv, "a") as f:
                    f.write(p.stdout)
                sys.stderr.write("done %s%s\n" % (name, (" ERR " + p.stderr[-300:]) if p.returncode else ""))
                sys.stderr.flush()
            if not os.environ.get("GCCSTUDY_KEEP"):
                shutil.rmtree(os.path.join(WORK, "keep", name), ignore_errors=True)

    def builder(v):
        with lock:
            cpu = free.pop()
        try:
            if not os.path.exists(os.path.join(WORK, "keep", v[0], "sizes.txt")):
                subprocess.run([sys.executable, me, "build", v[0], str(cpu)] + v[1], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            q.put(v[0])
        finally:
            with lock:
                free.append(cpu)

    ms = [threading.Thread(target=measurer, args=(c,)) for c in meas_cpus]
    for t in ms:
        t.start()
    with ThreadPoolExecutor(len(build_cpus)) as ex:
        list(ex.map(builder, todo))
    for _ in ms:
        q.put(None)
    for t in ms:
        t.join()


def opt(a, name, default=None):
    if name in a:
        i = a.index(name)
        v = a[i + 1]
        del a[i:i + 2]
        return v
    return default


def main():
    if not WORK:
        sys.exit("set GCCSTUDY_WORK to a scratch directory")
    os.makedirs(WORK, exist_ok=True)
    a = sys.argv[1:]
    only = opt(a, "--only")
    only = only.split(",") if only else None
    reps = int(opt(a, "--reps", "3"))
    if a[:1] == ["build"]:
        build_variant(a[1], int(a[2]), a[3:], only=only)
    elif a[:1] == ["measure"]:
        print("\n".join(measure_variant(a[1], int(a[2]), reps)))
    elif a[:1] == ["one"]:
        build_variant(a[1], int(a[2]), a[3:], only=only)
        print("\n".join(measure_variant(a[1], int(a[2]), reps)))
    elif a[:1] == ["gpucc"]:
        build_variant(a[1], int(a[2]), a[3:], mode="gpucc", only=only)
        print("\n".join(measure_variant(a[1], int(a[2]), reps)))
    elif a[:1] == ["sweep"]:
        bc = parse_cpus(opt(a, "--cpus", "8-13"))
        mc = parse_cpus(opt(a, "--measure-cpus", "14,15"))
        sweep(a[1], a[2], bc, mc, reps)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
