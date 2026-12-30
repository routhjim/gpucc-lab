#!/usr/bin/env python3
"""Build and time the five benchmark programs and the loop kernels in several variants
(default, -fprofile, -fprofile-use=...), for docs/profile.md.

  pgo_bench.py build  PROG NAME [--gpucc G] [--flag F]... [--env K=V]...
  pgo_bench.py run    PROG NAME [--workload train|test] [--env K=V]...   one run, prints its output
  pgo_bench.py time   PROG NAME[,NAME...] [--workload W] [--reps N] [--cpu C]
  pgo_bench.py objsum PROG NAME          md5 of every object, one line (to compare two compilers)

PROG: zlib lua zstd mbedtls sqlite loops.  NAME: any label; the build lands in $GPUCC_BENCH_WORK/PROG.NAME.
`time` runs the variants in turn, repeated N times, pinned to one CPU and under the machine-wide
timing lock, and prints min and median seconds, .text bytes and whether the output equals that of the
first variant. Workload `train` is the one scripts/bench_runtime_hip.py uses; `test` is a different
input for the same program.
"""
import argparse, glob, hashlib, os, shutil, statistics, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BENCH = os.path.join(ROOT, "benchmarks")
WORK = os.environ.get("GPUCC_BENCH_WORK", "/tmp/gpucc-pgo-bench")
LOCK = os.path.expanduser("~/.cache/gpucc-timing.lock")

ZLIB_MAIN = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "zlib.h"
static unsigned lcg = 12345u;
static unsigned rnd(void) { lcg = lcg * 1103515245u + 12345u; return lcg >> 16; }
int main(int argc, char **argv) {
    int test = argc > 1 && argv[1][0] == 't';
    size_t N = 4 * 1024 * 1024;
    unsigned char *src = malloc(N), *dst = malloc(N + 65536), *chk = malloc(N);
    if (!test) { for (size_t i = 0; i < N; i++) src[i] = (unsigned char)((i * 31 + (i >> 7)) & 0x3F); }
    else {   /* word-like text with a skewed alphabet: longer literals, shorter matches */
        static const char *w[] = {"the","of","and","compiler","register","loop","branch","profile","x","cache","zen","gpu"};
        size_t i = 0;
        while (i < N) { const char *s = w[rnd() % 12]; while (*s && i < N) src[i++] = (unsigned char)*s++;
                        if (i < N) src[i++] = (rnd() % 7) ? ' ' : (unsigned char)('0' + rnd() % 10); }
    }
    uLongf dlen = 0, clen = 0; int reps = test ? 12 : 20, level = test ? 9 : 6;
    for (int rep = 0; rep < reps; rep++) {
        dlen = (uLongf)(N + 65536); clen = (uLongf)N;
        if (compress2(dst, &dlen, src, (uLong)N, test ? (rep % 2 ? level : 1) : level) != Z_OK) return 1;
        if (uncompress(chk, &clen, dst, dlen) != Z_OK) return 2;
    }
    if (clen != N || memcmp(src, chk, N)) return 3;
    printf("zlib 4MB->%lu crc=%08lx OK\n", (unsigned long)dlen, crc32(0L, dst, (uInt)dlen));
    return 0;
}
"""
ZSTD_MAIN = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "zstd.h"
static unsigned lcg = 12345u;
static unsigned rnd(void) { lcg = lcg * 1103515245u + 12345u; return lcg >> 16; }
int main(int argc, char **argv) {
    int test = argc > 1 && argv[1][0] == 't';
    size_t N = 4 * 1024 * 1024;
    unsigned char *src = malloc(N), *dst = malloc(N + 65536), *chk = malloc(N);
    if (!test) { for (size_t i = 0; i < N; i++) src[i] = (unsigned char)((i * 31 + (i >> 7)) & 0x3F); }
    else {
        static const char *w[] = {"the","of","and","compiler","register","loop","branch","profile","x","cache","zen","gpu"};
        size_t i = 0;
        while (i < N) { const char *s = w[rnd() % 12]; while (*s && i < N) src[i++] = (unsigned char)*s++;
                        if (i < N) src[i++] = (rnd() % 7) ? ' ' : (unsigned char)('0' + rnd() % 10); }
    }
    size_t csz = 0, dsz = 0; int reps = test ? 16 : 60;
    for (int rep = 0; rep < reps; rep++) {
        csz = ZSTD_compress(dst, N + 65536, src, N, test ? (rep % 2 ? 7 : 1) : 3);
        if (ZSTD_isError(csz)) return 1;
        dsz = ZSTD_decompress(chk, N, dst, csz);
    }
    if (dsz != N || memcmp(src, chk, N)) return 3;
    unsigned h = 2166136261u; for (size_t i = 0; i < csz; i++) h = (h ^ dst[i]) * 16777619u;
    printf("zstd 4MB->%zu h=%08x OK\n", csz, h);
    return 0;
}
"""
MBED_MAIN = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "mbedtls/sha256.h"
#include "mbedtls/sha512.h"
#include "mbedtls/aes.h"
int main(int argc, char **argv) {
    int test = argc > 1 && argv[1][0] == 't';
    size_t N = (test ? 16 : 64) * 1024 * 1024;
    unsigned char *buf = malloc(N);
    for (size_t i = 0; i < N; i++) buf[i] = (unsigned char)(i & 0xFF);
    unsigned char out[64];
    if (!test) {
        if (mbedtls_sha256_ret(buf, N, out, 0)) return 1;
        printf("sha256=%02x%02x%02x%02x OK\n", out[0], out[1], out[2], out[3]);
    } else {   /* other code paths: SHA-512, SHA-256 fed in small pieces, AES-128 CBC */
        mbedtls_sha256_context c; mbedtls_sha256_init(&c); mbedtls_sha256_starts_ret(&c, 0);
        for (size_t i = 0; i + 37 <= N; i += 37) mbedtls_sha256_update_ret(&c, buf + i, 37);
        mbedtls_sha256_finish_ret(&c, out);
        unsigned a = out[0], b;
        if (mbedtls_sha512_ret(buf, N, out, 0)) return 1;
        b = out[0];
        mbedtls_aes_context aes; unsigned char key[16] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16}, iv[16] = {0};
        mbedtls_aes_init(&aes); mbedtls_aes_setkey_enc(&aes, key, 128);
        mbedtls_aes_crypt_cbc(&aes, MBEDTLS_AES_ENCRYPT, N / 4, iv, buf, buf);
        printf("mix=%02x%02x%02x%02x OK\n", a, b, buf[5], buf[N / 4 - 1]);
    }
    return 0;
}
"""
LUA_TRAIN = "local function fib(n) if n<2 then return n end return fib(n-1)+fib(n-2) end print(fib(35))"
LUA_TEST = r"""
local t, s = {}, 0
for i = 1, 300000 do t[i] = (i * 7919) % 1000003 end
table.sort(t)
for i = 1, #t, 3 do s = s + t[i] % 17 end
local parts = {}
for i = 1, 60000 do parts[#parts + 1] = string.format("%d:%s", i, string.rep("ab", i % 5)) end
local str = table.concat(parts, ",")
local cnt = 0
for w in string.gmatch(str, "%d+:abab") do cnt = cnt + 1 end
local m = setmetatable({}, {__index = function(_, k) return k * 2 end})
local acc = 0.5
for i = 1, 400000 do acc = acc + m[i] / (i + 0.25) end
local co = coroutine.wrap(function() for i = 1, 100000 do coroutine.yield(i) end end)
local cs = 0
for i = 1, 100000 do cs = cs + co() end
print(s, cnt, #str, string.format("%.3f", acc), cs)
"""


def sql_train():
    return ("CREATE TABLE t(id INTEGER PRIMARY KEY, k INTEGER, v TEXT);\nBEGIN;\n"
            + "".join(f"INSERT INTO t VALUES({i},{(i*37)%1000},'row_{i}');\n" for i in range(300000))
            + "COMMIT;\nSELECT COUNT(*), SUM(k), AVG(k) FROM t WHERE k > 250;\n"
              "SELECT k, COUNT(*) FROM t GROUP BY k ORDER BY COUNT(*) DESC LIMIT 5;\n")


def sql_test():   # indexes, joins, updates, deletes, text functions: little overlap with the insert-heavy training run
    return ("CREATE TABLE a(id INTEGER PRIMARY KEY, g INTEGER, name TEXT, score REAL);\n"
            "CREATE TABLE b(id INTEGER PRIMARY KEY, a_id INTEGER, tag TEXT);\nBEGIN;\n"
            + "".join(f"INSERT INTO a VALUES({i},{i%97},'n{(i*13)%5000}',{(i%1000)/7.0});\n" for i in range(40000))
            + "".join(f"INSERT INTO b VALUES({i},{(i*7)%40000},'t{i%50}');\n" for i in range(60000))
            + "COMMIT;\nCREATE INDEX b_a ON b(a_id);\nCREATE INDEX a_name ON a(name);\n"
              "SELECT g, COUNT(*), ROUND(AVG(score),3) FROM a GROUP BY g HAVING COUNT(*) > 400 ORDER BY 3 DESC LIMIT 7;\n"
              "SELECT COUNT(*), SUM(LENGTH(a.name)) FROM a JOIN b ON b.a_id = a.id WHERE b.tag IN ('t3','t7','t11');\n"
              "UPDATE a SET score = score * 1.5 WHERE g < 30;\nDELETE FROM b WHERE id % 5 = 0;\n"
              "SELECT COUNT(*), ROUND(SUM(score),2) FROM a WHERE name LIKE 'n12%' OR score BETWEEN 10 AND 20;\n"
              "SELECT tag, COUNT(DISTINCT a_id) FROM b GROUP BY tag ORDER BY tag LIMIT 5;\n"
              "SELECT UPPER(SUBSTR(name,1,3)) || '-' || g FROM a WHERE id IN (SELECT a_id FROM b WHERE tag='t9') ORDER BY 1 DESC LIMIT 5;\n")


def progs():
    z, l, zs, m, q = (f"{BENCH}/zlib-1.3.1", f"{BENCH}/lua-5.4.7/src", f"{BENCH}/zstd-1.5.6/lib",
                      f"{BENCH}/mbedtls-2.28.9", f"{BENCH}/sqlite-amalgamation-3470200")
    return {
        "zlib": dict(files=sorted(f for f in glob.glob(f"{z}/*.c") if os.path.basename(f) not in ("example.c", "minigzip.c")),
                     flags=[f"-I{z}", "-DHAVE_UNISTD_H", "-D_LARGEFILE64_SOURCE=1"], main=ZLIB_MAIN, main_inc=[f"-I{z}"], libs=[]),
        "lua": dict(files=sorted(f for f in glob.glob(f"{l}/*.c") if os.path.basename(f) != "luac.c"),
                    flags=[f"-I{l}", "-DLUA_USE_POSIX"], main=None, libs=["-lm"]),
        "zstd": dict(files=sorted(f for f in glob.glob(f"{zs}/**/*.c", recursive=True) if "/legacy/" not in f),
                     flags=[f"-I{zs}", f"-I{zs}/common", "-DZSTD_DISABLE_ASM", "-DXXH_NAMESPACE=ZSTD_", "-D__GNUC__=4",
                            "-D__GNUC_MINOR__=8", "-D__float128=long double", "-D_Float128=long double"],
                     main=ZSTD_MAIN, main_inc=[f"-I{zs}"], libs=["-lpthread"]),
        "mbedtls": dict(files=sorted(glob.glob(f"{m}/library/*.c")),
                        flags=[f"-I{m}/include", f"-I{m}/library", "-D_POSIX_C_SOURCE=200112L"],
                        main=MBED_MAIN, main_inc=[f"-I{m}/include"], libs=[]),
        "sqlite": dict(files=[f"{q}/sqlite3.c", f"{q}/shell.c"],
                       flags=[f"-I{q}", "-D_GNU_SOURCE", "-DSQLITE_THREADSAFE=1", "-DSQLITE_OMIT_LOAD_EXTENSION"],
                       main=None, libs=["-lm", "-lpthread", "-ldl"]),
        "loops": dict(files=[os.path.join(ROOT, "tests/hip/loops.c")], flags=[], main=None, libs=["-lm"]),
    }


def envmap(pairs):
    e = dict(os.environ)
    for kv in pairs or []:
        k, _, v = kv.partition("=")
        e[k] = v
    return e


def build(prog, name, gpucc, flags, env):
    p = progs()[prog]
    d = f"{WORK}/{prog}.{name}"
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d + "/o")
    cmd = ["timeout", "300", gpucc, "--outdir", d + "/o"] + p["flags"] + flags + p["files"]
    r = subprocess.run(cmd, env=envmap(env), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if r.returncode != 0:
        sys.exit(f"build failed ({prog}.{name}): {r.stderr[-800:]}")
    objs = sorted(glob.glob(d + "/o/*.o"))
    link = ["gcc"]
    if p.get("main"):
        open(d + "/main.c", "w").write(p["main"])
        link += ["-O2"] + p["main_inc"] + [d + "/main.c"]
    if "-fprofile" in flags:
        link.append(subprocess.check_output([gpucc, "--print-prof-rt"], text=True).strip())
    subprocess.run(link + objs + p["libs"] + ["-o", d + "/exe"], check=True, stderr=subprocess.DEVNULL)
    text = sum(int(subprocess.check_output(["size", o], text=True).splitlines()[1].split()[0]) for o in objs)
    open(d + "/text_bytes", "w").write(str(text))
    return text


def command(prog, name, workload):
    exe = f"{WORK}/{prog}.{name}/exe"
    test = workload == "test"
    if prog == "lua":
        return [exe, "-e", LUA_TEST if test else LUA_TRAIN], None
    if prog == "sqlite":
        return [exe, ":memory:"], (sql_test() if test else sql_train())
    if prog == "loops":
        return [exe], None
    return [exe] + (["t"] if test else []), None


def normalize(prog, out):
    if prog == "loops":   # third column is a time
        return "\n".join(" ".join(l.split()[:2]) for l in out.splitlines())
    return out


def run_once(prog, name, workload, env, cpu=None, lock=False):
    cmd, inp = command(prog, name, workload)
    tf = None
    if cpu is not None:
        cmd = ["taskset", "-c", str(cpu)] + cmd
    if lock:
        # the clock runs inside the lock: waiting for another job's measurement is not part of the time
        tf = f"{WORK}/.time.{os.getpid()}"
        cmd = ["flock", LOCK, sys.executable, os.path.abspath(__file__), "_timed", tf] + cmd
    t0 = time.perf_counter()
    r = subprocess.run(cmd, input=inp, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=envmap(env))
    dt = time.perf_counter() - t0
    if tf:
        try:
            dt = float(open(tf).read().split()[-1])
        except (OSError, ValueError, IndexError):
            pass
    if r.returncode != 0:
        return None, f"FAILED rc={r.returncode} {r.stderr[:200]}"
    return dt, r.stdout


def main():
    if len(sys.argv) > 3 and sys.argv[1] == "_timed":     # internal: run a command, write its wall time
        t0 = time.perf_counter()
        rc = subprocess.run(sys.argv[3:]).returncode
        open(sys.argv[2], "w").write(f"{time.perf_counter() - t0:.6f}\n")
        sys.exit(rc)
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run", "time", "objsum"])
    ap.add_argument("prog")
    ap.add_argument("name")
    ap.add_argument("--gpucc", default=os.environ.get("GPUCC", os.path.join(ROOT, "build-hip/gpucc")))
    ap.add_argument("--flag", action="append", default=[])
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--workload", default="train")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--cpu", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(WORK, exist_ok=True)
    if a.cmd == "build":
        print(f"{a.prog}.{a.name}: .text {build(a.prog, a.name, a.gpucc, a.flag, a.env)} bytes")
    elif a.cmd == "objsum":
        # The code: .text bytes. (Whole objects differ from run to run even with one compiler: the order
        # of string literals in .rodata depends on thread timing, and with it the relocation addends.)
        for o in sorted(glob.glob(f"{WORK}/{a.prog}.{a.name}/o/*.o")):
            subprocess.run(["objcopy", "-O", "binary", "--only-section=.text", o, o + ".text"], check=True)
            print(hashlib.md5(open(o + ".text", "rb").read()).hexdigest(), hashlib.md5(open(o, "rb").read()).hexdigest(),
                  os.path.basename(o))
            os.remove(o + ".text")
    elif a.cmd == "run":
        dt, out = run_once(a.prog, a.name, a.workload, a.env)
        sys.stdout.write(out)
        sys.exit(0 if dt is not None else 1)
    else:
        names = a.name.split(",")
        times = {n: [] for n in names}
        outs = {}
        for _ in range(a.reps):
            for n in names:
                dt, out = run_once(a.prog, n, a.workload, a.env, a.cpu, True)
                outs[n] = normalize(a.prog, out)
                if dt is not None:
                    times[n].append(dt)
        base = times[names[0]]
        for n in names:
            t = times[n]
            text = int(open(f"{WORK}/{a.prog}.{n}/text_bytes").read())
            same = "same" if outs[n] == outs[names[0]] else "DIFFERENT"
            if not t:
                print(f"{a.prog:8} {n:14} FAILED {outs[n][:100]}")
                continue
            rel = min(t) / min(base) if base else 0
            print(f"{a.prog:8} {n:14} min {min(t):7.4f} med {statistics.median(t):7.4f} max {max(t):7.4f}  x{rel:5.3f}  .text {text:8d}  out {same}")


if __name__ == "__main__":
    main()
