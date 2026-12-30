#!/usr/bin/env python3
"""
Generated Code Quality Benchmark: Arch C vs Arch D vs GCC -O0/-O2 vs Clang -O0/-O2.
Compares both:
  1. Emitted .text machine-code size (bytes)
  2. Live x86-64 execution runtime on real workloads (zlib, Lua 5.4 VM, zstd, mbedTLS SHA-256, SQLite 3.47)
"""
import glob
import json
import os
import shutil
import subprocess
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.path.join(ROOT, "benchmarks")
GPUCC = os.environ.get('GPUCC', os.path.join(ROOT, 'build/gpucc'))
RESULTS_DIR = os.path.join(ROOT, "results")
WORK = os.environ.get("GPUCC_BENCH_WORK", "/tmp/gpucc-bench")
os.makedirs(WORK, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


def sum_text_bytes(obj_dir):
    total = 0
    for o in glob.glob(os.path.join(obj_dir, "*.o")):
        out = subprocess.check_output(["size", o], text=True).splitlines()[1].split()
        total += int(out[0])
    return total


def build_objs(name, files, gpu_flags, cpu_flags, mode):
    out_dir = f"{WORK}/rt_{name}_{mode}"
    shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir, exist_ok=True)
    if mode in ("gpu_C", "gpu_D"):
        arch = mode.split("_")[1]
        cmd = [GPUCC, f"--arch={arch}", "--outdir", out_dir] + gpu_flags + files
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    else:
        comp, opt = mode.split("_")
        for idx, f in enumerate(files):
            obj = os.path.join(out_dir, f"{idx:04d}.o")
            subprocess.run([comp] + cpu_flags + [opt, "-c", "-w", f, "-o", obj], check=True)
    return out_dir, sum_text_bytes(out_dir)


def run_timed(cmd, input_str=None, reps=5):
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        r = subprocess.run(cmd, input=input_str, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        dt = time.perf_counter() - t0
        if r.returncode != 0:
            raise RuntimeError(f"Run failed {cmd}: {r.stderr[:300]}")
        times.append(dt)
    times.sort()
    return round(times[len(times) // 2], 4), r.stdout.strip()


def write_harnesses():
    with open(f"{WORK}/rt_zlib_bench.c", "w") as f:
        f.write(r"""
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
""")
    with open(f"{WORK}/rt_zstd_bench.c", "w") as f:
        f.write(r"""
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
""")
    with open(f"{WORK}/rt_mbed_bench.c", "w") as f:
        f.write(r"""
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
""")


def main():
    write_harnesses()
    modes = os.environ.get("MODES","gpu_D,gcc_-O0,gcc_-O2,gcc_-O3").split(",")
    out = {}

    # 1. zlib 4MB compress+decompress
    zlib_files = sorted([
        f for f in glob.glob(f"{BENCH}/zlib-1.3.1/*.c")
        if os.path.basename(f) not in ("example.c", "minigzip.c")
    ])
    zlib_gf = [f"-I{BENCH}/zlib-1.3.1", "-DHAVE_UNISTD_H", "-D_LARGEFILE64_SOURCE=1"]
    zlib_cf = zlib_gf + ["-std=c99"]

    # 2. Lua 5.4.7 VM fib(33)
    lua_files = sorted([
        f for f in glob.glob(f"{BENCH}/lua-5.4.7/src/*.c")
        if os.path.basename(f) != "luac.c"
    ])
    lua_gf = [f"-I{BENCH}/lua-5.4.7/src", "-DLUA_USE_POSIX"]
    lua_cf = lua_gf + ["-std=c99"]

    # 3. zstd 4MB compress+decompress
    zstd_files = sorted([
        f for f in glob.glob(f"{BENCH}/zstd-1.5.6/lib/**/*.c", recursive=True)
        if "/legacy/" not in f
    ])
    zstd_gf = [f"-I{BENCH}/zstd-1.5.6/lib", f"-I{BENCH}/zstd-1.5.6/lib/common",
               "-DZSTD_DISABLE_ASM", "-DXXH_NAMESPACE=ZSTD_"]
    zstd_cf = zstd_gf + ["-std=c99"]
    if os.environ.get("ZSTD_GNUC", "1") == "1":   # let zstd take its GCC-compatible paths under gpucc too
        zstd_gf = zstd_gf + ["-D__GNUC__=4", "-D__GNUC_MINOR__=8", "-D__float128=long double", "-D_Float128=long double"]

    # 4. mbedTLS 16MB SHA-256
    mbed_files = sorted(glob.glob(f"{BENCH}/mbedtls-2.28.9/library/*.c"))
    mbed_gf = [f"-I{BENCH}/mbedtls-2.28.9/include", f"-I{BENCH}/mbedtls-2.28.9/library", "-D_POSIX_C_SOURCE=200112L"]
    mbed_cf = mbed_gf + ["-std=c99"]

    # 5. SQLite 3.47 10K-row insert+aggregate query
    sql_files = [
        f"{BENCH}/sqlite-amalgamation-3470200/sqlite3.c",
        f"{BENCH}/sqlite-amalgamation-3470200/shell.c",
    ]
    sql_gf = [f"-I{BENCH}/sqlite-amalgamation-3470200", "-D_GNU_SOURCE",
              "-DSQLITE_THREADSAFE=1", "-DSQLITE_OMIT_LOAD_EXTENSION"]
    sql_cf = sql_gf + ["-std=c99"]
    sql_script = (
        "CREATE TABLE t(id INTEGER PRIMARY KEY, k INTEGER, v TEXT);\n"
        "BEGIN;\n"
        + "".join(f"INSERT INTO t VALUES({i},{(i*37)%1000},'row_{i}');\n" for i in range(300000))
        + "COMMIT;\n"
        "SELECT COUNT(*), SUM(k), AVG(k) FROM t WHERE k > 250;\n"
        "SELECT k, COUNT(*) FROM t GROUP BY k ORDER BY COUNT(*) DESC LIMIT 5;\n"
    )

    suites = [
        ("zlib", zlib_files, zlib_gf, zlib_cf),
        ("lua", lua_files, lua_gf, lua_cf),
        ("zstd", zstd_files, zstd_gf, zstd_cf),
        ("mbedtls", mbed_files, mbed_gf, mbed_cf),
        ("sqlite", sql_files, sql_gf, sql_cf),
    ]

    for name, files, gf, cf in suites:
        out[name] = {}
        print(f"\n=== Runtime & Code Size: {name} ===", flush=True)
        for m in modes:
            odir, text_sz = build_objs(name, files, gf, cf, m)
            objs = sorted(glob.glob(os.path.join(odir, "*.o")))
            exe = f"{WORK}/rt_exe_{name}_{m}"
            if name == "zlib":
                subprocess.run(["gcc", "-O2", f"-I{BENCH}/zlib-1.3.1", f"{WORK}/rt_zlib_bench.c"] + objs + ["-o", exe], check=True)
                dt, msg = run_timed([exe])
            elif name == "lua":
                subprocess.run(["gcc"] + objs + ["-lm", "-o", exe], check=True)
                dt, msg = run_timed([exe, "-e", "local function fib(n) if n<2 then return n end return fib(n-1)+fib(n-2) end print(fib(35))"])
            elif name == "zstd":
                subprocess.run(["gcc", "-O2", f"-I{BENCH}/zstd-1.5.6/lib", f"{WORK}/rt_zstd_bench.c"] + objs + ["-lpthread", "-o", exe], check=True)
                dt, msg = run_timed([exe])
            elif name == "mbedtls":
                subprocess.run(["gcc", "-O2", f"-I{BENCH}/mbedtls-2.28.9/include", f"{WORK}/rt_mbed_bench.c"] + objs + ["-o", exe], check=True)
                dt, msg = run_timed([exe])
            elif name == "sqlite":
                subprocess.run(["gcc"] + objs + ["-lm", "-lpthread", "-ldl", "-o", exe], check=True)
                dt, msg = run_timed([exe, ":memory:"], input_str=sql_script)
            out[name][m] = {"text_bytes": text_sz, "runtime_s": dt, "out": msg.splitlines()[0] if msg else ""}
            print(f"  {m:<10}: .text={text_sz/1024:>8.1f} KB | runtime={dt:>7.4f}s | {out[name][m]['out']}", flush=True)
            shutil.rmtree(odir, ignore_errors=True)
            if os.path.exists(exe):
                os.remove(exe)

    with open(os.path.join(RESULTS_DIR, "runtime_benchmarks.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("\nSAVED results/runtime_benchmarks.json!", flush=True)


if __name__ == "__main__":
    main()
