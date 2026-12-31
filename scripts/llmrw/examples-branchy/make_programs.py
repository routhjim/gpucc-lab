#!/usr/bin/env python3
"""Writes programs.json for the experiment of docs/llm-rewrite-branchy.md. Usage: make_programs.py > programs.json
The builds and benchmark workloads are those of scripts/bench_runtime_hip.py (zlib, Lua, zstd, mbedTLS, SQLite)
and scripts/suites/speclike.py (xz, x264); targets.json holds the functions chosen from the profiles."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
T = json.load(open(os.path.join(HERE, "targets.json"))) if os.path.exists(os.path.join(HERE, "targets.json")) else {}
GNUC4 = ["-D__GNUC__=4", "-D__GNUC_MINOR__=8", "-D__float128=long double", "-D_Float128=long double"]
GNUC7 = ["-D__GNUC__=7", "-D__GNUC_MINOR__=5", "-D__USER_LABEL_PREFIX__=", "-D_Float128=long double", "-D__builtin_isfinite(x)=((x)-(x)==0)"]
X264 = ["--threads", "1", "--fps", "25", "--no-progress", "--quiet"]

P = [
    dict(name="zlib", root="zlib-1.3.1", files=["*.c"], exclude=["example.c", "minigzip.c"], licence="zlib licence",
         flags=["-I@root", "-DHAVE_UNISTD_H", "-D_LARGEFILE64_SOURCE=1"], gcc_flags=["-std=c99"], harness="harness/zlib_rt.c", libs=[],
         inputs=[dict(name="bench", args=["bench"], bench=True, sanitize=False), dict(name="mixed", args=["mixed"]), dict(name="adversarial", args=["adversarial"])]),
    dict(name="zstd", root="zstd-1.5.6", files=["lib/**/*.c"], exclude_dirs=["/legacy/"], licence="BSD (zstd)",
         flags=["-I@root/lib", "-I@root/lib/common", "-DZSTD_DISABLE_ASM", "-DXXH_NAMESPACE=ZSTD_"], gcc_flags=["-std=c99"], gpucc_flags=GNUC4,
         harness="harness/zstd_rt.c", libs=["-lpthread"],
         inputs=[dict(name="bench", args=["bench"], bench=True, sanitize=False), dict(name="mixed", args=["mixed"]), dict(name="adversarial", args=["adversarial"])]),
    dict(name="mbedtls", root="mbedtls-2.28.9", files=["library/*.c"], licence="Apache-2.0 (Mbed TLS)",
         flags=["-I@root/include", "-I@root/library", "-D_POSIX_C_SOURCE=200112L"], gcc_flags=["-std=c99"], harness="harness/sha_rt.c", libs=[],
         inputs=[dict(name="bench", args=["bench"], bench=True, sanitize=False), dict(name="mixed", args=["mixed"]), dict(name="adversarial", args=["adversarial"])]),
    dict(name="lua", root="lua-5.4.7", files=["src/*.c"], exclude=["luac.c"], licence="MIT (Lua)",
         flags=["-I@root/src", "-DLUA_USE_POSIX"], gcc_flags=["-std=c99"], libs=["-lm"],
         inputs=[dict(name="bench", bench=True, sanitize=False,
                      args=["-e", "local function fib(n) if n<2 then return n end return fib(n-1)+fib(n-2) end print(fib(35))"]),
                 dict(name="mix", args=["@repo/tests/hip/lua_mix.lua"]),
                 dict(name="features", args=["@inputs/lua_features.lua"]),
                 dict(name="adversarial", args=["@inputs/lua_adversarial.lua", "a1", "a2"])]),
    dict(name="sqlite", root="sqlite-amalgamation-3470200", files=["sqlite3.c", "shell.c"], licence="public domain (SQLite)", gen="sqlite",
         flags=["-I@root", "-D_GNU_SOURCE", "-DSQLITE_THREADSAFE=1", "-DSQLITE_OMIT_LOAD_EXTENSION"], gcc_flags=["-std=c99"], libs=["-lm", "-lpthread", "-ldl"],
         inputs=[dict(name="bench", bench=True, sanitize=False, args=[":memory:"], stdin="@in/sqlite_bench.sql"),
                 dict(name="mix", args=[":memory:"], stdin="@repo/tests/hip/sqlite_mix.sql"),
                 dict(name="join", args=[":memory:"], stdin="@in/sqlite_join.sql"),
                 dict(name="adversarial", args=[":memory:"], stdin="@inputs/sqlite_adversarial.sql")]),
    dict(name="xz", db="db/xz.json", licence="0BSD (xz)", gen="xz", gpucc_flags=GNUC7, libs=[],
         inputs=[dict(name="bench", bench=True, sanitize=False, steps=[dict(args=["-6", "-T1", "-c", "@in/xz_bench.bin"], stdout="c.xz"), dict(args=["-d", "-c", "@run/c.xz"], stdout="back")]),
                 dict(name="levels", steps=[s for lv, f in (("-1", "xz_text.bin"), ("-9e", "xz_text.bin"), ("-3", "xz_runs.bin"), ("-0", "xz_random.bin"))
                                            for s in (dict(args=[lv, "-T1", "-c", "@in/" + f], stdout="c%s.xz" % lv), dict(args=["-d", "-c", "@run/c%s.xz" % lv], stdout="b" + lv))]),
                 dict(name="adversarial", steps=[dict(args=["-6", "-T1", "-c", "@in/xz_empty.bin"], stdout="e.xz"), dict(args=["-d", "-c", "@run/e.xz"], stdout="eb"),
                                                 dict(args=["-9", "-T1", "-c", "@in/xz_one.bin"], stdout="o.xz"), dict(args=["-d", "-c", "@run/o.xz"], stdout="ob"),
                                                 dict(args=["-6", "-T1", "-c", "@in/xz_random.bin"], stdout="r.xz"), dict(args=["-d", "-c", "@run/r.xz"], stdout="rb"),
                                                 dict(args=["--format=lzma", "-2", "-c", "@in/xz_runs.bin"], stdout="l.lzma"), dict(args=["-d", "--format=lzma", "-c", "@run/l.lzma"], stdout="lb"),
                                                 dict(args=["-d", "-c", "@in/xz_random.bin"]), dict(args=["-t", "@run/r.xz", "@run/o.xz"]), dict(args=["-l", "@run/r.xz"])])]),
    dict(name="x264", local=True, db="db/x264.json", licence="GPL-2.0-or-later (x264): described only, nothing of it is stored", gen="x264", gpucc_flags=GNUC7, libs=["-lm"],
         force_gcc=["tables.c"], ignore=r"encoded \d+ frames|kb/s|x264 \[info\]: (using cpu|profile)",
         inputs=[dict(name="bench", bench=True, sanitize=False, args=["--preset", "medium", "--crf", "23", "--input-res", "640x360", "-o", "@run/out.264", "@in/clip-640x360.yuv"] + X264),
                 dict(name="small-slow", sanitize=False, args=["--preset", "slow", "--crf", "20", "--input-res", "320x176", "-o", "@run/out.264", "@in/clip-320x176.yuv"] + X264),
                 dict(name="small-fast", args=["--preset", "veryfast", "--qp", "30", "--input-res", "320x176", "--frames", "6", "-o", "@run/out.264", "@in/clip-320x176.yuv"] + X264),
                 dict(name="adversarial", steps=[dict(args=["--preset", "medium", "--input-res", "176x144", "-o", "@run/n.264", "@in/noise-176x144.yuv"] + X264),
                                                 dict(args=["--preset", "medium", "--input-res", "160x96", "-o", "@run/s.264", "@in/still-160x96.yuv"] + X264),
                                                 dict(args=["--preset", "ultrafast", "--input-res", "32x32", "-o", "@run/t.264", "@in/tiny-32x32.yuv"] + X264),
                                                 dict(args=["--preset", "medium", "--bframes", "0", "--ref", "1", "--input-res", "32x32", "--frames", "1", "-o", "@run/u.264", "@in/tiny-32x32.yuv"] + X264)])]),
]
for p in P:
    p["targets"] = T.get(p["name"], [])

# Deliberately wrong replies (controls/): each is a copy of a program with one target; bcheck must reject every one.
CONTROLS = [
    ("zstd-missing-writeback", "zstd", "ZSTD_decodeSequence"), ("zstd-missing-writeback-last", "zstd", "ZSTD_decodeSequence"),
    ("zstd-stale-after-call", "zstd", "ZSTD_decodeSequence"), ("zstd-specialised-on-variable", "zstd", "ZSTD_compressBlock_doubleFast_noDict_generic"),
    ("zstd-table-slip", "zstd", "ZSTD_seqToCodes"), ("zlib-memcpy-overlap", "zlib", "inflate_fast"), ("zlib-lane-compare", "zlib", "slide_hash"),
    ("zlib-fact-uncovered", "zlib", "deflate_slow"), ("zlib-alias-assumed", "zlib", "deflate_slow"),
    ("lua-stale-pointer", "lua", "luaD_precall"), ("lua-wrong-fast-test", "lua", "luaD_precall"), ("mbedtls-round-slip", "mbedtls", "mbedtls_internal_sha256_process"),
]
if len(sys.argv) > 1 and sys.argv[1] == "controls":
    C = []
    for cid, base, fn in CONTROLS:
        b = dict(next(p for p in P if p["name"] == base))
        b.update(name=cid, scratch=base, base="..", targets=[t for t in T[base] if t["fn"] == fn])
        C.append(b)
    print(json.dumps(C, indent=1))
else:
    print(json.dumps(P, indent=1))
