#!/usr/bin/env python3
"""Configure xz and x264 (the builds of scripts/suites/speclike.py) in the scratch directory and record
every compile command: $LLMRW_TMP/db/<name>.json = [{src, cwd, flags}], which programs.json refers to.
Usage: LLMRW_TMP=<scratch> setup_db.py xz x264        (sources must be under <benchmarks>/speclike already)"""
import json, os, shlex, shutil, stat, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
BENCH = os.path.abspath(os.environ.get("GPUCC_BENCH", os.path.join(ROOT, "benchmarks")))
TMP = os.path.abspath(os.environ["LLMRW_TMP"])
sys.path.insert(0, os.path.join(ROOT, "scripts", "suites"))
TAKES = {"-I", "-D", "-U", "-include", "-isystem"}


def wrapper(log):
    w = os.path.join(TMP, "db", "cclog.py")
    open(w, "w").write("#!/usr/bin/env python3\nimport json, os, sys\n"
                       "open(%r, 'a').write(json.dumps(dict(cwd=os.getcwd(), argv=sys.argv[1:])) + '\\n')\n"
                       "os.execvp('gcc', ['gcc'] + sys.argv[1:])\n" % log)
    os.chmod(w, os.stat(w).st_mode | stat.S_IXUSR)
    return w


def build(name, src, cfg, post, target):
    tree = os.path.join(TMP, "db", name + "-build")
    shutil.rmtree(tree, ignore_errors=True)
    os.makedirs(tree)
    log = os.path.join(TMP, "db", name + ".cclog")
    if os.path.exists(log):
        os.unlink(log)
    env = dict(os.environ)
    env.pop("LD_PRELOAD", None)
    subprocess.run([os.path.join(src, "configure")] + cfg, cwd=tree, check=True, stdout=subprocess.DEVNULL, env=env)
    post(tree)
    subprocess.run(["make", "-j8", "CC=" + wrapper(log)] + target, cwd=tree, check=True, stdout=subprocess.DEVNULL, env=env)
    db = []
    for l in open(log):
        r = json.loads(l)
        a = r["argv"]
        srcs = [x for x in a if x.endswith(".c") and not x.startswith("-")]
        if "-c" not in a or len(srcs) != 1:
            continue
        flags, i = [], 0
        while i < len(a):
            if a[i] in TAKES:
                flags += [a[i], a[i + 1]]; i += 2; continue
            if a[i][:2] in ("-I", "-D", "-U") or a[i].startswith("-std="):
                flags.append(a[i])
            i += 1
        db.append(dict(src=os.path.normpath(os.path.join(r["cwd"], srcs[0])), cwd=r["cwd"], flags=flags))
    json.dump(db, open(os.path.join(TMP, "db", name + ".json"), "w"), indent=1)
    print("%s: %d translation units" % (name, len(db)))


def xz():
    import speclike as S
    src = os.path.join(BENCH, "speclike", "xz", "xz-" + S.XZ_VER)
    cfg = ["--disable-shared", "--disable-nls", "--disable-assembler", "--disable-clmul-crc", "--enable-threads=no", "--disable-xzdec",
           "--disable-lzmadec", "--disable-lzmainfo", "--disable-scripts", "--disable-doc", "--enable-sandbox=no", "--disable-dependency-tracking",
           "ac_cv_header_immintrin_h=no", "ac_cv_header_cpuid_h=no", "CFLAGS=-O3", "CPPFLAGS=-DLZMA_RANGE_DECODER_CONFIG=0"]

    def post(tree):
        p = os.path.join(tree, "config.h")
        s = open(p).read().replace("#define HAVE___BUILTIN_ASSUME_ALIGNED 1", "/* #undef HAVE___BUILTIN_ASSUME_ALIGNED */")
        open(p, "w").write(s)
    build("xz", src, cfg, post, [])


def x264():
    import speclike as S
    src = os.path.join(BENCH, "speclike", "x264", "x264-" + S.X264_COMMIT)
    cfg = ["--disable-asm", "--disable-opencl", "--disable-thread", "--disable-avs", "--disable-swscale", "--disable-lavf", "--disable-ffms",
           "--disable-gpac", "--disable-lsmash", "--disable-interlaced", "--enable-static", "--bit-depth=8"]

    def post(tree):
        p = os.path.join(tree, "config.h")
        s = open(p).read().replace("#define HAVE_VECTOREXT 1", "#define HAVE_VECTOREXT 0")
        open(p, "w").write(s)
        p = os.path.join(tree, "config.mak")
        s = "\n".join(l.replace(" -ffast-math", "").replace(" -fno-tree-vectorize", "") if l.startswith("CFLAGS=") else l for l in open(p).read().split("\n"))
        open(p, "w").write(s)
    build("x264", src, cfg, post, ["x264"])


if __name__ == "__main__":
    os.makedirs(os.path.join(TMP, "db"), exist_ok=True)
    for n in sys.argv[1:]:
        {"xz": xz, "x264": x264}[n]()
