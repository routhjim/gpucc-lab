#!/usr/bin/env python3
"""C compiler driver used as CC= by scripts/suites/speclike.py for make-based builds.

SPECLIKE_CC=gcc    every command goes to gcc unchanged.
SPECLIKE_CC=gpucc  a compile (-c with one .c file) goes to gpucc with the -I/-D/-U/-include options of
                   the command line and SPECLIKE_GPUCC_FLAGS added; everything else (links, -E, -M,
                   assembler files, configure probes) goes to gcc. A file gpucc refuses, crashes on or
                   times out on is compiled by gcc instead (announced with a `!!! GCC FALLBACK` line
                   and recorded in the suite's event log), and so is any file whose base name is in
                   SPECLIKE_FORCE_GCC (space separated).
SPECLIKE_LOG       file that gets one JSON line per compile: source, who compiled it, seconds (for
                   gpucc without the wait for the GPU lock), and for gpucc the directory and flags.
"""
import json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

TAKES_ARG = {"-MF", "-MT", "-MQ", "-x", "-Xlinker", "-u", "-T", "--param", "-arch", "-imacros", "-idirafter", "-iquote"}


def log(rec):
    p = os.environ.get("SPECLIKE_LOG")
    if p:
        with open(p, "a") as f:
            f.write(json.dumps(rec) + "\n")


def run_gcc(argv):
    import subprocess
    return subprocess.run([os.environ.get("GCC", "gcc")] + argv).returncode


def main():
    argv = sys.argv[1:]
    mode = os.environ.get("SPECLIKE_CC", "gcc")
    srcs = [a for a in argv if a.endswith(".c") and not a.startswith("-")]
    is_compile = "-c" in argv and len(srcs) == 1 and "-E" not in argv and "-S" not in argv
    if not is_compile:
        return run_gcc(argv)
    src = srcs[0]
    t0 = time.time()
    if mode != "gpucc":
        rc = run_gcc(argv)
        log({"src": os.path.abspath(src), "by": "gcc", "s": time.time() - t0, "rc": rc})
        return rc
    keep, obj, i = [], None, 0
    while i < len(argv):
        a = argv[i]
        if a == "-o":
            obj = argv[i + 1]; i += 2; continue
        if a in ("-I", "-D", "-U", "-include", "-isystem"):
            keep += [a, argv[i + 1]]; i += 2; continue
        if a in TAKES_ARG:
            i += 2; continue
        if a[:2] in ("-I", "-D", "-U"):
            keep.append(a)
        i += 1
    if obj is None:
        obj = os.path.basename(src)[:-2] + ".o"
    forced = os.path.basename(src) in os.environ.get("SPECLIKE_FORCE_GCC", "").split()
    st, msg, flags = ("forced", "", []) if forced else (None, "", [])
    if not forced:
        import shlex
        import common as C
        flags = keep + shlex.split(os.environ.get("SPECLIKE_GPUCC_FLAGS", ""))
        retried = []
        for attempt in range(2):                     # one retry after a crash, recorded and announced
            st, msg = C.gpucc_compile(src, obj, flags, timeout=int(os.environ.get("SPECLIKE_TIMEOUT", "120")))
            if st != "crash":
                break
            retried.append(C.describe())
            if attempt == 0:
                C.note("retry", what=os.path.basename(src), attempt=1, why="gpucc " + C.describe())
    if st == "ok":
        log({"src": os.path.abspath(src), "by": "gpucc", "s": C.last_gpucc_seconds, "cwd": os.getcwd(), "flags": flags,
             "obj": os.path.abspath(obj), "retried": retried})
        return 0
    why = st if forced else "%s: %s" % (st, C.describe())
    if not forced:
        C.note("fallback", what=os.path.basename(src), why=why)
    t1 = time.time()
    rc = run_gcc(argv)
    log({"src": os.path.abspath(src), "by": "gcc-fallback", "why": st, "how": why, "msg": msg[-600:], "s": time.time() - t1, "rc": rc,
         "obj": os.path.abspath(obj)})
    return rc


if __name__ == "__main__":
    sys.exit(main())
