"""Shared helpers for the benchmark-suite scripts (PolyBench/C, Rodinia, LLVM test-suite).

Rules the scripts follow because of the open nondeterminism bug (docs/suites-amd.md):
every source file gets its own gpucc invocation (-c), gcc links, and a program whose
output differs from the gcc reference is recompiled and rerun up to RETRIES times.

Environment: GPUCC (compiler, default build-hip/gpucc), GCC (default gcc),
SUITES_WORK (scratch directory, default a fresh directory under $TMPDIR or /tmp),
SUITES_OUT (where result files go, default results/suites), JOBS (CPU parallelism).
"""
import fcntl, json, os, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
BENCH = os.path.join(REPO, "benchmarks")
GPUCC = os.path.abspath(os.environ.get("GPUCC", os.path.join(REPO, "build-hip", "gpucc")))
GCC = os.environ.get("GCC", "gcc")
JOBS = int(os.environ.get("JOBS", "8"))
RETRIES = 3
COMPILE_TIMEOUT = 120
OUT = os.path.abspath(os.environ.get("SUITES_OUT", os.path.join(REPO, "results", "suites")))


def workdir(name):
    w = os.environ.get("SUITES_WORK")
    if w:
        w = os.path.join(os.path.abspath(w), name)
        os.makedirs(w, exist_ok=True)
    else:
        w = tempfile.mkdtemp(prefix="gpucc-suites-%s-" % name)
    return w


def run(cmd, timeout, cwd=None, stdin=None):
    """Run cmd. Returns (rc, stdout bytes, stderr bytes, seconds); rc 124 = timeout, <0 = signal."""
    t0 = time.time()
    try:
        p = subprocess.run(cmd, cwd=cwd, stdin=stdin or subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, timeout=timeout)
        return p.returncode, p.stdout, p.stderr, time.time() - t0
    except subprocess.TimeoutExpired as e:
        return 124, e.stdout or b"", e.stderr or b"", time.time() - t0
    except OSError as e:
        return 127, b"", str(e).encode(), time.time() - t0


def gcc_build(srcs, exe, flags, opt="-O1", libs=("-lm",), cwd=None):
    rc, _, err, _ = run([GCC, opt, "-w"] + list(flags) + list(srcs) + ["-o", exe] + list(libs), 600, cwd=cwd)
    return rc == 0, err.decode("utf-8", "replace")


def _gpucc_env():
    """Environment for a gpucc child that runs while this process already holds the GPU lock:
    the lock preload library (see GPUCC_GPU_LOCK below) is dropped so the child does not wait on us."""
    env = dict(os.environ)
    pre = [p for p in env.get("LD_PRELOAD", "").split(":") if p and "gpulock" not in os.path.basename(p)]
    if pre:
        env["LD_PRELOAD"] = ":".join(pre)
    else:
        env.pop("LD_PRELOAD", None)
    return env


last_gpucc_seconds = 0.0     # run time of the last gpucc_compile process, without the wait for the GPU lock


def gpucc_compile(src, obj, flags, cwd=None, timeout=COMPILE_TIMEOUT):
    """One file, one gpucc process. Returns (status, message):
    ok / fail (diagnostic, clean exit) / crash (signal, abort, HSA error) / timeout.

    If GPUCC_GPU_LOCK names a file, an exclusive flock on it is held around the gpucc process (the
    convention for sharing one GPU between jobs). The wait for the lock is not counted against the
    timeout, so a timeout means gpucc itself ran that long."""
    global last_gpucc_seconds
    if os.path.exists(obj):
        os.unlink(obj)
    cmd = [GPUCC, "-c"] + list(flags) + [src, "-o", obj]
    lock = os.environ.get("GPUCC_GPU_LOCK")
    t0 = time.time()
    if lock:
        with open(lock, "a") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            t0 = time.time()
            try:
                p = subprocess.run(cmd, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   timeout=timeout, env=_gpucc_env())
                rc, out, err = p.returncode, p.stdout, p.stderr
            except subprocess.TimeoutExpired as e:
                rc, out, err = 124, e.stdout or b"", e.stderr or b""
    else:
        rc, out, err, _ = run(cmd, timeout, cwd=cwd)
    last_gpucc_seconds = time.time() - t0
    msg = (err + out).decode("utf-8", "replace")
    if rc == 124:
        return "timeout", msg
    if rc < 0 or rc in (134, 139) or "HSA_STATUS" in msg:
        return "crash", "rc=%d " % rc + msg
    if rc != 0 or not os.path.exists(obj):
        return "fail", "rc=%d " % rc + msg
    return "ok", msg


def gpucc_build(srcs, exe, flags, objdir, libs=("-lm",), cwd=None):
    """Compile each source separately with gpucc, link with gcc. Returns (status, message)."""
    os.makedirs(objdir, exist_ok=True)
    objs = []
    for i, s in enumerate(srcs):
        o = os.path.join(objdir, "%d_%s.o" % (i, os.path.basename(s).rsplit(".", 1)[0]))
        st, msg = gpucc_compile(s, o, flags, cwd=cwd)
        if st != "ok":
            return st, "%s: %s" % (s, msg)
        objs.append(o)
    rc, _, err, _ = run([GCC] + objs + ["-o", exe] + list(libs), 300)
    if rc != 0:
        return "link", "\n".join(l for l in err.decode("utf-8", "replace").split("\n") if "warning:" not in l)
    return "ok", ""


def pmap(fn, items, jobs=None):
    with ThreadPoolExecutor(max_workers=jobs or JOBS) as ex:
        return list(ex.map(fn, items))


def save(name, obj):
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, name)
    with open(p, "w") as f:
        if name.endswith(".json"):
            json.dump(obj, f, indent=1, sort_keys=True)
        else:
            f.write(obj)
    print("wrote", os.path.relpath(p, REPO), file=sys.stderr)


def need(path, what):
    if not os.path.exists(path):
        sys.exit("%s not found at %s (see scripts/suites/README.md)" % (what, os.path.relpath(path, REPO)))
    if not os.path.exists(GPUCC):
        sys.exit("gpucc not found at %s (build it or set GPUCC)" % GPUCC)
