"""Shared helpers for the benchmark-suite scripts (PolyBench/C, Rodinia, LLVM test-suite).

Rules the scripts follow because of the open nondeterminism bug (docs/suites-amd.md):
every source file gets its own gpucc invocation (-c), gcc links (gpucc, where an object has GPU offload in it), and a program whose
output differs from the gcc reference is recompiled and rerun up to RETRIES times.

Environment: GPUCC (compiler, default build-hip/gpucc), GCC (default gcc),
SUITES_WORK (scratch directory, default a fresh directory under $TMPDIR or /tmp),
SUITES_OUT (where result files go, default results/suites), JOBS (CPU parallelism),
SUITES_LOG (directory for the per-process log, default a new one under SUITES_OUT/logs),
GPUCC_GPU_LOCK (lock file held around every process that uses the GPU).

Every script takes --allow-retry: without it the script exits with status 3 when any gpucc process
aborted or timed out, even if a retry then produced a result.
"""
import fcntl, json, os, signal, subprocess, sys, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
BENCH = os.path.join(REPO, "benchmarks")
GPUCC = os.path.abspath(os.environ.get("GPUCC", os.path.join(REPO, "build-hip", "gpucc")))
GCC = os.environ.get("GCC", "gcc")
if "-h" in sys.argv[1:] or "--help" in sys.argv[1:]:       # for every script that imports this module: help, and nothing is built
    print((sys.modules["__main__"].__doc__ or "no help").strip())
    sys.exit(0)
JOBS = int(os.environ.get("JOBS", "8"))
# Held around every process that uses the GPU when GPUCC_GPU_LOCK is not set: sixteen of them at once, without a lock, have
# brought a GPU driver down. GPUCC_GPU_LOCK=none: no lock.
GPU_LOCK_DEFAULT = os.path.join(os.path.expanduser("~"), ".cache", "gpucc-gpu.lock")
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


def _takes_lock_itself(cmd, env):
    """True when the command is a gpucc that takes the GPU lock by itself: the local set-up preloads a
    lock library (it acts in processes named gpucc when GPUCC_GPU_LOCK is set). Such a process is run
    as it is, never without that library."""
    e = os.environ if env is None else env
    if not e.get("GPUCC_GPU_LOCK") or "gpulock" not in e.get("LD_PRELOAD", ""):
        return False
    import shutil
    exe = shutil.which(str(cmd[0]), path=e.get("PATH"))
    return bool(exe) and os.path.basename(os.path.realpath(exe)) == "gpucc"


def _queued_for_lock(pid):
    """True while the process waits for a flock (a blocked request in /proc/locks)."""
    try:
        with open("/proc/locks") as f:
            for l in f:
                p = l.split()
                if len(p) > 5 and p[1] == "->" and p[2] == "FLOCK" and p[5] == str(pid):
                    return True
    except OSError:
        pass
    return False


# ---------------------------------------------------------------- the record of every gpucc run
#
# Every gpucc process started through gpu_run() leaves one JSON line in <log dir>/invocations.jsonl:
# command, directory, exit status, signal, status word, seconds spent waiting for the GPU lock,
# seconds inside gpucc, and the tail of its output. Retries and gcc fallbacks leave a line in
# <log dir>/events.jsonl and a loud line on stderr. The log directory is $SUITES_LOG, or a new
# directory under SUITES_OUT/logs; it is exported so that compiler wrappers started by make
# (speclike_cc.py) write to the same place.

ALLOW_RETRY = "--allow-retry" in sys.argv
_tls = threading.local()
_log_lock = threading.Lock()


def logdir():
    d = os.environ.get("SUITES_LOG")
    if not d:
        d = os.path.join(OUT, "logs", "%s-%s-%d" % (os.path.basename(sys.argv[0]).rsplit(".", 1)[0], time.strftime("%Y%m%d-%H%M%S"), os.getpid()))
        os.environ["SUITES_LOG"] = d
    os.makedirs(d, exist_ok=True)
    return d


def _append(name, rec):
    line = json.dumps(rec, sort_keys=True) + "\n"
    with _log_lock:
        fd = os.open(os.path.join(logdir(), name), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            os.write(fd, line.encode())
        finally:
            os.close(fd)


def _read(name):
    p = os.path.join(logdir(), name)
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def loud(text):
    print("!!! " + text, file=sys.stderr, flush=True)


def signal_name(n):
    try:
        return signal.Signals(n).name
    except ValueError:
        return "signal %d" % n


def last_run():
    """The record of this thread's last gpu_run(): rc, signal, status, lock_wait_s, run_s, tail, id."""
    return getattr(_tls, "last", {})


def describe(rec=None):
    """`crash (SIGABRT, exit 134, 0.31 s)`-style description of a run record (default: the last one)."""
    r = rec or last_run()
    if not r:
        return "?"
    what = signal_name(r["signal"]) + ", " if r.get("signal") else ""
    return "%s (%sexit %d, %.2f s in gpucc, %.1f s lock wait)" % (r["status"], what, r["rc"], r["run_s"], r["lock_wait_s"])


def gpu_run(cmd, cwd=None, timeout=COMPILE_TIMEOUT, what="gpucc", expect=None, env=None):
    """Run one process that uses the GPU (gpucc itself, or a program of the offload run-time), under
    an exclusive flock on $GPUCC_GPU_LOCK when that is set: taken here, or by the process itself when
    it is a gpucc with the lock library preloaded (_takes_lock_itself). Either way the wait for the
    lock is measured and is not counted against the timeout, so status `timeout` means the process
    itself ran that long (exit status 124 from the lock library's watchdog counts as a timeout too).

    Returns the record (also last_run()): status is ok / fail (non-zero exit, no signal) / crash
    (signal, abort, HSA or CUDA error text) / timeout. `expect`, if given, is a file that must exist
    after a clean exit (else `fail`)."""
    e = dict(env) if env is not None else None
    lock = (e if e is not None else os.environ).get("GPUCC_GPU_LOCK") or GPU_LOCK_DEFAULT
    if lock == "none":
        lock = None
    own = bool(lock) and _takes_lock_itself(cmd, e)
    lf = None
    t_wait = time.time()
    if lock and not own:
        os.makedirs(os.path.dirname(os.path.abspath(lock)), exist_ok=True)
        lf = open(lock, "a")
        fcntl.flock(lf, fcntl.LOCK_EX)
    t0 = time.time()
    killed = False
    try:
        p = subprocess.Popen(cmd, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=e,
                             start_new_session=True)
        # the clock of the time limit runs only while the process is not queued for the lock
        acq = None if own else t0
        while True:
            try:
                out, err = p.communicate(timeout=0.1 if own else timeout)
                rc = p.returncode
                break
            except subprocess.TimeoutExpired:
                now = time.time()
                if own:
                    if _queued_for_lock(p.pid):
                        acq = None
                        continue
                    if acq is None:
                        acq = now
                    if now - acq < timeout:
                        continue
                killed = True
                try:
                    # SIGABRT first: where core dumps are collected (coredumpctl) the stacks of the hung
                    # process can then be read; then the whole group, so that no orphan keeps the GPU
                    os.kill(p.pid, signal.SIGABRT)
                    try:
                        p.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        pass
                    os.killpg(p.pid, signal.SIGKILL)
                except OSError:
                    pass
                out, err = p.communicate()
                rc = 124
                break
        if own:
            t0 = acq if acq is not None else t0
    except OSError as ex:
        out, err, rc = b"", str(ex).encode(), 127
    finally:
        t1 = time.time()
        if lf:
            lf.close()
    text = (err + out).decode("utf-8", "replace")
    sig = -rc if rc < 0 else (rc - 128 if rc in (134, 135, 136, 137, 139) else 0)
    if killed or rc == 124:
        status, sig, killed = "timeout", 0, True
    elif rc < 0 or sig or "HSA_STATUS" in text or "[CUDA ERROR]" in text:
        status = "crash"
    elif rc != 0 or (expect and not os.path.exists(expect)):
        status = "fail"
    else:
        status = "ok"
    rec = {"t": round(t0, 3), "what": what, "cmd": [str(c) for c in cmd], "cwd": cwd or os.getcwd(), "rc": 124 if killed else (128 + sig if rc < 0 else rc),
           "signal": sig, "status": status, "lock_wait_s": round(t0 - t_wait, 3), "run_s": round(t1 - t0, 3),
           "timeout_s": timeout, "tail": text[-2000:], "pid": os.getpid()}
    with _log_lock:
        _tls.seq = getattr(_tls, "seq", 0) + 1
    rec["id"] = "%d.%d.%d" % (os.getpid(), threading.get_ident() % 100000, _tls.seq)
    # gpucc starts itself again, once, when the GPU run-time crashes while starting (docs/amd-toolchain.md)
    rec["restarted"] = "gpucc: the GPU run-time" in text and "starting again, once" in text
    _append("invocations.jsonl", rec)
    rec["out"] = text
    _tls.last = rec
    if status in ("crash", "timeout"):
        loud("gpucc %s: %s  [%s]  log id %s" % (status.upper(), describe(rec), " ".join(os.path.basename(c) if c.startswith("/") else c for c in rec["cmd"][-3:]), rec["id"]))
        tail = [l for l in text.strip().split("\n") if l.strip()][-4:]
        for l in tail:
            print("!!!     " + l[:300], file=sys.stderr, flush=True)
    return rec


def note(kind, **kw):
    """kind: retry (a compile or a whole program was tried again) / fallback (gcc compiled a file that
    gpucc was asked to compile). Logged, and announced on stderr."""
    rec = dict(kw, kind=kind, t=round(time.time(), 3), pid=os.getpid())
    _append("events.jsonl", rec)
    if kind == "retry":
        loud("RETRY %s: attempt %s was %s" % (kw.get("what", "?"), kw.get("attempt", "?"), kw.get("why", "?")))
    elif kind == "fallback":
        loud("GCC FALLBACK %s: gpucc %s; this file's code is gcc's" % (kw.get("what", "?"), kw.get("why", "?")))


def announce_events(since=0):
    """Print the loud line for events written by other processes (compiler wrappers under make).
    Returns the number of events now in the log."""
    ev = _read("events.jsonl")
    for r in ev[since:]:
        if r.get("pid") and r["pid"] != os.getpid():
            if r["kind"] == "retry":
                loud("RETRY %s: attempt %s was %s" % (r.get("what"), r.get("attempt"), r.get("why")))
            elif r["kind"] == "fallback":
                loud("GCC FALLBACK %s: gpucc %s; this file's code is gcc's" % (r.get("what"), r.get("why")))
    return len(ev)


def finish(rc=0):
    """Call at the end of a suite script: prints what happened to the gpucc processes and returns the
    exit status: `rc`, or 3 when a gpucc process aborted or timed out and --allow-retry was not given."""
    inv, ev = _read("invocations.jsonl"), _read("events.jsonl")
    n = lambda st: sum(1 for r in inv if r["status"] == st)
    waits = sorted(r["lock_wait_s"] for r in inv) or [0.0]
    print("gpucc processes: %d (%d ok, of which %d after restarting on a run-time start-up crash; %d refused the input, %d CRASHED, %d TIMED OUT); retries: %d; files compiled by gcc instead: %d; "
          "lock wait median %.2f s, longest %.1f s" % (len(inv), n("ok"), sum(1 for r in inv if r.get("restarted")), n("fail"), n("crash"), n("timeout"), sum(1 for e in ev if e["kind"] == "retry"),
                                                   sum(1 for e in ev if e["kind"] == "fallback"), waits[len(waits) // 2], waits[-1]), file=sys.stderr)
    for r in inv:
        if r["status"] in ("crash", "timeout"):
            print("  %s  %s  %s" % (r["id"], describe(r), " ".join(r["cmd"][-3:])), file=sys.stderr)
    print("per-process log: %s" % os.path.join(logdir(), "invocations.jsonl"), file=sys.stderr)
    if (n("crash") or n("timeout")) and not ALLOW_RETRY:
        print("exit status 3: a gpucc process aborted or timed out (pass --allow-retry to accept results reached by retrying)", file=sys.stderr)
        return rc or 3
    return rc


last_gpucc_seconds = 0.0     # run time of the last gpucc_compile process, without the wait for the GPU lock


def gpucc_compile(src, obj, flags, cwd=None, timeout=COMPILE_TIMEOUT):
    """One file, one gpucc process. Returns (status, message):
    ok / fail (diagnostic, clean exit) / crash (signal, abort, HSA error) / timeout.
    The full record of the run is last_run(); see gpu_run() for the lock and the log."""
    global last_gpucc_seconds
    if os.path.exists(obj):
        os.unlink(obj)
    r = gpu_run([GPUCC, "-c"] + list(flags) + [src, "-o", obj], cwd=cwd, timeout=timeout, expect=obj)
    last_gpucc_seconds = r["run_s"]
    if r["status"] == "ok":
        return "ok", r["out"]
    if r["status"] == "timeout":
        return "timeout", r["out"]
    return r["status"], "rc=%d%s " % (r["rc"], " " + signal_name(r["signal"]) if r["signal"] else "") + r["out"]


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
    # Objects with GPU offload in them are linked by gpucc, as a user would: linked by gcc they have no offload library
    # and only ever run the program's own loops.
    offload = any(b"gpucc_rt_" in open(o, "rb").read() for o in objs)
    rc, _, err, _ = run([GPUCC if offload else GCC] + objs + ["-o", exe] + list(libs), 300)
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
