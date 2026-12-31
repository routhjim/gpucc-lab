#!/usr/bin/env python3
"""Open-source programs standing in for SPEC CPU 2017 workloads our other benchmarks do not cover.

  xz        xz 5.8.5 (liblzma + the xz tool): compress and decompress 8 MB of mixed data at -6   (557.xz_r)
  x264      x264 stable snapshot, C only (--disable-asm): encode a 90-frame 640x360 synthetic clip (525.x264_r)
  olden-*   the ten Olden pointer-chasing programs from the LLVM test-suite                       (505.mcf_r's kind)
  lbm       scripts/suites/speclike_lbm.c, our own D3Q19 lattice-Boltzmann kernel                 (519.lbm_r's kind)

These are the real programs (or, for lbm, our own kernel), not the SPEC benchmarks: inputs and sizes are ours.

Usage: scripts/suites/speclike.py [--no-time] [--allow-retry] [--only name[,name...]]
       names: xz x264 olden (all ten) olden-mst ... lbm

For each program: fetch the source if it is missing (xz, x264), build it with gcc -O3 and with gpucc
(gpucc compiles, gcc links; a file gpucc cannot compile is compiled by gcc: that is announced on
stderr, listed, and the program is marked NOT COMPARABLE when the gcc-compiled code is hot), run both on a
generated input, require identical output, then measure executed instructions, cycles and L1D misses
with the perf_event launcher (cnt.c) and wall time (minimum of ROUNDS pinned runs, gcc and gpucc
alternating, under the timing lock), and take a sampling profile of the gpucc build.
--no-time: one counted run each instead of the timing rounds, no profile.

Environment (besides those of common.py): SPECLIKE_CPU (core to pin to, default 5), ROUNDS (default 5),
MAKE_JOBS (default half the CPUs), GPUCC_TIMING_LOCK (default ~/.cache/gpucc-timing.lock).
Network: only the two source archives named below are downloaded.
"""
import fcntl, glob, hashlib, json, os, re, shlex, shutil, struct, subprocess, sys, tarfile, time, urllib.request
import common as C

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(C.BENCH, "speclike")
CCW = os.path.join(HERE, "speclike_cc.py")
CPU = os.environ.get("SPECLIKE_CPU", "5")
ROUNDS = int(os.environ.get("ROUNDS", "5"))
MAKE_JOBS = int(os.environ.get("MAKE_JOBS", str(max(1, (os.cpu_count() or 2) // 2))))
TIMING_LOCK = os.environ.get("GPUCC_TIMING_LOCK", os.path.join(os.path.expanduser("~"), ".cache", "gpucc-timing.lock"))
OLDEN = os.path.join(C.BENCH, "llvm-test-suite", "MultiSource", "Benchmarks", "Olden")

# What gpucc needs to take the same source paths as gcc in glibc and in these programs:
# it does not define __GNUC__ or __USER_LABEL_PREFIX__ and has no _Float128.
GNUC = ["-D__GNUC__=7", "-D__GNUC_MINOR__=5", "-D__USER_LABEL_PREFIX__=", "-D_Float128=long double"]

XZ_VER = "5.8.5"
XZ_URL = "https://github.com/tukaani-project/xz/releases/download/v%s/xz-%s.tar.gz" % (XZ_VER, XZ_VER)
XZ_SHA = "7393bd41ebac79c9817547f27b599a55db5574978f5902453f5a9e6665fec789"
X264_COMMIT = "b35605ace3ddf7c1a5d67a2eb553f034aef41d55"      # branch `stable` on 2026-12-30
X264_URL = "https://code.videolan.org/videolan/x264/-/archive/%s/x264-%s.tar.bz2" % (X264_COMMIT, X264_COMMIT)


# ---------------------------------------------------------------- fetching

def fetch(url, dest_dir, top, sha256=None, commit=None):
    """Download and unpack an archive into dest_dir unless dest_dir/top exists. Returns dest_dir/top."""
    out = os.path.join(dest_dir, top)
    if os.path.isdir(out):
        return out
    dl = os.path.join(ROOT, "dl")
    os.makedirs(dl, exist_ok=True)
    arc = os.path.join(dl, os.path.basename(url))
    if not os.path.exists(arc):
        print("fetching", url, file=sys.stderr)
        req = urllib.request.Request(url, headers={"User-Agent": "curl"})
        with urllib.request.urlopen(req, timeout=120) as r, open(arc + ".part", "wb") as f:
            shutil.copyfileobj(r, f)
        os.rename(arc + ".part", arc)
    if sha256:
        got = hashlib.sha256(open(arc, "rb").read()).hexdigest()
        if got != sha256:
            sys.exit("%s: SHA-256 %s, expected %s" % (arc, got, sha256))
    with tarfile.open(arc) as t:
        if commit and t.pax_headers.get("comment") != commit:        # git archives carry the commit id
            sys.exit("%s: is commit %s, expected %s" % (arc, t.pax_headers.get("comment"), commit))
        os.makedirs(dest_dir, exist_ok=True)
        t.extractall(dest_dir, filter="data")
    return out


# ---------------------------------------------------------------- inputs (deterministic, generated)

def _rnd(tag, n):
    """n bytes of a SHA-256 counter stream: the same on every machine and Python version."""
    out = bytearray()
    i = 0
    while len(out) < n:
        out += hashlib.sha256(b"%s-%d" % (tag, i)).digest()
        i += 1
    return bytes(out[:n])


def gen_xz_input(path, mb=8):
    """Mixed compressibility: 3/8 word soup with skewed word frequencies, 2/8 binary records with
    counters and small fields, 1/8 noise, 2/8 copies of earlier parts with 20,000 single-byte edits."""
    unit = mb * (1 << 20) // 8
    r = _rnd(b"words", 48000)
    vocab = [bytes(97 + (r[i * 12 + j] % 26) for j in range(2 + r[i * 12 + 11] % 9)) for i in range(4000)]
    idx = _rnd(b"text", 4 * unit)
    text = bytearray()
    k = 0
    while len(text) < 3 * unit:
        a, b = idx[k], idx[k + 1]
        k += 2
        text += vocab[(a * b) % 4000 if a & 1 else (a * 16 + b % 16) % 300]
        text += b"\n" if b > 250 else b" "
    text = bytes(text[:3 * unit])
    rr = _rnd(b"rec", 2 * unit // 16 * 4)
    rec = b"".join(struct.pack("<IHHII", i, rr[i * 4] & 7, rr[i * 4 + 1], 1000000 + i * 37 + (rr[i * 4 + 2] & 3), rr[i * 4 + 3] << 8)
                   for i in range(2 * unit // 16))
    mix = bytearray(text[unit:2 * unit] + rec[:unit])
    m = _rnd(b"mut", 3 * 20000)
    for i in range(20000):
        mix[(m[i * 3] << 16 | m[i * 3 + 1] << 8 | m[i * 3 + 2]) % len(mix)] ^= 0x55
    with open(path, "wb") as f:
        f.write(text + rec + _rnd(b"noise", unit) + bytes(mix))


def gen_clip(path, W=640, H=360, frames=90):
    """Raw I420: a drifting triangle-wave luma gradient, two moving 64x48 textured blocks, fresh
    per-pixel noise 0..7 on every frame, slow chroma gradients."""
    tri = bytes(40 + (i if i < 80 else 160 - i) for i in range(160))
    base = tri * (W // 160 + 3)
    add = [bytes(min(255, v + c) for v in range(256)) for c in range(96)]
    tex = [_rnd(b"tex%d" % k, 64 * 48) for k in range(2)]
    mask = int.from_bytes(b"\x07" * (W * H), "little")
    cw, ch = W // 2, H // 2
    with open(path, "wb") as f:
        for n in range(frames):
            rows = []
            for y in range(H):
                yy = (y + n) % 190
                rows.append(base[(3 * n + y // 4) % 160:][:W].translate(add[yy if yy < 95 else 189 - yy]))
            fr = bytearray(b"".join(rows))
            for k, (x0, y0, dx, dy) in enumerate(((40, 30, 5, 2), (500, 200, -3, 1))):
                bx, by = (x0 + dx * n) % (W - 64), (y0 + dy * n) % (H - 48)
                for r in range(48):
                    fr[(by + r) * W + bx:(by + r) * W + bx + 64] = bytes(16 + (b * 200 >> 8) for b in tex[k][r * 64:r * 64 + 64])
            noise = int.from_bytes(_rnd(b"n%d" % n, W * H), "little") & mask     # every byte <= 223 + 7: no carries
            f.write((int.from_bytes(fr, "little") + noise).to_bytes(W * H, "little"))
            for p, (sx, sy) in enumerate(((1, 2), (2, 1))):
                f.write(b"".join(bytes(96 + ((x * sx + y * sy + n * (p + 1)) // 8) % 64 for x in range(cw)) for y in range(ch)))


# ---------------------------------------------------------------- building

def cc_env(mode, log, force_gcc=()):
    env = dict(os.environ)
    env.update(SPECLIKE_CC=mode, SPECLIKE_LOG=log, GPUCC=C.GPUCC, SPECLIKE_GPUCC_FLAGS=" ".join(shlex.quote(f) for f in GNUC),
               SPECLIKE_FORCE_GCC=" ".join(force_gcc))
    return env


def read_log(log):
    return [json.loads(l) for l in open(log)] if os.path.exists(log) else []


def make_build(tree, mode, configure, post, force_gcc=()):
    """Configure with gcc in a fresh build tree, apply post(tree), run make with the compiler wrapper.
    Returns {ok, make_s, files, gpucc, by_gcc: [(file, why)], log, detail}."""
    shutil.rmtree(tree, ignore_errors=True)
    os.makedirs(tree)
    rc, out, err, _ = C.run(configure, 900, cwd=tree)
    if rc != 0:
        return {"ok": False, "detail": "configure: " + (out + err).decode("utf-8", "replace")[-400:]}
    post(tree)
    log = os.path.join(tree, "cc.log")
    t0 = time.time()
    C.logdir()                                   # fixes SUITES_LOG for the compiler wrappers
    seen = C.announce_events(10 ** 9)
    p = subprocess.run(["make", "-j%d" % MAKE_JOBS, "CC=" + CCW], cwd=tree, env=cc_env(mode, log, force_gcc),
                       stdout=open(os.path.join(tree, "make.log"), "w"), stderr=subprocess.STDOUT)
    wall = time.time() - t0
    C.announce_events(seen)                      # retries and gcc fallbacks that happened under make
    recs = read_log(log)
    r = {"ok": p.returncode == 0, "make_s": wall, "files": len(recs), "gpucc": sum(1 for x in recs if x["by"] == "gpucc"),
         "gpucc_s": sum(x["s"] for x in recs if x["by"] == "gpucc"),
         "by_gcc": [(os.path.basename(x["src"]), x.get("why", ""), x.get("msg", "").strip().split("\n")[-1][-200:]) for x in recs if x["by"] == "gcc-fallback"],
         "gcc_objs": [x["obj"] for x in recs if x["by"] == "gcc-fallback" and x.get("obj")],
         "retried": [(os.path.basename(x["src"]), "; ".join(x["retried"])) for x in recs if x.get("retried")],
         "recs": recs}
    if p.returncode != 0:
        tail = [l for l in open(os.path.join(tree, "make.log"), errors="replace").read().split("\n") if "rror" in l or "undefined" in l]
        r["detail"] = "make: " + " | ".join(tail[-4:])[-600:]
    return r


def run_gpucc(cmd, cwd=None, timeout=600):
    """gpucc under the GPU lock convention of common.gpucc_compile. Returns (rc, seconds inside gpucc)."""
    r = C.gpu_run(cmd, cwd=cwd, timeout=timeout, what="gpucc batch")
    return (0 if r["status"] == "ok" else r["rc"] or 1), r["run_s"]


def batched_compile(recs, W):
    """The files gpucc compiled, again, as few gpucc processes as their flags allow (one per distinct
    directory + flag set, sources with the same base name apart). Objects are thrown away: this is
    the compile-time figure for gpucc used the way it is meant to be used. Returns (seconds, processes, ok)."""
    groups = {}
    for x in recs:
        if x["by"] != "gpucc":
            continue
        key = (x["cwd"], tuple(x["flags"]))
        gl = groups.setdefault(key, [[]])
        for g in gl:
            if os.path.basename(x["src"]) not in [os.path.basename(s) for s in g]:
                g.append(x["src"])
                break
        else:
            gl.append([x["src"]])
    total, n, ok = 0.0, 0, True
    for (cwd, flags), gl in groups.items():
        for g in gl:
            out = os.path.join(W, "batch.o")
            shutil.rmtree(out, ignore_errors=True)
            os.makedirs(out)
            rc, s = run_gpucc([C.GPUCC, "--outdir", out] + list(flags) + g, cwd=cwd)
            total += s
            n += 1
            ok = ok and rc == 0 and len(glob.glob(os.path.join(out, "*.o"))) == len(g)
    shutil.rmtree(os.path.join(W, "batch.o"), ignore_errors=True)
    return total, n, ok


def simple_build(name, srcs, flags, gcc_flags, W, libs=("-lm",), gpu_link=()):
    """Programs without a build system. Returns (gcc exe, gpucc exe or None, objects, info)."""
    eg = os.path.join(W, name + ".gcc")
    t0 = time.time()
    ok, err = C.gcc_build(srcs, eg, list(gcc_flags) + list(flags), opt="-O3", libs=libs)
    info = {"files": len(srcs), "gcc_s": time.time() - t0, "by_gcc": [], "gpucc": 0, "gcc_objs": []}
    if not ok:
        info["detail"] = "gcc: " + err[-300:]
        return None, None, [], info
    od = os.path.join(W, name + ".o")
    shutil.rmtree(od, ignore_errors=True)
    os.makedirs(od)
    objs = []
    info["gpucc_s"] = 0.0
    for s in srcs:
        o = os.path.join(od, os.path.basename(s)[:-2] + ".o")
        st, msg = C.gpucc_compile(s, o, list(flags))
        if st == "ok":
            info["gpucc"] += 1
            info["gpucc_s"] += C.last_gpucc_seconds
        else:
            info["by_gcc"].append((os.path.basename(s), st, msg.strip().split("\n")[-1][-200:]))
            info["gcc_objs"].append(o)
            C.note("fallback", what="%s %s" % (name, os.path.basename(s)), why="%s: %s" % (st, C.describe()))
            C.run([C.GCC, "-O3", "-w", "-c"] + list(gcc_flags) + list(flags) + [s, "-o", o], 300)
        objs.append(o)
    ex = os.path.join(W, name + ".gpu")
    rc, _, err, _ = C.run([C.GCC] + objs + ["-o", ex] + list(gpu_link) + list(libs), 300)
    if rc != 0:
        info["detail"] = "link: " + " | ".join(l for l in err.decode("utf-8", "replace").split("\n") if "warning" not in l)[-300:]
        return eg, None, objs, info
    return eg, ex, objs, info


# ---------------------------------------------------------------- measuring

_tools = {}


def tool(W, what):
    """cnt: the perf_event_open launcher. prof.o: the sampling profiler object."""
    if what not in _tools:
        if what == "cnt":
            p = os.path.join(W, "cnt")
            rc, _, err, _ = C.run([C.GCC, "-O2", "-w", os.path.join(HERE, "cnt.c"), "-o", p], 120)
        else:
            p = os.path.join(W, "sampling_prof.o")
            rc, _, err, _ = C.run([C.GCC, "-O2", "-w", "-c", os.path.join(C.REPO, "tests", "hip", "sampling_prof.c"), "-o", p], 120)
        _tools[what] = p if rc == 0 else None
    return _tools[what]


def run_steps(steps, W, counted=True, env=None, timeout=900):
    """steps: [(argv, stdout file or None, cwd or None)]. Runs them pinned to CPU, through cnt when counted.
    Returns {rc, wall, instr, cycles, l1d, brmiss} summed over the steps (counters None if unavailable)."""
    tot = {"rc": 0, "wall": 0.0, "instr": 0, "cycles": 0, "l1d": 0, "brmiss": 0}
    cnt = tool(W, "cnt") if counted else None
    for argv, out, cwd in steps:
        cmd = ["taskset", "-c", CPU] + ([cnt] if cnt else []) + list(argv)
        t0 = time.time()
        try:
            p = subprocess.run(cmd, cwd=cwd, stdin=subprocess.DEVNULL, stdout=open(out, "wb") if out else subprocess.DEVNULL,
                               stderr=subprocess.PIPE, timeout=timeout, env=env)
            rc, err = p.returncode, p.stderr.decode("utf-8", "replace")
        except subprocess.TimeoutExpired:
            rc, err = 124, ""
        tot["wall"] += time.time() - t0
        m = re.search(r"CNT instr (\d+) cycles (\d+) branches (\d+) brmiss (\d+) l1dmiss (\d+)", err)
        if m and int(m.group(1)) > 0:
            tot["instr"] += int(m.group(1)); tot["cycles"] += int(m.group(2)); tot["brmiss"] += int(m.group(4)); tot["l1d"] += int(m.group(5))
        else:
            tot["instr"] = None if cnt else tot["instr"]
        if rc != 0:
            tot["rc"] = rc
        if tot["instr"] is None:
            tot.update(cycles=None, l1d=None, brmiss=None)
            cnt = None
    return tot


def measure(steps_gcc, steps_gpu, W, timed):
    """Timing rounds under the timing lock: gcc and gpucc alternate, ROUNDS times. Rounds in which
    gcc's own time is more than 5% above its best are dropped (something else was running)."""
    if not timed:
        return {"gcc": run_steps(steps_gcc, W), "gpucc": run_steps(steps_gpu, W), "rounds": 0}
    os.makedirs(os.path.dirname(TIMING_LOCK), exist_ok=True)
    with open(TIMING_LOCK, "a") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        rs = [(run_steps(steps_gcc, W), run_steps(steps_gpu, W)) for _ in range(ROUNDS)]
    best = min(a["wall"] for a, _ in rs)
    kept = [(a, b) for a, b in rs if a["wall"] <= best * 1.05]
    return {"gcc": min((a for a, _ in kept), key=lambda r: r["wall"]), "gpucc": min((b for _, b in kept), key=lambda r: r["wall"]),
            "rounds": ROUNDS, "dropped": ROUNDS - len(kept)}


def profile(objs, link, steps_for, W, name):
    """Link the gpucc objects with the sampling profiler (-no-pie), run the workload, return the top
    functions as [(percent, name)]. steps_for(exe) gives the steps. Samples outside the program's
    own text (libc, libm) are reported as one line."""
    po = tool(W, "prof.o")
    exe = os.path.join(W, name + ".prof")
    rc, _, err, _ = C.run([C.GCC, "-no-pie", "-o", exe] + list(objs) + [po] + list(link), 300)
    if rc != 0 or not po:
        return []
    samples = []
    for i, st in enumerate(steps_for(exe)):
        sf = os.path.join(W, "%s.samp%d" % (name, i))
        env = dict(os.environ, PROF_OUT=sf)
        run_steps([st], W, counted=False, env=env)
        if os.path.exists(sf):
            samples += [int(l, 16) for l in open(sf) if l.strip()]
            os.unlink(sf)
    syms = []
    for l in subprocess.check_output(["nm", "-n", "--defined-only", exe], text=True).splitlines():
        p = l.split()
        if len(p) == 3 and p[1] in "tT":
            syms.append((int(p[0], 16), p[2]))
    import bisect, collections
    addrs = [a for a, _ in syms]
    end = max(addrs) if addrs else 0
    c = collections.Counter()
    for a in samples:
        i = bisect.bisect_right(addrs, a) - 1
        c["[libc/libm]" if i < 0 or a > end + 4096 or syms[i][1] in ("_fini", "_init") else syms[i][1]] += 1
    n = max(1, len(samples))
    _profile_all[name] = {k: 100.0 * v / n for k, v in c.items()}
    return [(100.0 * v / n, k) for k, v in c.most_common(6)]


_profile_all = {}        # program -> {function: percent of samples} of the last profile() call


def gcc_code(objs):
    """Functions defined in the given objects (the ones gcc compiled in a gpucc build): {name: bytes}."""
    out = {}
    for o in objs:
        if not os.path.exists(o):
            continue
        for l in subprocess.run(["nm", "-S", "--defined-only", o], stdout=subprocess.PIPE, text=True).stdout.splitlines():
            p = l.split()
            if len(p) == 4 and p[2] in "tT":
                out[p[3]] = out.get(p[3], 0) + int(p[1], 16)
    return out


def comparability(r):
    """A gpucc result is comparable with gcc's only when the code that runs was compiled by gpucc.
    Sets r["comparable"] (True / False) and r["comparable_why"]. Files gcc compiled that contain no
    code (tables) do not count. With a profile: not comparable when functions from gcc-compiled files
    take 1% of the samples or more. Without one (--no-time): not comparable as soon as gcc compiled
    any code, because how hot it is was not measured."""
    code = gcc_code(r.pop("gcc_objs", []))
    r["gcc_code_bytes"] = sum(code.values())
    if not code:
        r["comparable"], r["comparable_why"] = True, ""
        return
    prof = _profile_all.get(r["name"])
    if prof is None:
        r["comparable"] = False
        r["comparable_why"] = "%d functions (%d bytes) were compiled by gcc and no profile was taken" % (len(code), sum(code.values()))
        return
    hot = sorted(((v, k) for k, v in prof.items() if k in code), reverse=True)
    share = sum(v for v, _ in hot)
    r["gcc_code_share"] = share
    r["comparable"] = share < 1.0
    r["comparable_why"] = "gcc-compiled functions take %.1f%% of the samples%s" % (share, (": " + ", ".join("%s %.1f%%" % (k, v) for v, k in hot[:3])) if hot else "")


def same(a, b):
    return os.path.exists(a) and os.path.exists(b) and open(a, "rb").read() == open(b, "rb").read()


# ---------------------------------------------------------------- the programs

def finish(r, steps_of, outputs_of, extra_check, objs, link, W, timed):
    """Shared tail: run both builds once for the verdict, then measure and profile."""
    eg, ex = r.pop("exe_gcc"), r.pop("exe_gpu")
    if not eg or not ex:
        r["result"] = "gcc build failed" if not eg else "gpucc build failed"
        return r
    a = run_steps(steps_of(eg, "gcc"), W, counted=False)
    b = run_steps(steps_of(ex, "gpu"), W, counted=False)
    if a["rc"] != 0:
        r["result"] = "gcc build does not run (rc %d)" % a["rc"]
        return r
    good = b["rc"] == 0 and all(same(x, y) for x, y in zip(outputs_of("gcc"), outputs_of("gpu"))) and extra_check()
    r["result"] = "pass" if good else ("gpucc build crashed or timed out (rc %d)" % b["rc"] if b["rc"] else "output differs")
    if not good:
        return r
    r["m"] = measure(steps_of(eg, "gcc"), steps_of(ex, "gpu"), W, timed)
    if timed:
        r["profile"] = profile(objs, link, lambda exe: steps_of(exe, "prof"), W, r["name"])
    comparability(r)
    if not r["comparable"]:
        C.loud("NOT COMPARABLE %s: %s" % (r["name"], r["comparable_why"]))
    return r


def xz(W, timed):
    r = {"name": "xz", "spec": "557.xz_r", "exe_gcc": None, "exe_gpu": None}
    src = fetch(XZ_URL, os.path.join(ROOT, "xz"), "xz-" + XZ_VER, sha256=XZ_SHA)
    # Portable C on both sides: no assembler, no CLMUL CRC, no intrinsics headers, the C range decoder
    # (LZMA_RANGE_DECODER_CONFIG=0; the default on x86-64 is inline assembly), single thread.
    cfg = [os.path.join(src, "configure"), "--disable-shared", "--disable-nls", "--disable-assembler", "--disable-clmul-crc",
           "--enable-threads=no", "--disable-xzdec", "--disable-lzmadec", "--disable-lzmainfo", "--disable-scripts", "--disable-doc",
           "--enable-sandbox=no", "--disable-dependency-tracking", "ac_cv_header_immintrin_h=no", "ac_cv_header_cpuid_h=no",
           "CFLAGS=-O3", "CPPFLAGS=-DLZMA_RANGE_DECODER_CONFIG=0"]

    def post(tree):
        pass
    tg, tp = os.path.join(W, "xz.gcc"), os.path.join(W, "xz.gpu")
    bg = make_build(tg, "gcc", cfg, post)
    bp = make_build(tp, "gpucc", cfg, post)
    r.update(files=bp.get("files"), gpucc_files=bp.get("gpucc"), by_gcc=bp.get("by_gcc", []), gcc_make_s=bg.get("make_s"),
             gpucc_make_s=bp.get("make_s"), gpucc_s=bp.get("gpucc_s"), detail=bg.get("detail") or bp.get("detail", ""),
             gcc_objs=bp.get("gcc_objs", []), retried=bp.get("retried", []))
    if bg["ok"]:
        r["exe_gcc"] = os.path.join(tg, "src", "xz", "xz")
    if bp["ok"]:
        r["exe_gpu"] = os.path.join(tp, "src", "xz", "xz")
        r["batch_s"], r["batch_n"], r["batch_ok"] = batched_compile(bp["recs"], W)
    inp = os.path.join(W, "xz-input.bin")
    if not os.path.exists(inp):
        gen_xz_input(inp)
    r["workload"] = "xz -6 then xz -d on %d MB generated mixed data" % (os.path.getsize(inp) >> 20)

    def steps(exe, tag):
        c, d = os.path.join(W, "xz.%s.xz" % tag), os.path.join(W, "xz.%s.back" % tag)
        return [([exe, "-6", "-T1", "-c", inp], c, None), ([exe, "-d", "-c", c], d, None)]
    outs = lambda tag: [os.path.join(W, "xz.%s.xz" % tag)]
    objs = sorted(glob.glob(os.path.join(tp, "src", "xz", "*.o"))) + [os.path.join(tp, "src", "liblzma", ".libs", "liblzma.a")]
    return finish(r, steps, outs, lambda: same(inp, os.path.join(W, "xz.gpu.back")) and same(inp, os.path.join(W, "xz.gcc.back")), objs, [], W, timed)


def x264(W, timed):
    r = {"name": "x264", "spec": "525.x264_r", "exe_gcc": None, "exe_gpu": None}
    src = fetch(X264_URL, os.path.join(ROOT, "x264"), "x264-" + X264_COMMIT, commit=X264_COMMIT)
    cfg = [os.path.join(src, "configure"), "--disable-asm", "--disable-opencl", "--disable-thread", "--disable-avs", "--disable-swscale",
           "--disable-lavf", "--disable-ffms", "--disable-gpac", "--disable-lsmash", "--disable-interlaced", "--enable-static"]

    def post(tree):
        # GNU vector types off (gpucc refuses them; they only serve 16-byte copies here), and plain
        # -O3: x264's own flags add -ffast-math (results would depend on the compiler) and
        # -fno-tree-vectorize (the vectoriser is what this comparison is about).
        p = os.path.join(tree, "config.h")
        s = open(p).read().replace("#define HAVE_VECTOREXT 1", "#define HAVE_VECTOREXT 0")
        open(p, "w").write(s)
        p = os.path.join(tree, "config.mak")
        s = "\n".join(l.replace(" -ffast-math", "").replace(" -fno-tree-vectorize", "") if l.startswith("CFLAGS=") else l
                      for l in open(p).read().split("\n"))
        open(p, "w").write(s)
    tg, tp = os.path.join(W, "x264.gcc"), os.path.join(W, "x264.gpu")
    bg = make_build(tg, "gcc", cfg, post)
    # common/tables.c (constant tables, no code) goes to gcc: gpucc gets integer arrays initialised
    # from floating constant expressions wrong (tests/hip/findings/int_array_float_const_init.c).
    bp = make_build(tp, "gpucc", cfg, post, force_gcc=["tables.c"])
    r.update(files=bp.get("files"), gpucc_files=bp.get("gpucc"), by_gcc=bp.get("by_gcc", []), gcc_make_s=bg.get("make_s"),
             gpucc_make_s=bp.get("make_s"), gpucc_s=bp.get("gpucc_s"), detail=bg.get("detail") or bp.get("detail", ""),
             gcc_objs=bp.get("gcc_objs", []), retried=bp.get("retried", []))
    if bg["ok"]:
        r["exe_gcc"] = os.path.join(tg, "x264")
    if bp["ok"]:
        r["exe_gpu"] = os.path.join(tp, "x264")
        r["batch_s"], r["batch_n"], r["batch_ok"] = batched_compile(bp["recs"], W)
    clip = os.path.join(W, "clip-640x360.yuv")
    if not os.path.exists(clip):
        gen_clip(clip)
    r["workload"] = "encode 90 generated 640x360 frames, --preset medium --crf 23 --threads 1"

    def steps(exe, tag):
        return [([exe, "--preset", "medium", "--crf", "23", "--threads", "1", "--input-res", "640x360", "--fps", "25", "--no-progress",
                  "--quiet", "-o", os.path.join(W, "x264.%s.264" % tag), clip], None, None)]
    objs = sorted(os.path.join(d, f) for d, _, fs in os.walk(tp) for f in fs if f.endswith(".o"))
    return finish(r, steps, lambda tag: [os.path.join(W, "x264.%s.264" % tag)], lambda: True, objs, ["-lm"], W, timed)


# Olden: arguments chosen so that gcc -O3 runs about 1-2 s (power: fixed size) and, except for bh and
# power, the heap is larger than the 32 MB L3. The comment gives the peak resident size.
OLDEN_ARGS = {
    "bh": ["40000", "30"],                       # 10 MB   Barnes-Hut n-body, floating point
    "bisort": ["3000000"],                       # 67 MB   bitonic sort of a binary tree
    "em3d": ["2048", "1000", "125"],             # 97 MB   bipartite graph, electromagnetic wave propagation
    "health": ["10", "40", "1"],                 # 485 MB  linked lists of patients in a tree of hospitals
    "mst": ["4000"],                             # 409 MB  minimum spanning tree, hash tables of edges
    "perimeter": ["11"],                         # 351 MB  quad tree
    "power": [],                                 # 3 MB    power-system optimisation, floating point
    "treeadd": ["24"],                           # 530 MB  sum over a binary tree
    "tsp": ["2048000"],                          # 133 MB  travelling salesman, tree of cities
    "voronoi": ["1000000", "20", "32", "7"],     # 837 MB  Voronoi diagram, quad-edge structure
}


def olden(p, W, timed):
    name = "olden-" + p
    r = {"name": name, "spec": "505.mcf_r (kind)", "workload": "%s %s" % (p, " ".join(OLDEN_ARGS[p]))}
    d = os.path.join(OLDEN, p)
    srcs = sorted(glob.glob(os.path.join(d, "*.c")))
    # bh declares its globals in a header without `extern` (needs -fcommon); gpucc always emits
    # strong definitions, so the gpucc objects are linked with duplicate definitions allowed.
    eg, ex, objs, info = simple_build(name, srcs, ["-DTORONTO", "-I", d], ["-std=gnu89", "-fcommon"], W,
                                      gpu_link=["-Wl,--allow-multiple-definition"] if p == "bh" else [])
    r.update(files=info["files"], gpucc_files=info["gpucc"], by_gcc=info["by_gcc"], gcc_make_s=info.get("gcc_s"),
             gpucc_s=info.get("gpucc_s"), detail=info.get("detail", ""), exe_gcc=eg, exe_gpu=ex, gcc_objs=info.get("gcc_objs", []))
    steps = lambda exe, tag: [([exe] + OLDEN_ARGS[p], os.path.join(W, "%s.%s.out" % (name, tag)), None)]
    link = ["-lm"] + (["-Wl,--allow-multiple-definition"] if p == "bh" else [])
    return finish(r, steps, lambda tag: [os.path.join(W, "%s.%s.out" % (name, tag))], lambda: True, objs, link, W, timed)


def lbm(W, timed):
    r = {"name": "lbm", "spec": "519.lbm_r (kind; our own kernel)", "workload": "D3Q19, 160x96x90 cells, 12 steps"}
    eg, ex, objs, info = simple_build("lbm", [os.path.join(HERE, "speclike_lbm.c")], [], ["-std=gnu11"], W)
    r.update(files=info["files"], gpucc_files=info["gpucc"], by_gcc=info["by_gcc"], gcc_make_s=info.get("gcc_s"),
             gpucc_s=info.get("gpucc_s"), detail=info.get("detail", ""), exe_gcc=eg, exe_gpu=ex, gcc_objs=info.get("gcc_objs", []))
    steps = lambda exe, tag: [([exe], os.path.join(W, "lbm.%s.out" % tag), None)]
    return finish(r, steps, lambda tag: [os.path.join(W, "lbm.%s.out" % tag)], lambda: True, objs, ["-lm"], W, timed)


# ---------------------------------------------------------------- report

def big(n):
    return "-" if n is None else ("%.2f G" % (n / 1e9) if n >= 1e9 else "%.1f M" % (n / 1e6))


def ratio(a, b):
    return "-" if not a or not b else "%.2f" % (b / a)


def tables(rs, timed):
    md = ["| program | stands in for | workload | result | instructions gcc -O3 | gpucc | ratio | cycles gcc -O3 | gpucc | ratio |"
          + (" time gcc -O3 s | gpucc s | ratio |" if timed else "") + " files by gcc |",
          "|---|---|---|---|---:|---:|---:|---:|---:|---:|" + ("---:|---:|---:|" if timed else "") + "---|"]
    for r in rs:
        m = r.get("m")
        g, p = (m["gcc"], m["gpucc"]) if m else ({}, {})
        verdict = r["result"] + ("" if r.get("comparable", True) else ", NOT COMPARABLE")
        row = [r["name"], r["spec"], r.get("workload", ""), verdict, big(g.get("instr")), big(p.get("instr")), ratio(g.get("instr"), p.get("instr")),
               big(g.get("cycles")), big(p.get("cycles")), ratio(g.get("cycles"), p.get("cycles"))]
        if timed:
            row += ["%.3f" % g["wall"] if m else "-", "%.3f" % p["wall"] if m else "-", ratio(g.get("wall"), p.get("wall"))]
        row.append(", ".join("%s (%s)" % (f, why) for f, why, _ in r.get("by_gcc", [])) or "none")
        md.append("| " + " | ".join(row) + " |")
    md += ["", "| program | L1D misses gcc -O3 | gpucc | ratio | branch misses gcc -O3 | gpucc |", "|---|---:|---:|---:|---:|---:|"]
    for r in rs:
        if r.get("m"):
            g, p = r["m"]["gcc"], r["m"]["gpucc"]
            md.append("| %s | %s | %s | %s | %s | %s |" % (r["name"], big(g.get("l1d")), big(p.get("l1d")), ratio(g.get("l1d"), p.get("l1d")),
                                                          big(g.get("brmiss")), big(p.get("brmiss"))))
    # gcc: wall time of the whole build (make -jN, or one gcc command). gpucc: the sum of the gpucc
    # process times (they run one at a time on the GPU), then the same files in as few processes as possible.
    md += ["", "| program | C files | by gpucc | gcc -O3 build, wall s | gpucc, one process per file, s | gpucc, batched, s (processes) |", "|---|---:|---:|---:|---:|---:|"]
    for r in rs:
        f = lambda x: "-" if x is None else "%.2f" % x
        bt = "%.2f (%d)%s" % (r["batch_s"], r["batch_n"], "" if r.get("batch_ok") else " FAILED") if "batch_s" in r else "-"
        md.append("| %s | %s | %s | %s | %s | %s |" % (r["name"], r.get("files", "-"), r.get("gpucc_files", "-"), f(r.get("gcc_make_s")), f(r.get("gpucc_s")), bt))
    if timed:
        md += ["", "Sampling profile of the gpucc build (share of samples):", ""]
        for r in rs:
            if r.get("profile"):
                md.append("- %s: %s" % (r["name"], ", ".join("%s %.1f%%" % (k, v) for v, k in r["profile"])))
        dropped = sum(r["m"].get("dropped", 0) for r in rs if r.get("m"))
        md += ["", "Times: minimum of %d pinned runs (core %s), gcc and gpucc alternating; %d rounds dropped because gcc's own time was more than 5%% above its best."
               % (ROUNDS, CPU, dropped)]
    for r in rs:
        if not r.get("comparable", True):
            md += ["", "%s is NOT COMPARABLE with gcc: %s. Its ratios describe a mix of gpucc's and gcc's code." % (r["name"], r["comparable_why"])]
        for f, how in r.get("retried", []):
            md += ["", "%s, %s: compiled by gpucc on the second attempt; the first was %s" % (r["name"], f, how)]
        if r.get("detail"):
            md += ["", "%s: %s" % (r["name"], r["detail"])]
        for f, why, msg in r.get("by_gcc", []):
            if msg:
                md += ["", "%s, %s compiled by gcc: %s" % (r["name"], f, msg)]
    return "\n".join(md) + "\n"


def main():
    timed = "--no-time" not in sys.argv
    only = []
    if "--only" in sys.argv:
        only = sys.argv[sys.argv.index("--only") + 1].split(",")
    names = ["xz", "x264"] + ["olden-" + p for p in OLDEN_ARGS] + ["lbm"]
    sel = [n for n in names if not only or n in only or (n.startswith("olden-") and "olden" in only)]
    if not os.path.exists(C.GPUCC):
        sys.exit("gpucc not found at %s (build it or set GPUCC)" % C.GPUCC)
    if any(n.startswith("olden-") for n in sel):
        C.need(OLDEN, "LLVM test-suite (Olden)")
    W = C.workdir("speclike")
    rs = []
    for n in sel:
        print("==", n, file=sys.stderr, flush=True)
        r = xz(W, timed) if n == "xz" else x264(W, timed) if n == "x264" else lbm(W, timed) if n == "lbm" else olden(n[6:], W, timed)
        r.pop("exe_gcc", None); r.pop("exe_gpu", None)
        rs.append(r)
        print("  ", r["result"], file=sys.stderr, flush=True)
    text = tables(rs, timed)
    print(text)
    C.save("speclike.json", rs)
    C.save("speclike.md", text)
    sys.exit(C.finish(0 if all(r["result"] == "pass" for r in rs) else 1))


if __name__ == "__main__":
    main()
