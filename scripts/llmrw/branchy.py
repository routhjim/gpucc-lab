"""Branchy-code rewrites for scripts/llmrw: whole programs, hot functions, acceptance by cycles.

Used through llmrw.py:

  llmrw.py bhot     PROGRAMS.json [program ...]   cycles and wrong branch guesses per function, gpucc and gcc -O3: profile.json
  llmrw.py bprompts PROGRAMS.json [program ...]   one prompt per target function (catalogue-branchy.md + context)
  llmrw.py bask     PROGRAMS.json --endpoint URL --model NAME        (optional; same client as `ask`)
  llmrw.py bcheck   PROGRAMS.json [program ...] [--only FN] [--force]   verify the replies, write the sidecars
  llmrw.py bbench   PROGRAMS.json [program ...]   all accepted rewrites together: cycles, both compilers
  llmrw.py breport  PROGRAMS.json                 the tables of docs/llm-rewrite-branchy.md

A program (one entry of PROGRAMS.json) is a list of C files with their flags, an optional harness
with main(), inputs (each a list of steps to run) and target functions. README.md has the fields.

There is no recogniser for these rewrites. A reply is accepted when every correctness check passes
(same output with gcc -O1 and with gpucc on every input, sanitizers clean, function-level fuzz when
the reply gives a fuzz line) AND the gpucc build takes at least MIN_GAIN fewer cycles on the
benchmark input (three link addresses, original and rewrite taking turns). Correct but not faster is
recorded as "no gain", not accepted. LLMRW_TIMEIT names a wrapper for every timed run.
"""
import bisect, collections, glob, hashlib, json, os, re, shutil, sys, time
from concurrent.futures import ThreadPoolExecutor
import ctext as CT

L = None                    # the llmrw module (set by main)
MIN_GAIN = 0.03             # accepted: the benchmark input takes at least this fraction fewer cycles
JOBS = int(os.environ.get("JOBS", "8"))
MAX_PROMPT_LINES = 900     # a function longer than this (as written) is not sent to the model
KINDS = ("branch-free", "table", "test-order", "merge-tests", "specialise", "scalar-cache", "outline-cold", "idiom", "hoist", "shorten-chain")
# `mark`: gcc build in which every branch of the source is still a branch, with line numbers: it says which source lines cost time
OPT = {"gcc": "-O1", "san": "-O1", "gcc3": "-O3", "mark": "-O1"}
MARK = ["-g", "-fno-if-conversion", "-fno-if-conversion2", "-fno-ssa-phiopt", "-fno-tree-loop-if-convert", "-fno-reorder-blocks", "-fno-crossjumping"]
PADS = (0, 5, 21)          # links of one object set that differ in where the code starts (units of 64 bytes): the predictor hashes addresses


def say(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------------------- programs
class Prog:
    def __init__(self, d, base):
        self.d, self.name, self.base = d, d["name"], base
        # "local": the unit's files (prompts, replies, sidecars) stay in the scratch directory: sources whose
        # licence does not allow quoting them in this repository (x264: GPL)
        self.dir = os.path.join(L.TMP, "local_" + self.name) if d.get("local") else os.path.join(base, self.name)
        self.sname = d.get("scratch", self.name)      # controls share the build directory of the program they copy
        self.root = L.ROOT if d.get("root") == "@repo" else os.path.join(L.BENCH, d.get("root", ""))
        self.flags = d.get("flags", [])
        self.gpucc_flags = d.get("gpucc_flags", [])
        self.gcc_flags = d.get("gcc_flags", [])
        self.libs = d.get("libs", ["-lm"])
        self.force_gcc = set(d.get("force_gcc", []))
        self.inputs = d["inputs"]
        self.targets = d.get("targets", [])
        self.ignore = re.compile(d["ignore"].encode()) if d.get("ignore") else None
        self.tus = []                       # [{src (absolute), cwd, flags}]
        if d.get("db"):
            # a compile database written by a set-up script: [{src, cwd, flags}] with paths relative to the scratch directory
            dbp = os.path.join(L.TMP, d["db"])
            if os.path.exists(dbp):
                for e in json.load(open(dbp)):
                    self.tus.append(dict(src=os.path.join(L.TMP, e["src"]) if not os.path.isabs(e["src"]) else e["src"],
                                         cwd=os.path.join(L.TMP, e["cwd"]) if not os.path.isabs(e["cwd"]) else e["cwd"], flags=e["flags"]))
        else:
            ex = set(d.get("exclude", []))
            for pat in d["files"]:
                for f in sorted(glob.glob(os.path.join(self.root, pat), recursive=True)):
                    if os.path.basename(f) not in ex and not any(x in f for x in d.get("exclude_dirs", [])):
                        self.tus.append(dict(src=f, cwd=self.root, flags=[x.replace("@root", self.root).replace("@repo", L.ROOT) for x in self.flags]))
        self.res = os.path.normpath(os.path.join(base, d.get("base", ".")))     # where harness/, inputs/ and inputs_gen.py are
        self.harness = os.path.join(self.res, d["harness"]) if d.get("harness") else None

    def path(self, *p):
        os.makedirs(self.dir, exist_ok=True)
        return os.path.join(self.dir, *p)

    def scratch(self, *p):
        d = os.path.join(L.TMP, "b_" + self.sname)
        os.makedirs(d, exist_ok=True)
        q = os.path.join(d, *p)
        os.makedirs(os.path.dirname(q), exist_ok=True)
        return q

    def tu_index(self, rel):
        """Index of the translation unit a target's `file` names (a path suffix)."""
        hits = [i for i, t in enumerate(self.tus) if t["src"].endswith("/" + rel) or t["src"] == rel]
        if len(hits) != 1:
            raise ValueError("%s: file %s matches %d translation units" % (self.name, rel, len(hits)))
        return hits[0]

    def rel(self, i):
        s = self.tus[i]["src"]
        for top in (self.root, L.TMP):
            if s.startswith(top + "/"):
                return s[len(top) + 1:]
        return os.path.basename(s)

    # ---- compiling
    def obj(self, kind, i):
        return self.scratch(kind, "%04d.o" % i)

    def compile_tu(self, kind, i, out, src=None):
        """Compile translation unit i (or a patched copy `src` of it) with one of gcc | san | gcc3 | gpucc. Returns "" or an error."""
        tu = self.tus[i]
        inc = ["-I", os.path.dirname(tu["src"])] if src else []
        s = src or tu["src"]
        if kind == "gpucc" and os.path.basename(tu["src"]) not in self.force_gcc:
            if os.path.exists(out):
                os.unlink(out)
            for attempt in range(2):         # one retry: gpucc sometimes dies when the GPU is contended
                rc, o, e = L.gpucc_run(["-c"] + inc + tu["flags"] + self.gpucc_flags + [s, "-o", out], cwd=tu["cwd"])
                if rc == 0 and os.path.exists(out):
                    return ""
                if rc not in (124, 134, 139, -6, -11):
                    break
            return "gpucc rc=%d: %s" % (rc, (e + o).decode(errors="replace")[-800:])
        opt = OPT.get(kind, "-O3")
        cmd = [L.SAN_CC if kind == "san" else L.GCC, opt, "-w", "-c"] + (["-ffp-contract=off"] if kind in ("gcc", "san") else []) \
            + (L.SAN + ["-fPIE"] if kind == "san" else MARK if kind == "mark" else []) + self.gcc_flags + inc + tu["flags"] + [s, "-o", out]
        rc, _, err = L.run(cmd, 1800, cwd=tu["cwd"], env=L.clean_env())
        return "" if rc == 0 else "%s: %s" % (kind, err.decode(errors="replace")[-800:])

    def harness_obj(self, kind):
        if not self.harness:
            return []
        o = self.scratch(kind, "harness.o")
        if not os.path.exists(o) or os.path.getmtime(o) < os.path.getmtime(self.harness):
            cmd = [L.SAN_CC if kind == "san" else L.GCC, "-O2", "-w", "-c"] + (L.SAN + ["-fPIE"] if kind == "san" else []) \
                + [x.replace("@root", self.root).replace("@repo", L.ROOT) for x in self.flags] + [self.harness, "-o", o]
            rc, _, err = L.run(cmd, 600, cwd=self.root, env=L.clean_env())
            if rc != 0:
                raise RuntimeError("harness does not compile: " + err.decode(errors="replace")[-600:])
        return [o]

    def build_all(self, kind):
        """Objects of the original program (cached in the scratch directory). Returns "" or an error."""
        todo = []
        stamp = os.path.getmtime(L.GPUCC) if kind == "gpucc" and os.path.exists(L.GPUCC) else 0
        for i, tu in enumerate(self.tus):
            o = self.obj(kind, i)
            if not os.path.exists(o) or os.path.getmtime(o) < max(os.path.getmtime(tu["src"]), stamp):
                todo.append(i)
        errs = []
        if kind == "gpucc":
            # one gpucc process per group of files with the same directory and flags (one wait for the GPU
            # instead of one per file); whatever a batch does not produce is compiled alone
            groups = {}
            for i in todo:
                tu = self.tus[i]
                if os.path.basename(tu["src"]) in self.force_gcc:
                    continue
                gl = groups.setdefault((tu["cwd"], tuple(tu["flags"])), [[]])
                for g in gl:
                    if os.path.basename(tu["src"]) not in [os.path.basename(self.tus[j]["src"]) for j in g]:
                        g.append(i); break
                else:
                    gl.append([i])
            for (cwd, flags), gl in groups.items():
                for g in gl:
                    if len(g) < 2 or os.environ.get("LLMRW_BATCH", "1") == "0":
                        continue
                    od = self.scratch("batch", ".dir")
                    od = os.path.dirname(od)
                    shutil.rmtree(od, ignore_errors=True)
                    os.makedirs(od)
                    L.gpucc_run(["--outdir", od] + list(flags) + self.gpucc_flags + [self.tus[j]["src"] for j in g], cwd=cwd, timeout=280)
                    for j in g:
                        o = os.path.join(od, os.path.basename(self.tus[j]["src"])[:-2] + ".o")
                        if os.path.exists(o):
                            shutil.move(o, self.obj(kind, j))
                    shutil.rmtree(od, ignore_errors=True)
            for i in todo:
                o = self.obj(kind, i)
                tu = self.tus[i]
                if os.path.exists(o) and os.path.getmtime(o) >= max(os.path.getmtime(tu["src"]), stamp):
                    continue
                e = self.compile_tu(kind, i, o)
                if e:
                    errs.append("%s: %s" % (self.rel(i), e))
        else:
            with ThreadPoolExecutor(JOBS) as ex:
                for i, e in zip(todo, ex.map(lambda i: self.compile_tu(kind, i, self.obj(kind, i)), todo)):
                    if e:
                        errs.append("%s: %s" % (self.rel(i), e))
        return "\n".join(errs)

    def link(self, kind, exe, override=None, extra=(), first=()):
        objs = list(first) + [(override or {}).get(i, self.obj(kind, i)) for i in range(len(self.tus))] + self.harness_obj(kind)
        rsp = exe + ".rsp"
        open(rsp, "w").write("\n".join(objs) + "\n")
        cmd = [L.SAN_CC if kind == "san" else L.GCC] + (L.SAN + ["-pie"] if kind == "san" else []) + ["@" + rsp, "-o", exe] + list(extra) + self.libs
        rc, _, err = L.run(cmd, 600, env=L.clean_env())
        return "" if rc == 0 else "link: " + err.decode(errors="replace")[-800:]

    # ---- running
    def gen_inputs(self):
        """Generated input files of the program, made once: <scratch>/in/."""
        d = self.scratch("in", ".dir")
        d = os.path.dirname(d)
        gen = self.d.get("gen")
        if gen and not os.path.exists(os.path.join(d, ".done")):
            sys.path.insert(0, self.res)
            import inputs_gen
            getattr(inputs_gen, gen)(d)
            open(os.path.join(d, ".done"), "w").write("ok\n")
        return d

    def run_dir(self, top):
        """An empty directory, or a copy of `src_dir` (programs that open their input files by relative names)."""
        if self.d.get("src_dir"):
            shutil.copytree(self.d["src_dir"], top, symlinks=True)
        else:
            os.makedirs(top)

    def steps(self, inp):
        return inp.get("steps") or [dict(args=inp.get("args", []), stdin=inp.get("stdin"))]

    def run_input(self, exe, inp, tag, count=False):
        """Run every step of an input in a fresh directory.
        Returns (rc of the first failing step or 0, comparable bytes, stderr tail, instructions or None)."""
        top = self.scratch("run." + tag, ".dir")
        top = os.path.dirname(top)
        shutil.rmtree(top, ignore_errors=True)
        self.run_dir(top)
        ind = self.gen_inputs()
        env = L.clean_env()
        env["ASAN_OPTIONS"] = "detect_leaks=0:abort_on_error=0"
        env["UBSAN_OPTIONS"] = "print_stacktrace=0"
        keep, rc_all, instr, errtail = b"", 0, 0, ""
        sub = lambda a: subst(self, a, ind, top)
        for k, st in enumerate(self.steps(inp)):
            args = [sub(a) for a in st.get("args", [])]
            stdin = open(sub(st["stdin"]), "rb").read() if st.get("stdin") else None
            cmd = ([icount_bin()] if count else []) + [exe] + args
            rc, out, err = L.run(cmd, inp.get("timeout", 900), cwd=top, env=env, stdin=stdin)
            if count:
                lines = err.rstrip(b"\n").split(b"\n")
                try:
                    instr += int(lines[-1])
                except ValueError:
                    instr = None
                    count = False
                err = b"\n".join(lines[:-1]) + (b"\n" if len(lines) > 1 else b"")     # the program's own stderr, as without the counter
            if st.get("stdout"):
                open(os.path.join(top, st["stdout"]), "wb").write(out)
                out = b"<%d bytes, sha256 %s>" % (len(out), hashlib.sha256(out).hexdigest().encode())
            # messages that name a file must not depend on where this run happens to be
            out, err = [x.replace(top.encode(), b"@run").replace(ind.encode(), b"@in").replace(exe.encode(), b"@exe") for x in (out, err)]
            errk = err
            if self.ignore:
                errk = b"\n".join(l for l in err.split(b"\n") if not self.ignore.search(l))
                out = b"\n".join(l for l in out.split(b"\n") if not self.ignore.search(l))
            keep += b"--step %d rc=%d--\n" % (k, rc) + out + b"\n--stderr--\n" + errk
            errtail = err[-600:].decode(errors="replace")
            if rc != 0 and not rc_all:
                rc_all = rc
        for f in sorted(os.listdir(top)):
            p = os.path.join(top, f)
            if os.path.isfile(p):
                data = open(p, "rb").read()
                keep += b"\n--file %s: %d bytes, sha256 %s--" % (f.encode(), len(data), hashlib.sha256(data).hexdigest().encode())
        shutil.rmtree(top, ignore_errors=True)
        return rc_all, keep, errtail, (instr if count or instr else None)


def subst(p, a, ind, top):
    """@inputs (stored input files), @in (generated ones), @run (the run directory), @repo."""
    return a.replace("@inputs", os.path.join(p.res, "inputs")).replace("@in", ind).replace("@run", top).replace("@repo", L.ROOT)


def load_programs(path, names):
    base = os.path.dirname(os.path.abspath(path))
    ps = [Prog(d, base) for d in json.load(open(path))]
    if names:
        ps = [p for p in ps if p.name in names]
    return ps


_tools = {}


def tool(name, src):
    if name not in _tools:
        exe = os.path.join(L.TMP, name)
        if not os.path.exists(exe) or os.path.getmtime(exe) < os.path.getmtime(src):
            rc, _, err = L.run([L.GCC, "-O2", "-w", src, "-o", exe], env=L.clean_env())
            if rc != 0:
                sys.exit("cannot build %s: %s" % (name, err.decode(errors="replace")[-300:]))
        _tools[name] = exe
    return _tools[name]


def icount_bin():
    return tool("icount", os.path.join(L.ROOT, "tests", "hip", "icount.c"))


# ----------------------------------------------------------------------------- baseline
class Baseline:
    """The original program: objects, outputs per input, instruction counts. Outputs and counts are
    cached in the scratch directory and redone when the gpucc binary changes."""
    def __init__(self, p, kinds=("gcc", "gpucc", "san", "gcc3")):
        self.p, self.out, self.dropped, self.count, self.count3, self.nosan = p, {}, {}, {}, {}, {}
        cache = p.scratch("baseline.json")
        stamp = "%s %s" % (os.path.getmtime(L.GPUCC) if os.path.exists(L.GPUCC) else 0,
                           hashlib.sha256(json.dumps({k: v for k, v in p.d.items() if k not in ("name", "targets", "scratch", "base")}, sort_keys=True).encode()).hexdigest()[:16])
        for kind in kinds:
            e = p.build_all(kind)
            if e:
                raise RuntimeError("%s: the original does not build (%s):\n%s" % (p.name, kind, e[:1500]))
            e = p.link(kind, self.exe(kind))
            if e:
                raise RuntimeError("%s: the original does not link (%s): %s" % (p.name, kind, e[:1500]))
        if not set(kinds) >= {"gcc", "gpucc", "san", "gcc3"}:
            return              # a partial baseline (profiling): objects and executables only
        if os.path.exists(cache):
            c = json.load(open(cache))
            if c.get("stamp") == stamp:
                self.out = {tuple(k.split("|")): (v[0], bytes.fromhex(v[1])) for k, v in c["out"].items()}
                self.dropped, self.count, self.count3, self.nosan = c["dropped"], c["count"], c["count3"], c.get("nosan", {})
                return
        for inp in p.inputs:
            nm = inp["name"]
            for kind in ["gcc", "gpucc"] + (["san"] if inp.get("sanitize", True) else []):
                rc, out, err, _ = p.run_input(self.exe(kind), inp, "orig." + nm + "." + kind)
                if rc == 127:
                    raise RuntimeError("%s: cannot run the %s build of the original: %s" % (p.name, kind, err[-300:]))
                if kind == "san" and rc not in (124,) and rc >= 0 and L.san_report(out.decode("latin-1")):
                    # the program itself has undefined behaviour on this input: compare without the sanitizer
                    self.nosan[nm] = " ".join(err.strip().split("\n")[0].split()[-8:])[:120]; continue
                if rc == 124 or rc < 0:
                    self.dropped[nm] = "original fails on this input (%s, rc=%d): %s" % (kind, rc, err[-200:]); break
                self.out[(nm, kind)] = (rc, out)
            if nm not in self.dropped and self.out[(nm, "gcc")] != self.out[(nm, "gpucc")]:
                self.dropped[nm] = "gpucc and gcc -O1 disagree on the ORIGINAL program for this input"
        json.dump(dict(stamp=stamp, out={"|".join(k): [v[0], v[1].hex()] for k, v in self.out.items()}, dropped=self.dropped,
                       count=self.count, count3=self.count3, nosan=self.nosan), open(cache, "w"))

    def exe(self, kind):
        return self.p.scratch("orig." + kind)


# ----------------------------------------------------------------------------- profile
def sym_table(exe):
    rc, out, _ = L.run(["nm", "-n", "--defined-only", exe], env=L.clean_env())
    syms = []
    for l in out.decode(errors="replace").splitlines():
        w = l.split()
        if len(w) == 3 and w[1] in "tT":
            syms.append((int(w[0], 16), w[2]))
    return syms


def map_objects(mapfile):
    """[(start, end, object path)] of the .text input sections named in a linker map."""
    out = []
    cur = None
    for l in open(mapfile, errors="replace"):
        m = re.match(r"\s*\.text\S*\s+0x([0-9a-f]+)\s+0x([0-9a-f]+)\s+(\S+\.o)\s*$", l)
        if not m:
            m2 = re.match(r"\s+0x([0-9a-f]+)\s+0x([0-9a-f]+)\s+(\S+\.o)\s*$", l)
            if m2 and cur:
                m = m2
        cur = l.strip().startswith(".text") if l.strip() else False
        if m and int(m.group(2), 16):
            out.append((int(m.group(1), 16), int(m.group(1), 16) + int(m.group(2), 16), m.group(3)))
    return sorted(out)


def disasm(exe, lo, hi):
    """[(address, text)] of the instructions in [lo, hi)."""
    rc, out, _ = L.run(["objdump", "-d", "--no-show-raw-insn", "--start-address=0x%x" % lo, "--stop-address=0x%x" % hi, exe], env=L.clean_env())
    ins = []
    for l in out.decode(errors="replace").splitlines():
        m = re.match(r"\s*([0-9a-f]+):\s+(.+)$", l)
        if m:
            ins.append((int(m.group(1), 16), " ".join(m.group(2).split())))
    return ins


def ev_bin():
    return tool("ev", os.path.join(L.HERE, "ev.c"))


def pad_obj(k):
    o = os.path.join(L.TMP, "pad%d.o" % k)
    if not os.path.exists(o):
        src = o[:-2] + ".s"
        open(src, "w").write('.text\n.p2align 6\n.globl llmrw_pad\nllmrw_pad:\n' + ('.skip %d, 0x90\n' % (64 * k) if k else '') + '.section .note.GNU-stack,""\n')
        L.run([L.GCC, "-c", src, "-o", o], env=L.clean_env())
    return o


def run_ev(p, exe, head, tag, slot=True):
    """The benchmark input once under `ev` (head: its arguments per step k), pinned, in the timing slot.
    Returns the last stderr line of every step."""
    inp = next(i for i in p.inputs if i.get("bench"))
    ind = p.gen_inputs()
    top = os.path.dirname(p.scratch("run." + tag, ".dir"))
    shutil.rmtree(top, ignore_errors=True)
    p.run_dir(top)
    out_ = []
    timeit = os.environ.get("LLMRW_TIMEIT", "")
    for k, st in enumerate(p.steps(inp)):
        stdin = open(subst(p, st["stdin"], ind, top), "rb").read() if st.get("stdin") else None
        cmd = (timeit.split() if timeit and slot else []) + ["taskset", "-c", os.environ.get("BENCH_CPU", "5"), ev_bin()] + head(k) + [exe] + [subst(p, x, ind, top) for x in st.get("args", [])]
        rc, out, err = L.run(cmd, 900, cwd=top, env=L.clean_env(), stdin=stdin)
        if st.get("stdout"):
            open(os.path.join(top, st["stdout"]), "wb").write(out)
        out_.append(err.rstrip(b"\n").split(b"\n")[-1])
    shutil.rmtree(top, ignore_errors=True)
    return out_


def measure(p, exes, runs=3, tag="ev"):
    """{label: [exe, ...one per link address]} -> {label: dict(cycles, instr, misses)}. The labels take turns. Each run of
    `newX` is compared with the run of `oldX` next to it (same link address), and cycles of `newX` are those of `oldX` times
    the median of these ratios: other jobs on the machine move single runs by far more than a rewrite does. Two copies of
    one program still differ by up to 3% this way (docs/llm-rewrite-branchy.md), hence MIN_GAIN."""
    v = collections.defaultdict(list)
    for r in range(runs):
        for j in range(len(next(iter(exes.values())))):
            for l in (list(exes) if r % 2 == 0 else list(exes)[::-1]):
                x = [list(map(int, x.split())) for x in run_ev(p, exes[l][j], lambda k: ["cnt"], tag)]
                v[l].append([sum(c) for c in zip(*x)])
    med = lambda q: sorted(q)[len(q) // 2]
    res = {l: dict(zip(("cycles", "instr", "misses"), (med([x[i] for x in v[l]]) for i in range(3)))) for l in exes}
    for l in exes:
        if l.startswith("new"):
            o = "old" + l[3:]
            q = sorted(a[0] / b[0] for a, b in zip(v[l], v[o]))
            res[l]["cycles"] = int(res[o]["cycles"] * med(q))
            res[l]["ratios"] = [round(q[len(q) // 4], 4), round(q[-1 - len(q) // 4], 4)]
    return res


def pad_links(p, kind, stem, override=None):
    es = []
    for k in PADS:
        e = "%s.p%d" % (stem, k)
        er = p.link(kind, e, override=override, extra=["-no-pie"], first=[pad_obj(k)])
        if er:
            raise RuntimeError(er)
        es.append(e)
    return es


def profile_exe(p, kind, exe_tag):
    """Link `kind` objects without PIE, sample the benchmark input by cycles and by mispredicted branches.
    Returns dict(cnt, total, mtotal, fns={(name, file): dict(samples, misses, lo, hi)}, exe, samples, msamples)."""
    exe = p.scratch("prof." + exe_tag)
    mapf = exe + ".map"
    e = p.link(kind, exe, extra=["-no-pie", "-Wl,-Map=" + mapf])
    if e:
        raise RuntimeError(e)
    c = [sum(int(x.split()[i]) for x in run_ev(p, exe, lambda k: ["cnt"], "prof")) for i in range(3)]
    got = {}
    for what, n in (("cycles", c[0]), ("misses", c[2])):
        period = max(97, n // 16000) | 1
        sf = lambda k: os.path.join(L.TMP, "samp.%s.%d" % (p.name, k))
        run_ev(p, exe, lambda k: [what, str(period), sf(k)], "prof", slot=False)
        got[what] = []
        for k in range(len(p.steps(next(i for i in p.inputs if i.get("bench"))))):
            got[what] += [int(l, 16) for l in open(sf(k)) if l.strip()]
            os.unlink(sf(k))
    syms = sym_table(exe)
    addrs = [a for a, _ in syms]
    objs = map_objects(mapf)
    ostart = [o[0] for o in objs]
    obj_src = {p.obj(kind, i): p.rel(i) for i in range(len(p.tus))}
    fns = {}
    text_end = max(o[1] for o in objs) if objs else 0
    for what, key_ in (("cycles", "samples"), ("misses", "misses")):
        for a in got[what]:
            i = bisect.bisect_right(addrs, a) - 1
            if i < 0 or a >= text_end + 4096:
                key = ("[outside the program: libc, kernel entry]", "")
                lo = hi = 0
            else:
                lo, hi = addrs[i], addrs[i + 1] if i + 1 < len(addrs) else addrs[i] + 1
                j = bisect.bisect_right(ostart, a) - 1
                src = obj_src.get(objs[j][2], os.path.basename(objs[j][2])) if j >= 0 and a < objs[j][1] else ""
                key = (syms[i][1], src)
            f = fns.setdefault(key, dict(samples=0, misses=0, lo=lo, hi=hi))
            f[key_] += 1
    return dict(cnt=c, total=max(1, len(got["cycles"])), mtotal=max(1, len(got["misses"])), fns=fns, exe=exe,
                samples=got["cycles"], msamples=got["misses"])


JCC = re.compile(r"j(?!mp)\w+\s+([0-9a-f]+)")
JMP = re.compile(r"jmp\w*\s+([0-9a-f]+)")


def blame(ins, msamples):
    """Counter {address of a branch: samples}. The interrupt of a mispredicted branch arrives behind it, in the block
    that was really next: the branch is the one that leads to this block (in front of it, or a jump to its start)."""
    ad = [a for a, _ in ins]
    ix = {a: i for i, a in enumerate(ad)}
    to = collections.defaultdict(list)
    lead = {0}
    for i, (a, t) in enumerate(ins):
        m, j = JCC.match(t), JMP.match(t)
        if (m or j) and int((m or j).group(1), 16) in ix:
            k = ix[int((m or j).group(1), 16)]
            to[k].append((i, bool(m))); lead.add(k)
        if t.startswith(("j", "call", "ret", "notrack")):
            lead.add(i + 1)
    lead = sorted(lead)

    def into(b, depth=0):
        r = [i for i, c in to[b] if c]
        if b > 0:
            t = ins[b - 1][1]
            if JCC.match(t):
                r.append(b - 1)
            elif depth < 2 and not t.startswith(("jmp", "ret", "notrack", "call")):
                r += into(lead[max(0, bisect.bisect_left(lead, b) - 1)], depth + 1)
        if not r and depth < 2:
            for i, c in to[b]:
                if not c:
                    r += into(lead[bisect.bisect_right(lead, i) - 1], depth + 1)
        return r
    n = collections.Counter(bisect.bisect_right(ad, a) - 1 for a in msamples)
    out = collections.Counter()
    memo = {}
    for i, k in n.items():
        if i < 0:
            continue
        b = lead[bisect.bisect_right(lead, i) - 1]
        if b not in memo:
            memo[b] = sorted(set(into(b)))
        for x in memo[b]:
            out[ad[x]] += k / len(memo[b])
    return out


def line_marks(p, tg, first, last):
    """{line of the file: [% of the program's time, % of its wrong guesses]} of a function's lines, from the `mark` build.
    A sample inside an inlined helper also counts for the line that calls the helper."""
    if not hasattr(p, "mark"):
        e = p.build_all("mark")
        if e:
            raise RuntimeError(e)
        p.mark = profile_exe(p, "mark", "mark")
        pm = p.mark
        cyc, mis = collections.Counter(pm["samples"]), collections.Counter()
        for (n, s), f in pm["fns"].items():
            if f["hi"] and f["misses"]:
                mis.update(blame(disasm(pm["exe"], f["lo"], f["hi"]), [a for a in pm["msamples"] if f["lo"] <= a < f["hi"]]))
        adr = sorted(set(cyc) | set(mis))
        rc, out, _ = L.run(["addr2line", "-a", "-i", "-e", pm["exe"]], 600, env=L.clean_env(), stdin="".join("%x\n" % a for a in adr).encode())
        fr, cur = {}, None
        for l in out.decode(errors="replace").splitlines():
            if re.match(r"0x[0-9a-f]+$", l):
                cur = fr.setdefault(int(l, 16), []); continue
            m = re.match(r"(.*):(\d+)", l)
            if m and cur is not None:
                cur.append((os.path.basename(m.group(1)), int(m.group(2))))
        p.mark_rows = [(fr.get(a, []), cyc.get(a, 0), mis.get(a, 0)) for a in adr]
    out = {}
    base = os.path.basename(tg["file"])
    for frames, c, m in p.mark_rows:
        for f, l in frames:
            if f == base and first <= l <= last:
                v = out.setdefault(l, [0.0, 0.0])
                v[0] += 100.0 * c / p.mark["total"]; v[1] += 100.0 * m / p.mark["mtotal"]
                break
    return out


def cmd_bhot(a):
    for p in load_programs(a.units, a.names):
        Baseline(p, kinds=("gpucc", "gcc3"))
        pg = profile_exe(p, "gpucc", "gpucc")
        p3 = profile_exe(p, "gcc3", "gcc3")
        rows = sorted(pg["fns"].items(), key=lambda kv: -kv[1]["samples"])
        g3 = {k[0]: v for k, v in p3["fns"].items()}
        out, cum = [], 0.0
        mc = lambda q, n, w="samples", t="total", i=0: q["cnt"][i] * n[w] / q[t] / 1e6
        for (name, src), f in rows[:a.top]:
            sh = 100.0 * f["samples"] / pg["total"]
            cum += sh
            ins = disasm(pg["exe"], f["lo"], f["hi"]) if f["hi"] else []
            g = g3.get(name)
            out.append(dict(fn=name, file=src, share=round(sh, 2), cum=round(cum, 1), instr=len(ins),
                            stack=sum(1 for _, t in ins if "(%rsp)" in t or "(%rbp)" in t), calls=sum(1 for _, t in ins if t.startswith("call")),
                            mcyc=round(mc(pg, f), 1), mmiss=round(mc(pg, f, "misses", "mtotal", 2), 2),
                            gcc3_mcyc=round(mc(p3, g), 1) if g else None, gcc3_mmiss=round(mc(p3, g, "misses", "mtotal", 2), 2) if g else None))
        json.dump(dict(program=p.name, gpucc=pg["cnt"], gcc3=p3["cnt"], top=out), open(p.path("profile.json"), "w"), indent=1)
        say("## %s: Mcycles %.0f against gcc -O3 %.0f (%.2fx), instructions %.2fx, wrong guesses %.1fM against %.1fM" % (
            p.name, pg["cnt"][0] / 1e6, p3["cnt"][0] / 1e6, pg["cnt"][0] / p3["cnt"][0], pg["cnt"][1] / p3["cnt"][1], pg["cnt"][2] / 1e6, p3["cnt"][2] / 1e6))
        say("| function | file | share % | cum % | Mcycles | gcc -O3 | wrong guesses M | gcc -O3 | instructions | stack operands | calls |")
        say("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in out:
            say("| `%s` | %s | %.1f | %.0f | %.0f | %s | %.2f | %s | %d | %d | %d |" % (r["fn"], r["file"], r["share"], r["cum"], r["mcyc"],
                "inlined" if r["gcc3_mcyc"] is None else "%.0f" % r["gcc3_mcyc"], r["mmiss"], "" if r["gcc3_mmiss"] is None else "%.2f" % r["gcc3_mmiss"], r["instr"], r["stack"], r["calls"]))


# ----------------------------------------------------------------------------- prompts
def pp_text(p, i, src=None):
    tu = p.tus[i]
    inc = ["-I", os.path.dirname(tu["src"])] if src else []
    rc, out, err = L.run([L.GCC, "-E", "-w"] + p.gcc_flags + inc + tu["flags"] + as_gpucc(p) + [src or tu["src"]], cwd=tu["cwd"], env=L.clean_env())
    if rc != 0:
        raise RuntimeError("preprocessing failed: " + err.decode(errors="replace")[-500:])
    return out.decode("latin-1")


def as_gpucc(p):
    """Flags that make gcc -E see the source the way gpucc does: gpucc does not define __GNUC__
    unless the program's own gpucc flags do (Lua then takes its switch, not its computed gotos)."""
    return p.gpucc_flags + ([] if any("__GNUC__" in f for f in p.gpucc_flags) else ["-U__GNUC__"])


def macro_defs(p, i):
    """{name: `#define ...` line} of every macro defined while preprocessing translation unit i (not the predefined ones)."""
    tu = p.tus[i]
    rc, out, _ = L.run([L.GCC, "-E", "-dD", "-w"] + p.gcc_flags + tu["flags"] + as_gpucc(p) + [tu["src"]], cwd=tu["cwd"], env=L.clean_env())
    defs, infile = {}, False
    for l in out.decode("latin-1").split("\n"):
        m = re.match(r'#\s*\d+\s+"([^"]*)"', l)
        if m:
            infile = not m.group(1).startswith("<") and not m.group(1).startswith("/usr/")
            continue
        if infile and l.startswith("#define "):
            m = re.match(r"#define\s+(\w+)", l)
            if m:
                defs[m.group(1)] = l
    return defs


def top_level_decls(pp):
    """{name: text} of struct/union/enum definitions and typedefs at file scope of preprocessed text."""
    b = CT.blank(pp)
    out = {}
    depth, start = 0, 0
    i, n = 0, len(b)
    while i < n:
        c = b[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                # a function body ends a declaration without `;`
                j = i + 1
                while j < n and b[j].isspace():
                    j += 1
                if j < n and b[j] not in ";,=[" and not (b[j].isalnum() or b[j] in "_*("):
                    start = i + 1
                elif j < n and (b[j].isalnum() or b[j] in "_*(") and not re.match(r"\s*(typedef|struct|union|enum)\b", b[start:i]):
                    start = i + 1
        elif c == ";" and depth == 0:
            t = pp[start:i + 1].strip()
            tb = b[start:i + 1]
            m = re.match(r"\s*typedef\b", tb)
            if m:
                ids = re.findall(r"[A-Za-z_]\w*", re.sub(r"\{.*\}", " ", tb, flags=re.S))
                # the declared name: the last identifier, or the one inside `(*name)` for function pointers
                fp = re.search(r"\(\s*\*\s*([A-Za-z_]\w*)\s*\)\s*\(", tb)
                name = fp.group(1) if fp else (ids[-1] if ids else "")
                if name:
                    out[name] = t
                m3 = re.match(r"\s*typedef\s+(struct|union|enum)\s+([A-Za-z_]\w*)\s*\{", tb)
                if m3:
                    out[m3.group(1) + " " + m3.group(2)] = t
            else:
                m2 = re.match(r"\s*(struct|union|enum)\s+([A-Za-z_]\w*)\s*\{", tb)
                if m2:
                    out[m2.group(1) + " " + m2.group(2)] = t
            start = i + 1
        i += 1
    return out


def context_for(p, i, fn_text, pp, max_helper_lines=40, budget=36000, hot=()):
    """Helpers (small functions the target calls), types and macros the target uses: text for the prompt."""
    b = CT.blank(pp)
    fns = {}
    for f in CT.functions(b):
        fns.setdefault(f.name, pp[f.start:f.end])
    decls = top_level_decls(pp)
    defs = macro_defs(p, i)
    ids = lambda t: set(re.findall(r"[A-Za-z_]\w*", CT.blank(t)))
    plain = fn_text
    want = ids(plain)
    # the preprocessed form shows what macros hide
    own = None
    for f in CT.functions(b):
        own = f if pp[f.start:f.lb].find(sig_fn_name(plain)) >= 0 and f.name == sig_fn_name(plain) else own
    ppf = pp[own.start:own.end] if own else ""
    want |= ids(ppf)
    helpers, seen = [], {sig_fn_name(plain)}
    frontier = [n for n in sorted(want) if n in fns and n not in seen]
    for depth in range(4):
        nxt = []
        for n in frontier:
            if n in seen:
                continue
            seen.add(n)
            t = fns[n]
            if t.count("\n") <= (220 if n in hot else max_helper_lines):      # a hot callee is shown in full
                helpers.append(clean_pp(t))
                nxt += [x for x in sorted(ids(t)) if x in fns and x not in seen]
            else:
                helpers.append("/* %s: %d lines, not shown */ %s;" % (n, t.count("\n") + 1, " ".join(t[:t.find("{")].split())))
        frontier = nxt
    tnames = set()
    alltext = ppf + "\n" + "\n".join(helpers)
    for n in sorted(ids(alltext)):
        if n in decls:
            tnames.add(n)
    for m in re.finditer(r"\b(struct|union|enum)\s+([A-Za-z_]\w*)", CT.blank(alltext)):
        if m.group(0).replace("\n", " ") in decls:
            tnames.add(" ".join(m.group(0).split()))
    # one level of nesting: types used by the types
    for n in sorted(tnames):
        for x in sorted(ids(decls[n])):
            if x in decls and len(decls[x]) < 3000:
                tnames.add(x)
    types = []
    seen_t = set()
    for n in sorted(tnames, key=lambda n: pp.find(decls[n])):
        t = clean_pp(decls[n])
        if t in seen_t or len(t) > 6000:
            continue
        seen_t.add(t)
        types.append(t)
    macros = [defs[n] for n in sorted(ids(plain)) if n in defs and len(defs[n]) < 600]
    out, used = [], 0
    for title, items in (("Macros it uses", macros), ("Types", types), ("Helpers it calls (preprocessed)", helpers)):
        keep = []
        for t in items:
            if used + len(t) > budget:
                keep.append("/* ... more left out (prompt size) ... */")
                break
            keep.append(t); used += len(t)
        if keep:
            out += ["### " + title, "", "```c", "\n".join(keep), "```", ""]
    return "\n".join(out), ppf


def clean_pp(t):
    return "\n".join(l for l in t.split("\n") if l.strip() and not l.lstrip().startswith("#"))


def sig_fn_name(text):
    b = CT.blank(text)
    fs = CT.functions(b)
    return fs[-1].name if fs else ""


def plain_function(p, i, name):
    text, b, scan = file_scan(p.tus[i]["src"])
    return text, CT.find_function(text, b, name, scan)


_scans = {}


def file_scan(path):
    """(text, blanked text, functions) of a source file, kept for the run (sqlite3.c is 9 MB)."""
    st = os.path.getmtime(path)
    if path not in _scans or _scans[path][0] != st:
        text = open(path, errors="replace").read()
        b = CT.blank_else(text, CT.blank(text))     # braces of #else branches are not counted twice
        _scans[path] = (st, text, b, CT.functions(b))
    return _scans[path][1:]


def hot_windows(pg, lo, hi, width=30, n=3):
    """The hottest windows of `width` instructions in [lo, hi): time and wrong guesses per instruction, in % of the function's."""
    ins = disasm(pg["exe"], lo, hi)
    if not ins:
        return ""
    ad = [a for a, _ in ins]
    w = [0] * len(ins)
    for a in pg["samples"]:
        if lo <= a < hi:
            w[bisect.bisect_right(ad, a) - 1] += 1
    mis = blame(ins, [a for a in pg["msamples"] if lo <= a < hi])
    tot, mt = max(1, sum(w)), max(1, sum(mis.values()))
    v = [w[j] / tot + mis.get(ad[j], 0) / mt for j in range(len(ins))]
    out, taken = [], []
    for _ in range(n):
        best = max(((sum(v[x:x + width]), x) for x in range(0, max(1, len(ins) - width + 1)) if not any(abs(x - t) < width for t in taken)), default=(0, 0))
        if best[0] < 0.08:
            break
        x = best[1]; taken.append(x)
        out.append("\n".join("%5s %6s  %x: %s" % ("%.1f" % (100.0 * w[j] / tot) if w[j] * 200 > tot else "",
                                                  "%.0f!" % (100.0 * mis[ad[j]] / mt) if mis.get(ad[j], 0) * 100 > mt else "", ad[j] - lo, short_jump(ins[j][1], lo))
                             for j in range(x, min(len(ins), x + width))))
    return "\n...\n".join(out)


def short_jump(t, lo):
    return re.sub(r"^(j\w+)\s+([0-9a-f]+) <.*", lambda m: "%s %x" % (m.group(1), int(m.group(2), 16) - lo), t)


def scrub(t):
    """No machine-specific paths in what is written next to the prompts and replies."""
    return t.replace(L.TMP, "<tmp>").replace(L.BENCH, "<benchmarks>").replace(L.ROOT, "<repo>").replace(os.path.expanduser("~"), "~")


def catalogue():
    return open(os.path.join(L.HERE, "catalogue-branchy.md")).read()


def prompt_text(p, tg, plain, ctx, ppf, prof_txt, retry=None):
    t = [catalogue(), "", "## The function", "",
         "Program `%s`, file `%s`, function `%s`. As written, with marks `/*@ ... @*/` at the lines that cost most (the marks are not "
         "part of the file: leave them out of your answer):" % (p.name, tg["file"], tg["fn"]), "", "```c", plain.strip("\n"), "```", ""]
    if ctx:
        t += ["## Context", "", ctx]
    t += ["## What was measured", "", prof_txt, ""]
    if retry:
        t += ["## Your previous answer", "", retry.strip(), "",
              "Answer again in the same format, with something different. If nothing correct would be faster, answer `verdict: none`.", ""]
    return "\n".join(t)


def prompt_parts(p, tg, pg=None, prof=None):
    i = p.tu_index(tg["file"])
    text, pf = plain_function(p, i, tg["fn"])
    if pf is None:
        return None
    plain = text[pf.start:pf.end]
    first = text.count("\n", 0, pf.start) + 1
    marks = line_marks(p, tg, first, first + plain.count("\n")) if pg else {}
    ls = plain.split("\n")
    for k, l in enumerate(ls):
        c, m = marks.get(first + k, (0, 0))
        w = (["%.1f%% of the time" % c] if c >= 0.8 else []) + (["%.0f%% of all wrong branch guesses" % m] if m >= 1.5 else [])
        if w and not l.rstrip().endswith("\\"):
            ls[k] = l + "   /*@ " + "; ".join(w) + " @*/"
    hot = set(t["fn"] for t in p.targets) | set(r["fn"] for r in (prof or {}).get("top", []) if r["share"] >= 1.0)
    ctx, ppf = context_for(p, i, plain, pp_text(p, i), hot=hot)
    lines = []
    rec = next((r for r in (prof or {}).get("top", []) if r["fn"] == tg["fn"]), None)
    if rec:
        cy = 13 * rec["mmiss"]
        lines.append("The program takes %.0f million cycles built by this compiler, %.0f million built by gcc -O3. The function itself holds %.0f million (%.1f%%)%s. "
                     "In it %.2f million branches are guessed wrong%s; at 13 cycles each that is about %.0f million cycles. "
                     "Its machine code has %d instructions, %d of them with an operand in the stack frame, and %d calls." % (
                         prof["gpucc"][0] / 1e6, prof["gcc3"][0] / 1e6, rec["mcyc"], rec["share"],
                         "" if rec["gcc3_mcyc"] is None else "; in the gcc -O3 build %.0f million" % rec["gcc3_mcyc"], rec["mmiss"],
                         "" if rec["gcc3_mmiss"] is None else " (gcc -O3: %.2f million)" % rec["gcc3_mmiss"], cy, rec["instr"], rec["stack"], rec["calls"]))
        lines.append("A correct rewrite is accepted when the whole program takes at least %.0f million cycles (%.0f%%) less." % (MIN_GAIN * prof["gpucc"][0] / 1e6, 100 * MIN_GAIN))
    if pg:
        f = next((v for (n, s), v in pg["fns"].items() if n == tg["fn"]), None)
        if f and f["hi"]:
            callees = collections.Counter()
            for _, tx in disasm(pg["exe"], f["lo"], f["hi"]):
                m = re.match(r"call\s+[0-9a-f]+ <([^>+]+)", tx)
                if m:
                    callees[m.group(1)] += 1
            if callees:
                sh = {n: v["samples"] for (n, s), v in pg["fns"].items()}
                lines.append("Calls left in it: " + ", ".join("`%s` x%d (%.1f%% of the program)" % (n, k, 100.0 * sh.get(n, 0) / pg["total"]) for n, k in callees.most_common(10)) + ".")
            hw = hot_windows(pg, f["lo"], f["hi"])
            if hw:
                lines += ["", "Hottest machine code (AT&T syntax). First column: % of the function's time at this instruction (it piles up just behind the slow one). "
                          "Second column, with `!`: % of the function's wrong guesses that this branch makes.", "", "```", hw, "```"]
    return "\n".join(ls), ctx, ppf, "\n".join(lines)


def cmd_bprompts(a):
    for p in load_programs(a.units, a.names):
        prof = json.load(open(p.path("profile.json"))) if os.path.exists(p.path("profile.json")) else None
        pg = None
        if not a.no_profile:
            Baseline(p, kinds=("gpucc",))
            pg = profile_exe(p, "gpucc", "gpucc")
        os.makedirs(p.path("prompts"), exist_ok=True)
        n = 0
        sk = p.path("not-prompted.json")
        skipped = json.load(open(sk)) if os.path.exists(sk) else {}
        for tg in p.targets:
            if a.only and tg["fn"] not in a.only.split(","):
                continue
            parts = prompt_parts(p, tg, pg, prof)
            if parts is None:
                say("%s: %s not found in %s as written (macro-generated?)" % (p.name, tg["fn"], tg["file"]))
                skipped[tg["fn"]] = "no definition in the file as written (generated by a macro)"; continue
            if parts[0].count("\n") + 1 > MAX_PROMPT_LINES:
                say("%s: %s is %d lines: too large for a prompt" % (p.name, tg["fn"], parts[0].count("\n") + 1))
                skipped[tg["fn"]] = "%d lines as written: too large for one prompt (limit %d)" % (parts[0].count("\n") + 1, MAX_PROMPT_LINES); continue
            txt = prompt_text(p, tg, *parts)
            txt = scrub(txt)
            open(p.path("prompts", tg["fn"] + ".txt"), "w").write(txt)
            json.dump(dict(plain=parts[0], ctx=parts[1], ppf=parts[2], prof=parts[3]), open(p.scratch("pp", tg["fn"] + ".json"), "w"))
            n += 1
            say("%s: %s (%d bytes)" % (p.name, tg["fn"], len(txt)))
        json.dump(skipped, open(sk, "w"), indent=1)
        say("%s: %d prompt(s)" % (p.name, n))


def cmd_bask(a):
    for p in load_programs(a.units, a.names):
        L.ask_dir(p.path("prompts"), p.path("replies"), p.name, a, os.path.join(L.HERE, "system-branchy.txt"))


# ----------------------------------------------------------------------------- applying a reply to a file
UNMARK = re.compile(r"[ \t]*/\*@.*?@\*/")


def apply_patch(fn_text, hunks, name):
    """Apply search/replace hunks to a function's text. Each `old` must occur exactly once."""
    t = fn_text
    hunks = [tuple(UNMARK.sub("", x) for x in h) for h in hunks]
    for old, new in hunks:
        k = t.count(old)
        if k != 1:
            # tolerate differences in leading white space per line
            pat = r"[ \t]*" + r"\n[ \t]*".join(re.escape(l.strip()) for l in old.strip("\n").split("\n"))
            ms = list(re.finditer(pat, t))
            if len(ms) != 1:
                raise ValueError("patch for `%s`: the old text of a hunk occurs %d times in the function (must be exactly once): %s" % (
                    name, len(ms) if ms else k, old.strip()[:120]))
            t = t[:ms[0].start()] + new.strip("\n") + t[ms[0].end():]
        else:
            t = t.replace(old, new)
    return t


def patched_file(p, i, r, name):
    """(text of the patched file, {function: (original text, new text)}, text of new helpers).
    `code:` replies give whole definitions; `patch:` replies give hunks per function."""
    text, b, scan = file_scan(p.tus[i]["src"])
    fns = {}
    touched = [name] + [x for x in r.also if x != name]
    for x in touched:
        f = CT.find_function(text, b, x, scan)
        if f is None:
            raise ValueError("function `%s` is not in the file as written (generated by a macro?)" % x)
        fns[x] = f
    names_in_file = set(f.name for f in scan)
    new, helpers = {}, ""
    if r.patch:
        for fn_name, hunks in r.patch.items():
            if fn_name == "new":
                helpers = "\n".join(h[1] for h in hunks).strip("\n") + "\n"
                continue
            if fn_name not in touched:
                raise ValueError("patch block `@@ %s` names a function that is neither `function:` nor in `also:`" % fn_name)
            f = fns[fn_name]
            new[fn_name] = apply_patch(text[f.start:f.end], hunks, fn_name)
        if name not in new:
            raise ValueError("the patch does not change `%s`" % name)
    else:
        code = r.code.strip("\n") + "\n"
        cb = CT.blank(code)
        cf = CT.functions(cb)
        if not cf or cf[-1].name != name:
            raise ValueError("the code must end with the definition of `%s`" % name)
        if r.guards:
            if r.also:
                raise ValueError("a function-level `guard:` cannot be combined with `also:`")
            f = fns[name]
            newt, _ = L.replacement(name, text[f.start:f.end], r, None)
            new[name] = newt
        else:
            pos = 0
            for f in cf:
                pre, body = code[pos:f.start], code[f.start:f.end]
                pos = f.end
                if f.name in touched:
                    helpers += pre          # declarations and prototypes written before the definition
                    new[f.name] = body
                elif f.name in names_in_file:
                    raise ValueError("the code redefines `%s`, which exists in the file but is not listed in `also:`" % f.name)
                else:
                    helpers += pre + body + "\n"
            for x in touched:
                if x not in new:
                    raise ValueError("`%s` is listed in `also:` but the code does not define it" % x)
    first = min(touched, key=lambda x: fns[x].start)
    out = text
    for x in sorted(new, key=lambda x: -fns[x].start):
        f = fns[x]
        rep = new[x]
        if x == first and helpers.strip():
            rep = helpers.rstrip("\n") + "\n" + rep
        out = out[:f.start] + rep + out[f.end:]
    return out, {x: (text[fns[x].start:fns[x].end], new[x]) for x in new}, helpers, first


# ----------------------------------------------------------------------------- check
DRIVER_C = r'''
enum { LLMRW_CAP = 1 << 19 };
static unsigned char *llmrw_arena, *llmrw_snap;
static unsigned long llmrw_top;
/* memory for the driver: taken from one arena that is filled with random bytes before every run */
static void *llmrw_alloc(unsigned long n) {
    void *q = llmrw_arena + llmrw_top;
    llmrw_top += (n + 15) & ~15UL;
    if (llmrw_top > LLMRW_CAP) { __builtin_printf("FUZZ DRIVER: arena too small\n"); __builtin_exit(3); }
    return q;
}
static void llmrw_reset(int t) {
    llmrw_s = 0x9E3779B97F4A7C15ULL ^ ((unsigned long long)(t + 1) * 0x2545F4914F6CDD1DULL);
    llmrw_top = 0;
    for (unsigned long k = 0; k < LLMRW_CAP; k += 8) { unsigned long long v = llmrw_r(); __builtin_memcpy(llmrw_arena + k, &v, 8); }
}
'''


def driver_program(src_text, name, new_name, new_code, driver_path, trials=1000):
    """Like L.fuzz_program, for functions that need set-up: a hand-written driver (not the model's) builds the
    arguments from random bytes in an arena and calls FN once; it is compiled twice, FN bound to the original
    and to the rewrite, and the whole arena must be identical after the two runs (same seed, same addresses)."""
    drv = open(driver_path).read()
    return (re.sub(r"\bmain\b(?=\s*\()", "llmrw_unused_main", src_text) + "\n" + L.FUZZ_C + DRIVER_C + "\n" + new_code + "\n"
            + "#define FN %s\n#define LLMRW_DRIVER llmrw_drive_orig\n%s\n#undef FN\n#undef LLMRW_DRIVER\n" % (name, drv)
            + "#define FN %s\n#define LLMRW_DRIVER llmrw_drive_new\n%s\n#undef FN\n#undef LLMRW_DRIVER\n" % (new_name, drv)
            + "int main(void) { llmrw_arena = __builtin_malloc(LLMRW_CAP); llmrw_snap = __builtin_malloc(LLMRW_CAP);\n"
              "  for (int t = 0; t < %d; t++) { llmrw_reset(t); llmrw_drive_orig(); __builtin_memcpy(llmrw_snap, llmrw_arena, LLMRW_CAP);\n"
              "    llmrw_reset(t); llmrw_drive_new();\n"
              "    if (__builtin_memcmp(llmrw_snap, llmrw_arena, LLMRW_CAP)) { __builtin_printf(\"FUZZ MISMATCH trial %%d\\n\", t); return 1; } }\n"
              "  __builtin_printf(\"FUZZ OK %d\\n\"); return 0; }\n" % (trials, trials))


def fuzz_check(p, i, r, name, orig_text, new_fn_text, helpers, info, driver=None):
    """The function alone, original against rewrite, on random arguments (L.fuzz_program), linked against
    the rest of the program. Returns (ok, check, message)."""
    text = open(p.tus[i]["src"], errors="replace").read()
    ob = CT.blank(orig_text)
    of = CT.functions(ob)[-1]
    sig = orig_text[of.start:of.lb]
    void = re.search(r"\bvoid\s+%s\s*\($" % re.escape(name), sig[:sig.find("(", sig.find(name)) + 1].replace("\n", " ")) is not None
    newn = name + "__llmrw_new"
    try:
        if driver:
            prog = driver_program(text, name, newn, helpers + "\n" + L.rename_def(new_fn_text, name, newn), driver)
        else:
            prog = L.fuzz_program(text, name, newn, helpers + "\n" + L.rename_def(new_fn_text, name, newn), r.fuzz, void)
    except ValueError as e:
        return False, "fuzz-spec", "fuzz harness: %s" % e
    tu = p.tus[i]
    fc = p.scratch("fuzz", name + ".c")
    open(fc, "w").write(prog)
    n_orig = text.count("\n") + 1
    for kind, extra in (("san", L.SAN), ("gcc", [])):
        # the rest of the program as an archive: only the members the function needs get linked
        ar = p.scratch(kind, "rest.%04d.a" % i)
        others = [p.obj(kind, j) for j in range(len(p.tus)) if j != i]
        if others and (not os.path.exists(ar) or os.path.getmtime(ar) < max(os.path.getmtime(o) for o in others)):
            if os.path.exists(ar):
                os.unlink(ar)
            rsp = ar + ".rsp"
            open(rsp, "w").write("\n".join(others) + "\n")
            L.run(["ar", "rcs", ar, "@" + rsp], env=L.clean_env())
        exe = p.scratch("fuzz", name + "." + kind)
        cmd = [L.SAN_CC if extra else L.GCC, "-O1", "-w", "-ffp-contract=off"] + p.gcc_flags + extra + (["-fPIE", "-pie"] if extra else []) + ["-I", os.path.dirname(tu["src"])] + tu["flags"] \
            + [fc] + ([ar] if others else []) + ["-o", exe] + p.libs
        rc, _, err = L.run(cmd, 1800, cwd=tu["cwd"], env=L.clean_env())
        if rc != 0:
            return False, "fuzz-spec", "fuzz harness does not compile: " + err.decode(errors="replace")[-500:]
        env = L.clean_env(); env["ASAN_OPTIONS"] = "detect_leaks=0"
        rc, out, err = L.run([exe], 600, env=env)
        o, e = out.decode(errors="replace"), err.decode(errors="replace")
        if "FUZZ OK" in o:
            continue
        if "FUZZ MISMATCH" in o:
            return False, "fuzz", "fuzz of the function alone: %s (random arguments%s; a rewrite must behave like the original there too, or carry a guard)" % (
                o.strip()[-200:], " and state, including values the program itself never produces" if driver else ", pointers overlap in some trials")
        m = re.search(re.escape(os.path.basename(fc)) + r":(\d+)", e)
        if m and int(m.group(1)) <= n_orig:
            return False, "fuzz-spec", "the ORIGINAL function is undefined on the fuzz arguments (%s): choose sizes and value ranges the original defines" % " ".join(e.strip().split("\n")[0].split()[1:])[:200]
        return False, "fuzz-sanitizer", "fuzz (1000 random argument sets, sanitizers): %s" % e[-500:]
    info["fuzz"] = ("1000 runs of the unit's driver (random state): identical memory, sanitizers clean" if driver
                    else "1000 random argument sets incl. overlapping pointers: identical, sanitizers clean")
    return True, "", ""


def alias_lint(r, changed):
    """A narrow static check for one mistake no program run can show: a scalar-cache / hoist reply
    with no guard and no inline check that (1) copies fields of an object reached through a pointer
    into new locals and (2) stores through one of those new locals, i.e. through a pointer that was
    itself loaded from that object (`T *a = s->a; n = s->n; ... a[i] = x;`). The store may hit the
    object, so the other copies may be stale. Returns "" or the complaint. It does not see stores
    made inside helpers, nor whether a copy is still live at the store."""
    if not (set(r.kinds) & {"scalar-cache", "hoist"}) or r.guards or any(f["covered"] in ("guard", "inline-check") for f in r.facts):
        return ""
    for name, (orig, new) in changed.items():
        ob, nb = CT.blank(orig), CT.blank(new)
        cache = {}
        for m in re.finditer(r"\b([A-Za-z_]\w*)\s*=\s*(?:\([^()]*\)\s*)?([A-Za-z_]\w*)\s*->\s*[A-Za-z_]\w*\s*[;,]", nb):
            if not re.search(r"\b%s\b" % re.escape(m.group(1)), ob):
                cache[m.group(1)] = m.group(2)
        for m in re.finditer(r"(?:\b([A-Za-z_]\w*)\s*\[[^\]]*\]|\*\s*([A-Za-z_]\w*)(?:\s*\+\+)?|\b([A-Za-z_]\w*)\s*->\s*\w+)\s*(?:[-+*/|&^]|<<|>>)?=(?!=)", nb):
            x = m.group(1) or m.group(2) or m.group(3)
            others = [v for v, b in cache.items() if v != x and b == cache.get(x)]
            if x in cache and others:
                return ("`%s` is loaded from `%s->...` into a local and then stored through, while other fields of `%s` (%s) are held in locals: "
                        "the store may change them. State the no-overlap fact and cover it with a guard or an inline check" % (
                            x, cache[x], cache[x], ", ".join(sorted(others)[:4])))
    return ""


def check_reply(p, tg, r, base, info):
    """Returns (result, check, message): result is accepted | no-gain | rejected."""
    name = tg["fn"]
    for fact in r.facts:
        if fact["needed"] == "yes" and fact["covered"] not in ("guard", "inline-check"):
            return "rejected", "unguarded-fact", "fact needed for correctness is not covered by a guard or by a check in the code: " + fact["text"]
        if fact["covered"] == "guard" and not r.guards:
            return "rejected", "unguarded-fact", "fact says `covered: guard` but there is no `guard:` line: " + fact["text"]
    bad = [k for k in r.kinds if k not in KINDS]
    if bad or not r.kinds:
        return "rejected", "parse", "kinds must be one or more of: %s (got: %s)" % (", ".join(KINDS), ", ".join(r.kinds) or "nothing")
    i = p.tu_index(tg["file"])
    tu = p.tus[i]
    try:
        text, changed, helpers, first = patched_file(p, i, r, name)
    except ValueError as e:
        return "rejected", "parse", str(e)
    lint = alias_lint(r, changed) if os.environ.get("LLMRW_ALIAS_LINT", "1") != "0" else ""
    if lint:
        return "rejected", "alias-lint", lint
    info["functions"] = sorted(changed)
    info["lines"] = [sum(o.count("\n") + 1 for o, _ in changed.values()), sum(n.count("\n") + 1 for _, n in changed.values()) + helpers.count("\n")]
    src = p.scratch("patched", name, os.path.basename(tu["src"]))
    open(src, "w").write(text)
    strict = ["-Werror=implicit-function-declaration", "-Werror=incompatible-pointer-types", "-Werror=int-conversion", "-Werror=return-type"]
    syn = [L.GCC, "-fsyntax-only", "-w"] + p.gcc_flags + tu["flags"]
    if L.run(syn + strict + [tu["src"]], cwd=tu["cwd"], env=L.clean_env())[0] != 0:
        strict = []
    rc, _, err = L.run(syn + strict + ["-I", os.path.dirname(tu["src"]), src], cwd=tu["cwd"], env=L.clean_env())
    if rc != 0:
        return "rejected", "compile", "gcc does not accept the rewritten code: " + err.decode(errors="replace")[-700:]
    # differential runs
    objs = {}
    for kind in ("gcc", "gpucc", "san"):
        o = p.scratch("patched", name, kind + ".o")
        e = p.compile_tu(kind, i, o, src=src)
        if e:
            return "rejected", "build-" + kind, e
        objs[kind] = o
        exe = p.scratch("patched", name, "exe." + kind)
        e = p.link(kind, exe, override={i: o})
        if e:
            return "rejected", "build-" + kind, e
    info["inputs"] = []
    for inp in p.inputs:
        nm = inp["name"]
        if nm in base.dropped:
            info["inputs"].append(nm + ": dropped (" + base.dropped[nm] + ")"); continue
        san = inp.get("sanitize", True) and nm not in base.nosan
        for kind in ["gcc", "gpucc"] + (["san"] if san else []):
            rc, out, err, _ = p.run_input(p.scratch("patched", name, "exe." + kind), inp, "new." + name + "." + kind)
            if kind == "san" and L.san_report(out.decode("latin-1")):
                return "rejected", "sanitizer", "input %s: the rewritten program fails under -fsanitize=address,undefined: %s" % (nm, err[-400:])
            ref = base.out[(nm, "san" if kind == "san" else "gcc")]
            if (rc, out) != ref:
                return "rejected", "diff-" + kind, "input %s: output of the rewritten program differs from the original's (%s build, exit status %d, original %d)%s" % (
                    nm, {"gcc": "gcc -O1", "gpucc": "gpucc", "san": "sanitizer"}[kind], rc, ref[0], first_diff(out, ref[1]))
        info["inputs"].append(nm + ": identical (gcc -O1, gpucc%s)" % (
            ", sanitizers clean" if san else ", no sanitizer run: the original itself is reported there" if nm in base.nosan else ""))
    if not any("identical" in x for x in info["inputs"]):
        return "rejected", "no-input", "no input left to compare on"
    driver = os.path.join(p.res, tg["driver"]) if tg.get("driver") else None
    if r.fuzz or driver:
        if r.also or r.guards:
            fn_new = L.replacement(name, changed[name][0], r, None)[0] if r.guards else changed[name][1]
        else:
            fn_new = changed[name][1]
        ok, chk, msg = fuzz_check(p, i, r, name, changed[name][0], fn_new, "" if r.guards else helpers, info, driver if not r.fuzz else None)
        if not ok:
            return "rejected", chk, msg
    else:
        info["fuzz"] = "not run (no fuzz line: the function cannot be called alone)"
    # the gain: cycles of the benchmark input, original and rewrite taking turns, gpucc and gcc -O3
    o3 = p.scratch("patched", name, "gcc3.o")
    e = p.compile_tu("gcc3", i, o3, src=src)
    if e:
        return "rejected", "build-gcc3", e
    exe3 = p.scratch("patched", name, "exe.gcc3")
    e = p.link("gcc3", exe3, override={i: o3})
    binp = next(x for x in p.inputs if x.get("bench"))
    if e or p.run_input(exe3, binp, "o3." + name)[:2] != base.out[(binp["name"], "gcc")]:
        return "rejected", "diff-gcc3", "input %s: output differs from the original's when built with gcc -O3" % binp["name"]
    m = measure(p, {"old": pad_links(p, "gpucc", p.scratch("base.gpucc")),
                    "new": pad_links(p, "gpucc", p.scratch("patched", name, "exe.gpucc"), {i: objs["gpucc"]}),
                    "old3": pad_links(p, "gcc3", p.scratch("base.gcc3")),
                    "new3": pad_links(p, "gcc3", exe3, {i: o3})}, runs=int(os.environ.get("ROUNDS", "3")))
    info["m"] = m
    ch = lambda x="", y="cycles": 100.0 * (m["new" + x][y] / max(1, m["old" + x][y]) - 1)
    gain = 1.0 - m["new"]["cycles"] / m["old"]["cycles"]
    info["gain"], info["gain3"] = gain, 1.0 - m["new3"]["cycles"] / m["old3"]["cycles"]
    txt = "the program takes %+.1f%% cycles (%.0f -> %.0f million), %+.1f%% instructions, wrong branch guesses %.2f -> %.2f million" % (
        ch(), m["old"]["cycles"] / 1e6, m["new"]["cycles"] / 1e6, ch("", "instr"), m["old"]["misses"] / 1e6, m["new"]["misses"] / 1e6)
    info["measured"] = txt + "; gcc -O3 on the same rewrite: %+.1f%% cycles, %+.1f%% instructions, wrong guesses %.2f -> %.2f million" % (
        ch("3"), ch("3", "instr"), m["old3"]["misses"] / 1e6, m["new3"]["misses"] / 1e6)
    if gain < MIN_GAIN:
        return "no-gain", "gain", "correct on every input, but not faster: %s; at least -%.0f%% cycles are needed" % (txt, 100 * MIN_GAIN)
    return "accepted", "", ""


def first_diff(a, b):
    la, lb = a.split(b"\n"), b.split(b"\n")
    for k, (x, y) in enumerate(zip(la, lb)):
        if x != y:
            return "; first differing line: `%s` (original: `%s`)" % (x[:100].decode("latin-1"), y[:100].decode("latin-1"))
    return "; outputs differ in length" if len(la) != len(lb) else ""


def hints_path(p, rel):
    return p.path(os.path.basename(rel) + ".gpucc-hints")


def write_hints(p, entries, by):
    """One sidecar per source file, in the format of llmrw's sidecars; a rewrite that touches several
    functions is one record per function with a common group= field (applied together or not at all)."""
    byfile = collections.defaultdict(list)
    for e in entries:
        byfile[e["file"]].append(e)
    for old in glob.glob(p.path("*.gpucc-hints")):
        os.unlink(old)
    for rel, es in byfile.items():
        Ls = ["gpucc-profile 1", "# rewrites proposed by %s, verified by scripts/llmrw bcheck (docs/llm-rewrite-branchy.md)" % by, "[rewrites]"]
        U = []
        for e in es:
            for fn_name, (orig, new) in sorted(e["changed"].items()):
                body = (e["helpers"].rstrip("\n") + "\n" if fn_name == e["first"] and e["helpers"].strip() else "") + new
                Ls.append("rewrite %s %s key=%s kinds=%s fp-reassoc=no attempts=%d guards=%d lines=%d group=%s gain=%.2f%% src=predicted checks=%s" % (
                    os.path.basename(rel), fn_name, CT.fhash(orig), ",".join(e["kinds"]), e["attempts"], len(e["guards"]), body.count("\n") + 1,
                    e["name"], 100 * e["gain"], e["checks"]))
                for g in e["guards"]:
                    Ls.append("guard %s %s %s" % (os.path.basename(rel), fn_name, g))
                for ln in body.rstrip("\n").split("\n"):
                    Ls.append("| " + ln)
            for fact in e["facts"]:
                U.append("fact %s %s +0 needed=%s covered=%s src=predicted # %s" % (os.path.basename(rel), e["name"], fact["needed"], fact["covered"], fact["text"]))
        if U:
            Ls += ["[unverified]"] + U
        open(hints_path(p, rel), "w").write("\n".join(Ls) + "\n")


def cmd_bcheck(a):
    allstats = []
    for p in load_programs(a.units, a.names):
        rd = p.path("replies")
        os.makedirs(rd, exist_ok=True)
        cj = p.path("check.json")
        old = {(s["fn"], s["attempt"]): s for s in (json.load(open(cj)) if os.path.exists(cj) else [])}
        base = None
        stats, entries = [], []
        tgs = {t["fn"]: t for t in p.targets}
        names = sorted(set(m.group(1) for m in (re.match(r"(.+)\.\d\.txt$", x) for x in os.listdir(rd)) if m))
        for name in names:
            tg = tgs.get(name)
            if tg is None:
                say("%s: reply for a function that is not a target: %s" % (p.name, name)); continue
            for k in range(1, L.MAX_ATTEMPTS + 1):
                rp = os.path.join(rd, "%s.%d.txt" % (name, k))
                if not os.path.exists(rp):
                    break
                rtext = open(rp).read()
                rh = hashlib.sha256(rtext.encode()).hexdigest()[:16]
                prev = old.get((name, k))
                info = {}
                try:
                    r = L.parse_reply(rtext)
                except ValueError as e:
                    res, chk, msg, r = "rejected", "parse", str(e), None
                else:
                    if r.verdict == "none":
                        open(rp[:-4] + ".verdict", "w").write("no rewrite proposed\n")
                        stats.append(dict(fn=name, attempt=k, result="none", check="", kinds=[], msg=" ".join(r.notes), reply=rh))
                        break
                    if prev and prev.get("reply") == rh and not a.force and not (a.only and name in a.only.split(",")):
                        res, chk, msg, info = prev["result"], prev["check"], prev["msg"], prev.get("info", {})
                    else:
                        if base is None:
                            base = Baseline(p)
                        t0 = time.time()
                        res, chk, msg = check_reply(p, tg, r, base, info)
                        info["seconds"] = round(time.time() - t0)
                if re.search(r"Disk quota exceeded|No space left on device|Cannot allocate memory|Resource temporarily unavailable|out of memory", msg):
                    sys.exit("%s %s: the environment failed, not the reply (%s); nothing was recorded, run bcheck again" % (p.name, name, msg[-200:]))
                msg = msg.replace(L.TMP, "<tmp>").replace(L.BENCH, "<benchmarks>").replace(L.ROOT, "<repo>").replace(os.path.expanduser("~"), "~")
                v = [{"accepted": "accepted", "no-gain": "no gain (correct, not accepted)", "rejected": "rejected by check: " + chk}[res]]
                if msg:
                    v.append(msg)
                for kx in ("functions", "lines", "inputs", "fuzz", "measured", "gain", "gain3"):
                    if kx in info:
                        v.append("%s: %s" % (kx, info[kx]))
                open(rp[:-4] + ".verdict", "w").write("\n".join(v) + "\n")
                stats.append(dict(fn=name, attempt=k, result=res, check=chk, kinds=r.kinds if r else [], msg=msg[:600], info=info, reply=rh))
                say("%s %s attempt %d: %s %s" % (p.name, name, k, v[0], msg[:200]))
                if res == "accepted":
                    i = p.tu_index(tg["file"])
                    _, changed, helpers, first = patched_file(p, i, r, name)
                    entries.append(dict(name=name, file=tg["file"], kinds=r.kinds, attempts=k, guards=r.guards, facts=r.facts, changed=changed,
                                        helpers=helpers, first=first, gain=info.get("gain", 0.0),
                                        checks="diff-gcc,diff-gpucc,asan-ubsan" + (",fuzz" if r.fuzz else "") + ",cycles"))
                    break
                if k < L.MAX_ATTEMPTS:
                    pj = p.scratch("pp", name + ".json")
                    if os.path.exists(pj):
                        pr = json.load(open(pj))
                        os.makedirs(p.path("prompts"), exist_ok=True)
                        open(p.path("prompts", "%s.retry%d.txt" % (name, k)), "w").write(scrub(
                            prompt_text(p, tg, pr["plain"], pr["ctx"], pr["ppf"], pr["prof"],
                                        retry="Attempt %d %s: %s" % (k, "was" if res == "no-gain" else "was rejected by the check `%s`" % chk, msg) + "\n\nIt was:\n\n" + rtext[:12000])))
        write_hints(p, entries, a.by)
        json.dump(stats, open(cj, "w"), indent=1)
        allstats += stats
    c = collections.Counter(s["result"] for s in allstats)
    say("%d reply file(s): %d accepted, %d correct without gain, %d rejected, %d without a proposal" % (
        len(allstats), c["accepted"], c["no-gain"], c["rejected"], c["none"]))


# ----------------------------------------------------------------------------- bench: all accepted rewrites together
def apply_all(p):
    """{tu index: patched text} with every sidecar entry of the program applied (L.apply_hints)."""
    out = {}
    for hp in glob.glob(p.path("*.gpucc-hints")):
        for i, tu in enumerate(p.tus):
            if os.path.basename(tu["src"]) + ".gpucc-hints" == os.path.basename(hp):
                text, applied, skipped = L.apply_hints(tu["src"], hp)
                for n, w in skipped:
                    say("%s: skipped %s (%s)" % (p.name, n, w))
                if applied:
                    out[i] = (text, applied)
    return out


def cmd_bbench(a):
    res = {}
    outp = a.out or os.path.join(os.path.dirname(os.path.abspath(a.units)), "bench.json")
    if os.path.exists(outp):
        res = json.load(open(outp))
    for p in load_programs(a.units, a.names):
        base = Baseline(p)
        patched = apply_all(p)
        binp = next(x for x in p.inputs if x.get("bench"))
        exes = {}
        for kind, x in (("gpucc", ""), ("gcc3", "3")):
            ov = {}
            for i, (text, _) in patched.items():
                src = p.scratch("all", os.path.basename(p.tus[i]["src"]))
                open(src, "w").write(text)
                ov[i] = p.scratch("all", "%s.%04d.o" % (kind, i))
                e = p.compile_tu(kind, i, ov[i], src=src)
                if e:
                    sys.exit("%s: %s" % (p.name, e))
            exes["old" + x] = pad_links(p, kind, p.scratch("base." + kind))
            exes["new" + x] = pad_links(p, kind, p.scratch("all", "exe." + kind), ov)
            if p.run_input(exes["new" + x][0], binp, "bb")[:2] != base.out[(binp["name"], "gcc")]:
                sys.exit("%s: output of the %s build with all rewrites differs" % (p.name, kind))
        m = measure(p, exes, runs=int(os.environ.get("ROUNDS", "3")))
        res[p.name] = dict(applied=sorted(n for _, ns in patched.values() for n in ns), m=m)
        json.dump(res, open(outp, "w"), indent=1)
        say("%s: gpucc %.0f -> %.0f Mcycles (%+.1f%%), gcc -O3 %.0f -> %.0f (%+.1f%%); of gcc -O3: %.2fx -> %.2fx" % (
            p.name, m["old"]["cycles"] / 1e6, m["new"]["cycles"] / 1e6, 100.0 * (m["new"]["cycles"] / m["old"]["cycles"] - 1), m["old3"]["cycles"] / 1e6,
            m["new3"]["cycles"] / 1e6, 100.0 * (m["new3"]["cycles"] / m["old3"]["cycles"] - 1), m["old"]["cycles"] / m["old3"]["cycles"], m["new"]["cycles"] / m["old3"]["cycles"]))


# ----------------------------------------------------------------------------- report
def cmd_breport(a):
    base = os.path.dirname(os.path.abspath(a.units))
    bench = json.load(open(os.path.join(base, "bench.json"))) if os.path.exists(os.path.join(base, "bench.json")) else {}
    say("| program | functions tried | accepted | gpucc Mcycles | + rewrites | change | gcc -O3 | + rewrites | change |")
    say("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    allst = []
    for p in load_programs(a.units, a.names):
        st = json.load(open(p.path("check.json"))) if os.path.exists(p.path("check.json")) else []
        allst += [dict(s, program=p.name) for s in st]
        m = bench.get(p.name, {}).get("m")
        c = [m[k]["cycles"] / 1e6 for k in ("old", "new", "old3", "new3")] if m else None
        say("| %s | %d | %d | %s |" % (p.name, len(set(s["fn"] for s in st)), len(set(s["fn"] for s in st if s["result"] == "accepted")),
            "%.0f | %.0f | %+.1f%% | %.0f | %.0f | %+.1f%%" % (c[0], c[1], 100 * (c[1] / c[0] - 1), c[2], c[3], 100 * (c[3] / c[2] - 1)) if c else " | | | | | "))
    say("\n| program | function | attempt | kinds | result | gpucc cycles | gpucc instructions | wrong guesses M | gcc -O3 cycles | note |")
    say("|---|---|---:|---|---|---:|---:|---:|---:|---|")
    for s in allst:
        m = s.get("info", {}).get("m")
        d = lambda x, y: "%+.1f%%" % (100.0 * (m["new" + x][y] / m["old" + x][y] - 1))
        say("| %s | `%s` | %d | %s | %s | %s | %s |" % (s["program"], s["fn"], s["attempt"], ", ".join(s["kinds"]), s["result"] + (" (%s)" % s["check"] if s["result"] == "rejected" else ""),
            "%s | %s | %.2f -> %.2f | %s" % (d("", "cycles"), d("", "instr"), m["old"]["misses"] / 1e6, m["new"]["misses"] / 1e6, d("3", "cycles")) if m else " | | | ",
            s["msg"][:140].replace("|", "/").replace("\n", " ") if s["result"] in ("none", "rejected") else ""))
    c = collections.Counter(s["result"] for s in allst)
    say("\nreplies: %d; accepted %d, correct without gain %d, rejected %d, no proposal %d" % (len(allst), c["accepted"], c["no-gain"], c["rejected"], c["none"]))


def main(llmrw, a):
    global L
    L = llmrw
    {"bhot": cmd_bhot, "bprompts": cmd_bprompts, "bask": cmd_bask, "bcheck": cmd_bcheck, "bbench": cmd_bbench, "breport": cmd_breport}[a.cmd](a)
