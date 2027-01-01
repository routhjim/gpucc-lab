#!/usr/bin/env python3
"""What the programs that are behind gcc -O3 have in common: executed instructions by class, both builds side by side.

  gapclass.py build <label> <compiler> [-- extra flags]      every program, into $GAPCLASS_WORK/<program>.<label>
  gapclass.py run <label> ...                                sample them (instructions), write <program>.<label>.json
  gapclass.py table <label> <base label>                     program x class, in % of the base's instructions
  gapclass.py funcs <label> <base label> [n]                 the n functions of each program that differ most
  gapclass.py hist <label> ...                               program-weighted histogram of instruction forms, per 1000 of the last label's
  gapclass.py idioms <label> ...                             patterns with a better instruction, in % of the label's instructions
  gapclass.py count <label> ...                              exact instructions and the lowest cycles of 3 runs
  gapclass.py frame <label> [n]                              the n hottest integer frame slots of each program, and why they are not in a register
  gapclass.py ablate                                         gcc -O3 with groups of passes off: instructions/cycles, % over -O3
  gapclass.py list <program> <label> <function> [min %]      a function's hot blocks, every instruction with its class
ONLY=name,name limits all of them.

Samples of retired instructions (isamp.c) are spread over the basic block they fell into. Each instruction gets one class. What a table of opcodes
cannot show is found by following values through the machine code: an instruction is `repeat` if the same value was computed on the way to it
and nothing changed since, and `invar` if it gives the same value in every iteration of its innermost loop.
Needs perf_event access. GAPCLASS_CPU: the core to run on (default 6)."""
import bisect, collections, glob, hashlib, json, os, re, shutil, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(ROOT, "scripts", "suites"), os.path.join(ROOT, "scripts")]
W = os.path.abspath(os.environ.get("GAPCLASS_WORK", os.path.join(ROOT, ".work", "gapclass"))); os.makedirs(W, exist_ok=True)
B = os.path.join(ROOT, "benchmarks"); CPU = os.environ.get("GAPCLASS_CPU", "6")
OLDEN = B + "/llvm-test-suite/MultiSource/Benchmarks/Olden/"
NAMES = ["particlefilter", "kmeans", "bh", "zstd", "em3d", "power", "sqlite", "x264", "lud", "zlib", "lavaMD", "leukocyte", "tsp", "bisort", "lua"]
ONLY = os.environ["ONLY"].split(",") if os.environ.get("ONLY") else NAMES
OARGS = {"bh": ["10000", "10"], "em3d": ["1024", "500", "60"], "power": [], "tsp": ["500000"], "bisort": ["700000"]}
FIB = "local function fib(n) if n<2 then return n end return fib(n-1)+fib(n-2) end print(fib(32))"


def sh(cmd, **k):
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **k)
    if r.returncode: sys.exit("failed: %s\n%s" % (" ".join(cmd)[:400], r.stdout.decode(errors="replace")[-1500:]))
    return r.stdout


# ------------------------------------------------------------------------------------------ building and running
def program(n):
    """src, fl (flags), gf / pf (flags for gcc / gpucc only), args, stdin, h (harness, always gcc -O2)"""
    if n in OARGS:
        return dict(src=sorted(glob.glob(OLDEN + n + "/*.c")), fl=["-DTORONTO", "-std=gnu89", "-fcommon", "-I" + OLDEN + n], args=OARGS[n])
    if n in ("zlib", "zstd", "sqlite", "lua"):
        import bench_runtime_hip as H
        H.WORK = W; H.write_harnesses(); I = lambda d: "-I" + B + "/" + d
        if n == "zlib":
            return dict(src=[f for f in sorted(glob.glob(B + "/zlib-1.3.1/*.c")) if os.path.basename(f) not in ("example.c", "minigzip.c")],
                        fl=[I("zlib-1.3.1"), "-DHAVE_UNISTD_H", "-D_LARGEFILE64_SOURCE=1"], gf=["-std=c99"], args=[], h=[I("zlib-1.3.1"), W + "/rt_zlib_bench.c"])
        if n == "zstd":
            return dict(src=sorted(f for f in glob.glob(B + "/zstd-1.5.6/lib/**/*.c", recursive=True) if "/legacy/" not in f),
                        fl=[I("zstd-1.5.6/lib"), I("zstd-1.5.6/lib/common"), "-DZSTD_DISABLE_ASM", "-DXXH_NAMESPACE=ZSTD_"], gf=["-std=c99"],
                        pf=["-D__GNUC__=4", "-D__GNUC_MINOR__=8"] if os.environ.get("ZSTD_GNUC", "1") == "1" else [], args=[], h=[I("zstd-1.5.6/lib"), W + "/rt_zstd_bench.c"])
        if n == "lua":
            return dict(src=[f for f in sorted(glob.glob(B + "/lua-5.4.7/src/*.c")) if os.path.basename(f) != "luac.c"],
                        fl=[I("lua-5.4.7/src"), "-DLUA_USE_POSIX"], gf=["-std=c99"], args=["-e", FIB])
        s = ("CREATE TABLE t(id INTEGER PRIMARY KEY, k INTEGER, v TEXT);\nBEGIN;\n" + "".join("INSERT INTO t VALUES(%d,%d,'row_%d');\n" % (i, i * 37 % 1000, i) for i in range(300000))
             + "COMMIT;\nSELECT COUNT(*), SUM(k), AVG(k) FROM t WHERE k > 250;\nSELECT k, COUNT(*) FROM t GROUP BY k ORDER BY COUNT(*) DESC LIMIT 5;\n")
        d = B + "/sqlite-amalgamation-3470200"
        return dict(src=[d + "/sqlite3.c", d + "/shell.c"], fl=["-I" + d, "-D_GNU_SOURCE", "-DSQLITE_THREADSAFE=1", "-DSQLITE_OMIT_LOAD_EXTENSION"],
                    gf=["-std=c99"], args=[":memory:"], stdin=s)
    import rodinia as R
    p = R.P[n]; fl = ["-I" + R.STUB]; it = iter(p.get("flags", []))
    for x in it: fl.append("-I" + R.SRC + "/" + next(it) if x == "-I" else x)
    return dict(src=[R.SRC + "/" + s for s in p["src"]], fl=fl, gf=[p.get("std", "-std=gnu17"), "-fpermissive"], pf=["-fpermissive"], args=list(p["args"]), rodinia=p)


def build(label, cc, extra):
    gcc = os.path.basename(cc).startswith("gcc")
    open(W + "/stub.c", "w").write("double omp_get_wtime(void){return 0;}\nvoid omp_set_num_threads(int n){}\nint omp_get_thread_num(void){return 0;}\nint omp_get_num_threads(void){return 1;}\nint omp_get_max_threads(void){return 1;}\n")
    open(W + "/stubt.c", "w").write("long time(long*t){if(t)*t=1;return 1;}\n")
    for n in ONLY:
        exe = W + "/%s.%s" % (n, label)
        if n == "x264": x264(label, cc, extra, gcc, exe); continue
        p = program(n); od = exe + ".o"; shutil.rmtree(od, ignore_errors=True); os.makedirs(od)
        if gcc:
            ps = []; bad = False
            for i, s in enumerate(p["src"]):
                ps.append(subprocess.Popen(["gcc", "-O3", "-w", "-ffp-contract=off"] + extra + p["fl"] + p.get("gf", []) + ["-c", s, "-o", "%s/%03d.o" % (od, i)]))
                if len(ps) >= 4: bad |= ps.pop(0).wait() != 0
            if any([q.wait() for q in ps]) or bad: sys.exit(n + ": gcc failed")
        elif label != "obj" and not (p.get("h") or p.get("stdin") or n == "lua"):     # in one call, as a user does it: pointers can be small then
            sh([cc, "-w"] + extra + p["fl"] + p.get("pf", []) + p["src"] + (stubs(p)) + ["-lm", "-o", exe]); print(n, label, flush=True); continue
        else:
            sh([cc, "-w", "--outdir", od] + extra + p["fl"] + p.get("pf", []) + p["src"])
        objs = sorted(od + "/" + o for o in os.listdir(od) if o.endswith(".o"))
        st = stubs(p)
        sh(["gcc", "-O2", "-w"] + p.get("h", []) + st + objs + ["-o", exe, "-lm", "-lpthread", "-ldl"])
        print(n, label, flush=True)


def stubs(p): return ([W + "/stub.c"] + ([W + "/stubt.c"] if p["rodinia"].get("fixed_time") else [])) if "rodinia" in p else []


def x264(label, cc, extra, gcc, exe):
    import speclike as S
    src = os.path.join(S.ROOT, "x264", "x264-" + S.X264_COMMIT); tree = exe + ".tree"
    def post(t):
        q = t + "/config.h"; s = open(q).read().replace("#define HAVE_VECTOREXT 1", "#define HAVE_VECTOREXT 0"); open(q, "w").write(s)
        q = t + "/config.mak"; s = open(q).read().split("\n")
        open(q, "w").write("\n".join(l.replace(" -ffast-math", "").replace(" -fno-tree-vectorize", "") + (" " + " ".join(extra) if gcc else "") if l.startswith("CFLAGS=") else l for l in s))
    if not gcc: S.C.GPUCC = os.environ["GPUCC"] = cc; os.environ["SPECLIKE_GPUCC_FLAGS"] = " ".join(extra)
    r = S.make_build(tree, "gcc" if gcc else "gpucc", [src + "/configure", "--disable-asm", "--disable-opencl", "--disable-thread", "--disable-avs", "--disable-swscale",
        "--disable-lavf", "--disable-ffms", "--disable-gpac", "--disable-lsmash", "--disable-interlaced", "--enable-static"], post)
    if not r["ok"] or r.get("by_gcc"): print("x264:", r.get("detail"), r.get("by_gcc"))
    shutil.copy(tree + "/x264", exe); print("x264", label, flush=True)


def launch(n, label, pre):
    """run program n under the command prefix `pre`"""
    exe = W + "/%s.%s" % (n, label); cwd = top = inp = None
    if n == "x264":
        import speclike as S
        clip = W + "/clip.yuv"
        if not os.path.exists(clip): S.gen_clip(clip)
        a = ["--preset", "medium", "--crf", "23", "--threads", "1", "--input-res", "640x360", "--fps", "25", "--frames", "20", "--no-progress", "--quiet", "-o", exe + ".264", clip]
    else:
        p = program(n); a = p["args"]; inp = p.get("stdin")
        if "rodinia" in p:
            import rodinia as R
            top = exe + ".run"; cwd = top + "/openmp/" + p["rodinia"].get("rundir", n); shutil.rmtree(top, ignore_errors=True); os.makedirs(cwd); os.symlink(R.data_root(), top + "/data")
    r = subprocess.run(["timeout", "20" if n in OARGS else "90", "setarch", "-R", "taskset", "-c", CPU] + pre + [exe] + a, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=cwd,
                       **(dict(input=inp.encode()) if inp else dict(stdin=subprocess.DEVNULL)))
    if top: shutil.rmtree(top, ignore_errors=True)
    return r


# ------------------------------------------------------------------------------------------ the machine code
REG = {}
for r in ("rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi"):
    REG[r] = (r, 8); REG["e" + r[1:]] = (r, 4); REG[r[1:]] = (r, 2)
for r in "abcd": REG[r + "l"] = REG[r + "h"] = ("r%sx" % r, 1)
for r in ("si", "di", "bp", "sp"): REG[r + "l"] = ("r" + r, 1)
for i in range(8, 16): REG["r%d" % i] = ("r%d" % i, 8); REG["r%dd" % i] = ("r%d" % i, 4); REG["r%dw" % i] = ("r%d" % i, 2); REG["r%db" % i] = ("r%d" % i, 1)
for i in range(32):
    for k in "xyz": REG["%smm%d" % (k, i)] = ("x%d" % i, 16)
ALL = {v[0] for v in REG.values()}; CALLEE = {"rbx", "rbp", "r12", "r13", "r14", "r15", "rsp"}
SZ = {"BYTE": 1, "WORD": 2, "DWORD": 4, "QWORD": 8, "XMMWORD": 16, "YMMWORD": 32, "ZMMWORD": 64, "TBYTE": 10}
NOWRITE = re.compile(r"(cmp$|test|ucomi|comi|vucomi|vcomi|j|bt$|nop|endbr|prefetch|ud2|hlt|push|ret|call|leave)")
NOREAD = re.compile(r"(movz|movs[xbwl]|movabs|mov$|lea|cvt|sqrt|v|pshuf[dlh]|movd|movq|movap|movup|movss|movsd|bsf|bsr|tzcnt|lzcnt|popcnt|set|pop|rorx|shlx|shrx|sarx|andn|blsr|bextr|bzhi|pextr|pabs|pmov|movmsk)")
COMM = {"add", "and", "or", "xor", "imul", "addsd", "mulsd", "addss", "mulss", "paddd", "paddw", "pand", "por", "pxor"}
ARI = {"add", "sub", "and", "or", "xor", "imul"}; FPA = re.compile(r"(add|sub|mul|div|min|max)s[sd]$")


class Mem:
    def __init__(s, t):
        m = re.match(r"(?:(\w+) PTR )?(?:([defg]s):)?(?:\[(.*)\]|(0x[0-9a-f]+))$", t); s.ok = bool(m)
        if not m: return
        s.size = SZ.get(m[1], 0); s.seg = m[2] or ""; s.base = s.idx = None; s.scale = 1; s.disp = 0
        for sg, x in re.findall(r"([+-]?)([^+-]+)", m[3] or m[4]):
            if "*" in x: s.idx, k = x.split("*"); s.scale = int(k)
            elif x in REG or x == "rip":
                if s.base is None: s.base = x
                else: s.idx = x
            elif re.match(r"(0x)?[0-9a-f]+$", x): s.disp += int(x, 16) * (-1 if sg == "-" else 1)
            else: s.ok = False       # data read as code
        s.stack = s.base == "rsp"


class Ins:
    __slots__ = ("a", "mn", "ops", "mem", "wr", "rd", "tgt", "cls", "sym", "imp")
    def __init__(s, a, mn, o, sym, rbpf):
        s.a = a; s.mn = mn; s.sym = sym; s.mem = s.tgt = s.cls = None; s.wr = []; s.rd = []; s.imp = False
        s.ops = ops = [x.strip() for x in re.split(r",(?![^\[]*\])", o) if x.strip()]
        for x in ops:
            if "[" in x or re.match(r"(\w+ PTR )?[a-z]s:0x", x):
                m = Mem(x)
                if m.ok: s.mem = m; m.stack = m.stack or (rbpf and m.base == "rbp")
        if mn[0] == "j" or mn == "call":
            m = re.match(r"([0-9a-f]+)$", ops[0].split()[0]) if ops else None
            s.tgt = int(m[1], 16) if m else None
        w = bool(ops) and not NOWRITE.match(mn)
        for i, x in enumerate(ops):
            if x in REG:
                if i == 0 and w: s.wr.append(REG[x][0])
                if i or not w or not (NOREAD.match(mn) or (mn == "imul" and len(ops) == 3)) or REG[x][1] < 4: s.rd.append(REG[x][0])
        if s.mem: s.rd += [REG[r][0] for r in (s.mem.base, s.mem.idx) if r in REG]
        if len(ops) == 1 and mn in ("mul", "imul", "div", "idiv"): s.imp = True; s.wr = ["rax", "rdx"]; s.rd += ["rax"] + (["rdx"] if "div" in mn else [])
        if mn in ("cdq", "cqo"): s.imp = True; s.wr = ["rdx"]; s.rd = ["rax"]
        if mn in ("cdqe", "cwde"): s.wr = ["rax"]; s.rd = ["rax"]
        if mn == "xchg": s.wr = s.rd = [REG[x][0] for x in ops if x in REG]
        if mn == "call": s.wr = [r for r in ALL if r not in CALLEE]; s.rd += ["rdi", "rsi", "rdx", "rcx", "r8", "r9", "rax"] + ["x%d" % i for i in range(8)]
        if mn == "ret": s.rd = ["rax", "rdx", "x0", "x1"]
        if mn.startswith(("rep", "lods", "stos")): s.imp = True; s.wr = ["rcx", "rdi", "rsi", "rax"]; s.rd = list(s.wr)
    def store(s): return bool(s.mem) and bool(s.ops) and ("[" in s.ops[0] or ":" in s.ops[0]) and not NOWRITE.match(s.mn)
    def load(s): return bool(s.mem) and not s.mn.startswith(("lea", "nop", "prefetch")) and (not s.store() or not s.mn.startswith(("mov", "set")))


def disasm(exe):
    """[(function, [Ins])]"""
    out = subprocess.run(["objdump", "-d", "-M", "intel", "--no-show-raw-insn", "-j", ".text", exe], stdout=subprocess.PIPE, text=True).stdout
    fs = []; res = []
    for l in out.split("\n"):
        m = re.match(r"([0-9a-f]+) <(.*)>:", l)
        if m: fs.append((m[2], [])); continue
        m = re.match(r"\s+([0-9a-f]+):\t(\S+)\s*(.*)", l)
        if m and fs: fs[-1][1].append((int(m[1], 16), m[2], m[3]))
    for f, L in fs:
        rbpf = any(mn == "mov" and o.replace(" ", "") == "rbp,rsp" for _, mn, o in L[:12]); q = []
        for a, mn, o in L:
            if mn in ("notrack", "bnd", "data16", "cs", "lock"): mn, _, o = o.strip().partition(" ")
            sym = re.search(r"<([^>]*)>", o); o = re.sub(r"\s*<[^>]*>", "", o.split("#")[0]).strip()
            q.append(Ins(a, mn or "nop", o, sym[1] if sym else None, rbpf))
            if mn.startswith("lea") and mn != "leave" and not q[-1].mem: q[-1] = Ins(a, "nop", "", None, rbpf)      # data between functions
        res.append((f, q))
    return res


PACKED = re.compile(r"v?(mova?p[sd]|movup|movdq|(add|sub|mul|div|max|min|sqrt|and|andn|or|xor|unpck[lh]|shuf|cmp\w*|blend)p[sd]$|p[a-z]+|cvt\w*2(pd|ps|dq)$|movmsk|mov[lh]p|broadcast|insert|extract|perm)")


def plain(x):
    mn, ops, m = x.mn, x.ops, x.mem
    if mn.startswith(("nop", "endbr")): return "nop"
    if mn in ("push", "pop", "call", "ret", "leave") or ops[:1] == ["rsp"]: return "call"
    if mn[0] == "j": return "branch"
    if mn.startswith("rep"): return "arith"
    if m and m.stack and not mn.startswith("lea"): return "frame"
    if any(o[:3] in ("xmm", "ymm", "zmm") for o in ops):
        if len(ops) >= 2 and ops[-2] == ops[-1] and re.match(r"v?(pxor|xorp)", mn): return "const"
        if m and m.base == "rip" and not x.store() and mn.startswith("mov"): return "const"
        if mn in ("movaps", "movapd", "movdqa") and not m or mn in ("movd", "movq") and not m: return "move"
        if mn in ("movsd", "movss", "movq", "movd"): return "store" if x.store() else "load"
        if PACKED.match(mn) and not (mn in ("unpcklps", "unpcklpd") and ops[0] == ops[1]): return "simd"
        return "cond" if mn.startswith(("ucomi", "comi")) else "fp"
    if mn.startswith("lea"): return "lea"
    if mn.startswith(("movz", "movs")) or mn in ("cdqe", "cwde"): return "load" if m else "extend"
    if mn in ("cmp", "test", "bt") or mn.startswith(("set", "cmov")): return "cond"
    if mn.startswith("mov"): return ("store" if x.store() else "load") if m else "move" if len(ops) > 1 and ops[1] in REG else "const"
    if mn == "xor" and ops[0] == ops[1]: return "const"
    return "arith"


def blocks(q):
    at = {x.a: i for i, x in enumerate(q)}; n = len(q); lead = {0}; preds = collections.defaultdict(list); succ = collections.defaultdict(list)
    for i, x in enumerate(q):
        if x.mn[0] == "j" or x.mn in ("ret", "ud2", "hlt"):
            if i + 1 < n: lead.add(i + 1)
            if x.tgt in at: lead.add(at[x.tgt])
    L = sorted(lead); bl = [(b, L[k + 1] if k + 1 < len(L) else n) for k, b in enumerate(L)]; no = {b: k for k, (b, _) in enumerate(bl)}
    for k, (b, e) in enumerate(bl):
        x = q[e - 1]
        if x.mn[0] == "j" and x.tgt in at: preds[no[at[x.tgt]]].append(k); succ[k].append(no[at[x.tgt]])
        if x.mn not in ("jmp", "ret", "ud2", "hlt") and k + 1 < len(bl): preds[k + 1].append(k); succ[k].append(k + 1)
    return at, bl, preds, succ


def classify(q):
    """q: the instructions of one function. Sets .cls; returns the blocks [(first, end)]."""
    at, bl, preds, _ = blocks(q); n = len(q)
    for x in q: x.cls = plain(x)
    # addresses: integer arithmetic whose result is only used to address memory (looked for within the block)
    for b, e in bl:
        for i in range(b, e):
            x = q[i]
            if x.cls == "lea": x.cls = "addr"
            if x.cls != "arith" or len(x.wr) != 1: continue
            r = x.wr[0]; ad = other = False
            for y in q[i + 1:e]:
                if r in y.rd:
                    if any(z in REG and REG[z][0] == r for z in y.ops) or y.imp or y.mn in ("call", "ret"):
                        if y.mn not in ("cmp", "test"): other = True; break
                    else: ad = True
                if r in y.wr: break
            if ad and not other: x.cls = "addr"
    # repeated values, along single-predecessor chains
    st = {}; cnt = [0]
    def new(): cnt[0] += 1; return cnt[0]
    for k, (b, e) in enumerate(bl):
        ps = preds[k]
        reg, mem, ex = [dict(z) for z in st[ps[0]]] if len(ps) == 1 and ps[0] < k and ps[0] in st and k else ({}, {}, {})
        def val(r):
            if r not in reg: reg[r] = new()
            return reg[r]
        def memk(m, x): return (m.seg, val(REG[m.base][0]) if m.base in REG else m.base, val(REG[m.idx][0]) if m.idx in REG else 0, m.scale, x.sym if m.base == "rip" else m.disp, m.stack)
        def opv(o, x): return (val(REG[o][0]), REG[o][1]) if o in REG else ("m", x.mem.size) + memk(x.mem, x) if x.mem and ("[" in o or ":" in o) else o
        def apart(a, mk, s): return isinstance(a[0][4], int) and isinstance(mk[4], int) and not (a[0][4] < mk[4] + s and mk[4] < a[0][4] + max(a[1], 1))
        ver = ex.get("mver", 0)
        for i in range(b, e):
            x = q[i]; mn = x.mn
            if mn == "call":
                for r in x.wr: reg.pop(r, None)
                mem = {a: v for a, v in mem.items() if a[0][5]}; ver = new(); continue
            if mn[0] == "j" or mn in ("ret", "nop", "push", "pop", "leave"):
                for r in x.wr: reg[r] = new()
                if mn in ("push", "pop"): reg["rsp"] = new()
                continue
            if x.load() and mn.startswith("mov") and not x.store() and x.wr:
                mk = (memk(x.mem, x), x.mem.size, mn, REG[x.ops[0]][1]); v = mem.get(mk)
                if v is not None: x.cls = "repeat" if x.cls == "load" else x.cls
                else: v = mem[mk] = new()
                reg[x.wr[0]] = v; continue
            if x.store():
                mk = memk(x.mem, x); s = x.mem.size or 8; ver = new()
                v = val(REG[x.ops[1]][0]) if mn in ("mov", "movsd", "movss", "movq") and x.ops[1] in REG else None
                if mk[5]: mem = {a: w for a, w in mem.items() if not a[0][5] or (a[0][1:3] == mk[1:3] and apart(a, mk, s))}
                else: mem = {a: w for a, w in mem.items() if a[0][5] or (a[0][1:4] == mk[1:4] and apart(a, mk, s))}
                if v is not None and s >= 4: mem[(mk, x.mem.size, mn, REG[x.ops[1]][1])] = v
                continue
            if x.cls == "move" and len(x.ops) == 2 and REG[x.ops[0]][1] >= 8 and REG[x.ops[1]][1] == REG[x.ops[0]][1]: reg[x.wr[0]] = val(x.rd[0]); continue
            if x.cls == "const" and x.wr:
                key = ("const", x.ops[1] if x.ops[1] not in REG else "0", x.sym); reg[x.wr[0]] = ex.setdefault(key, new()); continue
            key = None
            if x.cls == "cond" and not x.wr and len(x.ops) == 2: key = (mn, opv(x.ops[0], x), opv(x.ops[1], x), ver if x.mem else 0)
            elif len(x.wr) == 1 and not x.imp and not mn.startswith(("cmov", "set", "adc", "sbb", "xchg")):
                vs = [("m",) + memk(x.mem, x)] if mn.startswith("lea") else [opv(o, x) for o in x.ops[(1 if NOREAD.match(mn) or len(x.ops) == 3 else 0):]]
                key = (mn, REG[x.ops[0]][1] if x.ops and x.ops[0] in REG else 0) + tuple(sorted(vs, key=str) if mn in COMM else vs) + ((ver,) if x.load() else ())
            if key is not None and key in ex:
                if x.cls != "move": x.cls = "repeat"
                if x.wr: reg[x.wr[0]] = ex[key]
                continue
            v = new()
            if key is not None: ex[key] = v
            for r in x.wr: reg[r] = v if len(x.wr) == 1 else new()
        ex["mver"] = ver; st[k] = (reg, mem, ex)
    # the same value in every iteration of the innermost loop (a loop: from the target of a jump back to the jump)
    loops = sorted({(at[x.tgt], i) for i, x in enumerate(q) if x.mn[0] == "j" and x.tgt in at and at[x.tgt] <= i}, key=lambda l: l[1] - l[0]); done = [False] * n
    for lo, hi in loops:
        if hi - lo > 400: break
        fresh = not any(done[lo:hi + 1]); done[lo:hi + 1] = [True] * (hi + 1 - lo)
        if not fresh: continue      # an outer loop
        body = q[lo:hi + 1]; nw = collections.Counter(r for x in body for r in x.wr); wrby = collections.defaultdict(list)
        for x in body:
            for r in x.wr: wrby[r].append(x.a)
        sts = [x for x in body if x.store()]; pst = any(x.mn == "call" for x in body) or any(not x.mem.stack for x in sts); slots = {x.mem.disp for x in sts if x.mem.stack}; inv = set(); ch = True
        while ch:
            ch = False
            for x in body:
                if x.a in inv or x.store() or len(x.wr) != 1 or x.imp or x.cls in ("move", "call", "branch") or x.mn.startswith(("cmov", "set", "adc", "sbb")): continue
                if not all(nw[r] == 0 or (nw[r] == 1 and r != x.wr[0] and wrby[r][0] in inv) for r in x.rd): continue
                if x.load() and (pst if not x.mem.stack else x.mem.disp in slots): continue
                inv.add(x.a); ch = True
        for x in body:
            if x.a in inv and x.cls in ("load", "addr", "arith", "extend", "fp", "const"): x.cls = "invar"
    return bl


def form(x):
    """an instruction's form: mnemonic, operand kinds, width"""
    def k(o): return ("r%d" % (REG[o][1] * 8) if REG[o][1] < 16 else o[0]) if o in REG else "m" if "[" in o or ":" in o else "i"
    mn = "jcc" if x.mn[0] == "j" and x.mn != "jmp" else "setcc" if x.mn.startswith("set") else "cmovcc" if x.mn.startswith("cmov") else x.mn
    if mn in ("jcc", "jmp", "call"): return mn
    if mn == "lea" and x.mem: return "lea %d parts" % (bool(x.mem.base) + bool(x.mem.idx) + bool(x.mem.disp or x.mem.base == "rip"))
    return mn + " " + ",".join(k(o) for o in x.ops)


PASS64 = {"mov", "add", "sub", "and", "or", "xor", "imul", "lea", "neg", "not", "inc", "dec", "shl"}     # the low half of the result depends on the low halves only


def upper(q, w, c, abi, sar=False):
    """sign extensions 32 to 64 bits: is the upper half ever read? abi: do calls and returns read the upper half of their registers?"""
    at, bl, _, succ = blocks(q); IN = [set() for _ in bl]
    def back(k, mark=None):
        b, e = bl[k]; x = q[e - 1]; U = set().union(*(IN[s] for s in succ[k])) if succ[k] else set(ALL) if x.mn[0] == "j" else set()
        for i in range(e - 1, b - 1, -1):
            x = q[i]; mn = x.mn; need = any(r in U for r in x.wr)
            if mark and mn in ("movsxd", "cdqe"): mark(i, need)
            if x.ops and x.ops[0] in REG and REG[x.ops[0]][1] < 4 or mn.startswith("cmov"): pass
            else: U -= set(x.wr)
            if mn in ("call", "ret"): U |= set(x.rd) if abi else set(); continue
            if x.imp:
                if not x.ops or x.ops[0] not in REG or REG[x.ops[0]][1] == 8: U |= set(x.rd)
                continue
            ad = [REG[r][0] for r in (x.mem.base, x.mem.idx) if r in REG] if x.mem else []
            if mn == "lea": U |= set(ad) if need else set(); continue
            U |= set(ad); w_ = not NOWRITE.match(mn)
            for j, o in enumerate(x.ops):
                if o not in REG or REG[o][1] != 8 or (j == 0 and w_ and not x.mem and NOREAD.match(mn)) or (j == 0 and w_ and x.mem and NOREAD.match(mn)): continue
                if (mn in PASS64 or sar and mn == "sar" and x.ops[1] not in REG) and not x.store() and not need: continue
                if mn.startswith("cmov") and not need: continue
                U.add(REG[o][0])
        return U
    ch = True
    while ch:
        ch = False
        for k in range(len(bl) - 1, -1, -1):
            U = back(k)
            if U != IN[k]: IN[k] = U; ch = True
    def mark(i, need):
        x = q[i]; t = "load" if x.mem else "register"
        if abi: c["sign extension 32 to 64, " + t + ", all"] += w[i]
        if not need: c["sign extension 32 to 64, " + t + ", upper half never read" + ("" if abi else " (calls, returns do not count)" if not sar else " (and right shifts done in 32 bits)")] += w[i]
    for k, (b, e) in enumerate(bl):
        if w[b]: back(k, mark)


def idioms(q, w):
    """patterns for which Zen 4 has something better: Counter name -> executed occurrences (w: how often each instruction ran, same unit)"""
    at, bl, _, succ = blocks(q); c = collections.Counter(); use = []; df = []
    for b, e in bl:
        u, d = set(), set()
        for x in q[b:e]: u |= set(x.rd) - d; d |= set(x.wr)
        use.append(u); df.append(d)
    live = [set() for _ in bl]; ch = True
    while ch:
        ch = False
        for k in range(len(bl) - 1, -1, -1):
            o = set().union(*(use[s] | (live[s] - df[s]) for s in succ[k])) if succ[k] else (set() if q[bl[k][1] - 1].mn == "ret" else ALL)
            if o != live[k]: live[k] = o; ch = True
    upper(q, w, c, True); upper(q, w, c, False); upper(q, w, c, False, True)
    for k, (b, e) in enumerate(bl):
        if not w[b]: continue
        def dead(r, i):      # r is not read behind instruction i
            for y in q[i + 1:e]:
                if r in y.rd: return False
                if r in y.wr: return True
            return r not in live[k]
        for i in range(b, e):
            x = q[i]; mn = x.mn; n = w[i]; y = q[i + 1] if i + 1 < e else None; z = q[i + 2] if i + 2 < e else None; D = x.wr[0] if len(x.wr) == 1 else None
            def nxt(pred, r, far=8):     # the first reader of r, if r dies there and no store or call is in between
                for j in range(i + 1, min(e, i + far)):
                    t = q[j]
                    if r in t.rd: return j if pred(t) and (dead(r, j) or r in t.wr) else None
                    if r in t.wr or t.store() or t.mn == "call": return None
            if mn in ("mov", "movsd", "movss") and x.load() and D and REG[x.ops[0]][1] >= 4:
                j = nxt(lambda t: not t.mem and len(t.ops) == 2 and t.ops[1] == x.ops[0] and t.ops[0] != x.ops[0] and (t.mn in ARI | {"cmp"} or FPA.match(t.mn) or t.mn.startswith(("ucomi", "comi"))), D)
                if j: c["load, then op (op reg,mem)"] += n
                if y and z and y.mn in ARI - {"imul"} and y.ops[0] == x.ops[0] and not y.mem and z.mn == "mov" and z.store() and z.ops[1] == x.ops[0] and z.ops[0] == x.ops[1] and dead(D, i + 2): c["load, op, store (op mem,reg)"] += n
                j = nxt(lambda t: t.mn in ("movzx", "movsx", "movsxd") and not t.mem and len(t.ops) == 2, D, 4)
                if j: c["load, then extend (movzx/movsx reg,mem)"] += n
                j = nxt(lambda t: t.mn in ("cmp", "test") and not t.mem and (t.ops[1] not in REG or t.ops == [x.ops[0]] * 2), D)
                if j: c["load, then compare with constant (cmp mem,imm)"] += n
            if mn == "lea" and x.mem.base == "rip":
                j = nxt(lambda t: t.mem and not t.mn.startswith("lea") and t.mem.idx is None and not t.mem.disp and D not in [REG[o][0] for o in t.ops if o in REG], D)
                if j: c["lea of a global, then memory at it (rip-relative)"] += n
            if x.cls == "move" and len(x.ops) == 2 and x.ops[1][:1] == "x" and x.ops[0] in REG and REG[x.ops[0]][1] == 8 and any(t.mn == "movq" and t.ops[0][:1] == "x" and t.ops[1] == x.ops[0] for t in q[i + 1:min(e, i + 4)]): c["fabs / sign through a general register (andpd, xorpd)"] += n
            if mn in ("movsd", "movss", "mov") and x.mem and x.mem.stack and x.load():
                for j in range(i - 1, b - 1, -1):
                    t = q[j]
                    if t.mn == "call" or t.store() and not t.mem.stack and False: break
                    if t.mem and t.mem.stack and t.mem.disp == x.mem.disp and t.mem.base == x.mem.base and t.mn == mn and not x.mem.idx and not t.mem.idx:
                        v = [o for o in t.ops if o in REG][:1]
                        if v: c["frame load of a value " + ("a register still has" if not any(REG[v[0]][0] in u.wr for u in q[j + 1:i]) else "that was in a register") + (", fp" if mn != "mov" else ", integer")] += n
                        break
                    if t.store() and t.mem.stack and (t.mem.idx or x.mem.disp < t.mem.disp + max(t.mem.size, 1) and t.mem.disp < x.mem.disp + x.mem.size): break
            if mn.startswith(("movzx", "movsx")) and x.mem and y and y.mn == "cmp" and y.ops[0] == x.ops[0] and y.ops[1] not in REG and dead(D, i + 1): c["load, then compare with constant (cmp mem,imm)"] += n
            if mn == "lea" and x.mem.base != "rip":
                p3 = bool(x.mem.base) + bool(x.mem.idx) + bool(x.mem.disp)
                if p3 == 2 and not x.mem.disp and x.mem.scale == 1 and x.ops[0] in (x.mem.base, x.mem.idx): c["lea where add does (add)"] += n
                if p3 == 2 and not x.mem.idx and x.ops[0] == x.mem.base: c["lea where add does (add)"] += n
                j = nxt(lambda t: t.mem and not t.mn.startswith("lea") and D not in [REG[o][0] for o in t.ops if o in REG] and p3 + bool(t.mem.disp) <= 3 and (t.mem.idx is None) and t.mem.base in REG and REG[t.mem.base][0] == D, D)
                if j: c["lea, then memory at it (addressing mode)"] += n
            if mn in ("cmp", "test") and y and y.mn[0] != "j" and any(t.mn[0] == "j" for t in q[i + 1:min(e, i + 4)]): c["compare apart from its jump (fusion)"] += n
            if mn == "test" and len(x.ops) == 2 and x.ops[0] == x.ops[1] and x.ops[0] in REG and i > b:
                j = i - 1
                while j > b and REG[x.ops[0]][0] not in q[j].wr and (q[j].mn.startswith(("mov", "lea", "cvt")) or FPA.match(q[j].mn)): j -= 1
                t = q[j]
                if t.ops[:1] == x.ops[:1] and t.mn in ("add", "sub", "and", "or", "xor", "neg", "dec", "inc") and y and y.mn in ("je", "jne", "sete", "setne", "js", "jns"): c["test after an operation that set the flags"] += n
            if mn == "not" and y and y.mn == "and" and len(y.ops) == 2 and y.ops[1] == x.ops[0] and dead(D, i + 1): c["not, and (andn, BMI1)"] += n
            if mn in ("shl", "shr", "sar") and len(x.ops) == 2 and x.ops[1] == "cl":
                c["shift by cl (shlx/shrx/sarx, BMI2)"] += n
                if any(t.mn == "mov" and t.wr == ["rcx"] for t in q[max(b, i - 4):i]): c["... with a move into ecx in front"] += n
            if x.cls == "move" and y and x.ops[0][:1] == "x" and x.ops[1][:1] == "x" and not x.mem and y.ops[:1] == x.ops[:1] and len(y.ops) == 2: c["movaps, then two-operand op (VEX)"] += n
            if x.cls == "move" and y and x.ops[0][:1] not in "xyz" and y.mn in ("add", "sub") and y.ops[0] == x.ops[0] and not y.mem and y.mn == "add": c["mov, add (lea)"] += n
            if x.cls == "move" and len(x.ops) == 2 and x.ops[0][:1] == "x" and x.ops[1] in REG and REG[x.ops[1]][1] <= 8:
                t = q[i - 1] if i > b else None
                if t and t.wr and t.wr[0] == REG[x.ops[1]][0] and (t.mn == "movabs" or t.cls == "const"): c["fp constant through a general register (load)"] += n
            if re.match(r"(cvtsi2s|cvts[sd]2s[sd]|sqrts)", mn) and i > b and not (q[i - 1].cls == "const" and q[i - 1].ops[0] == x.ops[0]) and not x.ops[0] == x.ops[-1]: c["cvt/sqrt with a false dependency (pxor or VEX)"] += n
            if mn == "imul" and len(x.ops) == 3: c["imul by a constant"] += n
            if mn in ("div", "idiv"): c["div %s" % form(x).split()[1]] += n
            if mn.startswith("rep"): c["rep movs/stos"] += n
            if re.match(r"(mulsd|mulss)$", mn) and D:
                if nxt(lambda t: re.match(r"(add|sub)s[sd]$", t.mn), D): c["mul, add (FMA; only if contraction is allowed)"] += n
            if mn in ("add", "sub", "and", "or", "xor", "mov", "test", "cmp", "shl", "shr", "lea") and x.ops and x.ops[0] in REG and REG[x.ops[0]][1] == 8 and not x.mem and all(o not in REG or not re.match(r"r\d", o) for o in x.ops): c["64-bit form of the low eight registers (a REX byte if 32 bits do)"] += n
    return c


CL = ["frame", "move", "extend", "addr", "const", "repeat", "invar", "cond", "branch", "call", "load", "store", "arith", "fp", "simd", "nop", "lib"]


def sample(n, label):
    exe = W + "/%s.%s" % (n, label); tool = W + "/isamp"
    if not os.path.exists(tool): sh(["gcc", "-O2", HERE + "/isamp.c", "-o", tool])
    P = 1000003; f = exe + ".ip"; r = launch(n, label, [tool, str(P), f])
    if r.returncode: print("%s.%s: exit %d %s" % (n, label, r.returncode, r.stderr[-200:]))
    ip = [int(l, 16) for l in open(f)]; off = 0x555555554000 if b"DYN" in subprocess.run(["readelf", "-h", exe], stdout=subprocess.PIPE).stdout else 0
    A = []; where = []; res = {}; fs = disasm(exe); H = collections.Counter(); I = collections.Counter(); hits = collections.Counter(); lib = 0
    for k, (_, q) in enumerate(fs): A += [x.a for x in q]; where += [(k, i) for i in range(len(q))]
    for a in ip:
        a -= off
        if A[0] <= a < A[-1] + 8: hits[where[bisect.bisect_right(A, a) - 1]] += 1
        else: lib += 1
    hot = {k for k, _ in hits}; wt = {}
    for k in hot:
        name, q = fs[k]; w = wt[k] = [0.0] * len(q); c = collections.Counter()
        for b, e in classify(q):
            t = sum(hits[k, i] for i in range(b, e)) * P / 1e6
            for i in range(b, e) if t else (): w[i] = t / (e - b); c[q[i].cls] += w[i]; H[form(q[i])] += w[i]
        I.update(idioms(q, w)); o = res.setdefault(name, {})
        for z, v in c.items(): o[z] = o.get(z, 0) + v
    res["[lib]"] = {"lib": lib * P / 1e6}
    out = open(exe + ".264", "rb").read() if n == "x264" else b"\n".join(l for l in r.stdout.split(b"\n") if not re.search(rb"(?i)time|took|second| s,", l))
    json.dump(dict(total=len(ip) * P / 1e6, out=hashlib.sha1(out).hexdigest()[:10], f=res, hist=H, idioms=I), open(exe + ".json", "w"))
    return fs, wt


CALLEE_ORD = ["rbx", "r12", "r13", "r14", "r15"]


def slots(q, w):
    """the integer frame slots of one function: [(executed accesses, text)]. A slot here is one address: several variables may share it."""
    at, bl, _, succ = blocks(q); acc = collections.defaultdict(list); lea = []; fp = set()
    for i, x in enumerate(q):
        if not x.mem or not x.mem.stack: continue
        if x.mn == "lea": lea.append((x.mem.disp, i)); continue
        if x.mem.idx: lea.append((x.mem.disp, i)); continue
        if any(o[:3] in ("xmm", "ymm", "zmm") for o in x.ops): fp.add(x.mem.disp); continue
        acc[x.mem.base, x.mem.disp].append(i)
    use = []; df = []
    for b, e in bl:
        u, d = set(), set()
        for x in q[b:e]: u |= set(x.rd) - d; d |= set(x.wr)
        use.append(u); df.append(d)
    live = [set() for _ in bl]; ch = True
    while ch:
        ch = False
        for k in range(len(bl) - 1, -1, -1):
            o = set().union(*(use[j] | (live[j] - df[j]) for j in succ[k])) if succ[k] else set()
            if o != live[k]: live[k] = o; ch = True
    G = {r for r in ALL if r[0] == "r"} - {"rsp", "rbp"}; busy = {}; bset = {}
    for k, (b, e) in enumerate(bl):
        if not w[b] : continue
        l = set(live[k])
        for i in range(e - 1, b - 1, -1): aft = set(l); l = (l - set(q[i].wr)) | set(q[i].rd); busy[i] = len(l & G); bset[i] = (l | aft | set(q[i].wr)) & G
    res = []
    for (base, d), L in acc.items():
        t = sum(w[i] for i in L)
        if not t: continue
        S = set(L); sz = {q[i].mem.size for i in L}; st = [i for i in L if q[i].store()]; ld = [i for i in L if i not in st]; why = []
        U = [None] * len(bl); IN = [False] * len(bl)
        for k, (b, e) in enumerate(bl):
            for i in range(b, e):
                if i in S: U[k] = i not in st or not q[i].mn.startswith("mov"); break
        ch = True
        while ch:
            ch = False
            for k in range(len(bl) - 1, -1, -1):
                o = any(IN[j] for j in succ[k]); v = U[k] if U[k] is not None else o
                if v != IN[k]: IN[k] = v; ch = True
        calls = 0.0; ncall = 0; ub = set(); uh = set(); th = t / len(L) / 8
        for k, (b, e) in enumerate(bl):
            lv = any(IN[j] for j in succ[k])
            for i in range(e - 1, b - 1, -1):
                if lv and i in bset:
                    ub |= bset[i]
                    if w[i] > th: uh |= bset[i]
                if i in S: lv = i not in st
                elif q[i].mn == "call" and lv: calls += w[i]; ncall += 1
        if d > 0 and base == "rbp": why.append("argument in memory")
        if st and ld and all(q[i].ops[1:] and q[i].ops[1] in CALLEE_ORD for i in st) and min(st) < 40 and all(q[i].ops[0] in CALLEE_ORD for i in ld) and len({q[i].ops[0] for i in ld} | {q[i].ops[1] for i in st}) == 1: why.append("save of a callee-saved register")
        else:
            ad = [y for y, i in lea if y <= d < y + 64 and not any(y < z[1] <= d and z in acc and False for z in acc)]
            if ad: why.append("address taken at %#x (may be a neighbour's)" % min(ad, key=lambda y: d - y))
            if len(sz) > 1: why.append("widths " + "/".join(map(str, sorted(sz))))
            if any(b2 == base and d2 != d and abs(d2 - d) < 8 and (d2 - d < max(sz) if d2 > d else d - d2 < max(q[i].mem.size for i in acc[b2, d2])) for b2, d2 in acc): why.append("overlaps another access")
            if d in fp: why.append("also floating-point accesses")
            if ncall: why.append("lives across %d calls, %.0f M times" % (ncall, calls))
            hot = [busy.get(i, 0) for i in L if w[i] > t / len(L) / 4]
            if any(x.mn == "jmp" and x.tgt is None for x in q): why.append("(jump tables are not followed: what lies across them is not known)")
            else: why.append("free all its life: %s; on the hot part of it: %s" % (" ".join(sorted(G - ub)) or "none", " ".join(sorted(G - uh)) or "none"))
        res.append((t, "%s%+#x: %d loads, %d stores; %s" % (base, d, len(ld), len(st), "; ".join(why))))
    return sorted(res, reverse=True)


def get(n, l): return json.load(open(W + "/%s.%s.json" % (n, l)))


VARIANTS = """base=
novec=-fno-tree-vectorize
redund=-fno-tree-fre -fno-tree-pre -fno-gcse -fno-rerun-cse-after-loop -fno-cse-follow-jumps -fno-tree-dominator-opts
licm=-fno-tree-loop-im -fno-move-loop-invariants -fno-tree-pre -fno-tree-loop-ivcanon
ivopts=-fno-ivopts
sra=-fno-tree-sra -fno-ipa-sra
forward=-fno-tree-forwprop -fno-forward-propagate -fno-tree-ter
inline=-fno-inline -fno-ipa-cp
noclone=-fno-ipa-cp -fno-partial-inlining
ifconv=-fno-if-conversion -fno-if-conversion2 -fno-tree-loop-if-convert -fno-ssa-phiopt
peel=-fdisable-tree-cunroll -fdisable-tree-cunrolli -fno-peel-loops -fno-unswitch-loops
calls=-fno-caller-saves -fno-ipa-ra -fno-shrink-wrap
coalesce=-fno-tree-coalesce-vars -fno-ira-share-spill-slots -fno-split-wide-types -fno-web -fno-rename-registers
sched=-fno-schedule-insns2 -fno-ira-hoist-pressure -fno-ira-loop-pressure
reassoc=-fno-tree-reassoc -fno-tree-slsr -fno-tree-sink -fno-code-hoisting
vrp=-fno-tree-vrp -fno-tree-ccp -fno-tree-bit-ccp -fno-tree-dce
ree=-fno-ree -fno-tree-ch
regs10=-ffixed-r12 -ffixed-r13 -ffixed-r14 -ffixed-r15
xmm8=-ffixed-xmm8 -ffixed-xmm9 -ffixed-xmm10 -ffixed-xmm11 -ffixed-xmm12 -ffixed-xmm13 -ffixed-xmm14 -ffixed-xmm15"""


def ablate():
    """gcc -O3 with passes off: instructions and cycles over plain -O3 (one run)"""
    t = W + "/icount"; sh(["gcc", "-O1", "-w", ROOT + "/tests/hip/icount.c", "-o", t]); base = {}
    for v in VARIANTS.split("\n"):
        l, _, f = v.partition("="); r = []
        if os.environ.get("VARIANT") and l not in ["base"] + os.environ["VARIANT"].split(","): continue
        for n in ONLY:
            so = sys.stdout; sys.stdout = open(os.devnull, "w"); only = ONLY[:]; ONLY[:] = [n]; build("ab", "gcc", f.split()); ONLY[:] = only; sys.stdout = so
            c, i = map(int, launch(n, "ab", [t, "-c"]).stderr.split()[-2:]); base.setdefault(n, (c, i)); r.append("%s %+.0f/%+.0f" % (n, 100 * i / base[n][1] - 100, 100 * c / base[n][0] - 100))
        print("%-9s" % l, "  ".join(r), flush=True)


def main():
    c, a = sys.argv[1], sys.argv[2:]
    if c == "build": build(a[0], a[1] if a[1].startswith("gcc") else os.path.abspath(a[1]), a[a.index("--") + 1:] if "--" in a else [])
    elif c == "run":
        for n in ONLY:
            for l in a: sample(n, l); d = get(n, l); print("%-15s %-8s %8.0f M  out %s" % (n, l, d["total"], d["out"]), flush=True)
    elif c == "table":
        print("| program | instr. | " + " | ".join(CL) + " |\n|---|---:|" + "---:|" * len(CL))
        for n in ONLY:
            x, y = get(n, a[0]), get(n, a[1]); s = [collections.Counter(), collections.Counter()]
            for k, d in enumerate((x, y)):
                for f in d["f"].values(): s[k].update(f)
            print("| %s | %.2f | " % (n, x["total"] / y["total"]) + " | ".join("%+.0f" % (100 * (s[0][k] - s[1][k]) / y["total"]) for k in CL) + " |")
    elif c == "funcs":
        for n in ONLY:
            x, y = get(n, a[0]), get(n, a[1]); T = y["total"]; s = lambda d, f: sum(d["f"].get(f, {}).values())
            print("%s: %.0f / %.0f M" % (n, x["total"], T))
            for f in sorted(set(x["f"]) | set(y["f"]), key=lambda f: -abs(s(x, f) - s(y, f)))[:int(a[2]) if len(a) > 2 else 6]:
                u, v = x["f"].get(f, {}), y["f"].get(f, {}); d = {z: 100 * (u.get(z, 0) - v.get(z, 0)) / T for z in CL}
                print("   %-32s %7.0f %7.0f %+5.1f%%  " % (f[:32], s(x, f), s(y, f), 100 * (s(x, f) - s(y, f)) / T) + " ".join("%s%+.1f" % (z, d[z]) for z in CL if abs(d[z]) > .4))
    elif c in ("hist", "idioms"):   # every program counts the same: shares of its own instructions (hist: of the last label's), averaged
        S = {}; names = collections.Counter()
        for l in a:
            for n in ONLY:
                d = get(n, l); T = get(n, a[-1])["total"] if c == "hist" else d["total"]
                for k, v in d[c].items(): S[k, l, n] = v / T; names[k] += v / T
        mean = lambda k, l: sum(S.get((k, l, n), 0) for n in ONLY) / len(ONLY) * (1000 if c == "hist" else 100)
        for k, _ in names.most_common(90):
            top = sorted(ONLY, key=lambda n: -S.get((k, a[0], n), 0))[:4]
            print("%-62s" % k + " ".join("%7.2f" % mean(k, l) for l in a) + "   " + ", ".join("%s %.1f%%" % (n, 100 * S.get((k, a[0], n), 0)) for n in top))
    elif c == "frame":
        for n in ONLY:
            fs, wt = sample(n, a[0]); T = get(n, a[0])["total"]; R = []
            for k in wt: R += [(t, fs[k][0], x) for t, x in slots(fs[k][1], wt[k])]
            print("%s: %.0f M, integer frame accesses %.1f%%" % (n, T, 100 * sum(r[0] for r in R) / T))
            C = collections.Counter()
            for t, f, x in R:
                C[next((k for k in ("argument in memory", "save of", "address taken", "widths", "overlaps", "also floating", "lives across", "jump tables", "free all its life: none") if k in x), "none of these")] += t
            print("   by the first reason that holds: " + ", ".join("%s %.1f%%" % (k, 100 * v / T) for k, v in C.most_common()))
            for t, f, x in sorted(R, reverse=True)[:int(a[1]) if len(a) > 1 else 6]: print("   %5.2f%% %6.0f M  %s  %s" % (100 * t / T, t, f, x))
    elif c == "ablate": ablate()
    elif c == "count":
        t = W + "/icount"; sh(["gcc", "-O1", "-w", ROOT + "/tests/hip/icount.c", "-o", t])
        for n in ONLY:
            R = collections.defaultdict(list); O = {}
            for _ in range(3):
                for l in a: r = launch(n, l, [t, "-c"]); R[l].append(tuple(map(int, r.stderr.split()[-2:])) if r.returncode == 0 else (0, 0)); O[l] = r.stdout if r.returncode == 0 else b"exit"
            print("%-12s" % n, "  ".join("%s %.0f M ins %.0f M cyc%s" % (l, min(R[l])[1] / 1e6, min(R[l])[0] / 1e6, "" if O[l] == O[a[0]] else " OUTPUT DIFFERS") for l in a), flush=True)
    elif c == "list":
        n, l, f = a[:3]; mn = float(a[3]) if len(a) > 3 else 0.5; fs, wt = sample(n, l); tot = get(n, l)["total"]
        for k, (name, q) in enumerate(fs):
            if name != f or k not in wt: continue
            gap = False
            for b, e in blocks(q)[1]:
                t = sum(wt[k][b:e])
                if 100 * t / tot < mn: gap = True; continue
                print("%s%.0f M, %.1f M times" % ("   ...\n" if gap else "", t, t / (e - b))); gap = False
                for x in q[b:e]: print("   %6x %-7s %-9s %s %s" % (x.a, x.cls, x.mn, ", ".join(x.ops), "<%s>" % x.sym if x.sym else ""))


if __name__ == "__main__": main()
