#!/usr/bin/env python3
"""llmgk: GPU kernels for loop nests, proposed by a language model, kept only when verified.

A sibling of llmrw.py for the nests that have no library equivalent (docs/llm-gpu-kernels.md).
The model reads a prompt (rules, the function with its loops numbered, how it will be tested) and
answers with zero or more kernel proposals: HIP C++ source, the arrays the nest touches with
extents and direction, the scalars to pass, a guard. The tool compiles the kernel with the ROCm
clang and runs the checks below; what passes goes to the [gpu-kernels] section of a sidecar file
that `gpucc -fgpu-kernels=<sidecar>` reads. The original nest always stays as the fallback.

    llmgk.py prompts UNITS.json [unit ...]     one prompt per unit: prompts/<function>.txt
    llmgk.py ask     UNITS.json --endpoint URL --model NAME [unit ...]      (optional)
    llmgk.py check   UNITS.json [unit ...]     verify the newest reply of each unit; sidecars
    llmgk.py controls UNITS.json [unit ...]    the planted wrong proposals: each must be rejected
    llmgk.py build   UNITS.json [unit ...]     compile the kernel libraries of the sidecars again
    llmgk.py addkey  UNITS.json unit -- FLAGS  accept one more preprocessor configuration of a
                                               verified unit after a differential run under it

Nothing here touches the network except `ask`. Without it, whoever answers writes
replies/<function>.<attempt>.txt by hand.

Environment: GPUCC (build-hip/gpucc), GCC (gcc), SAN_CC (a gcc with the sanitizer libraries),
HOSTCXX (C++17, for gk/gkfilter.cpp), ROCM and TOOLCHAIN as for build-hip.sh (the kernel
compiler), GPUCC_BENCH (benchmarks root), LLMGK_TMP (scratch directory, default .llmgk-tmp in the
repository), GPUCC_GPU_LOCK (held around every program that uses the GPU).
"""
import argparse, array, hashlib, json, os, re, shutil, struct, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import ctext  # noqa: E402

TC = os.environ.get("TOOLCHAIN", "")
def _tc(tool, default):
    p = os.path.join(TC, "bin", "x86_64-conda-linux-gnu-" + tool)
    return p if TC and os.path.exists(p) else default
GPUCC = os.environ.get("GPUCC", os.path.join(REPO, "build-hip", "gpucc"))
GCC = os.environ.get("GCC", "gcc")
SAN_CC = os.environ.get("SAN_CC", _tc("gcc", GCC))
HOSTCXX = os.environ.get("HOSTCXX", _tc("g++", "c++"))
BENCH = os.environ.get("GPUCC_BENCH", os.path.join(REPO, "benchmarks"))
TMP = os.environ.get("LLMGK_TMP", os.path.join(REPO, ".llmgk-tmp"))
LOCK = os.environ.get("GPUCC_GPU_LOCK", "")
RTDIR = os.environ.get("GPUCC_OFFLOAD_LIBDIR", os.path.dirname(GPUCC))
SAN = ["-fsanitize=address,undefined", "-fno-sanitize-recover=undefined", "-fno-omit-frame-pointer", "-g"]
MAX_ATTEMPTS = 3
DATASETS = ["random", "constant", "adversarial", "overlap"]


def run(cmd, timeout=600, cwd=None, env=None, stdin=None):
    try:
        p = subprocess.run(cmd, cwd=cwd, env=env, input=stdin, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        return 124, e.stdout or b"", (e.stderr or b"") + b"\n[timeout]"


def clean_env(extra=None):
    """Environment for programs that are not gpucc: without the GPU-lock preload."""
    e = dict(os.environ)
    e.pop("LD_PRELOAD", None)
    for k in list(e):
        if k.startswith("GPUCC_OFFLOAD"):
            e.pop(k)
    e["ASAN_OPTIONS"] = "detect_leaks=0:allocator_may_return_null=1"
    e["UBSAN_OPTIONS"] = "print_stacktrace=0"
    if extra:
        e.update(extra)
    return e


def gpu_run(cmd, env, timeout=300, cwd=None):
    """A program that may use the GPU: under the machine's GPU lock, and never for longer than
    `timeout` seconds once it has the lock (waiting for the lock is not counted). A program that
    is stopped by the timeout is tried once more: on this machine a HIP program now and then
    hangs at start-up when the device is busy."""
    inner = ["timeout", "-k", "5", str(timeout)] + cmd
    if LOCK:
        inner = ["flock", LOCK] + inner
    r = run(inner, timeout=timeout + 7200, cwd=cwd, env=env)
    if r[0] == 124:
        sys.stderr.write("llmgk: a GPU program hit its %d s limit; trying once more\n" % timeout)
        r = run(inner, timeout=timeout + 7200, cwd=cwd, env=env)
    return r


def harness_run(exe, env, gpu=False, timeout=900):
    """Run a harness program; its results go to a file. Returns (status, the file's bytes, stderr)."""
    out = exe + ".dump"
    if os.path.exists(out):
        os.remove(out)
    rc, _, err = gpu_run([exe, out], env, timeout=180) if gpu else run([exe, out], env=env, timeout=timeout)
    data = open(out, "rb").read() if os.path.exists(out) else b""
    return rc, data, err


def gpucc_run(args, cwd=None, timeout=280):
    return run(["timeout", str(timeout), GPUCC] + args, timeout=timeout + 400, cwd=cwd)


def tool_bin():
    exe = os.path.join(TMP, "gkfilter")
    srcs = [os.path.join(HERE, "gk", "gkfilter.cpp"), os.path.join(REPO, "src", "gpu_kernel_rewrite.hpp"),
            os.path.join(REPO, "src", "gpu_offload_rewrite.hpp")]
    if not os.path.exists(exe) or any(os.path.getmtime(s) > os.path.getmtime(exe) for s in srcs):
        os.makedirs(TMP, exist_ok=True)
        rc, _, err = run([HOSTCXX, "-O1", "-std=c++17", srcs[0], "-o", exe], env=clean_env())
        if rc:
            sys.exit("cannot build gkfilter with %s (set HOSTCXX): %s" % (HOSTCXX, err.decode(errors="replace")[-400:]))
    return exe


# ---------------------------------------------------------------- units

class Unit:
    def __init__(self, d, base):
        self.d = d
        self.name = d["name"]
        self.dir = os.path.join(base, self.name)
        root = d.get("root", "@repo")
        self.cwd = REPO if root == "@repo" else os.path.join(BENCH, root)
        self.src = d["src"]
        self.fn = d["function"]
        self.flags = ["-I" + os.path.dirname(os.path.join(self.cwd, self.src))] + [f.replace("@repo", REPO) for f in d.get("flags", [])]
        self.others = [f.replace("@repo", REPO) for f in d.get("others", [])]
        self.libs = d.get("libs", ["-lm"])
        self.arrays = d["arrays"]
        self.configs = d["configs"]

    def path(self, *p):
        return os.path.join(self.dir, *p)

    def abs_src(self):
        return os.path.join(self.cwd, self.src)

    def scratch(self, *p):
        d = os.path.join(TMP, self.name.replace("/", "_"))
        os.makedirs(d, exist_ok=True)
        return os.path.join(d, *p)

    def src_base(self):
        return os.path.basename(self.src)


def load_units(path, names):
    base = os.path.dirname(os.path.abspath(path))
    units = [Unit(d, base) for d in json.load(open(path))]
    if names:
        units = [u for u in units if u.name in names or u.name.split("/")[-1] in names]
        if not units:
            sys.exit("no such unit")
    return units


def function_text(u):
    """(raw text of the function, source hash, number of loops, text with the loops numbered)."""
    text = open(u.abs_src(), errors="replace").read()
    b = ctext.blank(text)
    for f in ctext.functions(b):
        if f.name == u.fn:
            raw = text[f.start:f.end]
            bl = b[f.start:f.end]
            marks = [m.start() for m in re.finditer(r"\b(for|do)\b", bl) if m.start() > f.lb - f.start]
            out, at = [], 0
            for k, off in enumerate(marks):
                out.append(raw[at:off]); out.append("/*@loop %d*/ " % k); at = off
            out.append(raw[at:])
            return raw, ctext.fhash(raw), len(marks), "".join(out)
    sys.exit("%s: function %s not found in %s" % (u.name, u.fn, u.src))


# ---------------------------------------------------------------- the harness

KINDS = {"double": "f64", "float": "f32", "int": "i32", "int32_t": "i32", "unsigned": "u32", "uint32_t": "u32",
         "unsigned char": "u8", "uint8_t": "u8"}
KIND_CODE = {"f64": 0, "f32": 1, "i32": 2, "u32": 3, "u8": 4}

HARNESS_HEAD = r'''
/* ---- generated by scripts/llmrw/llmgk.py: calls one function on several sizes and data sets ---- */
extern void* malloc(unsigned long); extern void free(void*); extern long write(int, const void*, unsigned long);
extern void* memset(void*, int, unsigned long); extern void* memcpy(void*, const void*, unsigned long);
extern void exit(int); extern int open(const char*, int, ...); extern int close(int);
static int gk_fd = 1;
unsigned char* gk_arena; long gk_arena_len;
/* the arrays of the current case inside the arena (the instrumented build reads this table) */
unsigned char* gk_reg_p[16]; long gk_reg_n[16]; int gk_nreg;
static unsigned long gk_s;
static unsigned long gk_next(void) { gk_s ^= gk_s << 13; gk_s ^= gk_s >> 7; gk_s ^= gk_s << 17; return gk_s; }
static double gk_unit(void) { return (double)(gk_next() >> 11) / 9007199254740992.0; }
static double gk_special(int big) {
    static const unsigned long bits[8] = { 0x7ff8000000000000ul, 0x7ff0000000000000ul, 0xfff0000000000000ul, 0x0000000000000001ul,
                                           0x8000000000000000ul, 0x000fffffffffffff, 0x7fefffffffffffff, 0x3cb0000000000000ul };
    double d; unsigned long b = bits[gk_next() & 7];
    if (!big && b == 0x7feffffffffffffful) b = 0x47d0000000000000ul;   /* a large float */
    memcpy(&d, &b, 8); return d;
}
static void gk_fill(void* p, long bytes, int kind, int ds, long lo, long hi) {
    long i;
    if (kind == 0) { double* a = p; for (i = 0; i < bytes / 8; i++) a[i] = ds == 1 ? 1.5 : (ds == 2 && (gk_next() & 15) == 0) ? gk_special(1) : 0.5 + gk_unit(); }
    else if (kind == 1) { float* a = p; for (i = 0; i < bytes / 4; i++) {
        if (ds == 2 && (gk_next() & 15) == 0) { double s = gk_special(0); a[i] = s == 4.9406564584124654e-324 ? 1.4e-45f : s > 0 && s < 1e-300 ? 1e-40f : (float)s; }
        else a[i] = ds == 1 ? 1.5f : (float)(0.5 + gk_unit()); } }
    else if (kind == 2) { int* a = p; for (i = 0; i < bytes / 4; i++) a[i] = ds == 1 ? (int)lo : (int)(lo + (long)(gk_next() % (unsigned long)(hi - lo + 1))); }
    else if (kind == 3) { unsigned* a = p; for (i = 0; i < bytes / 4; i++) a[i] = ds == 1 ? (unsigned)lo : (unsigned)(lo + (long)(gk_next() % (unsigned long)(hi - lo + 1))); }
    else { unsigned char* a = p; for (i = 0; i < bytes; i++) a[i] = ds == 1 ? (unsigned char)lo : (unsigned char)(lo + (long)(gk_next() % (unsigned long)(hi - lo + 1))); }
}
static void gk_num(char** q, long v) { char t[24]; int n = 0; if (v < 0) { *(*q)++ = '-'; v = -v; } do { t[n++] = (char)('0' + v % 10); v /= 10; } while (v); while (n) *(*q)++ = t[--n]; }
static void gk_mark(int ci, int ds) { char b[64], *q = b; memcpy(q, "gk-case ", 8); q += 8; gk_num(&q, ci); *q++ = ' '; gk_num(&q, ds); *q++ = '\n'; write(2, b, (unsigned long)(q - b)); }
static void gk_out(const void* p, long n) { const char* c = p; while (n > 0) { long w = write(gk_fd, c, (unsigned long)n); if (w <= 0) exit(9); c += w; n -= w; } }
static void gk_dump(int ci, int ds, int ai, int kind, const void* p, long bytes) {
    long h[6]; h[0] = 0x474b4455; h[1] = ci; h[2] = ds; h[3] = ai; h[4] = kind; h[5] = bytes;
    gk_out(h, sizeof h); gk_out(p, bytes);
}
'''


def harness_text(u, cfg):
    """C text appended to the unit's source: main() running every case of the configuration on every data set."""
    ar = u.arrays
    ov = u.d.get("overlap", [])
    L = [HARNESS_HEAD, u.d.get("decls", "")]
    # the body shared by all cases, as a macro so that it sees the case's variables by name
    body = ["do { long gk_off = 256, gk_extra = 0;"]
    for a in ar:
        body.append("long gk_n_%s = (long)(%s) * (long)sizeof(%s);" % (a["name"], a["count"], a["type"]))
    for x, y, sh in ov:
        ty = next(a["type"] for a in ar if a["name"] == x)
        body.append("if (ds == 3) gk_extra += (long)(%s) * (long)sizeof(%s) + 64;" % (sh, ty))
    body.append("gk_arena_len = 512" + "".join(" + gk_n_%s + 320 + gk_extra" % a["name"] for a in ar) + ";")
    body.append("gk_arena = malloc((unsigned long)gk_arena_len); if (!gk_arena) exit(8); memset(gk_arena, 0x5a, (unsigned long)gk_arena_len);")
    body.append("gk_nreg = 0;")
    for a in ar:
        body.append("%s* %s = (%s*)(gk_arena + gk_off); gk_reg_p[gk_nreg] = gk_arena + gk_off; gk_reg_n[gk_nreg++] = gk_n_%s + (ds == 3 ? gk_extra : 0); "
                    "gk_off += (gk_n_%s + 319) / 64 * 64 + gk_extra;" % (a["type"], a["name"], a["type"], a["name"], a["name"]))
    for x, y, sh in ov:
        body.append("if (ds == 3) %s = %s + (%s);" % (y, x, sh))
    body.append("gk_s = 0x9e3779b97f4a7c15ul + (unsigned long)ci * 1000003ul + (unsigned long)ds * 7919ul;")
    for a in ar:
        kind = a.get("kind") or KINDS[a["type"]]
        lo, hi = a.get("range", [0, 100])
        body.append("gk_fill(%s, gk_n_%s, %d, ds, %d, %d);" % (a["name"], a["name"], KIND_CODE[kind], lo, hi))
    if u.d.get("post_fill"):
        body.append(u.d["post_fill"])
    body.append("gk_mark(ci, ds);")
    body.append(u.d["call"])
    for i, a in enumerate(ar):
        kind = a.get("kind") or KINDS[a["type"]]
        body.append("gk_dump(ci, ds, %d, %d, %s, gk_n_%s);" % (i, KIND_CODE[kind], a["name"], a["name"]))
    if u.d.get("result"):
        body.append(u.d["result"])
    body.append("free(gk_arena); gk_arena = 0; gk_nreg = 0; } while (0)")
    L.append("#define GK_BODY " + " \\\n    ".join(body) + "\n")
    L.append("int main(int argc, char** argv) {\n    int ds, ci, nds = %d;\n    if (argc > 1) { gk_fd = open(argv[1], 01101, 0644); if (gk_fd < 0) exit(7); }" % (4 if ov else 3))
    for ci, case in enumerate(cfg["cases"]):
        L.append("    for (ds = 0, ci = %d; ds < nds; ds++) { %s GK_BODY; }" % (ci, case))
    L.append("    if (gk_fd != 1) close(gk_fd);\n    return 0;\n}\n")
    return "\n".join(L)


def wrapped_source(u):
    """The unit's source with its main renamed, after the unit's "pre" text (declarations the source lacks)."""
    return '%s\n#define main gk_orig_main\n#line 1 "%s"\n%s\n#undef main\n' % (u.d.get("pre", ""), u.src_base(), open(u.abs_src(), errors="replace").read())


def wrapper(u, cfg, tag):
    """The file every build of one configuration compiles: the unit's source with its main renamed, then the harness."""
    p = u.scratch("h_%s.c" % tag)
    # (the source is copied in, not #included: gpucc emits no code for functions of an included .c file)
    text = wrapped_source(u) + harness_text(u, cfg)
    if not os.path.exists(p) or open(p).read() != text:
        open(p, "w").write(text)
    return p


def parse_dump(data):
    """{(case, data set, array): (kind, bytes)}"""
    out, at = {}, 0
    while at + 48 <= len(data):
        magic, ci, ds, ai, kind, n = struct.unpack_from("6q", data, at)
        if magic != 0x474b4455:
            return None
        at += 48
        out[(ci, ds, ai)] = (kind, data[at:at + n])
        at += n
    return out if at == len(data) else None


def compare(ref, got, exact=False):
    """None when equal, else a description. Unless `exact`, any NaN equals any NaN (payload and sign
    of a NaN are not something two compilers agree on); everything else must be bit-identical."""
    if ref is None or got is None:
        return "unreadable output"
    if set(ref) != set(got):
        return "different set of results (the run stopped early?)"
    worst = None
    nbad = ntot = 0
    for key in sorted(ref):
        kind, a = ref[key]
        _, b = got[key]
        if a == b:
            continue
        if len(a) != len(b):
            return "array %d of case %d: different size" % (key[2], key[0])
        if kind > 1 or exact:
            n = sum(1 for i in range(len(a)) if a[i] != b[i])
            nbad += n
            worst = worst or "case %d, data set %s, array %d: %d bytes differ" % (key[0], DATASETS[key[1]], key[2], n)
            continue
        code, isz = ("d", "Q") if kind == 0 else ("f", "I")
        xa, xb = array.array(code, a), array.array(code, b)
        ia, ib = array.array(isz, a), array.array(isz, b)
        for i in range(len(xa)):
            if ia[i] == ib[i]:
                continue
            x, y = xa[i], xb[i]
            if x != x and y != y:
                continue
            nbad += 1
            if worst is None:
                worst = "case %d, data set %s, array %d, element %d: expected %r, got %r" % (key[0], DATASETS[key[1]], key[2], i, x, y)
        ntot += len(xa)
    if nbad == 0:
        return None
    return "%d value(s) differ; first: %s" % (nbad, worst)


def case_log(err):
    """stderr of a harness run, split by the gk-case markers: {(case, ds): [lines]}"""
    out, cur = {}, None
    for line in err.decode(errors="replace").splitlines():
        m = re.match(r"gk-case (\d+) (\d+)", line)
        if m:
            cur = (int(m.group(1)), int(m.group(2))); out[cur] = []
        elif cur is not None:
            out[cur].append(line)
    return out


# ---------------------------------------------------------------- replies

class Kernel:
    pass


def split_bars(v):
    return [x.strip() for x in v.split("|")]


def parse_reply(text):
    """(function, verdict, note, [Kernel], error)"""
    head, *blocks = re.split(r"(?m)^--- kernel\s*$", text)
    hd = {}
    for line in head.splitlines():
        m = re.match(r"\s*([a-z-]+):\s*(.*)$", line)
        if m:
            hd[m.group(1)] = m.group(2).strip()
    if "function" not in hd or hd.get("verdict") not in ("kernels", "none"):
        return None, None, None, [], "the reply needs 'function:' and 'verdict: kernels' or 'verdict: none'"
    ks = []
    for bi, blk in enumerate(blocks):
        k = Kernel()
        k.arrays, k.ints, k.floats, k.finals = [], [], [], []
        k.variant, k.loop, k.guard, k.work, k.min_work, k.code = "sweep", None, "1", None, None, None
        lines = blk.split("\n")
        i = 0
        while i < len(lines):
            line = lines[i]
            i += 1
            if not line.strip():
                continue
            m = re.match(r"([a-z-]+):\s*(.*)$", line)
            if not m:
                return hd["function"], hd["verdict"], hd.get("note", ""), [], "kernel %d: cannot read the line %r" % (bi, line[:60])
            key, v = m.group(1), m.group(2).strip()
            if key == "code":
                k.code = "\n".join(lines[i:]).strip("\n") + "\n"
                break
            if key == "variant": k.variant = v
            elif key == "loop": k.loop = int(v) if v.isdigit() else None
            elif key == "guard": k.guard = v or "1"
            elif key == "array":
                f = split_bars(v)
                if len(f) != 5 or f[1] not in ("in", "out", "inout"):
                    return hd["function"], hd["verdict"], "", [], "kernel %d: array: wants 'name | in/out/inout | element type | address of first element | number of elements'" % bi
                k.arrays.append({"name": f[0], "dir": {"in": "i", "out": "o", "inout": "b"}[f[1]], "type": f[2], "base": f[3], "extent": f[4]})
            elif key == "scratch":
                f = split_bars(v)
                if len(f) != 3:
                    return hd["function"], hd["verdict"], "", [], "kernel %d: scratch: wants 'name | element type | number of elements'" % bi
                k.arrays.append({"name": f[0], "dir": "t", "type": f[1], "base": "0", "extent": f[2]})
            elif key == "ints": k.ints = [x for x in split_bars(v) if x]
            elif key == "floats": k.floats = [x for x in split_bars(v) if x]
            elif key == "finals":
                for x in split_bars(v):
                    if not x:
                        continue
                    mm = re.match(r"([A-Za-z_]\w*)\s*=\s*(.+)$", x)
                    if not mm:
                        return hd["function"], hd["verdict"], "", [], "kernel %d: finals: wants 'counter = expression | ...'" % bi
                    k.finals.append((mm.group(1), mm.group(2)))
            elif key == "work": k.work = v
            elif key == "min-work": k.min_work = v
            elif key == "note": pass
            else:
                return hd["function"], hd["verdict"], "", [], "kernel %d: unknown key %r" % (bi, key)
        if k.loop is None or not k.code or not k.work or not k.min_work or not any(a["dir"] in "ob" for a in k.arrays):
            return hd["function"], hd["verdict"], "", [], "kernel %d: needs loop:, at least one out/inout array:, work:, min-work: and code:" % bi
        try:
            float(k.min_work)
        except ValueError:
            return hd["function"], hd["verdict"], "", [], "kernel %d: min-work must be a number" % bi
        if not re.match(r"[a-z0-9]+$", k.variant):
            return hd["function"], hd["verdict"], "", [], "kernel %d: variant must be one lower-case word" % bi
        ks.append(k)
    if hd["verdict"] == "kernels" and not ks:
        return hd["function"], "kernels", "", [], "verdict: kernels, but no '--- kernel' block"
    if hd["verdict"] == "none" and ks:
        return hd["function"], "none", "", [], "verdict: none, but there is a '--- kernel' block"
    return hd["function"], hd["verdict"], hd.get("note", ""), ks, None


FORBIDDEN = re.compile(r"\b(hipMalloc|malloc|calloc|new|fopen|system|dlopen|printf|hipMemcpy|hipFree|getenv|fork|exec\w*)\s*[(<]|#\s*(include|pragma)\b|__asm|\basm\b")


def kernel_id(u, k):
    h = hashlib.sha1((k.code + repr(k.arrays) + repr(k.ints) + repr(k.floats) + k.guard).encode()).hexdigest()[:8]
    return "%s_%s%d_%s" % (re.sub(r"\W", "_", u.fn), k.variant, k.loop, h)


def local_names(pp_fn):
    """Names declared as parameters or plain locals of the (preprocessed) function whose address is never taken."""
    names = set()
    m = re.search(r"\(", pp_fn)
    if not m:
        return names
    depth, i = 0, m.start()
    while i < len(pp_fn):
        if pp_fn[i] == "(": depth += 1
        elif pp_fn[i] == ")":
            depth -= 1
            if depth == 0:
                break
        i += 1
    params, body = pp_fn[m.start() + 1:i], pp_fn[i + 1:]
    for p in params.split(","):
        mm = re.search(r"([A-Za-z_]\w*)\s*(\[[^\]]*\]\s*)*$", p.strip())
        if mm:
            names.add(mm.group(1))
    ty = r"(?:const\s+|register\s+|unsigned\s+|signed\s+|long\s+|short\s+)*(?:int|long|unsigned|short|char|float|double|size_t|ssize_t)\b"
    for st in re.split(r"[;{}]", body):
        st = st.strip()
        mm = re.match(r"(?:for\s*\(\s*)?(" + ty + r")(.*)$", st, re.S)
        if not mm or "(" in mm.group(2).split("=")[0]:
            continue
        for d in re.split(r",(?![^()]*\))", mm.group(2)):
            dm = re.match(r"\s*([A-Za-z_]\w*)\s*(=.*)?$", d, re.S)
            if dm:
                names.add(dm.group(1))
    return {n for n in names if not re.search(r"&\s*" + re.escape(n) + r"\b(?!\s*\[)", pp_fn)}


INTS = "int: 1, unsigned int: 1, long: 1, unsigned long: 1, long long: 1, unsigned long long: 1, short: 1, unsigned short: 1, default: 0"


CWORDS = {"sizeof", "long", "int", "double", "float", "unsigned", "signed", "size_t", "char", "short", "const", "struct", "_Generic", "default"}


def fields_of(k, kid):
    """What a proposal declares, as stored in the sidecar (JSON) and turned into text per configuration."""
    return {"arrays": k.arrays, "ints": k.ints, "floats": k.floats, "guard": k.guard, "work": k.work,
            "min_work": k.min_work, "finals": [list(f) for f in k.finals], "lib": "gk_%s.so" % kid}


def texts(u, b, fd):
    """For one configuration: (text gpucc puts in front of the nest, the same for the instrumented
    build, the text after the nest for the instrumented build, guard-only objects).

    Every expression of the proposal is macro-expanded first. Then every plain name that an int,
    a float, an extent, the guard or the work reads, and that is not provably a parameter or local
    of the function whose address is never taken, becomes a guard-only object: the run-time library
    refuses the call when a written array overlaps it."""
    arrs = fd["arrays"]
    raw = ([a["base"] for a in arrs] + [a["extent"] for a in arrs] + fd["ints"] + fd["floats"] + [fd["guard"], fd["work"]] + [f[1] for f in fd["finals"]])
    ex = expand(u, b, raw)
    n = len(arrs)
    bases, exts = ex[:n], ex[n:2 * n]
    ints, floats = ex[2 * n:2 * n + len(fd["ints"])], ex[2 * n + len(fd["ints"]):2 * n + len(fd["ints"]) + len(fd["floats"])]
    guard, work = ex[-2 - len(fd["finals"])], ex[-1 - len(fd["finals"])]
    fins = [(f[0], e) for f, e in zip(fd["finals"], ex[len(ex) - len(fd["finals"]):])]
    loc = local_names(b["pp_fn"])
    types = {a["type"] for a in arrs}
    gobj = []
    for e in ints + floats + exts + [guard, work]:
        e2 = re.sub(r"sizeof\s*\(\s*[A-Za-z_]\w*\s*\)", " ", e)            # sizeof(Type) / sizeof(name): no object is read
        e2 = re.sub(r"sizeof\s*\([^()]*(\([^()]*\)[^()]*)*\)", " ", e2)      # nor by sizeof(expression)
        for nm in re.findall(r"(?<![\w.>])[A-Za-z_]\w*(?!\s*\()", e2):
            if nm in CWORDS or nm in loc or nm in gobj or nm in types:
                continue
            gobj.append(nm)
    tests = []
    for a, base in zip(arrs, bases):
        if a["dir"] != "t":
            tests.append("_Generic((%s), %s*: 1, const %s*: 1, default: 0)" % (base, a["type"], a["type"]))
    for e in ints:
        tests.append("_Generic((%s) + 0, %s)" % (e, INTS))
    for e in floats:
        tests.append("_Generic((%s), double: 1, float: 1, default: 0)" % e)
    cnt = len(arrs) + len(gobj)
    ptr = ", ".join(["(void*)(%s)" % x for x in bases] + ["(void*)&(%s)" % g for g in gobj])
    byt = ", ".join(["(long)(%s) * (long)sizeof(%s)" % (x, a["type"]) for a, x in zip(arrs, exts)] + ["(long)sizeof(%s)" % g for g in gobj])
    dirs = "".join(a["dir"] for a in arrs) + "g" * len(gobj)
    iv = ", ".join(["(long)(%s)" % e for e in ints] + ["0"])
    fv = ", ".join(["(double)(%s)" % e for e in floats] + ["0.0"])
    g = "(%s)" % guard + "".join(" && " + t for t in tests)
    decl = ("void* __gk_p[%d] = { %s }; long __gk_b[%d] = { %s }; long __gk_i[%d] = { %s }; double __gk_f[%d] = { %s };"
            % (cnt, ptr, cnt, byt, len(ints) + 1, iv, len(floats) + 1, fv))
    fin = "".join(" %s = (%s);" % f for f in fins)
    mw = repr(float(fd["min_work"]))
    op = ("{ int __gk_ok = 0; if (%s && ((double)(%s) >= %s || gpucc_rt_kernel_force)) { %s "
          "__gk_ok = gpucc_rt_kernel(\"@GKDIR@/%s\", (double)(%s), %s, %d, __gk_p, __gk_b, \"%s\", __gk_i, __gk_f) == 0; } "
          "if (__gk_ok) {%s } else" % (g, work, mw, decl, fd["lib"], work, mw, cnt, dirs, fin))
    sop = ("{ extern int gk_shadow_begin(int, void* const*, const long*, const char*); extern void gk_shadow_end(void); "
           "extern void gk_shadow_final(const char*); int __gk_ok = 0; if (%s) { %s __gk_ok = gk_shadow_begin(%d, __gk_p, __gk_b, \"%s\"); }"
           % (g, decl, cnt, dirs))
    scl = "if (__gk_ok) { gk_shadow_end();%s } }" % "".join(" if (!((%s) == (%s))) gk_shadow_final(\"%s\");" % (f[0], f[1], f[0]) for f in fins)
    return op, sop, scl, gobj


def expand(u, b, parts):
    """Macro-expand pieces of C text as they would be at the end of the unit's source under one
    configuration: the rewrite pastes them into preprocessed text, where no macro is expanded any more."""
    if not parts:
        return []
    src = open(b["w"]).read() + "".join("\n__GK_X__ %s" % t for t in parts) + "\n"
    rc, out, err = run([GCC, "-E", "-P", "-x", "c", "-"] + b["fl"], cwd=u.cwd, env=clean_env(), stdin=src.encode())
    if rc:
        sys.exit("%s: preprocessing failed: %s" % (u.name, err.decode(errors="replace")[-300:]))
    got = out.decode(errors="replace").split("__GK_X__")[1:]
    if len(got) != len(parts):
        sys.exit("%s: internal: macro expansion lost a piece" % u.name)
    return [" ".join(g.split()) for g in got]


def rocm_cmd():
    R = os.environ.get("ROCM")
    if not R:
        return None, None
    cxx = os.path.join(R, "lib", "llvm", "bin", "clang++")
    common = ["--rocm-path=" + R, "--rocm-device-lib-path=" + os.path.join(R, "lib", "llvm", "amdgcn", "bitcode")]
    if TC:
        import glob
        g = sorted(glob.glob(os.path.join(TC, "lib", "gcc", "x86_64-conda-linux-gnu", "*")))
        if g:
            common += ["--gcc-install-dir=" + g[-1], "--sysroot=" + os.path.join(TC, "x86_64-conda-linux-gnu", "sysroot")]
    return cxx, common


def build_kernel(code, out_so, contract="off"):
    """Compile one kernel source into a shared library. Returns an error text or None."""
    cxx, common = rocm_cmd()
    if not cxx or not os.path.exists(cxx):
        return "no ROCm compiler (set ROCM)"
    R = os.environ["ROCM"]
    d = os.path.dirname(out_so)
    os.makedirs(d, exist_ok=True)
    src = out_so[:-3] + ".hip.cpp"
    open(src, "w").write(code)
    obj = out_so[:-3] + ".o"
    arch = os.environ.get("GPU_ARCH", "gfx1100")
    rc, _, err = run([cxx, "-x", "hip", "--offload-arch=" + arch] + common +
                     ["-std=c++17", "-O2", "-ffp-contract=" + contract, "-fPIC", "-I" + os.path.join(HERE, "gk"), "-isystem", os.path.join(R, "include"),
                      "-Wno-everything", "-Werror=return-type", "-c", src, "-o", obj], env=clean_env(), timeout=300)
    if rc:
        return re.sub(r"/[^\s:]*/", "", err.decode(errors="replace"))[-1500:]
    rc, _, err = run([cxx] + common + ["--hip-link", "-shared", obj, "-o", out_so, "-L" + os.path.join(R, "lib"), "-lamdhip64"], env=clean_env(), timeout=300)
    os.remove(obj)
    if rc:
        return err.decode(errors="replace")[-800:]
    return None


def entries_file(path, ents):
    """ents: [(function, id, loop, [ppkeys], open, close or None)]"""
    with open(path, "w") as f:
        f.write("gpucc-profile 1\n[gpu-kernels]\n")
        for fn, kid, loop, keys, op, cl in ents:
            f.write("gpu-kernel x %s id=%s %s nest=%d\n" % (fn, kid, " ".join("ppkey=" + x for x in keys), loop))
            f.write("open %s %s\n" % (kid, op))
            if cl:
                f.write("close %s %s\n" % (kid, cl))


def pp_function_of(u, w, fl):
    """Preprocessed text of the unit's function in the file w compiled with the flags fl."""
    rc, out, err = run([GCC, "-E", "-P"] + fl + [w], cwd=u.cwd, env=clean_env())
    text = out.decode(errors="replace")
    b = ctext.blank(text)
    for f in ctext.functions(b):
        if f.name == u.fn:
            return text[f.start:f.end]
    sys.exit("%s: %s not found after preprocessing" % (u.name, u.fn))


def pp_function(u, cfg, tag):
    """(preprocessed text of the function by gcc, number of loops in it)."""
    w = wrapper(u, cfg, tag)
    rc, out, err = run([GCC, "-E", "-P"] + u.flags + cfg.get("flags", []) + [w], cwd=u.cwd, env=clean_env())
    if rc:
        sys.exit("%s: preprocessing failed: %s" % (u.name, err.decode(errors="replace")[-300:]))
    text = out.decode(errors="replace")
    b = ctext.blank(text)
    for f in ctext.functions(b):
        if f.name == u.fn:
            fn = text[f.start:f.end]
            return text, fn, len(re.findall(r"\b(for|do)\b", ctext.blank(fn)[f.lb - f.start:]))
    sys.exit("%s: %s not found after preprocessing" % (u.name, u.fn))


class Builds:
    """Reference builds of one unit, made once and shared by every proposal: per configuration the
    gcc -O1 build, the gpucc build, their outputs, and the function's hash as gpucc sees it."""

    def __init__(self, u):
        self.u = u
        self.c = {}

    def get(self, ci):
        if ci in self.c:
            return self.c[ci]
        u, cfg = self.u, self.u.configs[ci]
        tag = "c%d" % ci
        w = wrapper(u, cfg, tag)
        fl = u.flags + cfg.get("flags", [])
        r = {"w": w, "fl": fl, "tag": tag}
        r["pp"], r["pp_fn"], r["nloops"] = pp_function(u, cfg, tag)
        exe = u.scratch("ref_%s" % tag)
        rc, _, err = run([GCC, "-O1", "-w", "-ffp-contract=off"] + fl + [w] + u.others + ["-o", exe] + u.libs, cwd=u.cwd, env=clean_env())
        if rc:
            sys.exit("%s: reference build failed: %s" % (u.name, err.decode(errors="replace")[-600:]))
        rc, out, err = harness_run(exe, clean_env())
        r["ref"] = parse_dump(out)
        if rc or r["ref"] is None:
            sys.exit("%s: reference run failed (%d): %s" % (u.name, rc, err.decode(errors="replace")[-300:]))
        # the same under the sanitizers: a case the ORIGINAL does not survive is a harness error
        exe = u.scratch("refsan_%s" % tag)
        rc, _, err = run([SAN_CC, "-O1", "-w", "-ffp-contract=off"] + SAN + fl + [w] + u.others + ["-o", exe] + u.libs, cwd=u.cwd, env=clean_env())
        if rc:
            sys.exit("%s: sanitizer build failed: %s" % (u.name, err.decode(errors="replace")[-600:]))
        rc, out, err = harness_run(exe, clean_env())
        if rc or compare(r["ref"], parse_dump(out)):
            sys.exit("%s: the original fails its own harness under the sanitizers (%d): %s" % (u.name, rc, err.decode(errors="replace")[-800:]))
        # gpucc: the original, and the hash of the function as its preprocessor leaves it
        exe = u.scratch("gref_%s" % tag)
        rc, out, err = gpucc_run(["-fgpu-kernels-keys"] + fl + [w] + u.others + ["-o", exe] + u.libs, cwd=u.cwd)
        m = re.search(r"gpu-kernels: input \d+: fn %s ppkey=([0-9a-f]+) loops=(\d+)" % re.escape(u.fn), err.decode(errors="replace"))
        if rc or not m or not os.path.exists(exe):
            sys.exit("%s: gpucc build of the original failed (%d): %s" % (u.name, rc, err.decode(errors="replace")[-400:]))
        r["ppkey"], gl = m.group(1), int(m.group(2))
        if gl != r["nloops"]:
            sys.exit("%s: gpucc sees %d loops in %s, gcc %d" % (u.name, gl, u.fn, r["nloops"]))
        rc, out, err = harness_run(exe, clean_env())
        r["gref"] = parse_dump(out)
        if rc or r["gref"] is None:
            sys.exit("%s: gpucc build of the original fails its harness (%d)" % (u.name, rc))
        r["gref_vs_ref"] = compare(r["ref"], r["gref"])
        self.c[ci] = r
        return r


GPU_ENV = {"GPUCC_OFFLOAD_KMIN": "1", "GPUCC_OFFLOAD_MIN_FIRST": "1", "GPUCC_OFFLOAD_VERBOSE": "1", "GPUCC_OFFLOAD_POISON": "1"}


def count_lines(log, what, ds_pred):
    return {key: sum(1 for l in lines if what in l) for key, lines in log.items() if ds_pred(key[1])}


def check_kernels(u, ks, builds, log, stats):
    """Verify a set of proposals of one variant together (they are used together). Returns
    (None, [records]) or (rejection text, None)."""
    raw, key, nloops, _ = function_text(u)
    recs = []
    for k in ks:
        if k.loop >= nloops:
            return "no-such-loop: the function has loops 0..%d" % (nloops - 1), None
        m = FORBIDDEN.search(re.sub(r'#include "gpucc_kernel.h"', "", k.code))
        if m:
            return "kernel-rules: the kernel source may not use %r (see the rules: only gpucc_kernel.h, no allocation, no I/O)" % m.group(0).strip(), None
        if "gpucc_kernel_run" not in k.code and "GK_RUN" not in k.code:
            return "kernel-rules: no GK_RUN entry point", None
        k.id = kernel_id(u, k)
        k.so = u.path("gk_%s.so" % k.id)
        err = build_kernel(k.code, u.scratch("k", "gk_%s.so" % k.id))
        if err:
            return "kernel-compile: the ROCm compiler rejects the kernel:\n" + err, None
        log("  kernel %s compiled" % k.id)
        err = build_kernel(k.code, u.scratch("kfast", "gk_%s.so" % k.id), contract="fast")
        k.fast_ok = err is None
    flt = tool_bin()
    rt = ["-L" + RTDIR, "-lgpucc_offload", "-Wl,-rpath," + RTDIR, "-ldl", "-lpthread"]
    kdir = u.scratch("k")
    total_gpu = total_enter = 0
    contraction = None
    for ci in range(len(u.configs)):
        b = builds.get(ci)
        tag = b["tag"]
        if b["nloops"] != nloops:
            return "internal: loop count differs after preprocessing (%d against %d)" % (b["nloops"], nloops), None
        ents, sents = [], []
        for k in ks:
            k.fields = fields_of(k, k.id)
            op, sop, scl, gobj = texts(u, b, k.fields)
            k.gobj = sorted(set(getattr(k, "gobj", [])) | set(gobj))
            k.opens = getattr(k, "opens", []) + [(b["ppkey"], op)]
            ents.append((u.fn, k.id, k.loop, [b["ppkey"]], op.replace("@GKDIR@", kdir), None))
            sents.append((u.fn, k.id, k.loop, [b["ppkey"]], sop, scl))
        ef, sf = u.scratch("ent_%s.txt" % tag), u.scratch("sent_%s.txt" % tag)
        entries_file(ef, ents); entries_file(sf, sents)
        # --- (i) shadow: the original nest, instrumented, under the sanitizers
        rc, out, err = run([flt, "apply", sf, "--any-key"], stdin=b["pp"].encode(), env=clean_env())
        if rc or b"gpu-kernels: %d nest(s)" % len(ks) not in err:
            return "rewrite: the nest could not be wrapped (%s)" % err.decode(errors="replace").strip()[-300:], None
        sc = u.scratch("shadow_%s.c" % tag)
        open(sc, "wb").write(out)
        exe = u.scratch("shadow_%s" % tag)
        rc, _, err = run([SAN_CC, "-O1", "-w", "-ffp-contract=off"] + SAN + [sc, os.path.join(HERE, "gk", "gk_shadow.c")] + u.others + b["fl"] + ["-o", exe] + u.libs, cwd=u.cwd, env=clean_env())
        if rc:
            e = "\n".join(l for l in err.decode(errors="replace").splitlines() if "error" in l)[:900]
            return "guard-compile: the guard, an extent, a scalar or a final value does not compile in the function (the names must be visible at the loop):\n" + re.sub(r"/[^\s:]*/", "", e), None
        rc, out, err = harness_run(exe, clean_env())
        etxt = err.decode(errors="replace")
        slog = case_log(err)
        if rc:
            where = ""
            for key2, lines in slog.items():
                if any("ERROR: AddressSanitizer" in l or "FAIL" in l or "runtime error" in l for l in lines):
                    where = " (case %d: %s; data set %s)" % (key2[0], u.configs[ci]["cases"][key2[0]], DATASETS[key2[1]])
                    break
            m = re.search(r"gk-shadow: FAIL (.*)", etxt)
            if m:
                return "shadow: %s%s" % (m.group(1), where), None
            m = re.search(r"ERROR: AddressSanitizer: (\S+).*?\n(READ|WRITE) of size (\d+)", etxt, re.S)
            if m:
                return ("shadow-range: the original nest makes a %s of %s bytes outside the arrays and extents the proposal declares%s. "
                        "Every byte the nest reads or writes must lie in a declared array." % (m.group(2), m.group(3), where)), None
            return "shadow: the instrumented original stopped with status %d%s: %s" % (rc, where, etxt[-300:]), None
        d = compare(b["ref"], parse_dump(out))
        if d:
            return ("shadow-out: with every 'out' array filled with a pattern before the nest, the original nest gives a different result (%s). "
                    "An 'out' array must be written completely by the nest and never read before it is written; otherwise declare it inout." % d), None
        enters = count_lines(slog, "gk-shadow: enter", lambda ds: True)
        notes = sorted(set(l for lines in slog.values() for l in lines if "gk-shadow: note" in l))
        stats["shadow_cases"] += len(slog)
        # --- (ii)-(iv) the kernel on the GPU, in a gcc build of the rewritten text; three runs
        rc, out, err = run([flt, "apply", ef, "--any-key"], stdin=b["pp"].encode(), env=clean_env())
        gc_ = u.scratch("gk_%s.c" % tag)
        open(gc_, "wb").write(out)
        exe = u.scratch("gk_%s" % tag)
        rc, _, err = run([GCC, "-O1", "-w", "-ffp-contract=off", gc_] + u.others + b["fl"] + ["-o", exe] + u.libs + rt, cwd=u.cwd, env=clean_env())
        if rc:
            return "internal: rewritten text does not compile: " + err.decode(errors="replace")[-400:], None
        first = None
        for rep in range(3):
            rc, out, err = harness_run(exe, clean_env(GPU_ENV), gpu=True)
            got = parse_dump(out)
            if rc or got is None:
                return "gpu-run: the program stopped with status %d on the GPU path: %s" % (rc, err.decode(errors="replace")[-300:]), None
            glog = case_log(err)
            if rep == 0:
                first = out
                d = compare(b["ref"], got)
                if d:
                    return "diff: the kernel's results differ from the original loop's (gcc -O1, no contraction): " + d, None
                ran = count_lines(glog, "ran on the GPU", lambda ds: True)
                refused = sorted(set(l.split(": ")[-1] for lines in glog.values() for l in lines if "gpucc-offload: kernel" in l and "ran on the GPU" not in l and "timing" not in l))
                # The instrumented run makes the run-time library's overlap test itself and does not "enter"
                # a nest whose arrays overlap, so its count is the expected one on every data set.
                for key2 in sorted(set(enters) | set(ran)):
                    if ran.get(key2, 0) != enters.get(key2, 0) and key2[1] == 3 and ran.get(key2, 0) > enters.get(key2, 0):
                        return "overlap: a call with overlapping arrays ran on the GPU", None
                    if ran.get(key2, 0) != enters.get(key2, 0):
                        return ("gpu-count: case %d (%s), data set %s: the guard held %d time(s) but the kernel ran %d time(s) (refusals: %s)"
                                % (key2[0], u.configs[ci]["cases"][key2[0]], DATASETS[key2[1]], enters.get(key2, 0), ran.get(key2, 0), ", ".join(refused) or "none")), None
                total_gpu += sum(ran.values()); total_enter += sum(enters.values())
                stats["gpu_runs"] += sum(ran.values())
                stats["overlap_refusals"] += sum(1 for lines in glog.values() for l in lines if "arrays overlap" in l)
            elif out != first:
                return "determinism: run %d of the same program gives different bytes than run 1 (%s)" % (rep + 1, compare(parse_dump(first), got, exact=True)), None
        # --- FP contraction on: reported, not judged
        if all(k.fast_ok for k in ks):
            rc, out, err = harness_run(exe, clean_env(dict(GPU_ENV, GPUCC_OFFLOAD_KERNEL_DIR=u.scratch("kfast"))), gpu=True)
            d = compare(b["ref"], parse_dump(out)) if rc == 0 else "run failed"
            if d and not contraction:
                contraction = d
        # --- (v) the real thing: gpucc with the sidecar; GPU path, then the three fallbacks
        hints = u.scratch("try_%s.gpucc-hints" % tag)
        entries_file(hints, [(u.fn, k.id, k.loop, [b["ppkey"]], k.opens[-1][1].replace("@GKDIR@", kdir), None) for k in ks])
        exe = u.scratch("gpucc_%s" % tag)
        if os.path.exists(exe):
            os.remove(exe)
        rc, out, err = gpucc_run(["-fgpu-offload-report", "-fgpu-kernels=" + hints] + b["fl"] + [b["w"]] + u.others + ["-o", exe] + u.libs, cwd=u.cwd)
        e = err.decode(errors="replace")
        if rc or not os.path.exists(exe) or len(re.findall(r"gpu-kernels: input \d+: kernel ", e)) != len(ks):
            return "gpucc: gpucc does not compile the rewritten function (%d): %s" % (rc, "\n".join(l for l in e.splitlines() if "error" in l or "gpu-kernels" in l)[-500:]), None
        rc, out, err = harness_run(exe, clean_env(GPU_ENV), gpu=True)
        got = parse_dump(out)
        if rc or compare(b["gref"], got):
            return "diff-gpucc: built by gpucc, the GPU path differs from gpucc's own code for the original: %s" % (compare(b["gref"], got) if rc == 0 else "status %d" % rc), None
        ran = sum(count_lines(case_log(err), "ran on the GPU", lambda ds: True).values())
        want = sum(enters.values())
        if ran != want:
            return "gpu-count-gpucc: built by gpucc the kernel ran %d time(s), expected %d" % (ran, want), None
        for name, env in (("GPUCC_OFFLOAD=0", {"GPUCC_OFFLOAD": "0"}), ("no GPU device", {"HIP_VISIBLE_DEVICES": "63"}),
                          ("kernel library missing", {"GPUCC_OFFLOAD_KERNEL_DIR": "/nonexistent"})):
            rc, out, err = harness_run(exe, clean_env(dict(GPU_ENV, **env)), gpu=True)
            # (not byte for byte: the nest in the else branch is compiled in other surroundings than the
            # original's, and which operand's NaN an x86 addition passes on depends on register choices)
            if rc or compare(b["gref"], parse_dump(out)) or b"ran on the GPU" in err:
                return "fallback: with %s the program does not give exactly the original's results" % name, None
            stats["fallback_runs"] += 1
        log("  config %d (%s): shadow ok (%d nest runs checked), GPU = original on %d cases x 3 runs, gpucc build ok, 3 fallbacks ok"
            % (ci, " ".join(u.configs[ci].get("flags", [])), sum(enters.values()), len(b["ref"]) // max(1, len(u.arrays))))
        for k in ks:
            k.notes = notes
    if total_gpu == 0:
        return "never-ran: the guard is false, or the run-time library refuses, in every test case: nothing was verified", None
    for k in ks:
        shutil.copy(u.scratch("k", "gk_%s.so" % k.id), k.so)
        recs.append({"id": k.id, "variant": k.variant, "loop": k.loop, "key": key, "opens": k.opens, "fields": k.fields, "guard": k.guard,
                     "arrays": k.arrays, "ints": k.ints, "floats": k.floats, "finals": k.finals, "work": k.work, "min_work": k.min_work,
                     "code": k.code, "guard_objects": k.gobj, "contraction": contraction, "notes": k.notes,
                     "gpu_runs": total_gpu})
    return None, recs


# ---------------------------------------------------------------- sidecar

def hints_path(u, variant=None):
    return u.path(u.src_base() + (".%s" % variant if variant else "") + ".gpucc-hints")


def open_lines(f, u, kid, loop, opens):
    """The lines gpucc reads: one entry per distinct expanded text, with the hashes of the configurations that share it."""
    groups = []
    for key, text in opens:
        for g in groups:
            if g[1] == text:
                if key not in g[0]:
                    g[0].append(key)
                break
        else:
            groups.append(([key], text))
    for i, (keys, text) in enumerate(groups):
        f.write("gpu-kernel %s %s id=%s.%d %s nest=%d\n" % (u.src_base(), u.fn, kid, i + 1, " ".join("ppkey=" + k for k in keys), loop))
        f.write("open %s.%d %s\n" % (kid, i + 1, text))


def write_hints(path, u, recs, attempts):
    with open(path, "w") as f:
        f.write("gpucc-profile 1\n[gpu-kernels]\n")
        for r in recs:
            f.write("kernel %s %s id=%s key=%s nest=%d variant=%s attempts=%d lib=gk_%s.so "
                    "checks=shadow-asan,diff-gcc,diff-gpucc,overlap,determinism,fallback\n"
                    % (u.src_base(), u.fn, r["id"], r["key"], r["loop"], r["variant"], attempts, r["id"]))
            for a in r["arrays"]:
                f.write("array %s %s | %s | %s | %s | %s\n" % (r["id"], a["name"], {"i": "in", "o": "out", "b": "inout", "t": "scratch"}[a["dir"]], a["type"], a["base"], a["extent"]))
            f.write("scalars %s ints: %s ; floats: %s ; guard-objects: %s\n" % (r["id"], " | ".join(r["ints"]), " | ".join(r["floats"]), " | ".join(r["guard_objects"])))
            f.write("guard %s %s\n" % (r["id"], r["guard"]))
            f.write("work %s %s min %s\n" % (r["id"], r["work"], r["min_work"]))
            f.write("fields %s %s\n" % (r["id"], json.dumps(r["fields"], sort_keys=True)))
            for line in r["code"].rstrip("\n").split("\n"):
                f.write("| %s\n" % line)
            open_lines(f, u, r["id"], r["loop"], r["opens"])


def read_hints(path):
    """The kernels of a sidecar: [{id, func, nest, lib, code, template, opens: [(ppkey, text)]}]"""
    out, cur, by_open = [], None, {}
    if not os.path.exists(path):
        return out
    for line in open(path):
        line = line.rstrip("\n")
        w = line.split()
        if line.startswith("kernel "):
            cur = {"func": w[2], "code": [], "opens": [], "extra": []}
            for x in w[3:]:
                kk, v = x.split("=", 1)
                cur[kk] = v
            out.append(cur)
        elif line.startswith("gpu-kernel "):
            kid = [x[3:] for x in w if x.startswith("id=")][0]
            by_open[kid] = (next(c for c in out if c["id"] == kid.rsplit(".", 1)[0]), [x[6:] for x in w if x.startswith("ppkey=")])
        elif line.startswith("open "):
            c, keys = by_open[w[1]]
            c["opens"] += [(k, line.split(" ", 2)[2]) for k in keys]
        elif line.startswith("fields ") and cur is not None:
            cur["fields"] = json.loads(line.split(" ", 2)[2])
        elif line.startswith("| ") and cur is not None:
            cur["code"].append(line[2:])
        elif line == "|" and cur is not None:
            cur["code"].append("")
        elif cur is not None and w and w[0] in ("array", "scalars", "guard", "work"):
            cur["extra"].append(line)
    for c in out:
        c["code"] = "\n".join(c["code"]) + "\n"
    return out


def rewrite_hints(path, u, kernels):
    """Write a sidecar back from read_hints records (after a configuration was added)."""
    with open(path, "w") as f:
        f.write("gpucc-profile 1\n[gpu-kernels]\n")
        for c in kernels:
            f.write("kernel %s %s %s\n" % (u.src_base(), c["func"], " ".join("%s=%s" % (k, c[k]) for k in ("id", "key", "nest", "variant", "attempts", "lib", "checks"))))
            for line in c["extra"]:
                f.write(line + "\n")
            f.write("fields %s %s\n" % (c["id"], json.dumps(c["fields"], sort_keys=True)))
            for line in c["code"].rstrip("\n").split("\n"):
                f.write("| %s\n" % line)
            open_lines(f, u, c["id"], int(c["nest"]), c["opens"])


# ---------------------------------------------------------------- commands

def catalogue():
    return open(os.path.join(HERE, "gk", "catalogue-gpu.md")).read()


def prompt_text(u, retry=None):
    raw, key, nloops, marked = function_text(u)
    cfg = u.configs[0]
    _, pp_fn, _ = pp_function(u, cfg, "c0")
    arr = "\n".join("    %s %s[%s]" % (a["type"], a["name"], a["count"]) for a in u.arrays)
    cases = "\n".join("    %s   %s" % (" ".join(c.get("flags", [])), "  /  ".join(c["cases"])) for c in u.configs)
    t = [catalogue(), "\n## The function\n\nFile `%s`, function `%s`. Its loops (`for` and `do`) are numbered in source order:\n\n```c\n%s\n```\n" % (u.src, u.fn, marked.strip()),
         "The same function after preprocessing with `%s`:\n\n```c\n%s\n```\n" % (" ".join(cfg.get("flags", [])) or "(no flags)", pp_fn.strip()),
         "## How a proposal will be tested\n\nThe harness allocates\n\n%s\n\nfills them (random values; all 1.5; random with NaN, infinities, denormals, "
         "signed zeros and huge values mixed in%s), and calls\n\n    %s\n\nfor these configurations and cases:\n\n%s\n"
         % (arr, "; and once more with arrays overlapping" if u.d.get("overlap") else "", u.d["call"], cases)]
    if u.d.get("hint"):
        t.append("\nNote from the unit description: %s\n" % u.d["hint"])
    if retry:
        t.append("\n## Your previous reply was rejected\n\n%s\n\nAnswer again in the same format (the complete reply, not a patch).\n" % retry)
    return "\n".join(t)


def cmd_prompts(a):
    for u in load_units(a.units, a.names):
        os.makedirs(u.path("prompts"), exist_ok=True)
        open(u.path("prompts", u.fn + ".txt"), "w").write(prompt_text(u))
        print("%s: prompts/%s.txt" % (u.name, u.fn))


def cmd_ask(a):
    sys.path.insert(0, os.path.join(REPO, "scripts", "llmq"))
    import llm_client
    for u in load_units(a.units, a.names):
        os.makedirs(u.path("replies"), exist_ok=True)
        n = 1
        while os.path.exists(u.path("replies", "%s.%d.txt" % (u.fn, n))):
            n += 1
        if n > MAX_ATTEMPTS or (n > 1 and not os.path.exists(u.path("prompts", "%s.retry%d.txt" % (u.fn, n)))):
            continue
        p = u.path("prompts", u.fn + (".retry%d.txt" % n if n > 1 else ".txt"))
        text, info = llm_client.chat(a.endpoint, a.model, open(p).read())
        open(u.path("replies", "%s.%d.txt" % (u.fn, n)), "w").write(text)
        print("%s: reply %d (%.0f s)" % (u.name, n, info.get("seconds", 0)))


def check_one(u, reply_path, builds, log, stats):
    """Returns (status, by-variant {variant: recs}, rejection text)."""
    fn, verdict, note, ks, perr = parse_reply(open(reply_path).read())
    if perr:
        return "rejected", {}, "parse: " + perr
    if fn != u.fn:
        return "rejected", {}, "parse: the reply is for function %r, the prompt was for %r" % (fn, u.fn)
    if verdict == "none":
        return "none", {}, None
    by = {}
    for k in ks:
        by.setdefault(k.variant, []).append(k)
    acc, rej = {}, []
    for v, group in by.items():
        if len(set(k.loop for k in group)) != len(group):
            rej.append("variant %s: two kernels for the same loop" % v)
            continue
        log(" variant %s: %d kernel(s), loops %s" % (v, len(group), ",".join(str(k.loop) for k in group)))
        stats["proposals"] += len(group)
        err, recs = check_kernels(u, group, builds, log, stats)
        if err:
            rej.append("variant %s: %s" % (v, err))
            log("  REJECTED: " + err.split("\n")[0][:300])
        else:
            acc[v] = recs
            stats["accepted"] += len(group)
    if rej:
        return "rejected", acc, "\n\n".join(rej)
    return "accepted", acc, None


def new_stats():
    return {"proposals": 0, "accepted": 0, "shadow_cases": 0, "gpu_runs": 0, "overlap_refusals": 0, "fallback_runs": 0}


def cmd_check(a):
    summary = []
    for u in load_units(a.units, a.names):
        os.makedirs(u.path("replies"), exist_ok=True)
        builds = Builds(u)
        res = {"unit": u.name, "function": u.fn, "attempts": [], "status": "no reply", "stats": new_stats()}
        final_acc = {}
        for n in range(1, MAX_ATTEMPTS + 1):
            rp = u.path("replies", "%s.%d.txt" % (u.fn, n))
            if not os.path.exists(rp):
                break
            vp = rp[:-4] + ".verdict"
            print("%s: reply %d" % (u.name, n), flush=True)
            lines = []
            def log(s):
                print(s, flush=True); lines.append(s)
            try:
                status, acc, why = check_one(u, rp, builds, log, res["stats"])
            except SystemExit as e:   # the unit's own harness or reference build is broken: not a verdict on the reply
                print("HARNESS ERROR %s" % e, flush=True)
                res["status"] = "harness error"
                break
            open(vp, "w").write("%s\n%s\n%s" % (status, "\n".join(lines), ("\n" + why + "\n") if why else ""))
            res["attempts"].append({"n": n, "status": status, "why": why, "accepted_variants": sorted(acc)})
            res["status"] = status
            for v, recs in acc.items():
                final_acc[v] = (recs, n)
            if status != "rejected":
                break
            if n < MAX_ATTEMPTS:
                keep = ""
                if acc:
                    keep = "\n\n(The variant(s) %s of that reply passed every check and are kept; you may repeat them unchanged or leave them out.)" % ", ".join(sorted(acc))
                open(u.path("prompts", "%s.retry%d.txt" % (u.fn, n + 1)), "w").write(prompt_text(u, retry=why + keep))
        # sidecars: the time-loop variant is the default when it was verified
        for p in [hints_path(u)] + [hints_path(u, v) for v in ("sweep", "timeloop")]:
            if os.path.exists(p):
                os.remove(p)
        if final_acc:
            order = sorted(final_acc, key=lambda v: (v != "timeloop", v))
            write_hints(hints_path(u), u, final_acc[order[0]][0], final_acc[order[0]][1])
            for v in order[1:]:
                write_hints(hints_path(u, v), u, final_acc[v][0], final_acc[v][1])
            os.makedirs(u.path("kernels"), exist_ok=True)
            for v in order:
                for r in final_acc[v][0]:
                    open(u.path("kernels", r["id"] + ".hip.cpp"), "w").write(r["code"])
            res["variants"] = {v: {"attempt": final_acc[v][1], "kernels": [{kk: r[kk] for kk in ("id", "loop", "guard", "min_work", "contraction", "notes", "guard_objects", "gpu_runs")} for r in final_acc[v][0]]} for v in order}
            res["default_variant"] = order[0]
        json.dump(res, open(u.path("check.json"), "w"), indent=1)
        summary.append(res)
        print("%s: %s%s" % (u.name, res["status"], (" (" + ", ".join(sorted(final_acc)) + ")") if final_acc else ""), flush=True)
    return summary


def cmd_controls(a):
    """Every reply under <unit>/controls/ is a planted wrong proposal: it must be rejected."""
    bad = 0
    out = []
    for u in load_units(a.units, a.names):
        d = u.path("controls")
        if not os.path.isdir(d):
            continue
        builds = Builds(u)
        for f in sorted(os.listdir(d)):
            if not f.endswith(".txt"):
                continue
            lines = []
            status, acc, why = check_one(u, os.path.join(d, f), builds, lines.append, new_stats())
            caught = status == "rejected" and not acc
            bad += not caught
            first = (why or "").split("\n")[0]
            open(os.path.join(d, f[:-4] + ".verdict"), "w").write("%s\n%s\n" % ("rejected (as it must be)" if caught else "ACCEPTED: THE CHECKS MISSED IT", why or ""))
            out.append({"unit": u.name, "control": f[:-4], "caught": caught, "by": first.split(":")[1].strip() if first.count(":") else first, "why": first})
            print("%s  %s/%s: %s" % ("caught" if caught else "MISSED", u.name, f[:-4], first[:200]), flush=True)
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(a.units)), "controls.json"), "w"), indent=1)
    print("controls: %d, missed: %d" % (len(out), bad))
    return 1 if bad else 0


def cmd_build(a):
    rc = 0
    for u in load_units(a.units, a.names):
        for p in [hints_path(u), hints_path(u, "sweep"), hints_path(u, "timeloop")]:
            for e in read_hints(p):
                so = u.path(e["lib"])
                if os.path.exists(so) and not a.force:
                    continue
                err = build_kernel(e["code"], u.scratch("k", e["lib"]))
                if err:
                    print("%s: %s: %s" % (u.name, e["id"], err)); rc = 1
                else:
                    shutil.copy(u.scratch("k", e["lib"]), so)
                    print("%s: built %s" % (u.name, e["lib"]))
    return rc


def cmd_addkey(a):
    """One more preprocessor configuration for a verified unit: the hash gpucc computes under the given
    flags is added to the unit's sidecars after the unit's first configuration's cases, rebuilt with
    those flags, give the original's results on the GPU path (gcc and gpucc builds)."""
    u = load_units(a.units, [a.unit])[0]
    cfg = {"flags": a.flags, "cases": a.case or u.configs[0]["cases"]}
    u.configs = [cfg]
    b = Builds(u).get(0)
    rt = ["-L" + RTDIR, "-lgpucc_offload", "-Wl,-rpath," + RTDIR, "-ldl", "-lpthread"]
    done = 0
    for p in [hints_path(u), hints_path(u, "sweep"), hints_path(u, "timeloop")]:
        ents = read_hints(p)
        if not ents:
            continue
        if any(e["key"] != function_text(u)[1] for e in ents):
            print("%s: %s is stale: the function's source has changed" % (u.name, os.path.basename(p))); return 1
        # this configuration's hash and the texts expanded under it, tried from a scratch copy first
        new = [texts(u, b, e["fields"])[0] for e in ents]
        trial = u.scratch("addkey.gpucc-hints")
        entries_file(trial, [(u.fn, e["id"], int(e["nest"]), [b["ppkey"]], t.replace("@GKDIR@", u.dir), None) for e, t in zip(ents, new)])
        exe = u.scratch("addkey_exe")
        rc, out, err = gpucc_run(["-fgpu-offload-report", "-fgpu-kernels=" + trial] + b["fl"] + [b["w"]] + u.others + ["-o", exe] + u.libs, cwd=u.cwd)
        if rc or len(re.findall(r"gpu-kernels: input \d+: kernel ", err.decode(errors="replace"))) != len(ents):
            print("%s: %s: gpucc did not apply every entry under these flags" % (u.name, os.path.basename(p))); return 1
        rc, out, err = harness_run(exe, clean_env(GPU_ENV), gpu=True)
        d = compare(b["gref"], parse_dump(out)) if rc == 0 else "status %d" % rc
        if d or b"ran on the GPU" not in err:
            print("%s: %s: NOT added: %s" % (u.name, os.path.basename(p), d or "the kernel never ran")); return 1
        for e, t in zip(ents, new):
            if (b["ppkey"], t) not in e["opens"]:
                e["opens"].append((b["ppkey"], t))
        rewrite_hints(p, u, ents)
        done += 1
        print("%s: %s: ppkey=%s added (%s)" % (u.name, os.path.basename(p), b["ppkey"], " ".join(a.flags)))
    return 0 if done else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("prompts", "check", "controls", "build", "ask"):
        p = sub.add_parser(name)
        p.add_argument("units")
        p.add_argument("names", nargs="*")
        if name == "ask":
            p.add_argument("--endpoint", required=True); p.add_argument("--model", required=True)
        if name == "build":
            p.add_argument("--force", action="store_true")
    p = sub.add_parser("addkey")
    p.add_argument("units"); p.add_argument("unit"); p.add_argument("--case", action="append"); p.add_argument("flags", nargs="*")
    a = ap.parse_args()
    os.makedirs(TMP, exist_ok=True)
    r = {"prompts": cmd_prompts, "ask": cmd_ask, "check": cmd_check, "controls": cmd_controls, "build": cmd_build, "addkey": cmd_addkey}[a.cmd](a)
    sys.exit(r if isinstance(r, int) else 0)


if __name__ == "__main__":
    main()
