#!/usr/bin/env python3
"""The facts about one unit (the format is described in system.txt): may its items run in any order, and from which size does the GPU win?
    measure.py UNIT.txt [--no-gpu]        prints the record as JSON
LEGAL is evidence, not proof: for these inputs and sizes the items, run forward, backward, shuffled and in lanes, give the bits of the function as it was
written, and no item touches what another one of the same step writes. WORTH IT is measured: function (gcc -O3) against copies + kernels, same bits.
Nothing goes to the GPU that did not run with checks on the CPU first, same size, same input; there it runs with index checks and a step limit once more
before the timed runs; one at a time under the GPU lock, in a sandbox without network; a fault in the kernel log raises Fault."""
import glob, json, math, os, re, shutil, subprocess, sys, tempfile, time
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.environ.get("NEMOTEST", os.path.join(REPO, "..", "nemotest", "scripts", "nemotest")))
import nemotest as N
import auto
N.JOBS.n = 2; N.REPO = REPO                                                        # own places for compilers and programs, not nemotest's
ROCM = os.environ.get("ROCM", ""); CXX = ROCM + "/lib/llvm/bin/clang++"; WARN = ["uninitialized", "maybe-uninitialized", "return-type", "array-bounds", "overflow", "div-by-zero", "stringop-overflow", "aggressive-loop-optimizations"]
TC = os.environ.get("TOOLCHAIN"); GXX = shutil.which("g++") or (TC and TC + "/bin/x86_64-conda-linux-gnu-g++") or "g++"
TCF = ["--gcc-install-dir=" + sorted(glob.glob(TC + "/lib/gcc/x86_64-conda-linux-gnu/*"))[-1], "--sysroot=" + TC + "/x86_64-conda-linux-gnu/sysroot"] if TC else []
INEXACT = re.compile(r"\b(exp|log|sin|cos|tan|pow|atan|atan2|asin|acos|sinh|cosh|tanh|exp2|log2|log10|expm1|log1p|cbrt|hypot|erf|erfc|tgamma|lgamma)f?\s*\(")
BASIC = re.compile(r"(?:const\s+)?(?:(?:unsigned|signed)\s+)?(?:char|short|int|long|long long|float|double|bool|_Bool|unsigned|signed|size_t|u?int(?:8|16|32|64)_t)(?:\s+(?:int|long|char))*$")


class Bad(Exception): pass
class Fault(Exception): pass


def parse(text):
    """The sections of a unit."""
    u = dict(types="", function="", data="", call="", finish="", rounds="1", steps=[]); cur = None; buf = []
    def flush():
        if cur is None: return
        t = "\n".join(buf).strip("\n")
        if cur[0] == "step": u["steps"].append((cur[1] or "", t))
        elif cur[0] == "rounds": u["rounds"] = cur[1] or t.strip() or "1"
        else: u[cur[0]] = t
    for l in text.splitlines():
        m = re.match(r"\s*//\s*=+\s*(types|function|data|call|finish|rounds|step)\b\s*\d*\s*:?\s*(.*?)\s*=*\s*$", l)
        if m: flush(); cur, buf = (m[1], m[2]), []
        else: buf.append(l)
    flush()
    for k in ("function", "data", "call"):
        if not u[k].strip(): raise Bad("no section " + k)
    if not u["steps"]: raise Bad("no step")
    u["size"] = None; u["scalars"], u["arrays"] = [], []
    for l in N.strip_c(u["data"]).splitlines():
        l = l.strip()
        if not l: continue
        m = re.match(r"size\s*[:=]\s*(\d+)\s*;?$", l)
        if m: u["size"] = int(m[1]); continue
        m = re.match(r"(extra\s+)?((?:const\s+)?[A-Za-z_][\w\s]*?[\s*]+)([A-Za-z_]\w*)\s*\[([^\[\]]*(?:\[[^\[\]]*\][^\[\]]*)*)\]\s*(?:=\s*(.*?))?\s*;?$", l)
        if m:
            t = re.sub(r"^const\s+", "", m[2]).strip()
            u["arrays"].append(dict(type=t, name=m[3], count=m[4].strip(), init=m[5] or "0", kind=2 if "*" in t else 1 if m[1] else 0)); continue
        m = re.match(r"((?:const\s+)?[A-Za-z_][\w\s]*?)\s+([A-Za-z_]\w*)\s*=\s*(.*?)\s*;?$", l)
        if m and m[2] != "n": u["scalars"].append((re.sub(r"^const\s+", "", m[1]), m[2], m[3])); continue
        if m and m[2] == "n": continue
        raise Bad("data line not understood: " + l[:80])
    if ({x for _, x, _ in u["scalars"]} | {a["name"] for a in u["arrays"]}) & set("inrkp"): raise Bad("data: a name that is taken")
    if not u["size"]: raise Bad("no size")
    if not u["arrays"] or len(u["arrays"]) > 39: raise Bad("number of arrays")
    return u


def fills(a):
    e = re.sub(r"\brndi\s*\(", "gd_rndi(", re.sub(r"\brnd\s*\(", "gd_rnd(", a["init"]))
    if a["init"].startswith("{"):
        if BASIC.match(a["type"]): return "{ static const %s gd_t[] = %s; for (long k = 0; k < gd_c; k++) %s[k] = k < (long)(sizeof gd_t / sizeof *gd_t) ? gd_t[k] : 0; }" % (a["type"], e, a["name"])
        return "for (long k = 0; k < gd_c; k++) %s[k] = (%s)%s;" % (a["name"], a["type"], e)
    if a["init"] == "0": return "memset(%s, 0, gd_c * sizeof *%s);" % (a["name"], a["name"])
    return "memset(%s, 0, gd_c * sizeof *%s); for (long k = 0; k < gd_c; k++) %s[k] = %s;" % (a["name"], a["name"], a["name"], e)


def write(u, w):
    A = u["arrays"]; sc = "".join("const %s %s = %s; (void)%s; " % (t, x, e, x) for t, x, e in u["scalars"]); ty = [a["type"] for a in A]
    ptr = "".join("%s *%s = (%s *)p[%d]; (void)%s; " % (a["type"], a["name"], a["type"], i, a["name"]) for i, a in enumerate(A))
    inc = "".join("#include <%s.h>\n" % h for h in "assert ctype float limits math stdbool stddef stdint stdio stdlib string".split())
    san = "#ifdef GD_SAN\n#ifdef __cplusplus\nextern \"C\" {\n#endif\nvoid* gd_malloc(size_t); void* gd_calloc(size_t, size_t); void* gd_realloc(void*, size_t); void gd_free(void*);\n#ifdef __cplusplus\n}\n#endif\n#define malloc gd_malloc\n#define calloc gd_calloc\n#define realloc gd_realloc\n#define free gd_free\n#endif\n"
    c = inc + san + u["types"] + "\n" + u["function"] + """
#ifdef __cplusplus
extern "C" {
#endif
static unsigned long gd_s;
static unsigned long gd_next(void) { gd_s ^= gd_s >> 12; gd_s ^= gd_s << 25; gd_s ^= gd_s >> 27; return gd_s * 2685821657736338717ul; }
static inline double gd_rnd(void) { return (double)(gd_next() >> 11) * 0x1p-53; }
static inline long gd_rndi(long m) { return m > 0 ? (long)((gd_next() >> 1) %% (unsigned long)m) : 0; }
int gd_arrays(void) { return %d; }
const char* gd_name(int k) { static const char* const t[] = {%s}; return t[k]; }
long gd_rounds(long n) { %s return %s; }
void gd_sizes(long n, long* gd_count, long* gd_size, long* gd_align, int* gd_kind) { %s %s }
void gd_fill(long n, unsigned long gd_seed, void** p) { %s %s gd_s = gd_seed * 0x9e3779b97f4a7c15ul + 1; %s }
void gd_call(long n, void** p) { %s %s {
%s
} }
void gd_finish(long n, void** p) { %s %s {
%s
} }
#ifdef __cplusplus
}
#endif
""" % (len(A), ", ".join('"%s"' % a["name"] for a in A), sc, u["rounds"], sc,
       " ".join("gd_count[%d] = (long)(%s); gd_size[%d] = sizeof(%s); gd_align[%d] = _Alignof(%s); gd_kind[%d] = %d;" % (i, a["count"], i, a["type"], i, a["type"], i, a["kind"]) for i, a in enumerate(A)),
       sc, ptr, " ".join("{ const long gd_c = (long)(%s); %s }" % (a["count"], fills(a)) for a in A), sc, ptr, u["call"], sc, ptr, u["finish"])
    h = inc + "#include <math.h>\n" + u["types"] + """
#ifdef __cplusplus
extern "C" {
#endif
unsigned long gd_hash(long n, void** p, int gd_k) { %s %s unsigned long gd_h = 1469598103934665603ul; const unsigned char* gd_b = 0; long gd_m = 0; switch (gd_k) { %s }
  long gd_i = 0; for (; gd_i + 8 <= gd_m; gd_i += 8) { unsigned long gd_x; memcpy(&gd_x, gd_b + gd_i, 8); gd_h = (gd_h ^ gd_x) * 0x9e3779b97f4a7c15ul; gd_h ^= gd_h >> 29; } for (; gd_i < gd_m; gd_i++) gd_h = (gd_h ^ gd_b[gd_i]) * 1099511628211ul; return gd_h; }
#ifdef __cplusplus
}
#endif
""" % (sc, ptr,
       # not a number is one value here (its sign differs between the processors), and the holes of a structure are cleared
       " ".join("case %d: gd_m = (long)(%s); %s gd_m *= sizeof(%s); gd_b = (const unsigned char*)%s; break;" % (i, a["count"],
           "for (long k = 0; k < gd_m; k++) if (%s[k] != %s[k]) %s[k] = (%s)NAN;" % (a["name"], a["name"], a["name"], a["type"]) if a["type"] in ("float", "double") else "" if BASIC.match(a["type"]) or a["kind"] == 2 else "for (long k = 0; k < gd_m; k++) __builtin_clear_padding(&%s[k]);" % a["name"], a["type"], a["name"]) for i, a in enumerate(A)))
    open(w + "/unit.c", "w").write("#ifdef __cplusplus\n#define _Alignof alignof\n#define restrict __restrict\n#endif\n" + c)
    open(w + "/hash.c", "w").write("#ifdef __cplusplus\n#define _Alignof alignof\n#define restrict __restrict\n#endif\n" + h)
    def steps(checked, dev):
        pro = sc + "".join(("const Pc<%s> %s = {(%s*)G.p[%d], G.c[%d], G.err}; (void)%s; " % (a["type"], a["name"], a["type"], i, i, a["name"]) if checked else "%s* const %s = (%s*)G.p[%d]; (void)%s; " % (a["type"], a["name"], a["type"], i, a["name"])) for i, a in enumerate(A) if a["kind"] != 2)
        o = ""
        if checked and dev: o = "#define for(...) for (__VA_ARGS__) if (--gd_fuel < 0) break; else\n#define while(...) while (--gd_fuel >= 0 && (__VA_ARGS__))\n"
        for i, (_, b) in enumerate(u["steps"]): o += "HD static inline void step%d(const long i, const long r, const long n, const Ctx& G, long& gd_fuel) { (void)i; (void)r; %s\n{\n%s\n} }\n" % (i, pro, b)
        return o + ("#undef for\n#undef while\n" if checked and dev else "")
    mac = '#define ADD(a, v) gd_add(&(a), v)\n#define MIN(a, v) gd_min(&(a), v)\n#define MAX(a, v) gd_max(&(a), v)\n'
    und = "#undef ADD\n#undef MIN\n#undef MAX\n"
    items = "extern \"C\" long gd_items(int s, long r, long n) { %s (void)r; switch (s) { %s } return 0; }\n" % (sc, " ".join("case %d: return (long)(%s);" % (i, c or "n") for i, (c, _) in enumerate(u["steps"])))
    S = len(u["steps"]); tick = "#define for(...) for (__VA_ARGS__) if (gd_tick(), 0) {} else\n#define while(...) while (gd_tick(), (__VA_ARGS__))\n"
    open(w + "/steps.cpp", "w").write('#include "rt.h"\n#ifdef GD_CHECK\n' + tick + "#endif\n" + u["types"] + "\n" + und + mac + "#ifdef GD_CHECK\n" + steps(True, False) + "#else\n" + steps(False, False) + "#endif\n#undef for\n#undef while\n" + items +
        'extern "C" int gd_steps(void) { return %d; }\nextern "C" void gd_step(int s, long i, long r, long n, const Ctx* G) { long f = 0; switch (s) { %s } }\n' % (S, " ".join("case %d: step%d(i, r, n, *G, f); break;" % (i, i) for i in range(S))))
    k = lambda ns, i: 'extern "C" __global__ void %s_%d(long m, long r, long n, Ctx G) { const long i = (long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= m) return; long f = G.fuel; %s::step%d(i, r, n, G, f); %s}\n' % (ns, i, ns, i, "if (f < 0) *G.err = 2; " if ns == "chk" else "")
    open(w + "/gpu.hip", "w").write('#include "rt.h"\n#pragma clang force_cuda_host_device begin\n' + u["types"] + "\n#pragma clang force_cuda_host_device end\n" + und + mac + "namespace chk {\n" + steps(True, True) + "}\nnamespace fast {\n" + steps(False, True) + "}\n" + "".join(k("chk", i) + k("fast", i) for i in range(S)) + items +
        "static const int gd_nsteps = %d;\nextern \"C\" void gd_die(const char*) { abort(); }\nstatic void launch(bool check, int s, long m, long r, long n, const Ctx& G) { const dim3 g((unsigned)((m + 255) / 256)), b(256); switch (s * 2 + check) { %s } }\n" % (S, " ".join("case %d: fast_%d<<<g, b>>>(m, r, n, G); break; case %d: chk_%d<<<g, b>>>(m, r, n, G); break;" % (2 * i, i, 2 * i + 1, i) for i in range(S))) + '#include "gpu.inc"\n')


def cc(cmd, what, secs=90):
    env = dict(os.environ); env.pop("LD_PRELOAD", None)
    rc, out, err = N.sh(cmd, secs, env=env)
    if rc:
        t = (out + err).decode(errors="replace"); m = re.findall(r"(?:error|undefined reference)[: ][^\n]*", t); raise Bad(what + " does not build: " + (" / ".join(dict.fromkeys(m)) or t[-200:])[:400])
    return err.decode(errors="replace")


def run(exe, args, secs, what, **kw):
    env = dict(os.environ); env.pop("LD_PRELOAD", None); cmd = N.sandbox(exe, secs=secs, **kw) + [str(a) for a in args]
    if kw.get("gpu"): cmd = [N.GRUN, str(secs)] + cmd
    rc, out, err = N.sh(cmd, secs + (3700 if kw.get("gpu") else 2), env=env)
    try: r = json.loads(out.decode(errors="replace").strip().splitlines()[-1])
    except (ValueError, IndexError): r = None
    if rc in (124, 137, 152, 158, -9): raise Bad(what + ": too slow")
    if r and r.get("error"): raise Bad(what + ": " + r["error"])
    if rc or not r:
        m = re.search(rb"(?:runtime error|AddressSanitizer|ERROR): *([^\n]{0,90})", err); raise Bad("%s: %s" % (what, m[1].decode(errors="replace") if m else "exit %d %s" % (rc, err[-100:].decode(errors="replace").strip())))
    return r


SINCE = time.strftime("%Y-%m-%d %H:%M:%S")
def fault():
    r = subprocess.run(["journalctl", "-k", "--since", SINCE, "--no-pager", "-o", "cat"], capture_output=True, text=True)
    bad = [l for l in r.stdout.splitlines() if auto.GPU_FAULT.search(l)]
    if bad: raise Fault("\n".join(bad[:20]))


def measure(text, gpu=True, w=None):
    """A record: why (not usable) or legal, order, sizes [...]."""
    rec = {}; own = w is None; w = w or tempfile.mkdtemp(prefix="gd-", dir=os.environ.get("TMPDIR"))
    try:
        u = parse(text); rec["scalars"] = len(u["scalars"]); body = "\n".join(b for _, b in u["steps"]); al = "\n".join([u["types"], u["function"], u["data"], u["call"], u["finish"], body]) + "\n" + " ".join(c for c, _ in u["steps"])
        r = N.refuse(al)
        if r or re.search(r"^\s*#\s*(pragma|undef)|__attribute__|\bgd_|\bGD_|\bstatic\s+(?!const|inline)[^(){};]*;", u["types"] + "\n" + body, re.M): raise Bad("refused: " + (r or "attribute, pragma or static variable in types or steps"))
        write(u, w)
        for f in ("rt.h", "gpu.inc"): shutil.copy(HERE + "/" + f, w)
        sec = []
        try: err, lang = cc(["gcc", "-std=gnu17", "-fPIE", "-w", "-Wuninitialized", "-Wmaybe-uninitialized", "-Wreturn-type", "-Warray-bounds", "-O3", "-march=native", "-ffp-contract=off", "-c", w + "/unit.c", "-o", w + "/unit.o"], "function"), ["gcc", "-std=gnu17", "-fPIE"]
        except Bad as e:
            try: err, lang = cc([GXX, "-std=gnu++17", "-fPIE", "-w", "-Wuninitialized", "-Wreturn-type", "-Warray-bounds", "-O3", "-march=native", "-ffp-contract=off", "-x", "c++", "-c", w + "/unit.c", "-o", w + "/unit.o"], "function"), [GXX, "-std=gnu++17", "-fPIE"]
            except Bad: raise e
        rec["lang"] = "c++" if lang[0] == GXX else "c"
        for x in re.findall(r"\[-W([\w-]+?)=?\d?\]", err):
            if x in WARN: raise Bad("function: warning " + x)
        cpp = lang[0] == GXX; X = ["-x", "c++"] if cpp else []; ld = lang[0]; st = ["-static-libstdc++", "-static-libgcc"] if cpp else []
        cc(lang + ["-w", "-O2"] + X + ["-c", w + "/hash.c", "-o", w + "/hash.o"], "function")
        cc(["gcc", "-O2", "-fPIE", "-c", HERE + "/natural.c", "-o", w + "/natural.o"], "natural"); cc([lang[0], w + "/natural.o", w + "/unit.o", w + "/hash.o", "-o", w + "/nat", "-lm"] + st, "function")
        cl = [CXX if cpp else CXX[:-2], lang[1], "-w", "-fPIE", "-ffp-contract=off"]
        cc(cl + ["-DGD_SAN", "-O1", "-fno-vectorize", "-fno-slp-vectorize", "-fsanitize=thread", "-mllvm", "-tsan-instrument-func-entry-exit=0", "-fsanitize=undefined", "-fno-sanitize=alignment,vptr,function", "-fsanitize-trap=undefined"] + (X + TCF if cpp else []) + ["-c", w + "/unit.c", "-o", w + "/san.o"], "function")
        cc([CXX[:-2], "-w", "-O2", "-fPIE", "-DGD_SAN", "-c", HERE + "/natural.c", "-o", w + "/san1.o"], "natural"); cc([CXX[:-2], "-w", "-O2", "-fPIE", "-c", HERE + "/natcheck.c", "-o", w + "/san2.o"], "natural")
        cc([ld, w + "/san.o", w + "/san1.o", w + "/san2.o", w + "/hash.o", "-o", w + "/san", "-lm"] + st, "function")
        F = ["-std=c++17", "-fno-threadsafe-statics", "-fPIE", "-w", "-ffp-contract=off", "-ftrivial-auto-var-init=zero", "-I" + w, "-I" + HERE]
        check = F + ["-DGD_CHECK", "-O1", "-fno-vectorize", "-fno-slp-vectorize", "-fno-threadsafe-statics", "-fsanitize=thread", "-mllvm", "-tsan-compound-read-before-write=1", "-fsanitize=undefined", "-fno-sanitize=alignment,vptr,function", "-fsanitize-trap=undefined"]
        def both(flags, name, plain):
            cc([CXX] + flags + ["-c", w + "/steps.cpp", "-o", w + "/%s1.o" % name], "steps"); cc([CXX] + plain + ["-c", HERE + "/check.cpp", "-o", w + "/%s2.o" % name], "check")
            cc([ld, w + "/%s1.o" % name, w + "/%s2.o" % name, w + "/unit.o", w + "/hash.o", "-o", w + "/" + name, "-lm"] + st, "steps")
        both(check, "chk", F + ["-DGD_CHECK", "-O2"])
        n0 = u["size"]; A = u["arrays"]; cases = [(n0, 1), (n0, 2), (n0, 3), (2 * n0, 1)]; legal, why = True, ""; rec["size"] = n0
        for n, seed in cases:
            nat = run(w + "/san", [n, seed, 1], 20, "function with checks", mem="3G"); ref = run(w + "/nat", [n, seed, 1], 20, "function", mem="1G")
            if nat["hash"] != ref["hash"]: raise Bad("function: another result with other options")
            if nat["hash"] == nat["before"]: raise Bad("function: changes nothing")
            for order in (0, 1, 2, 3) if n == n0 else (0, 1):
                r = run(w + "/chk", [n, seed, order, 1], 60, "steps with checks", mem="3G")
                if r["hash"] != nat["hash"]:
                    name = next(a["name"] for a, x, y in zip(A, r["hash"], nat["hash"]) if x != y)
                    if order == 0: raise Bad("steps: not the function's result in " + name)
                    legal, why = False, why or "order %d changes %s" % (order, name)
                if r["conflicts"]: rec["conflict"] = r["first"]
        if rec.get("conflict"): legal, why = False, why or "same bits, but " + rec["conflict"]
        rec.update(legal=legal, order=why, rounds=ref["rounds"], libm=sorted(set(INEXACT.findall(u["types"] + body))))
        # sizes: the time of the function as it was written
        sizes, n = [], n0
        while len(sizes) < 22:
            try: x = run(w + "/nat", [n, 1, 3], 12, "function", mem="1G")
            except Bad as e: rec["largest"] = str(e)[:80]; break
            sizes.append(dict(n=n, cpu=x["ms"], bytes=x["bytes"], hash=x["hash"]))
            if x["ms"] > 600: break
            n *= 2
        rec["sizes"] = sizes
        if not legal or not gpu: return rec
        if len(sizes) > 1 and sizes[-1]["cpu"] < 0.2: rec["gpu"] = "never long enough"; return rec
        loops = re.search(r"\b(for|while|do)\b", u["types"])
        if re.search(r"(?<!&)&\s*(%s)\s*\[" % "|".join(re.escape(a["name"]) for a in A), re.sub(r"&&", " && ", re.sub(r"\b(ADD|MIN|MAX)\s*\(", "(", body))): rec["gpu"] = "not run: pointer into an array"; return rec
        if rec["libm"] and loops: rec["gpu"] = "not run: C library function and a loop in a helper"; return rec
        G = ["--rocm-path=" + ROCM, "--rocm-device-lib-path=" + ROCM + "/lib/llvm/amdgcn/bitcode"]
        G += TCF
        err = cc([CXX, "-x", "hip", "--offload-arch=gfx1100"] + G + ["-isystem", ROCM + "/include", "-O3", "-fno-fast-math", "-mllvm", "-sgpr-regalloc=basic", "-Rpass-analysis=kernel-resource-usage"] + F + ["-c", w + "/gpu.hip", "-o", w + "/gpu.o"], "GPU code", 180)
        rec["scratch"] = max([int(x) for x in re.findall(r"ScratchSize \[bytes/lane\]: (\d+)", err)] or [1 << 30])
        if rec["scratch"] > 4096 or re.search(r"Dynamic Stack: True", err): rec["gpu"] = "not run: private memory"; return rec
        cc([ld, w + "/gpu.o", w + "/unit.o", w + "/hash.o", "-o", w + "/gpu", "-L" + ROCM + "/lib", "-lamdhip64", "-Wl,-rpath," + ROCM + "/lib", "-lm"] + st, "GPU code")
        todo = [s for s in sizes if s["cpu"] >= 0.2]; todo = todo[::-1][::(len(todo) + 6) // 7 or 1][::-1]; last = None; rec["gpu"] = "ok"
        fin = {a["name"] for a in A if re.search(r"\b%s\b" % re.escape(a["name"]), u["finish"])}
        for s in todo:
            shadow = s["bytes"] * 12
            if shadow > 1600 << 20: rec["gpu"] = "ok, stopped: memory of the checks"; break
            if last and last[1] * s["cpu"] / max(last[0], 1e-3) > 50000: rec["gpu"] = "ok, stopped: time of the checks"; break
            t = time.time()
            try: r = run(w + "/chk", [s["n"], 1, 0, 1], 75, "steps with checks", mem="4G")
            except Bad as e:
                if "slow" in str(e) or "many" in str(e): rec["gpu"] = "ok, stopped: " + str(e); break
                raise
            last = (s["cpu"], (time.time() - t) * 1e3)
            if r["hash"] != s["hash"] or r["conflicts"]: rec.update(legal=False, order="at size %d: %s" % (s["n"], r["first"] or "other result")); break
            one, kern = r["maxitem"] * 0.4e-3, r["maxkernel"] * 0.4e-3 / 2048                 # ms: 0.4 us for each access or turn, a bad case
            if max(one, kern) > 400 or r["items"] / 1e9 > 5: rec["gpu"] = "ok, stopped: a kernel could be too long" if last else "not run: too long"; break
            out = r["in"][1] & ~sum(1 << i for i, a in enumerate(A) if a["kind"] == 1 and a["name"] not in fin)
            fault(); g = run(w + "/gpu", [s["n"], 1, r["maxloops"] + 16, r["in"][0], out, 3, ",".join(r["hash"])], 30, "GPU", mem="6G", gpu=True); time.sleep(1); fault()
            s["same"] = g["same"]
            if not g["same"]: rec["gpu"] = "other bits" + (" (C library)" if rec["libm"] else ""); break
            s.update(gpu=g["ms"], copy_in=g["copy_in"], kernels=g["kernels"], back=g["back"], start=g["start"])
            if g["kernels"] > 1500: break
        ok = [s for s in sizes if "gpu" in s]
        for key, extra in (("even", 0), ("even_start", 85)):                          # the smallest measured size from which the GPU stays ahead
            win = None
            for s in ok: win = (win or s["n"]) if s["gpu"] + extra < s["cpu"] else None
            rec[key] = win
        if ok: rec["gain"] = max(round(s["cpu"] - s["gpu"], 3) for s in ok); rec["ratio"] = max(round(s["cpu"] / s["gpu"], 2) for s in ok)
        return rec
    except Bad as e: rec["why"] = str(e); return rec
    finally:
        for s in rec.get("sizes", []): s.pop("hash", None)
        if own: shutil.rmtree(w, ignore_errors=True)


if __name__ == "__main__":
    print(json.dumps(measure(open(sys.argv[1]).read(), "--no-gpu" not in sys.argv, next((a[6:] for a in sys.argv if a.startswith("--dir=")), None)), indent=1))
