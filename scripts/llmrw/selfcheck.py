#!/usr/bin/env python3
"""The experiment's checks, applied to the ORIGINAL sources with the vectoriser on.

docs/llm-rewrite.md verified each rewrite by program output, sanitizers and a fuzz of the function
alone. When the vectoriser accepts a loop by itself there is no rewritten source to check: what
has to be right is the code gpucc generates for the original. This tool runs the same checks on it.

  selfcheck.py UNITS.json [unit ...] [--out FILE.json] [--no-large] [--no-fuzz] [--no-diff]

For every unit:
  inventory  innermost loops of the hot functions, by what the vectoriser does with them:
             vector / vector only with -fvectorize-fp-reassoc / scalar with elements kept in
             registers ("promoted") / rejected
  diff       every input of the unit: gcc -O1 against gpucc -fvectorize (identical output) and
             against gpucc -fvectorize -fvectorize-fp-reassoc (relative 1e-9 plus one unit of the
             last printed digit); gcc with the sanitizers must be clean on the input, else it is dropped
  fuzz       every function for which the experiment has a fuzz spec (examples/<unit>/replies):
             the function compiled by gcc against the same function compiled by gpucc -fvectorize,
             1000 random argument sets, pointers overlapping on purpose in about four of ten;
             return value and every byte of the arena must be identical. The sanitizers watch the
             gcc half. gpucc's code cannot be instrumented, so its copy of the arena lies against an
             inaccessible page, alternately with its end and with its start: an access outside faults.

Environment: as llmrw.py (GPUCC, GCC, SAN_CC, HOSTCXX, LLMRW_TMP, ...), plus RECOG (a prebuilt
recog binary, e.g. one built from an older src/gpu_vec_rewrite.hpp, for inventory only).
"""
import glob, json, os, re, sys
import llmrw as L
import ctext as CT

GUARD_C = r'''
extern void* mmap(void*, unsigned long, int, int, int, long);
extern int mprotect(void*, unsigned long, int);
extern int munmap(void*, unsigned long);
static unsigned char* llmrw_gbase; static unsigned long llmrw_glen;
/* `top` bytes between two inaccessible pages, against the upper one (at_end) or the lower one */
static unsigned char* llmrw_guarded(long top, int at_end) {
    unsigned long pg = 4096, n = ((unsigned long)top + pg - 1) / pg * pg;
    if (n == 0) n = pg;
    llmrw_glen = n + 2 * pg;
    llmrw_gbase = mmap(0, llmrw_glen, 3, 0x22, -1, 0);
    if (llmrw_gbase == (unsigned char*)-1) __builtin_abort();
    mprotect(llmrw_gbase, pg, 0); mprotect(llmrw_gbase + pg + n, pg, 0);
    return at_end ? llmrw_gbase + pg + n - ((unsigned long)top + 7) / 8 * 8 : llmrw_gbase + pg;
}
'''


def classify(u):
    """[(function, loop header, category, text)] for the innermost loops of the hot functions."""
    pp = L.preprocess(u, u.src, u.inputs[0] if u.d.get("pp_input") else None)
    markers = []
    b = CT.blank(pp, markers)
    clean = "\n".join((" " * len(l)) if l.lstrip().startswith("#") else l for l in pp.split("\n"))
    v0, _ = L.recognise(clean, False)
    v1, _ = L.recognise(clean, True)
    out = []
    mi = 0
    for fn in CT.functions(b):
        while mi + 1 < len(markers) and markers[mi + 1][0] < fn.lb:
            mi += 1
        infile = (markers[mi][0] < fn.lb and os.path.basename(markers[mi][1]) == os.path.basename(u.src)) if markers else True
        if not infile or fn.name in u.skip or (u.focus is not None and fn.name not in u.focus):
            continue
        for lp in CT.loops(b, fn):
            if not lp.innermost:
                continue
            a0, a1 = v0.get(lp.off), v1.get(lp.off)
            vec = lambda a: bool(a and a[0] and "elements per vector" in a[1])
            if lp.kind != "for":
                cat, why = "rejected", "not a `for` statement"
            elif vec(a0):
                cat, why = "vector", a0[1]
            elif vec(a1):
                cat, why = ("promoted+reassoc" if a0 and a0[0] else "vector-reassoc"), a1[1]
            elif a0 and a0[0]:
                cat, why = "promoted", a0[1]
            else:
                cat, why = "rejected", (a0[1].split("not vectorised: ", 1)[-1] if a0 else "not reached by the recogniser")
            out.append((fn.name, lp.header[:80], cat, why))
    return out


def diff(u, large=True):
    """Program output on every input: gcc -O1 against gpucc with the vectoriser on."""
    res = []
    for inp in u.inputs:
        nm = inp["name"]
        if not large and not inp.get("sanitize", True):
            continue
        outs = {}
        kinds = ["gcc"] + (["san"] if inp.get("sanitize", True) else []) + ["gpucc", "gpucc-reassoc"]
        bad = None
        for kind in kinds:
            exe = u.scratch("self.%s.%s" % (nm, kind))
            e = L.build(u, kind, u.src, inp, exe)
            if e:
                bad = "%s does not build: %s" % (kind, e[-300:]); break
            rc, out, err = L.execute(u, exe, inp, "self." + nm + "." + kind)
            if kind == "san" and L.san_report(out.decode("latin-1")):
                bad = "dropped: the sanitizers report the original on this input"; break
            outs[kind] = (rc, out)
        if bad is None:
            if outs["gpucc"] != outs["gcc"]:
                bad = "DIFF: gpucc -fvectorize differs from gcc -O1 (exit %d vs %d)" % (outs["gpucc"][0], outs["gcc"][0])
            elif outs["gpucc-reassoc"][0] != outs["gcc"][0] or not L.close_enough(outs["gpucc-reassoc"][1], outs["gcc"][1], L.FP_TOL):
                bad = "DIFF: gpucc -fvectorize -fvectorize-fp-reassoc differs from gcc -O1 by more than %g" % L.FP_TOL
        res.append((nm, bad or "identical; with fp-reassoc within %g" % L.FP_TOL))
    return res


def fuzz_specs(u):
    """{function: fuzz spec} from the accepted replies of the experiment."""
    specs = {}
    for p in sorted(glob.glob(u.path("replies", "*.txt"))):
        v = p[:-4] + ".verdict"
        if not os.path.exists(v) or not open(v).read().startswith("accepted"):
            continue
        r = L.parse_reply(open(p).read())
        if r.fuzz:
            specs[os.path.basename(p).split(".")[0]] = r.fuzz
    return specs


def fuzz(u, name, spec):
    text, pf = L.plain_function(u, name)
    if pf is None:
        return "function not found as written"
    orig = text[pf.start:pf.end]
    of = CT.functions(CT.blank(orig))[-1]
    sig = orig[of.start:of.lb]
    void = re.search(r"\bvoid\s+%s\s*\($" % re.escape(name), sig[:sig.find("(", sig.find(name)) + 1].replace("\n", " ")) is not None
    newn = name + "__gpucc_vec"
    nsig = re.sub(r"\b(static|inline|__inline__|__inline)\b", " ", re.sub(r"\b%s\b" % re.escape(name), newn, sig, count=1))
    inp = next((i for i in u.inputs if i.get("fuzz")), u.inputs[0])
    # gpucc's half: the unit's source plus a second, global copy of the function under another name
    gsrc = u.scratch("selffuzz_gpucc_" + os.path.basename(u.src))
    open(gsrc, "w").write(re.sub(r"\bmain\b(?=\s*\()", "llmrw_unused_main", text) + "\n" + nsig + orig[of.lb:] + "\n")
    gobj = u.scratch("selffuzz_" + name + ".o")
    rc, out, err = L.gpucc_run(["-c", "-fvectorize"] + u.iflags(inp) + [gsrc, "-o", gobj], cwd=u.cwd)
    if rc != 0 or not os.path.exists(gobj):
        return "gpucc does not compile the copy: " + (err + out).decode(errors="replace")[-300:]
    rc, _, err = L.run(["objcopy", "--keep-global-symbol=" + newn, gobj], env=L.clean_env())
    if rc != 0:
        return "objcopy: " + err.decode(errors="replace")[-200:]
    try:
        prog = L.fuzz_program(text, name, newn, GUARD_C + nsig.strip() + ";", spec, void)
    except ValueError as e:
        return "fuzz harness: %s" % e
    # gpucc's arena: the array bytes only (not the harness's 64 bytes of slack), against a guard page
    for a, b_ in (("unsigned char* B = __builtin_malloc(top);", "unsigned char* B = llmrw_guarded(top - 64, t & 1);"),
                  ("__builtin_memcpy(B, A, top);", "__builtin_memcpy(B, A, top - 64);"),
                  ("__builtin_memcmp(A, B, top)", "__builtin_memcmp(A, B, top - 64)"),
                  ("__builtin_free(A); __builtin_free(B);", "__builtin_free(A); munmap(llmrw_gbase, llmrw_glen);")):
        if prog.count(a) != 1:
            return "fuzz harness text changed: " + a
        prog = prog.replace(a, b_)
    fc = u.scratch("selffuzz_" + name + ".c")
    open(fc, "w").write(prog)
    for kind, extra in (("san", L.SAN), ("plain", [])):
        exe = u.scratch("selffuzz_" + name + "." + kind)
        rc, _, err = L.run([L.SAN_CC if extra else L.GCC, "-O1", "-w", "-ffp-contract=off"] + u.std + extra + u.iflags(inp) + [fc, gobj] + u.others + ["-o", exe] + u.libs,
                           cwd=u.cwd, env=L.clean_env())
        if rc != 0:
            return "fuzz harness does not build: " + err.decode(errors="replace")[-400:]
        env = L.clean_env(); env["ASAN_OPTIONS"] = "detect_leaks=0"
        rc, out, err = L.run([exe], 600, env=env)
        o, e = out.decode(errors="replace"), err.decode(errors="replace")
        if "FUZZ OK" not in o:
            return "FUZZ FAILED (%s build, exit %d): %s %s" % (kind, rc, o.strip()[-120:], e.strip()[-300:])
    return "1000 random argument sets incl. overlapping pointers: identical to gcc, guard pages untouched, sanitizers clean on the gcc half"


def main():
    args = sys.argv[1:]
    flags = {f for f in args if f.startswith("--no-")}
    args = [a for a in args if a not in flags]
    out = None
    if "--out" in args:
        i = args.index("--out"); out = args[i + 1]; del args[i:i + 2]
    if os.environ.get("RECOG"):
        L._recog = os.environ["RECOG"]
    res, failed = [], 0
    for u in L.load_units(args[0], args[1:]):
        r = dict(unit=u.name)
        try:
            loops = classify(u)
        except RuntimeError as e:
            print("%s: %s" % (u.name, e), flush=True); continue
        cats = {}
        for (_, _, c, _) in loops:
            cats[c] = cats.get(c, 0) + 1
        r["loops"] = [dict(fn=f, header=h, cat=c, what=w) for (f, h, c, w) in loops]
        r["counts"] = dict(innermost=len(loops), **cats)
        if "--no-diff" not in flags:
            r["diff"] = diff(u, "--no-large" not in flags)
            failed += sum(1 for (_, m) in r["diff"] if m.startswith("DIFF") or "does not build" in m)
        if "--no-fuzz" not in flags:
            r["fuzz"] = {n: fuzz(u, n, s) for n, s in fuzz_specs(u).items()}
            failed += sum(1 for m in r["fuzz"].values() if not m.startswith("1000"))
        res.append(r)
        print(json.dumps({k: v for k, v in r.items() if k != "loops"}), flush=True)
        if out:
            json.dump(res, open(out, "w"), indent=1)
    print("selfcheck: %d unit(s), %d failure(s)" % (len(res), failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
