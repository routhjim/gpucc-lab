#!/usr/bin/env python3
"""llvm-test-suite single-file C programs with gpucc, checked against gcc -O1.

Usage: scripts/suites/llvm_ts.py [--allow-retry] [--torture] [--only SUBSTRING] [--list FILE] [--gpucc-flag FLAG]... [--name TAG] [--regroup]
Data root: benchmarks/llvm-test-suite.

Default set: every .c file that defines main under SingleSource/Benchmarks and SingleSource/UnitTests,
minus directories for other architectures or needing special flags (see SKIP_DIRS).
--torture switches to SingleSource/Regression/C (mostly the GCC C torture "execute" tests).
--list FILE restricts the run to the paths listed in FILE; --gpucc-flag adds a flag for gpucc only
(for example -D__builtin_abort=abort, to see what a missing builtin hides).

Per file: gcc -O1 builds the reference; its stdout and exit code are the expected result (a file is
left out when gcc cannot build it, when the reference run fails to finish in REF_TIMEOUT seconds, or
when two reference runs disagree). Then gpucc -c, gcc link, run. Anything but a match is rebuilt and
rerun, up to RETRIES attempts, so intermittent failures are told apart from permanent ones.

Result classes: match / flaky (matched on a later attempt) / wrong-exit (stdout identical, exit code
differs) / wrong-output / compile-fail (gpucc diagnostic or link error) / crash (gpucc died) /
timeout (gpucc compile over 120 s) / run-crash (program died on a signal) / run-timeout.
"""
import collections, hashlib, json, os, re, sys
import common as C

ROOT = os.path.join(C.BENCH, "llvm-test-suite")
REF_TIMEOUT = 60
RUN_TIMEOUT = 120
SKIP_DIRS = {
    "SingleSource/Benchmarks/Polybench": "needs the PolyBench harness and flags; covered by polybench.py",
    "SingleSource/UnitTests/AArch64": "other architecture", "SingleSource/UnitTests/Mips": "other architecture",
    "SingleSource/UnitTests/Vector/AArch64": "other architecture", "SingleSource/UnitTests/Vector/Altivec": "other architecture",
    "SingleSource/UnitTests/Vector/HVX": "other architecture", "SingleSource/UnitTests/Vector/LASX": "other architecture",
    "SingleSource/UnitTests/Vector/LSX": "other architecture", "SingleSource/UnitTests/Vector/NEON": "other architecture",
    "SingleSource/UnitTests/Vector/AVX512F": "needs -mavx512* flags and hardware", "SingleSource/UnitTests/Vector/AVX512BW": "needs -mavx512* flags and hardware",
    "SingleSource/UnitTests/Vector/AVX512BWVL": "needs -mavx512* flags and hardware", "SingleSource/UnitTests/Vector/AVX512DQ": "needs -mavx512* flags and hardware",
    "SingleSource/UnitTests/Vector/AVX512DQVL": "needs -mavx512* flags and hardware", "SingleSource/UnitTests/Vector/AVX512VL": "needs -mavx512* flags and hardware",
    "SingleSource/UnitTests/SetjmpLongjmp": "disabled in the suite's own CMakeLists",
    "SingleSource/UnitTests/ObjC": "Objective-C", "SingleSource/UnitTests/ObjC++": "Objective-C",
    "SingleSource/Regression/C/gcc-c-torture/execute/builtins": "multi-file tests (lib/ helpers)",
}
MAIN_RE = re.compile(rb"\bmain\s*\(")
EXTRA = ["-fpermissive"]   # as the reference: some of the old tests call functions they do not declare


def collect(tops):
    files, skipped = [], collections.Counter()
    for top in tops:
        for d, _, fs in sorted(os.walk(os.path.join(ROOT, top))):
            rel = os.path.relpath(d, ROOT)
            why = next((w for k, w in SKIP_DIRS.items() if rel == k or rel.startswith(k + "/")), None)
            for f in sorted(fs):
                if not f.endswith(".c"):
                    continue
                if why:
                    skipped[why] += 1
                elif not MAIN_RE.search(open(os.path.join(d, f), "rb").read()):
                    skipped["no main() (helper file)"] += 1
                else:
                    files.append(os.path.join(rel, f))
    return files, skipped


_opts = {}
def run_options(rel):
    d = os.path.dirname(rel)
    if d not in _opts:
        _opts[d] = []
        cm = os.path.join(ROOT, d, "CMakeLists.txt")
        if os.path.exists(cm):
            m = re.search(r"set\(RUN_OPTIONS\s+([^)]*)\)", open(cm).read())
            if m:
                _opts[d] = m.group(1).split()
    return _opts[d]


def tdir(W, rel):
    d = os.path.join(W, hashlib.md5(rel.encode()).hexdigest()[:12])
    os.makedirs(d, exist_ok=True)
    return d


def reference(rel, W):
    """gcc -O1 reference. Returns dict with ref rc/stdout, or a 'skip' reason."""
    src = os.path.join(ROOT, rel)
    d = tdir(W, rel)
    exe = os.path.join(d, "ref")
    inc = ["-I", os.path.dirname(src)]
    for std in ("-std=gnu17", "-std=gnu89"):
        ok, err = C.gcc_build([src], exe, [std, "-fpermissive", "-ffp-contract=off"] + inc, libs=["-lm", "-pthread"])
        if ok:
            break
    if not ok:
        return {"file": rel, "skip": "gcc cannot build it", "detail": err[-300:]}
    a = C.run([exe] + run_options(rel), REF_TIMEOUT, cwd=d)
    if a[0] == 124:
        return {"file": rel, "skip": "reference run over %d s" % REF_TIMEOUT}
    b = C.run([exe] + run_options(rel), REF_TIMEOUT, cwd=d)
    if (a[0], a[1]) != (b[0], b[1]):
        return {"file": rel, "skip": "reference output not repeatable"}
    if a[0] < 0:
        return {"file": rel, "skip": "reference run dies on a signal"}
    return {"file": rel, "rc": a[0], "out": a[1], "ref_s": a[3]}


def attempt(rel, ref, W, n):
    src = os.path.join(ROOT, rel)
    d = tdir(W, rel)
    obj = os.path.join(d, "g%d.o" % n)
    exe = os.path.join(d, "g%d" % n)
    st, msg = C.gpucc_compile(src, obj, ["-I", os.path.dirname(src)] + EXTRA)
    if st != "ok":
        return {"fail": "compile-fail", "crash": "crash", "timeout": "timeout"}[st], msg
    rc, _, err, _ = C.run([C.GCC, obj, "-o", exe, "-lm", "-pthread"], 120)
    if rc != 0:
        return "compile-fail", "link: " + "\n".join(l for l in err.decode("utf-8", "replace").split("\n") if "warning:" not in l)
    rc, out, err, secs = C.run([exe] + run_options(rel), RUN_TIMEOUT, cwd=d)
    if rc == 124:
        return "run-timeout", ""
    if rc < 0:
        return "run-crash", "signal %d" % -rc
    if out == ref["out"]:
        return ("match", "%.3f" % secs) if rc == ref["rc"] else ("wrong-exit", "exit code %d, gcc %d" % (rc, ref["rc"]))
    a = ref["out"].split(b"\n"); b = out.split(b"\n")
    i = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
    show = lambda v: v[i][:80].decode("utf-8", "replace") if i < len(v) else "<end>"
    return "wrong-output", "line %d: gcc `%s` gpucc `%s`" % (i + 1, show(a), show(b))


def test(rel, ref, W):
    tries, msg, early = [], "", []
    for n in range(C.RETRIES):
        st, msg = attempt(rel, ref, W, n)
        tries.append(st)
        if st != "match":
            early.append("%s: %s" % (st, msg[-300:]))
        if st == "match" or (st == "timeout" and n >= 1):
            break
        if st != "compile-fail" and n + 1 < C.RETRIES:     # a refusal is the same every time: retried quietly
            C.note("retry", what=rel, attempt=n + 1, why=st + (": gpucc " + C.describe() if st in ("crash", "timeout") else ""))
    last = tries[-1]
    result = "flaky" if last == "match" and len(tries) > 1 else last
    if last != "match" and len(set(tries)) > 1:
        msg = "(attempts differ: %s) " % " ".join(tries) + msg
    r = {"file": rel, "result": result, "tries": tries, "detail": msg[-1500:], "ref_s": round(ref["ref_s"], 3)}
    if last == "match":
        r["gpucc_s"] = float(msg)
        r["detail"] = " ; ".join(early)
    return r


def norm(msg):
    """Collapse a diagnostic into a group key: first error line, without paths, numbers and names."""
    lines = [l for l in msg.split("\n") if l.strip() and "dangerous" not in l]
    key = next((l for l in lines if "error" in l.lower() or "undefined reference" in l or "unsupported" in l.lower()),
               lines[0] if lines else "")
    key = re.sub(r"\S*/\S+", "<path>", key)
    key = re.sub(r"\(\.text[^)]*\)", "", key)
    key = re.sub(r"\b\d+\b", "N", key)
    return key.strip()[:140]


FEATURES = [   # (label, regex over the source text); a rough hint at why a test fails, in priority order
    ("_Complex", r"_Complex|__complex__|<complex\.h>"),
    ("vector extension / SSE intrinsics", r"vector_size|__vector\b|mmintrin\.h|__m128"),
    ("computed goto", r"goto\s*\*|&&\s*[A-Za-z_]\w*\s*[;,})\]]"),
    ("long double", r"long\s+double"),
    ("__thread", r"__thread|_Thread_local"),
    ("va_arg", r"\bva_arg\b|__builtin_va_"),
    ("bit-field", r"\w\s*:\s*\d+\s*[;,]"),
    ("alloca", r"\balloca\b|__builtin_alloca"),
    ("wide characters", r"wchar_t|\bL\"|\bL'"),
    ("attribute or pragma", r"__attribute__|#\s*pragma"),
    ("other __builtin_", r"__builtin_"),
    ("floating point (float/double used)", r"\b(float|double)\b"),
]


def features(rel):
    text = open(os.path.join(ROOT, rel), errors="replace").read()
    for h in re.findall(r'#\s*include\s*"([^"]+)"', text):       # local headers count too
        hp = os.path.join(ROOT, os.path.dirname(rel), h)
        if os.path.exists(hp):
            text += open(hp, errors="replace").read()
    text = re.sub(r"/\*.*?\*/|//[^\n]*", " ", text, flags=re.S)
    return [label for label, rx in FEATURES if re.search(rx, text)]


def report(res, skipped):
    cnt = collections.Counter(r["result"] for r in res)
    order = ["match", "flaky", "wrong-exit", "wrong-output", "compile-fail", "crash", "timeout", "run-crash", "run-timeout"]
    md = ["Files with a gcc -O1 reference: %d" % len(res), "", "| result | files |", "|---|---:|"]
    md += ["| %s | %d |" % (k, cnt[k]) for k in order if cnt[k]]
    md += ["", "Left out: " + "; ".join("%d %s" % (n, w) for w, n in skipped.most_common()) + "."]
    by_dir = collections.defaultdict(collections.Counter)
    for r in res:
        parts = r["file"].split("/")
        by_dir["/".join(parts[:3]) if len(parts) > 3 else "/".join(parts[:2])][r["result"]] += 1
    md += ["", "| directory | files | " + " | ".join(order) + " |", "|---|---:|" + "---:|" * len(order)]
    for d in sorted(by_dir):
        md.append("| %s | %d | %s |" % (d, sum(by_dir[d].values()), " | ".join(str(by_dir[d][k]) for k in order)))
    groups = collections.defaultdict(list)
    for r in res:
        if r["result"] in ("compile-fail", "crash", "timeout"):
            groups[(r["result"], norm(r["detail"]))].append(r["file"])
    md += ["", "Compile failures grouped by first diagnostic line:", "", "| class | diagnostic | files | examples |", "|---|---|---:|---|"]
    for (cls, key), fs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        md.append("| %s | `%s` | %d | %s |" % (cls, key.replace("|", "/").replace("`", "'"), len(fs), ", ".join(os.path.basename(f) for f in fs[:3])))
    md += ["", "Not matching at run time:", "", "| class | file | attempts | detail |", "|---|---|---|---|"]
    for r in res:
        if r["result"] in ("flaky", "wrong-exit", "wrong-output", "run-crash", "run-timeout"):
            md.append("| %s | %s | %s | %s |" % (r["result"], r["file"], " ".join(r["tries"]), r["detail"].replace("|", "/").replace("\n", " ")[:160]))
    hints = collections.defaultdict(list)
    for r in res:
        if r["result"] in ("wrong-exit", "wrong-output", "run-crash", "run-timeout"):
            hints[(features(r["file"]) or ["none of the listed features"])[0]].append(r["file"])
    md += ["", "The same run-time failures (without the flaky ones) by the first listed feature their source uses."
           " This is a hint from a text search, not a verified cause:", "", "| feature in the source | files | examples |", "|---|---:|---|"]
    for k, fs in sorted(hints.items(), key=lambda kv: -len(kv[1])):
        md.append("| %s | %d | %s |" % (k, len(fs), ", ".join(os.path.basename(f) for f in fs[:4])))
    return "\n".join(md) + "\n"


def main():
    C.need(ROOT, "llvm-test-suite")
    args = sys.argv[1:]
    tops = ["SingleSource/Benchmarks", "SingleSource/UnitTests"]
    if "--torture" in args:
        tops = ["SingleSource/Regression/C"]
    name = args[args.index("--name") + 1] if "--name" in args else ("llvm-torture" if "--torture" in args else "llvm-singlesource")
    only = args[args.index("--only") + 1] if "--only" in args else None
    if "--regroup" in args:         # rebuild the tables from a saved run
        d = json.load(open(os.path.join(C.OUT, name + ".json")))
        text = report(d["results"], collections.Counter(d["skipped"]))
        print(text)
        C.save(name + ".md", text)
        return
    files, skipped = collect(tops)
    if only:
        files = [f for f in files if only in f]
    if "--list" in args:
        want = set(open(args[args.index("--list") + 1]).read().split())
        files = [f for f in files if f in want]
    EXTRA.extend(args[i + 1] for i, a in enumerate(args) if a == "--gpucc-flag")
    W = C.workdir(name)
    refs = C.pmap(lambda f: reference(f, W), files, max(C.JOBS, 8))
    good = [r for r in refs if "skip" not in r]
    for r in refs:
        if "skip" in r:
            skipped[r["skip"]] += 1
    res = C.pmap(lambda r: test(r["file"], r, W), good, 6)
    text = report(res, skipped)
    print(text)
    C.save(name + ".json", {"results": res, "skipped": dict(skipped),
                            "skipped_files": [{k: r[k] for k in ("file", "skip")} for r in refs if "skip" in r]})
    C.save(name + ".md", text)
    sys.exit(C.finish(0))


if __name__ == "__main__":
    main()
