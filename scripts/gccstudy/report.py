#!/usr/bin/env python3
"""Turn the ablation CSV (ablate.py) into the markdown tables of docs/gcc-gap-plan.md.

  report.py <results.csv> [section ...]      sections: levels bare bareplus loo groups o2plus o1plus o1minus
                                             noise floor kernels abs, or all
  report.py <results.csv> --update <doc.md>  regenerate the marked tables of the document in place

Every number is relative to the variant named O3 in the same CSV: +x% means x% more executed
instructions (or cycles) than gcc -O3. Rows whose program output differs from the O3 output are
marked with '!'; failed builds or runs are shown as 'fail'.
"""
import csv, math, sys
from collections import defaultdict, OrderedDict

PROG = ["zlib", "zstd", "mbedtls", "lua", "lua_mix", "sqlite", "sqlite_mix"]
FIVE = ["zlib", "zstd", "mbedtls", "lua", "sqlite"]
LOOPS = ["sum_u32", "dot_i32", "saxpy_f32", "dot_f64", "matmul_f64", "stencil_f32", "histogram",
         "prefix_sum", "xorshift_mix", "count_if", "byte_scale", "nbody_f64"]
PBK = ["gemm", "heat-3d", "lu", "fdtd-2d", "floyd-warshall", "jacobi-2d"]


def load(path):
    R = OrderedDict()
    for r in csv.DictReader(open(path)):
        v = R.setdefault(r["variant"], {"flags": r["flags"], "w": {}})
        try:
            v["w"][r["workload"]] = (int(r["instr"]), int(r["cycles"]), r["ok"], r["text_bytes"], r["branches"], r["brmiss"])
        except ValueError:
            v["w"][r["workload"]] = None
    return R


def ratio(R, v, w, k, ref="O3"):
    a, b = R[v]["w"].get(w), R[ref]["w"].get(w)
    if not a or not b:
        return None
    return a[k] / b[k]


def geo(xs):
    xs = [x for x in xs if x]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def pct(x):
    if x is None:
        return "fail"
    d = (x - 1) * 100
    if abs(d) < 0.05:
        return "0"
    return "%+.1f" % d


def xr(x):
    return "fail" if x is None else "%.2fx" % x


def groups(R, v, k, ref="O3"):
    """(per-program ratios list, five-program geomean, loops geomean, polybench geomean)"""
    p = [ratio(R, v, w, k, ref) for w in PROG]
    five = geo([ratio(R, v, w, k, ref) for w in FIVE]) if all(ratio(R, v, w, k, ref) for w in FIVE) else None
    lo = geo([ratio(R, v, "loops:" + n, k, ref) for n in LOOPS])
    pb = geo([ratio(R, v, "pb:" + n, k, ref) for n in PBK])
    return p, five, lo, pb


def wrong(R, v):
    bad = []
    for w, d in R[v]["w"].items():
        ref = R["O3"]["w"].get(w)
        if d and ref and d[2] != ref[2] and not w.startswith("loops:"):
            bad.append(w)
    return bad


HEAD = "| variant | " + " | ".join(PROG) + " | five (geo) | loops (geo) | PolyBench (geo) |"
SEP = "|---|" + "---:|" * (len(PROG) + 3)


def line(R, v, fmt, label=None, ref="O3"):
    pi, fi, li, bi = groups(R, v, 0, ref)
    pc, fc, lc, bc = groups(R, v, 1, ref)
    cells = ["%s / %s" % (fmt(a), fmt(b)) for a, b in zip(pi + [fi, li, bi], pc + [fc, lc, bc])]
    mark = " !" if wrong(R, v) else ""
    return "| %s%s | %s |" % (label or v, mark, " | ".join(cells))


def table(R, names, fmt, ref="O3", labels=None):
    out = [HEAD, SEP]
    for v in names:
        if v in R:
            out.append(line(R, v, fmt, (labels or {}).get(v), ref))
    return "\n".join(out)


def score(R, v):
    """Ranking key for a 'remove this' variant: largest slowdown in cycles-or-instructions over all groups."""
    pi, fi, li, bi = groups(R, v, 0)
    pc, fc, lc, bc = groups(R, v, 1)
    vals = [x for x in pi + pc + [li, bi, lc, bc] if x]
    return max(vals) if vals else 0


def five_score(R, v, ref="O3"):
    _, fi, _, _ = groups(R, v, 0, ref)
    _, fc, _, _ = groups(R, v, 1, ref)
    return (fi or 0, fc or 0)


def render(R, secs):
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        sections(R, secs)
    return buf.getvalue()


def update(R, doc):
    """Replace every block  <!-- gccstudy:NAME --> ... <!-- /gccstudy -->  of the document by the
    freshly generated section NAME (heading lines of the generated text are dropped)."""
    import re
    text = open(doc).read()

    def sub(m):
        body = "\n".join(l for l in render(R, [m.group(1)]).splitlines() if not l.startswith("### ")).strip()
        return "<!-- gccstudy:%s -->\n%s\n<!-- /gccstudy -->" % (m.group(1), body)

    text = re.sub(r"<!-- gccstudy:(\w+) -->.*?<!-- /gccstudy -->", sub, text, flags=re.S)
    open(doc, "w").write(text)


def main():
    R = load(sys.argv[1])
    if len(sys.argv) > 3 and sys.argv[2] == "--update":
        update(R, sys.argv[3])
    else:
        sys.stdout.write(render(R, sys.argv[2:] or ["all"]))


def sections(R, secs):
    allv = list(R)
    want = lambda s: s in secs or "all" in secs
    if want("levels"):
        print("### Levels (ratio to gcc -O3; instructions / cycles)\n")
        names = [v for v in ["O0", "O0-fp-omit", "O1bare", "Og", "O1", "Os", "O2", "O3", "O2-znver4", "O3-mtune-znver4", "O3-bmi", "O3-avx2", "O3-x86-64-v3", "O3-x86-64-v3-nofma", "O3-znver4", "O3-znver4-nofma", "O3-znver4-256", "O3-znver4-512", "O3-znver4-novec", "O3-znver4-novec-nofma"] if v in R]
        names += [v for v in allv if v.startswith("gpucc")]
        print(table(R, names, xr))
        print()
    if want("noise"):
        reps = [v for v in allv if v.startswith("O3-rep")]
        if reps:
            print("### Repeatability (identical -O3 builds, % difference from the first)\n")
            print(table(R, reps, pct))
            print()
    if want("loo"):
        print("### Leave-one-out at -O3 (% change when the flag is turned off; instructions / cycles)\n")
        names = [v for v in allv if v.startswith("O3-no-") and len(R[v]["flags"].split()) == 2]
        names.sort(key=lambda v: -score(R, v))
        big = [v for v in names if score(R, v) >= 1.01 or min([x for x in groups(R, v, 0)[0] + groups(R, v, 1)[0] if x] or [1]) <= 0.99]
        print(table(R, big, pct, labels={v: R[v]["flags"].split()[1] for v in big}))
        rest = [v for v in names if v not in big]
        print("\nWithin 1 percent of -O3 on every program and on both suite means ({} flags): {}\n".format(len(rest), ", ".join(R[v]["flags"].split()[1][5:] for v in rest)))
    if want("groups"):
        print("### Groups, semantic switches, registers and parameters at -O3 (% change vs -O3)\n")
        names = [v for v in allv if v.startswith("O3-") and not (v.startswith("O3-no-") and len(R[v]["flags"].split()) == 2)
                 and not v.startswith("O3-rep") and not v.startswith("O3-znver4") and not v.startswith("O3-x86") and v not in ("O3-avx2", "O3-bmi", "O3-mtune-znver4")]
        print(table(R, names, pct))
        print()
        for v in names:
            print("- `%s`: `%s`" % (v, R[v]["flags"]))
        print()
    if want("o2plus"):
        print("### -O2 plus one -O3-only flag (% change vs plain -O2)\n")
        names = [v for v in allv if v.startswith("O2+")] + [v for v in ["O2-no-tree-vectorize", "O3"] if v in R]
        print(table(R, names, pct, ref="O2"))
        print()
    if want("o1") or want("o1plus"):
        print("### -O1 plus one flag (leave-one-in; % change vs plain -O1)\n")
        names = [v for v in allv if v.startswith("O1+")] + [v for v in ["O2", "O3"] if v in R]
        
        names.sort(key=lambda v: five_score(R, v, "O1"))
        print(table(R, names, pct, ref="O1"))
        print()
    if want("o1") or want("o1minus"):
        print("### -O1 minus one flag (% change vs plain -O1)\n")
        names = [v for v in allv if v.startswith("O1-no-")]
        names.sort(key=lambda v: -(five_score(R, v, "O1")[0]))
        print(table(R, names, pct, ref="O1"))
        print()
    if want("kernels"):
        ks = ["loops:" + n for n in LOOPS] + ["pb:" + n for n in PBK]
        names = [v for v in ["O0", "O1", "O2", "O3-znver4", "O3-no-tree-loop-vectorize", "O3-no-ivopts", "O3-unroll-all"] if v in R]
        names += [v for v in allv if v.startswith("gpucc") and "off" not in v]
        print("### Loop kernels and PolyBench, per kernel (ratio to gcc -O3; instructions / cycles)\n")
        print("| kernel | " + " | ".join(names) + " |")
        print("|---|" + "---:|" * len(names))
        for w in ks:
            print("| %s | %s |" % (w, " | ".join("%s / %s" % (xr(ratio(R, v, w, 0)), xr(ratio(R, v, w, 1))) for v in names)))
        print()
    if want("abs"):
        print("### Absolute counters, gcc -O3\n")
        print("| workload | instructions | cycles | IPC | branches | branch misses | hot .text bytes |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for w in PROG + ["loops:" + n for n in LOOPS] + ["pb:" + n for n in PBK]:
            d = R["O3"]["w"].get(w)
            if d:
                print("| %s | %d | %d | %.2f | %s | %s | %s |" % (w, d[0], d[1], d[0] / d[1], d[4], d[5], d[3]))
        print()
    if want("bare"):
        print("### The -O1 core (ratio to gcc -O3; instructions / cycles)\n")
        names = [v for v in ["O0", "O1bare", "O1bare+jump-tables", "O1bare+inline", "O1bare+inline+jt", "O1bare+inline+jt+gbp",
                             "O1bare+ssa-core", "O1bare+ssa-core+inline", "O1bare+ssa-core+inline+jt+gbp",
                             "O1bare+ssa-core+inline+jt+gbp+rtl", "O1bare+loops", "Og", "O1", "O2", "O3"] if v in R]
        names += [v for v in allv if v.startswith("gpucc")]
        print(table(R, names, xr))
        print()
    if want("bareplus"):
        print("### Bare -O1 plus one flag (% change vs bare -O1)\n")
        names = [v for v in allv if v.startswith("O1bare+")]
        names.sort(key=lambda v: five_score(R, v, "O1bare"))
        print(table(R, names, pct, ref="O1bare"))
        print()
    if want("floor"):
        print("### Cycle spread among builds that execute the same instruction count as -O3\n")
        print("| workload | builds | median | 90th percentile | maximum |")
        print("|---|---:|---:|---:|---:|")
        for w in PROG + ["loops:" + n for n in LOOPS] + ["pb:" + n for n in PBK]:
            ref = R["O3"]["w"].get(w)
            xs = []
            for v in allv:
                d = R[v]["w"].get(w)
                if v != "O3" and d and ref and abs(d[0] / ref[0] - 1) < 2e-5:
                    xs.append(d[1] / ref[1])
            xs.sort()
            if len(xs) >= 5:
                print("| %s | %d | %s | %s | %s |" % (w, len(xs), pct(xs[len(xs) // 2]), pct(xs[int(len(xs) * 0.9)]), pct(xs[-1])))
        print()


if __name__ == "__main__":
    main()
