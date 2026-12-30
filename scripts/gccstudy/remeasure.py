#!/usr/bin/env python3
"""Second look at cycle counts that do not fit their instruction counts.

  remeasure.py <results.csv> <variants.txt> <cpu> [--threshold 4] [--ref O3] [--list] [--part k/n]
  remeasure.py --merge <results.csv> <patch file>...      apply the patch files written by --part runs

A variant is suspicious when, on some workload, its instruction count is within 5% of the reference but
its cycle count is more than the threshold (percent; 2.5x the threshold for the small kernels) above what
the instruction count predicts: that is either a real effect of code layout, scheduling or branch
prediction, or another job sharing the core during the first measurement.
Each suspicious variant is rebuilt if its executables are gone, measured again on <cpu>, and every CSV
row keeps the lower of the two cycle counts (interference only ever adds cycles). The CSV is rewritten
in place; rerun until the list stops shrinking.
"""
import csv, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.environ["GCCSTUDY_WORK"]


def apply(rows, text):
    """Lower the cycle count of every row for which `text` (CSV rows from ablate.py measure) has a lower one."""
    key = {(r["variant"], r["workload"]): r for r in rows}
    n = 0
    for l in text.splitlines():
        w = l.split(",")
        r = key.get((w[0], w[1])) if len(w) > 3 else None
        if r and w[3] and r["cycles"] and w[2] and r["instr"] and int(w[3]) < int(r["cycles"]):
            if int(r["cycles"]) > 1.02 * int(w[3]):
                n += 1
            r["cycles"] = w[3]
    return n


def save(path, rows, fields):
    with open(path + ".tmp", "w", newline="") as f:
        wr = csv.DictWriter(f, fields, lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)
    os.replace(path + ".tmp", path)


def main():
    a = sys.argv[1:]
    thr = 4.0
    ref = "O3"
    part = None
    if "--threshold" in a:
        i = a.index("--threshold"); thr = float(a[i + 1]); del a[i:i + 2]
    if "--ref" in a:
        i = a.index("--ref"); ref = a[i + 1]; del a[i:i + 2]
    if "--part" in a:            # k/n: this process takes every n-th suspicious variant and only writes a patch file
        i = a.index("--part"); part = [int(x) for x in a[i + 1].split("/")]; del a[i:i + 2]
    only_list = "--list" in a
    a = [x for x in a if x != "--list"]
    if a and a[0] == "--merge":  # remeasure.py --merge results.csv patch...
        rows = list(csv.DictReader(open(a[1])))
        for pf in a[2:]:
            print("%s: %d rows improved by more than 2%%" % (pf, apply(rows, open(pf).read())))
        save(a[1], rows, list(rows[0].keys()))
        return
    path, vfile, cpu = a[0], a[1], a[2]
    rows = list(csv.DictReader(open(path)))
    fields = list(rows[0].keys())
    flags = {}
    for l in open(vfile):
        l = l.split("#")[0].strip()
        if l:
            flags[l.split()[0]] = l.split()[1:]
    base = {r["workload"]: r for r in rows if r["variant"] == ref}
    sus = []
    for r in rows:
        b = base.get(r["workload"])
        if not b or not r["instr"] or not b["instr"] or r["variant"] not in flags or r["workload"] == "loops":
            continue
        di = int(r["instr"]) / int(b["instr"])
        dc = int(r["cycles"]) / int(b["cycles"])
        # only a cycle count that is high for an (almost) unchanged instruction count is suspicious;
        # a large instruction change legitimately changes instructions per cycle
        small = ":" in r["workload"]
        if abs(di - 1) < 0.05 and (dc / di - 1) * 100 > (2.5 * thr if small else thr) and r["variant"] not in sus:
            sus.append(r["variant"])
    print("%d suspicious variants: %s" % (len(sus), " ".join(sus)), flush=True)
    if only_list:
        return
    todo = sus + [ref]
    if part:
        todo = todo[part[0]::part[1]]
    for v in todo:
        if not os.path.exists(os.path.join(WORK, "keep", v, "sizes.txt")):
            subprocess.run([sys.executable, os.path.join(HERE, "ablate.py"), "build", v, cpu] + flags[v])
        p = subprocess.run([sys.executable, os.path.join(HERE, "ablate.py"), "measure", v, cpu, "--reps", "3"],
                           stdout=subprocess.PIPE, text=True)
        if part:
            with open("%s.patch%d" % (path, part[0]), "a") as f:
                f.write(p.stdout)
            print("  %s measured" % v, flush=True)
        else:
            print("  %s: %d rows improved by more than 2%%" % (v, apply(rows, p.stdout)), flush=True)
            save(path, rows, fields)


if __name__ == "__main__":
    main()
