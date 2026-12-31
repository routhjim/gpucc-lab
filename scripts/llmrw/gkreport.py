#!/usr/bin/env python3
"""gkreport: the tables of docs/llm-gpu-kernels.md from gkbench.py's bench.json and llmgk.py's
check.json / controls.json.   gkreport.py UNITS.json --bench bench.json"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import llmgk as K  # noqa: E402


def ms(v):
    if v is None:
        return "-"
    return "%.3f" % v if v < 10 else "%.2f" % v if v < 100 else "%.1f" % v if v < 1000 else "%.0f" % v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("units"); ap.add_argument("--bench", required=True)
    a = ap.parse_args()
    bench = json.load(open(a.bench))
    units = K.load_units(a.units, [])
    print("### Verification\n")
    print("| unit | function | reply | variants accepted (attempt) | kernels | cases run instrumented | GPU kernel runs compared | overlap refusals seen | fallback runs | result with FP contraction on |")
    print("|---|---|---|---|---:|---:|---:|---:|---:|---|")
    tot = {}
    for u in units:
        p = u.path("check.json")
        if not os.path.exists(p):
            continue
        c = json.load(open(p))
        st = c["stats"]
        for k, v in st.items():
            tot[k] = tot.get(k, 0) + v
        var = c.get("variants", {})
        contr = "; ".join(sorted(set("differs in the last place" if k.get("contraction") else "identical" for v in var.values() for k in v["kernels"])))
        print("| %s | `%s` | %s | %s | %d | %d | %d | %d | %d | %s |" % (
            u.name, u.fn, c["status"] if c["status"] != "accepted" else "kernels", ", ".join("%s (%d)" % (v, var[v]["attempt"]) for v in var) or "-",
            st["accepted"], st["shadow_cases"], st["gpu_runs"], st["overlap_refusals"], st["fallback_runs"], contr))
    print("| **total** | | | | %d | %d | %d | %d | %d | |" % (tot.get("accepted", 0), tot.get("shadow_cases", 0), tot.get("gpu_runs", 0), tot.get("overlap_refusals", 0), tot.get("fallback_runs", 0)))
    cp = os.path.join(os.path.dirname(os.path.abspath(a.units)), "controls.json")
    if os.path.exists(cp):
        print("\n### Planted wrong proposals\n\n| unit | control | what was planted | rejected by |\n|---|---|---|---|")
        for c in json.load(open(cp)):
            what = ""
            for line in open(os.path.join(os.path.dirname(cp), c["unit"], "controls", c["control"] + ".txt")):
                if line.startswith("note: PLANTED CONTROL: "):
                    what = line[len("note: PLANTED CONTROL: "):].strip()
            print("| %s | %s | %s | %s |" % (c["unit"], c["control"], what, ("`%s`" % c["by"]) if c["caught"] else "**NOT CAUGHT**"))
    print("\n### Times (ms per call of the function, minimum over rounds)\n")
    cross = []
    for u in units:
        b = bench.get(u.name)
        if not b:
            continue
        names = []
        for s in b["sizes"]:
            for n in s["variants"]:
                if n not in names:
                    names.append(n)
        gks = [n for n in names if n.startswith("gk-")]
        print("**%s** (`%s`)\n" % (u.name, u.fn))
        hdr = ["size", "gcc -O3", "gcc -O3 znver4", "gpucc", "gpucc -fvectorize"]
        cols = {}
        for g in gks:
            # the main variant in full; the per-sweep variant of a function that has a time-loop variant without its first call
            cols[g] = ["first_ms", "steady_ms", "copy_in_ms", "kernel_ms", "copy_out_ms"] if g == gks[0] else ["steady_ms", "copy_in_ms", "kernel_ms", "copy_out_ms", "gpu_calls"]
            nm = {"first_ms": g[3:] + ": first call", "steady_ms": g[3:] + ": steady", "copy_in_ms": "copy in", "kernel_ms": "kernel", "copy_out_ms": "copy out", "gpu_calls": "kernel calls"}
            hdr += [nm[c] for c in cols[g]]
        hdr += ["best CPU / best GPU"]
        print("| " + " | ".join(hdr) + " |\n|" + "---|" + "---:|" * (len(hdr) - 1))
        first_win = {}
        for s in b["sizes"]:
            v = s["variants"]
            def g(n, k="steady_ms"):
                return v.get(n, {}).get(k)
            row = [s["label"]] + [ms(g(n)) + ("" if v.get(n, {}).get("same_result", True) else " (!)") for n in ("gcc-O3", "gcc-znver4", "gpucc", "gpucc-vec")]
            cpu = [x for x in (g("gcc-O3"), g("gcc-znver4"), g("gpucc"), g("gpucc-vec")) if x]
            best_gpu = None
            for n in gks:
                d = v.get(n, {})
                ok = d.get("same_result") and not d.get("failed")
                row += [(str(d.get(c, "-")) if c == "gpu_calls" else ms(d.get(c)) + ("" if ok or c != "steady_ms" else " (!)")) for c in cols[n]]
                if ok and d.get("steady_ms"):
                    best_gpu = min(best_gpu or 1e30, d["steady_ms"])
                    for ref in ("gcc-O3", "gcc-znver4", "gpucc", "gpucc-vec"):
                        if g(ref) and d["steady_ms"] < g(ref):
                            first_win.setdefault((n, ref), s["label"])
                        elif (n, ref) in first_win and g(ref):
                            first_win[(n, ref)] = None if first_win[(n, ref)] is None else first_win[(n, ref)]
            row.append("%.2fx" % (min(cpu) / best_gpu) if cpu and best_gpu else "-")
            print("| " + " | ".join(row) + " |")
        print()
        for n in gks:
            cross.append((u.name, n, [first_win.get((n, r)) or "never" for r in ("gcc-O3", "gcc-znver4", "gpucc", "gpucc-vec")]))
    print("### Crossover: smallest measured size from which the GPU variant's steady call is faster\n")
    print("| unit | variant | vs gcc -O3 | vs gcc -O3 znver4 | vs gpucc | vs gpucc -fvectorize |\n|---|---|---|---|---|---|")
    for name, n, c in cross:
        print("| %s | %s | %s |" % (name, n, " | ".join(c)))


if __name__ == "__main__":
    main()
