#!/usr/bin/env python3
"""samecode.py <dir> <dir>...: the objects of the first directory and those of every other one hold the same
functions with the same code. Where a function or a literal lies in its section may differ (it does between runs
of a batch), so addresses are left out and data references keep only their section. Exit 1 on a difference."""
import os, re, subprocess, sys
def functions(d):
    r = {}
    names = sorted(n for n in os.listdir(d) if n.endswith(".o"))
    for n in names:
        t = subprocess.run(["objdump", "-dr", "--no-show-raw-insn", os.path.join(d, n)], capture_output=True, text=True, check=True).stdout
        for m in re.finditer(r"^[0-9a-f]+ <(.+)>:\n((?:.+\n)*)", t, re.M):
            b = re.sub(r"^\s*[0-9a-f]+:\s*", "", m[2], flags=re.M)         # addresses of instructions and relocations
            b = re.sub(r"\b[0-9a-f]+ (<[^>\n]+>)", r"\1", b)                # branch targets: symbol + offset only
            b = re.sub(r"(R_X86_64_\w+\s+\.[\w.]+)[+-]0x[0-9a-f]+", r"\1", b)
            r.setdefault((n, m[1]), []).append(b)
    return names, {k: sorted(v) for k, v in r.items()}
ref_names, ref = functions(sys.argv[1])
bad = not ref
for d in sys.argv[2:]:
    names, f = functions(d)
    diff = sorted(k for k in ref.keys() | f.keys() if ref.get(k) != f.get(k))
    if names != ref_names or diff:
        bad = True; print(f"{os.path.basename(d)}: {len(names)} objects (expected {len(ref_names)}), {len(diff)} functions differ: " + ", ".join(f"{n}:{s}" for n, s in diff[:6]))
if not bad: print(f"{len(ref_names)} objects, {len(ref)} functions, {len(sys.argv) - 1} compiles")
sys.exit(bad)
