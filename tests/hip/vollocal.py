#!/usr/bin/env python3
"""vollocal.py <object>: frame accesses inside the loops of tests/hip/vollocal.c (see there); exit 1 on a wrong count."""
import re, subprocess, sys
t = subprocess.run(["objdump", "-d", "--no-show-raw-insn", sys.argv[1]], capture_output=True, text=True, check=True).stdout
bad = seen = 0
for m in re.finditer(r"<((?:v_\d_|p_)\w+|big)>:\n(.*?)(?=\n\n|\Z)", t, re.S):
    name, L = m[1], [(int(a, 16), i) for a, i in re.findall(r"^\s*([0-9a-f]+):\s+(.*)$", m[2], re.M)]
    acc = 0
    back = [(int(i.split()[1], 16), a) for a, i in L if re.match(r"j\w+\s+[0-9a-f]+ ", i) and int(i.split()[1], 16) <= a]
    for a, i in L:
        if any(lo <= a <= hi for lo, hi in back) and re.search(r"\(%r[bs]p\)", i) and not i.startswith("lea"):
            acc += 2 if re.match(r"(add|sub|xor|or|and)\w*\s.*,-?\w*\(%r[bs]p\)$", i) else 1
    want = int(name[2]) if name[0] == "v" else 0
    seen += 1
    if acc != want or not back: print(f"{name}: {acc} frame accesses in the loop, expected {want}"); bad = 1
if seen != 12: print(f"{seen} functions found, expected 12"); bad = 1
sys.exit(bad)
