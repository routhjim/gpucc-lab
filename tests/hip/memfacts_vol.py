#!/usr/bin/env python3
"""memfacts_vol.py <object file>: count, per function of tests/hip/memfacts_vol.c, the instructions with a
memory operand that is not in the frame; a function named v<N>_... or p<N>_... must have exactly N."""
import re, subprocess, sys
out = subprocess.run(["objdump", "-d", "--no-show-raw-insn", sys.argv[1]], capture_output=True, text=True).stdout
fn, cnt, bad = None, {}, 0
for line in out.splitlines():
    m = re.match(r"^[0-9a-f]+ <(\w+)>:", line)
    if m:
        fn = m.group(1); cnt[fn] = 0; continue
    if fn is None or "\t" not in line: continue
    ins = line.split("\t", 2)[-1]
    if ins.startswith("ret"): fn = None; continue   # (what follows is padding)
    if ins.startswith(("lea", "nop", "push", "pop", "call", "jmp")): continue
    if re.search(r"\((%r(?!bp|sp|ip)\w+)[,)]", ins): cnt[fn] += 1
for f, c in cnt.items():
    m = re.match(r"[vp](\d+)_", f)
    if not m: continue
    if c != int(m.group(1)):
        print(f"{f}: {c} memory accesses, expected {m.group(1)}"); bad = 1
sys.exit(bad)
