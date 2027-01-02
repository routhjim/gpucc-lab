#!/usr/bin/env python3
"""memfacts_vol.py <object file>: look at the instructions with a memory operand outside the frame, per
function of tests/hip/memfacts_vol.c. A function named v<N>_ or p<N>_ must have exactly N; o<N>_ N with
growing displacements; c<N>_ N with a conditional jump between the first and the last; w<B>_ exactly one,
B bits wide."""
import re, subprocess, sys
out = subprocess.run(["objdump", "-d", "--no-show-raw-insn", sys.argv[1]], capture_output=True, text=True).stdout
R8 = r"%([abcd]l|[sd]il|r\d+b)"; R16 = r"%([abcd]x|[sd]i|r\d+w)\b"; R32 = r"%(e\w\w|r\d+d)"
def width(ins):
    mn = ins.split()[0]
    if mn.startswith(("movzb", "movsb")): return 8
    if mn.startswith(("movzw", "movsw")): return 16
    if mn.startswith("movsl"): return 32
    regs = re.sub(r"\([^)]*\)", "", ins)
    if re.search(R32, regs): return 32
    if re.search(R16, regs): return 16
    if re.search(R8, regs): return 8
    if "%r" in regs: return 64
    return {"b": 8, "w": 16, "l": 32, "q": 64}.get(mn[-1], 0)
fn, acc, bad = None, {}, 0       # acc[function]: list of (displacement, conditional jumps so far, width)
jcc = 0
for line in out.splitlines():
    m = re.match(r"^[0-9a-f]+ <(\w+)>:", line)
    if m:
        fn = m.group(1); acc[fn] = []; jcc = 0; ret = False; continue
    if fn is None or "\t" not in line: continue
    ins = line.split("\t", 2)[-1]
    if ins.startswith("ret"): ret = True; continue   # (arms moved behind the function may follow, or padding)
    if ret and re.match(r"int3|add\s+%al,\(%rax\)", ins): fn = None; continue   # the end: zeros, or constants behind int3
    if ins.startswith("j") and not ins.startswith("jmp"): jcc += 1; continue
    if ins.startswith(("lea", "nop", "push", "pop", "call", "jmp")): continue
    m = re.search(r"(-?0x[0-9a-f]+)?\((%r(?!bp|sp|ip)\w+)[,)]", ins)
    if m: acc[fn].append((int(m.group(1) or "0", 16), jcc, width(ins)))
for f, a in acc.items():
    m = re.match(r"([vpocw])(\d+)_", f)
    if not m: continue
    kind, n = m.group(1), int(m.group(2))
    want = 1 if kind == "w" else n
    err = None
    if len(a) != want: err = f"{len(a)} memory accesses, expected {want}"
    elif kind == "o" and [x[0] for x in a] != sorted(x[0] for x in a): err = f"accesses out of order: displacements {[x[0] for x in a]}"
    elif kind == "c" and a[0][1] == a[-1][1]: err = "the last access runs unconditionally"
    elif kind == "w" and a[0][2] != n: err = f"{a[0][2]} bits wide, expected {n}"
    if err: print(f"{f}: {err}"); bad = 1
sys.exit(bad)
