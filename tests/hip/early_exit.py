#!/usr/bin/env python3
"""early_exit.py <object> <function> ...: in each function some way from the entry reaches a `ret` without a `push` or a
frame (`sub ...,%rsp`) on it, wherever the blocks stand. Prints the functions where none does."""
import re, subprocess, sys
fn, code = None, {}
for l in subprocess.run(["objdump", "-d", "--no-show-raw-insn", sys.argv[1]], capture_output=True, text=True).stdout.splitlines():
    m = re.match(r"^[0-9a-f]+ <(\w+)>:", l)
    if m: fn = m.group(1); code[fn] = []; continue
    m = re.match(r"^\s*([0-9a-f]+):\s+(\S+)\s*(\S*)", l)
    if m and fn: code[fn].append((int(m.group(1), 16), m.group(2), m.group(3), l))
def early(f):
    c = code.get(f, []); at = {x[0]: i for i, x in enumerate(c)}; todo, seen = [0], set()
    while todo:
        i = todo.pop()
        if i in seen or i >= len(c): continue
        seen.add(i); _, op, arg, line = c[i]
        if op.startswith("ret"): return True
        if op.startswith("push") or op.startswith("call") or (op.startswith("sub") and line.rstrip().endswith("%rsp")): continue
        if op.startswith("j") and re.fullmatch(r"[0-9a-f]+", arg) and int(arg, 16) in at: todo.append(at[int(arg, 16)])
        if not op.startswith("jmp"): todo.append(i + 1)
    return False
bad = [f for f in sys.argv[2:] if not early(f)]
print(*bad); sys.exit(bool(bad))
