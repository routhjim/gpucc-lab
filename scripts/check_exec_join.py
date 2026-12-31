#!/usr/bin/env python3
"""Static check of AMDGPU device code for vector-register writes that can never take effect.

Where the lanes of a wave meet again after an `if` or a loop, the block starts by widening EXEC
(`s_or_b32 exec_lo, exec_lo, sN`). A block that is only ever entered through `s_cbranch_execz` is
entered with no lane active, so a vector-register write between its first instruction and that
`s_or` writes nothing, and the code behind it reads a stale register in every lane. ROCm's clang
(LLVM 22) emits this when its register allocator inserts a copy, a reload or a rematerialised
constant at the top of such a block. docs/amd-toolchain.md has the case this was found on.

Input: the output of `llvm-objdump -d --no-show-raw-insn` for a device object, on stdin or in files.
Exit status 1 if such a write exists.

Not detected: the same misplacement in a block that is also entered with some lanes active. There
the write reaches those lanes and misses the others, and the code looks the same as a branch that
was merged with a copy of the join block, which is correct.
"""
import re, sys

INS = re.compile(r'^\t(.*?)\s*// ([0-9A-Fa-f]+):')
SYM = re.compile(r'^[0-9A-Fa-f]+ <(.+)>:')
WIDEN = re.compile(r'^s_or_b(32|64)\s+exec(_lo)?,\s*exec(_lo)?,')
# What the register allocator inserts at the top of a block: register copies, rematerialised
# constants, reloads from the stack, scalar spills and reloads through the lanes of a vector register
# (those are not masked by EXEC). Anything else in front of the EXEC instruction (mask arithmetic on
# EXEC, ordinary code of a branch that was merged with a copy of the join block) is not this defect.
RA_VECTOR = re.compile(r'^(v_mov_b(16|32)_e(32|64)\b|v_dual_mov_b32\b|scratch_load_)')
RA_SCALAR = re.compile(r'^(s_mov_b(32|64)\s+s[^,]*,\s*\S+$|v_readlane_b32\b|v_writelane_b32\b|s_delay_alu\b|s_waitcnt\b|s_clause\b|s_nop\b)')
NO_VDEF = ('v_writelane', 'global_store', 'flat_store', 'scratch_store', 'ds_store', 'ds_write', 'buffer_store', 'v_cmp', 's_',
           'v_nop', 'global_atomic', 'flat_atomic', 'ds_atomic')
VREG = re.compile(r'^v(\d+|\[\d+:\d+\])(\.[lh])?$')

def vector_write(ins):
    for part in ins.split('::'):
        m = re.match(r'(\S+)\s+([^,\s]+)', part.strip())
        if m and not m.group(1).startswith(NO_VDEF) and VREG.match(m.group(2)): return True
    return False

def check(lines, name):
    code = []; entry = {}; func = '?'       # code: (addr, text, function); entry: addr -> kinds of entry
    for line in lines:
        m = SYM.match(line)
        if m: func = m.group(1); continue
        m = INS.match(line)
        if not m: continue
        addr = int(m.group(2), 16); text = m.group(1)
        code.append((addr, text, func))
    seen_funcs = set()
    for k, (addr, text, f) in enumerate(code):
        if f not in seen_funcs: seen_funcs.add(f); entry.setdefault(addr, set()).add('entry')
        mn = text.split()[0] if text else ''
        if mn == 's_branch' or mn.startswith('s_cbranch'):
            try: d = int(text.split()[1], 0)            # printed as an unsigned 16-bit number: 65180 is -356
            except (IndexError, ValueError): continue
            tgt = addr + 4 + 4 * (d - 0x10000 if d >= 0x8000 else d)
            entry.setdefault(tgt, set()).add('execz' if mn == 's_cbranch_execz' else 'other')
        elif mn == 's_getpc_b64' and k + 1 < len(code):
            # long branch: s_getpc; s_add_u32 lo, lo, <distance from the next instruction>; s_addc; s_setpc
            m = re.match(r's_add_u32 \S+ \S+ (\S+)$', code[k + 1][1].replace(',', ''))
            if m:
                try: d = int(m.group(1), 0)
                except ValueError: d = 0
                if d >= 1 << 31: d -= 1 << 32
                if d: entry.setdefault(addr + 4 + d, set()).add('other')
    found = []
    for k, (addr, text, f) in enumerate(code):
        if entry.get(addr) != {'execz'} or k == 0: continue
        prev = code[k - 1][1].split()[0]
        if prev not in ('s_branch', 's_setpc_b64', 's_endpgm'): continue     # can be reached by falling through
        dead = []
        for (a2, t2, _) in code[k:k + 64]:
            if WIDEN.match(t2):
                for d in dead: found.append((name, f, d[0], d[1], t2))
                break
            if a2 != addr and a2 in entry: break                              # another block starts here
            if RA_VECTOR.match(t2):
                if vector_write(t2): dead.append((a2, t2))
            elif not RA_SCALAR.match(t2): break                               # ordinary code: not this pattern
    return found

if __name__ == '__main__':
    bad = []
    if len(sys.argv) > 1:
        for p in sys.argv[1:]: bad += check(open(p, errors='replace'), p)
    else:
        bad = check(sys.stdin, '<stdin>')
    for (p, f, a, text, w) in bad:
        print(f'{p}: {f[:60]} at 0x{a:x}: `{text}` runs with no lane active (in front of `{w}`)')
    print(f'exec-join check: {len(bad)} vector write(s) that can never take effect')
    sys.exit(1 if bad else 0)
