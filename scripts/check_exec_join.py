#!/usr/bin/env python3
"""Static check of AMDGPU device code for vector-register writes that can never take effect.

Where the lanes of a wave meet again after an `if` or a loop, the block starts by widening EXEC
(`s_or_b32 exec_lo, exec_lo, sN`). A block that is only ever entered through `s_cbranch_execz` is
entered with no lane active, so a vector-register write between its first instruction and that
`s_or` writes nothing, and the code behind it reads a stale register in every lane. ROCm's clang
(LLVM 22) emits this when its register allocator inserts a copy, a reload or a rematerialised
constant at the top of such a block. docs/amd-toolchain.md has the case this was found on.

A second defect: a write to lanes that belong to the caller. Scalars that do not fit in scalar registers
live in the lanes of vector registers, and those are copied with all lanes switched on
(`s_or_saveexec_b32 sN, -1` ... `s_mov_b32 exec_lo, sN`). The register allocator can put a copy of an
ordinary vector register between these two instructions. If its target is a callee-saved register, the
function has saved only the lanes that were active at its entry, so the other lanes come back changed.
A caller that keeps its return address there jumps to a wild address. Reported: every function (not a
kernel, which has no caller) that writes a callee-saved register with all lanes on without having saved
it with all lanes on.

Input: the output of `llvm-objdump -d --no-show-raw-insn` for a device object, on stdin or in files.
Exit status 1 if either is found.

Not detected: the first misplacement in a block that is also entered with some lanes active. There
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

ALL_ON = re.compile(r'^s_(or|xor|orn2|or_not1)_saveexec_b(32|64) [^,]+, -1$|^s_mov_b(32|64) exec(_lo)?, -1$')
SETS_EXEC = re.compile(r'^(s_\w+ exec(_lo|_hi)?,|s_\w*saveexec|v_cmpx)')
SAVE = re.compile(r'^scratch_store_b(?:32|64|96|128) off, (v\S+),')

def numbers(reg):
    m = re.match(r'v(?:(\d+)|\[(\d+):(\d+)\])', reg)
    return range(int(m.group(1) or m.group(2)), int(m.group(1) or m.group(3)) + 1)

def check_callers_lanes(lines, name):
    found = []; func = '?'; here = []; saved = set(); all_on = kernel = False
    def done():
        if not kernel: found.extend(here)      # (a kernel has no caller)
    for line in lines:
        m = SYM.match(line)
        if m: done(); func = m.group(1); here = []; saved = set(); all_on = kernel = False; continue
        m = INS.match(line)
        if not m: continue
        text = m.group(1)
        if text.startswith('s_endpgm'): kernel = True; continue
        if ALL_ON.match(text): all_on = True; continue
        if SETS_EXEC.match(text): all_on = False; continue
        if not all_on: continue
        w = SAVE.match(text)
        if w: saved.update(numbers(w.group(1))); continue
        for part in text.split('::'):
            if not vector_write(part): continue
            for r in numbers(part.split()[1]):
                if r >= 40 and r % 16 >= 8 and r not in saved: here.append((name, func, int(m.group(2), 16), text, r))   # v40-v47, v56-v63, ...
    done()
    return found

if __name__ == '__main__':
    bad = []; lanes = []
    for p in sys.argv[1:] or ['<stdin>']:
        lines = (open(p, errors='replace') if sys.argv[1:] else sys.stdin).readlines()
        bad += check(lines, p); lanes += check_callers_lanes(lines, p)
    for (p, f, a, text, w) in bad:
        print(f'{p}: {f[:60]} at 0x{a:x}: `{text}` runs with no lane active (in front of `{w}`)')
    print(f'exec-join check: {len(bad)} vector write(s) that can never take effect')
    for (p, f, a, text, r) in lanes:
        print(f'{p}: {f[:60]} at 0x{a:x}: `{text}` runs with all lanes on and changes lanes of v{r} that belong to the caller')
    print(f"caller's-lanes check: {len(lanes)} write(s) to lanes that were not saved")
    sys.exit(1 if bad or lanes else 0)
