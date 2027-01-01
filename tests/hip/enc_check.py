#!/usr/bin/env python3
"""enc_check.py <enc_check binary>: every IR op with every general register in each field. What the disassembler reads must be what it
reads for the reference registers with the names exchanged. A register an op cannot encode (jump tables with R13, once) shows here."""
import collections, os, re, subprocess, sys, tempfile
N = ["rax rcx rdx rbx rsp rbp rsi rdi".split() + [f"r{i}" for i in range(8, 16)],
     "eax ecx edx ebx esp ebp esi edi".split() + [f"r{i}d" for i in range(8, 16)],
     "ax cx dx bx sp bp si di".split() + [f"r{i}w" for i in range(8, 16)],
     "al cl dl bl spl bpl sil dil".split() + [f"r{i}b" for i in range(8, 16)]]
WHICH = {n: (w, r) for w, l in enumerate(N) for r, n in enumerate(l)}
REF = (6, 7, 3)          # rsi, rdi, rbx
IR = list(re.findall(r'\bIR_[A-Z0-9_]+', re.sub(r'//.*', '', re.search(r'enum[^{]*\{([^}]*IR_MOV_RR64[^}]*)\}', open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../src/gpu_ir.cuh')).read())[1])))
P32_ENC, VEX = IR.index('IR_P32_ENC'), IR.index('IR_VEX')
with tempfile.TemporaryDirectory() as W:
    recs = [tuple(map(int, l.split())) for l in subprocess.run([os.path.abspath(sys.argv[1]), W + "/b"], capture_output=True, text=True, check=True).stdout.splitlines()]
    dis = subprocess.run(["objdump", "-D", "-b", "binary", "-m", "i386:x86-64", "-w", "--no-show-raw-insn", W + "/b"], capture_output=True, text=True).stdout
at = {}
for l in dis.splitlines():
    m = re.match(r"\s*([0-9a-f]+):\t(.*)", l)
    if m: at[int(m[1], 16)] = m[2].split("#")[0].strip()
keys = sorted(at); import bisect
def text(off, n):
    """The instructions of one op; jumps inside it by the number of the instruction they go to, others as they are from its end."""
    i = bisect.bisect_left(keys, off); ks = []
    while i < len(keys) and keys[i] < off + n: ks.append(keys[i]); i += 1
    if not ks or ks[0] != off: return ["does not start here"]
    r = []
    for j, k in enumerate(ks):
        t = at[k]; end = ks[j + 1] if j + 1 < len(ks) else off + n
        m = re.match(r"(j\w+|call)\s+0x([0-9a-f]+)$", t)
        if m: d = int(m[2], 16); t = f"{m[1]} " + (f"#{ks.index(d)}" if d in ks else f"end{d - off - n:+d}")
        t = re.sub(r"(-?0x[0-9a-f]+)\(%rip\)", lambda m: f"end{end + int(m[1], 16) - off - n:+d}(%rip)", t)
        r.append(re.sub(r"\s+", " ", t))
    if at and ks[-1] in at and i < len(keys) and keys[i] != off + n: r.append("runs over its end")
    return r
def name(t, f): return re.sub(r"%(\w+)", lambda m: "%" + (N[WHICH[m[1]][0]][f.get(WHICH[m[1]][1], WHICH[m[1]][1])] if m[1] in WHICH else m[1]), t)
bad = collections.OrderedDict(); ref = {}; n = 0; none = set()
for off, ln, op, g, a, b, x in recs:
    t = text(off, ln)
    # (small pointers: the stub pushes the numbers of both registers, and with one register for both it is another stub)
    if op == P32_ENC: g = (g, a == b); t = ["push numbers ok" if s == f"push $0x{v:x}" else s for s in t for v in [(b | a << 4) | (0xffffffffffffff00 if a >= 8 else 0)]]
    if g in none: continue
    if g not in ref and VEX == op and (len(t) != 1 or '(bad)' in t[0] or t[0].startswith('does')): none.add(g); continue      # not at this width
    if g not in ref:
        ref[g] = [re.sub(r"%(\w+)", lambda m: "%" + (N[WHICH[m[1]][0]][REF[0]] if m[1] in WHICH and WHICH[m[1]][1] == a else m[1]), s) for s in t] if op == P32_ENC and a == b else t
        continue
    f = {r: v for r, v in zip(REF, (a, b, x)) if v >= 0}
    if op == P32_ENC and a == b: f = {REF[0]: a}
    n += 1
    want = [name(s, f) for s in ref[g]]
    # (a displacement of 0 may be written out or not, and a prefix without effect be there)
    z = lambda l: [re.sub(r"^rex ", "", re.sub(r"\b0x0\(", "(", s)) for s in l]
    if z(t) != z(want): bad.setdefault(op, []).append((N[0][a] if a >= 0 else "-", N[0][b] if b >= 0 else "-", N[0][x] if x >= 0 else "-", want, t))
for op, l in bad.items():
    print(f"{IR[op]}: {len(l)} register choices wrong, for example r1 {l[0][0]}, r2 {l[0][1]}, index {l[0][2]}:\n    want {'; '.join(l[0][3])}\n    got  {'; '.join(l[0][4])}")
    for k in range(3): print("    registers in field", k + 1, "where it is wrong:", " ".join(sorted({e[k] for e in l})))
vex = {g for o, l, op, g, *z in recs if op == VEX}
if len(none) * 2 > len(vex): print(f"{len(none)} of {len(vex)} vector forms are no instruction"); bad.setdefault(VEX, [])
print(f"{n} codes of {len({r[2] for r in recs})} ops, {sum(map(len, bad.values()))} wrong"); sys.exit(bool(bad))
