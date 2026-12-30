#!/usr/bin/env python3
"""Checks every encoding written by enc_check against objdump: usage enc_check.py <enc_check binary> <workdir>"""
import subprocess, sys, re, os
tool, work = sys.argv[1], sys.argv[2]
binf = os.path.join(work, "enc.bin")
names = subprocess.run([tool, "bin", binf], capture_output=True, text=True, check=True).stdout.split("\n")
names = [l.split() for l in names if l]
dis = subprocess.run(["objdump", "-D", "-b", "binary", "-mi386:x86-64", "--no-show-raw-insn", binf],
                     capture_output=True, text=True, check=True).stdout
at = {}
for line in dis.split("\n"):
    m = re.match(r"\s*([0-9a-f]+):\s+(\S+)(.*)", line)
    if m: at[int(m.group(1), 16)] = (m.group(2), m.group(3))
# objdump's name for a table row
alias = {"VMOVD_GX": "vmovd", "VMOVQ_GX": "vmovq", "VMOVD_XG": "vmovd", "VMOVQ_XG": "vmovq"}
bad = 0
summary = {}
for i, (name, ln, lbit) in enumerate(names):
    off = i * 16
    want = alias.get(name, re.sub(r"_(LD|ST|I|X)$", "", name).lower())
    got = at.get(off, ("?", ""))
    nxt = at.get(off + int(ln), ("?", ""))
    # the instruction must decode with the expected mnemonic and end exactly where the encoder said
    # (objdump folds the predicate into vcmp<pred>ps and adds x/y to vcvtpd2ps with a memory operand)
    okname = got[0] == want or (want in ("vmovd", "vmovq") and got[0] in ("vmovd", "vmovq")) or \
             (want.startswith("vcmpp") and got[0].startswith("vcmp") and got[0].endswith(want[-2:])) or \
             (want == "vcvtpd2ps" and got[0].startswith(want))
    if not okname or "(bad)" in got[1] or not (nxt[0] in ("nop", "xchg") or int(ln) == 16):
        bad += 1
        summary[(name, lbit)] = summary.get((name, lbit), 0) + 1
        if bad <= 20: print(f"MISMATCH slot {i}: {name} len {ln}: objdump says {got[0]}{got[1]} then {nxt[0]}")
if summary: print(sorted(summary.items()))
print(f"enc_check: {len(names)} encodings, {bad} mismatches")
sys.exit(1 if bad else 0)
