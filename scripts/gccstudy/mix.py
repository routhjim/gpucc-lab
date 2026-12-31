#!/usr/bin/env python3
"""Instruction-class profile of a benchmark binary from isamp samples.

  mix.py <label>=<exe> ... -- <period> <workload> [args...]      (stdin is passed on to the program)

Runs each executable under isamp (address-space randomisation off), spreads every sample over the
basic block it fell in (the sampled address is only near the right instruction), and prints one row per class with the estimated number of executed instructions
(samples x period) per executable. The kernel drops samples beyond kernel.perf_event_max_sample_rate per second:
use a period of 400000 or more and check the total against tests/hip/icount.c (docs/latefold.md). Classes:
  stack      mov to/from [rsp/rbp], push, pop           (locals and temporaries kept in memory)
  stackop    any other instruction with a stack operand
  regmove    register-to-register mov
  extend     movzx/movsx/cdqe... between registers
  load/store mov to/from memory through a pointer or global
  memop      arithmetic/compare with a non-stack memory operand
  cmp/test   cmp, test, setcc, cmovcc
  branch     jmp, jcc
  call/ret
  lea
  arith      everything else on general registers
  vector/fp  anything touching xmm/ymm/zmm
  other      samples outside the executable (libc, vdso)
"""
import collections, os, re, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
CLASSES = ["stack", "stackop", "regmove", "extend", "load/store", "memop", "cmp/test", "branch", "call/ret",
           "lea", "arith", "vector/fp", "other"]


def classify(mn, ops):
    stack = "(%rsp" in ops or "(%rbp" in ops or ",%rsp," in ops
    mem = "(" in ops and not mn.startswith("lea") and not mn.startswith("nop")
    if "mm" in ops or mn[0] == "v":
        return "vector/fp"
    if mn in ("push", "pop") or (mn.startswith("mov") and stack):
        return "stack"
    if stack and not mn.startswith("lea"):
        return "stackop"
    if mn.startswith("call") or mn.startswith("ret"):
        return "call/ret"
    if mn[0] == "j":
        return "branch"
    if mn.startswith("cmp") or mn.startswith("test") or mn.startswith("set") or mn.startswith("cmov"):
        return "cmp/test"
    if mn.startswith("lea"):
        return "lea"
    if re.match(r"mov[sz][bwl]|cltq|cdqe|cwtl|movslq|movsb|movsw|movzb|movzw", mn):
        return "load/store" if mem else "extend"
    if mn.startswith("mov"):
        if mem:
            return "load/store"
        return "arith" if "$" in ops else "regmove"
    if mem:
        return "memop"
    return "arith"


def disasm(exe):
    """address -> index, and per instruction its class and basic-block number. A block is a run of
    instructions with no branch target inside and no jump/return before its end, so all of its
    instructions execute equally often (indirect-jump targets are not known and may hide a boundary)."""
    out = subprocess.run(["objdump", "-d", "--no-show-raw-insn", exe], capture_output=True, text=True).stdout
    addr, cls, ends, targets = [], [], [], set()
    for l in out.splitlines():
        m = re.match(r"^\s+([0-9a-f]+):\t(\S+)\s*(.*)", l)
        if not m:
            continue
        mn = m.group(2)
        ops = re.sub(r"<[^>]*>", "", m.group(3).split("#")[0])   # drop symbol annotations
        if mn in ("rep", "repz", "repnz", "lock", "notrack", "bnd", "data16", "cs", "ds"):
            parts = ops.split(None, 1)
            if parts:
                mn, ops = parts[0], (parts[1] if len(parts) > 1 else "")
        addr.append(int(m.group(1), 16))
        cls.append(classify(mn, ops))
        br = mn[0] == "j" or mn.startswith("ret") or mn in ("ud2", "hlt")
        ends.append(br)
        if mn[0] == "j":
            t = re.match(r"\s*([0-9a-f]+)\b", ops)
            if t:
                targets.add(int(t.group(1), 16))
    block, b = [], 0
    for i in range(len(addr)):
        if i and (ends[i - 1] or addr[i] in targets):
            b += 1
        block.append(b)
    comp = collections.defaultdict(collections.Counter)
    for i in range(len(addr)):
        comp[block[i]][cls[i]] += 1
    return {a: block[i] for i, a in enumerate(addr)}, comp


def profile(exe, period, args, stdin):
    isamp = os.path.join(os.environ.get("GCCSTUDY_WORK", tempfile.gettempdir()), "tools", "isamp")
    if not os.path.exists(isamp):
        os.makedirs(os.path.dirname(isamp), exist_ok=True)
        subprocess.check_call(["gcc", "-O2", "-o", isamp, os.path.join(HERE, "isamp.c")])
    f = tempfile.NamedTemporaryFile(delete=False)
    f.close()
    cpu = os.environ.get("GCCSTUDY_CPU", "15")
    subprocess.run(["setarch", "-R", "taskset", "-c", cpu, isamp, str(period), f.name, exe] + args, input=stdin,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    where, comp = disasm(exe)
    c = collections.Counter()
    n = 0
    for l in open(f.name):
        a = int(l, 16)
        n += 1
        if a not in where and a >= 0x555555554000:
            a -= 0x555555554000
        if a not in where:
            c["other"] += 1
            continue
        # the interrupt lands near, not on, the instruction that crossed the period: spread the sample
        # over its basic block, whose instructions all ran the same number of times
        bc = comp[where[a]]
        tot = sum(bc.values())
        for k, v in bc.items():
            c[k] += v / tot
    os.unlink(f.name)
    return n, c


def main():
    i = sys.argv.index("--")
    exes = [a.split("=", 1) for a in sys.argv[1:i]]
    period = int(sys.argv[i + 1])
    name = sys.argv[i + 2]
    args = sys.argv[i + 3:]
    stdin = None if sys.stdin.isatty() else sys.stdin.buffer.read()
    res = [(lab,) + profile(exe, period, args, stdin) for lab, exe in exes]
    print("| %s (million instructions) | %s |" % (name, " | ".join(r[0] for r in res)))
    print("|---|" + "---:|" * len(res))
    for k in CLASSES:
        print("| %s | %s |" % (k, " | ".join("%.0f" % (r[2][k] * period / 1e6) for r in res)))
    print("| total | %s |" % " | ".join("%.0f" % (r[1] * period / 1e6) for r in res))


if __name__ == "__main__":
    main()
