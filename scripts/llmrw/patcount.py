#!/usr/bin/env python3
"""How often does a machine-code pattern occur in gpucc's output, and how much time and how many wrong branch guesses
are at those places?

    LLMRW_TMP=<scratch> patcount.py PROGRAMS.json [program ...]

Works on the profiling build of branchy.py (built when missing) and samples the benchmark input once. A row
counts places in the machine code of the program (not of libc); `time %` is the share of the program's samples inside
the instructions of those places, `wrong %` the share of its wrong branch guesses made by their branches.
Patterns (the names of docs/llm-rewrite-branchy.md, section "tricks"):
  diamond-store   if / else whose arms only compute (<= 12 instructions each, no call, no division) and end in a store to the same address
  diamond-value   the same without any store: the arms leave their results in registers
  select-zero     either form with an arm that is just "result = 0" (c ? x : 0; if (c) x = 0): counted there as well
  common-head     if / else, any arms, whose first instructions are the same: counted there as well
  triangle-pure   if without else, <= 6 pure instructions, still a branch
  triangle-store  if without else, pure instructions and one store at the end
  step-chain      >= 3 pointer steps by a constant of one register inside code without a join (exits allowed)
  loop-field      a location [r+k], r unchanged, that an innermost loop without calls stores to
  jump-to-test    backward jump to a block of <= 6 instructions that ends in a conditional jump (loop test not at the bottom)
  sext-index      32-bit sum or product of `int`, sign-extended, then used in an address
  sext-shift      the same, then shifted right as a 64-bit value
  shift-const-cl  shift by CL with a constant in CL
  test-chain      >= 3 compares of one register with constants, each followed by a jump to a different place
  byte-tests      compares of adjacent bytes at [r+k], [r+k+1] that leave to the same place
"""
import bisect, collections, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llmrw, branchy as B
B.L = llmrw

PURE = re.compile(r"(mov|movz\w*|movs[bwl]\w*|movabs|lea|add|sub|neg|not|and|or|xor|imul|shl|shr|sar|rol|ror|cmp|test|set\w+|cmov\w+|bzhi|tzcnt|lzcnt|bswap|cltq|cwtl|nop\w*|data16|cs|rorx|shlx|shrx|sarx|andn|v?mov[sdau]\w+|v?(add|sub|mul|max|min)s[sd])[bwlq]?$")
STORE = re.compile(r",\s*(-?(?:0x)?[0-9a-f]*\([^)]*\)|[^,(]*\(%rip\))$")


def is_store(t):
    m = t.split(None, 1)
    if len(m) < 2 or m[0].startswith(("cmp", "test", "nop", "lea", "j", "call", "data16", "cs")):
        return None
    k = STORE.search(m[1])
    if k and m[1].count("(") >= 1 and m[1].endswith(")"):
        return k.group(1)
    if m[0].startswith(("neg", "not", "inc", "dec")) and m[1].endswith(")"):
        return m[1]
    return None


def is_pure(t):
    return bool(PURE.match(t.split()[0])) and not is_store(t)


def scan(ins):
    """Yields (pattern, [instruction indices], [branch indices])."""
    ix = {a: i for i, (a, _) in enumerate(ins)}
    J = re.compile(r"(j\w+)\s+([0-9a-f]+)")
    tgt, kind, into = {}, {}, collections.Counter()
    for i, (a, t) in enumerate(ins):
        m = J.match(t)
        if m and int(m.group(2), 16) in ix:
            tgt[i] = ix[int(m.group(2), 16)]; kind[i] = m.group(1)
            into[tgt[i]] += 1
    n = len(ins)
    nop = lambda i: ins[i][1].startswith(("nop", "data16", "cs ", "xchg %ax,%ax"))
    for i in range(n):
        t = ins[i][1]
        if i in tgt and kind[i] != "jmp" and tgt[i] > i:
            e = tgt[i]
            arm = [k for k in range(i + 1, e) if not nop(k)]
            if arm and not any(into[k] for k in range(i + 1, e)):
                last = arm[-1]
                if last in tgt and kind[last] == "jmp" and tgt[last] > e and into[e] == 1:
                    a, b = arm[:-1], [k for k in range(e, tgt[last]) if not nop(k)]
                    ta, tb = [ins[k][1] for k in a], [ins[k][1] for k in b]
                    zero = lambda x: len(x) == 1 and re.match(r"xor\s+(%\w+),\1$", x[0])
                    if a and b and (zero(ta) or zero(tb)) and max(len(a), len(b)) <= 4 and all(is_pure(x) for x in ta + tb):
                        yield "select-zero", [i] + a + b, [i]
                    if ta and tb and ta[0] == tb[0] and not ta[0].startswith("j"):
                        yield "common-head", [i] + a + b, [i]
                    if a and b and len(a) <= 12 and len(b) <= 12 and not any(into[k] for k in range(e + 1, tgt[last])):
                        sa, sb = is_store(ins[a[-1]][1]), is_store(ins[b[-1]][1])
                        if all(is_pure(ins[k][1]) for k in a[:-1] + b[:-1]):
                            if sa and sa == sb:
                                yield "diamond-store", [i] + a + b, [i]
                            elif sa and sb:
                                yield "diamond-store", [i] + a + b, [i]       # same address through another register: checked by eye
                            elif not sa and not sb and is_pure(ins[a[-1]][1]) and is_pure(ins[b[-1]][1]):
                                yield "diamond-value", [i] + a + b, [i]
                elif len(arm) <= 7 and all(is_pure(ins[k][1]) for k in arm[:-1]):
                    if is_store(ins[last][1]):
                        yield "triangle-store", [i] + arm, [i]
                    elif is_pure(ins[last][1]) and len(arm) <= 6:
                        if len(arm) == 1 and re.match(r"xor\s+(%\w+),\1$", ins[last][1]):
                            yield "select-zero", [i] + arm, [i]
                        yield "triangle-pure", [i] + arm, [i]
        if i in tgt and kind[i] == "jmp" and tgt[i] < i:
            k = tgt[i]
            for j in range(k, min(n, k + 7)):
                if j in tgt and kind[j] != "jmp":
                    yield "jump-to-test", [i] + list(range(k, j + 1)), [j]
                    break
                if not (is_pure(ins[j][1]) or nop(j)):
                    break
        m = re.match(r"movslq %e(\w\w),%r\1$|movslq %(r\d+)d,%\2$", t)
        if m and i > 0 and i + 1 < n:
            r = m.group(1) or m.group(2); r32 = "%e" + r if m.group(1) else "%" + r + "d"; r64 = "%r" + r if m.group(1) else "%" + r
            if re.match(r"(add|sub|lea|shl|imul)\b.*,%s$" % r32, ins[i - 1][1]):
                nx = ins[i + 1][1]
                if re.match(r"sar\s+\$0x[0-9a-f]+,%s$" % r64, nx):
                    yield "sext-shift", [i, i + 1], []
                elif any(re.search(r"\([^)]*%s\b[^)]*\)" % r64, ins[k][1]) for k in range(i + 1, min(n, i + 4))):
                    yield "sext-index", [i - 1, i], []
        if re.match(r"(sh[lr]|sar|ro[lr])\w*\s+%cl,", t):
            for k in range(i - 1, max(-1, i - 4), -1):
                if re.match(r"mov\w*\s+\$0x[0-9a-f]+,%[er]?cx$", ins[k][1]):
                    yield "shift-const-cl", [k, i], []
                    break
                if "cx" in ins[k][1].split(",")[-1] or k in tgt:
                    break
    # fields updated in memory by an innermost loop without a call
    for i in range(n):
        if i in tgt and tgt[i] < i and i - tgt[i] <= 80:
            lo = tgt[i]; body = range(lo, i + 1)
            if any(k in tgt and lo < tgt[k] <= k for k in body if k != i) or any(ins[k][1].startswith("call") for k in body):
                continue
            wr = set()
            for k in body:
                m = re.search(r"%(\w+)$", ins[k][1])
                if m and not ins[k][1].startswith(("cmp", "test", "j")):
                    wr.add(re.sub(r"^(e|r)", "", m.group(1)).rstrip("dwb"))
            at = collections.defaultdict(list)
            for k in body:
                for m in re.finditer(r"(-?0x[0-9a-f]+)?\(%(\w+)\)", ins[k][1]):
                    if m.group(2) not in ("rsp", "rbp", "rip") and re.sub(r"^r", "", m.group(2)) not in wr and not ins[k][1].startswith("lea"):
                        at[m.group(0)].append(k)
            for a, v in at.items():
                if any(is_store(ins[k][1]) for k in v):
                    yield "loop-field", v, []
    # runs
    i = 0
    while i < n:
        steps, tests, bytes_, j = collections.defaultdict(list), collections.defaultdict(list), [], i
        while j < n and (j == i or not into[j]) and not (j in tgt and kind[j] == "jmp") and not ins[j][1].startswith(("ret", "jmp", "notrack", "call")):
            t = ins[j][1]
            m = re.match(r"(?:lea\s+(-?0x[0-9a-f]+)\((%\w+)\),(%\w+)|add\s+\$(0x[0-9a-f]+),(%r\w+))$", t)
            if m and (m.group(5) or m.group(2) == m.group(3)):
                steps[m.group(3) or m.group(5)].append(j)
            m = re.match(r"cmp\w?\s+\$(-?0x[0-9a-f]+),(%\w+|-?0x[0-9a-f]+\(%rbp\))$", t)
            if m and j + 1 in tgt:
                tests[m.group(2)].append(j)
            j += 1
        for r, v in steps.items():
            if len(v) >= 3:
                yield "step-chain", v, []
        for r, v in tests.items():
            if len(v) >= 3:
                yield "test-chain", v + [k + 1 for k in v], [k + 1 for k in v]
        i = max(j, i + 1)
    for i in range(n - 1):
        m = re.match(r"cmpb\s+\$0x[0-9a-f]+,(-?0x[0-9a-f]+)?\((%\w+)\)", ins[i][1])
        if m and i + 1 in tgt and i + 2 < n:
            for k in range(i + 2, min(n, i + 4)):
                q = re.match(r"cmpb\s+\$0x[0-9a-f]+,(-?0x[0-9a-f]+)?\((%\w+)\)", ins[k][1])
                if q and q.group(2) == m.group(2) and k + 1 in tgt and tgt[k + 1] == tgt[i + 1] and abs(int(q.group(1) or "0", 16) - int(m.group(1) or "0", 16)) == 1:
                    yield "byte-tests", [i, i + 1, k, k + 1], [i + 1, k + 1]


def main():
    show = os.environ.get("SHOW", "")
    print("| program | pattern | places | in code that runs | time % | wrong guesses % |\n|---|---|---:|---:|---:|---:|")
    for p in B.load_programs(sys.argv[1], sys.argv[2:]):
        B.Baseline(p, kinds=("gpucc",))
        pg = B.profile_exe(p, "gpucc", "gpucc")
        syms = B.sym_table(pg["exe"])
        end = max([f["hi"] for f in pg["fns"].values()] + [s[0] for s in syms])
        ins = B.disasm(pg["exe"], syms[0][0], end)
        ad = [a for a, _ in ins]
        cyc = collections.Counter(bisect.bisect_right(ad, a) - 1 for a in pg["samples"] if a <= ad[-1] + 16)
        cnt, tm, mis, live = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
        bounds = [bisect.bisect_left(ad, a) for a, _ in syms] + [len(ad)]
        for (a, name), lo, hi in zip(syms, bounds, bounds[1:]):
            sub = ins[lo:hi]
            if not sub:
                continue
            fs = pg["fns"].get(next((k for k in pg["fns"] if k[0] == name), None))
            bl = B.blame(sub, [x for x in pg["msamples"] if fs["lo"] <= x < fs["hi"]]) if fs else {}
            for pat, idx, br in scan(sub):
                t = sum(cyc.get(lo + k, 0) for k in set(idx)); m = sum(bl.get(sub[k][0], 0) for k in br)
                cnt[pat] += 1; tm[pat] += t; mis[pat] += m; live[pat] += 1 if t else 0
                if show == pat and (t * 500 > pg["total"] or m * 200 > pg["mtotal"]):
                    print("  %s+%x: time %.1f%% wrong %.1f%%\n      %s" % (name, sub[min(idx)][0] - a, 100.0 * t / pg["total"], 100.0 * m / pg["mtotal"], "\n      ".join(sub[k][1] for k in sorted(set(idx)))))
        for pat in sorted(cnt, key=lambda x: -tm[x]):
            print("| %s | %s | %d | %d | %.1f | %.1f |" % (p.name, pat, cnt[pat], live[pat], 100.0 * tm[pat] / pg["total"], 100.0 * mis[pat] / pg["mtotal"]), flush=True)


main()
