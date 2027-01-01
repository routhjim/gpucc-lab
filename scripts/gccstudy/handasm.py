#!/usr/bin/env python3
"""What a better code generator would give, tried on finished machine code before it is built.

  handasm.py <program> <label> <function,...> <step,...> <out>     relinks <program>.<label>.o with the functions rewritten

The functions are taken from the objects gapclass.py built (`build ... -- -c` style objects in <program>.<label>.o), turned back into assembly,
rewritten block by block, and linked in front of the old ones. Steps: const (floating-point constants, signs and zero from memory or pxor),
vex (three-operand forms in place of copies), keep (a value stored to the frame or computed before stays in a free register), frame (keep, floating-point frame slots only), own (frame, without slots whose address is taken), fold (loads become operands), copy."""
import collections, os, re, subprocess, sys
import gapclass as G
W = G.W


KON = {}    # constants behind the code of a function: label -> 16 bytes as two .quad


def text_bytes(obj, a):
    out = subprocess.run(["objdump", "-s", "-j", ".text", "--start-address=%d" % a, "--stop-address=%d" % (a + 16), obj], stdout=-1, text=True).stdout
    h = "".join("".join(l[l.index(" ", 1):][:37].split()) for l in out.split("\n") if re.match(r" [0-9a-f]+ ", l)); return bytes.fromhex(h.ljust(32, "0")[:32])


def lift(obj, fn):
    """[(label or None, text, Ins)] of one function, relocations in the operands"""
    out = subprocess.run(["objdump", "-dr", "-M", "intel", "--no-show-raw-insn", "--disassemble=" + fn, obj], stdout=-1, text=True).stdout.split("\n")
    L = []; base = None
    for l in out:
        m = re.match(r"([0-9a-f]+) <(.*)>:", l)
        if m: base = int(m[1], 16); continue
        m = re.match(r"\s+([0-9a-f]+):\s+(R_\S+)\s+(\S+)", l)
        if m: L[-1][3].append((m[2], m[3])); continue
        m = re.match(r"\s+([0-9a-f]+):\t(\S+)\s*(.*)", l)
        if m and base is not None:
            L.append([int(m[1], 16), m[2], re.sub(r"\s*(<[^>]*>|#.*)", "", m[3]).strip(), []]); k = re.search(r"# ([0-9a-f]+) <", m[3])
            L[-1].append(int(k[1], 16) if k else None)
    e = next((i for i in range(2, len(L)) if L[i][1] == "int3" and L[i - 1][1] in ("ret", "jmp", "int3")), len(L)); L = L[:e]    # behind it: constants
    at = {x[0] for x in L}; R = []; tg = set(); rbpf = any(x[1] == "mov" and x[2] == "rbp,rsp" for x in L[:12])
    for a, mn, o, rel, kon in L:
        x = G.Ins(a, mn, o, None, rbpf)
        if rel:
            k, s = rel[0]; m = re.match(r"(.*?)([+-]0x[0-9a-f]+)?$", s); name = m[1]; add = int(m[2] or "0", 16)
            if k in ("R_X86_64_PC32", "R_X86_64_PLT32", "R_X86_64_GOTPCREL", "R_X86_64_REX_GOTPCRELX"):
                add += 4; suf = "@PLT" if "PLT" in k else "@GOTPCREL" if "GOT" in k else ""
                if name.startswith("."): name = "S" + name.replace(".", "_")
                t = name + suf + ("%+d" % add if add else "")
                o = t if mn in ("call", "jmp") else re.sub(r"\[rip\+0x[0-9a-f]+\]", lambda _: t + "[rip]", o)
                x.sym = t
            elif k == "R_X86_64_32S": sys.exit("32S")
        elif x.tgt is not None:
            if x.tgt not in at: sys.exit("jump out of %s: %s %s" % (fn, mn, o))
            tg.add(x.tgt); o = ".L_%s_%x" % (fn, x.tgt)
        elif kon is not None and "[rip" in o:
            t = ".LK_%s_%x" % (fn, kon); b = text_bytes(obj, kon); KON[t] = (fn, int.from_bytes(b[:8], "little"), int.from_bytes(b[8:], "little")); o = re.sub(r"\[rip\+0x[0-9a-f]+\]", t + "[rip]", o); x.sym = t
        R.append([a, mn, o, x])
    return R, tg


class Fn:
    def __init__(s, obj, fn):
        s.fn = fn; R, s.tg = lift(obj, fn); s.q = [r[3] for r in R]; s.orig = list(s.q); s.txt = {id(r[3]): r[2] for r in R}; s.pool = {}
    def text(s, x): return s.txt.get(id(x)) if id(x) in s.txt else ", ".join(x.ops)
    def const(s, v, n=8):
        return s.pool.setdefault((v, n), ".LC_%s_%d" % (s.fn, len(s.pool)))
    def ins(s, mn, *ops, cst=None, sym=None):
        x = G.Ins(0, mn, ",".join(ops), sym, True); x.cls = "new"
        return x
    def live(s):
        q = s.q; _, bl, _, succ = G.blocks(q); use = []; df = []
        for b, e in bl:
            u, d = set(), set()
            for x in q[b:e]: u |= set(x.rd) - d; d |= set(x.wr)
            use.append(u); df.append(d)
        live = [set() for _ in bl]; ch = True
        while ch:
            ch = False
            for k in range(len(bl) - 1, -1, -1):
                o = set().union(*(use[j] | (live[j] - df[j]) for j in succ[k])) if succ[k] else set()
                if o != live[k]: live[k] = o; ch = True
        return bl, live


def rn(x, old, new):
    """text operands with xmm / 64-bit register family `old` read as `new` (sources only)"""
    return [re.sub(r"\b%s\b" % old, new, o) for o in x.ops]


X = lambda r: "xmm" + r[1:]
FAM = collections.defaultdict(dict)
for nm, (f, z) in G.REG.items():
    if z < 16 and not nm.endswith("h"): FAM[f][z] = nm


def xslots(F, wt, st):
    """floating-point frame slots to registers the function does not name; saved around the calls they live across"""
    q = F.q; at, bl, preds, succ = G.blocks(q); acc = collections.defaultdict(list); bad = set(); lea = []
    for i, x in enumerate(q):
        if not x.mem or x.mem.base not in ("rbp", "rsp"): continue
        if x.mn == "lea" or x.mem.idx: lea.append(x.mem.disp); continue
        s_ = (x.mem.base, x.mem.disp); f = x.ops and len(x.ops) == 2 and (x.mn == "movsd" or G.FPA.match(x.mn) or x.mn == "ucomisd") and x.mem.size == 8
        (acc[s_].append(i) if f else bad.add(s_ + (max(x.mem.size, 1),)))
    used = {r for x in q for r in x.rd + x.wr if x.mn != "call" and x.mn != "ret"}; free = ["x%d" % r for r in range(15, 1, -1) if "x%d" % r not in used]; C = []
    for s_, L in acc.items():
        if any(b[0] == s_[0] and b[1] < s_[1] + 8 and s_[1] < b[1] + b[2] for b in bad) or s_[1] >= 0 or any(t != s_ and abs(t[1] - s_[1]) < 8 for t in acc): continue
        if any(l <= s_[1] and not any(l < a[1] <= s_[1] and a in acc and False for a in acc) and s_[1] - l < 64 for l in lea): continue     # an address may reach it
        U = [None] * len(bl); D = [False] * len(bl); S = set(L); IN = [False] * len(bl)
        for k, (b, e) in enumerate(bl):
            for i in range(b, e):
                if i in S:
                    U[k] = not q[i].store(); break
            D[k] = any(i in S and q[i].store() for i in range(b, e))
        ch = True
        while ch:
            ch = False
            for k in range(len(bl) - 1, -1, -1):
                o = any(IN[j] for j in succ[k]); v = U[k] if U[k] is not None else o
                if v != IN[k]: IN[k] = v; ch = True
        calls = []
        for k, (b, e) in enumerate(bl):
            lv = any(IN[j] for j in succ[k])
            for i in range(e - 1, b - 1, -1):
                if i in S: lv = not q[i].store()
                elif q[i].mn == "call" and lv: calls.append(i)
        g = sum(wt[i] for i in L) - 2 * sum(wt[i] for i in calls)
        C.append((g, s_, L, calls))
    C.sort(reverse=True); ins = collections.defaultdict(list)
    print("   free registers %d; slots (gain M, place, accesses, calls):" % len(free), [(round(c[0]), hex(c[1][1]), len(c[2]), len(c[3])) for c in C[:12]], "refused", len(acc) - len(C))
    for g, s_, L, calls in C:
        if g <= 0 or not free: break
        r = X(free.pop(0)); m = "QWORD PTR [%s-0x%x]" % (s_[0], -s_[1])
        for i in L:
            x = q[i]; ops = [r if "[" in o else o for o in x.ops]; mn = "movaps" if x.mn == "movsd" else x.mn
            q[i] = y = F.ins(mn, *ops); y.a = x.a; keep.append(y)
        for i in calls: ins[i].append((m, r))
        st["slot in register"] += 1
    nq = []
    for i, x in enumerate(q):
        if i in ins:
            for m, r in ins[i]: y = F.ins("movsd", m, r); keep.append(y); nq.append(y); y.a = x.a if y is nq[-1] and len(nq) and m == ins[i][0][0] else 0
            if ins[i]: x.a = -1
        nq.append(x)
        for m, r in ins.get(i, []): y = F.ins("movsd", r, m); keep.append(y); nq.append(y)
    k = -2
    for x in nq:
        if x.a in (0, -1): x.a = k; k -= 1
    F.q = nq


def rewrite(F, steps, wt=None):
    st = collections.Counter()
    if "slots" in steps: xslots(F, wt, st)
    bl, live = F.live(); out = []
    for k, (b, e) in enumerate(bl):
        blk = list(F.q[b:e]); lab = blk[0].a if blk and blk[0].a in F.tg else None; lo = live[k]
        def dead(r, i, B=None):
            for y in blk[i + 1:]:
                if r in y.rd: return False
                if r in y.wr: return True
            return r not in lo
        def mk(mn, *ops, mem=None, t=None):
            x = F.ins(mn, *ops)
            if t is not None: F.txt[id(x)] = t
            keep.append(x); return x
        for rnd in range(3):
            if "const" in steps:
                i = 0
                while i < len(blk):
                    x = blk[i]
                    if x.mn == "movq" and len(x.ops) == 2 and x.ops[0][:3] == "xmm" and x.ops[1] in G.REG:
                        r = x.rd[0]; j = i - 1
                        while j >= 0 and r not in blk[j].wr and r not in blk[j].rd: j -= 1
                        if j >= 0 and r in blk[j].wr and dead(r, i):
                            p = blk[j]; v = None
                            if p.mn == "xor" and p.ops[0] == p.ops[1]: v = 0
                            elif p.mn in ("movabs", "mov") and re.match(r"0x[0-9a-f]+$|\d+$", p.ops[1]): v = int(p.ops[1], 16)
                            if v is not None:
                                d = x.ops[0]
                                blk[i] = mk("pxor", d, d) if v == 0 else mk("movsd", d, "QWORD PTR [rip+0x0]", t="%s, QWORD PTR %s[rip]" % (d, F.const(v)))
                                blk[i].cls = "const"; blk[i].sym = v
                                if v == 0: blk[i].rd = []
                                del blk[j]; st["const"] += 1; continue
                            if p.mn == "shr" and p.ops[1] == "1" or p.mn == "shr" and p.ops[1] == "0x1":
                                if j >= 2 and blk[j - 1].mn == "shl" and blk[j - 1].ops == p.ops and blk[j - 2].mn == "movq" and blk[j - 2].wr == [r]:
                                    s_ = blk[j - 2].ops[1]; d = x.ops[0]; c = F.const(0x7FFFFFFFFFFFFFFF, 16)
                                    ok = not any(blk[j - 2].rd[0] in y.wr for y in blk[j - 1:i])
                                    if ok:
                                        nw = ([mk("movaps", d, s_)] if s_ != d else []) + [mk("andpd", d, "XMMWORD PTR [rip+0x0]", t="%s, XMMWORD PTR %s[rip]" % (d, c))]
                                        blk[i:i + 1] = nw; del blk[j - 2:j + 1]; st["fabs"] += 1; i = 0; continue
                    if x.mn == "pxor" and x.ops[0] != x.ops[1] and x.ops[1] in G.REG:
                        for a_, o_ in ((1, 0), (0, 1)):
                            r = G.REG[x.ops[a_]][0]; j = i - 1
                            while j >= 0 and r not in blk[j].wr and r not in blk[j].rd: j -= 1
                            if a_ == 1 and j >= 0 and blk[j].cls == "const" and blk[j].sym == 1 << 63 and dead(r, i):
                                blk[i] = mk("xorpd", x.ops[0], "XMMWORD PTR [rip+0x0]", t="%s, XMMWORD PTR %s[rip]" % (x.ops[0], F.const(1 << 63, 16))); del blk[j]; st["sign"] += 1; break
                    i += 1
            if "keep" in steps or "frame" in steps or "own" in steps: keepreg(F, blk, lo, st, mk, "keep" not in steps, {z.mem.disp + d for z in F.orig if z.mn == "lea" and slot(z) for d in range(0, 16, 8)} if "own" in steps else ())
            if "copy" in steps: copies(F, blk, lo, st, mk, dead)
            if "fold" in steps: fold(F, blk, st, mk, dead)
        if "vex" in steps:
            i = 0
            while i + 1 < len(blk):
                x, y = blk[i], blk[i + 1]
                if x.mn in ("movaps", "movapd") and not x.mem and G.FPA.match(y.mn) and y.ops[0] == x.ops[0] and (y.mem or y.ops[1] != x.ops[0]):
                    src = F.text(y).split(",", 1)[1].strip()
                    n_ = mk("v" + y.mn, y.ops[0], x.ops[1], "xmm0" if y.mem else y.ops[1], t="%s, %s, %s" % (y.ops[0], x.ops[1], src)); n_.rd = x.rd + [r for r in y.rd if r != y.wr[0]]; n_.wr = y.wr
                    blk[i:i + 2] = [n_]; st["vex"] += 1
                i += 1
        out.append((lab, blk))
    return out, st


keep = []


def slot(x): return (x.mem.base, x.mem.disp) if x.mem and x.mem.stack and not x.mem.idx else None


def keepreg(F, blk, lo, st, mk, fponly=False, esc=()):
    """a frame load or a repeated computation whose value was in a register: kept in a free one"""
    val = {}; n = [0]; slots = {}; ex = {}; mem = {}; where = {}
    def new(): n[0] += 1; return n[0]
    def v(r):
        if r not in val: val[r] = new()
        return val[r]
    i = 0; born = {}   # value -> (index right behind its making, register)
    while i < len(blk):
        x = blk[i]; key = None
        if x.mn == "call": slots_ok = slots; val = {r: a for r, a in val.items() if r in G.CALLEE}; ex = {}; mem = {}; born = {}; slots = {}; i += 1; continue
        if x.store():
            s = slot(x); w = x.mem.size or 8
            if s: slots = {a: z for a, z in slots.items() if a[0] != s[0] or a[1] + z[1] <= s[1] or s[1] + w <= a[1]}
            elif x.mem.stack: slots = {}
            mem = {}
            if s and x.mn in ("movsd", "mov") and w == 8 and x.ops[1] in G.REG: vv = v(G.REG[x.ops[1]][0]); slots[s] = (vv, 8); born.setdefault(vv, (i + 1, G.REG[x.ops[1]][0]))
            i += 1; continue
        fp = x.mn == "movsd" and x.ops and x.ops[0][:3] == "xmm"; cand = None
        if (fp or (x.mn == "mov" and x.ops[0] in G.REG and G.REG[x.ops[0]][1] == 8)) and slot(x):
            s = slot(x); z = slots.get(s)
            if z: cand = z[0]
            else: nv = new(); slots[s] = (nv, 8); val[x.wr[0]] = nv; born[nv] = (i + 1, x.wr[0]); i += 1; continue
        elif len(x.wr) == 1 and not x.imp and x.mn in ("shl", "lea", "movsxd", "imul", "sar", "add", "sub", "subsd", "addsd", "mulsd") and G.REG[x.ops[0]][1] >= 8 and not (x.mem and x.mn != "lea"):
            vs = tuple(v(r) for r in x.rd) if x.mn != "lea" else (v(G.REG[x.mem.base][0]) if x.mem.base in G.REG else 0, v(G.REG[x.mem.idx][0]) if x.mem.idx else 0, x.mem.scale, x.mem.disp, F.text(x).split(",", 1)[1] if x.mem.base == "rip" else "")
            key = (x.mn, vs, tuple(o for o in x.ops if o not in G.REG and "[" not in o)); cand = ex.get(key)
        elif x.mn in ("mov", "movaps", "movapd") and not x.mem and x.ops[1] in G.REG and G.REG[x.ops[1]][1] >= 8: val[x.wr[0]] = v(x.rd[0]); i += 1; continue
        if fponly and not (fp and slot(x) and slot(x)[1] not in esc): cand = None
        if cand is not None:
            d = x.wr[0]; have = [r for r, a in val.items() if a == cand and (r[0] == "x") == (d[0] == "x") and r not in ("rsp", "rbp")]
            mvn = "movaps" if d[0] == "x" else "mov"; nm = (lambda r: X(r)) if d[0] == "x" else (lambda r: r)
            if not have and cand in born and (born[cand][1][0] == 'x') == (d[0] == 'x'):
                a, r0 = born[cand]; busy = set().union(*(set(y.rd) | set(y.wr) for y in blk[a:i + 1])) | lo if a <= i else lo
                busy |= {r for r in G.ALL if any(r in y.rd for y in blk[i:]) and not any(r in y.wr for y in blk[a:i])}
                pool = ["x%d" % j for j in range(15, -1, -1)] if d[0] == "x" else ["r11", "r10", "r9", "r8", "rdi", "rsi", "rcx", "rdx", "rax"]
                free = [r for r in pool if r not in busy]
                # free: not read later before being written
                free = [r for r in free if next((r in y.wr and r not in y.rd for y in blk[a:] if r in y.wr or r in y.rd), r not in lo)]
                if free:
                    f = free[0]; blk.insert(a, mk(mvn, nm(f), nm(r0))); i += 1; born = {c: ((p + 1, r) if p >= a else (p, r)) for c, (p, r) in born.items()}; val[f] = cand; have = [f]; st["kept"] += 1
            if have:
                h = d if d in have else have[0]
                if h == d: del blk[i]; st["gone"] += 1; continue
                blk[i] = mk(mvn, nm(d), nm(h)); val[d] = cand; st["reload/recompute -> copy"] += 1; i += 1; continue
        nv = cand if cand is not None else new()
        for r in x.wr: val[r] = nv if len(x.wr) == 1 else new()
        if key is not None and len(x.wr) == 1: ex[key] = nv; born[nv] = (i + 1, x.wr[0])
        i += 1


def copies(F, blk, lo, st, mk, dead):
    """mov D,S: readers of D read S while neither changes; a copy nobody reads goes"""
    i = 0
    while i < len(blk):
        x = blk[i]
        if x.mn in ("movaps", "movapd", "mov") and len(x.ops) == 2 and not x.mem and all(o in G.REG for o in x.ops) and G.REG[x.ops[0]][1] >= 8:
            d, s_ = x.wr[0], x.rd[0]; ok = True; us = []; sw = False
            if d == s_: del blk[i]; continue
            for j in range(i + 1, len(blk)):
                y = blk[j]
                if d in y.rd:
                    if sw or y.mn == "call" or y.imp or d in y.wr or "cl" in y.ops or any(o[-1] == "h" for o in y.ops if o in G.REG): ok = False; break
                    us.append(j)
                if d in y.wr: break
                sw |= s_ in y.wr
            else: ok = d not in lo
            if ok:
                for j in us:
                    y = blk[j]; t = F.text(y)
                    for z, nm in (FAM[d].items() if d[0] != "x" else [(16, X(d))]): t = re.sub(r"\b%s\b" % nm, FAM[s_][z] if d[0] != "x" else X(s_), t)
                    ops = [o.strip() for o in re.split(r",(?![^\[]*\])", ", ".join(y.ops))]
                    for z, nm in (FAM[d].items() if d[0] != "x" else [(16, X(d))]): ops = [re.sub(r"\b%s\b" % nm, FAM[s_][z] if d[0] != "x" else X(s_), o) for o in ops]
                    blk[j] = mk(y.mn, *ops, t=t); blk[j].cls = y.cls; blk[j].sym = y.sym
                del blk[i]; st["copy"] += 1; continue
        i += 1


def fold(F, blk, st, mk, dead):
    for i in range(len(blk) - 1, -1, -1):
        x = blk[i]
        if x.mn != "movsd" or not x.mem or x.store(): continue
        d = x.wr[0]
        for j in range(i + 1, len(blk)):
            y = blk[j]
            if d in y.rd:
                if (G.FPA.match(y.mn) or y.mn == "ucomisd") and not y.mem and y.ops[1] == X(d) and y.ops[0] != X(d) and dead(d, j):
                    m = F.text(x).split(",", 1)[1].strip(); n_ = mk(y.mn, y.ops[0], x.ops[1], t="%s, %s" % (y.ops[0], m)); n_.sym = x.sym; blk[j] = n_; del blk[i]; st["fold"] += 1
                elif (y.mn in ("mulsd", "addsd")) and not y.mem and y.ops[0] == X(d) and y.ops[1] != X(d) and dead(y.rd[1] if y.rd[1] != d else y.rd[0], j):
                    o = G.REG[y.ops[1]][0]     # commutative: compute in the other register, whose value dies, if the result can move there
                    nxt = next((t for t in range(j + 1, len(blk)) if o in blk[t].wr or o in blk[t].rd), None)
                break
            if d in y.wr or y.mn == "call" or (y.store() and (not x.mem.stack and x.mem.base != "rip" or slot(y) is None and y.mem.stack or slot(y) and slot(x) and abs(y.mem.disp - x.mem.disp) < 16)) or any(r in y.wr for r in x.rd): break


def main():
    n, label, fns, steps, outl = sys.argv[1:6]; od = W + "/%s.%s.o" % (n, label); objs = sorted(od + "/" + o for o in os.listdir(od) if o.endswith(".o")); steps = steps.split(","); use = []; WT = {}
    if "slots" in steps: fs, wt = G.sample(n, label); WT = {f: wt[k] for k, (f, _) in enumerate(fs) if k in wt}
    for o in objs:
        syms = subprocess.run(["nm", o], stdout=-1, text=True).stdout; here = [f for f in fns.split(",") if re.search(r" [tTW] %s$" % re.escape(f), syms, re.M)]
        if not here: use.append(o); continue
        no = W + "/h_%s_%s" % (outl, os.path.basename(o)); s = [".intel_syntax noprefix", ".text"]
        secs = re.findall(r"^\s*\d+ (\.\S+)", subprocess.run(["objdump", "-h", o], stdout=-1, text=True).stdout, re.M)
        tag = re.sub(r"\W", "_", os.path.basename(o))
        for f in here:
            F = Fn(o, f); blks, st = rewrite(F, steps, WT.get(f)); print(f, dict(st)); s += [".globl %s" % f, ".p2align 6", "%s:" % f]
            for lab, blk in blks:
                if lab is not None: s.append(".L_%s_%x:" % (f, lab))
                for x in blk: s.append("  %s %s" % (x.mn, F.text(x)))
            s.append(".section .rodata"); s.append(".p2align 4")
            for (v, z), l in sorted(F.pool.items(), key=lambda t: -t[0][1]): s.append("%s: .quad 0x%x%s" % (l, v, ", 0" if z == 16 else ""))
            s += [".p2align 4"] + ["%s: .quad 0x%x, 0x%x" % (l, a, b) for l, (g, a, b) in sorted(KON.items()) if g == f]
            s.append(".text")
        t = "\n".join(s) + "\n"; cmd = ["objcopy"]
        for z in secs:
            a = "S" + z.replace(".", "_")
            if re.search(r"\b%s\b" % a, t): t = re.sub(r"\b%s\b" % a, a + "_" + tag, t); cmd += ["--add-symbol", "%s_%s=%s:0,global" % (a, tag, z)]
        for l in syms.split("\n"):
            p = l.split()
            if len(p) == 3 and p[1] in "tbdr" and re.search(r"\b%s\b" % re.escape(p[2]), t): cmd += ["--globalize-symbol=" + p[2]]
        open(no + ".s", "w").write(t); G.sh(cmd + ["--weaken-symbol=" + f for f in here] + [o, no]); G.sh(["as", no + ".s", "-o", no + ".h.o"]); use += [no, no + ".h.o"]
    p = G.program(n); G.sh(["gcc", "-O2", "-w"] + p.get("h", []) + G.stubs(p) + use + ["-o", W + "/%s.%s" % (n, outl), "-lm", "-lpthread"])


if __name__ == "__main__": main()
