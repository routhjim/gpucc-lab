#!/usr/bin/env python3
"""Did the vector register allocation of an AMDGPU build keep every value, for every lane of a wave?

The allocator works on the control flow of the wave; a lane that skips a region stays in it with its EXEC bit
off. A copy, reload or constant that the allocator puts where some lanes are off misses those lanes. This
program follows one lane: from the place where its bit is cleared straight to the instruction that sets it
again. It takes the code before the allocation (virtual registers) as the truth and checks after it that each
register read holds the value of the virtual register that stood there. Nothing is run.

Input: what these options of clang (-mllvm) or llc print to stderr, for one or more functions:
  -print-before=si-lower-control-flow -print-after=si-lower-control-flow -print-after=virtregrewriter
  -print-regmask-num-regs=-1
Usage: lanecheck.py <dump>    exit status 1 if a read of a wrong value or a function it cannot follow exists
Wave32 only. Not checked: scalar registers, and the passes after the allocation.
"""
import difflib, re, sys
from collections import defaultdict

HDR = re.compile(r'# \*\*\* IR Dump (Before|After) .*\(([\w-]+)\)')
BB = re.compile(r'(?:\d+B\t)?\s*bb\.(\d+)')
SUCC = re.compile(r'successors: ([^;]*)')
REG = re.compile(r'(?P<fl>(?:(?:implicit-def|implicit|killed|dead|undef|renamable|early-clobber|internal|debug-use|nofpexcept|def|tied-def \d+) )*)'
                 r'(?:%(?P<v>\d+)(?:\.(?P<sub>\w+))?(?::(?P<cls>\w+))?|\$(?P<p>vgpr\d+(?:_vgpr\d+)*(?:_lo16|_hi16)?)\b)')
VCLS = re.compile(r'^(vgpr|vreg|av)_(\d+)')
CONST = re.compile(r'^V_MOV_B(16|32|64)\w*$|^AV_MOV_\w+$')
SPILL = re.compile(r'^SI_SPILL_(?:V|AV|WWM_V)(\d+)_(SAVE|RESTORE)$')
STACK0, SLOT = 1 << 12, 1 << 8

def sections(path):
    """-> {function: {(when, pass, n-th time): {block: [text]}}}"""
    out = {}; key = fn = cur = None
    for l in open(path, errors='replace'):
        if l.startswith('# '):
            m = HDR.match(l)
            if m: key = (m[1], m[2]); fn = cur = None; continue
            m = re.match(r'# Machine code for function (.+?):', l)
            if m and key:
                f = out.setdefault(m[1], {}); n = 0
                while key + (n,) in f: n += 1
                fn = f[key + (n,)] = {}; cur = None; continue
            if l.startswith('# End'): fn = None
            continue
        if fn is None: continue
        m = BB.match(l)
        if m and l.rstrip().endswith(':') or m and re.match(r'(?:\d+B\t)?bb\.\d+.*:( ;.*)?$', l.rstrip()): cur = fn.setdefault(int(m[1]), []); continue
        s = re.sub(r'^\d+B\t', '', l).strip()
        if cur is None or not s or s[0] == ';' or s.startswith(('liveins:', 'predecessors:', 'DBG_')): continue
        cur.append(s)
    return out

def subunits(sub):
    r = []; p = sub.split('_'); i = 0
    while i < len(p):
        if p[i].startswith('sub'):
            n = int(p[i][3:])
            if i + 1 < len(p) and p[i + 1] in ('lo16', 'hi16'): r.append(2 * n + (p[i + 1] == 'hi16')); i += 1
            else: r += [2 * n, 2 * n + 1]
        else: r.append(int(p[i] == 'hi16'))
        i += 1
    return r

def physunits(p):
    half = p[-5:] if p.endswith(('_lo16', '_hi16')) else None
    ns = [int(x) for x in re.findall(r'vgpr(\d+)', p)]
    return [2 * ns[0] + (half == '_hi16')] if half else [2 * n + h for n in ns for h in (0, 1)]

class Ins:
    __slots__ = ('op', 'defs', 'uses', 'key', 'kind', 'x', 'text')

def parse(text, cls):
    """kind: copy const save restore undef call hard; units of defs/uses are (register, unit) or physical units"""
    I = Ins(); I.text = text; t = text.split(' :: ')[0]; t = re.sub(r', debug-location .*|; .*', '', t)
    mask = None
    m = re.search(r'<regmask ([^>]*)>', t)
    if m: mask = m[1]; t = t[:m.start()] + '<regmask>' + t[m.end():]
    eq = re.match(r'(.*?) = (?=(?:[a-z][\w-]* )*[A-Z])', t); left = eq[1] if eq else ''; right = t[eq.end():] if eq else t
    m = re.match(r'(?:[a-z][\w-]* )*([A-Z]\w*)', right); I.op = m[1] if m else right.split()[0]
    I.defs, I.uses = [], []; other = []
    def take(part, isdef):
        for m in REG.finditer(part):
            f = m['fl']; undef = 'undef ' in f
            if m['v']:
                v = int(m['v']); c = m['cls'] or cls.get(v)
                if m['cls']: cls[v] = m['cls']
                k = VCLS.match(c or '')
                if not k: other.append('S'); continue
                n = max(1, int(k[2]) // 16); u = subunits(m['sub']) if m['sub'] else list(range(n))
                r = (v, u, undef, n)
            else: r = (None, physunits(m['p']), undef, 0)
            (I.defs if isdef or 'implicit-def' in f else I.uses).append(r)
    take(left, True); take(right, False)
    I.key = (I.op, len(I.defs), len([u for u in I.uses]))
    I.x = None; s = SPILL.match(I.op)
    imm = REG.sub('R', right)
    if s:
        I.kind = s[2].lower(); I.x = (int(re.search(r'%stack\.(\d+)', t)[1]), int(s[1]) // 16)
    elif I.op == 'COPY' and (I.defs or I.uses): I.kind = 'copy'
    elif I.op in ('IMPLICIT_DEF', 'KILL'): I.kind = 'undef'
    elif CONST.match(I.op) and I.defs and not I.uses and '$sgpr' not in right and '%' not in right: I.kind = 'const'; I.x = re.sub(r', implicit \$exec.*', '', imm)
    elif mask is not None: I.kind = 'call'; I.x = frozenset(u for p in re.findall(r'\$(vgpr\d+(?:_lo16|_hi16)?)(?=[, >]|$)', mask) for u in physunits(p))
    else: I.kind = 'hard'
    return I

def shape(I):                                                     # what must be equal when two instructions are paired
    return I.op if not pure(I) else re.sub(r'\$[sv]gpr\w+|\$vcc\w*|%\d+[.:\w]*|\b(killed|dead|undef|renamable|early-clobber|internal|implicit-def|implicit|disjoint|nuw|nsw|exact)\b|\((?:s|p)\d+\)|<regmask.*| :: .*|csr_\w+.*|, *(?=,|$)|\s+', '', I.text)

def low16(I):                                                     # an AND with a constant below 65536 does not read the upper half
    m = re.search(r'= V_AND_B32_e\d+ (\d+),', I.text); return m is not None and int(m[1]) < 65536

def pure(I):
    return (I.op.startswith('V_') and len(I.defs) == 1 and I.defs[0][0:1] is not None and ' :: ' not in I.text and 'sgpr' not in I.text
            and 'vcc' not in I.text and 'scc' not in I.text and 'READ' not in I.op and 'WRITE' not in I.op)

def pair(n, a, b):
    """The allocator deletes instructions whose value it computes again elsewhere, and inserts those: pair the rest."""
    ka, kb = ([x[1] and shape(x[1]) for x in l] for l in (a, b)); ra, rb = [], []; pa, pb = [], []
    for tag, i, j, k, l in difflib.SequenceMatcher(None, ka, kb, False).get_opcodes():
        if tag == 'equal':
            for x, y in zip(a[i:j], b[k:l]): ra.append((pa + x[0], x[1])); rb.append((pb + y[0], y[1])); pa, pb = [], []
            continue
        for l0, lo, hi, acc in ((a, i, j, pa), (b, k, l, pb)):
            for soft, I in l0[lo:hi]:
                if I is None or I.kind != 'hard' or not pure(I): raise Bad(f'bb.{n}: only on one side: {I and I.text[:90]}')
                I.kind = 'pure'; I.x = shape(I); acc += soft + [I]
    return ra, rb

def succs(ls):
    for x in ls:
        m = SUCC.match(x)
        if m: return [int(y) for y in re.findall(r'bb\.(\d+)', m[1])]
    return []

WIDEN = re.compile(r'\$exec_lo = S_OR_B32(_term)? (killed )?(renamable )?\$exec_lo|.*= S_OR_SAVEEXEC_B32 ')
class Bad(Exception): pass

def structure(bef, aft):
    """-> widen: {block: [token]} in order, narrow: {block: token}, land: {token: token of the widen it lands on},
    other: {block with an else: the widen where the lanes of the else side arrive}"""
    narrow, order, other = {}, defaultdict(list), {}
    for n, ls in bef.items():
        for x in ls:
            m = re.match(r'(?:dead )?%(\d+):\w+ = SI_IF ', x)
            if m: narrow[n] = ('t', int(m[1]))
            m = re.match(r'(?:dead )?%(\d+):\w+ = SI_ELSE (?:killed )?%(\d+)', x)
            if m: order[n].append(('t', int(m[2]))); narrow[n] = ('t', int(m[1])); other[n] = ('t', int(m[2]))
            m = re.match(r'SI_LOOP (?:killed )?%(\d+)', x)
            if m: narrow[n] = ('t', int(m[1]))
            m = re.match(r'SI_END_CF (?:killed )?%(\d+)', x)
            if m: order[n].append(('t', int(m[1])))
            if re.search(r'\bSI_(WATERFALL|KILL|DEMOTE|INIT_EXEC)', x): raise Bad('control flow not modelled: ' + x[:60])
    left = {}                                                     # widens that are still there after the lowering
    for n, ls in aft.items():
        w = []
        for x in ls:
            if WIDEN.match(x): w.append(('t', int(re.findall(r'%(\d+)', x)[-1])))
        if w: left[n] = w
    alive = {t for w in left.values() for t in w}; land = {}
    for n, ts in order.items():
        for i, t in enumerate(ts):
            if t in alive: land[t] = t; continue
            k = n; rest = ts[i + 1:]; seen = set()
            while True:
                hit = next((q for q in rest if q in alive), None)
                if hit: land[t] = hit; break
                s = succs(bef[k])
                if len(s) != 1 or s[0] in seen: raise Bad(f'cannot tell where the lanes of removed restore %{t[1]} go')
                k = s[0]; seen.add(k); rest = order.get(k, [])
    for n, t in narrow.items():
        if t not in land: raise Bad(f'mask %{t[1]} of bb.{n} has no restore')
    for t, l in land.items():
        if l in other.values() and l != t: raise Bad(f'removed restore %{t[1]} in front of an else')
    return left, narrow, land, other

def check(name, S):
    bef, aft = S[('Before', 'si-lower-control-flow', 0)], S[('After', 'si-lower-control-flow', 0)]
    rw = [S[k] for k in sorted(k for k in S if k[1] == 'virtregrewriter')]
    if len(rw) != 3: raise Bad(f'{len(rw)} allocations printed, not 3')
    pre, post = rw[1], rw[2]
    if set(pre) != set(post): raise Bad('blocks differ')
    widen, narrow, land, other = structure(bef, aft); cls = {}
    for b in pre.values():
        for x in b:
            for m in re.finditer(r'%(\d+)(?:\.\w+)?:(\w+)', x): cls[int(m[1])] = m[2]
    dropped = set()
    prog = {}                                                     # block -> [('w', token) | ('seg', A soft, B soft, a hard, b hard)]
    for n in pre:
        def split(ls):
            segs, soft = [], []
            for x in ls:
                if x.startswith('successors') or x in ('{', '}'): continue
                I = parse(x, cls)
                if I.kind in ('hard', 'call') : segs.append((soft, I)); soft = []
                else: soft.append(I)
            return segs + [(soft, None)]
        a, b = split(pre[n]), split(post[n])
        if [x[1] and shape(x[1]) for x in a] != [x[1] and shape(x[1]) for x in b]: a, b = pair(n, a, b)
        r = []; w = iter(widen.get(n, []))
        for (sa, ia), (sb, ib) in zip(a, b):
            if ia is not None and (ia.op != ib.op or [len(d[1]) for d in ia.uses] != [len(d[1]) for d in ib.uses][:len(ia.uses)]):
                raise Bad(f'bb.{n}: "{ia.text[:80]}" against "{ib.text[:80]}"')
            r.append((sa, sb, ia, ib))
            if ia is not None and WIDEN.match(ia.text):
                t = next(w, None)
                if t is None: raise Bad(f'bb.{n}: an EXEC restore more than after the lowering')
                r.append(t)
        for t in w:                                               # deleted before the end of the program: nothing may follow it
            k = n; first = True
            while True:
                v = [x for x in pre[k] if 'vgpr' in x and not x.startswith('successors')]
                if v: raise Bad(f'bb.{n}: the EXEC restore of %{t[1]} is gone, and there is code behind it: {v[0][:80]}')
                q = succs(pre[k])
                if not q: break
                if len(q) > 1 or q[0] == n: raise Bad(f'bb.{n}: the EXEC restore of %{t[1]} is gone')
                k = q[0]
            dropped.add(t)
        prog[n] = r
    redone = {I.x for r in prog.values() for it in r if it[0] != 't' for l in it[:2] for I in l if I.kind == 'pure'}
    deps = defaultdict(set)                                       # register unit -> expressions (kept in the state) that read it
    # The way of one lane. Branches on EXEC being zero are never taken by a lane that is on.
    flow = {}
    for n in pre:
        s = succs(pre[n]); T = ' '.join(x for x in pre[n] if 'S_CBRANCH_EXEC' in x)
        z = re.search(r'S_CBRANCH_EXECZ %bb\.(\d+)', T); nz = re.search(r'S_CBRANCH_EXECNZ %bb\.(\d+)', T)
        if z and len(s) > 1: s = [x for x in s if x != int(z[1])]
        if nz: s = [int(nz[1])]
        flow[n] = s
    jump = defaultdict(list)                                      # token -> blocks whose end sends lanes there
    for n, t in narrow.items():
        if n in pre and land[t] not in dropped: jump[land[t]].append(n)
    where = {t: n for n, w in widen.items() for t in w}
    ids = lambda r: [(r[0], u) for u in r[1]] if r[0] is not None else [('P', u) for u in r[1]]
    # Which virtual registers are live, per lane (a value nobody reads any more need not be anywhere).
    live = {n: frozenset() for n in pre}; tl = defaultdict(frozenset)      # at block entry; at a widen, for lanes that arrive there
    def back(n):
        L = set().union(*[live[s] for s in flow[n]]) if flow[n] else set()
        if n in other:                                            # who arrives at the else's widen goes on, the others leave
            back1(n, L, lambda t: t == other[n]); L = set(tl[land[narrow[n]]]); return back1(n, L, lambda t: t != other[n])
        if n in narrow: L |= tl[land[narrow[n]]]
        return back1(n, L, lambda t: True)
    def back1(n, L, mine, tl=tl):
        for it in reversed(prog[n]):
            if it[0] == 't':
                if mine(it): tl[it] = frozenset(L)
                continue
            sa, _, ia, _ = it
            for I in ([ia] if ia is not None else []) + sa[::-1]:
                for d in I.defs:
                    L.difference_update(ids(d))
                    if d[2] and d[0] is not None: L.difference_update((d[0], u) for u in range(d[3]))
                for u in I.uses:
                    if not u[2]: L.update(ids(u))
        return frozenset(L)
    order = sorted(pre, reverse=True); again = True
    while again:
        again = False
        for n in order:
            old = {t: tl[t] for t in widen.get(n, [])}; L = back(n)
            if L != live[n] or any(tl[t] != o for t, o in old.items()): live[n] = L; again = True
    # A value has to survive a jump only if it is live on the wave's own way too. If it is written again in the region
    # that the lane skips, the lane never had a meaningful one (a phi with an undefined input, a scratch value).
    wl, wt, wout = {n: frozenset() for n in pre}, {}, {}
    def wback(n):
        L = set().union(*[wl[s] for s in succs(pre[n])]) if succs(pre[n]) else set()
        wout[n] = frozenset(L); return back1(n, L, lambda t: True, wt)
    again = True
    while again:
        again = False
        for n in order:
            L = wback(n)
            if L != wl[n]: wl[n] = L; again = True
    # ... and only if a definition reaches the place on the wave's way: `undef %x.lo16 = ` ends the other half of %x.
    wd, wdt = {}, {}
    def forth(n):
        D = set(wd[n])
        for it in prog[n]:
            if it[0] == 't': wdt[it] = frozenset(D); continue
            for I in it[0] + ([it[2]] if it[2] is not None else []):
                for d in I.defs:
                    if d[2] and d[0] is not None: D.difference_update((d[0], u) for u in range(d[3]))
                    if I.op == 'IMPLICIT_DEF' or I.kind == 'copy' and I.uses and I.uses[0][2]: D.difference_update(ids(d))
                    else: D.update(ids(d))
        return D
    todo = {min(pre)}; wd[min(pre)] = frozenset(('P', u) for u in range(512))
    while todo:
        n = min(todo); todo.discard(n); D = forth(n)
        for q in succs(pre[n]):
            new = wd.get(q, frozenset()) | (D & wl[q])
            if q not in wd or new != wd[q]: wd[q] = new; todo.add(q)
    for n in pre: live[n] &= wl[n] & wd.get(n, frozenset())
    for t in tl: tl[t] &= wt.get(t, frozenset()) & wdt.get(t, frozenset())
    # State: virtual unit -> set of places that hold it (absent: never written on the way here).
    def meet(a, b, L):
        if a is None: return {v: s for v, s in b.items() if v in L}
        for v, s in b.items():
            if v not in L: continue
            o = a.get(v); a[v] = s if o is None else (o if o is s or o == s else o & s)
        return a
    entry = min(pre); outs, away = {}, {}
    start = {('P', u): frozenset([u]) for u in range(512)}
    def run(n, st, jin, report):
        def written(xs):                                          # virtual registers written: values computed from them are others now
            gone = set().union(*[deps[x] for x in xs if x in deps]) if deps else None
            if gone:
                for v, s in st.items():
                    if not gone.isdisjoint(s): st[v] = s - gone
        def expr(I, keep):                                        # the value of I as a place of its own
            xs = [x for u in I.uses for x in ids(u)]; d = ids(I.defs[0])
            if set(xs) & set(d): return
            for i, x in enumerate(d):
                e = ('=', shape(I), tuple(xs), i)
                for y in xs: deps[y].add(e)
                st[x] = (st.get(x, frozenset()) if keep else frozenset()) | {e}
        def clobber(units):
            us = set(units)
            for v, s in st.items():
                if not us.isdisjoint(s): st[v] = s - us
        def move(dst, src):                                       # simultaneous copy of places
            gain = defaultdict(list)
            for d, s in zip(dst, src): gain[s].append(d)
            add = [(v, [d for s in ss if s in gain for d in gain[s]]) for v, ss in st.items() if any(s in gain for s in ss)]
            clobber(dst)
            for v, ds in add: st[v] = st[v] | frozenset(ds)
        for it in prog[n]:
            if it[0] == 't':
                for o in jin.get(it, []): st = meet(st, o, tl[it])
                continue
            if st is None:                                        # no lane is on here
                continue
            sa, sb, ia, ib = it
            for I in sa:
                written([x for d in I.defs for x in ids(d)])
                if I.kind == 'pure':
                    if I.defs[0][2] and I.defs[0][0] is not None:
                        for u in range(I.defs[0][3]): st.pop((I.defs[0][0], u), None)
                    expr(I, False)
                elif I.kind == 'copy':
                    d = I.defs[0] if I.defs else None; s = I.uses[0] if I.uses else None
                    if d is None: continue
                    if d[2] and d[0] is not None:
                        for u in range(d[3]): st.pop((d[0], u), None)
                    vals = [None] * len(d[1]) if s is None or s[2] else [st.get(x) for x in ids(s)]
                    for x, val in zip(ids(d), vals):
                        if val is None: st.pop(x, None)
                        else: st[x] = val
                elif I.kind == 'const':
                    for d in I.defs[:1]:
                        if d[2] and d[0] is not None:
                            for u in range(d[3]): st.pop((d[0], u), None)
                        for i, x in enumerate(ids(d)): st[x] = frozenset([(I.x, i)])
                elif I.kind == 'undef':
                    for d in I.defs:
                        for x in ids(d): st.pop(x, None)
                else: raise Bad(f'bb.{n}: vector spill before the allocation')
            for I in sb:
                if I.kind == 'copy':
                    if I.defs and I.uses and not I.uses[0][2]: move(I.defs[0][1], I.uses[0][1])
                    elif I.defs: clobber(I.defs[0][1])
                elif I.kind == 'const':
                    d = I.defs[0]; move(d[1], [(I.x, i) for i in range(len(d[1]))])
                elif I.kind == 'pure':
                    phys = [p for u in I.uses for p in u[1]]; d = I.defs[0][1]
                    ok = {e for s in st.values() for e in s if type(e) is tuple and e[0] == '=' and e[1] == I.x and len(e[2]) == len(phys)
                          and all(p in st.get(x, (p,)) for x, p in zip(e[2], phys))}
                    gain = [(v, {d[e[3]] for e in s if e in ok}) for v, s in st.items() if not ok.isdisjoint(s)]
                    clobber(d)
                    for v, g in gain: st[v] = st[v] | g
                elif I.kind == 'save': move([STACK0 + I.x[0] * SLOT + i for i in range(I.x[1])], I.uses[0][1])
                elif I.kind == 'restore': move(I.defs[0][1], [STACK0 + I.x[0] * SLOT + i for i in range(I.x[1])])
            if ia is None: continue
            for x, y in zip(ia.uses, ib.uses):
                if x[2]: continue
                for v, p in zip(ids(x), y[1]):
                    if low16(ia) and p & 1: continue
                    s = st.get(v)
                    if s is not None and p not in s and report is not None: report.setdefault((n, ia.text[:150], ib.text[:150]), []).append((v, p, sorted(map(str, s))[:4]))
            if ia.kind == 'call': clobber([u for u in range(512) if u not in ib.x])
            written([x for d in ia.defs for x in ids(d)])
            clobber([p for x, y in zip(ia.defs, ib.defs) for p in y[1]])      # (the rewriter adds implicit-defs of whole tuples)
            for x, y in zip(ia.defs, ib.defs):
                if x[2] and x[0] is not None:
                    for u in range(x[3]): st.pop((x[0], u), None)
                for v, p in zip(ids(x), y[1]): st[v] = frozenset([p])
            if redone and ia.kind == 'hard' and pure(ia) and shape(ia) in redone: expr(ia, True)
        return st
    preds = defaultdict(list)
    for n in flow:
        for s in flow[n]: preds[s].append(n)
    def inputs(n):
        st = dict(start) if n == entry else None
        for p in preds[n]:
            if outs.get(p) is not None: st = meet(st, outs[p], live[n])
        return st, {t: [away[p] for p in jump.get(t, []) if away.get(p) is not None] for t in widen.get(n, [])}
    def both(n, report):                                          # -> state of the lanes that go on, of those that jump
        st, jin = inputs(n)
        if n not in other: o = run(n, st, jin, report); return o, o
        e = other[n]
        return run(n, None, {e: jin[e]}, report), run(n, st, {t: j for t, j in jin.items() if t != e}, report)
    todo = set(pre); fwd = sorted(pre)
    while todo:
        for n in fwd:
            if n not in todo: continue
            todo.discard(n); o, j = both(n, None)
            if o != outs.get(n, 0): outs[n] = o; todo.update(flow[n])
            if n in narrow and (j if j is None else {v: x for v, x in j.items() if v in wout[n]}) != away.get(n, 0):
                away[n] = j if j is None else {v: x for v, x in j.items() if v in wout[n]}
                if land[narrow[n]] not in dropped: todo.add(where[land[narrow[n]]])
    report = {}
    for n in fwd: both(n, report)
    return len(pre), sum(outs[n] is not None or away.get(n) is not None for n in pre), report

if __name__ == '__main__':
    bad = nf = 0; sys.setrecursionlimit(10000)
    for f, S in sections(sys.argv[1]).items():
        try: n, reach, rep = check(f, S)
        except Bad as e: print(f'{f[:60]}: not followed: {e}'); bad += 1; continue
        nf += 1
        if rep or '-v' in sys.argv: print(f'{f[:60]}: {n} blocks, {reach} reached, {len(rep)} instruction(s) read a wrong value')
        for (b, a, c), e in list(rep.items())[:12]: print(f'   bb.{b}: {c}\n      before the allocation: {a}\n      {e[:3]}')
        bad += len(rep)
    print(f'lane check: {nf} functions followed, {bad} problem(s)'); sys.exit(bad != 0)
