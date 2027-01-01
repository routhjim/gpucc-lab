#!/usr/bin/env python3
"""check_lines.py [-v] <object or program>...: the pieces of straight code in front of every jump table, and those that lie across a 64-byte line.
A piece goes from a jump target to the jump that leaves it: the one that ends in `jmp *table`, the one that alone jumps to that, and so on up to the join
where several jumps arrive, without a call (docs/placement.md). Counts: in one line / across a line / longer than a line; exit status 1 if any lies across one.
-v lists those across a line; "falls in" means that the code in front runs into the piece."""
import sys, re, subprocess, struct, bisect, collections
def out(*c): return subprocess.run(c, stdout=-1, text=True).stdout
def dis(f, a, b):
    r = []
    for l in out('objdump', '-d', '-j', '.text', '--start-address=%d' % a, '--stop-address=%d' % b, f).splitlines():
        m = re.match(r'\s+([0-9a-f]+):\t((?:[0-9a-f]{2} )+)\s*\t?(.*)', l)
        if not m: continue
        bs = bytes.fromhex(m[2].replace(' ', ''))
        if m[3] or not r: r.append([int(m[1], 16), bs, m[3]])
        else: r[-1][1] += bs
    return r
def functions(f):
    sec = [l.split() for l in out('readelf', '-SW', f).replace('[ ', '[').splitlines() if ' .text ' in l][0]
    base, size, nr = int(sec[3], 16), int(sec[5], 16), sec[0].strip('[]')
    s = sorted({(int(p[1], 16), p[7]) for p in (l.split() for l in out('readelf', '-sW', f).splitlines()) if len(p) > 7 and p[3] == 'FUNC' and p[6] == nr})
    return [(a, (s[i + 1][0] if i + 1 < len(s) else base + size), n) for i, (a, n) in enumerate(s) if i + 1 == len(s) or s[i + 1][0] > a]
def decode(f, a, e):
    """instructions [address, bytes, text] and tables [address of the jump, targets]"""
    ins, tabs, p = [], [], a
    while p < e:
        L = dis(f, p, e); cut = None
        for i, (x, bs, t) in enumerate(L):
            if not re.match(r'(notrack )?jmp\s+\*%', t): continue
            j = [k for k in range(max(0, i - 3), i) if L[k][2].startswith('lea') and '(%rip)' in L[k][2]]
            if j and L[j[-1]][0] + len(L[j[-1]][1]) + struct.unpack('<i', L[j[-1]][1][-4:])[0] == x + len(bs): cut = i; break
        if cut is None: ins += L; break
        ins += L[:cut + 1]; tb = L[cut][0] + len(L[cut][1])
        # the table ends where its first target or the code behind it begins: read offsets while they stay inside the function
        raw = b''.join(x[1] for x in L[cut + 1:]); bound = None
        for k in range(cut - 1, max(-1, cut - 40), -1):
            m = re.match(r'cmp[lqbw]?\s+\$0x([0-9a-f]+),', L[k][2])
            if m and L[k + 1][2].startswith(('ja', 'jae')): bound = int(m[1], 16) + (L[k + 1][2].startswith('ja '))
            if bound: break
        tg = []
        while 4 * len(tg) + 4 <= len(raw) and len(tg) < 1024 and (bound is None or len(tg) < bound):
            q = tb + struct.unpack('<i', raw[4 * len(tg):4 * len(tg) + 4])[0]
            if not a <= q <= e: break
            tg.append(q)
        tabs.append((L[cut][0], tg)); p = tb + 4 * len(tg)
    return ins, tabs
def pieces(f, a, e):
    ins, tabs = decode(f, a, e); at = {x[0]: i for i, x in enumerate(ins)}; src = collections.defaultdict(list); seen = {}
    for x, tg in tabs:
        for q in tg: src[q].append(None)
    for x, bs, t in ins:
        m = re.match(r'j\w+\s+([0-9a-f]+)', t)
        if m: src[int(m[1], 16)].append(x)
    stop = lambda i: re.match(r'(jmp|ret|ud2)', ins[i][2]) is not None or ins[i + 1][0] != ins[i][0] + len(ins[i][1])
    for x, tg in tabs:
        i = at[x]
        for c in range(4):
            s, last = i, i
            # NOPs in front of a target are padding, not part of it: a target is found before them
            while s > 0 and ins[s][0] not in src and not stop(s - 1) and not ins[s - 1][2].startswith('call'): s -= 1
            if ins[s][0] not in src or ins[s][0] == a: break
            A, E = ins[s][0], ins[i][0] + len(ins[i][1])
            seen[(A, E)] = s > 0 and not stop(s - 1)
            w = src[A]
            if len(w) != 1 or w[0] is None or w[0] not in at: break
            i = at[w[0]]
    return seen, len(tabs)
if __name__ == '__main__':
    a = sys.argv[1:]; v = '-v' in a; rc = 0
    for f in [x for x in a if x != '-v']:
        text = out('objdump', '-d', '-j', '.text', f); n = [0, 0, 0]; nt = 0
        for s, e, name in functions(f):
            if not re.search(r'jmp\s+\*%', out('objdump', '-d', '-j', '.text', '--start-address=%d' % s, '--stop-address=%d' % e, f)): continue
            P, t = pieces(f, s, e); nt += t
            for (A, E), fall in sorted(P.items()):
                k = 2 if E - A > 64 else int(A // 64 != (E - 1) // 64); n[k] += 1
                if v and k == 1: print('  %s+%x: bytes %d..%d%s' % (name, A - s, A % 64, A % 64 + E - A, ', falls in' if fall else ''))
        print('%-28s %3d tables, pieces: %d in one line, %d across a line, %d longer' % (f[-28:], nt, *n)); rc |= n[1] > 0
    sys.exit(rc)
