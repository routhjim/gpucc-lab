#!/usr/bin/env python3
"""runs.py [-rule] <script> <unit> <hubfunction> <bin>...: fetch runs (from the target of one taken branch to the end of the next) of a statically
placed program, from a single-stepped piece of its run, per call of <unit>, with their place in the 64-byte line.
-rule: only the verdict of docs/placement.md: BAD if a run that executes at least 0.6 times per indirect jump does not lie in one line.
Needs ./step next to it (gcc -O2 step.c -o step). Example: runs.py fib14.lua luaD_precall luaV_execute ./lua"""
import sys, re, subprocess, collections, os
SKIP, COUNT = 300000, 60000
HERE = os.path.dirname(os.path.abspath(__file__))
def out(*c): return subprocess.run(c, stdout=-1, text=True).stdout.splitlines()
def runs(b, script, unit):
    d, last = {}, None
    for l in out('objdump', '-d', b):
        m = re.match(r'\s+([0-9a-f]+):\t((?:[0-9a-f]{2} )+)\s*\t?(.*)', l)
        if not m: continue
        a, n = int(m[1], 16), len(m[2].split())
        if m[3]: d[a] = (n, m[3]); last = a
        elif last in d: d[last] = (d[last][0] + n, d[last][1])
    sy = {l.split()[2]: int(l.split()[0], 16) for l in out('nm', b) if len(l.split()) == 3}
    tr = [int(x, 16) for x in out(HERE + '/step', '%x' % sy['_init'], '%x' % sy['_fini'], str(SKIP), str(COUNT), b, script)]
    u, s, c = tr.count(sy[unit]), tr[0], collections.Counter()
    for a, nx in zip(tr, tr[1:]):
        if a not in d: s = nx; continue
        n, t = d[a]
        if nx != a + n: c[(s, a + n, t)] += 1; s = nx
    return sy, u, c
if __name__ == '__main__':
    a = sys.argv[1:]; rule = a[0] == '-rule'; a = a[rule:]
    for b in a[3:]:
        sy, u, c = runs(b, a[0], a[1]); base = sy[a[2]]
        ind = max([k for (s, e, t), k in c.items() if t.startswith('jmp    *')] or [1])
        cross = lambda s, e: (e - 1) // 64 != s // 64
        bad = ['%+x' % (s - base) for (s, e, t), k in sorted(c.items()) if k >= 0.6 * ind and cross(s, e)]
        print('%-24s %-4s runs %.1f lines %.1f  hubs across a line: %s' % (b[-24:], 'BAD' if bad else 'good', sum(c.values()) / u,
              sum(k * ((e - 1) // 64 - s // 64 + 1) for (s, e, t), k in c.items()) / u, ' '.join(bad)))
        if not rule:
            for (s, e, t), k in sorted(c.items()):
                if k / u > 0.02: print('  %+7x %5.2f  %2d..%3d %s %s' % (s - base, k / u, s % 64, s % 64 + e - s, 'x' if cross(s, e) else ' ', t.split()[0]))
