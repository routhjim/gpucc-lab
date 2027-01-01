#!/usr/bin/env python3
"""Random expressions with bit-fields of more than 32 bits, whose arithmetic GNU C does in the width of the field, compared with gcc.
usage: fuzz_widebits.py [--seeds N] [--start S] [--keep DIR] "<gpucc command>" """
import argparse, random, subprocess, sys, os, tempfile
ap = argparse.ArgumentParser(); ap.add_argument('--seeds', type=int, default=8); ap.add_argument('--start', type=int, default=1); ap.add_argument('--keep'); ap.add_argument('gpucc'); A = ap.parse_args()
D = A.keep or tempfile.mkdtemp(); os.makedirs(D, exist_ok=True); n = bad = 0
for seed in range(A.start, A.start + A.seeds):
    R = random.Random(seed); F = []
    for i in range(6): F.append((f's.f{i}', R.choice(['unsigned long', 'unsigned long', 'long', 'unsigned long long', 'unsigned']), R.choice([33, 40, 41, 48, 63, 64, 32, 20, 9])))
    F = [(a, t, min(w, 32) if t == 'unsigned' else w) for a, t, w in F]; f = lambda: R.choice(F)[0]
    V = ['n', 'u', 'L', 'U', '-1', '1', '3u', '5L', '0xffffffff', 'c', '(signed char)-3']
    def e(d):
        x = R.random()
        if d == 0 or x < .2: return f() if R.random() < .7 else R.choice(V)
        if x < .3: return f'({R.choice("~-+")}({e(d-1)}))'
        if x < .4: return f'(({e(d-1)}) {R.choice(["<<", ">>"])} {R.randint(0, 31)})'
        if x < .5: return f'(({e(d-1)}) {R.choice("/%")} {R.choice(["3", "7u", "1000L"])})'
        if x < .58: return f'(n ? {e(d-1)} : {e(d-1)})'
        if x < .68: return f'({e(d-1)} {R.choice(["<", ">", "<=", "==", "!="])} {e(d-1)})'
        return f'({e(d-1)} {R.choice(["+", "-", "*", "&", "|", "^"])} {e(d-1)})'
    L = []; k = 0
    for _ in range(60):
        k += 1; c = R.randrange(12); a = f()
        if c < 6: L.append(f'P({k}, {e(2)});')
        elif c == 6: L.append(f'P({k}, ({a} {R.choice(["=", "+=", "-=", "*=", "^=", "|="])} {e(1)}) + {R.choice(V)}); P({k}, {a});')
        elif c == 7: L.append(f'P({k}, ({R.choice(["%s++", "++%s", "%s--", "--%s"]) % a}) - 2); P({k}, {a});')
        elif c == 8: L.append(f'if ({e(1)} {R.choice(["==", "<", ">"])} {R.choice(V)}) puts("{k} y"); else puts("{k} n");')
        elif c == 9: L.append(f'switch ({a}) {{ case -1: puts("{k} m"); break; case 0 ... 9: puts("{k} s"); break; default: puts("{k} d"); }}')
        elif c == 10: L.append(f'printf("{k} %.1f\\n", (double)({a} + 1)); P({k}, ({a} -= {a}) - 1);')
        else: L.append(f'{{ __auto_type x = {e(1)} + 0; P({k}, x + 1); }}')
    t = '#include <stdio.h>\n#define P(n, x) printf("%d %ld %d\\n", n, (long)(x), (int)sizeof((x) + 0))\nstatic struct { ' + ' '.join(f'{t} {a[2:]} : {w};' for a, t, w in F) + ' } s;\nstatic __attribute__((noinline)) void run(int n, unsigned u, long L, unsigned long U, unsigned char c) {\n    ' + '\n    '.join(L) + '\n}\nint main(void) { for (int i = 0; i < 4; i++) { ' + ' '.join(f'{a} = {R.choice(["-1", "i - 1", "i * 0x123456789abL", "1L << 39", "7"])};' for a, _, _ in F) + ' run(i - 1, i + 0xfffffffe, i - 2, (unsigned long)i << 38, 200 + i); } return 0; }\n'
    c = f'{D}/w{seed}.c'; open(c, 'w').write(t); subprocess.run(['gcc', '-w', '-O1', '-fwrapv', c, '-o', f'{D}/g'], check=True); want = subprocess.run([f'{D}/g'], capture_output=True, text=True).stdout.split('\n')
    for o in ([], ['-O0']):
        r = subprocess.run(A.gpucc.split() + ['-w', *o, c, '-o', f'{D}/p'], capture_output=True, text=True)
        got = subprocess.run([f'{D}/p'], capture_output=True, text=True, timeout=20).stdout.split('\n') if not r.returncode else ['refused ' + r.stderr[:150]]
        n += len(want); d = [(x, y) for x, y in zip(want, got) if x != y]
        if d or len(want) != len(got): bad += 1; m = d[0][0].split()[0]; print(f'{c} {o}: {len(d)}, gcc {d[0][0]} | gpucc {d[0][1]}'); print('   ', next((l.strip() for l in t.split('\n') if f'P({m},' in l or f'"{m} ' in l), '')[:240])
print(f'fuzz_widebits: {n} lines, {bad} programs differ'); sys.exit(bool(bad))
