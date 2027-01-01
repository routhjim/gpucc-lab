#!/usr/bin/env python3
"""Random programs about the types of enumerations, compared with gcc: which integer type they have (negative values, values beyond int, packed,
mode, an underlying type, -fshort-enums), in variables, members, bit-fields, arguments and constant expressions, under every operator.
usage: fuzz_enum.py [--seeds N] [--start S] [--keep DIR] "<gpucc command>" """
import argparse, random, subprocess, sys, os, tempfile
ap = argparse.ArgumentParser(); ap.add_argument('--seeds', type=int, default=16); ap.add_argument('--start', type=int, default=1); ap.add_argument('--keep'); ap.add_argument('gpucc'); A = ap.parse_args()
HEAD = '''#include <stdio.h>
#include <stdarg.h>
#define TY(x) _Generic((x), int: "int", unsigned: "uint", long: "long", unsigned long: "ulong", signed char: "schar", unsigned char: "uchar", short: "short", unsigned short: "ushort", _Bool: "bool", double: "double", default: "other")
#define P(n, x) printf("%d %s %ld\\n", n, TY((x) + 0), (long)(x))
#define Q(n, x) printf("%d %ld\\n", n, (long)(x))
static long va(int n, ...) { va_list a; va_start(a, n); long r = 0; while (n--) r = r * 31 + va_arg(a, int); va_end(a); return r; }
static long vl(int n, ...) { va_list a; va_start(a, n); long r = 0; while (n--) r = r * 31 + va_arg(a, long); va_end(a); return r; }
'''
def program(seed):
    R = random.Random(seed); out = [HEAD]; E = []; short = seed % 5 == 4
    for i in range(R.randint(3, 5)):
        kind = R.choice(['pos', 'pos', 'pos', 'neg', 'neg', 'umax', 'big', 'bigneg', 'mixed'])
        vals = {'pos': [R.randint(0, 3), R.choice([7, 127, 128, 200, 255, 256, 40000, 65535, 65536, 0x7fffffff])], 'neg': [-R.choice([1, 2, 100, 128, 129, 32768, 32769, 70000]), R.choice([1, 100, 127, 128, 300, 40000])],
                'umax': [0, R.choice([0x80000000, 0xffffffff])], 'big': [1, R.choice([0x100000000, 0x7fffffffffff])], 'bigneg': [-5, R.choice([0x80000000, 0x100000000])], 'mixed': [-R.choice([1, 3]), 5]}[kind]
        attr = ''; under = ''
        if kind in ('pos', 'neg', 'mixed') and R.random() < .3:
            c = R.random()
            if c < .5: attr = ' __attribute__((packed))'
            elif c < .7 and max(vals) < 128 and min(vals) >= -128: attr = ' __attribute__((mode(QI)))'
            else:
                fit = [(t, lo, hi) for t, lo, hi in (('unsigned char', 0, 255), ('signed char', -128, 127), ('short', -32768, 32767), ('unsigned short', 0, 65535), ('int', -2**31, 2**31-1), ('unsigned', 0, 2**32-1), ('long', -2**63, 2**63-1), ('unsigned long', 0, 2**64-1)) if lo <= min(vals) and max(vals) <= hi]
                under = ' : ' + R.choice(fit)[0]
        names = [f'E{i}_{j}' for j in range(len(vals))]; body = ', '.join(f'{n} = {v}' if v >= 0 else f'{n} = {v}' for n, v in zip(names, vals))
        if R.random() < .3: body += f', E{i}_n'; 
        if 'E%d_n' % i in body and max(vals) in (0x7fffffff, 0xffffffff, 255, 65535, 127, 32767): body = body.replace(f', E{i}_n', '')
        if R.random() < .3 and not under: out.append(f'typedef enum {{ {body} }}{attr} T{i};')
        else: out.append(f'enum N{i}{under} {{ {body} }}{attr}; typedef enum N{i} T{i};')
        E.append((f'T{i}', names, vals, kind))
    wide = lambda e: e[3] in ('big', 'bigneg', 'umax')
    n = [0]; L = []; G = []; S = []
    def num(): n[0] += 1; return n[0]
    mem = []; flds = []
    for i, (t, nm, v, k) in enumerate(E):
        flds.append(f'{t} m{i};'); mem.append((f'm{i}', i, None))
        w = R.choice([b for b in (8, 7, 3, 2, 9, 16, 17, 31, 32) if True])
        flds.append(f'__extension__ {t} b{i} : W({t}, {w});'); mem.append((f'b{i}', i, w))
        flds.append(f'{t} f{i} : 8 * (int)sizeof({t});'); mem.append((f'f{i}', i, 0))
    R.shuffle(flds); out.append('#define W(t, w) ((w) <= 8 * (int)sizeof(t) ? (w) : 8 * (int)sizeof(t))'); out.append('struct S { char pad; ' + ' '.join(flds) + ' }; static struct S s; static volatile long vz;')
    for i, (t, nm, v, k) in enumerate(E):
        out.append(f'static {t} g{i} = {R.choice(nm)}, a{i}[3] = {{ {nm[0]}, ({t}){R.randint(0, 3)}, {nm[1]} }}; static long c{i} = ({t})-1 < 0 ? 10 : ({t})-1 > 5 ? 20 : 30; static int z{i}[({t})-1 > 0 ? 3 : 5]; enum {{ K{i} = (({t})3 - 4 < 0) * 2 + (sizeof({t}) > 4) + __builtin_types_compatible_p({t}, unsigned) * 4 + __builtin_types_compatible_p({t}, int) * 8 }};')
        out.append(f'static __attribute__((noinline)) {t} r{i}(long x) {{ return ({t})x; }}')
        fl = max(v[1] & 127, 1); out.append(f'static double d{i} = ({t})-1 - 1, h{i} = {R.choice(nm)} * 0.5; static float w{i} = ({t}){fl}; static unsigned char o{i} = ({t}){fl} << 1; static {t} y{i}[2] = {{ ({t}){fl}.75, -({t}){fl} }};')
    sg = [R.randrange(len(E)) for _ in range(9)]; kr = R.random() < .3
    out.append('static __attribute__((noinline)) long many(' + ', '.join(f'{E[q][0]} a{z}' for z, q in enumerate(sg)) + ') { long r = 0; ' + ' '.join(f'r = r * 7 + (long)a{z} + (a{z} < 0) + (a{z} > 5);' for z in range(9)) + ' return r; }')
    for i, (t, nm, v, k) in enumerate(E): out.append(f'static __attribute__((noinline)) double fd{i}({t} a, float f) {{ {t} b = f; return a * 2.0 + b; }} static inline long in{i}({t} a) {{ a -= 1; return a < 0 ? -1 : (long)a; }}')
    def put(i): t = E[i][0]; return R.choice([f'({t})vz', f'r{i}(vz)', E[i][1][0], E[i][1][1], f'({t})(vz + {R.choice([1, 2, 3, -1, -2])})'])
    def obj(i): return R.choice([f'x{i}', f'x{i}', f'g{i}', f'a{i}[{R.randint(0, 2)}]', f's.m{i}', f's.b{i}', f's.f{i}', f'p{i}[0]', f'(*p{i})', f'r{i}({R.randint(0, 9)})', f'({E[i][0]}){R.randint(-2, 9)}', f'q->m{i}', f'q->b{i}'])
    for i, e in enumerate(E):
        L.append(f'    {e[0]} x{i} = {put(i)}, *p{i} = &s.m{i}; s.m{i} = {put(i)}; s.b{i} = {put(i)}; s.f{i} = {put(i)};')
    sm = [i for i, e in enumerate(E) if not wide(e)] or [0]; N = len(E)
    def leaf(i):
        c = R.random()
        return obj(i) if c < .7 else R.choice(E[i][1]) if c < .8 else f'{R.choice(["-", "~", "!", "+"])}({E[i][0]}){R.randint(0, 99)}'
    for _ in range(46):
        i, j = R.randrange(N), R.randrange(N); k = R.choice([1, 2, 3, 5, 7, 9]); c = R.randrange(26); a, b = obj(i), obj(j)
        if c == 0: L.append(f'    P({num()}, {a});')
        elif c == 1: L.append(f'    P({num()}, {a} {R.choice(["<", ">", "<=", ">=", "==", "!="])} {R.choice([b, "-1", "0", "vi", "vu", "(long)-1", "-1.0", str(k)])});')
        elif c == 2: L.append(f'    P({num()}, {a} - {k}u + 0);')
        elif c == 3: L.append(f'    P({num()}, ({leaf(i)}) / {k});')
        elif c == 4: L.append(f'    P({num()}, ({a} & 0xffff) - {k + 70000});' if wide(E[i]) else f'    P({num()}, ({a} >> 1) - {k});')
        elif c == 5: L.append(f'    P({num()}, {a} >> {R.randint(0, 7)});')
        elif c == 6: L.append(f'    P({num()}, ({a} & 255) << {R.randint(0, 7)});')
        elif c == 7: L.append(f'    P({num()}, {a} % {k});')
        elif c == 8: L.append(f'    P({num()}, vi ? {a} : {R.choice(["-1", b, "vu", "1L"])});')
        elif c == 9: L.append(f'    printf("{num()} %.3f\\n", (double){a});')
        elif c == 10: L.append(f'    printf("{num()} %.3f\\n", {a} * 0.5 + {k});')
        elif c == 11: L.append(f'    Q({num()}, sizeof({a}) + 0);' if not (a.startswith('s.b') or a.startswith('s.f') or a.startswith('q->b')) else f'    Q({num()}, sizeof({a} + 1));')
        elif c == 12:
            t = R.choice([f'x{i}', f's.m{i}', f's.f{i}', f'g{i}', f's.b{i}']); op = R.choice(['&=', '|=', '^=', '%=', '/=', '>>='])
            L.append(f'    {t} {op} {k}; P({num()}, {t});')
        elif c == 13:
            t = R.choice([f'x{i}', f's.m{i}', f's.f{i}', f'g{i}', f's.b{i}']); L.append(f'    {t} = ({E[i][0]}){R.randint(0, 2)}; Q({num()}, {R.choice(["%s--", "--%s", "%s++", "++%s", "%s -= 2", "%s += -1"]) % t}); P({num()}, {t});')
        elif c == 14: L.append(f'    switch ({a} - {R.randint(0, 3)}) {{ case -1: Q({num()}, 1); break; case 0: Q({num()}, 2); break; case 1: case 2: Q({num()}, 3); break; default: Q({num()}, 4); }}')
        elif c == 15:      # (a bit-field of an 8-byte type has in gcc a type of its own width, to which the cases are converted: not here)
            if wide(E[i]) and ('.b' in a or '>b' in a): a = f'x{i}'
            L.append(f'    switch ({a}) {{ case {E[i][1][0]}: Q({num()}, 1); break; case {E[i][1][1]}: Q({num()}, 2); break; default: Q({num()}, 3); }}')
        elif c == 16: q = R.choice(sm); L.append(f'    Q({num()}, va(3, {obj(q) if E[q][2][0] >= 0 or 1 else 0}, {E[q][1][0]}, (int){a}));' if 'long' not in out[1 + q] else f'    Q({num()}, {a});')
        elif c == 17: L.append(f'    Q({num()}, vl(2, (long){a}, (long)({b} + 0)));')
        elif c == 18: L.append(f'    P({num()}, {a} {R.choice(["&", "|", "^"])} {b});')
        elif c == 19: L.append(f'    P({num()}, {R.choice(E[i][1])}); Q({num()}, K{i}); Q({num()}, c{i} + sizeof z{i});')
        elif c == 20: L.append(f'    Q({num()}, {a} * (unsigned char){k} + vu);' if not wide(E[i]) and i in sm and abs(E[i][2][1]) < 1000 else f'    Q({num()}, {a} == ({E[i][0]}){R.choice([-1, 1, E[i][2][1]])});')
        elif c == 21: L.append(f'    Q({num()}, many({", ".join(obj(q) for q in sg)}));')
        elif c == 22: L.append(f'    printf("{num()} %.3f\\n", fd{i}({a}, {R.choice(["2.5f", "(float)vu", "100.0f"])}));')
        elif c == 23: L.append(f'    Q({num()}, in{i}({a}));')
        elif c == 24: L.append(f'    printf("{num()} %.3f %.3f %.3f %d %ld %ld\\n", d{i}, h{i}, w{i}, o{i}, (long)y{i}[0], (long)y{i}[1]);')
        else: L.append(f'    if ({a}{R.choice(["", " - 1 < 0", " > -1", " < vi - 2"])}) Q({num()}, 1); else Q({num()}, 0);')
    body = '\n'.join(L)
    out.append(f'static __attribute__((noinline)) void run(int vi, unsigned vu, struct S *q) {{\n{body}\n}}')
    out.append('int main(void) { for (int i = 0; i < 4; i++) { vz = i * 3 - 2; run(i - 1, i, &s); } return 0; }')
    return '\n'.join(out) + '\n', ['-std=gnu17' if seed % 2 else '-std=gnu23'] + (['-fshort-enums'] if short else [])
D = A.keep or tempfile.mkdtemp(); os.makedirs(D, exist_ok=True); lines = bad = ref = skipped = 0
for seed in range(A.start, A.start + A.seeds):
    text, opt = program(seed); c = f'{D}/e{seed}.c'; open(c, 'w').write(text)
    g = subprocess.run(['gcc', '-w', '-O1', '-fwrapv', *opt, c, '-o', f'{D}/g{seed}'], capture_output=True, text=True)
    if g.returncode: skipped += 1; print('gcc refuses', c, g.stderr[:300]); continue
    want = subprocess.run([f'{D}/g{seed}'], capture_output=True, text=True, timeout=20).stdout.split('\n')
    for o in ([], ['-O0']):
        r = subprocess.run(A.gpucc.split() + ['-w', *opt, *o, c, '-o', f'{D}/p{seed}'], capture_output=True, text=True)
        if r.returncode: ref += 1; print('refused', c, r.stderr[:200]); break
        got = subprocess.run([f'{D}/p{seed}'], capture_output=True, text=True, timeout=20).stdout.split('\n')
        lines += len(want); d = [(x, y) for x, y in zip(want, got) if x != y]
        if d or len(want) != len(got):
            bad += 1; m = d[0][0].split()[0] if d else '?'
            print(f'{c} {" ".join(opt + o)}: {len(d)} lines, first: gcc {d[0][0] if d else len(want)} | gpucc {d[0][1] if d else len(got)}'); print('   ', next((l.strip() for l in text.split('\n') if f'({m},' in l or f'"{m} ' in l), '')[:220])
print(f'fuzz_enum: {lines} lines, {bad} programs differ, {ref} refused, {skipped} not valid for gcc'); sys.exit(bool(bad or ref))
