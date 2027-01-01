#!/usr/bin/env python3
"""Random types against gcc's layout: size, alignment, offsets of members, the bits a bit-field lies in, steps in arrays, and values
written by one and read through the other's view (bytes). Every difference breaks the interface to gcc's objects.
tests/hip/fuzz_layout.py [--seeds N] [--start S] [--keep DIR] [gpucc]   (4 files of 30 types in one compile)"""
import argparse, os, random, subprocess, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SC = ["char", "signed char", "unsigned char", "short", "unsigned short", "int", "unsigned", "long", "unsigned long", "long long", "unsigned long long", "float", "double", "_Bool", "void *", "int *", "enum E", "int (*)(int)", "long double", "__int128"]
SZ = dict(zip(SC, [1, 1, 1, 2, 2, 4, 4, 8, 8, 8, 8, 4, 8, 1, 8, 8, 4, 8, 16, 16]))
INT = ["char", "signed char", "unsigned char", "short", "unsigned short", "int", "unsigned", "long", "unsigned long", "long long", "_Bool", "enum E"]
class Gen:
    def __init__(s, seed): s.r = random.Random(seed); s.out = []; s.types = []; s.n = 0; s.ld = s.r.random() < .15
    def al(s, lo=True): return s.r.choice(["aligned(%d)" % s.r.choice([1, 2, 4, 8, 16, 32] if lo else [2, 4, 8, 16, 32]), "aligned(%d)" % s.r.choice([2, 4, 8, 16]), "__aligned__(%d)" % s.r.choice([4, 8]), "aligned", "aligned(sizeof(long))"])
    def typedef(s):                                                # a typedef, mostly with an alignment
        r = s.r; n = f"T{s.n}"; s.n += 1; b = r.choice(SC[:-3] + [t for t, k in s.types] * 2); a = f"__attribute__(({s.al()}))" if r.random() < .8 else ""
        x = r.random(); v = r.choice(["", "", "volatile ", "const "])
        d = f"typedef {v}{b} {n} {a};" if x < .5 else f"typedef {a} {v}{b} {n};" if x < .7 else f"typedef {v}{b} {a} {n};" if x < .8 else f"typedef {v}{b} {n}[{r.randint(1, 4)}] {a};"
        return n, d, "scalar" if x < .8 and b in SC else "other"
    def member(s, i, depth):
        r = s.r; x = r.random(); n = f"m{i}"; pa = r.choice([""] * 6 + [" __attribute__((packed))", f" __attribute__(({s.al()}))", f" __attribute__((packed, {s.al()}))"])
        ty = r.choice([t for t in SC if s.ld or t not in ("long double", "__int128")]) if r.random() < .5 or not s.types else r.choice([t for t, _ in s.types])
        if x < .28:
            t = r.choice(INT); w = 1 if t == "_Bool" else r.randint(1, 8 * SZ[t])
            if r.random() < .5: w = min(w, r.randint(1, 9))
            w = max(1, min(w, 8 * SZ[t] - 7)) if SZ[t] > 1 else w      # (gpucc refuses a packed bit-field over more bytes than its type has)
            if r.random() < .12: return f"{t} : {r.choice([0, 0, r.randint(1, 8 * SZ[t] if t != '_Bool' else 1)])};", []
            return f"{t} {n} : {w}{pa};", [(n, "b")]
        if x < .36 and depth: b, f = s.body(depth - 1, f"{n}_"); q = r.choice(["", "", " __attribute__((packed))", f" __attribute__(({s.al(False)}))"]); return f"{r.choice(['struct', 'union'])} {{ {b} }}{q};", f
        if x < .44 and depth: b, f = s.body(depth - 1, "q"); q = r.choice(["", "", " __attribute__((packed))", f" __attribute__(({s.al(False)}))"]); return f"{r.choice(['struct', 'union'])} {{ {b} }}{q} {n}{pa};", [(n, "o")] + [(f"{n}.{a}", k) for a, k in f]
        if x < .47: return f"_Alignas({r.choice([1, 2, 4, 8, 16, 'long', 'short'])}) {ty.replace('int (*)(int)', 'void *')} {n};", [(n, "o")]
        if ty == "int (*)(int)": return f"int (*{n})(int){pa};", [(n, "o")]
        if x < .62: return f"{ty} {n}[{r.choice([1, 2, 3, 5, 0])}]{pa};", [(n, "o")]
        return f"{r.choice(['', '', 'volatile ', 'const '])}{ty} {n}{pa};", [(n, "o")]
    def body(s, depth, pre=""):
        t, f = [], []
        for i in range(s.r.randint(1, 6)):
            m, g = s.member(f"{pre}{i}", depth); t.append(m); f += g
        return " ".join(t), f
    def agg(s):
        r = s.r; n = f"S{s.n}"; s.n += 1; k = "struct" if r.random() < .8 else "union"; b, f = s.body(2); q = r.choice([""] * 4 + [" __attribute__((packed))", " __attribute__((packed))", f" __attribute__(({s.al()}))", f" __attribute__((packed, {s.al()}))"])
        if k == "struct" and r.random() < .1: b += f" {r.choice(['char', 'int', 'long'])} fl[];"; f.append(("fl", "f"))
        p = r.choice([""] * 8 + ["1", "2", "4", "8"]); d = f"{k} {n} {{ {b} }}{q};" if r.random() < .6 else f"typedef {k} {{ {b} }}{q} {n}_t{r.choice(['', '', f' __attribute__(({s.al()}))'])};"
        t = f"{k} {n}" if not d.startswith("typedef") else f"{n}_t"
        if p: d = f"#pragma pack(push, {p})\n{d}\n#pragma pack(pop)"
        return t, d, f
PRE = '''#include <stdio.h>
#include <string.h>
#include <stddef.h>
#include <stdarg.h>
enum E { A, B, C };
static void bits(const char *t, const char *m, const void *p, unsigned n) { const unsigned char *b = p; printf("%s.%s bits", t, m); for (unsigned i = 0; i < n; i++) if (b[i]) printf(" %u:%02x", i, b[i]); puts(""); }
'''
def show(t, f, i, flex):
    o = [f'  {{ static {t} a[2]; static struct {{ char c; {t} x; char d; }} w; printf("{t} size %d align %d step %d in %d %d %d\\n", (int)sizeof({t}), (int)_Alignof({t}), sizeof({t}) ? (int)((char *)&a[1] - (char *)&a[0]) : 0, (int)offsetof(__typeof__(w), x), (int)offsetof(__typeof__(w), d), (int)sizeof w); }}' if not flex else
         f'  printf("{t} size %d align %d\\n", (int)sizeof({t}), (int)_Alignof({t}));']
    for m, k in f:
        if k in "of": o.append(f'  printf("{t}.{m} %d\\n", (int)offsetof({t}, {m}));')
        if k == "o": o.append(f'  printf("{t}.{m} size %d align %d\\n", (int)sizeof((({t} *)0)->{m}), (int)__alignof__((({t} *)0)->{m}));')
        if k == "b": o.append(f'  {{ static {t} v; memset(&v, 0, sizeof v); v.{m} = -1; bits("{t}", "{m}", &v, sizeof v); }}')
    return "\n".join(o)
def ok(text): return subprocess.run(["gcc", "-std=gnu17", "-w", "-fsyntax-only", "-xc", "-"], input=(PRE + text).encode(), capture_output=True).returncode == 0
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("gpucc", nargs="?", default=os.path.join(ROOT, "build-hip/gpucc")); ap.add_argument("--seeds", type=int, default=40); ap.add_argument("--start", type=int, default=1); ap.add_argument("--keep"); A = ap.parse_args()
    W = A.keep or tempfile.mkdtemp(); os.makedirs(W, exist_ok=True); lines = bad = ref = 0
    for b in range(A.start, A.start + A.seeds, 4):
        fs = []; src = {}
        for s in range(b, min(b + 4, A.start + A.seeds)):
            g = Gen(s); D, M, src_d = [], [], {}
            while len(M) < 30:
                if g.r.random() < .4: t, d, k = g.typedef(); f = []
                else: t, d, f = g.agg(); k = "other"
                flex = any(x[1] == "f" for x in f); m = show(t, f, len(M), flex)
                if not ok("\n".join(D) + "\n" + d + "\nvoid f(void) {\n" + m + "\n}\n"): continue
                D.append(d); M.append(m); src_d[t] = d
                if not flex: g.types.append((t, k))
            f = f"{W}/l{s}.c"; fs.append(f); src[f] = src_d
            open(f, "w").write(PRE + "\n".join(D) + "\n" + "\n".join(f"static void f{i}(void) {{\n{m}\n}}" for i, m in enumerate(M)) + "\nint main(void) { " + " ".join(f"f{i}();" for i in range(len(M))) + " return 0; }\n")
            subprocess.run(["gcc", "-std=gnu17", "-O0", "-w", f, "-o", f[:-2] + ".g"], check=True)
        p = subprocess.run(A.gpucc.split() + ["--outdir", W] + fs, capture_output=True, text=True, timeout=600)
        if p.returncode: ref += 1; print("refused:", p.stderr[:900])
        for f in fs:
            o = f[:-2] + ".o"
            if not os.path.exists(o): continue
            subprocess.run(["gcc", o, "-o", f[:-2] + ".p"], check=True); out = []
            for e in (".g", ".p"):
                try: q = subprocess.run([f[:-2] + e], capture_output=True, text=True, timeout=20); out.append(q.stdout.split("\n") + ([f"status {q.returncode}"] if q.returncode else []))
                except subprocess.TimeoutExpired: out.append(["time-out"])
            lines += len(out[0]); seen = set()
            for x, y in zip(out[0], out[1] + [""] * 9999):
                if x != y:
                    bad += 1; t = x.split(" size")[0].split(".")[0]
                    if t not in seen: seen.add(t); print(f, src[f].get(t, "")[:700], "\n  gcc  ", x[:200], "\n  gpucc", y[:200])
            os.unlink(o)
    print(f"fuzz_layout: {lines} lines, {bad} bad, {ref} compiles with something refused"); sys.exit(bool(bad or ref))
main()
