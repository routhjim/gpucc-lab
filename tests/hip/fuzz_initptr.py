#!/usr/bin/env python3
"""Random constant initialisers of pointers and numbers: static objects at file scope and in functions, and the same for automatic
ones. gcc says what each holds. tests/hip/fuzz_initptr.py [--seeds N] [--start S] [--keep DIR] [gpucc]   (4 files of 24 objects a compile)
A pointer is printed as its distance from the structure all objects are members of; what gcc does not take for a constant is left out."""
import argparse, os, random, subprocess, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
H = '''#include <stdio.h>
#include <stddef.h>
#include <stdint.h>
struct In { char c; int v[4]; }; struct S { int id; const char *name; struct In in[3]; struct S *self; double d[2]; };
enum { E0, E1, E2, E3 }; typedef int (*F)(int); typedef int Row[4]; typedef struct S *SP;
extern struct G { int arr[10], mat[3][4], one; struct S t[4], s1; char buf[32]; } G; extern int fn(int), fm(int);
#define arr G.arr
#define mat G.mat
#define one G.one
#define t G.t
#define s1 G.s1
#define buf G.buf
'''
DEF = '''struct G G; int fn(int x) { return x + 1; } int fm(int x) { return x * 2; }
static void show(const char *n, const void *p) {
    if (!p) { printf("%s null\\n", n); return; }
    if (p == (void *)fn || p == (void *)fm) { printf("%s %s\\n", n, p == (void *)fn ? "fn" : "fm"); return; }
    if ((uintptr_t)p - (uintptr_t)&G + 65536 < 1u << 20) { printf("%s G%+ld\\n", n, (long)((uintptr_t)p - (uintptr_t)&G)); return; }
    if ((uintptr_t)p + 65536 < 131072) { printf("%s =%ld\\n", n, (long)p); return; }
    printf("%s outside\\n", n); }
'''
r = None
def n(lo=0, hi=3):
    v = r.randint(lo, hi)
    return r.choice([str(v), str(v), f"E{v}" if 0 <= v <= 3 else str(v), f"({v})", f"{v - 1} + 1" if v else "0", f"(int)sizeof(char[{v}])" if v > 0 else "0", f"{v * 2} / 2"])
def cond(): return r.choice(["1", "0", "sizeof(long) == 8", "E1 > E2", "!0", "E0", "__builtin_constant_p(3)", "(1 && !0)", "__builtin_strlen(\"ab\") == 2", "offsetof(struct S, in) > 8"])
def ip(d):       # int *
    if d <= 0: return r.choice(["arr", f"&arr[{n(0, 9)}]", "&one", f"mat[{n(0, 2)}]", f"&t[{n()}].id", "&s1.id", f"s1.in[{n(0, 2)}].v", f"{n(0, 9)} + arr"])
    a = lambda: ip(d - 1)
    return r.choice([lambda: f"({a()})", lambda: f"{a()} + {n()}", lambda: f"({a()}) - {n()}", lambda: f"&({a()})[{n()}]", lambda: f"&*({a()})", lambda: f"({cond()} ? {a()} : {a()})", lambda: f"(int *)({cp(d - 1)})", lambda: f"(int *){vp(d - 1)}",
        lambda: f"&({sp(d - 1)})->id", lambda: f"({sp(d - 1)})->in[{n(0, 2)}].v", lambda: f"&({sp(d - 1)})->in[{n(0, 2)}].v[{n()}]", lambda: f"*({rp(d - 1)})", lambda: f"*({rp(d - 1)}) + {n()}", lambda: f"&(*({rp(d - 1)}))[{n()}]", lambda: f"&{r.randint(0, 9)}[arr]",
        lambda: f"({cond()} ? {a()} : (void *)0)", lambda: f"({cond()} ? ((void *)0) : {a()})", lambda: f"(int *)(uintptr_t)({a()})", lambda: f"{n()} + ({a()})"])()
def rp(d): return r.choice([lambda: "mat", lambda: f"mat + {n(0, 2)}", lambda: f"&mat[{n(0, 2)}]", lambda: f"(Row *)({ip(d - 1)})"])() if d > 0 else "mat"
def sp(d):       # struct S *
    if d <= 0: return r.choice(["t", "&s1", f"&t[{n()}]", f"t + {n()}"])
    a = lambda: sp(d - 1)
    return r.choice([lambda: f"({a()})", lambda: f"({a()}) + {n(0, 2)}", lambda: f"&({a()})[{n(0, 2)}]", lambda: f"({cond()} ? {a()} : {a()})", lambda: f"(struct S *)({cp(d - 1)})", lambda: f"(SP){vp(d - 1)}", lambda: f"(struct S *)((char *)({a()}) + sizeof(struct S))",
        lambda: f"(struct S *)((char *)&({a()})->in - offsetof(struct S, in))"])()
def cp(d):       # char *
    if d <= 0: return r.choice(["buf", f"&buf[{n(0, 31)}]", f"buf + {n(0, 9)}", f"&t[{n()}].in[{n(0, 2)}].c"])
    a = lambda: cp(d - 1)
    return r.choice([lambda: f"({a()})", lambda: f"({a()}) + {n(0, 9)}", lambda: f"(char *)({ip(d - 1)}) + {n(0, 9)}", lambda: f"(char *)({sp(d - 1)}) + offsetof(struct S, in[{n(0, 2)}].v)", lambda: f"(char *)({a()})", lambda: f"&({sp(d - 1)})->in[{n(0, 2)}].c", lambda: f"({cond()} ? {a()} : {a()})", lambda: f"(char *){vp(d - 1)} + {n()}"])()
def vp(d): return r.choice([lambda: f"(void *)({ip(d - 1)})", lambda: f"(void *)({sp(d - 1)})", lambda: f"(void *)({cp(d - 1)})", lambda: "(void *)0", lambda: f"(const void *)({cp(d - 1)})"])()
def st(d): return r.choice([lambda: '"yes"', lambda: f'"hello" + {n()}', lambda: f'&"world"[{n()}]', lambda: f'({cond()} ? "yes" : "no")', lambda: '"ab" "cd"', lambda: f'(const char *)("abcdef" + {n()})', lambda: f'{cond()} ? "a" : 0', lambda: f'("xy\\0z") + {n()}'])()
def fp(d): return r.choice(["fn", "&fm", "*fn", f"({cond()} ? fn : fm)", "(F)fm", "(F)(void *)fn", f"({cond()} ? fn : (void *)0)", "0", "&*fn", "**fm"])
def num(d):
    if d <= 0: return r.choice([n(), n(0, 9), "-2", "'a'", "1.5", "E3", "16", "3L", "2.5f"])
    a = lambda: num(d - 1)
    return r.choice([lambda: f"({a()} + {a()})", lambda: f"({a()} * {a()})", lambda: f"({a()} - {a()})", lambda: f"(int)({a()})", lambda: f"(double)({a()})", lambda: f"(signed char)({a()})", lambda: f"({cond()} ? {a()} : {a()})", lambda: f"-({a()})", lambda: f"!({a()})", lambda: f"({a()} < {a()})",
        lambda: f"(&arr[{n(0, 9)}] - &arr[{n(0, 9)}])", lambda: f"(long)((char *)&t[{n()}].in[1] - (char *)t)", lambda: f"offsetof(struct S, in[{n(0, 2)}].v[1])", lambda: '__builtin_strlen("abc")', lambda: f"__builtin_abs((int)({a()}))", lambda: f"__builtin_fabs({a()})", lambda: f"(int)sizeof(*({sp(0)}))", lambda: f"({a()} / 2)", lambda: "(&one == 0)", lambda: "(arr != 0)", lambda: "(&t[1] == t + 1)"])()
K = [("int *", ip, 'show("%s", %s);'), ("struct S *", sp, 'show("%s", %s);'), ("char *", cp, 'show("%s", %s);'), ("const void *", vp, 'show("%s", %s);'), ("const char *", st, 'printf("%s %%s\\n", %s ? %s : "(null)");'), ("F ", fp, 'show("%s", (void *)%s);'),
     ("int ", num, 'printf("%s %%d\\n", %s);'), ("long ", num, 'printf("%s %%ld\\n", %s);'), ("double ", num, 'printf("%s %%g\\n", %s);'), ("short ", num, 'printf("%s %%d\\n", %s);'), ("uintptr_t ", lambda d: f"(uintptr_t)({ip(d)}) + {n()}", 'show("%s", (void *)%s);'), ("Row *", rp, 'show("%s", %s);')]
def pr(k, e): f = K[k][2]; return f % ((e,) * (3 if K[k][0] == "const char *" else 2))
def obj(v, k, j, x, c, vals):       # the declaration of v<name>
    ty, ty2 = K[k][0], K[j][0]
    if x < .6: return f"{ty}{v} = {vals[0]};", [(k, v)]
    if x < .8: return f"{ty}{v}[] = {{ " + ", ".join(vals[:c]) + " };", [(k, f"{v}[{i}]") for i in range(c)]
    return f"struct {{ {ty}a; {ty2}b[2]; }} {v}[2] = {{ {{ {vals[0]}, {{ {vals[4]}, {vals[5]} }} }}, {{ .b[1] = {vals[6]}, .a = {vals[1]} }} }};", [(a, v + b) for i in (0, 1) for a, b in ((k, f"[{i}].a"), (j, f"[{i}].b[0]"), (j, f"[{i}].b[1]"))]
def main():
    global r
    ap = argparse.ArgumentParser(); ap.add_argument("gpucc", nargs="?", default=os.path.join(ROOT, "build-hip/gpucc")); ap.add_argument("--seeds", type=int, default=40); ap.add_argument("--start", type=int, default=1); ap.add_argument("--keep"); A = ap.parse_args()
    W = A.keep or tempfile.mkdtemp(); os.makedirs(W, exist_ok=True); vals = bad = ref = 0
    for b in range(A.start, A.start + A.seeds, 4):
        fs = []; src = {}
        for s in range(b, min(b + 4, A.start + A.seeds)):
            r = random.Random(s); O = []
            while len(O) < 24:
                k, j = r.randrange(len(K)), r.randrange(len(K)); d = r.randint(0, 4); q = (k, j, r.random(), r.randint(1, 4), [K[k][1](d)] + [K[k][1](r.randint(0, 3)) for _ in range(3)] + [K[j][1](e) for e in (1, 2, d)])
                t = obj("g0", *q)[0]
                if len(t) > 1500: continue
                p = subprocess.run(["gcc", "-std=gnu17", "-Werror=overflow", "-Wno-all", "-fsyntax-only", "-xc", "-"], input=(H + "static " + t).encode(), capture_output=True)
                if p.returncode == 0: O.append(q)
            D = lambda v, rng, st: "\n".join(st + obj(f"{v}{i}", *O[i])[0] for i in rng); P = lambda v, rng: "\n".join("    " + pr(k, e) for i in rng for k, e in obj(f"{v}{i}", *O[i])[1])
            f = f"{W}/p{s}.c"; fs.append(f); src[f] = {f"{v}{i}": obj(f"{v}{i}", *O[i])[0] for v in "gla" for i in range(24)}
            open(f, "w").write(H + DEF + D("g", range(24), "static ") + "\nstatic void loc(void) {\n" + D("l", range(24), "  static ") + "\n" + P("l", range(24)) + "\n}\nstatic void aut(void) {\n" + D("a", range(24), "  ") + "\n" + P("a", range(24)) + "\n}\nint main(void) {\n" + P("g", range(24)) + "\n  loc(); aut(); return 0; }\n")
            subprocess.run(["gcc", "-std=gnu17", "-O0", "-w", f, "-o", f[:-2] + ".g"], check=True)
        p = subprocess.run(A.gpucc.split() + ["--outdir", W] + fs, capture_output=True, text=True, timeout=600)
        if p.returncode: ref += 1; print("refused:", p.stderr[:900])
        for f in fs:
            o = f[:-2] + ".o"
            if not os.path.exists(o): continue
            subprocess.run(["gcc", o, "-o", f[:-2] + ".p"], check=True); out = []
            for e in (".g", ".p"):
                try: q = subprocess.run([f[:-2] + e], capture_output=True, text=True, timeout=20, errors="replace"); out.append(q.stdout.split("\n") + ([f"status {q.returncode}"] if q.returncode else []))
                except subprocess.TimeoutExpired: out.append(["time-out"])
            vals += len(out[0])
            for x, y in zip(out[0], out[1] + [""] * 9999):
                if x != y: bad += 1; print(f, src[f].get(x.split(" ")[0].split("[")[0], "")[:700], "\n  gcc  ", x[:200], "\n  gpucc", y[:200])
            os.unlink(o)
    print(f"fuzz_initptr: {vals} values, {bad} bad, {ref} compiles with something refused"); sys.exit(bool(bad or ref))
main()
