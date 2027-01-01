#!/usr/bin/env python3
"""Random initialisers with designators (chains, ranges, missing braces, values given twice) for static and automatic objects:
the same values as gcc's. tests/hip/fuzz_desig.py [--seeds N] [--start S] [--keep DIR] [gpucc]   (4 files of 12 objects in one compile)"""
import argparse, os, random, subprocess, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
T='''struct S { int k; short v[3]; short m; }; struct B { unsigned x : 4, y : 9; int z; unsigned w : 3; }; struct A { int p; struct { char q; int r[2]; union { short u1; int u2; }; }; struct S s; }; struct N { struct S a[2]; int b[2][2]; }; enum { E0, E1, E2, E3 }; typedef char Str[5];
'''
TY={'int':None,'char':None,'short':None,'double':None,'struct S':[('k','int'),('v',('short',3)),('m','short')],'struct B':[('x','bf'),('y','bf'),('z','int'),('w','bf')],
 'struct A':[('p','int'),('q','char'),('r',('int',2)),('u1','short'),('u2','int'),('s','struct S')],'struct N':[('a',('struct S',2)),('b',(('int',2),2))]}
r=None
def val(): return r.choice([str(r.randint(0,7)),str(r.randint(0,7)),'-3','E%d'%r.randint(0,3),'1 + 2','(4)'])
def idx(n):
    lo=r.randrange(n); hi=r.randrange(lo,n); s=lambda x: f'E{x}' if x<4 and r.random()<.2 else str(x)
    return f'[{s(lo)} ... {s(hi)}]' if r.random()<.5 else f'[{s(lo)}]'
def desig(t,d):
    out=''; n=r.randint(1,4)
    while n>0:
        if isinstance(t,tuple): out+=idx(t[1]); t=t[0]
        elif TY.get(t): f=r.choice(TY[t]); out+='.'+f[0]; t=f[1]
        else: break
        n-=1
    return out,t
def init(t,d):
    agg=isinstance(t,tuple) or TY.get(t)
    if t==('char',5) and r.random()<.6: return r.choice(['"ab"','"abcde"','{"xy"}','"q" "r"']) if d>=9 else '{"xy"}' if r.random()<.5 else '{ "ab" "c" }'
    if not agg: return val()
    its=[]
    for _ in range(r.randint(0,5)):
        x=r.random()
        if x<.55:
            ds,u=desig(t,d); ag=isinstance(u,tuple) or TY.get(u)
            its.append(ds+' = '+(init(u,d-1) if not ag or (d>0 and r.random()<.7) else val()))
        else:
            e=t[0] if isinstance(t,tuple) else None
            its.append(init(e,d-1) if e and d>0 and (isinstance(e,tuple) or TY.get(e)) and r.random()<.3 else val())
    return '{ '+', '.join(its)+r.choice([',',''])+' }' if its else '{ }'
def decl(t,n):
    dims=''
    while isinstance(t,tuple): dims+=f'[{t[1]}]'; t=t[0]
    return f'{t} {n}{dims}'
def rt():
    b=r.choice(['int','char','short','double','struct S','struct B','struct A','struct N'])
    for _ in range(r.choice([0,1,1,2,2,3])): b=(b,r.randint(2,5))
    return ('char',5) if b=='char' else b

def leaves(t, e):   # every scalar of the object, member by member (bytes between members mean nothing in an automatic object)
    if isinstance(t, tuple): return [x for i in range(t[1]) for x in leaves(t[0], f"{e}[{i}]")]
    if TY.get(t): return [x for f, u in TY[t] if f != "u1" for x in leaves(u, e + "." + f)]
    return [e]
def main():
    global r
    ap = argparse.ArgumentParser(); ap.add_argument("gpucc", nargs="?", default=os.path.join(ROOT, "build-hip/gpucc")); ap.add_argument("--seeds", type=int, default=40); ap.add_argument("--start", type=int, default=1); ap.add_argument("--keep")
    A = ap.parse_args(); W = A.keep or tempfile.mkdtemp(); os.makedirs(W, exist_ok=True); objs = bad = 0
    for b in range(A.start, A.start + A.seeds, 4):
        fs = []; srcs = {}
        for s in range(b, min(b + 4, A.start + A.seeds)):
            r = random.Random(s); ds = []
            while len(ds) < 12:
                n = f"g{len(ds)}"; t = rt(); d = decl(t, n) + " = " + init(t, 3) + ";"
                if len(leaves(t, n)) > 300: continue
                p = subprocess.run(["gcc", "-std=gnu17", "-fsyntax-only", "-xc", "-"], input=(T + d).encode(), capture_output=True)
                if not p.returncode and b"excess elements" not in p.stderr: ds.append((n, d, t))
            show = lambda v: "\n".join(f'  printf("{v}{n}"); ' + " ".join(f"P({x});" for x in leaves(t, v + n)) + ' puts("");' for n, _, t in ds)
            src = T + """#include <stdio.h>
#define P(x) printf(" %g", (double)(x))
static __attribute__((noinline)) void dirty(void) { volatile char d[9000]; for (int i = 0; i < 9000; i++) d[i] = 0x5A; }
""" + "\n".join("static " + d for _, d, _ in ds) + "\nstatic __attribute__((noinline)) void aut(void) {\n" + "\n".join("  " + d.replace(" " + n, " a" + n, 1) for n, d, _ in ds) + "\n" + show("a") + "\n}\nint main(void) {\n" + show("") + "\n  dirty(); aut(); return 0; }\n"
            f = f"{W}/d{s}.c"; open(f, "w").write(src); fs.append(f); srcs[f] = {n: d for n, d, _ in ds}
            subprocess.run(["gcc", "-std=gnu17", "-O0", "-w", f, "-o", f[:-2] + ".g"], check=True)
        p = subprocess.run(A.gpucc.split() + ["--outdir", W] + fs, capture_output=True, text=True, timeout=600)
        if p.returncode: bad += 1; print("compile:", " ".join(fs), p.stderr[-400:])
        for f in fs:
            o = f[:-2] + ".o"
            if not os.path.exists(o): continue
            subprocess.run(["gcc", o, "-o", f[:-2] + ".p"], check=True); out = []
            for e in (".g", ".p"):
                try: q = subprocess.run([f[:-2] + e], capture_output=True, text=True, timeout=20); out.append(q.stdout.split("\n") if q.returncode == 0 else [f"status {q.returncode}"])
                except subprocess.TimeoutExpired: out.append(["time-out"])
            objs += 24
            for x, y in zip(out[0], out[1] + [""] * 30):
                if x != y: bad += 1; nm = x.split(" ")[0]; print(f, srcs[f].get(nm.replace("ag", "g")), "\n  gcc  ", x[:300], "\n  gpucc", y[:300])
            os.unlink(o)
    print(f"fuzz_desig: {objs} objects, {bad} bad"); sys.exit(bad != 0)
main()
