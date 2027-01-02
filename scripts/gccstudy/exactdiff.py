#!/usr/bin/env python3
"""Exact counts (step.c) of two builds by function and class of instruction, and the code of one function with its counts.

  exactdiff.py show <label> <label>            exactdiff.py dump <label> <function> [fewest million]
In $EXACT_DIR (default .work/exact): sq.<label> (linked with -no-pie), <label>.100.cnt and <label>.500.cnt (runs with 100 and 500 rows; times 750)."""
import sys,os,collections
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); os.environ.setdefault("ONLY","sqlite"); D=os.environ.get("EXACT_DIR",".work/exact")+"/"
import gapclass as G, calls as C
CN=["all","move","across","entry","frame","branch","arith","lea","load","store","extend","cond","const","repeat","call"]
def load(l):
    a,b=({int(x.split()[0],16):int(x.split()[1]) for x in open(D+'%s.%s.cnt'%(l,n))} for n in (100,500))
    return lambda ad:max(0,(b.get(ad,0)-a.get(ad,0))*750/1e6)
def prof(l):
    w=load(l); R={}
    for f,q in G.disasm(D+'sq.'+l):
        W=[w(x.a) for x in q]
        if not any(W): continue
        r=R.setdefault(f.split('.')[0],collections.Counter()); s=C.split(q,W)
        for k in("across","entry"): r[k]+=s[k]
        r["call"]+=s["calls"]; fr=s["frame"]
        r["frame"]+=fr
        try: G.classify(q)
        except Exception: 
            for x in q: x.cls=G.plain(x)
        t=collections.Counter()
        for x,v in zip(q,W):
            c=x.cls; r["all"]+=v
            if c in("call","frame"): continue
            c={"addr":"lea","invar":"repeat"}.get(c,c)
            r[c]+=v
    return R
def show(ls,n=30):
    P=[prof(l) for l in ls]; z=collections.Counter()
    print("%-26s"%""+"".join("%7s"%c for c in CN)); 
    tot=[sum(p.values(),collections.Counter()) for p in P]
    for l,t in zip(ls,tot): print("%-26s"%l+"".join("%7.0f"%t[c] for c in CN), {k:round(v) for k,v in t.items() if k not in CN})
    d=lambda f:P[-1].get(f,z)["all"]-P[0].get(f,z)["all"]
    for f in sorted(set().union(*P),key=d,reverse=True)[:n]:
        print("%-26s"%f[:26]+"".join("%7.0f"%(P[-1].get(f,z)[c]-P[0].get(f,z)[c]) for c in CN),"| %d %d"%(P[0].get(f,z)["all"],P[-1].get(f,z)["all"]))
def dump(l,fn,mn=0.3):
    w=load(l)
    for f,q in G.disasm(D+'sq.'+l):
        if f.split('.')[0]!=fn: continue
        print("==",f); last=True
        for x in q:
            v=w(x.a)
            if v<mn: 
                if last: print("   ...")
                last=False; continue
            last=True; print("%6.1f %6x %-7s %s%s"%(v,x.a,x.mn,",".join(x.ops)," <%s>"%x.sym if x.sym else ""))
if sys.argv[1]=="show": show(sys.argv[2:])
else: dump(sys.argv[2],sys.argv[3],float(sys.argv[4]) if len(sys.argv)>4 else 0.3)
