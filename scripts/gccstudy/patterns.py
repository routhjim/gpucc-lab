#!/usr/bin/env python3
"""patterns.py <label> [-v] <program>..: how much of what runs is (1a) an extension of something extended already, (1b) an extension whose upper half nobody reads,
(1c) the same extension again, (2) a loaded value only tested, (3) the same load every time round. Builds of gapclass.py."""
import sys,collections,re; sys.path.insert(0,sys.path[0]); import gapclass as G
lab=sys.argv[1]; V='-v' in sys.argv; R=lambda o:G.REG[o][0] if o in G.REG else None; SZ=lambda o:G.REG[o][1] if o in G.REG else 0
MSZ={'BYTE':1,'WORD':2,'DWORD':4,'QWORD':8}
def osz(x,i):
    o=x.ops[i]; m=re.match(r'(\w+) PTR',o); return MSZ.get(m[1],8) if m else SZ(o)
PROP={'add','sub','and','or','xor','imul','shl','sal','not','neg','lea','inc','dec'}
def fact(x,st):
    "what is known of the registers written: ('z',n) upper bits zero from n bytes on, ('s',n) sign extended from n bytes"
    if len(x.wr)!=1 or not x.ops or not R(x.ops[0]): return None
    d=SZ(x.ops[0]); m=x.mn
    if m in('movzx',): return {('z',osz(x,1))}
    if m in('movsx','movsxd'): return {('s',osz(x,1))} if d==8 else {('z',4)}
    if m.startswith('set'): return st.get(R(x.ops[0]))
    if m=='mov' and len(x.ops)==2:
        if R(x.ops[1]): f=set(st.get(R(x.ops[1]),())); return f if d==8 else ({a for a in f if a[0]=='z'}|{('z',4)} if d==4 else None)
        if re.match(r'0x[0-9a-f]+$|\d+$',x.ops[1]) and d>=4: v=int(x.ops[1],16); return {('z',1 if v<256 else 2 if v<65536 else 4)}|({('s',4)} if v<1<<31 else set())
        return {('z',4)} if d==4 else None
    if m=='xor' and x.ops[0]==x.ops[1]: return {('z',1),('s',4)}
    if m=='and' and d>=4 and len(x.ops)==2 and re.match(r'0x[0-9a-f]+$|\d+$',x.ops[1]): v=int(x.ops[1],16); return {('z',1 if v<256 else 2 if v<65536 else 4)}
    if d==4: return {('z',4)}
def covers(f,x):
    n=osz(x,1); d=SZ(x.ops[0])
    for k,w in f or ():
        if x.mn=='movzx' and k=='z' and w<=n: return True
        if x.mn in('movsx','movsxd') and ((k=='s' and w<=n) or (k=='z' and w<n)) and d==8: return True
        if x.mn=='movsx' and d==4 and k=='z' and w<n: return True
        if x.mn=='mov' and d==4 and k=='z' and w<=4: return True
    return False
def demand(x,lv):
    "registers read -> bytes of them that matter, with lv what matters behind"
    out={}; 
    def add(r,n): out[r]=max(out.get(r,0),n)
    if x.mem:
        for b in (x.mem.base,x.mem.idx):
            if R(b): add(R(b),8)
    if x.mn in('call','ret') or x.imp or not x.ops:
        for r in x.rd: add(r,8)
        return out
    w=set(x.wr); dst=R(x.ops[0]); dn=max(lv.get(dst,0),0) if dst in w else 0
    for i,o in enumerate(x.ops):
        r=R(o)
        if not r or '[' in o: continue
        if i==0 and dst in w and r not in x.rd: continue
        n=SZ(o)
        if x.mn in('movzx','movsx','movsxd') : n=min(n,dn) if dn else 0
        elif x.mn in PROP or x.mn=='mov' and dst in w: n=min(n,dn)
        if x.mn=='and' and i==0 and len(x.ops)==2 and re.match(r'0x[0-9a-f]+$|\d+$',x.ops[1]): v=int(x.ops[1],16); n=min(n,1 if v<256 else 2 if v<65536 else 4)
        if x.mn in('shl','sal','shr','sar') and i==1: n=1
        if n: add(r,n)
        if x.mn in PROP and x.mn!='lea' and False: pass
    for r in x.rd:
        if r not in out and r not in [R(o) for o in x.ops] and not (x.mem and r in (R(x.mem.base),R(x.mem.idx))): add(r,8)
    return out
for n in [a for a in sys.argv[2:] if a[0]!='-']:
    fs,wt=G.sample(n,lab); T=sum(sum(w) for w in wt.values()); C=collections.Counter(); EX=collections.defaultdict(collections.Counter); allx=0
    for k,w in wt.items():
        name,q=fs[k]; 
        try: at,bl,preds,succ=G.blocks(q)
        except Exception: continue
        OUT=[None]*len(bl); INN=[{} for _ in bl]; ch=True; it=0
        def fwd(b,st,act=None):
            st=dict(st)
            for i in range(*bl[b]):
                x=q[i]
                if act: act(i,x,st)
                f=fact(x,st)
                for r in x.wr: st.pop(r,None)
                if f: st[x.wr[0]]=frozenset(f)
            return st
        while ch and it<60:
            ch=False; it+=1
            for b in range(len(bl)):
                P=[OUT[p] for p in preds[b] if OUT[p] is not None]
                IN={} if b==0 or not P else {r:P[0][r]&frozenset.intersection(*(p.get(r,frozenset()) for p in P)) for r in P[0]}
                IN={r:f for r,f in IN.items() if f}; o=fwd(b,IN)
                if o!=OUT[b]: OUT[b]=o; INN[b]=IN; ch=True
        LO=[{} for _ in bl]; LI=[{} for _ in bl]; ch=True
        def bwd(b,lv,act=None):
            lv=dict(lv)
            for i in range(bl[b][1]-1,bl[b][0]-1,-1):
                x=q[i]
                if act: act(i,x,lv)
                dm=demand(x,lv)
                for r in x.wr: lv.pop(r,None)
                for r,m in dm.items(): lv[r]=max(lv.get(r,0),m)
            return lv
        while ch:
            ch=False
            for b in range(len(bl)-1,-1,-1):
                o={}
                for s in succ[b]:
                    for r,m in LI[s].items(): o[r]=max(o.get(r,0),m)
                li=bwd(b,o)
                if li!=LI[b] or o!=LO[b]: LI[b]=li; LO[b]=o; ch=True
        done=set()
        def A(i,x,st):
            global allx
            if x.mn in('movzx','movsx','movsxd') and not x.mem and R(x.ops[1]):
                allx+=w[i]
                if covers(st.get(R(x.ops[1])),x): C['1a already extended']+=w[i]; EX['1a already extended'][name,x.mn+' '+','.join(x.ops)]+=w[i]; done.add(i)
        def B(i,x,lv):
            if x.mn in('movzx','movsx','movsxd') and not x.mem and R(x.ops[1]) and i not in done and lv.get(x.wr[0],0)<=osz(x,1): C['1b upper bits unread']+=w[i]; EX['1b upper bits unread'][name,x.mn+' '+','.join(x.ops)]+=w[i]; done.add(i)
            if i+1<len(q) and x.mn in('mov','movzx','movsx','movsxd') and x.load() and len(x.wr)==1 and not(x.mem.base=='rip' and False):
                r=x.wr[0]
                for j in range(i+1,min(i+6,bl[bb][1])):
                    y=q[j]
                    if r in y.rd:
                        imm=len(y.ops)==2 and (re.match(r'0x[0-9a-f]+$|\d+$',y.ops[1]) or y.mn=='test' and y.ops[0]==y.ops[1])
                        if y.mn in('cmp','test','and') and imm and not y.mem and R(y.ops[0])==r:
                            dead=True
                            for z in range(j+1,bl[bb][1]):
                                if r in q[z].rd: dead=False; break
                                if r in q[z].wr: break
                            else: dead=LO[bb].get(r,0)==0
                            if dead: C['2 load, '+y.mn+' constant']+=w[i]; EX['2 load, '+y.mn+' constant'][name,x.mn+' '+','.join(x.ops)+' | '+y.mn+' '+','.join(y.ops)]+=w[i]
                        break
                    if r in y.wr or y.store() or y.mn=='call': break
        for b in range(len(bl)): fwd(b,INN[b],A)
        for bb in range(len(bl)): bwd(bb,LO[bb],B)
        for b,e in bl:
            seen={}
            for i in range(b,e):
                x=q[i]
                if x.mn in('movzx','movsx','movsxd') and not x.mem and R(x.ops[1]):
                    ky=(x.mn,R(x.ops[1]),osz(x,1),SZ(x.ops[0]))
                    if seen.get(ky) is not None and i not in done: C['1c repeated']+=w[i]; EX['1c repeated'][name,x.mn+' '+','.join(x.ops)]+=w[i]
                    new=ky if R(x.ops[1]) not in x.wr else None
                else: new=None
                for z in list(seen):
                    if z[1] in x.wr: del seen[z]
                if new: seen[new]=i
        for i,x in enumerate(q):
            if x.cls=='invar' and x.load(): C['3 same load every time']+=w[i]; EX['3 same load every time'][name,x.mn+' '+','.join(x.ops)]+=w[i]
    print('%-7s %-4s %5.0f M, register extensions %.1f%%:'%(n,lab,T,100*allx/T),', '.join('%s %.2f'%(a,100*b/T) for a,b in sorted(C.items())))
    if V:
        for c in sorted(EX): print('    ',c,'; '.join('%s: %s %.2f'%(f,t,100*v/T) for (f,t),v in EX[c].most_common(6)))
