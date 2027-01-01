# local value numbering over the machine code: pure GPR instructions whose value the block computed before
import sys,re,collections
import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import llmrw as L, branchy as B; B.L=L
J=re.compile(r'(j\w+)\s+([0-9a-f]+)')
names=['a','b','c','d','S','D','B','P']
def reg(r):
    r=r.strip('%')
    m=re.match(r'r(\d+)([dwb]?)$',r)
    if m: return 'r'+m.group(1),{'':8,'d':4,'w':2,'b':1}[m.group(2)]
    t={'ax':'a','bx':'b','cx':'c','dx':'d','si':'S','di':'D','bp':'B','sp':'P'}
    if r[0]=='r' and r[1:] in t: return t[r[1:]],8
    if r[0]=='e' and r[1:] in t: return t[r[1:]],4
    if r in t: return t[r],2
    if r in ('al','bl','cl','dl'): return r[0],1
    if r in ('sil','dil','bpl','spl'): return t[r[:2]],1
    return None,0
def args(s):
    o=[];d=0;c=''
    for ch in s:
        if ch=='(':d+=1
        if ch==')':d-=1
        if ch==',' and d==0:o.append(c);c=''
        else:c+=ch
    o.append(c);return [x.strip() for x in o]
for p in B.load_programs(os.path.join(os.path.dirname(os.path.abspath(__file__)),'examples-3','programs.json'),sys.argv[1:]):
    for kind in ('gpucc','gcc3'):
        pg=B.profile_exe(p,kind,kind+'.vn'); w=collections.Counter(pg['samples']); T=pg['total']
        rep=collections.Counter(); tm=collections.Counter(); blk=collections.Counter(); fnc=collections.Counter(); hotn=0
        for (n,s),f in pg['fns'].items():
            if not f['hi'] or 'harness' in s: continue
            ins=B.disasm(pg['exe'],f['lo'],f['hi']); tg=set(int(m.group(2),16) for _,t in ins for m in [J.match(t)] if m)
            # blocks
            i=0
            while i<len(ins):
                j=i+1
                while j<len(ins) and ins[j][0] not in tg and not ins[j-1][1].startswith(('j','ret')): j+=1
                bt=sum(w.get(ins[x][0],0) for x in range(i,j))
                if bt:
                    val={};tab={};cnt=[0];hits=collections.Counter();ln=0
                    def new(): cnt[0]+=1; return cnt[0]
                    def v(r): 
                        if r not in val: val[r]=new()
                        return val[r]
                    memv=0
                    for x in range(i,j):
                        t=ins[x][1]; m=t.split(None,1); op=m[0]
                        if op.startswith(('nop','xchg','data','cs')): continue
                        ln+=1
                        if len(m)<2: continue
                        a=args(m[1]); d,dw=reg(a[-1]) if a[-1].startswith('%') else (None,0)
                        if op.startswith('call'):
                            for r in list(val):
                                if r in 'acdSD' or r in('r8','r9','r10','r11'): val.pop(r)
                            memv+=1000; continue
                        if op.startswith(('cmp','test','push','j','ucomi','comi')): continue
                        def o(z):
                            if z.startswith('%'):
                                r,wd=reg(z); return (v(r),wd) if r else ('x',new())
                            if '(' in z:
                                q=re.match(r'(-?[0-9a-fx]*)\((.*)\)',z); 
                                return ('m',q.group(1),tuple(v(reg(y)[0]) if y.startswith('%') and reg(y)[0] else y for y in q.group(2).split(',')))
                            return z
                        if d is None:
                            if a[-1].endswith(')'): memv+=1
                            continue
                        if op=='xor' and a[0]==a[1]: val[d]=new(); continue
                        if op=='mov' and a[0].startswith('%') and dw==8: val[d]=v(reg(a[0])[0]) if reg(a[0])[0] else new(); continue
                        if op in('mov','movslq','movzbl','movzwl','movsbl','movswl','lea') or (op=='imul' and len(a)==3): key=(op,dw)+tuple(o(z) for z in a[:-1]); two=False
                        elif op in('add','sub','imul','shl','shr','sar','and','or','xor','neg','not'): key=(op,dw)+tuple(o(z) for z in a); two=True
                        else: val[d]=new(); continue
                        ld=op!='lea' and any('(' in z for z in a)
                        if ld: key+=(memv,)
                        if '$' in a[0] and op=='mov': cls='constant'
                        else: cls='load' if ld else {'movslq':'movslq'}.get(op,'arith')
                        if key in tab: hits[cls]+=1; val[d]=tab[key]; rep[cls]+=1
                        else: 
                            nv=new(); tab[key]=nv; val[d]=nv
                    for c,k in hits.items():
                        tm[c]+=bt*k/max(ln,1); fnc[(c,n)]+=bt*k/max(ln,1)
                i=j
        print('%-14s %-5s'%(p.name,kind),' '.join('%s: %d places %.1f%%'%(c,rep[c],100*tm[c]/T) for c in ('movslq','arith','load','constant')), '|', ', '.join('%s/%s %.1f'%(a[1],a[0],100*b/T) for a,b in fnc.most_common(5)))
