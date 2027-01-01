# reasm.py <in.o> <function> <out.s> [edits...]: the function as assembly that can be changed and put back in place.
# Everything but jumps inside the function is kept byte for byte; jump tables become label differences.
# Edits (addresses are offsets into the function, hex):
#   pad:<off>:<n>        n bytes of long NOPs in front of the instruction at off (jumps to it land behind them: not executed unless fallen into)
#   padx:<off>:<n>       the same, but jumps to off land in front of the padding (executed)
#   inl, thr: see below
import sys,subprocess,re,struct,tempfile
TMP=tempfile.mkstemp()[1]
NOP=['','90','6690','0f1f00','0f1f4000','0f1f440000','660f1f440000','0f1f8000000000','0f1f840000000000','660f1f840000000000']
def nops(n):
    o=[]
    while n: k=min(n,9); o.append('.byte '+','.join('0x'+NOP[k][i:i+2] for i in range(0,2*k,2))); n-=k
    return o
def load(obj,fn):
    sh=subprocess.run(['readelf','-sW',obj],stdout=-1,text=True).stdout.splitlines()
    val=size=None; 
    syms=[]
    for l in sh:
        p=l.split()
        if len(p)>=8 and p[3]=='FUNC' and p[6]=='1':
            syms.append((int(p[1],16),p[7]))
            if p[7]==fn: val=int(p[1],16); size=int(p[2],0)
    subprocess.run(['objcopy','-O','binary','-j','.text',obj,TMP],check=True)
    text=open(TMP,'rb').read()
    if not size: size=min([a for a,_ in syms if a>val]+[len(text)])-val
    rel={}
    for l in subprocess.run(['readelf','-rW',obj],stdout=-1,text=True).stdout.splitlines():
        m=re.match(r'([0-9a-f]{12,16})\s+\S+\s+(R_X86\S+)\s+[0-9a-f]+\s+(\S+)\s*([+-])\s*([0-9a-f]+)',l)
        if m: rel[int(m[1],16)]=(m[2],m[3],int(m[4]+m[5],16))
    return val,size,text,rel,syms
def main(obj,fn,out,edits):
    val,size,text,rel,syms=load(obj,fn); end=val+size
    # instruction starts by following control flow from the entry, tables found by lea rip / movslq pattern
    def dis(a,b):
        r=[]
        for l in subprocess.run(['objdump','-d','--start-address=%#x'%a,'--stop-address=%#x'%b,obj],stdout=-1,text=True).stdout.splitlines():
            m=re.match(r'\s+([0-9a-f]+):\t((?:[0-9a-f]{2} )+)\s*\t?(.*)',l)
            if m:
                n=len(m[2].split())
                if not m[3] and r: r[-1][1]+=n
                else: r.append([int(m[1],16),n,m[3]])
        return r
    tabs=[]; ins=[]; p=val
    while p<end:
        L=dis(p,end); stop=None
        for i,(a,n,t) in enumerate(L):
            if t.startswith('jmp    *') and i>=3:
                lea=[x for x in L[max(0,i-6):i] if x[2].startswith('lea') and '(%rip)' in x[2]]
                if lea:
                    la,ln,_=lea[-1]; tb=la+ln+struct.unpack('<i',text[la+ln-4:la+ln])[0]
                    bound=None
                    for x in L[max(0,i-12):i]:
                        m=re.match(r'cmp\s+\$0x([0-9a-f]+),',x[2])
                        if m: bound=int(m[1],16)
                    if tb==a+n and bound is not None: stop=(i,tb,bound+1); break
        if stop is None: ins+=L; break
        i,tb,cnt=stop; ins+=L[:i+1]; tabs.append((tb,cnt)); p=tb+4*cnt
    targets=set()
    for a,n,t in ins:
        m=re.match(r'(j\w+|call)\s+([0-9a-f]+)',t)
        if m and not any(a<=r<a+n for r in rel): targets.add(int(m[2],16))
        m=re.search(r'# ([0-9a-f]+)',t)
        if m and not any(a<=r<a+n for r in rel): targets.add(int(m[1],16))
    tt={}
    for tb,cnt in tabs:
        targets.add(tb); tt[tb]=[tb+struct.unpack('<i',text[tb+4*i:tb+4*i+4])[0] for i in range(cnt)]; targets|=set(tt[tb])
    E={}
    edits0=[e for e in edits if e[:3] in('inl','thr')]; edits=[e for e in edits if e not in edits0]
    for e in edits:
        k=e.split(':'); E.setdefault(int(k[1],16)+val,[]).append([k[0]]+[int(x) for x in k[2:]])
    o=['.text','.p2align 6','.globl '+fn,'.type %s,@function'%fn,fn+':']
    T=lambda x:'.L%x'%(x-val) if val<=x<end else '%s+%d'%(max((s for s in syms if s[0]<=x))[1],x-max((s for s in syms if s[0]<=x))[0])
    seq=sorted([(a,n,t) for a,n,t in ins]+[(tb,4*c,None) for tb,c in tabs])
    # inl:<off>:<from>:<to>: the jump at off is replaced by a copy of the code [from,to) (offsets into the function, hex)
    # thr:<hub>:<cold>:<fetch>:<fend>:<disp>:<dend>: every jump to hub becomes "first instruction of hub; jne cold; copy of fetch and disp"
    byaddr={a:i for i,(a,n,t) in enumerate(seq)}
    def rng(x,y): return [(a,n,t) for a,n,t in seq if x+val<=a<y+val]
    q=[]; H=[]
    for e in edits0:
        k=e.split(':'); h=[int(x,16) for x in k[1:]]
        if k[0]=='inl': i=[j for j,x in enumerate(seq) if x[0]==h[0]+val][0]; seq[i:i+1]=[(-seq[i][0],0,None)]+[(-1,n,(a,t)) for a,n,t in rng(h[1],h[2])]
        if k[0]=='thr': H=h
    if H:
        S=[]; c=[x for x in seq if x[0]==H[0]+val]+['J']+rng(H[2],H[3])+rng(H[4],H[5])
        for x in seq:
            if x[0]>0 and isinstance(x[2],str) and x[2].split()[0]=='jmp' and '*' not in x[2] and int(x[2].split()[1],16)==H[0]+val: S+=[(-x[0],0,None)]+[('J' if y=='J' else (-1,y[1],(y[0],y[2]))) for y in c]
            else: S.append(x)
        seq=S; targets.add(H[1]+val)
    for it in seq:
        if it=='J': o.append('jne .L%x'%H[1]); continue
        a,n,t=it
        if a<0 and t is None:
            if -a in targets: o.append('.L%x:'%(-a-val))
            continue
        if a==-1: a,t=t; o.append('#copy')
        cp=o and o[-1]=='#copy'
        post=[]
        for e in E.get(a,[]):
            if e[0]=='pad': o+=nops(e[1])
            elif e[0]=='padx': post+=nops(e[1])
        if a in targets and not cp: o.append('.L%x:'%(a-val))
        o+=post
        if t is None:
            o+=['.long .L%x-.L%x'%(x-val,a-val) for x in tt[a]]; continue
        rl=[r for r in rel if a<=r<a+n]; m=re.match(r'(j\w+|call)\s+([0-9a-f]+)',t)
        bs=text[a:a+n]; B=lambda b:'.byte '+','.join('0x%02x'%x for x in b) if b else ''
        if rl:
            r=rl[0]; ty,s,ad=rel[r]; o.append(B(bs[:r-a])); o.append('.reloc ., %s, %s%+d'%(ty,{'.rodata':'ro_base','.data':'da_base','.bss':'bs_base'}.get(s,s),ad)); o.append('.long 0'); 
            if r+4<a+n: o.append(B(bs[r-a+4:]))
        elif m:
            tg=int(m[2],16)
            if n>=5: o.append(B(bs[:n-4])); o.append('.long %s-.-4'%T(tg))
            else: o.append(B(bs[:n-1])); o.append('.byte %s-.-1'%T(tg))
        elif re.search(r'\(%rip\)',t):
            tg=int(re.search(r'# ([0-9a-f]+)',t)[1],16); o.append(B(bs[:n-4])); o.append('.long %s-.-4'%T(tg))
        else: o.append(B(bs))
    o+=['.size %s,.-%s'%(fn,fn),'.section .note.GNU-stack,"",@progbits']
    open(out,'w').write('\n'.join(x for x in o if x)+'\n')
if __name__=='__main__': main(sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4:])
