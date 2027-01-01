#!/usr/bin/env python3
"""survey.py [-i stdin-file] [-d directory] <program> [args]: what a program spends its instructions on, by pattern.

Shares of executed instructions (samples of retired instructions, spread over basic blocks): accesses to the frame (fpframe, intframe), floating-point
constants built in general registers (fpconst), tests of small pointers (ptr32), the check behind sqrt, jumps, moves; the top functions; and the
functions where the mispredicted branches are. SV=-v: the functions behind each pattern. Needs esamp next to it (gcc -O2 esamp.c -o esamp). Zen event numbers."""
import sys,subprocess,re,collections,bisect,os
a=sys.argv[1:]; inp=None; cwd=None
while a[0][0]=='-':
    if a[0]=='-i': inp=os.path.abspath(a[1])
    if a[0]=='-d': cwd=a[1]
    a=a[2:]
H=os.path.dirname(os.path.abspath(__file__)); b=os.path.abspath(a[0])
def samp(ev,P):
    subprocess.run(['taskset','-c','6','setarch','-R',H+'/esamp',str(P),H+'/s2.txt',b]+a[1:],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,stdin=open(inp) if inp else subprocess.DEVNULL,env=dict(os.environ,EV=ev),cwd=cwd)
    return [int(x,16)-off for x in open(H+'/s2.txt')]
pie=b'DYN' in subprocess.run(['readelf','-h',b],stdout=-1).stdout; off=0x555555554000 if pie else 0
ins=[];fn=None
for l in subprocess.run(['objdump','-d','--no-show-raw-insn','-j','.text',b],stdout=-1,text=True).stdout.splitlines():
    m=re.match(r'([0-9a-f]+) <(.*)>:',l)
    if m: fn=m[2]; continue
    m=re.match(r'\s+([0-9a-f]+):\t(.*)',l)
    if m: ins.append((int(m[1],16),m[2].split('#')[0].strip(),fn))
A=[i[0] for i in ins]
lead=set()
for i,(x,t,f) in enumerate(ins):
    if re.match(r'(j|call|ret)',t): 
        if i+1<len(ins): lead.add(i+1)
        m=re.match(r'j\w+\s+([0-9a-f]+)',t)
        if m:
            k=bisect.bisect_left(A,int(m[1],16))
            if k<len(A): lead.add(k)
    if i and f!=ins[i-1][2]: lead.add(i)
L=sorted(lead|{0}); P=2000003
ip=samp('c0',P); tot=len(ip); blk=collections.Counter(); lib=0
for x in ip:
    k=bisect.bisect_right(A,x)-1
    if k<0 or x>A[-1]+16: lib+=1; continue
    blk[bisect.bisect_right(L,k)-1]+=1
cnt={}
for q,n in blk.items():
    e=L[q+1] if q+1<len(L) else len(ins); 
    for k in range(L[q],e): cnt[k]=n/(e-L[q])
pat=collections.Counter(); byf=collections.Counter(); top=collections.defaultdict(collections.Counter)
for k,n in cnt.items():
    x,t,f=ins[k]; p=ins[k-1][1] if k else ''; nx=ins[k+1][1] if k+1<len(ins) else ''
    byf[f]+=n
    def c(nm): pat[nm]+=n; top[nm][f]+=n
    fr=re.search(r'\(%r[bs]p',t) is not None; xm='xmm' in t or 'ymm' in t
    if xm and fr and not t.startswith('movaps %') : c('fpframe')
    if re.match(r'(movabs \$|xor +%(\w+),%\2$|mov +\$)',t) and re.match(r'(movq|movd) +%[re]\w+,%xmm',nx): c('fpconst')
    if re.match(r'(movq|movd) +%[re]\w+,%xmm',t): c('fpconst')
    if re.match(r'lea +.*\(%rip\)',t) and re.search(r'^mov(sd|ss|aps) +\(%r..\)',nx): c('fpglob')
    m=re.match(r'test +%(\w+),%(\w+)$',t)
    if m and m[1]==m[2] and nx.startswith('js') : c('ptr32')
    if t.startswith('js') and p.startswith('test'): c('ptr32')
    if re.match(r'ucomis[sd] +%(xmm\d+),%\1$',t) or (t.startswith('jnp') and re.match(r'ucomis[sd] +%(xmm\d+),%\1$',p)): c('sqrtchk')
    if not xm and fr and t.startswith('mov'): c('intframe')
    if t.startswith('jmp') and '*' not in t: c('jmp')
    if re.match(r'j[^m]',t): c('jcc')
    if re.match(r'mov +%\w+,%\w+$',t): c('regmove')
    if re.match(r'call|ret',t): c('callret')
g=lambda d,n=3:', '.join('%s %.1f'%(f[:24],100*v/tot) for f,v in d.most_common(n))
print('%-12s %6.0f Minstr, libs %4.1f%% | %s | top: %s'%(os.path.basename(b),tot*P/1e6,100*lib/tot,' '.join('%s %.1f'%(k,100*v/tot) for k,v in pat.most_common()),g(byf,4)))
ms=samp('c3',20011); mf=collections.Counter()
for x in ms:
    k=bisect.bisect_right(A,x)-1
    if 0<=k and x<=A[-1]+16: mf[ins[k][2]]+=1
print('   misses %.1f M (%.1f per 1000 instr): %s'%(len(ms)*20011/1e6,1e3*len(ms)*20011/max(1,tot*P),', '.join('%s %.1f'%(f,n*20011/1e6) for f,n in mf.most_common(5))))
if '-v' in os.environ.get('SV',''): print('   ',{k:g(v) for k,v in top.items() if pat[k]>0.02*tot})
