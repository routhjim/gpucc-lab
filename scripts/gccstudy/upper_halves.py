#!/usr/bin/env python3
"""upper_halves.py <exe>..: functions in which a call or a return can be reached with the upper halves of ymm registers in use (no vzeroupper on the way), or
legacy SSE code runs in that state: on Zen 4 each such instruction waits for the register's old value."""
import re,subprocess,sys
for exe in sys.argv[1:]:
    fn={}; cur=None
    for l in subprocess.run(['objdump','-d','--no-show-raw-insn',exe],capture_output=True,text=True).stdout.split('\n'):
        m=re.match(r'^[0-9a-f]+ <(.*)>:',l)
        if m: cur=fn.setdefault(m.group(1),[]); continue
        m=re.match(r'^\s*([0-9a-f]+):\s+(\S+)\s*(.*)',l)
        if m and cur is not None: cur.append((int(m.group(1),16),m.group(2),m.group(3)))
    nv=0; bad=[]
    for f,I in fn.items():
        if not any('%ymm' in x[2] for x in I): continue
        nv+=1; at={x[0]:i for i,x in enumerate(I)}; seen=set(); st=[(0,0)]; w=[]
        while st:
            i,d=st.pop()
            while i<len(I) and (i,d) not in seen:
                seen.add((i,d)); a,o,r=I[i]
                if o.startswith('vzero'): d=0
                elif '%ymm' in r: d=1
                elif d and (o.startswith('call') or o.startswith('ret')): w.append(o+'@%x'%a)
                elif d and '%xmm' in r and not o.startswith('v'): w.append('sse:'+o+'@%x'%a)
                if o.startswith('j'):
                    t=re.match(r'([0-9a-f]+)',r); t=at.get(int(t.group(1),16)) if t and not r.startswith('*') else None
                    if t is not None: st.append((t,d))
                    if o=='jmp': break
                if o.startswith('ret'): break
                i+=1
        if w: bad.append((f,sorted(set(w))[:5],len(set(w))))
    print(exe.split('/')[-1],'functions with ymm',nv,'not clean',bad)
