#!/usr/bin/env python3
"""Random loop bodies with if / else, ?:, temporaries, reductions over every element type, as one C program.
Usage: fuzz_ifelse.py SEED > prog.c   (prints one checksum per function and trip count; compare with gcc -O1 -fwrapv
-ffp-contract=off). run.sh runs one seed; run others by hand after a change to src/gpu_vec_rewrite.hpp."""
import random, sys
R=random.Random(int(sys.argv[1])); K=250
TY={'int':'i','unsigned':'u','short':'s','unsigned short':'us','unsigned char':'uc','long':'l','float':'f','double':'d'}
def gen(n):
    fam=R.choice(['i','i','n','n','l','f','d'])
    ts={'i':['int','unsigned'],'n':['short','unsigned short','unsigned char','int','unsigned'],'l':['long'],'f':['float'],'d':['double']}[fam]
    if fam=='l': ts=['long','int','unsigned']
    arr=[(nm,R.choice(ts)) for nm in 'abxy']; acc=R.choice(['int','unsigned','long']) if fam in 'inl' else None
    fp=fam in 'fd'; cnt=[0]
    def e(d,vs):
        r=R.random()
        if d==0 or r<.4:
            r=R.random()
            if vs and r<.25: return R.choice(vs)
            if r<.8: return R.choice('abxy')+'[i]'
            return str(R.randint(1,9)) if r<.9 else 'k' if r<.95 else 'i' if not fp else '(i + 0.5f)'
        if r<.5 and not fp: return '(%s %s %d)'%(e(d-1,vs),R.choice(['<<']+([ '>>'] if fam!='l' else [])),R.randint(1,5))
        if r<.58: return '(-%s)'%e(d-1,vs)
        if r<.66: return '(%s ? %s : %s)'%(c(1,vs),e(d-1,vs),e(d-1,vs))
        return '(%s %s %s)'%(e(d-1,vs),R.choice(['+','-']+(['*'] if fam!='l' else [])+(['/'] if fp else ['&','|','^'])),e(d-1,vs))
    def c(d,vs):
        if d and R.random()<.25: return '(%s %s %s)'%(c(0,vs),R.choice(['&&','||']),c(0,vs))
        if R.random()<.15: return R.choice(['(%s & 3)','!(%s)','(%s)'] if not fp else ['!(%s)','(%s)'])%e(1,vs)
        return '%s %s %s'%(e(1,vs),R.choice(['<','>','<=','>=','==','!=']),e(1,vs))
    def body(d,vs,k):
        o=[];vs=list(vs)
        for _ in range(k):
            r=R.random()
            if r<.35 and d: 
                s='if (%s) { %s }'%(c(1,vs),body(d-1,vs,R.randint(1,3)))
                if R.random()<.75: s+=' else { %s }'%body(d-1,vs,R.randint(1,3))
                o.append(s)
            elif r<.45: 
                v='t%d'%cnt[0];cnt[0]+=1;o.append('%s %s = %s;'%('double' if fam=='d' else 'float' if fam=='f' else R.choice(['int','unsigned']) if fam!='l' else 'long',v,e(2,vs)));vs.append(v)
            elif r<.53 and vs: o.append('%s %s %s;'%(R.choice(vs),R.choice(['=','+=','-=']),e(2,vs)))
            elif r<.68 and acc: o.append(R.choice(['s += %s;'%e(1,vs),'s -= %s;'%e(1,vs),'c++;','c--;','p ^= %s;'%e(1,vs)]))
            else: o.append('%s[i] %s %s;'%(R.choice('xy'),R.choice(['=','=','+=','-=']),e(2,vs)))
        return ' '.join(o)
    b='x[i] = %s; y[i] = %s; '%(e(1,[]),e(1,[])) if R.random()<.6 else ''
    b='%s w = a[i] + b[i]; '%('double' if fp else 'int' if fam!='l' else 'long')+b
    b+=body(2,['w'],R.randint(1,4))
    a=', '.join('%s* %s'%(t,nm) for nm,t in arr); at=acc or 'int'
    print('NI long f%d(%s, int n, %s k) { %s s = 3; int c = 0; unsigned p = 0; for (int i = 0; i < n; i++) { %s } return (long)s * 7 + c * 5 + (long)p; }'%(n,a,{'f':'float','d':'double'}.get(fam,'int'),at,b))
    return arr
print('#include <stdio.h>\n#include <string.h>\n#define NI __attribute__((noinline))\n#pragma GCC optimize("wrapv","no-tree-vectorize")')
fs=[gen(i) for i in range(K)]
print('static unsigned rs=9; static unsigned rnd(void){rs=rs*1664525u+1013904223u;return rs>>9;}')
print('static double m[4][80];')
print('int main(void){ for(int n=0;n<=61;n+=n<18?3:43){')
for i,arr in enumerate(fs):
    print('{ '+' '.join('%s* %s=(%s*)m[%d];'%(t,nm,t,j) for j,(nm,t) in enumerate(arr))+' for(int i=0;i<70;i++){%s}'%' '.join('%s[i]=(%s)((int)(rnd()%%41)-20);'%(nm,t) for nm,t in arr))
    print(' long r=f%d(a,b,x,y,n,7); unsigned long h=r; '%i+' '.join('for(int i=0;i<70;i++){ %s v=%s[i]; if(v!=v) v=1; unsigned long q=0; memcpy(&q,&v,sizeof v); h=h*1099511628211ul^q;}'%(t,nm) for nm,t in arr)+' printf("%d %%d %%lx\\n",n,h);}'%i)
print('} return 0; }')
