#!/usr/bin/env python3
"""tsvc_loops.py [rounds]: cycles and instructions of every loop of LLVM's TSVC, gcc -O3 and gpucc, with the vectoriser's reason; worst first.
Run it in a built worktree (needs benchmarks/llvm-test-suite). TOP=<lines>. Each loop is weighted as its own program runs it. Scratch: .t/v"""
import os,re,subprocess,sys,json
W=os.getcwd(); T=W+'/benchmarks/llvm-test-suite/MultiSource/Benchmarks/TSVC'; D=W+'/.t/v'; os.makedirs(D,exist_ok=True); N=512
CLK=r'''#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <string.h>
#include <stdio.h>
static int fd[2]={-1,-1}; static FILE*f;
static int op(unsigned long c){struct perf_event_attr a;memset(&a,0,sizeof a);a.size=sizeof a;a.type=0;a.config=c;a.exclude_kernel=1;a.exclude_hv=1;return syscall(SYS_perf_event_open,&a,0,-1,-1,0);}
long clock(void){long v[2]={0,0};if(!f){f=fopen("clk.out","w");fd[0]=op(0);fd[1]=op(1);}
 read(fd[0],v,8);read(fd[1],v+1,8);fprintf(f,"%ld %ld\n",v[0],v[1]);fflush(f);
 read(fd[0],v,8);read(fd[1],v+1,8);return 0;}
'''
R=int(sys.argv[1]) if len(sys.argv)>1 else 3
sh=lambda c,**k: subprocess.run(c,shell=True,capture_output=True,text=True,**k)
src=open(T+'/tsc.inc').read().split('\n')
open(D+'/clk.c','w').write(CLK)
# program of each function
prog={};cur=None;fn={}
names=dict(LINEAR_DEPENDENCE='LinearDependence',INDUCTION_VARIABLE='InductionVariable',GLOBAL_DATA_FLOW='GlobalDataFlow',CONTROL_FLOW='ControlFlow',SYMBOLICS='Symbolics',STATEMENT_REORDERING='StatementReordering',LOOP_RESTRUCTURING='LoopRestructuring',NODE_SPLITTING='NodeSplitting',EXPANSION='Expansion',CROSSING_THRESHOLDS='CrossingThresholds',REDUCTIONS='Reductions',RECURRENCES='Recurrences',SEARCHING='Searching',PACKING='Packing',LOOP_REROLLING='LoopRerolling',EQUIVALENCING='Equivalencing',INDIRECT_ADDRESSING='IndirectAddressing',CONTROL_LOOPS='ControlLoops')
m0=[i for i,l in enumerate(src) if l.startswith('int main')][0]; order=[]
for l in src[m0:]:
    m=re.match(r'#if TESTS & (\w+)',l)
    if m: cur=names[m[1]]
    m=re.match(r'\s*(\w+)\s*\(.*\)\s*;',l)
    if m and cur: prog[m[1]]=cur; order.append(m[1])
    if l.startswith('#endif'): cur=None
ln={};st=None
for i,l in enumerate(src[:m0],1):
    m=re.match(r'int (\w+)\s*\(',l)
    if m: st=m[1]
    ln[i]=st
cl={}
for i,l in enumerate(src[:m0],1):
    if ln[i] and '#' not in l: cl[ln[i]]=cl.get(ln[i],0)+l.count('clock()')
order2=order
res={}
for t,ty,dg in(('flt','float',5),('dbl','double',14)):
    open(f'{D}/{t}.c','w').write(f'#define TYPE {ty}\n#define ALIGNMENT 16\n#define USE_CLOCK 1\n#include "{T}/tsc.inc"\n'.replace('#define USE_CLOCK 1\n','#define USE_CLOCK 1\n'))
    open(f'{D}/d{t}.c','w').write(f'#define TYPE {ty}\n#include "{T}/dummy.inc"\n')
    b=sh(f'cd {D} && gcc -O3 -w -std=gnu17 -fcommon -fpermissive -I{T} {t}.c d{t}.c clk.c -o g_{t} -lm; for f in {t} d{t}; do {W}/build-hip/gpucc -w -O3 -fpermissive -fvectorize-report -I{T} -c $f.c -o n$f.o >rep_$f 2>&1; done; gcc n{t}.o nd{t}.o clk.c -o n_{t} -lm')
    if b.stderr: print(b.stderr[:800])
    for k in 'gn':
        best=None
        for _ in range(R):
            p=sh(f'mkdir -p r_{k}{t}; cd r_{k}{t}; taskset -c 6 timeout 60 ../{k}_{t} {N} {dg} > out; cat clk.out',cwd=D)
            v=[tuple(map(int,x.split())) for x in p.stdout.split('\n') if x]
            d=[];q=0
            for f in order: q+=cl[f]; d.append((v[q-1][0]-v[q-2][0],v[q-1][1]-v[q-2][1]))
            assert q==len(v),(q,len(v))
            best=d if best is None else [min(a,c) for a,c in zip(best,d)]
        res[k,t]=best
    o=sh(f"cmp r_g{t}/out r_n{t}/out",cwd=D); print(t,'same output' if o.returncode==0 else 'DIFF '+o.stdout[:200],len(res['g',t]),len(order))
    nm=[l.split()[0] for l in open(f'{D}/r_g{t}/out') if re.match(r'[SV]\w+\s',l)]; print(len(nm),[a for a in nm if a.lower() not in prog],[a for a in order if a not in [x.lower() for x in nm]])
rep={}
for t in('flt','dbl'):
    for l in open(f'{D}/rep_{t}'):
        m=re.search(r'input 0: (\w+): (.*)',l)
        if m and ('nl' not in m[2] or 'vector x' in m[2]): rep.setdefault((t,m[1]),[]).append((0,m[2].replace('not vectorised','NO')[:150]))
run={}
for p in set(prog.values()): run[p]=int(re.search(r'RUN_OPTIONS (\d+)',open(f'{T}/{p}-dbl/CMakeLists.txt').read())[1])
rows=[]
for t in('flt','dbl'):
    for i,f in enumerate(order2):
        g=res['g',t][i];n=res['n',t][i];w=run[prog[f]]/N/1e6
        rows.append(dict(t=t,f=f,prog=prog[f],g=g[0]*w,n=n[0]*w,gi=g[1]*w,ni=n[1]*w,rep=rep.get((t,f),[])))
json.dump(rows,open(D+'/rows.json','w'))
rows.sort(key=lambda r:r['g']-r['n'])
tot=sum(r['n']-r['g'] for r in rows); print('total gcc %.0f gpucc %.0f'%(sum(r['g'] for r in rows),sum(r['n'] for r in rows)))
for r in rows[:int(os.environ.get('TOP','70'))]:
    print('%-4s %-7s %-14s %6.0f %6.0f %5.2f  i %5.2f | %s'%(r['t'],r['f'],r['prog'][:14],r['g'],r['n'],r['n']/r['g'],r['ni']/max(r['gi'],1e-9),' ; '.join('%d %s'%(a,b[:75]) for a,b in r['rep'] if 'outer' not in b)[:150]))

import collections
pp=collections.defaultdict(lambda:[0,0])
for r in rows: pp[r['prog'],r['t']][0]+=r['g'];pp[r['prog'],r['t']][1]+=r['n']
v=[b/a for a,b in pp.values()]; print('mean ratio of programs, loops only: %.3f'%(sum(v)/len(v)))
