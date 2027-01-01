# cmp.py <ENV=VAL of the old build> <program...>: cycles with and without a switch, and gcc -O3
import sys,os
import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import llmrw as L, branchy as B; B.L=L
off=sys.argv[1].split(',')
for p in B.load_programs(os.environ.get('PROGS') or os.path.join(os.path.dirname(os.path.abspath(__file__)),'examples-3','programs.json'),sys.argv[2:]):
    o=p.obj; links={}
    for lab in ('new','old'):
        for e in off:
            k,v=e.split('=')
            if lab=='old': os.environ[k]=v
            else: os.environ.pop(k,None)
        p.obj=lambda k,i,lab=lab: o('cmp_'+lab,i) if k=='gpucc' else o(k,i)
        e=p.build_all('gpucc'); assert not e,e
        links[lab]=B.pad_links(p,'gpucc',p.scratch('cmp.'+lab))
    for e in off: os.environ.pop(e.split('=')[0],None)
    p.obj=o; e=p.build_all('gcc3'); assert not e,e
    links['old3']=B.pad_links(p,'gcc3',p.scratch('cmp.gcc3'))
    links={'old':links['old'],'new':links['new'],'old3':links['old3']}
    binp=next(x for x in p.inputs if x.get('bench')); same=[]
    for inp in p.inputs:
        r=[p.run_input(links[l][0],inp,'c'+l)[:2] for l in ('new','old3')]; same.append(r[0]==r[1])
    links['new3']=links['old3']; del links['new3']
    m=B.measure(p,links,runs=int(os.environ.get('ROUNDS','2')))
    print('%-15s same %s  old %.0f new %.0f (%+.1f%%, instr %+.1f%%) gcc %.0f: %.2fx -> %.2fx'%(p.name,same,m['old']['cycles']/1e6,m['new']['cycles']/1e6,100*(m['new']['cycles']/m['old']['cycles']-1),100*(m['new']['instr']/m['old']['instr']-1),m['old3']['cycles']/1e6,m['old']['cycles']/m['old3']['cycles'],m['new']['cycles']/m['old3']['cycles']),flush=True)
