# per source function (gcc -O3 -g, inlined frames resolved) cycles; argv: program
import sys,collections; sys.argv=[sys.argv[0]]+sys.argv[1:]
import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import llmrw as L, branchy as B, json
B.L=L
for p in B.load_programs(os.path.join(os.path.dirname(os.path.abspath(__file__)),'examples-3','programs.json'),sys.argv[1:]):
    p.gcc_flags=p.gcc_flags+['-g']
    o=p.obj; p.obj=lambda k,i,o=o: o('gcc3g',i) if k=='gcc3' else o(k,i)
    h=p.harness_obj; p.scratch('gcc3g','x')
    e=p.build_all('gcc3'); assert not e,e
    pg=B.profile_exe(p,'gcc3','gcc3g')
    c=collections.Counter(pg['samples']); ad=sorted(c)
    rc,out,_=L.run(['addr2line','-a','-f','-i','-e',pg['exe']],600,env=L.clean_env(),stdin=''.join('%x\n'%a for a in ad).encode())
    incl,excl,cur,first=collections.Counter(),collections.Counter(),None,0
    ls=out.decode(errors='replace').splitlines(); i=0
    while i<len(ls):
        if ls[i].startswith('0x'): cur=int(ls[i],16); first=1; seen=set(); i+=1; continue
        f=ls[i]; i+=2
        if first: excl[f]+=c[cur]; first=0
        if f not in seen: incl[f]+=c[cur]; seen.add(f)
    k=pg['cnt'][0]/pg['total']/1e6
    print('##',p.name,'total %.0f'%(pg['cnt'][0]/1e6)); 
    for f,n in incl.most_common(26): print('  %-45s incl %6.0f excl %6.0f'%(f,n*k,excl[f]*k))
