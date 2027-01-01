# cnt.py [-n reps] [-s script] <bins>: core counters per binary, minimum-cycles run of each group, all in millions. Groups of <= 5 events.
import subprocess,sys,os
a=sys.argv[1:]; n=3; arg=['fib.lua']
while a and a[0][0]=='-':
    if a[0]=='-n': n=int(a[1])
    if a[0]=='-s': arg=a[1].split()
    a=a[2:]
E=[('cyc','76'),('qe','a9'),('ins','c0'),('misp','c3'),('tkn','c4')],[('cyc2','76'),('l2btb','8b'),('dynind','8e'),('dered','91'),('indmis','ca')],[('cyc3','76'),('dec','1aa'),('opc','2aa'),('resync','96'),('ocmiss','20000048f')],[('cyc4','76'),('feslot','1000001a0'),('felat','1060001a0'),('beslot','100001ea0'),('icmiss','10000188e')]
def run(b,g):
    r=subprocess.run(['taskset','-c','9','./pmc',','.join(e for _,e in g),b]+arg,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True,stdin=open(os.environ['IN']) if 'IN' in os.environ else None).stderr.strip().split('\n')[-1]
    return [float(x.rstrip('*'))/1e6 for x in r.split()],'*' in r
print('%-22s'%'bin',' '.join('%7s'%e for g in E for e,_ in g))
res={b:[None]*len(E) for b in a}
for i in range(n):
    for b in a:
        for k,g in enumerate(E):
            v,m=run(b,g)
            if m: v[0]=-v[0]
            if res[b][k] is None or abs(v[0])<abs(res[b][k][0]): res[b][k]=v
for b in a: print('%-22s'%b[-22:],' '.join('%7.1f'%x if abs(x)>=10 else '%7.3f'%x for g in res[b] for x in g))
