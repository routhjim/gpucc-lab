import sys, subprocess, bisect, collections
exe, sf = sys.argv[1], sys.argv[2]; top = int(sys.argv[3]) if len(sys.argv)>3 else 20
syms=[]
for l in subprocess.check_output(['nm','-n','--defined-only',exe],text=True).splitlines():
    p=l.split()
    if len(p)==3 and p[1] in 'tT': syms.append((int(p[0],16),p[2]))
addrs=[a for a,_ in syms]; c=collections.Counter(); n=0
for l in open(sf):
    a=int(l,16); i=bisect.bisect_right(addrs,a)-1; c[syms[i][1] if i>=0 else '?']+=1; n+=1
print(f"{n} samples")
for k,v in c.most_common(top): print(f"{100*v/n:6.2f}%  {k}")
