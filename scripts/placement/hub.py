# hub.py: a made-up interpreter: 8 handlers on lines of their own, each "jmp hub"; hub: work, guard, indirect jump (29 bytes like ours). The hub's
# place in its 64-byte line varies. Cycles, empty-queue cycles and indirect predictions per dispatch.
import subprocess,sys
def src(off,split):
    o=['.globl main','.p2align 6','main: push %rbx','push %r12','push %r13','mov $100000000,%ebx','xor %r12d,%r12d','lea prog(%rip),%r13','jmp hub']
    for i in range(8): o+=['.p2align 6','h%d: add $%d,%%rdx'%(i,i),'jmp hub']
    o+=['.p2align 6','.skip %d,0xcc'%off,'hub: mov %r12,%rax','inc %r12d','and $15,%eax','movzbl (%r13,%rax),%eax','.byte 0x48,0x83,0xf8,0x52','.byte 0x0f,0x87','.long out-.-4','dec %ebx','.byte 0x0f,0x84','.long out-.-4','lea tab(%rip),%rcx','movslq (%rcx,%rax,4),%rax','add %rcx,%rax','jmp *%rax','hubend:','.p2align 6','out: pop %r13','pop %r12','pop %rbx','xor %eax,%eax','ret','.section .rodata','.p2align 6','tab:']+['.long h%d-tab'%i for i in range(8)]+['prog: .byte 0,3,1,0,5,7,2,0,1,6,3,4,0,2,7,5','.section .note.GNU-stack,"",@progbits']
    return '\n'.join(o)+'\n'
for off in range(0,64,4):
    open('hub.s','w').write(src(off,0)); subprocess.run('gcc -c hub.s -o hub.o && gcc hub.o -o hub',shell=True,check=True)
    sy={l.split()[2]:int(l.split()[0],16) for l in subprocess.run(['nm','hub'],stdout=-1,text=True).stdout.splitlines() if len(l.split())==3}
    L=sy['hubend']-sy['hub']
    r=min([int(x) for x in subprocess.run(['taskset','-c','9','./pmc','76,a9,8e,8b,c3','./hub'],stderr=-1,text=True).stderr.split()] for _ in range(2))
    print('start %2d end %3d %-8s'%(off,off+L,'crosses' if off+L>64 else ''),' '.join('%s %.2f'%(n,x/1e8) for n,x in zip(['cyc','empty','ind','l2btb','misp'],r)),flush=True)
