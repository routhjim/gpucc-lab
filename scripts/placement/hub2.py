# hub2.py: as hub.py, but every handler has its own copy of the dispatch; its place in the line varies
import subprocess,sys
def disp(k): return ['mov %r12,%rax','inc %r12d','and $15,%eax','movzbl (%r13,%rax),%eax','.byte 0x48,0x83,0xf8,0x52','.byte 0x0f,0x87','.long out-.-4','dec %ebx','.byte 0x0f,0x84','.long out-.-4','lea tab(%rip),%rcx','movslq (%rcx,%rax,4),%rax','add %rcx,%rax','jmp *%rax']
for off in [0,4,8,16,32,48]:
    o=['.globl main','.p2align 6','main: push %rbx','push %r12','push %r13','mov $100000000,%ebx','xor %r12d,%r12d','lea prog(%rip),%r13','jmp h0']
    for i in range(8): o+=['.p2align 6','.skip %d,0xcc'%off,'h%d: add $%d,%%rdx'%(i,i)]+disp(i)
    o+=['out: pop %r13','pop %r12','pop %rbx','xor %eax,%eax','ret','.section .rodata','.p2align 6','tab:']+['.long h%d-tab'%i for i in range(8)]+['prog: .byte 0,3,1,0,5,7,2,0,1,6,3,4,0,2,7,5','.section .note.GNU-stack,"",@progbits']
    open('rep.s','w').write('\n'.join(o)+'\n'); subprocess.run('gcc -c rep.s -o rep.o 2>/dev/null && gcc rep.o -o rep',shell=True,check=True)
    r=min([int(x) for x in subprocess.run(['taskset','-c','9','./pmc','76,a9,8e,c3',"./rep"],stderr=-1,text=True).stderr.split()] for _ in range(2)); print('copied, start %2d: cyc %.2f empty %.2f ind %.2f misp %.2f'%(off,*[x/1e8 for x in r]))
