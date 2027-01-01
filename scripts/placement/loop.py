# loop.py: ordinary loops and the 64-byte line. (a) one piece of 29 bytes that closes on itself, (b) two pieces: the head ends in a conditional jump that is
# always taken, the tail (behind 64 bytes that never run) jumps back. The place of one piece in its line varies, the other stays at the start of one.
import subprocess
def body(k): return ['lea 1(%%r%d),%%r%d' % (8 + i % 4, 8 + i % 4) for i in range(k)]   # 4 bytes each, four independent chains
def build(lines):
    o = ['.globl main', '.p2align 6', 'main: mov $200000000,%ecx', 'jmp head'] + lines + ['out: xor %eax,%eax', 'ret', '.section .note.GNU-stack,"",@progbits']
    open('loop.s', 'w').write('\n'.join(o) + '\n'); subprocess.run('gcc -c loop.s -o loop.o 2>/dev/null && gcc loop.o -o loop', shell=True, check=True)
    return min([int(x) for x in subprocess.run(['taskset', '-c', '9', './pmc', '76,a9,c3', './loop'], stderr=-1, text=True).stderr.split()] for _ in range(2))
skip = lambda n: ['.p2align 6'] + (['.skip %d,0xcc' % n] if n else [])
for n in (5, 9):
    for off in (0, 16, 32, 40, 48, 56):
        r = build(skip(off) + ['head:'] + body(n) + ['dec %ecx', '.byte 0x0f,0x85', '.long head-.-4'])
        e = off + 4 * n + 8; print('(a) %2d bytes at %2d %-7s cyc %.2f empty %.2f misp %.2f' % (4 * n + 8, off, 'crosses' if e > 64 else '', *[x / 2e8 for x in r]), flush=True)
for which in ('head', 'tail'):
    for off in (0, 24, 36, 48):
        h, t = (off, 0) if which == 'head' else (0, off)
        r = build(skip(h) + ['head:'] + body(5) + ['test %ecx,%ecx', '.byte 0x0f,0x85', '.long tail-.-4', 'ud2'] + ['.p2align 6', '.skip 64,0xcc'] + skip(t) + ['tail:'] + body(5) + ['dec %ecx', '.byte 0x0f,0x85', '.long head-.-4'])
        print('(b) %s 28 bytes at %2d %-7s cyc %.2f empty %.2f misp %.2f' % (which, off, 'crosses' if off + 28 > 64 else '', *[x / 2e8 for x in r]), flush=True)
