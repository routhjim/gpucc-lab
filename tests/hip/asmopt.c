/* Functions with asm statements are optimised like others (IR_ASM_KNOWN): every statement reads and writes its operands, its clobbers and, if it is
 * volatile, has operands in memory or a "memory" clobber, all memory. Output as from gcc. GPUCC_FE_OFF=4096 switches it off. */
#include <stdio.h>
#include <string.h>
#include <setjmp.h>
typedef unsigned u32; typedef unsigned long u64; typedef unsigned char u8; typedef unsigned short u16;
static u64 H = 14695981039346656037ul;
static void mix(u64 x) { H = (H ^ x) * 1099511628211ul; H ^= H >> 29; }
static void show(const char *s) { printf("%-12s %016lx\n", s, H); }

static inline u32 swap32(u32 x) { __asm__("bswap %0" : "+r"(x)); return x; }
static inline u64 swap64(u64 x) { __asm__("bswapq %0" : "=r"(x) : "0"(x)); return x; }
static inline u32 rotl(u32 x, int n) { __asm__("roll %%cl,%0" : "=r"(x) : "0"(x), "c"(n) : "cc"); return x; }
static inline u16 rot16(u16 x) { __asm__("rorw $8, %w0" : "=r"(x) : "0"(x) : "cc"); return x; }
static inline int top(u32 x) { int r; __asm__("bsrl %1,%0" : "=r"(r) : "rm"(x) : "cc"); return r; }
static inline u64 mulhi(u64 a, u64 b, u64 *lo) { u64 h, l; __asm__("mulq %3" : "=a"(l), "=d"(h) : "0"(a), "rm"(b) : "cc"); *lo = l; return h; }
static inline u8 iszero(u32 x) { u8 r; __asm__("testl %1,%1\n\tsetz %0" : "=q"(r) : "r"(x) : "cc"); return r; }
static inline int parity(u32 x) { int r; __asm__("testb %b1,%b1" : "=@ccp"(r) : "q"(x)); return r; }

/* many values live around statements with fixed registers */
static u64 pressure(const u32 *p, int n) {
    u64 a = 1, b = 2, c = 3, d = 4, e = 5, f = 6, g = 7, h = 8; int i;
    for (i = 0; i < n; i++) {
        u64 lo; u32 x = swap32(p[i]);
        a += rotl(x, i & 31); b ^= mulhi(a | 1, c + x, &lo); c += lo; d += b * 3; e ^= d >> 7;
        f += e + iszero(x & 15); g ^= f << 3; h += g + top(x | 1); a ^= swap64(h); b += rot16((u16)x) + parity(x);
        __asm__("" : : : "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11");
    }
    return a ^ b ^ c ^ d ^ e ^ f ^ g ^ h;
}
/* memory: globals, objects whose address is known, objects nobody can reach */
int glob, *gp = &glob; static int priv;
static int memory(int n) {
    int loc = 5, other = 7, i, s = 0; int *q = &loc;
    for (i = 0; i < n; i++) {
        glob = i; __asm__ volatile("addl $3, %0" : "+m"(*gp)); s += glob;
        loc = i; __asm__ volatile("incl (%0)" : : "r"(q) : "memory"); s += loc * 2;
        priv = i; __asm__("" : : : "memory"); s ^= priv;
        __asm__("movl %1, %%eax\n\tmovl %%eax, %0" : "=m"(other) : "m"(loc) : "eax"); s += other;
    }
    return s;
}
static int viaptr(int *a, int *b) { int x = *a; __asm__ volatile("movl $9, (%0)" : : "r"(b) : "memory"); return x * 10 + *a; }
struct big { int a[9]; };
static int inmem(struct big *s) { int r; __asm__("movl %1, %0" : "=r"(r) : "m"(s->a[2])); return r; }
static int instruct(int k) { struct big s; int i; for (i = 0; i < 9; i++) s.a[i] = k * i; { int r; __asm__("movl 8(%1), %0" : "=r"(r) : "r"(&s) : "memory"); return r; } }
/* floating point around and inside */
static double fpmix(double *v, int n) {
    double a = 1, b = 0.5, c = 0; int i;
    for (i = 0; i < n; i++) {
        double r = v[i]; u32 k = (u32)i;
        __asm__("sqrtsd %1, %0" : "=x"(r) : "x"(v[i] + 1)); a += r * b; k = swap32(k); b = b * 0.75 + 0.1; c += a * b + (k & 7);
        __asm__ volatile("" : "+x"(c)); __asm__("xorps %%xmm3, %%xmm3" : : : "xmm3", "xmm8"); 
    }
    return a + b + c;
}
/* flags do not live through a statement; a carry chain inside one */
static int cmps(int a, int b) { int r = a < b; __asm__("xorl %%ecx, %%ecx" : : : "ecx", "cc"); if (a < b) r += 2; if (a == b) r += 4; return r; }
static void add128(u64 *r, const u64 *a, const u64 *b) { u64 x = a[0], y = a[1]; __asm__("addq %2,%0\n\tadcq %3,%1" : "+r"(x), "+r"(y) : "r"(b[0]), "r"(b[1]) : "cc"); r[0] = x; r[1] = y; }
/* empty ones: a new value nobody can look through; the operands are computed */
static int calls; static int cnt(void) { return ++calls; }
static int hide(int x) { int y = x; __asm__("" : "+r"(y)); __asm__ volatile("" : : "r"(cnt())); __asm__ volatile("" : : "g"(x) : "memory"); return y == x; }
static u64 reloc(u64 p) { u64 q; __asm__("" : "=r"(q) : "0"(p)); return q + 1; }
static long double ldb(long double x) { __asm__ volatile("" : : "m"(x)); return x + 1; }
/* local labels, loops in the text, a register that is saved by the callee, the stack, a jump out */
static int count(u32 x) { int n = 0; __asm__("1:\ttestl %1,%1\n\tjz 2f\n\tleal -1(%q1),%%eax\n\tandl %%eax,%1\n\tincl %0\n\tjmp 1b\n2:" : "+r"(n), "+r"(x) : : "eax", "cc"); return n; }
static int saved(int a) { int r, s = a * 3, t = a + 9; __asm__("movl %1,%%ebx\n\taddl $1,%%ebx\n\tmovl %%ebx,%0" : "=r"(r) : "r"(a) : "ebx", "r12", "cc"); return r * s + t; }
static u64 stack(u64 a) { u64 r; __asm__ volatile("subq $256,%%rsp\n\tpushq %1\n\tpopq %0\n\taddq $256,%%rsp" : "=r"(r) : "r"(a) : "cc"); return r + a; }
static int jumps(int x) { __asm__ goto("testl %0,%0\n\tjs %l1" : : "r"(x) : "cc" : neg); return x; neg: return -x; }
static long sys(long n, long a, long b, long c) { register long r10 __asm__("r10") = 0; long r; __asm__ volatile("syscall" : "=a"(r) : "a"(n), "D"(a), "S"(b), "d"(c), "r"(r10) : "rcx", "r11", "memory"); return r; }
static u32 table[64]; static void fill(u32 *t, int n, u32 v) { __asm__ volatile("rep; stosl" : "+D"(t), "+c"(n) : "a"(v) : "memory", "cc"); }
static u64 opaque(u64 n) { u64 i, s = 0; for (i = 0; i < n; i++) { __asm__ volatile("" : "+r"(s)); s += i; } return s; }
static int sw(int k, u32 x) { switch (k) { case 0: return swap32(x); case 1: return top(x); case 2: return rotl(x, 5); case 3: return iszero(x); case 4: return rot16(x); case 5: return count(x); default: return 1; } }

int main(void) {
    u32 v[200]; double d[40]; int i; u64 r[2], a[2] = {~0ul, 5}, b[2] = {2, 7}; struct big s;
    for (i = 0; i < 200; i++) v[i] = (u32)i * 2654435761u ^ (u32)i << 7; v[17] = v[40] = 0;
    for (i = 0; i < 40; i++) d[i] = i * 1.25;
    for (i = 0; i < 9; i++) s.a[i] = 100 + i;
    for (i = 0; i < 200; i += 13) mix(pressure(v, i)); show("pressure");
    for (i = 0; i < 20; i++) mix(memory(i)); show("memory");
    { int x = 4, y = 6; mix(viaptr(&x, &x)); mix(viaptr(&y, &x)); mix(inmem(&s)); mix(instruct(11)); } show("pointers");
    for (i = 0; i < 40; i++) { double z = fpmix(d, i); u64 q; memcpy(&q, &z, 8); mix(q); } show("floating");
    for (i = -3; i < 4; i++) mix(cmps(i, 1)); add128(r, a, b); mix(r[0]); mix(r[1]); show("flags");
    for (i = 0; i < 9; i++) { mix(hide(i)); mix(calls); mix(reloc(i)); mix((u64)ldb(i)); } show("empty");
    for (i = 0; i < 200; i++) { mix(count(v[i])); mix(saved(v[i])); mix(stack(v[i])); mix(jumps(v[i])); mix(sw(i % 7, v[i] | 1)); } show("text");
    mix(sys(1, 1, (long)"", 0)); fill(table, 50, 77); for (i = 0; i < 64; i++) mix(table[i]); mix(opaque(100)); show("system");
    return 0;
}
