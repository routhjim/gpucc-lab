// Callee-saved registers, saved only where they are needed (VR_LAZY, src/gpu_ir_vreg.cuh). Every function is called with known values in rbx and r12 to r15, which must be
// there again when it returns, whichever way it took; results are compared with gcc's. Early exits, switch cases with and without calls, loops, calls in rare arms,
// several returns, recursion, setjmp and longjmp out of the part that uses the registers.
// Two halves: -DHALF=1 are the functions (gpucc), -DHALF=2 what calls them and looks at the registers, in assembly (always gcc). Without HALF: both.
#ifndef HALF
#define HALF 3
#endif
#include <setjmp.h>
#include <stdio.h>
#define NI __attribute__((noinline))
typedef long (*fn)(long, long, long, long *);
#if HALF & 1
long G = 7; static jmp_buf jb;
NI static long ext(long a) { G = G * 31 + a; return G >> 3 & 0xffff; }
NI static long ext2(long a, long b, long c) { G ^= a * 5 + b * 7 - c; return G & 0xfffff; }
NI static long early(long a, long b, long c, long *p) { if (a < 3) return b + c; long s = 0; for (long i = 0; i < a; i++) s += ext(i + b) * c + p[i & 7]; return s; }
NI static long cases(long a, long b, long c, long *p) {
  switch (a & 15) {
    case 0: return b; case 1: return b * c; case 2: p[1] += c; break;
    case 3: { long x = ext(b), y = ext(c), z = ext(x + y); return x * y + z * b - c; }
    case 4: for (int i = 0; i < 6; i++) p[i] += b ^ i; break;
    case 5: { long u = p[0], v = p[1], w = p[2], q = p[3]; u += ext2(v, w, q); v += ext2(u, w, q); return u * 3 + v * 5 + w * 7 + q * 11 + b; }
    case 6: if (b > c) return ext(b); /* fall */ case 7: return c - ext2(a, b, c); case 9: return p[a >> 4 & 7]; case 12: ext(1); ext(2); break; default: return -a;
  }
  return p[0] + p[1];
}
NI static long rare(long a, long b, long c, long *p) { long s = a, t = b, u = c; for (int i = 0; i < 20; i++) { s += p[i & 7] ^ t; t = t * 3 + u; if ((s & 1023) == 77) u += ext2(s, t, i); } if (s & 1) return s; u += ext(t); return s + t + u + ext(u); }
NI static long outs(long a, long b, long c, long *p) { if (!a) return 1; long k = p[a & 7]; if (k < b) return k; long r = ext(k); if (r & 1) return r + a; long q = ext2(r, k, c); if (q & 2) return q - r; for (long i = 0; i < (q & 7); i++) { r += ext(i) * k; if (r > 900000) return r + q; } return a + b + c + k + r + q; }
NI static long rec(long a, long b, long c, long *p) { if (a <= 0) return b; if (a & 1) return rec(a - 1, b + c, c, p) + 1; long x = rec(a >> 1, b, c + 1, p), y = ext(x + a); return x + y + rec(a - 2, y & 15, c, p) + p[a & 7]; }
NI static long thrower(long a) { if (a % 3 == 0) longjmp(jb, (int)(a & 7) + 1); return ext(a); }
NI static long jumps(long a, long b, long c, long *p) { volatile long n = 0; if (a < 2) return c; int r = setjmp(jb); if (r) { n += r; if (n > 20) return n + b; } long x = ext(b + n), y = ext2(x, c, a), z = p[2]; for (long i = n; i < 9; i++) z += thrower(i + a) + x * y; return z + x + y + n; }
NI static long leafy(long a, long b, long c, long *p) { long t[8]; for (int i = 0; i < 8; i++) t[i] = p[i] * a + b; if (c & 1) return t[a & 7]; long s = 0; for (int i = 0; i < 8; i++) for (int j = 0; j < 8; j++) s += t[i] * p[j] ^ (a * i + b * j + c * (i ^ j)); return s; }
const fn lazy_f[] = {early, cases, rare, outs, rec, jumps, leafy};
#endif
#if HALF & 2
extern long G; extern const fn lazy_f[]; static int bad;
NI static long check(fn f, long a, long b, long c, long *p) {
  long r; register long e __asm__("r8");
  __asm__ volatile("lea -128(%%rsp),%%rsp; push %%rbx; push %%r12; push %%r13; push %%r14; push %%r15; push %%rbp; mov %%rsp,%%rbp; and $-16,%%rsp\n"
                   "movabs $0x1111111111111111,%%rbx; movabs $0x2222222222222222,%%r12; movabs $0x3333333333333333,%%r13; movabs $0x4444444444444444,%%r14; movabs $0x5555555555555555,%%r15\n"
                   "call *%%rax; mov %%rbp,%%rsp; mov %%rbx,%%rdi; mov %%r12,%%rsi; mov %%r13,%%rdx; mov %%r14,%%rcx; mov %%r15,%%r8\n"
                   "pop %%rbp; pop %%r15; pop %%r14; pop %%r13; pop %%r12; pop %%rbx; lea 128(%%rsp),%%rsp"
                   : "=a"(r), "+D"(a), "+S"(b), "+d"(c), "+c"(p), "=r"(e) : "0"(f) : "r9", "r10", "r11", "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15");
  if (a != 0x1111111111111111 || b != 0x2222222222222222 || c != 0x3333333333333333 || (long)p != 0x4444444444444444 || e != 0x5555555555555555) bad++;
  return r;
}
int main(void) {
  long p[8] = {3, 14, 15, 92, 65, 35, 89, 79}, h = 1;
  for (int k = 0; k < 7; k++) { for (long a = -1; a < 24; a++) for (long b = 0; b < 5; b++) { long q[8]; for (int i = 0; i < 8; i++) q[i] = p[i]; h = h * 1000003 + check(lazy_f[k], a, b * 9 - 4, a ^ b * 3, q); for (int i = 0; i < 8; i++) h = h * 31 + q[i]; } printf("%d %lx %lx registers lost %d\n", k, h, G, bad); }
  return 0;
}
#endif
