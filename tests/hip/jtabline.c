/* The code in front of jump tables kept inside a 64-byte line (GPUCC_JTAB_LINE, docs/placement.md): interpreters whose dispatch
   stands behind the cases, falls in from a call, sits inside another switch, has unlikely arms laid out elsewhere, or opens the
   function. Several copies that differ in the code in front, so that the dispatch falls on many places of its line. */
#include <stdio.h>
#include <string.h>
#define UNLIKELY(x) __builtin_expect(!!(x), 0)
static unsigned long trace_n;
__attribute__((noinline)) static int trace(int op) { trace_n += (unsigned)op; return trace_n % 7 != 0; }

#define VM(NAME, PRE, HOOK, COLD)                                                                     \
__attribute__((noinline)) static long NAME(const unsigned char *pc, long a, long b) {                 \
  long r = 0, n = 0; int hook = (int)(a & 1); PRE                                                     \
  for (;;) {                                                                                          \
    int op;                                                                                           \
    if (HOOK && hook) { hook = trace(*pc); n += 3; }                                                  \
    op = *pc++; n++;                                                                                  \
    if (COLD && UNLIKELY(op > 200)) { r ^= 0x55 + trace(op); a += r; continue; }                       \
    switch (op & 15) {                                                                                \
      case 0: return r * 31 + n + a - b;                                                              \
      case 1: r += a; break;                                                                          \
      case 2: r -= b; if (r < 0) r = -r; break;                                                       \
      case 3: a = r ^ (long)*pc++; break;                                                             \
      case 4: b = (r >> 3) + op; break;                                                               \
      case 5: if (n < 4000) { pc -= *pc; continue; } pc++; break;                                     \
      case 6: r = r * 5 + 1; r &= 0xffffff; break;                                                    \
      case 7: switch (a & 7) { case 0: r++; break; case 1: r += 2; break; case 2: r ^= 9; break;      \
                case 3: r += b; break; case 4: r -= 4; break; case 5: a++; break; default: b++; }     \
              break;                                                                                  \
      case 8: hook = HOOK; break;                                                                     \
      case 9: r += trace(op); break;                                                                  \
      default: r ^= op; break;                                                                        \
    }                                                                                                 \
  }                                                                                                   \
}
VM(vm0, , 0, 0)
VM(vm1, r = a * 3;, 0, 0)
VM(vm2, r = a * 3 + b; b ^= 0x1234567;, 0, 0)
VM(vm3, , 1, 0)
VM(vm4, r = b - 77;, 1, 0)
VM(vm5, r = (a << 4) ^ b; a += 0x123456;, 1, 0)
VM(vm6, , 0, 1)
VM(vm7, r = a + 1;, 1, 1)
VM(vm8, r = (a | 0x7654321) + b;, 1, 1)
VM(vm9, r = a / 7 + b % 11;, 0, 1)

__attribute__((noinline)) static int first(int x, int y) {
  switch (x) { case 0: return y + 1; case 1: return y * 3; case 2: return y - 9; case 3: return y ^ 77;
               case 4: return trace(y); case 5: return -y; case 6: return y >> 2; default: return 0; }
}
int main(void) {
  static const unsigned char code[] = { 1, 2, 3, 99, 4, 6, 7, 210, 8, 1, 9, 7, 250, 11, 2, 7, 3, 5, 6, 7, 12, 5, 20, 1, 7, 0, 0 };
  long (*const vm[])(const unsigned char *, long, long) = { vm0, vm1, vm2, vm3, vm4, vm5, vm6, vm7, vm8, vm9 };
  unsigned char buf[sizeof code];
  for (unsigned v = 0; v < sizeof vm / sizeof *vm; v++)
    for (long k = 0; k < 9; k++) {
      memcpy(buf, code, sizeof code); buf[k * 2] = (unsigned char)(buf[k * 2] + 16 * k);
      printf("%u %ld %ld\n", v, k, vm[v](buf, k * 13 + 1, 5 - k));
    }
  for (int i = -1; i < 9; i++) printf("%d ", first(i, i * 100 + 3));
  printf("%lu\n", trace_n);
  return 0;
}
