// Kernel mode: what -mcmodel=kernel -mno-sse switch off (the cf_* list in src/common.cuh), one
// candidate for each rule. The program must print what gcc's prints (tests/hip/regress.sh, kernel
// group); the gate then looks at the object: no jump through a register, no XMM register, no
// instruction-set extension, nothing below the stack pointer, no padding beyond 16-byte functions,
// the static helper and memcpy still called.
#include <stdio.h>
#include <string.h>

#define NOINL __attribute__((noinline))

static int helper_mix(int a, int b) { return a * 31 + (b ^ 5); }           // hosted builds inline this

NOINL static int dense_switch(int x) {                                       // hosted builds: a jump table
    switch (x) {
        case 0: return 11; case 1: return 7; case 2: return 5; case 3: return 3; case 4: return 2;
        case 5: return 13; case 6: return 17; case 7: return 19; case 8: return 23; default: return -1;
    }
}

NOINL static int dispatch(const unsigned char *p, int n) {                   // hosted builds: a jump table per `goto *`
    static void *const t[4] = { &&a, &&b, &&c, &&d };
    int i = 0, r = 0;
    goto *t[p[i] & 3];
a:  r += 1;  if (++i < n) goto *t[p[i] & 3]; return r;
b:  r += 10; if (++i < n) goto *t[p[i] & 3]; return r;
c:  r ^= 5;  if (++i < n) goto *t[p[i] & 3]; return r;
d:  r *= 3;  if (++i < n) goto *t[p[i] & 3]; return r;
}

NOINL static unsigned bits(unsigned x, unsigned long y, unsigned s) {       // popcnt, tzcnt, lzcnt, shlx, rorx, andn
    unsigned r = __builtin_popcount(x) + __builtin_popcountll(y);
    r += __builtin_ctz(x | 1) + __builtin_clz(x | 1);
    r += (x << (s & 31)) + (x >> (s & 31));
    r += (x << 7) | (x >> 25);
    r += ~x & (unsigned)y;
    return r;
}

NOINL static unsigned be32(const unsigned char *p) { unsigned v; memcpy(&v, p, 4); return __builtin_bswap32(v); }   // movbe, memcpy as moves

NOINL static int leaf_array(int n) {                                         // hosted builds: locals in the red zone
    int a[8];
    for (int i = 0; i < 8; i++) a[i] = n * i + 1;
    return a[n & 7] + a[3];
}

NOINL static long loop_sum(const int *v, int n) {                            // hosted builds: an aligned loop head
    long s = 0;
    for (int i = 0; i < n; i++) s += v[i] * 3;
    return s;
}

int main(void) {
    static const unsigned char prog[] = { 0, 1, 2, 3, 1, 0, 3, 2, 2, 1 };
    int v[16], r = 0;
    for (int i = 0; i < 16; i++) v[i] = helper_mix(i, 16 - i);
    for (int i = -1; i < 10; i++) r = r * 3 + dense_switch(i);
    printf("%d %d %u %u %d %ld\n", r, dispatch(prog, 10), bits(0xF00F1234u, 0x123456789ABCDEFul, 5), be32(prog + 2),
           leaf_array(5), loop_sum(v, 16));
    return 0;
}
