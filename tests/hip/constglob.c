/* File-scope `const` integers with constant initialisers are used as their values. Everything that
   looks like one and is not (volatile, a pointer, an array, a name in the initialiser, a local of the
   same name, an object changed through a non-const view in another object) must keep working.
   Compared with gcc by tests/hip/regress.sh. */
#include <stdio.h>
#include <stdint.h>
#include <stddef.h>
#define NOINL __attribute__((noinline))
static const uint32_t prime4 = 2654435761U;
static const uint64_t prime8 = 0xCF1BBCDCB7A56463ULL;
static const int neg = -12345;
static const signed char sc = -7;
static const unsigned char uc = 200;
static const short sh = -300;
static const _Bool bt = 1;
static const long big = 1L << 40;
static const unsigned shift = 64 - 23;
static const int expr = (3 + 4) * 5 - (1 << 3) / 2 % 3;
const int external_c = 77;                 /* external linkage, defined here */
static const volatile int vol = 5;         /* not folded: read every time */
static const int from_name = sizeof(long); /* a name in the initialiser: left alone */
static const int arr[3] = {10, 20, 30};
static const char *const str = "text";
static int counter = 3;
static const int *const pc = &neg;
enum color { RED = 2, GREEN = 5 };
static const enum color col = GREEN;
static const size_t hdr = 3;
NOINL static uint32_t hash4(uint32_t u, uint32_t h) { return (u * prime4) >> (32 - h); }
NOINL static uint64_t hash8(uint64_t u, uint32_t h) { return ((u << (64 - 40)) * prime8) >> (64 - h); }
NOINL static long mix(long x) { return x / neg + x % sh + sc * x - uc + (bt ? big : 0) + (x >> (shift & 7)) + expr; }
NOINL static int shadow(int prime4) { int neg = 9; { static const int expr = 1000; return prime4 + neg + expr; } }
NOINL static int addr(void) { const int *p = &neg; const uint32_t *q = &prime4; return *p + (int)(*q & 0xff) + *pc + (int)(p == pc); }
NOINL static int others(int i) { return vol + from_name + arr[i % 3] + str[i & 3] + (counter += external_c) + (int)col + (int)hdr; }
NOINL static int sw(int x) { switch (x) { case 0: return neg; case 1: return sc; default: return x < expr ? uc : sh; } }
NOINL static unsigned divs(unsigned x, long y) { return x / uc + x % (unsigned)expr + (unsigned)(y / neg) + (unsigned)(y % big) + x / hdr; }
NOINL static int cmp(int x) { return (x < neg) + (x == sc) * 2 + (x > sh) * 4 + (-neg > x) * 8 + (~uc & x) + !bt; }
int main(void) {
    int i; unsigned long long t = 0;
    for (i = 0; i < 40; i++) {
        t = t * 31 + hash4((uint32_t)i * 1234567u, 5 + i % 20) + hash8((uint64_t)i * 0x123456789ULL, 7 + i % 40);
        t = t * 31 + (unsigned long long)mix(i * 1000003L - 77) + (unsigned)shadow(i) + (unsigned)addr() + (unsigned)others(i);
        t = t * 31 + (unsigned)sw(i % 40) + divs((unsigned)i * 40503u, i * 99991L - 50) + (unsigned)cmp(i - 20);
    }
    printf("%llu %d %d %u %d\n", t, counter, external_c, prime4, (int)sizeof(prime8));
    return 0;
}
