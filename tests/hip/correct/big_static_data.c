/* More initialized data than the default per-file arena (640 KB): a sparse table of 8192 x 96
   bytes followed by other initialized objects, a pointer table with many relocations, and a large
   incomplete array. Objects must not overlap. */
#include <stdio.h>
#include <string.h>
#define N 8192
struct rec { long seq; const char *name; int vals[16]; char pad[16]; };
static struct rec table[N] = { [0] = { .seq = 11, .name = "first", .vals = { 1, 2, 3 } },
                               [N - 1] = { .seq = 22, .name = "last", .vals = { [15] = 77 } } };
static int after_table = 0x12345678;
static const char *after_str = "after";
static long counters[4] = { 5, 6, 7, 8 };
#define P4(x) &counters[(x) & 3], &counters[(x + 1) & 3], &counters[(x + 2) & 3], &counters[(x + 3) & 3]
#define P16(x) P4(x), P4(x + 1), P4(x + 2), P4(x + 3)
#define P64(x) P16(x), P16(x + 1), P16(x + 2), P16(x + 3)
#define P256(x) P64(x), P64(x + 1), P64(x + 2), P64(x + 3)
#define P1024(x) P256(x), P256(x + 1), P256(x + 2), P256(x + 3)
#define P4096(x) P1024(x), P1024(x + 1), P1024(x + 2), P1024(x + 3)
static long *ptrs[] = { P4096(0), P4096(1) };   /* 8192 relocations: more than the default table */
static unsigned char blob[300000] = { 1, 2, 3, [299999] = 9 };
static int tail = 99;
int main(void) {
    long s = 0; unsigned long nz = 0;
    for (int i = 0; i < N; i++) { s += table[i].seq; for (int k = 0; k < 16; k++) nz += table[i].vals[k]; }
    printf("%ld %lu %s %s %d %d\n", s, nz, table[0].name, table[N - 1].name, table[0].vals[2], table[N - 1].vals[15]);
    printf("%x %s %ld %ld %ld %ld\n", after_table, after_str, counters[0], counters[1], counters[2], counters[3]);
    long ps = 0; for (unsigned i = 0; i < sizeof ptrs / sizeof ptrs[0]; i++) ps += *ptrs[i] * (long)(i % 7 + 1);
    printf("%zu %ld\n", sizeof ptrs / sizeof ptrs[0], ps);
    unsigned bs = 0; for (unsigned i = 0; i < sizeof blob; i++) bs += blob[i];
    printf("%u %d\n", bs, tail);
    table[5].seq = 1; after_table++; blob[1000] = 4; ptrs[3] = &counters[0];
    printf("%ld %x %d %s %ld\n", table[5].seq, after_table, tail, after_str, *ptrs[3]);
    return 0;
}
