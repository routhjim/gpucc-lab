/* Static initializer shapes found by comparing kernel data symbols with gcc: flexible array members
   (2-D, positional, designated), empty-brace arrays (0 elements), designated and range indexes. */
#include <stdio.h>
struct map_db { unsigned mask; unsigned port_enable; const int map[][4]; };
static const struct map_db ich5 = { .mask = 0x7, .port_enable = 0x3, .map = { { 1, 2, 3, 4 }, { 5, 6, 7, 8 }, { 9, 10, 11, 12 } } };
static int after1 = 111;
struct font { unsigned extra[4]; const unsigned char data[]; } __attribute__((packed));
static const struct font f8 = { { 0, 0, 2, 0 }, { 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99 } };
static int after2 = 222;
struct upid { int nr; void *ns; };
struct pid { int count; unsigned level; long tasks[4]; struct upid numbers[]; };
struct pid init_pid = { .count = 1, .tasks = { 7, 8, 9, 10 }, .numbers = { { .nr = 5, .ns = &after1 }, } };
static int after3 = 333;
struct mm { long a, b; unsigned long bitmap[]; };
struct mm init_mm = { .a = 1, .b = 2, .bitmap = { [0] = 0xffUL } };
static int after4 = 444;
struct ctl { const char *name; int mode; void *h; };
static struct ctl empty_tbl[] = { };
static const unsigned feats[] = { };
static int after5 = 555;
struct pol { unsigned char type; unsigned char len; short x; int y; long z; };
enum { A_UNSPEC, A_HEADER, A_ONE, A_TWO, A_LAST, __A_CNT, A_MAX = __A_CNT - 1 };
static const struct pol policy[] = { [A_HEADER] = { .type = 1, .len = 2 }, [A_TWO] = { .type = 3 }, [A_LAST] = { .type = 9, .z = 5 } };
static const struct pol policy2[A_MAX + 1] = { [A_HEADER] = { .type = 1 }, [A_LAST] = { .type = 9 } };
static const int rng[] = { [0 ... 3] = 7, [9] = 1, [4 ... 6] = 2 };
static int after6 = 666;
int main(void) {
    printf("%d %d %d %d %d\n", (int)sizeof(ich5), ich5.map[2][3], ich5.map[0][0], ich5.map[1][2], after1);
    printf("%d %x %x %d\n", (int)sizeof(f8), f8.data[0], f8.data[8], after2);
    printf("%d %d %d %ld %d\n", (int)sizeof(init_pid), init_pid.numbers[0].nr, *(int *)init_pid.numbers[0].ns, init_pid.tasks[3], after3);
    printf("%lx %d\n", init_mm.bitmap[0], after4);
    printf("%d %d %d\n", (int)sizeof(empty_tbl), (int)sizeof(feats), after5);
    printf("%d %d %d %ld %d %d\n", (int)sizeof(policy), (int)(sizeof(policy) / sizeof(policy[0])), policy[A_LAST].type, policy[A_LAST].z, (int)sizeof(policy2), policy2[A_LAST].type);
    printf("%d %d %d %d %d\n", (int)sizeof(rng), rng[3], rng[5], rng[9], after6);
    return 0;
}
