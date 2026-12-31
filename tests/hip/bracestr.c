/* Brace-enclosed string literals as initialisers of char arrays (C99 6.7.8p14), static and local. */
#include <stdio.h>
#include <string.h>
static const unsigned char buf[3][57] = {
    { "abc" },
    { "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq" },
    { "" }
};
static const size_t buflen[3] = { 3, 56, 1000 };
static const unsigned char sum[2][4] = { { 0x23, 0x09, 0x7D, 0x22 }, { 0x75, 0x38, 0x8B, 0x16 } };
static char one[8] = { "one" };
static char two[] = { "two" "2", };
static char plain[3][6] = { "x", { "yy" }, { 'z', 'z', 0 } };
struct S { int a; char name[12]; int b; };
static struct S ss[2] = { { 1, { "first" }, 2 }, { 3, "second", 4 } };
static const char *ptrs[] = { "p0", "p1" };
static unsigned h(const void *p, size_t n) { const unsigned char *c = p; unsigned x = 2166136261u; while (n--) x = (x ^ *c++) * 16777619u; return x; }
int main(void) {
    char l1[10] = { "loc" };
    char l2[] = { "auto" "matic" };
    char l3[2][5] = { { "ab" }, "cd" };
    struct S ls = { 7, { "local" }, 8 };
    printf("%d %d %d %d | %d %d | %zu %zu | %02x %02x %02x %02x\n", buf[0][0], buf[0][2], buf[0][3], buf[1][0], buf[1][55], buf[2][0],
           buflen[0], buflen[1], sum[0][0], sum[0][3], sum[1][0], sum[1][3]);
    printf("%08x %s %s %zu %zu %08x\n", h(buf, sizeof buf), one, two, sizeof one, sizeof two, h(plain, sizeof plain));
    printf("%d %s %d %d %s %d %s %s\n", ss[0].a, ss[0].name, ss[0].b, ss[1].a, ss[1].name, ss[1].b, ptrs[0], ptrs[1]);
    printf("%s %s %zu %zu %08x %d %s %d\n", l1, l2, sizeof l1, sizeof l2, h(l3, sizeof l3), ls.a, ls.name, ls.b);
    return 0;
}
