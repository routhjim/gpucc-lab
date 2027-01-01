// Alignments above 16: the section has to ask for them, and every way to write them counts.
#include <stdio.h>
#define A(x) __attribute__((aligned(x)))
char pad0 = 1;
_Alignas(64) static char a[3];
static _Alignas(128) char b[3] = { 1 };
char c[5] A(256);
A(64) static short d = 3;
extern _Alignas(64) char e[3];
char pad1;
char e[3];
extern char f A(128);
char pad2 = 2;
char f = 7;
_Alignas(double) static char g;
_Alignas(64) _Alignas(8) static int h;
struct S { char c; _Alignas(32) char d; } s[2];
static const char k A(64) = 5;
typedef int V A(64);
static char pad3; static V v;
_Alignas(4096) static char page[10];
_Alignas(struct S) char t;
#define P(x, n) printf(#x " %lu\n", (unsigned long)&x % n)
int main(void) {
    static _Alignas(64) char l1; static char l2 A(32) = 4; static _Alignas(long double) char l3; static char l4;
    P(a, 64); P(b, 128); P(c, 256); P(d, 64); P(e, 64); P(f, 128); P(g, 8); P(h, 64); P(s, 32); P(k, 64); P(v, 64); P(page, 4096); P(t, 32);
    P(l1, 64); P(l2, 32); P(l3, 16);
    printf("%lu %lu %d\n", sizeof(struct S), _Alignof(struct S), pad0 + pad1 + pad2 + pad3 + l4 + k + g);
    return 0;
}
