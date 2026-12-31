// Loop vectoriser, wide copies: memcpy / memmove with a literal size of 16, 32, 48 or 64 bytes become
// 16-byte moves (all loads before all stores, so overlapping memmove ranges are right). Other sizes
// and non-constant sizes stay as they were. Output must equal gcc's.
#include <stdio.h>
#include <string.h>
#include <stdint.h>
typedef unsigned char BYTE;
#define NI __attribute__((noinline)) static
// the shape of zstd's ZSTD_copy16 / ZSTD_wildcopy without SSE intrinsics
static void copy16(void* dst, const void* src) { BYTE b[16]; __builtin_memcpy(b, src, 16); __builtin_memcpy(dst, b, 16); }
NI void wild(void* dst, const void* src, long len) {
    const BYTE* ip = src; BYTE* op = dst; BYTE* const oend = op + len;
    do { copy16(op, ip); op += 16; ip += 16; } while (op < oend);
}
struct S { double a[4]; int k[8]; };
NI void* ret16(BYTE* d, const BYTE* s) { return memcpy(d, s, 16); }
NI void sizes(BYTE* d, const BYTE* s, int n) {
    memcpy(d, s, 16); memcpy(d + 20, s + 1, (32)); memcpy(d + 60, s + 2, 48); memcpy(d + 110, s + 3, 64);
    memcpy(d + 180, s, 15); memcpy(d + 200, s, 17); memcpy(d + 220, s, 8); memcpy(d + 230, s + 5, n);   // not 16-byte multiples: untouched
}
NI void moves(BYTE* p) {
    memmove(p + 8, p, 32);           // forward overlap
    memmove(p + 100, p + 108, 48);   // backward overlap
    memmove(p + 200, p + 201, 16); memmove(p + 301, p + 300, 64); memmove(p + 400, p + 400, 32);
}
int main(void) {
    static BYTE a[600], b[600];
    for (int i = 0; i < 600; i++) { a[i] = (BYTE)(i * 7 + (i >> 3)); b[i] = (BYTE)i; }
    wild(b + 3, a + 1, 100);
    sizes(b + 150, a + 30, 9);
    moves(a);
    struct S s, t;
    for (int i = 0; i < 4; i++) s.a[i] = i * 1.5;
    for (int i = 0; i < 8; i++) s.k[i] = i * 3;
    memcpy(&t, &s, 64);
    unsigned long h = 1469598103934665603ul;
    for (int i = 0; i < 600; i++) h = (h ^ a[i] ^ ((unsigned long)b[i] << 8)) * 1099511628211ul;
    printf("%lx %d %g %d\n", h, ret16(b, a) == b, t.a[3], t.k[7]);
    return 0;
}
