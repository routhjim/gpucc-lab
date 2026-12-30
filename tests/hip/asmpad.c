/* Alignment directives and bare nops in inline asm (zstd pads its decode loop this way when __GNUC__
 * is defined) are dropped in hosted builds, so the function around them is still optimized. A real
 * asm statement next to them must keep working. Output must equal gcc's. */
#include <stdio.h>
#define NOINL __attribute__((noinline))
NOINL int sum(const int* p, int n) {
    int s = 0;
    __asm__(".p2align 6"); __asm__("nop"); __asm__(".p2align 5\nnop\n.p2align 3");
    for (int i = 0; i < n; i++) { __asm__(".balign 16; nop"); s += p[i] * (i + 1); }
    return s;
}
NOINL long real_asm(long x) { long y; __asm__(".p2align 4"); __asm__ volatile("movq %1, %0\n\taddq $5, %0" : "=r"(y) : "r"(x)); __asm__("nop"); return y * 2; }
int main(void) { int a[7] = {1, -2, 3, -4, 5, 600, -7000}; printf("%d %ld\n", sum(a, 7), real_asm(100)); return 0; }
