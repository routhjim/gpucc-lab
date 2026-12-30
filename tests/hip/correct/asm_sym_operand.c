/* An "i" asm operand that is the address of a member reached through `(&object)->member`, passed
   down through always_inline helpers (the kernel's static-branch tables): the %c operand must name
   the object plus the member offset. */
#include <stdio.h>
struct key { int enabled; long pad; };
struct key_true { long tag; struct key key; };
struct key_true K1 = { 1, { 10, 0 } }, K2 = { 2, { 20, 0 } };
struct key K3 = { 30, 0 };
static inline __attribute__((always_inline)) int probe(struct key * const key, const int branch) {
    __asm__(".pushsection probe_tab, \"aw\"\n\t.quad %c0 + %c1\n\t.popsection" : : "i" (key), "i" (branch));
    return 0;
}
#define PROBE(x, b) probe(&(x)->key, b)
static inline __attribute__((always_inline)) int probe_plain(struct key *k) { return probe(k, 0); }
extern char __start_probe_tab[], __stop_probe_tab[];
int main(void) {
    PROBE(&K1, 0); PROBE(&K2, 1); probe(&K3, 0); probe_plain(&K2.key); probe(&(&K1)->key, 1);
    long n = (__stop_probe_tab - __start_probe_tab) / 8;
    printf("%ld:", n);
    for (long i = 0; i < n; i++) {
        unsigned long v = ((unsigned long *)__start_probe_tab)[i];
        struct key *k = (struct key *)(v & ~1UL);
        printf(" %d/%lu", k == &K1.key ? 1 : k == &K2.key ? 2 : k == &K3 ? 3 : 0, v & 1UL);
    }
    printf("\n");
    return 0;
}
