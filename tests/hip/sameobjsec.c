// Sections that are first named inside function bodies, by many functions at once: each section exists once, in an order that does not depend on
// timing (tests/hip/sameobj.sh), and so do the variables in it, also those that differ only in what they point to.
#include <stdio.h>
#include <stdint.h>
#define N __attribute__((noinline))
#define S(x) __attribute__((section(x)))
struct desc { const char *name; const void *more, *pad; long num; };    // (32 bytes: no gaps between them)
static int plain S("early") = 1;
#define F(n) \
    N int f##n(int k) { static int once S("shared_one") = n; static struct desc d S("shared_two") = { "function " #n, "more " #n, 0, 7 }; \
        static _Alignas(n % 2 ? 64 : 8) char wide[n] S("shared_three") = { 1 }; static int own S("own_" #n) = 10 * n; static int zero S(".bss.mine"); \
        once += k; d.num += n; own++; zero += once; wide[n - 1]++; \
        return printf("%s %s %d %d %d %d %d %d\n", d.name, (const char *)d.more, (int)d.num, once, own, zero, wide[0], (int)((uintptr_t)wide % (n % 2 ? 64 : 8))); }
#define ALL(X) X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15) X(16) X(17) X(18) X(19) X(20)
ALL(F)
extern int __start_shared_one[], __stop_shared_one[]; extern struct desc __start_shared_two[], __stop_shared_two[];
int main(void) {
    int s = plain;
#define C(n) s += f##n(n); s += f##n(1);
    ALL(C)
    int m = 0; for (struct desc *d = __start_shared_two; d < __stop_shared_two; d++) m += d->num;
    for (int *p = __start_shared_one; p < __stop_shared_one; p++) s += *p;
    printf("%d %d %d %d\n", s, m, (int)(__stop_shared_one - __start_shared_one), (int)(__stop_shared_two - __start_shared_two));
    return 0;
}
