// Directives between the arguments of a macro call, also when the text behind one call's end begins the next call: the second
// call was not put together. And function pointer parameters with an attribute in front of the star. Compared with gcc.
#include <stdio.h>
#define ONE 1
#define CALL(name, a, b, body) static int name(int a, int b) { body; return a + b; }
#define SUM(...) (0 __VA_ARGS__)
CALL(f1, x, y,
#if ONE
     x += 10
#else
     x += 20
#endif
     ; y++
)
CALL(f2, x, y,
#ifdef NOPE
     x *= 7
#else
     x *= 3
#endif
     ; y += 2
)
CALL(f3, x, y,
#if ONE > 1
     x = 0
#elif ONE == 1
     x ^= 5
#endif
) CALL(f4, x, y, (void)0) CALL(f5, x, y,
#if !ONE
     x = 1
#else
     y = SUM(+ 1
#if ONE
         + 2
#endif
         + 3)
#endif
)
typedef unsigned long ul;
static long twice(ul a, void *p) { return (long)a * 2 + (p != 0); }
static long g1(long (__attribute__((noclone)) *h)(ul, void *), ul a) { return h(a, 0); }
static long g2(int k, long (__attribute__((unused)) __attribute__((aligned(8))) *const h)(ul, void *), ul a) { return h(a + k, &a); }
int main(void) {
    printf("%d %d %d %d %d\n", f1(1, 2), f2(3, 4), f3(5, 6), f4(7, 8), f5(9, 10));
    printf("%ld %ld\n", g1(twice, 21), g2(1, twice, 20));
    return SUM(
#if ONE
        + 0
#endif
    );
}
