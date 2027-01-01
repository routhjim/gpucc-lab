// `__label__`: labels of one block, the same name many times in a function, also nested and in inlined functions. Compared with gcc.
#include <stdio.h>
#define FIND(a, n, v) ({ __label__ done; int i_, r_ = -1; for (i_ = 0; i_ < (n); i_++) if ((a)[i_] == (v)) { r_ = i_; goto done; } done: r_; })
#define HERE ({ __label__ here; here: (unsigned long)&&here; })
static inline int twice(const int *a, int n, int v) { __label__ out; int r = FIND(a, n, v); if (r < 0) goto out; r += FIND(a, n, v + 1) * 10; out: return r; }
static int nest(int x) {
    __label__ a, b; int r = 0;
    { __label__ a; if (x & 1) goto a; r += 1; a: r += 2; }
    if (x & 2) goto b;
    { __label__ b, a; int k = 0; a: k++; if (k < x) goto a; if (k > 5) goto b; r += 10; b: r += 100; }
    goto a;
b:  r += 1000;
a:  return r;
}
static int loop(int n) { int s = 0; for (int i = 0; i < n; i++) { __label__ next; if (i % 3 == 0) goto next; s += i; next:; } return s; }
static int big(int x) {
    __label__ end; int s = x;
#define S(k) if (s > 100000 + k) goto end; s = s * 3 + FIND(((int[]){ k, k + 1, k + 2, x }), 4, x); if (s < 0) s = -s % 1000;
#define S8(k) S(k) S(k + 1) S(k + 2) S(k + 3) S(k + 4) S(k + 5) S(k + 6) S(k + 7)
    S8(0) S8(8) S8(16) S8(24) S8(32) S8(40) S8(48) S8(56)
    s += 7;
end:
    return s;
}
int main(void) {
    int a[] = { 5, 6, 7, 8, 9 };
    printf("%d %d %d %d\n", FIND(a, 5, 7), FIND(a, 5, 1), twice(a, 5, 6), twice(a, 5, 50));
    for (int i = 0; i < 9; i++) printf("%d ", nest(i));
    printf("%d %d %d %d\n", loop(10), big(3), big(40), big(-7));
    return HERE == 0;
}
