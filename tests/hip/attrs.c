/* __attribute__((noinline)), ((cold)) and ((always_inline)) on static functions: same results as gcc
   (tests/hip/regress.sh also checks in the object that the first two are called, not inlined). */
#include <stdio.h>
__attribute__((noinline)) static int small_ni(int x) { return x * 3 + 1; }
static int __attribute__((cold)) small_cold(int x) { return x - 7; }
static int __attribute__((__noinline__, unused)) small_ni2(int x, int cold) { return x + cold; }
static int small_plain(int x) { return x ^ 5; }
static inline __attribute__((always_inline)) int cnt_ai(const unsigned char *p, const unsigned char *e) { int n = 0; while (p < e && *p == 0) { p++; n++; } return n; }
static inline int cnt_plain(const unsigned char *p, const unsigned char *e) { int n = 0; while (p < e && *p == 0) { p++; n++; } return n; }
static inline __attribute__((always_inline)) int big_ai(const int *p, int n) {
    int s = 0, i;
    for (i = 0; i < n; i++) s += p[i] * (i + 1);
    if (s > 100000) s -= 100000;
    if (s < -100000) s += 100000;
    for (i = 0; i < n; i++) s ^= p[i] << (i & 7);
    for (i = 0; i < n; i += 2) s += p[i] >> 1;
    return s;
}
int use(const int *q, const unsigned char *p, int n, int x) {
    int i, t = small_ni(x) + small_cold(x) + small_plain(x) + small_ni2(x, 2) + big_ai(q, n / 2);
    for (i = 0; i < n; i++) t += cnt_ai(p + i, p + n) * 3 + cnt_plain(p + i, p + n) + big_ai(q + (i & 3), 4);
    return t;
}
int main(void) {
    static const unsigned char a[16] = {0, 0, 1, 0, 0, 0, 2};
    static const int b[12] = {1, -2, 3, -4, 5, -6, 7, -8, 9, 10, 11, 12};
    int x;
    for (x = -2; x < 3; x++) printf("%d %d\n", x, use(b, a, 16, x));
    return 0;
}
