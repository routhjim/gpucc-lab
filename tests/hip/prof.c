// -fprofile / -fprofile-use test (tests/hip/regress.sh): every count below is fixed, so the profile
// this program writes is compared with tests/hip/prof.expect line by line.
#include <stdio.h>
#define BOTH(a, b, x) do { if (a) x += 1; if (b) x += 2; } while (0)

static int clamp(int v, int lo, int hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}
static unsigned mix(unsigned h, unsigned v) {
    h ^= v;
    h *= 16777619u;
    return h;
}
static int never_called(int x) {
    while (x > 0) x -= 3;
    return x;
}
static int collatz(unsigned n) {
    int steps = 0;
    while (n != 1) {
        if (n & 1) n = 3 * n + 1; else n >>= 1;
        steps++;
    }
    return steps;
}
int kinds(int n) {
    int x = 0, i = 0, j;
    for (j = 0; j < n; j++) {
        if (j % 3 == 0) x += 5;
        else if (j % 3 == 1) x -= 1;
        else x ^= j;
        BOTH(j & 1, j & 2, x);
    }
    do { x += clamp(i, 2, 7); i++; } while (i < n);
    for (;;) { if (--i < 4) break; }
    return x;
}
int main(int argc, char **argv) {
    unsigned h = 2166136261u;
    int t = 0;
    for (int r = 0; r < 50; r++) {
        h = mix(h, (unsigned)kinds(20 + (r & 3)));
        t += collatz(27u + (unsigned)r);
    }
    if (argc > 5) t += never_called(argc);
    printf("prof %08x %d\n", h, t);
    return 0;
}
