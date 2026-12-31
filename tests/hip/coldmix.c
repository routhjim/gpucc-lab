// Unlikely arms (__builtin_expect: placed behind the function by the lowering) around the things the
// other branches put into the final IR: a jump table of a dense switch inside an unlikely arm, a
// computed-goto dispatch inside one, labels inside one that the dispatch outside jumps to, the
// target's instruction pairs (shift by a variable, rotate, bswap of a load, clz / ctz, popcount) at
// the edges of arms, a loop with an unlikely arm (its head is then not padded), in-line sqrt, a
// division by a constant, a pointer that steps twice. Output must equal gcc's.
#include <math.h>
#include <stdio.h>
#include <string.h>

#define NI __attribute__((noinline))
#define unlikely(x) __builtin_expect(!!(x), 0)
#define likely(x) __builtin_expect(!!(x), 1)

NI static int sw_in_cold(int x, int k) {
    int r = x * 3;
    if (unlikely(x > 1000)) {
        switch (k) {
            case 0: r += 5; break; case 1: r ^= 9; break; case 2: r -= 7; break; case 3: r *= 3; break;
            case 4: r += k; break; case 5: r = -r; break; case 6: r >>= 1; break; default: r = 77; break;
        }
        r += 1;
    }
    return r + k;
}

NI static int goto_in_cold(const unsigned char *p, int n, int rare) {
    static void *const t[3] = { &&a, &&b, &&c };
    int i = 0, r = 0;
    if (unlikely(rare)) {
        goto *t[p[0] % 3];
a:      r += 1; if (++i < n) goto *t[p[i] % 3]; return r;
b:      r += 10; if (++i < n) goto *t[p[i] % 3]; return r;
c:      r ^= 3; if (++i < n) goto *t[p[i] % 3]; return r;
    }
    for (i = 0; i < n; i++) r += p[i];
    return r;
}

NI static int label_in_cold(int sel, int v) {
    void *t = sel ? &&in : &&out;
    int r = v;
    goto *t;
out:
    if (unlikely(v < 0)) {
        r = -v;
in:
        r += 100;
    }
    return r * 2;
}

NI static unsigned pairs(const unsigned char *p, unsigned x, unsigned s, int rare) {
    unsigned v, r;
    memcpy(&v, p, 4);
    r = __builtin_bswap32(v);
    if (unlikely(rare)) {
        r = (r << (s & 31)) | (x >> 3);
        r += __builtin_clz(x | 1) + __builtin_ctz(x | 256) + __builtin_popcount(x);
        r = (r << 9) | (r >> 23);
    } else {
        r += (x >> (s & 31)) + (~x & r);
    }
    return r + (x / 7u) + (x % 1000u);
}

NI static double loop_cold(const double *a, int n, double lim) {
    double s = 0;
    for (int i = 0; i < n; i++) {
        if (unlikely(a[i] > lim)) { s += sqrt(a[i]) - lim; continue; }
        s += a[i] * 0.5;
    }
    return s;
}

NI static long steps(const unsigned char *s, unsigned char *d, int n, int rare) {
    long t = 0;
    while (n--) {
        *d++ = *s++; *d++ = *s++;
        if (unlikely(rare && n == 3)) { t += d[-1] * 1000; d[-2] = 7; }
        else t += d[-2];
    }
    return t;
}

int main(void) {
    unsigned char buf[64], out[64];
    double a[32];
    unsigned r = 0;
    for (int i = 0; i < 64; i++) buf[i] = (unsigned char)(i * 37 + 11);
    for (int i = 0; i < 32; i++) a[i] = i * 3.25;
    for (int k = -1; k < 9; k++) r = r * 5u + (unsigned)sw_in_cold(k * 300, k) + (unsigned)sw_in_cold(7, k);
    printf("sw %u\n", r);
    printf("goto %d %d\n", goto_in_cold(buf, 40, 0), goto_in_cold(buf, 40, 1));
    printf("label %d %d %d %d\n", label_in_cold(0, 5), label_in_cold(0, -5), label_in_cold(1, 5), label_in_cold(1, -5));
    printf("pairs %u %u\n", pairs(buf + 3, 0xdeadbeefu, 7, 0), pairs(buf + 9, 0x00c0ffeeu, 37, 1));
    printf("loop %.17g %.17g\n", loop_cold(a, 32, 50.0), loop_cold(a, 32, 1e9));
    long s1 = steps(buf, out, 20, 0), s2 = steps(buf + 5, out, 20, 1);
    printf("steps %ld %ld %d\n", s1, s2, out[31] + out[32]);
    return 0;
}
