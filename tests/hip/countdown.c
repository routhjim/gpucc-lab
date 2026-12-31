/* Loops that count down in their condition: while (n--), while (n-- > 0), while (n-- != 0),
   do .. while (n--), for every integer type, from zero, small, negative and extreme starts, with the
   counter read after the loop, changed in the body, and with its address taken. Compared with gcc. */
#include <stdio.h>
#include <stdint.h>
#include <limits.h>
#define NOINL __attribute__((noinline))
#define T4(T, name) \
NOINL static long w_##name(T n, long *left) { long c = 0; while (n--) { c++; if (c > 300) break; } *left = (long)n; return c; } \
NOINL static long g_##name(T n, long *left) { long c = 0; while (n-- > 0) { c++; if (c > 300) break; } *left = (long)n; return c; } \
NOINL static long ne_##name(T n, long *left) { long c = 0; while (n-- != 0) { c += 2; if (c > 600) break; } *left = (long)n; return c; } \
NOINL static long d_##name(T n, long *left) { long c = 0; do { c++; if (c > 300) break; } while (n--); *left = (long)n; return c; } \
NOINL static long dg_##name(T n, long *left) { long c = 0; do { c += 3; if (c > 900) break; } while (n-- > 0); *left = (long)n; return c; }
T4(int, i) T4(unsigned, u) T4(long, l) T4(unsigned long, ul) T4(short, s) T4(unsigned short, us) T4(signed char, c) T4(unsigned char, uc)
NOINL static void cpy(unsigned char *d, const unsigned char *s, unsigned n) { while (n--) *d++ = *s++; }
NOINL static void rev(unsigned short *p, unsigned n, unsigned w) { p += n; do { unsigned m = *--p; *p = (unsigned short)(m >= w ? m - w : 0); } while (--n); }
NOINL static long body_changes(int n) { long c = 0; while (n-- > 0) { c += n; if ((n & 3) == 1) n--; if (n == 7) continue; c ^= 5; } return c * 10 + n; }
NOINL static void bump(int *p) { *p -= 2; }
NOINL static long addr_taken(int n) { long c = 0; while (n--) { c += n; if (n > 5) bump(&n); if (n < 0) break; } return c * 100 + n; }
NOINL static long nested(unsigned a, unsigned b) { long c = 0; while (a--) { unsigned k = b; while (k-- > 0) c += a * k; do c++; while (k-- != 0 && k > 4000000000u); } return c; }
NOINL static long two(int a, int b) { long c = 0; while (a--) while (b-- > 0) c += a ^ b; return c + a * 7 + b; }
NOINL static long in_expr(int n) { long c = 0; while ((n--) > 0) c++; while (n-- > 1) c++; while (n-- >= 0) c++; return c * 10 + n; }
int main(void) {
    static const long S[] = {0, 1, 2, 3, 7, 100, -1, -2, -100, 127, 128, 255, 256, -128, -129, 32767, 32768, 65535, 65536, -32768, LONG_MAX, LONG_MIN, 2147483647L, -2147483648L, 4294967295L, 4294967296L};
    unsigned i; long left; static unsigned char A[64], B[64]; static unsigned short H[40];
    for (i = 0; i < sizeof S / sizeof S[0]; i++) {
        long v = S[i], r;
#define RUN(T, name) r = w_##name((T)v, &left); printf(#name " %ld: w %ld %ld", v, r, left); r = g_##name((T)v, &left); printf(" g %ld %ld", r, left); \
        r = ne_##name((T)v, &left); printf(" ne %ld %ld", r, left); r = d_##name((T)v, &left); printf(" d %ld %ld", r, left); r = dg_##name((T)v, &left); printf(" dg %ld %ld\n", r, left);
        RUN(int, i) RUN(unsigned, u) RUN(long, l) RUN(unsigned long, ul) RUN(short, s) RUN(unsigned short, us) RUN(signed char, c) RUN(unsigned char, uc)
    }
    for (i = 0; i < 64; i++) A[i] = (unsigned char)(i * 37 + 1);
    for (i = 0; i < 20; i++) { unsigned k, h = 0; cpy(B + i, A, i * 2); for (k = 0; k < 64; k++) h = h * 131 + B[k]; printf("cpy %u %u\n", i, h); }
    for (i = 0; i < 40; i++) H[i] = (unsigned short)(i * 1500);
    rev(H, 40, 20000); { unsigned k, h = 0; for (k = 0; k < 40; k++) h = h * 131 + H[k]; printf("rev %u\n", h); }
    for (i = 0; i < 30; i++) printf("m %u %ld %ld %ld %ld %ld\n", i, body_changes((int)i), addr_taken((int)i), nested(i % 7, i % 5), two((int)i % 6, (int)i), in_expr((int)i - 3));
    return 0;
}
