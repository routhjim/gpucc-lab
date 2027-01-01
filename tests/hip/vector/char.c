/* Loops over plain char: signed here, unsigned under -funsigned-char; the output is compared with gcc's for both. */
#include <stdio.h>
#include <string.h>
#define NI __attribute__((noinline))
NI void copy(char *d, const char *s, int n) { for (int i = 0; i < n; i++) d[i] = s[i]; }
NI void fill(char *d, int n, char c) { for (int i = 0; i < n; i++) d[i] = c; }
NI int sum(const char *s, int n) { int r = 0; for (int i = 0; i < n; i++) r += s[i]; return r; }
NI int count(const char *s, int n) { int r = 0; for (int i = 0; i < n; i++) if (s[i] < 0) r++; return r; }
NI void widen(int *d, const char *s, int n) { for (int i = 0; i < n; i++) d[i] = s[i] * 3; }
NI void add(char *d, const char *a, const char *b, int n) { for (int i = 0; i < n; i++) d[i] = a[i] + b[i]; }
NI void shr(char *d, const char *a, int n) { for (int i = 0; i < n; i++) d[i] = a[i] >> 1; }
NI void walk(char *d, const char *s, int n) { while (n--) *d++ = *s++; }
NI void mix(unsigned char *d, const char *s, const signed char *t, int n) { for (int i = 0; i < n; i++) d[i] = (char)(s[i] ^ t[i]); }
NI int big(const char *s, int n) { int m = -999; for (int i = 0; i < n; i++) if (s[i] > m) m = s[i]; return m; }
NI void trunc_(char *d, const int *s, int n) { for (int i = 0; i < n; i++) d[i] = (char)s[i]; }
int main(void) {
    static char a[300], b[300], c[310]; static int w[300]; static unsigned char u[300];
    for (int i = 0; i < 300; i++) { a[i] = i * 37; b[i] = i * 11 + 100; }
    for (int n = 0; n < 290; n += n < 40 ? 3 : 61) {
        unsigned h = 0;
#define H(x) for (unsigned i = 0; i < sizeof x / sizeof x[0]; i++) h = h * 31 + x[i];
        copy(c, a, n); H(c) fill(c + 3, n, -7); H(c) widen(w, a, n); H(w) add(c, a, b, n); H(c) shr(c, a, n); H(c) walk(c + 5, b, n); H(c) mix(u, a, (signed char *)b, n); H(u) trunc_(c, w, n); H(c)
        printf("%d %u %d %d %d\n", n, h, sum(a, n), count(a, n), big(a + 1, n));
    }
    return 0;
}
