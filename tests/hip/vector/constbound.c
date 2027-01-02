/* Loops whose bounds are constants written as an expression (`#define MAX 150-7`): the same code as for the number; and the look-alikes that are not int, or wrap. */
#include <stdio.h>
#include <string.h>
#define NI __attribute__((noinline))
#define MAX 150-7
#define WAYS (8 * 4)
typedef unsigned char u8;
NI void row(u8 (*d)[MAX+1], u8 (*s)[MAX], int j) { for (size_t i = 0; i < MAX; ++i) d[j][i+1] = s[2*j][i]; }
NI void prod(int *d, const int *s) { for (int i = 1 + 1; i < 3 * (WAYS + 8) - 1; i++) d[i] = s[i] * 5; }
NI void incl(int *d, const int *s) { for (int i = 20 % 7; i <= 100 / 3 - 2; i++) d[i] = s[i] ^ 7; }
NI void prec(short *d, const short *s) { for (int i = 0; i < 100 - 10 - 20 * 2 / 3 % 9; i++) d[i] = s[i] + 1; }
NI void fill(u8 *d) { for (int i = 0; i < WAYS * 2 + 1; i++) d[i] = 9; }
/* not a constant here, or none at all */
NI int none(int *d, const int *s) { int n = 0; for (int i = 0; i < 3 - 5; i++) { d[i] = s[i]; n++; } for (int i = 9; i < 20 - 12; i++) d[i] = s[i]; return n; }
NI int uns(int *d, const int *s, int k) { int n = 0; for (unsigned i = 0; i < 100u - 60; i++) d[i] = s[i] - k; for (unsigned i = 4294967290u + 2; i < 4294967290u + 5; i++) n++; return n; }
NI void octal(int *d, const int *s) { for (int i = 0; i < 0100 - 010; i++) d[i] = s[i] + 3; }
#define H(x) { unsigned h = 0; for (size_t j = 0; j < sizeof x; j++) h = h * 31 + ((u8 *)x)[j]; printf("%x ", h); }
int main(void) {
    static u8 a[9][MAX], b[9][MAX+1], c[99]; static int x[200], y[200]; static short s[200], t[200];
    for (int n = 0; n < 4; n++) {
        for (int i = 0; i < 9; i++) for (int j = 0; j < MAX; j++) a[i][j] = i * 31 + j * 7 + n;
        for (int i = 0; i < 200; i++) { x[i] = i * i - n * 99; y[i] = 0; s[i] = i * 3 + n; t[i] = 0; }
        row(b, a, n); H(b) prod(y, x); H(y) incl(y, x); H(y) prec(t, s); H(t) fill(c); H(c) printf("%d ", none(y + 9, x + 9)); H(y) printf("%d ", uns(y, x, n)); H(y) octal(y, x); H(y) prod(x + 1, x); H(x) prod(x, x + 1); H(x) printf("\n");
    }
    return 0;
}
