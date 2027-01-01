// `int` arithmetic in a subscript done in 64 bits (widen_index in src/gpu_ir.cuh): every shape it takes, with negative and large
// values, and what must keep its 32 bits: unsigned arithmetic that wraps, char and short operands, conversions, shifts, division.
#include <stdio.h>
#define NI __attribute__((noinline))
typedef unsigned u32; typedef unsigned char u8; typedef signed char s8;
NI int x_lin(const int *b, int i) { return b[2 * i + 3] + b[i * 3 - 1] + b[5 - i] + b[(i + 1) * 2] + b[7 - 2 * i] + b[(3 - i) * -1]; }
NI int x_two(const u8 *b, int x, int y, int s) { return b[x + y * s] * 3 + b[x + y * s + 1] + b[x + (y + 1) * s] - b[(y - 1) * s + x - 1]; }
NI int x_mem(const int *b, const short *h, const s8 *c, const int *p) { return b[h[0] * 2 + 1] + b[c[1] * -3 - 2] + b[*p * 2 - 1] + b[(h[1] - 4) * c[0]]; }
NI int x_field(struct { int a; short b; u8 c; } *s, const int *b) { return b[s->a * 2 + 4] + b[s->b - 7 + 1] + b[s->c * 2 - 1]; }
NI int x_nest(const int *b, const int *q, int i) { return b[q[i * 2 + 1] * 2 + 1] + b[q[1 - i] - 3] + b[b[i + 1] * 0 + 2]; }
NI void x_store(int *b, int n) { for (int i = 1; i < n; i++) { b[i * 2 + 1] += b[i * 2 - 1] ^ i; b[2 * i] = b[2 * (i - 1)] + 1; } }
NI int x_2d(int (*m)[5], int i, int j) { return m[2 * i + 1][3 - 2 * j] + (&m[1][2])[i * 5 - 2 * 1] + *(m[i * 2] + j * 2 - 1); }
NI int x_inc(const int *b, int i) { int r = b[i++ * 2 + 1]; r += b[++i * 2 - 3]; return r * 10 + i; }
NI int x_sel(const int *b, int i, int c) { return b[(c ? i * 2 : i - 1) + 1] + b[(c && i) * 2 + 1] + b[i * 2 + (i > c)]; }
// unsigned: the sum wraps at 32 bits, and that is the answer
NI int u_wrap(const int *b, u32 i) { return b[i + 3u] + b[i * 2u + 7u] + b[(u32)(i * 3 + 9)]; }
NI int u_mix(const int *b, int i, u32 k) { return b[i + k] + b[(int)(k + 4u) * 2 + 1] + b[(u8)(i * 2 + 1)] + b[(s8)(i + 120) + 130]; }
NI int u_div(const int *b, int i) { return b[(i * 2 + 1) / 3] + b[(i * 2 + 9) % 7] + b[(i * 2 + 1) >> 1] + b[(i * 2 + 1) & 7] + b[~i + 20]; }
NI long u_long(const int *b, long i, int k) { return b[i * 2 + 1] + b[i - k * 2] + b[k * 2 + 1L]; }
int main(void) {
    static int big[400]; for (int i = 0; i < 400; i++) big[i] = (int)((u32)i * 2654435761u >> 20); const int *b = big + 200;
    short h[2] = {-20, 9}; s8 c[2] = {-7, 11}; int p = -30, q[8] = {3, -5, 7, 11, -13, 17, 2, -1}, m[9][5]; for (int i = 0; i < 45; i++) m[i / 5][i % 5] = i * i;
    struct { int a; short b; u8 c; } s = {-15, -9, 44};
    for (int i = -20; i < 21; i += 3) printf("%d %d %d %d\n", x_lin(b, i), x_two((const u8 *)b, i, i / 2, 7), x_two((const u8 *)b, -i, 3, -11), u_div(b + 30, i < 0 ? -i : i));
    printf("%d %d\n", x_mem(b, h, c, &p), x_field((void *)&s, b)); for (int i = 0; i < 2; i++) printf("%d %d %d\n", x_nest(b, q, i), x_2d(m, i, i), x_inc(b, i * 9 - 5));
    for (int i = 0; i < 4; i++) printf("%d %d\n", x_sel(b, i * 5, i & 1), u_mix(b, i * 30 + 10, (u32)(20 - i * 9))); printf("%ld %ld\n", u_long(b, -30, 20), u_long(b, 40, -33));
    printf("%d %d %d\n", u_wrap(b, 0xFFFFFFFEu), u_wrap(b, 4), u_wrap(b, 0xFFFFFFFDu)); x_store(big, 190); u32 t = 0; for (int i = 0; i < 400; i++) t = t * 31 + (u32)big[i]; printf("%u\n", t);
    return 0;
}
