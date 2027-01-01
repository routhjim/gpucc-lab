/* Results of 8 and 16 bits computed in lanes of that size, and overlap tests made once for all rows of a block (src/gpu_vec_rewrite.hpp: slim_tree, rows_once) */
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#define NI __attribute__((noinline))
typedef uint8_t u8; typedef int16_t s16; typedef uint16_t u16; typedef int8_t s8;
#define OP(name, D, A, B, e) NI void name(D *d, const A *a, const B *b, int k, int n) { for (int i = 0; i < n; i++) d[i] = e; }
OP(sub_s16, s16, u8, u8, a[i] - b[i]) OP(mul_s16, s16, s16, u8, a[i] * b[i] + k) OP(mad_u16, u16, u16, s8, a[i] * 3 - b[i] * k) OP(bits_u16, u16, u16, u16, (a[i] & 0x0ff0) | (b[i] ^ k)) OP(mix_s16, s16, s8, u16, (a[i] + b[i]) * (a[i] - b[i]) + 70000)
OP(add_u8, u8, u8, u8, a[i] + b[i]) OP(sub_s8, s8, s8, u8, a[i] - b[i] - k) OP(xor_u8, u8, u8, u8, (a[i] ^ b[i]) + 7) OP(big_k, s16, u8, u8, a[i] + b[i] * k) OP(longs, u16, u8, u16, a[i] + (long)b[i] * k)
/* not in narrow lanes */
OP(no_shift, s16, u8, u8, (a[i] * k - b[i]) >> 3) OP(no_div, u8, u8, u8, (a[i] + b[i]) / 3) OP(no_cast, s16, u8, u8, (u8)(a[i] + b[i]) * 2) OP(no_wide, u8, u16, u8, a[i] + b[i]) OP(no_cmp, s16, u8, u8, a[i] > b[i] ? a[i] - b[i] : k) OP(no_mul8, u8, u8, u8, a[i] * b[i])
NI void two(s16 *d, u16 *e, const u8 *a, const u8 *b, int n) { for (int i = 0; i < n; i++) { d[i] = a[i] - b[i]; e[i] = a[i] + b[i]; } }
NI void self(s16 *d, const u8 *a, int n) { for (int i = 0; i < n; i++) d[i] += a[i]; }
/* blocks */
NI void blk(s16 *d, int ds, const u8 *a, int as, const u8 *b, int bs, int w, int h) { for (int y = 0; y < h; y++) { for (int x = 0; x < w; x++) d[x] = a[x] - b[x]; d += ds; a += as; b -= bs; } }
NI void blk8(u8 *d, long ds, u8 *a, long as, u8 *b, long bs, int w, int h) { for (int y = 0; y < h; y++) { for (int x = 0; x < w; x++) d[x] = (a[x] + b[x] + 1) >> 1; d += ds; a += as; b += bs; } }
NI void dense(s16 *d, int w, int h, u8 *a, int as, u8 *b, int bs) { int x, y; for (y = 0; y < h; y++) { for (x = 1; x < w; x++) d[x + y * w] = a[x - 1] - b[x]; a += as; b += bs; } }
NI void incl(u8 *d, int ds, const u8 *a, int w, int h) { for (int y = 1; y <= h; y++) { for (int x = 0; x <= w; x++) d[x] = a[x + y] + 3; d += ds; a += 2 * ds; } }
NI void moves(u8 *d, u8 *a, int w, int h) { for (int y = 0; y < h; y++) { for (int x = 0; x < w; x++) d[x] = a[x] + 1; d += y; a += 16; } }                 /* the step changes from row to row */
NI void shrink(u8 *d, u8 *a, int w, int h) { for (int y = 0; y < h; y++) { for (int x = 0; x < w; x++) d[x] = a[x] + 1; d += 32; a += 32; w--; } }          /* so does the width */
static unsigned long h_ = 3; static void hash(const void *p, int n) { const u8 *c = p; while (n--) h_ = h_ * 1000003 + *c++; }
static u8 P[9000], Q[9000]; static s16 W[4500], V[4500];
static void fill(void) { for (int i = 0; i < 9000; i++) { P[i] = (i * 2654435761u) >> 21; Q[i] = (i * 40503u) >> 6; } for (int i = 0; i < 4500; i++) { W[i] = (s16)(i * 31337); V[i] = (s16)(i * 977 - 9); } }
int main(void) {
    fill(); static s16 D[300], E[300];
#define R(f, a, b) for (int n = 0; n < 50; n++) { memset(D, 7, sizeof D); f((void *)(D + n % 3), (const void *)(a), (const void *)(b), n * 1237 - 300, n); hash(D, 130); } printf(#f " %016lx\n", h_);
    R(sub_s16, P, Q) R(mul_s16, W, Q) R(mad_u16, W, Q) R(bits_u16, W, V) R(mix_s16, P, V) R(add_u8, P, Q) R(sub_s8, P, Q) R(xor_u8, P, Q) R(big_k, P, Q) R(longs, P, V) R(no_shift, P, Q) R(no_div, P, Q) R(no_cast, P, Q) R(no_wide, W, Q) R(no_cmp, P, Q) R(no_mul8, P, Q)
    for (int n = 0; n < 40; n++) { two(D, (u16 *)E, P, Q, n); hash(D, 100); hash(E, 100); self(D, Q + n, n); hash(D, 100); sub_s16((s16 *)(P + 100), P + 100 + n % 9, Q, 0, n); hash(P, 300); }
    printf("lines %016lx\n", h_); fill();
    for (int w = 0; w < 36; w += 1 + w / 9) for (int h = 0; h < 20; h += 3) {
        blk(W, 40, P + 50, 64, Q + 4000, 48, w, h); hash(W, 1700); blk8(P, 64, Q, 48, Q + 1000, 32, w, h); hash(P, 1400);
        dense(W, w + 1, h, P + 9, 32, Q + 9, 16); hash(W, 1600); incl(P + 3000, 40, Q, w, h); hash(P + 3000, 900); moves(P + 100, Q, w, h); hash(P, 600); shrink(P, Q, w, h); hash(P, 700);
        /* the blocks run into each other: in the first row, in a later row only, backwards, standing still */
        fill(); blk8(P + 64, 64, P, 64, Q, 32, w, h); hash(P, 1500); fill(); blk8(P + 500, 32, P, 64, Q, 32, w, h); hash(P, 1500); fill(); blk8(P + 3, 64, P, 64, Q, 32, w, h); hash(P, 1500); fill(); blk8(P, 64, P, 64, Q, 32, w, h); hash(P, 1500);
        fill(); blk8(P + 1500, -48, P + 300, 48, P + 2000, -64, w, h); hash(P, 2500); fill(); blk8(P + 700, 0, P + 400, 32, Q, 0, w, h); hash(P, 1200); fill(); blk8(P + 5, 16, P, 16, P + 9, 16, w, h); hash(P, 700); fill(); blk((s16 *)P + 300, 16, P + 100, 48, P + 2000, 32, w, h); hash(P, 2500); fill(); }
    printf("blocks %016lx\n", h_); return 0; }
