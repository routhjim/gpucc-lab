/* blockorder.c: the order of the blocks (src/gpu_ir_blockorder.cuh). Every function has a likely and an unlikely way, and all ways are taken:
   arms in front of, behind and inside loops, jump tables whose entries share blocks, comparisons of doubles with their second jump, __builtin_expect
   in both directions, a call that does not return at the end of a function, code that gets more jumps than it had free places. */
#include <stdio.h>
#include <stdlib.h>
#include <setjmp.h>
#define NI __attribute__((noinline))
typedef unsigned long u64;
static u64 H = 5; static jmp_buf jb; static int depth;
NI static int msg(const char *s, int k) { H = (H ^ (u64)s[0] ^ (u64)k) * 1099511628211ul; return (int)(H >> 50); }
NI static void leave(int k) { msg("leave", k); longjmp(jb, k + 1); }
NI __attribute__((noreturn)) static void gone(int k) { msg("gone", k); longjmp(jb, k + 7); }

typedef struct N { struct N *nx; int k, t; double d; } N;
NI static int chain(N *p, int lim) {            /* errors in front, a result through one exit */
    int rc = 0, s = 0;
    if (p == 0) { msg("null", lim); return -1; }
    if (lim < 0) { rc = -2; goto out; }
    for (; p; p = p->nx) {
        if (p->k == 3) continue;
        if (p->k < 0) { rc = msg("negative", p->k); goto out; }
        if (p->t) { s += msg("marked", p->t); if (s & 1) break; }
        s += p->k;
        if (s > lim) { rc = 9; goto out; }
    }
    s ^= 1;
out:
    if (rc) msg("error", rc);
    return s * 16 + rc;
}
NI static int table(int k, int a) {             /* entries that meet, a default in the middle, a case that falls through */
    int r = a;
    switch (k) {
    case 0: case 7: r += 3; break;
    case 1: r *= 5;
    case 2: r ^= 9; break;
    case 3: return msg("three", a);
    default: r = -r; break;
    case 4: while (r > 10) { r -= 7; if (r == 20) return 1; } break;
    case 5: case 6: case 9: if (a & 1) { r = msg("odd", a); break; } r <<= 2; break;
    case 11: msg("eleven", r);
    }
    return r + 1;
}
NI static int fcmp(double x, double y, float z) {   /* unordered: two jumps for one test */
    int r = 0;
    if (x == y) r |= 1; else r |= 2;
    if (x != y) { r |= 4; if (x < y) r |= 8; }
    if (!(x >= y)) r |= 16;
    if (z != z) { msg("nan", r); r |= 32; }
    while (x < y && r < 4000) { x += 1.0; r += 64; }
    return r;
}
NI static int expect(int a, int b) {
    int r = 1;
    if (__builtin_expect(a == 7, 0)) { r += msg("seven", b); if (b > 4) return r; r *= 2; }
    if (__builtin_expect(b < 90, 1)) r += b; else { r -= msg("large", b); }
    for (int i = 0; i < a; i++) { if (__builtin_expect((i ^ b) == 13, 0)) { msg("thirteen", i); r ^= i; continue; } r += i; }
    return r;
}
NI static int last(int a) { if (a < 5) return a * 3; if (a < 9) leave(a); gone(a); }
NI static int nest(int n, int m, const int *v) {  /* loops in arms, arms in loops, ways out of both */
    int s = 0;
    for (int i = 0; i < n; i++) {
        if (i & 1) { for (int j = i; j < m; j++) { if (v[j] == 0) goto next; if (v[j] < 0) { s -= j; if (s < -50) return s; } s += v[j]; } s += 2; }
        else if (i == 6) { do { s ^= m; m--; } while (m > 3); }
        else { if (m == 2) { msg("two", i); break; } s++; }
    next:;
    }
    return s;
}
/* many arms one after the other: more new jumps than free places */
#define A1(k) if (v[k & 15] == k % 5) { s += v[(k + 1) & 15]; } else if (v[k & 15] > 9) { s ^= msg("big", k); v[k & 15] = 1; } else { s -= k; if (!p) { msg("no p", k); s++; } }
#define A4(k) A1(k) A1(k + 1) A1(k + 2) A1(k + 3)
#define A16(k) A4(k) A4(k + 4) A4(k + 8) A4(k + 12)
NI static int many(int *v, N *p) { int s = 0; A16(0) A16(16) A16(32) A16(48) A16(64) A16(80) A16(96) A16(112) return s; }
NI static int label(int k) { static void *const t[] = {&&a, &&b, &&c}; int r = 0; goto *t[k % 3]; a: r += 3; if (k > 4) return r; b: r += 5; c: r ^= k; if (r & 1) goto a2; return r; a2: return -r; }

int main(void) {
    N n[5] = {{n + 1, 1, 0, 0}, {n + 2, 3, 0, 1}, {n + 3, 4, 2, 2}, {n + 4, 6, 0, 3}, {0, 2, 5, 4}};
    long s = 0; const double nan = __builtin_nan(""); int v[16];
    for (int i = -2; i < 14; i++) { n[3].k = i; s = s * 31 + chain(i == 5 ? 0 : n, i * 3); s = s * 31 + table(i, i * 11 + 4) + table(i, 7) * 3; }
    printf("%ld %lu\n", s, H);
    double d[5] = {0.0, 1.5, -2.0, nan, 30.0};
    for (int i = 0; i < 5; i++) for (int j = 0; j < 5; j++) s = s * 31 + fcmp(d[i], d[j], (float)d[(i + j) % 5]);
    printf("%ld %lu\n", s, H);
    for (int i = 0; i < 20; i++) for (int j = 0; j < 100; j += 9) s = s * 31 + expect(i, j);
    printf("%ld %lu\n", s, H);
    for (volatile int i = 0; i < 12; i++) { int r = setjmp(jb); if (r == 0) r = last(i); s = s * 31 + r; }
    for (int i = 0; i < 16; i++) v[i] = i * 7 % 11 - 3;
    for (int i = 0; i < 9; i++) for (int j = 0; j < 16; j++) s = s * 31 + nest(i, j, v);
    printf("%ld %lu\n", s, H);
    for (int i = 0; i < 40; i++) { for (int j = 0; j < 16; j++) v[j] = (i * 5 + j * 3) % 13; s = s * 31 + many(v, i & 1 ? n : 0); s += label(i); }
    printf("%ld %lu\n", s, H);
    return 0;
}
