// Values computed again over branches and joins (GPUCC_GVN, src/gpu_ir_gvn.cuh), and look-alikes that are not the same value any more: an operand written in
// one arm, in the loop, behind a jump out of order, by a call through a pointer; values first computed in an arm that need not have run; extensions.
#include <stdio.h>
#include <stdlib.h>
#define N __attribute__((noinline))
typedef struct { int a, b, c, d[3]; } S; S sa[50]; int q[400]; long ql[64]; unsigned char uc[64]; short sh[64]; volatile int vol = 3; int calls;
N int g1(int i, int k) { int s = 0; if (sa[i].a > k) s = sa[i].b; else s = sa[i].c + 1; return s + sa[i].d[1]; }
N int g2(int i, int j, int w) { if (q[i * w + j] == 0) return 1; if (q[i * w + j + 1] == 3) return 2; q[i * w + j] = 5; return 0; }
N int arm(int i, int j, int w, int k) { int r = q[i * w + j]; if (k > 2) w++; r += q[i * w + j] * 3; if (k > 5) { j--; r++; } else if (k < 1) i++; return r + q[i * w + j]; }
N int arm_only(int i, int w, int k) { int r = 0; if (k & 1) r = q[i * w + 7]; if (k & 2) r += q[i * w + 7] + 1; return r + q[i * w + 7] * (k & 4); }
N int loop(int n, int w) { int r = 0; for (int i = 0; i < n; i++) { int j = 0; while (j < 3) { r = r * 3 + q[i * w + j]; if (r & 1) { j++; continue; } if (r % 5 == 0) break; j += 2; } r += q[i * w + j]; } return r; }
N int change(int i, int w, int n) { int r = q[i * w + 1]; for (int k = 0; k < n; k++) { r += q[i * w + 1]; if (k == 2) i++; } return r + q[i * w + 1]; }
N int jumps(int i, int w, int k) { int r = 0; if (k == 1) goto two; r = q[i * w + 2]; if (k == 2) { i = 3; goto two; } r += q[i * w + 2]; one: r += 7; if (r > 1000) return r; two: r = r * 2 + q[i * w + 2]; if (k-- > 0) goto one; return r + q[i * w + 2]; }
N int sw(int i, int w, int k) { int r = q[i * w]; switch (k) { case 0: r += q[i * w]; case 1: i++; break; case 2: w--; case 3: r -= q[i * w]; break; case 4: return q[i * w] * 9; default: r ^= 5; } return r + q[i * w]; }
N void bump(int *p) { calls++; ++*p; }
N int taken(int i, int w) { int r = q[i * w + 3]; bump(&i); r += q[i * w + 3] * 2; if (r & 1) bump(&w); return r + q[i * w + 3]; }
N long ext(int a, unsigned b, long c) { long r = a; unsigned u = b + 1; if (c & 1) { r += (long)a * 3 + u; u = (unsigned)c; } else a = (int)c; r += a; r += (unsigned long)u; r += (long)(int)u; if (c > 5) r ^= (long)(int)(b + 1) + (b + 1); return r + uc[a & 63] + (long)(signed char)uc[u & 63] + (int)(b & 0xFFFFFFF0u); }
N long wrap(unsigned a, unsigned b) { long r = a * b; if (r > 100) r -= (long)(int)(a * b); return r + (long)(a * b + 1u) + (long)(a * b); }
N long shifts(long x, int c, int d) { long r = x << c; if (d) r ^= (x << c) >> d; else c++; r += x << c; r += (int)x << (c & 15); r -= (int)x << (c & 15); return r ^ (unsigned)x >> c % 32 ^ ~x ^ -x; }
N int vola(int w) { int r = q[vol * w + 1]; if (r) r += q[vol * w + 1]; return r + vol * w; }
N double fp(int i, int w, double *p) { double s = p[i * w + 1]; if (s > 3) s += p[i * w + 1] * 2; else p[i * w + 1] = 4; return s + p[i * w + 1]; }
N long nest(int n, int w) { long t = 0; for (int i = 0; i < n; i++) { long base = (long)i * w * 2; for (int j = 0; j < n; j++) { if (j == i) continue; t += ql[(base + j) & 63] * ((long)i * w * 2); } if (t & 64) w++; t ^= (long)i * w * 2; } return t; }
N unsigned key(unsigned h, int k) { for (int i = 0; i < k; i++) { h = (h << 5) + h + uc[i]; if (h & 1) h ^= (h << 5) + h; h += uc[i] * 7; } return h; }
int main(void) {
    for (int i = 0; i < 400; i++) q[i] = (i * 37 + 11) % 23 - 4; for (int i = 0; i < 64; i++) { ql[i] = i * 1000003L - 77; uc[i] = i * 41; sh[i] = i - 30; }
    for (int i = 0; i < 50; i++) sa[i] = (S){i * 3 % 7, i, -i, {i * 2, i * 5, 9}};
    for (int k = 0; k < 8; k++) { printf("%d ", g1(k + 3, k)); printf("%d ", g2(k, k + 1, 17)); printf("%d ", arm(k, 3, 11, k)); printf("%d ", arm_only(k, 13, k)); printf("%d ", loop(k, 9)); printf("%d ", change(k, 12, k)); printf("%d ", jumps(k, 14, k)); printf("%d ", sw(k, 15, k)); puts(""); }
    double d[200]; for (int i = 0; i < 200; i++) d[i] = i % 7;
    for (int k = 0; k < 6; k++) { printf("%ld ", (long)taken(k, 7)); printf("%ld ", (long)ext(k * -99999999, k * 1000000007u, k * 3 - 4)); printf("%ld ", (long)wrap(k * 70001u, 70003u)); printf("%ld ", (long)shifts(k * 123456789L, k, k & 1)); printf("%ld ", (long)vola(k)); printf("%ld ", (long)fp(k, 5, d)); printf("%ld ", (long)nest(k + 2, k)); printf("%ld ", (long)key(k, 20)); puts(""); }
    printf("%d\n", calls); return 0; }
