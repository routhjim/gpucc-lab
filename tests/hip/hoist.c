/* Hazards for hoisting code out of loops (the loop stage of opt2). Prints one line per case; the
   output must equal that of a gcc build. No undefined behaviour on purpose. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <setjmp.h>

static unsigned long long acc;
static void out(const char* name, long long v) { printf("%-18s %lld\n", name, v); acc = acc * 1000003ull + (unsigned long long)v; }

double A[20][24], B[24][20], C[20][20];
int G[64];
int gi = 7;
volatile int vg = 3;

/* 1. the "invariant" is changed through a pointer that aliases it */
long alias_ptr(int* p, int* q, int n) {
    long s = 0;
    for (int i = 0; i < n; i++) { s += *p * 3 + i; *q = *q + 1; }
    return s;
}
long alias_local(int n) {
    int x = 5; int* p = &x; long s = 0;
    for (int i = 0; i < n; i++) { s += x * 7; *p += i; }
    return s + x;
}
long alias_arr(int n) {
    int a[8]; long s = 0;
    for (int i = 0; i < 8; i++) a[i] = i;
    for (int i = 0; i < n; i++) { s += a[3] * 11; a[i & 7] += 1; }
    return s;
}
/* the row of an array of pointers changes inside the loop */
long alias_rows(int** rows, int n) {
    long s = 0;
    for (int i = 0; i < n; i++) { s += rows[1][i & 3]; if (i == 2) rows[1] = rows[0]; }
    return s;
}

/* 2. a loop that runs zero times: nothing hoisted may fault or change what is visible afterwards */
long zero_trip(int* p, int n, int d) {
    long s = 100;
    for (int i = 0; i < n; i++) s += p[5] + 1000 / d + i;
    return s;
}
long zero_trip_live(int a, int b, int n) {
    long t = a + 1;
    for (int i = 0; i < n; i++) { t = (long)a * b + 17; G[i & 63] = (int)t; }
    return t;
}

/* 3. loops with calls */
__attribute__((noinline)) int bump(int* p) { return (*p)++; }
__attribute__((noinline)) int peek(void) { return gi; }
long calls(int n, int k) {
    long s = 0; int loc = 4;
    for (int i = 0; i < n; i++) {
        s += (long)k * 12345 + loc;        /* k * 12345 is invariant, loc is not: bump() changes it */
        s += bump(&loc) + peek();
        gi += i & 1;
    }
    return s + loc;
}

/* 4. nested loops: what is invariant inside is not invariant outside */
double nest3(int ni, int nj, int nk, double alpha) {
    for (int i = 0; i < ni; i++) {
        for (int j = 0; j < nj; j++) C[i][j] *= 0.5;
        for (int k = 0; k < nk; k++)
            for (int j = 0; j < nj; j++) C[i][j] += alpha * A[i][k] * B[k][j];
    }
    double s = 0;
    for (int i = 0; i < ni; i++) for (int j = 0; j < nj; j++) s += C[i][j] * (i + 2 * j + 1);
    return s;
}
long nest_tri(int n) {
    long s = 0;
    for (int i = 0; i < n; i++)
        for (int j = i; j < n; j++)
            for (int k = 0; k <= i; k++) s += (long)(i * 31 + j) * (k + 1) + G[(i + j + k) & 63];
    return s;
}
/* an outer bound and an inner bound that are both hoisted, with values hoisted in the inner loop too */
long stencil(const int* in, int* o, int w, int h) {
    long s = 0;
    for (int y = 1; y < h - 1; y++)
        for (int x = 1; x < w - 1; x++) {
            o[y * w + x] = in[y * w + x] + in[y * w + x - 1] + in[y * w + x + 1] + in[(y - 1) * w + x] + in[(y + 1) * w + x];
            s += o[y * w + x] * (y + 1);
        }
    return s;
}
long nest4(int n, int a, int b, int c) {
    long s = 0;
    for (int i = 0; i < n - 1; i++)
        for (int j = 0; j < n - 2; j++) {
            for (int k = 0; k < n - 3; k++)
                for (int l = 0; l < 3; l++) s += (long)(i * a + j * b) * (k * c + l) + G[(i * 7 + j * 5 + k * 3 + l) & 63];
            for (int k = n - 3; k > 0; k--) s ^= (long)(i * b - j * c) + k * a;
        }
    return s;
}
/* many invariants at once: more values than registers */
long many(int n, long a, long b, long c, long d, long e, long f) {
    long s = 0;
    for (int i = 0; i < n; i++) {
        s += a * b + i; s ^= b * c - i; s += c * d + (s & 7); s ^= d * e; s += e * f; s ^= f * a + a * c;
        s += (a + b) * (c + d) * (e + f) + G[i & 63] * (a * 3 + b * 5 + c * 7);
    }
    return s;
}
double many_fp(int n, double a, double b, double c, double d) {
    double s = 0;
    for (int i = 0; i < n; i++) { s += a * b + c * d; s -= (a + c) * (b - d) * 0.25; s += A[i % 20][i % 24] * (a * d + 1.5); }
    return s;
}

/* 5. a store to the slot on one path only */
long cond_store(int n, int m) {
    int x = m * 3; long s = 0;
    for (int i = 0; i < n; i++) { s += x * 5 + 1; if ((i & 3) == 3) x = x + i; }
    return s + x;
}
long cond_store2(int n, int* p) {
    long x = 9, y = 2, s = 0;
    for (int i = 0; i < n; i++) { long t = x * y + 4; s += t; if (p[i & 7] > 3) y++; else if (p[i & 7] < 1) break; }
    return s * 10 + y;
}

/* 6. early exits */
int early_ret(const int* p, int n, int key, int mul) {
    for (int i = 0; i < n; i++) { int t = key * mul + 3; if (p[i] == t) return i * 2 + t; }
    return -1;
}
long early_goto(int n, int a, int b) {
    long s = 0; int i, j = 0;
    for (i = 0; i < n; i++) {
        for (j = 0; j < n; j++) { s += (long)a * b + j; if (s > 5000) goto done; }
        s -= i;
    }
done:
    return s * 100 + i * 10 + j;
}
long brk_cont(int n, int a) {
    long s = 0;
    for (int i = 0; i < n; i++) {
        if ((i % 5) == 2) continue;
        if (i > 40) break;
        s += (long)a * 77 + (a << 3) + i;
    }
    return s;
}

/* 7. entered by a jump into the middle; loops made of gotos */
long mid_entry(int n, int a, int b) {
    long s = 0; int i = 0;
    if (a & 1) goto inside;
    for (i = 0; i < n; i++) {
        s += (long)a * b;
inside:
        s += (long)(a + 1) * (b + 2) + i;
    }
    return s;
}
long duff(int n, int a) {
    long s = 0; int i = (n + 3) / 4;
    if (n <= 0) return 0;
    switch (n & 3) {
        case 0: do { s += (long)a * 3 + 1;
        case 3:      s += (long)a * 5 + 2;
        case 2:      s += (long)a * 7 + 3;
        case 1:      s += (long)a * 9 + 4;
                } while (--i > 0);
    }
    return s;
}
long goto_loop(int n, int a, int b) {
    long s = 0; int i = 0;
top:
    if (i >= n) goto end;
    s += (long)a * b + i;
    if (s & 1) goto odd;
    s += 3;
back:
    i++;
    goto top;
odd:
    s += (long)a * 2;
    goto back;
end:
    return s;
}
long overlap(int n, int a) {   /* two backward gotos whose ranges cross */
    long s = 0; int i = 0, j = 0;
l1:
    s += (long)a * 13 + i;
l2:
    s += (long)a * 17 + j;
    if (++i < n) goto l1;
    if (++j < 3) goto l2;
    return s;
}

/* loop counters used as indices: the sign extension must survive wherever the counter can be negative,
   wrap, or change inside the body */
int H[40];
#define HM (H + 20)   /* indices -20 .. 19 are valid */
long ctr_plain(int n) { long s = 0; for (int i = 1; i < n - 1; i++) s += HM[i] * 3 + HM[i + 1] - HM[i - 1] + HM[i - 2]; return s; }
long ctr_neg_start(int n) { long s = 0; for (int i = -7; i < n; i++) s += HM[i] * (i + 9) + HM[i + 1]; return s; }
long ctr_neg_var(int a, int n) { long s = 0; for (int i = a; i < n; i++) s += HM[i] + HM[i - 1] * 2; return s; }
long ctr_step2(int n) { long s = 0; for (int i = 0; i < n; i += 2) s += HM[i] + HM[i + 1] * 5; return s; }
long ctr_down(int n) { long s = 0; for (int i = n - 1; i >= -3; i--) s += HM[i] * 7 + HM[i + 1]; return s; }
long ctr_le(int n) { long s = 0; for (int i = 0; i <= n; i++) s += HM[i] + HM[i - 1]; return s; }
long ctr_body(int n) {
    long s = 0; int fuel = 60;
    for (int i = 0; i < n; i++) { s += HM[i]; if (--fuel < 0) break; if (HM[i] == 4 || (fuel % 9) == 0) i -= 12; if (i < -15) i = 10; s += HM[i + 1]; }
    return s;
}
long ctr_body2(int n) { long s = 0; for (int i = 0; i < n; i++) { s += HM[i]; if ((s & 7) == 3) continue; i++; s += HM[i - 3]; } return s; }
long ctr_uns(unsigned n) { long s = 0; for (unsigned i = 0; i < n; i++) s += HM[(int)(i - 3)] + HM[(int)i]; return s; }
long ctr_char(int n) { long s = 0; for (signed char c = 0; c < n; c++) s += HM[c] + HM[c - 5]; return s; }
long ctr_long(long n) { long s = 0; for (long i = -4; i < n; i++) s += HM[i] ^ HM[i + 1]; return s; }
long ctr_nest(int n) {
    long s = 0;
    for (int i = 0; i < n; i++)
        for (int j = i; j < n; j++) {
            for (int k = j + 1; k < n; k++) s += HM[k] * HM[j - i] + HM[k - 1] + HM[i - 1];
            for (int k = i - 2; k < j; k++) s -= HM[k] + HM[k + 1];
        }
    return s;
}
long ctr_after(int n) { int i; long s = 0; for (i = 0; i < n; i++) { if (HM[i] == 11) break; s += HM[i + 1]; } return s * 100 + i + HM[i - 1]; }
long ctr_big(int lo) {   /* counts up to INT_MAX - 1 */
    long s = 0;
    for (int i = lo; i < 2147483647; i++) s += (i & 15) + HM[(i & 7) - 1];
    return s;
}
long ctr_wrap_uns(unsigned lo) {   /* an unsigned counter that passes 2^31 */
    long s = 0;
    for (unsigned i = lo; i < 2147483660u; i++) s += HM[(int)(i - 2147483648u)] + (long)(int)i;
    return s;
}
long ctr_cmp_other(int n, int m) {   /* the closing test is on another variable */
    long s = 0; int j = 0;
    for (int i = -5; j < m; i++) { s += HM[i] + HM[i + 1]; j += 2; if (i > n) i = -6; }
    return s;
}
long ctr_two(int n) { long s = 0; for (int i = 0, j = -4; i < n; i++, j++) s += HM[i] * HM[j] + HM[j + 1]; return s; }

/* other shapes */
long while_do(int n, int a, int b) {
    long s = 0; int i = n;
    while (i-- > 0) s += (long)a * b + i;
    i = 0;
    do { s ^= (long)(a + 3) * (b - 1) + i; i++; } while (i < n);
    return s;
}
long vol_local(int n) {
    volatile int v = 6; long s = 0;
    for (int i = 0; i < n; i++) { s += v * 3; if (i == 1) v = 8; }
    return s;
}
long vol_global(int n) {
    long s = 0;
    for (int i = 0; i < n; i++) { s += vg * 2; if (i == 2) vg = 10; }
    vg = 3;
    return s;
}
long sw_loop(int n, int a, int b) {
    long s = 0;
    for (int i = 0; i < n; i++) {
        switch (i % 4) {
            case 0: s += (long)a * b; break;
            case 1: s -= (long)a * 3; break;
            case 2: s ^= (long)b * 5 + i; break;
            default: s += i; break;
        }
    }
    return s;
}
long stack_args(int n, long a, long b, long c, long d, long e, long f, long g, long h) {
    long s = 0;
    for (int i = 0; i < n; i++) s += g * h + a * f + (b ^ i) + c * d - e;
    return s;
}
unsigned udiv_inv(unsigned n, unsigned a, unsigned b) {   /* a / b must stay behind the n > 0 guard */
    unsigned s = 1;
    for (unsigned i = 0; i < n; i++) s += a / b + a % b + i;
    return s;
}
long shifts(int n, long a, int sh) {
    long s = 0;
    for (int i = 0; i < n; i++) s += (a << sh) + (a >> (sh + 1)) + ((unsigned long)a >> 3) + i;
    return s;
}
long flags_live(int n, int a, int b) {
    long s = 0;
    for (int i = 0; i < n; i++) { int t = a - b; if (t < 0) s += i; else s += (long)t * 3; s += (a + b == 9) ? 2 : 5; }
    return s;
}
long memfn(int n) {
    char buf[32]; long s = 0;
    memset(buf, 1, sizeof buf);
    for (int i = 0; i < n; i++) { s += buf[7] * 3 + buf[i & 31]; memset(buf + (i & 7), i & 15, 4); }
    return s;
}
struct P { int a, b; long c; double d; };
double structs(struct P* p, int n) {
    double s = 0;
    for (int i = 0; i < n; i++) { s += p->a * p->b + p->c * 2 + p->d * 0.5; if (i == 3) p->a++; }
    return s;
}
long inner_changes_outer(int n) {
    long s = 0;
    for (int i = 0; i < n; i++) {
        int base = i * 100;
        for (int j = 0; j < 4; j++) { s += base + j; if (j == 2) base += 7; }
    }
    return s;
}
static jmp_buf jb;
__attribute__((noinline)) void thrower(int i) { if (i == 3) longjmp(jb, 1); }
long sj(int n, int a) {
    volatile long s = 0;
    if (setjmp(jb) == 0) { for (int i = 0; i < n; i++) { s += (long)a * 21 + i; thrower(i); } }
    return s;
}

int main(void) {
    for (int i = 0; i < 20; i++) for (int j = 0; j < 24; j++) { A[i][j] = (i * 7 + j * 3) % 11 * 0.25; B[j][i] = (i + j * 5) % 13 * 0.5; }
    for (int i = 0; i < 20; i++) for (int j = 0; j < 20; j++) C[i][j] = (i * j) % 7;
    for (int i = 0; i < 64; i++) G[i] = (i * 37) % 23 - 5;
    int x = 3, y = 4;
    out("alias_ptr same", alias_ptr(&x, &x, 9));
    out("alias_ptr diff", alias_ptr(&x, &y, 9));
    out("alias_local", alias_local(10));
    out("alias_arr", alias_arr(40));
    { int r0[4] = {1, 2, 3, 4}, r1[4] = {10, 20, 30, 40}; int* rows[2] = {r0, r1}; out("alias_rows", alias_rows(rows, 9)); }
    out("zero_trip 0", zero_trip(NULL, 0, 0));
    out("zero_trip neg", zero_trip(NULL, -3, 0));
    out("zero_trip 5", zero_trip(G, 5, 7));
    out("zero_trip_live 0", zero_trip_live(3, 4, 0));
    out("zero_trip_live 3", zero_trip_live(3, 4, 3));
    out("calls", calls(12, 9));
    out("nest3", (long long)(nest3(20, 20, 24, 1.5) * 16));
    out("nest3 zero", (long long)(nest3(20, 0, 24, 1.5) * 16));
    out("nest3 zero2", (long long)(nest3(3, 20, 0, 2.5) * 16));
    out("nest_tri", nest_tri(13));
    { int in[12 * 9], o[12 * 9]; for (int i = 0; i < 12 * 9; i++) { in[i] = (i * 29) % 17 - 3; o[i] = 0; }
      out("stencil", stencil(in, o, 12, 9)); out("stencil thin", stencil(in, o, 2, 9) + stencil(in, o, 12, 2)); }
    out("nest4", nest4(9, 3, 5, 7)); out("nest4 small", nest4(3, 3, 5, 7) + nest4(1, 1, 1, 1));
    out("many", many(50, 3, -5, 7, 11, -13, 17));
    out("many 0", many(0, 3, -5, 7, 11, -13, 17));
    out("many_fp", (long long)(many_fp(60, 1.25, -2.5, 3.75, 0.5) * 64));
    out("cond_store", cond_store(30, 4));
    { int p[8] = {5, 6, 2, 9, 4, 4, 8, 0}; out("cond_store2", cond_store2(20, p)); }
    { int p[6] = {1, 2, 45, 4, 5, 6}; out("early_ret hit", early_ret(p, 6, 6, 7)); out("early_ret miss", early_ret(p, 6, 1, 1)); out("early_ret none", early_ret(p, 0, 6, 7)); }
    out("early_goto", early_goto(30, 12, 9));
    out("early_goto small", early_goto(3, 2, 2));
    out("brk_cont", brk_cont(100, 6));
    out("mid_entry odd", mid_entry(9, 5, 4));
    out("mid_entry even", mid_entry(9, 6, 4));
    out("mid_entry zero", mid_entry(0, 5, 4));
    for (int n = 0; n < 7; n++) out("duff", duff(n, 3 + n));
    out("goto_loop", goto_loop(25, 3, 5));
    out("overlap", overlap(6, 4));
    for (int i = 0; i < 40; i++) H[i] = (i * 13) % 19 - 6;
    out("ctr_plain", ctr_plain(19)); out("ctr_plain 0", ctr_plain(0) + ctr_plain(2));
    out("ctr_neg_start", ctr_neg_start(15)); out("ctr_neg_var", ctr_neg_var(-12, 9) + ctr_neg_var(3, 3));
    out("ctr_step2", ctr_step2(17)); out("ctr_down", ctr_down(18)); out("ctr_le", ctr_le(18));
    out("ctr_body", ctr_body(14)); out("ctr_body2", ctr_body2(16));
    out("ctr_uns", ctr_uns(17)); out("ctr_char", ctr_char(15)); out("ctr_long", ctr_long(12));
    out("ctr_nest", ctr_nest(13)); out("ctr_after", ctr_after(18)); out("ctr_after none", ctr_after(3));
    out("ctr_big", ctr_big(2147483600)); out("ctr_wrap_uns", ctr_wrap_uns(2147483640u));
    out("ctr_cmp_other", ctr_cmp_other(9, 30)); out("ctr_two", ctr_two(16));
    out("while_do", while_do(17, 5, 6));
    out("vol_local", vol_local(6));
    out("vol_global", vol_global(7));
    out("sw_loop", sw_loop(23, 4, 9));
    out("stack_args", stack_args(15, 1, 2, 3, 4, 5, 6, 7, 8));
    out("udiv_inv 0", udiv_inv(0, 5, 0));
    out("udiv_inv 9", udiv_inv(9, 50, 7));
    out("shifts", shifts(20, 0x123456789LL, 5));
    out("flags_live", flags_live(11, 4, 5) + flags_live(11, 7, 2));
    out("memfn", memfn(40));
    { struct P p = {3, 4, 5, 2.5}; out("structs", (long long)(structs(&p, 8) * 4)); }
    out("inner_changes", inner_changes_outer(9));
    out("setjmp", sj(10, 4));
    printf("total %llu\n", acc);
    return 0;
}
