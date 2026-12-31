// A shift by a variable count may rewrite EFLAGS or leave them alone (count 0). The optimizer models
// that as "neither a use nor a definition" (O2P_MAYFLAGS in src/gpu_ir_opt2.cuh), so every rewrite that
// lets a branch, setcc or cmov read flags an earlier op left behind has to stop at such a shift, and
// every rewrite that moves such a shift has to count it as a flag writer. Each function below puts a
// variable shift where one of those rewrites could go wrong; the counts include 0, where the old flags
// survive, and non-zero values, where they do not. Output is compared with gcc's (tests/hip/regress.sh,
// plain and under -fprofile, where a counter increment sits next to each of these statements).
#include <stdio.h>

// --- a materialised compare, a shift, then a branch / cmov / setcc on the boolean ---
int b_shl(int a, int b, unsigned x, int s) { int c = a < b; x <<= s; if (c) return (int)(x + 1u); return (int)(x - 1u); }
int b_shr(int a, int b, unsigned x, int s) { int c = a < b; x >>= s; if (c) return (int)(x + 1u); return (int)(x - 1u); }
long b_sar(long a, long b, long x, int s) { int c = a >= b; x >>= s; if (!c) return x ^ 3; return x | 64; }
long b_shl64(long a, long b, unsigned long x, int s) { int c = a == b; x <<= s; if (c) return (long)x; return (long)~x; }
int b_cmov(int a, int b, unsigned x, int s, int y) { int c = a < b; x <<= s; return c ? (int)x : y; }
long b_cmov64(long a, long b, unsigned long x, int s, long y) { int c = a > b; x >>= s; return c ? y : (long)x; }
int b_set(int a, int b, unsigned x, int s) { int c = a <= b; x <<= s; unsigned d = !c; return (int)(d + x); }
int b_two(int a, int b, unsigned x, int s, int t) { int c = a != b; x <<= s; x >>= t; if (c) x += 5u; return (int)x; }
// the boolean in a register of its own from the start
int b_reg(int a, int b, unsigned x, int s) {
    register int c = a < b;
    register unsigned v = x << s;
    if (c) v ^= 0x55u;
    return (int)v;
}
// both kinds of reader after one shift
int b_both(int a, int b, unsigned x, int s, int y) { int c = a < b; x >>= s; unsigned r = c ? (unsigned)y : 3u; if (!c) r += x; return (int)r; }

// --- the result of an add / sub / and / xor, a shift, then a test of that result ---
int r_add(int a, int b, unsigned x, int s) { int v = a + b; x <<= s; if (v) return (int)x; return (int)(0u - x); }
long r_sub(long a, long b, unsigned long x, int s) { long v = a - b; x >>= s; if (v == 0) return (long)(x + 1ul); return (long)x; }
int r_and(int a, int b, unsigned x, int s) { int v = a & b; x <<= s; return v ? (int)x : 9; }
int r_xor(unsigned a, unsigned b, int x, int s) { unsigned v = a ^ b; x >>= s; if (!v) x ^= 1; return x; }
int r_neg(int a, unsigned x, int s) { int v = -a; x <<= s; if (v) return (int)(x | 1u); return (int)x; }

// --- a shift whose own result is tested: its flags are not the flags of a compare with 0 for count 0 ---
int s_self(int a, int b, unsigned x, int s) { int v = a - b; unsigned y = x << s; if (v > 0) return (int)y; if (y) return 2; return 3; }
int s_zero(int a, unsigned x, int s) { unsigned y = x >> s; int c = a < 0; if (y == 0) return c ? 10 : 20; return c ? 30 : 40; }

// --- a zero that may be loaded with `xor` (which writes flags) next to the shift ---
int z_xor(int a, int b, unsigned x, int s) { int c = a < b; unsigned z = 0; x <<= s; if (c) z = x; return (int)(z + (x >> 1)); }

// --- an add whose flags a later test could reuse is folded into an `lea` by another rewrite ---
long sink[2];
long d_add(long a, long b) { long t = a * b; long y = t; long d = t + 8; sink[0] = d; if (y) return 1; return 2; }
long d_inc(long a) { long t = a; long y = t; t += 8; long d = t; sink[1] = d; if (y) return 31; return 32; }

// --- loops: an invariant variable shift may be moved in front of the loop; a zero-trip loop must not notice ---
typedef unsigned long ul;
ul l_inv(const long* p, int n, ul x, int s) { ul sum = 0; for (int i = 0; i < n; i++) sum += (ul)p[i] ^ (x << s); return sum; }
ul l_invu(const long* p, int n, ul x, unsigned s) { ul sum = 0; for (int i = 0; i < n; i++) sum += (ul)p[i] ^ (x << s); return sum; }
ul l_invl(const long* p, long n, long x, long s) { ul sum = 0; for (long i = 0; i < n; i++) { if (p[i] < 0) continue; sum += (ul)p[i] + (ul)(x >> s); } return sum; }
ul l_inv2(const long* p, int n, ul x, int s, int t) {
    ul sum = 0;
    for (int i = 0; i < n; i++) { ul k = (x << s) + (x >> t); if (p[i] & 1) sum += k; else sum -= k >> 1; }
    return sum;
}
unsigned l_cmp(const unsigned* p, int n, unsigned x, unsigned s, int lim) {
    unsigned acc = 0;
    for (int i = 0; i < n; i++) { int c = (int)p[i] < lim; unsigned m = x << s; if (c) acc += m; else acc ^= p[i]; }
    return acc;
}
ul l_nest(const long* p, int n, int m, ul x, long s) {
    ul sum = 0;
    for (int i = 0; i < n; i++) for (int j = 0; j < m; j++) { ul k = (x + (ul)i) << s; sum += ((ul)p[j] > k) ? k : (ul)p[j]; }
    return sum;
}
// do-while: the loop top is reached by falling in, with whatever the flags are
ul l_do(const long* p, int n, ul x, long s) { ul sum = 0; int i = 0; if (n <= 0) return 1; do { sum += (ul)p[i] + (x >> s); } while (++i < n); return sum; }

// --- a switch through a jump table with a shifted selector and a boolean computed before it ---
int j_tab(int a, int b, unsigned x, int s) {
    int c = a < b; unsigned k = (x >> s) & 7u; int r;
    switch (k) { case 0: r = 11; break; case 1: r = 22; break; case 2: r = 33; break; case 3: r = 44; break;
                 case 4: r = 55; break; case 5: r = 66; break; case 6: r = 77; break; default: r = 88; break; }
    if (c) r = -r;
    return r;
}

static const int A[] = {-7, -1, 0, 1, 2, 9}, S[] = {0, 1, 5, 31, 0, 13};
static const unsigned X[] = {0u, 1u, 0x80000000u, 0x12345678u, 0xFFFFFFFFu, 6u};
int main(void) {
    long p[8] = {3, -5, 8, 13, -21, 34, 55, -89}; unsigned q[8] = {1, 200, 3, 4000, 5, 60000, 7, 8};
    unsigned long h[40] = {0}; int nh = 0;
    for (int ia = 0; ia < 6; ia++) for (int ib = 0; ib < 6; ib++) for (int ix = 0; ix < 6; ix++) for (int is = 0; is < 6; is++) {
        int a = A[ia], b = A[ib], s = S[is]; unsigned x = X[ix]; unsigned long xl = ((unsigned long)x << 21) ^ x; int k = 0;
#define H(v) h[k] = h[k] * 1000003ul + (unsigned long)(long)(v), k++
        H(b_shl(a, b, x, s)); H(b_shr(a, b, x, s)); H(b_sar(a, b, (long)xl, s + 7)); H(b_shl64(a, b, xl, s * 2));
        H(b_cmov(a, b, x, s, 77)); H(b_cmov64(a, b, xl, s, -4)); H(b_set(a, b, x, s)); H(b_two(a, b, x, s, S[ia]));
        H(b_reg(a, b, x, s)); H(b_both(a, b, x, s, 41));
        H(r_add(a, b, x, s)); H(r_sub(a, b, xl, s)); H(r_and(a, b, x, s)); H(r_xor((unsigned)a, (unsigned)b, (int)x, s)); H(r_neg(a, x, s));
        H(s_self(a, b, x, s)); H(s_zero(a, x, s)); H(z_xor(a, b, x, s));
        H(l_inv(p, ib, xl, s)); H(l_invu(p, ib, xl, (unsigned)s)); H(l_invl(p, ib + 1, (long)xl, s)); H(l_inv2(p, ib + 2, xl, s, S[ia]));
        H(l_cmp(q, ib + 1, x, (unsigned)s, a * 100)); H(l_nest(p, ia, ib, xl, s)); H(l_do(p, ib, xl, s)); H(j_tab(a, b, x, s)); H(d_add(a, b - a) + (sink[0] & 255)); H(d_inc(a + b) ^ sink[1]);
        nh = k;
    }
    for (int k = 0; k < nh; k++) printf("f%02d %016lx\n", k, h[k]);
    return 0;
}
