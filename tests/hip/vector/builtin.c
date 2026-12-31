// The vector builtin used directly: `__builtin_gpucc_vec(insn, L, d, s1, s2, imm [, expr])`.
// Compiled with -include of the VI_* numbers (enc_check defs). The scalar reference is in the same
// file, so the test is self-checking: prints one line per case and "builtin OK" at the end.
#include <stdio.h>
#include <stdint.h>
#include <string.h>

#define V(...) __builtin_gpucc_vec(__VA_ARGS__)

static float  fa[64], fb[64], fc[64], fr[64];
static double da[64], db[64], dr[64];
static int32_t ia[64], ib[64], ir_[64];
static int64_t qa[64], qr[64];
static uint8_t ba[64], br[64];

__attribute__((noinline)) static void saxpy_v(float* y, const float* x, float a, long n) {
    long i = 0;
    V(VI_BCAST, 1, 8, 0, 0, VK_F32, a);
    for (; i + 8 <= n; i += 8) {
        V(VI_VMOVUPS_LD, 1, 0, 0, 0, 0, &x[i]);
        V(VI_VMULPS, 1, 0, 8, 0, 0);
        V(VI_VADDPS, 1, 0, 0, 0, 0, &y[i]);
        V(VI_VMOVUPS_ST, 1, 0, 0, 0, 0, &y[i]);
    }
    V(VI_VZEROUPPER, 0, 0, 0, 0, 0);
    for (; i < n; i++) y[i] = a * x[i] + y[i];
}
__attribute__((noinline)) static void daxpy_v(double* y, const double* x, double a, long n) {
    long i = 0;
    V(VI_BCAST, 1, 9, 0, 0, VK_F64, a);
    for (; i + 4 <= n; i += 4) {
        V(VI_VMOVUPD_LD, 1, 1, 0, 0, 0, &x[i]);
        V(VI_VMULPD, 1, 1, 9, 1, 0);
        V(VI_VADDPD, 1, 1, 1, 0, 0, &y[i]);
        V(VI_VMOVUPD_ST, 1, 0, 1, 0, 0, &y[i]);
    }
    V(VI_VZEROUPPER, 0, 0, 0, 0, 0);
    for (; i < n; i++) y[i] = a * x[i] + y[i];
}
__attribute__((noinline)) static int32_t isum_v(const int32_t* a, int k, long n) {
    long i = 0; int32_t s = 0;
    V(VI_VPXOR, 1, 10, 10, 10, 0);
    V(VI_BCAST, 1, 11, 0, 0, VK_I32, k);
    for (; i + 8 <= n; i += 8) {
        V(VI_VPMULLD, 1, 0, 11, 0, 0, &a[i]);
        V(VI_VPADDD, 1, 10, 10, 0, 0);
    }
    V(VI_VEXTRACTI128, 1, 0, 10, 0, 1);      // xmm0 = high half
    V(VI_VPADDD, 0, 0, 0, 10, 0);
    V(VI_VPSHUFD, 0, 1, 0, 0, 0xEE);
    V(VI_VPADDD, 0, 0, 0, 1, 0);
    V(VI_VPSHUFD, 0, 1, 0, 0, 0x55);
    V(VI_VPADDD, 0, 0, 0, 1, 0);
    s += V(VI_OUT, 0, 0, 0, 0, VK_I32);
    V(VI_VZEROUPPER, 0, 0, 0, 0, 0);
    for (; i < n; i++) s += a[i] * k;
    return s;
}
__attribute__((noinline)) static int64_t qsum_v(const int32_t* a, long n) {   // widening sum
    long i = 0; int64_t s = 0;
    V(VI_VPXOR, 1, 12, 12, 12, 0);
    for (; i + 4 <= n; i += 4) {
        V(VI_VPMOVSXDQ, 1, 2, 0, 0, 0, &a[i]);
        V(VI_VPADDQ, 1, 12, 12, 2, 0);
    }
    V(VI_VEXTRACTI128, 1, 0, 12, 0, 1);
    V(VI_VPADDQ, 0, 0, 0, 12, 0);
    V(VI_VPSHUFD, 0, 1, 0, 0, 0xEE);
    V(VI_VPADDQ, 0, 0, 0, 1, 0);
    s += V(VI_OUT, 0, 0, 0, 0, VK_I64);
    V(VI_VZEROUPPER, 0, 0, 0, 0, 0);
    for (; i < n; i++) s += a[i];
    return s;
}
__attribute__((noinline)) static double dsum_v(const double* a, long n) {   // returns lane sums in a fixed order
    long i = 0; double s = 0;
    V(VI_VXORPD, 1, 13, 13, 13, 0);
    for (; i + 4 <= n; i += 4) V(VI_VADDPD, 1, 13, 13, 0, 0, &a[i]);
    V(VI_VEXTRACTF128, 1, 0, 13, 0, 1);
    V(VI_VADDPD, 0, 0, 0, 13, 0);
    V(VI_VUNPCKHPD, 0, 1, 0, 0, 0);
    V(VI_VADDSD, 0, 0, 0, 1, 0);
    s = V(VI_OUT, 0, 0, 0, 0, VK_F64);
    V(VI_VZEROUPPER, 0, 0, 0, 0, 0);
    for (; i < n; i++) s += a[i];
    return s;
}
__attribute__((noinline)) static void bytes_v(uint8_t* d, const uint8_t* s, int add, long n) {
    long i = 0;
    V(VI_BCAST, 1, 14, 0, 0, VK_U8, add);
    for (; i + 32 <= n; i += 32) {
        V(VI_VMOVDQU_LD, 1, 3, 0, 0, 0, &s[i]);
        V(VI_VPADDB, 1, 3, 3, 14, 0);
        V(VI_VMOVDQU_ST, 1, 0, 3, 0, 0, &d[i]);
    }
    V(VI_VZEROUPPER, 0, 0, 0, 0, 0);
    for (; i < n; i++) d[i] = (uint8_t)(s[i] + add);
}
__attribute__((noinline)) static int count_v(const int32_t* a, int lo, long n) {   // count of a[i] > lo
    long i = 0; int c = 0;
    V(VI_VPXOR, 1, 15, 15, 15, 0);
    V(VI_BCAST, 1, 9, 0, 0, VK_I32, lo);
    for (; i + 8 <= n; i += 8) {
        V(VI_VMOVDQU_LD, 1, 4, 0, 0, 0, &a[i]);
        V(VI_VPCMPGTD, 1, 4, 4, 9, 0);
        V(VI_VPSUBD, 1, 15, 15, 4, 0);
    }
    V(VI_VEXTRACTI128, 1, 0, 15, 0, 1);
    V(VI_VPADDD, 0, 0, 0, 15, 0);
    V(VI_VPSHUFD, 0, 1, 0, 0, 0xEE);
    V(VI_VPADDD, 0, 0, 0, 1, 0);
    V(VI_VPSHUFD, 0, 1, 0, 0, 0x55);
    V(VI_VPADDD, 0, 0, 0, 1, 0);
    c += V(VI_OUT, 0, 0, 0, 0, VK_I32);
    V(VI_VZEROUPPER, 0, 0, 0, 0, 0);
    for (; i < n; i++) if (a[i] > lo) c++;
    return c;
}

// ---- VI_ISREG: the constant 1 only when every name is an automatic scalar whose address the function never takes ----
#define ISREG(...) __builtin_gpucc_vec(VI_ISREG, 0, 0, 0, 0, 0, __VA_ARGS__)
static int ir_g;
struct ir_s { int m; };
static void ir_sink(void* p) { (void)p; }
static inline int ir_id(int v) { return v; }
// an old-style definition; the block inside stands behind a `;`
__attribute__((noinline)) static int isreg_kr(a, n, p) int a; long n; double* p; { int z = 0; ir_sink(&z); ir_id(a); { return ISREG(a, n, p) * 2 + ISREG(z); } }
__attribute__((noinline)) static int isreg_checks(int a, int b, double* p, double A[4][4]) {
    int x = 1, y = 2, z = 3, w = 4, v = 5, arr[3] = {0}; static int st; long q = 5; double d = 1.0; struct ir_s s = {0};
    int bad = 0;
#define EXPECT(val, ...) if (ISREG(__VA_ARGS__) != (val)) { printf("isreg %s: expected %d\n", #__VA_ARGS__, val); bad = 1; }
    EXPECT(1, a) EXPECT(1, a, b, p, A) EXPECT(0, ir_g) EXPECT(0, st) EXPECT(0, arr) EXPECT(0, s)
    EXPECT(0, x) EXPECT(0, y) EXPECT(1, z) EXPECT(1, w) EXPECT(1, q) EXPECT(1, d, a) EXPECT(0, nosuch) EXPECT(0, a, x)
    // in an argument of an inlined call the code generator's cursor ends at the argument: `&v` stands behind it
    if (ir_id(({ int r_ = ISREG(v); r_; }))) { printf("isreg v in an argument: expected 0\n"); bad = 1; }
    if (ISREG(ir_g) && a > 0) bad = 1;      // as part of a condition
    if (!(ISREG(a) && a > 0)) bad = 1;
    { int w2 = 7; EXPECT(0, w2) ir_sink(&w2); }
    { int qq = a; ir_sink(&qq); ir_id(a); { EXPECT(0, qq) } }   // a block behind `call(name);` is not an old-style function body
    ir_sink(&x); ir_sink((char*)&y); ir_sink(&v);
    return bad + 0 * ((z & w) + (int)((x >> 1) & q) + (int)p[0] + (int)A[1][1] + (int)d + s.m + st + arr[0]);
}

int main(void) {
    int bad = 0;
    for (int i = 0; i < 64; i++) {
        fa[i] = i * 0.37f - 3; fb[i] = 100 - i * 1.25f; da[i] = i * 0.11 - 2; db[i] = 7 - i * 0.5;
        ia[i] = i * 977 - 20000; ib[i] = 31 - i; qa[i] = (int64_t)i << 33; ba[i] = (uint8_t)(i * 5);
    }
    for (int n = 0; n <= 64; n += (n < 10 ? 1 : 9)) {
        memcpy(fc, fb, sizeof fc); memcpy(fr, fb, sizeof fr);
        saxpy_v(fc, fa, 1.5f, n);
        for (int i = 0; i < n; i++) fr[i] = 1.5f * fa[i] + fr[i];
        if (memcmp(fc, fr, sizeof fc)) { printf("saxpy n=%d FAIL\n", n); bad = 1; }
        double dc[64]; memcpy(dc, db, sizeof dc); memcpy(dr, db, sizeof dr);
        daxpy_v(dc, da, -0.75, n);
        for (int i = 0; i < n; i++) dr[i] = -0.75 * da[i] + dr[i];
        if (memcmp(dc, dr, sizeof dc)) { printf("daxpy n=%d FAIL\n", n); bad = 1; }
        int32_t s = 0; for (int i = 0; i < n; i++) s += ia[i] * 13;
        if (isum_v(ia, 13, n) != s) { printf("isum n=%d FAIL\n", n); bad = 1; }
        int64_t q = 0; for (int i = 0; i < n; i++) q += ia[i];
        if (qsum_v(ia, n) != q) { printf("qsum n=%d FAIL\n", n); bad = 1; }
        // the same association as the vector code: four lane sums, (l0 + l2) + (l1 + l3), then the tail
        double l[4] = {0, 0, 0, 0}; int nv = n & ~3;
        for (int i = 0; i < nv; i++) l[i & 3] += da[i];
        double ds = (l[0] + l[2]) + (l[1] + l[3]);
        for (int i = nv; i < n; i++) ds += da[i];
        if (dsum_v(da, n) != ds) { printf("dsum n=%d FAIL %a %a\n", n, dsum_v(da, n), ds); bad = 1; }
        uint8_t bc[64]; memset(bc, 0, 64); memset(br, 0, 64);
        bytes_v(bc, ba, 77, n);
        for (int i = 0; i < n; i++) br[i] = (uint8_t)(ba[i] + 77);
        if (memcmp(bc, br, 64)) { printf("bytes n=%d FAIL\n", n); bad = 1; }
        int c = 0; for (int i = 0; i < n; i++) if (ia[i] > 5000) c++;
        if (count_v(ia, 5000, n) != c) { printf("count n=%d FAIL\n", n); bad = 1; }
    }
    { double p1[1] = {0}; double A4[4][4] = {{0}}; if (isreg_checks(1, 2, p1, A4)) bad = 1; 
      if (isreg_kr(1, 2L, p1) != 2) { printf("isreg in an old-style function: %d\n", isreg_kr(1, 2L, p1)); bad = 1; } }
    printf(bad ? "builtin FAILED\n" : "builtin OK\n");
    return bad;
}
