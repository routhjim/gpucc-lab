// Loop vectoriser: every recognised form x element type x trip count x start alignment x overlap.
// Prints one line per kernel: name and a hash over all results (and the bytes around the destination).
// The hash must be the same from gcc, gpucc, and gpucc -fvectorize: integer results and element-wise
// floating-point results are bit-identical by design. Reductions over floating point are in
// fpred.c (they need -fvectorize-fp-reassoc and a tolerance).
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stddef.h>

#define NI __attribute__((noinline)) static
typedef uint64_t u64;

// ---- maps: d[i] = f(a[i], b[i]) ----
#define MAP(name, TD, TA, TB, EXPR) \
    NI void name(TD* d, const TA* a, const TB* b, int n) { for (int i = 0; i < n; i++) d[i] = EXPR; }

MAP(add_i32, int32_t, int32_t, int32_t, a[i] + b[i])
MAP(sub_u32, uint32_t, uint32_t, uint32_t, a[i] - b[i])
MAP(mul_i32, int32_t, int32_t, int32_t, a[i] * b[i])
MAP(lin_i32, int32_t, int32_t, int32_t, a[i] * 3 + b[i] - 7)
MAP(bits_u32, uint32_t, uint32_t, uint32_t, (a[i] & b[i]) | (a[i] ^ 0x55aa55aau))
MAP(shl_u32, uint32_t, uint32_t, uint32_t, (a[i] << 5) ^ (b[i] >> 3))
MAP(sar_i32, int32_t, int32_t, int32_t, (a[i] >> 4) + (b[i] << 1))
MAP(neg_i32, int32_t, int32_t, int32_t, -a[i] + ~b[i])
MAP(add_i64, int64_t, int64_t, int64_t, a[i] + b[i] - 3)
MAP(bits_u64, uint64_t, uint64_t, uint64_t, (a[i] ^ b[i]) + (a[i] << 7) + (b[i] >> 9))
MAP(wide_i64, int64_t, int32_t, int32_t, (int64_t)a[i] * b[i])
MAP(widen_u64, uint64_t, uint32_t, uint32_t, (uint64_t)a[i] + b[i])
MAP(add_f32, float, float, float, a[i] + b[i])
MAP(mix_f32, float, float, float, a[i] * 0.5f - b[i] / 3.0f)
MAP(neg_f32, float, float, float, -a[i] * b[i])
MAP(add_f64, double, double, double, a[i] + b[i] * 2.0)
MAP(div_f64, double, double, double, a[i] / (b[i] + 1.5))
MAP(f2d, double, float, float, a[i] * 2.0 + b[i])
MAP(d2f, float, double, double, a[i] + b[i])
MAP(i2f, float, int32_t, int32_t, (float)a[i] + b[i] * 0.25f)
MAP(i2d, double, int32_t, int32_t, a[i] * 0.5 + b[i])
MAP(sel_i32, int32_t, int32_t, int32_t, a[i] > b[i] ? a[i] : b[i])
MAP(sel_u32, uint32_t, uint32_t, uint32_t, a[i] < b[i] ? a[i] : b[i] + 1)
MAP(sel_f32, float, float, float, a[i] >= b[i] ? a[i] : b[i])
MAP(sel_f64, double, double, double, a[i] != b[i] ? a[i] - b[i] : 1.0)
MAP(clamp_i32, int32_t, int32_t, int32_t, a[i] > 1000 ? 1000 : a[i] < -1000 ? -1000 : a[i])
MAP(and_cond, int32_t, int32_t, int32_t, a[i] + b[i] > 0 && (a[i] > 5 || b[i] < -5 || a[i] == b[i]) ? a[i] : 0)
MAP(copy_u8, uint8_t, uint8_t, uint8_t, a[i])
MAP(add_u8, uint8_t, uint8_t, uint8_t, a[i] + b[i])
MAP(scale_u8, uint8_t, uint8_t, uint8_t, (uint8_t)((a[i] * 77 + b[i] * 150) >> 8))
MAP(sat_u8, uint8_t, uint8_t, uint8_t, (uint8_t)(a[i] + b[i] > 255 ? 255 : a[i] + b[i]))
MAP(add_i8, int8_t, int8_t, int8_t, a[i] - b[i])
MAP(add_u16, uint16_t, uint16_t, uint16_t, a[i] + b[i] * 3)
MAP(sar_i16, int16_t, int16_t, int16_t, (int16_t)((a[i] * b[i]) >> 3))
MAP(u8_to_i32, int32_t, uint8_t, uint8_t, a[i] * 257 - b[i])
MAP(i16_to_i32, int32_t, int16_t, int16_t, a[i] * b[i])
MAP(u8_to_i64, int64_t, uint8_t, uint8_t, (int64_t)a[i] - b[i])
MAP(i32_to_u8, uint8_t, int32_t, int32_t, a[i] + b[i])
MAP(i32_to_u16, uint16_t, int32_t, int32_t, a[i] ^ b[i])
#define MAPS(X) X(add_i32, int32_t, int32_t, int32_t) X(sub_u32, uint32_t, uint32_t, uint32_t) X(mul_i32, int32_t, int32_t, int32_t) \
    X(lin_i32, int32_t, int32_t, int32_t) X(bits_u32, uint32_t, uint32_t, uint32_t) X(shl_u32, uint32_t, uint32_t, uint32_t) \
    X(sar_i32, int32_t, int32_t, int32_t) X(neg_i32, int32_t, int32_t, int32_t) X(add_i64, int64_t, int64_t, int64_t) \
    X(bits_u64, uint64_t, uint64_t, uint64_t) X(wide_i64, int64_t, int32_t, int32_t) X(widen_u64, uint64_t, uint32_t, uint32_t) \
    X(add_f32, float, float, float) X(mix_f32, float, float, float) X(neg_f32, float, float, float) X(add_f64, double, double, double) \
    X(div_f64, double, double, double) X(f2d, double, float, float) X(d2f, float, double, double) X(i2f, float, int32_t, int32_t) \
    X(i2d, double, int32_t, int32_t) X(sel_i32, int32_t, int32_t, int32_t) X(sel_u32, uint32_t, uint32_t, uint32_t) \
    X(sel_f32, float, float, float) X(sel_f64, double, double, double) X(clamp_i32, int32_t, int32_t, int32_t) \
    X(and_cond, int32_t, int32_t, int32_t) X(copy_u8, uint8_t, uint8_t, uint8_t) X(add_u8, uint8_t, uint8_t, uint8_t) \
    X(scale_u8, uint8_t, uint8_t, uint8_t) X(sat_u8, uint8_t, uint8_t, uint8_t) X(add_i8, int8_t, int8_t, int8_t) \
    X(add_u16, uint16_t, uint16_t, uint16_t) X(sar_i16, int16_t, int16_t, int16_t) X(u8_to_i32, int32_t, uint8_t, uint8_t) \
    X(i16_to_i32, int32_t, int16_t, int16_t) X(u8_to_i64, int64_t, uint8_t, uint8_t) X(i32_to_u8, uint8_t, int32_t, int32_t) \
    X(i32_to_u16, uint16_t, int32_t, int32_t)

// ---- reductions: r = fold(a[i], b[i]) ----
#define RED(name, TR, TA, TB, INIT, STMT) \
    NI u64 name(const TA* a, const TB* b, int n) { TR s = INIT; for (int i = 0; i < n; i++) STMT; return (u64)s; }

RED(sum_i32, int32_t, int32_t, int32_t, 5, s += a[i])
RED(sum_u32, uint32_t, uint32_t, uint32_t, 0, s += a[i] + b[i])
RED(sum_i64, int64_t, int64_t, int64_t, -9, s += a[i])
RED(sum_u64, uint64_t, uint64_t, uint64_t, 0, s = s + (a[i] ^ b[i]))
RED(wsum_u32, uint64_t, uint32_t, uint32_t, 0, s += a[i])
RED(wsum_i32, int64_t, int32_t, int32_t, 0, s += a[i])
RED(wsum_u8, uint32_t, uint8_t, uint8_t, 0, s += a[i])
RED(wsum_i16, int64_t, int16_t, int16_t, 0, s += a[i])
RED(wsum_u8q, uint64_t, uint8_t, uint8_t, 7, s += a[i] * b[i])
RED(dot_i32, int32_t, int32_t, int32_t, 0, s += a[i] * b[i])
RED(dot_wide, int64_t, int32_t, int32_t, 0, s += (int64_t)a[i] * b[i])
RED(dot_uwide, uint64_t, uint32_t, uint32_t, 0, s += (uint64_t)a[i] * b[i])
RED(sub_i32, int32_t, int32_t, int32_t, 100, s -= a[i] ^ b[i])
RED(or_u32, uint32_t, uint32_t, uint32_t, 0, s |= a[i] & b[i])
RED(xor_u64, uint64_t, uint64_t, uint64_t, 1, s ^= a[i] + b[i])
RED(and_u32, uint32_t, uint32_t, uint32_t, 0xffffffffu, s &= a[i] | b[i])
RED(cnt_i32, int, int32_t, int32_t, 0, if (b[i] > a[i] && a[i] >= -500 && a[i] < b[i] + 9) s++)
RED(cnt_u32, int, uint32_t, uint32_t, 3, if (a[i] > b[i]) s++)
RED(cnt_ule, unsigned, uint32_t, uint32_t, 0, if (a[i] <= b[i] || a[i] >= 0xf0000000u) s += 1)
RED(cnt_f32, int, float, float, 0, if (a[i] < b[i]) s++)
RED(cnt_f64, long, double, double, 0, if (a[i] >= b[i] && a[i] != 0.0) s++)
RED(cnt_i64, long, int64_t, int64_t, 0, if (a[i] > b[i]) s++)
RED(cnt_ne, int, int32_t, int32_t, 0, if (a[i] != b[i]) s++)
RED(csum_i32, int32_t, int32_t, int32_t, 0, if (a[i] > 0) s += a[i])
RED(csub_i32, int32_t, int32_t, int32_t, 0, if (a[i] < b[i]) { s -= a[i] * 2; })
RED(sum_u8acc, uint8_t, uint8_t, uint8_t, 0, s += a[i])
RED(max_i32, int32_t, int32_t, int32_t, -100, if (a[i] > s) s = a[i])
RED(min_i32, int, int32_t, int32_t, 7, if (a[i] + b[i] < s) s = a[i] + b[i])
RED(max_u32, uint32_t, uint32_t, uint32_t, 5, if (s <= a[i]) s = a[i])
RED(min_u32, unsigned, uint32_t, uint32_t, 0x7fffffffu, if (s > (a[i] ^ b[i])) s = a[i] ^ b[i])
RED(max_u8, int, uint8_t, uint8_t, -1, if (a[i] >= s) s = a[i])
RED(min_u8acc, uint8_t, uint8_t, uint8_t, 200, if (a[i] < s) s = a[i])
RED(max_i16, int32_t, int16_t, int16_t, 0, if (a[i] * b[i] > s) s = (a[i] * b[i]))
#define REDS(X) X(max_i32, int32_t, int32_t) X(min_i32, int32_t, int32_t) X(max_u32, uint32_t, uint32_t) X(min_u32, uint32_t, uint32_t) \
    X(max_u8, uint8_t, uint8_t) X(min_u8acc, uint8_t, uint8_t) X(max_i16, int16_t, int16_t) X(sum_i32, int32_t, int32_t) X(sum_u32, uint32_t, uint32_t) X(sum_i64, int64_t, int64_t) X(sum_u64, uint64_t, uint64_t) \
    X(wsum_u32, uint32_t, uint32_t) X(wsum_i32, int32_t, int32_t) X(wsum_u8, uint8_t, uint8_t) X(wsum_i16, int16_t, int16_t) \
    X(wsum_u8q, uint8_t, uint8_t) X(dot_i32, int32_t, int32_t) X(dot_wide, int32_t, int32_t) X(dot_uwide, uint32_t, uint32_t) \
    X(sub_i32, int32_t, int32_t) X(or_u32, uint32_t, uint32_t) X(xor_u64, uint64_t, uint64_t) X(and_u32, uint32_t, uint32_t) \
    X(cnt_i32, int32_t, int32_t) X(cnt_u32, uint32_t, uint32_t) X(cnt_ule, uint32_t, uint32_t) X(cnt_f32, float, float) \
    X(cnt_f64, double, double) X(cnt_i64, int64_t, int64_t) X(cnt_ne, int32_t, int32_t) X(csum_i32, int32_t, int32_t) \
    X(csub_i32, int32_t, int32_t) X(sum_u8acc, uint8_t, uint8_t)

// ---- other shapes ----
NI void saxpy(float* y, const float* x, float a, int n) { for (int i = 0; i < n; i++) y[i] = a * x[i] + y[i]; }
NI void daxpy(double* y, const double* x, double a, int n) { for (int i = 0; i < n; i++) y[i] += a * x[i]; }
NI void scale_inplace(float* y, float k, int n) { for (int i = 0; i < n; i++) y[i] *= k; }
NI void shift_inplace(uint32_t* y, int k, int n) { for (int i = 0; i < n; i++) y[i] >>= k; }
NI void shift_var(int32_t* y, const int32_t* x, int k, int n) { for (int i = 0; i < n; i++) y[i] = (x[i] << k) + (x[i] >> k); }
NI void stencil1(float* out, const float* in, int n) {
    for (int i = 1; i < n - 1; i++) out[i] = 0.25f * in[i - 1] + 0.5f * in[i] + 0.25f * in[i + 1];
}
NI void stencil2(float* out, const float* in, int w, int h) {
    for (int y = 1; y < h - 1; y++)
        for (int x = 1; x < w - 1; x++)
            out[y * w + x] = 0.2f * (in[y * w + x] + in[y * w + x - 1] + in[y * w + x + 1] + in[(y - 1) * w + x] + in[(y + 1) * w + x]);
}
NI void rows2d(int n, int m, double C[4][100], double A[4][100], double alpha) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < m; j++) C[i][j] = C[i][j] * alpha + A[i][j];
}
NI void matmul(double* c, const double* a, const double* b, int n) {
    for (int i = 0; i < n; i++)
        for (int k = 0; k < n; k++) {
            double aik = a[i * n + k];
            for (int j = 0; j < n; j++) c[i * n + j] += aik * b[k * n + j];
        }
}
NI void temps(uint8_t* dst, const uint8_t* src, int n, int num, int shift) {
    for (int i = 0; i < n; i++) {
        int v = (src[i] * num) >> shift;
        dst[i] = (uint8_t)(v > 255 ? 255 : v);
    }
}
NI void temps2(uint32_t* d, const uint32_t* a, int n) {
    for (int i = 0; i < n; i++) {
        uint32_t x = a[i];
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        d[i] = x;
    }
}
NI void two_stores(int32_t* d, int32_t* e, const int32_t* a, int n) {
    for (int i = 0; i < n; i++) { d[i] = a[i] + 1; e[i] = a[i] - d[i]; }
}
NI void fill_u8(uint8_t* d, int v, int n) { for (int i = 0; i < n; i++) d[i] = v; }
NI void fill_f64(double* d, double v, int n) { for (int i = 0; i < n; i++) d[i] = v * 2.0; }
// counters: other types, other starts, the value after the loop
NI long ctr_unsigned(int32_t* d, const int32_t* a, unsigned n) { unsigned i; for (i = 0; i < n; i++) d[i] = a[i] * 5; return i; }
NI long ctr_long(int32_t* d, const int32_t* a, long n) { long i = 2; for (; i < n; i++) d[i] = a[i] - 1; return i; }
NI long ctr_size(int32_t* d, const int32_t* a, size_t n) { size_t i; for (i = 1; i < n; ++i) d[i] = a[i] ^ 3; return (long)i; }
NI long ctr_after(int32_t* d, const int32_t* a, int n) { int i; for (i = 0; i < n - 3; i += 1) d[i] = a[i + 3]; return i * 2 + d[0]; }
NI long ctr_mixed(int32_t* d, const int32_t* a, int n) { unsigned i; long s = 0; for (i = 0; i < n; i = i + 1) s += a[i]; (void)d; return s + i; }
NI u64 two_acc(const int32_t* a, const int32_t* b, int n) {
    int64_t s = 0; int c = 0;
    for (int i = 0; i < n; i++) { s += a[i]; if (b[i] > a[i]) c++; }
    return (u64)s * 31 + (u64)c;
}
// an element with invariant subscripts is read once before the loop, unless a store of the loop may hit it
NI void inv_elem(int32_t* d, const int32_t* a, const int32_t* k, int n) { for (int i = 0; i < n; i++) d[i] = a[i] * k[2] + k[0]; }
NI void inv_elem_f(float* d, const float* a, int n) { for (int i = 0; i < n; i++) d[i] = d[i] * a[1] - a[i]; }
NI void gemm_row(int nk, int nj, double C[4][100], double A[4][100], double B[100][100], double alpha) {
    for (int i = 0; i < 3; i++)
        for (int k = 0; k < nk; k++)
            for (int j = 0; j < nj; j++) C[i][j] += alpha * A[i][k] * B[k][j];
}
NI long le_bound(int32_t* d, const int32_t* a, int n) { int i; for (i = 0; i <= n - 1; i++) d[i] = a[i] + 1; return i; }
NI long le_bound_u(int32_t* d, const int32_t* a, unsigned n) { unsigned i; for (i = 1; i <= n; i++) d[i - 1] = a[i] - a[i - 1]; return i; }
// signed overflow and unsigned wrap: large values everywhere
NI u64 wrap_u32(const uint32_t* a, int n) { uint32_t s = 0xfffffff0u; for (int i = 0; i < n; i++) s += a[i] * 0x9e3779b9u; return s; }
NI void wrap_i32(int32_t* d, const uint32_t* a, int n) { for (int i = 0; i < n; i++) d[i] = (int32_t)(a[i] * 3u + 0x7fffffffu); }

static uint32_t rs = 1;
static uint32_t rnd(void) { rs = rs * 1664525u + 1013904223u; return rs >> 3; }
static u64 H(u64 h, const void* p, size_t n) { const unsigned char* c = p; for (size_t i = 0; i < n; i++) h = (h ^ c[i]) * 1099511628211ull; return h; }

#define CAP 1100
static union { double d; unsigned char c[(CAP + 16) * 8]; } A, B, D;   // 8-byte aligned storage
static union { double d; unsigned char c[100 * 100 * 8]; } E;
static const int NS[] = {0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 1000};

static void fill(int kind) {
    // kind 0: any bits; 1: small values (floating-point friendly); 2: values near the int limits
    for (size_t i = 0; i < sizeof A.c; i++) { A.c[i] = (unsigned char)rnd(); B.c[i] = (unsigned char)rnd(); D.c[i] = (unsigned char)rnd(); E.c[i] = (unsigned char)rnd(); }
    for (size_t i = 0; i < 100 * 100; i++) ((double*)E.c)[i] = (double)((int)(rnd() % 2001) - 1000) / 16;
    (void)kind;
}
#define FILLT(T, P) do { T* q_ = (T*)(P).c; for (int i_ = 0; i_ < CAP + 8; i_++) { uint32_t r_ = rnd(); \
    q_[i_] = (T)(((r_ & 7) == 0) ? (T)(r_ >> 5) : (T)((int)(r_ % 4001) - 2000)) / (T)(sizeof(T) == 1 || (T)0.5 == (T)0 ? 1 : 8); } } while (0)

#define RUN_MAP(name, TD, TA, TB) { u64 h = 14695981039346656037ull; \
    for (unsigned ni = 0; ni < sizeof NS / sizeof *NS; ni++) for (int off = 0; off < 3; off++) { \
        fill(0); FILLT(TA, A); FILLT(TB, B); \
        name((TD*)D.c + 4 + off, (TA*)A.c + off, (TB*)B.c + (off ? 3 - off : 0), NS[ni]); h = H(h, D.c, sizeof D.c); \
        /* destination overlapping a source: ahead, behind, and exactly in place */ \
        if (sizeof(TD) == sizeof(TA)) { \
            FILLT(TA, A); name((TD*)A.c + 5, (TA*)A.c + 4, (TB*)B.c, NS[ni]); h = H(h, A.c, sizeof A.c); \
            FILLT(TA, A); name((TD*)A.c + 4, (TA*)A.c + 5 + off, (TB*)B.c, NS[ni]); h = H(h, A.c, sizeof A.c); \
            FILLT(TA, A); name((TD*)A.c + 4, (TA*)A.c + 4, (TB*)B.c, NS[ni]); h = H(h, A.c, sizeof A.c); } \
        if (sizeof(TD) == sizeof(TB)) { \
            FILLT(TB, B); name((TD*)B.c + 9, (TA*)A.c, (TB*)B.c + 2, NS[ni]); h = H(h, B.c, sizeof B.c); \
            FILLT(TB, B); name((TD*)B.c + 2, (TA*)A.c, (TB*)B.c + 2, NS[ni]); h = H(h, B.c, sizeof B.c); } \
    } printf("%-12s %016llx\n", #name, (unsigned long long)h); }
#define RUN_RED(name, TA, TB) { u64 h = 14695981039346656037ull; \
    for (unsigned ni = 0; ni < sizeof NS / sizeof *NS; ni++) for (int off = 0; off < 3; off++) { \
        FILLT(TA, A); FILLT(TB, B); u64 r = name((TA*)A.c + off, (TB*)B.c + 2 * off, NS[ni]); h = H(h, &r, 8); \
        r = name((TA*)A.c + off, (TA*)A.c + off, NS[ni]); h = H(h, &r, 8); \
    } printf("%-12s %016llx\n", #name, (unsigned long long)h); }
#define OTHER(name, CALL, OUT) { u64 h = 14695981039346656037ull; \
    for (unsigned ni = 0; ni < sizeof NS / sizeof *NS; ni++) for (int off = 0; off < 2; off++) { int n = NS[ni]; (void)n; \
        fill(0); FILLT(float, A); FILLT(float, B); CALL; h = H(h, OUT.c, sizeof OUT.c); } \
    printf("%-12s %016llx\n", name, (unsigned long long)h); }
#define OTHERT(name, T, CALL, OUT) { u64 h = 14695981039346656037ull; \
    for (unsigned ni = 0; ni < sizeof NS / sizeof *NS; ni++) for (int off = 0; off < 2; off++) { int n = NS[ni]; (void)n; \
        fill(0); FILLT(T, A); FILLT(T, B); FILLT(T, D); long r_ = 0; CALL; h = H(h, OUT.c, sizeof OUT.c); h = H(h, &r_, sizeof r_); } \
    printf("%-12s %016llx\n", name, (unsigned long long)h); }

int main(void) {
    MAPS(RUN_MAP)
    REDS(RUN_RED)
    OTHERT("saxpy", float, saxpy((float*)D.c + off, (float*)A.c + 1, 0.37f, n), D)
    OTHERT("saxpy_ovl", float, saxpy((float*)A.c + 3, (float*)A.c + 2 + 2 * off, 0.37f, n), A)
    OTHERT("daxpy", double, daxpy((double*)D.c + off, (double*)A.c, -1.25, n), D)
    OTHERT("daxpy_same", double, daxpy((double*)D.c + off, (double*)D.c + off, -1.25, n), D)
    OTHERT("scale_inpl", float, scale_inplace((float*)D.c + off, 1.0f / 3, n), D)
    OTHERT("shift_inpl", uint32_t, shift_inplace((uint32_t*)D.c + off, 3 + off, n), D)
    OTHERT("shift_var", int32_t, shift_var((int32_t*)D.c + off, (int32_t*)A.c, 2 + off * 7, n), D)
    OTHERT("stencil1", float, stencil1((float*)D.c + off, (float*)A.c + off, n), D)
    OTHERT("stencil1_ovl", float, stencil1((float*)A.c + 1 - off, (float*)A.c + off, n), A)
    OTHERT("stencil2", float, stencil2((float*)D.c, (float*)A.c, 3 + n % 61, 4 + off * 9), D)
    OTHERT("rows2d", double, rows2d(3 + off, 1 + n % 97, (void*)D.c, (void*)A.c, 0.75), D)
    OTHERT("matmul", double, matmul((double*)D.c, (double*)A.c, (double*)B.c, 1 + n % 30), D)
    OTHERT("temps", uint8_t, temps(D.c + off, A.c + 1, n, 300 + off * 500, 8 - off), D)
    OTHERT("temps_ovl", uint8_t, temps(A.c + 2, A.c + 1 + off * 2, n, 300, 8), A)
    OTHERT("temps2", uint32_t, temps2((uint32_t*)D.c + off, (uint32_t*)A.c, n), D)
    OTHERT("two_stores", int32_t, two_stores((int32_t*)D.c, (int32_t*)E.c + off, (int32_t*)A.c, n), E)
    OTHERT("two_st_ovl", int32_t, two_stores((int32_t*)D.c, (int32_t*)D.c + 1 + off, (int32_t*)A.c, n), D)
    OTHERT("two_st_src", int32_t, two_stores((int32_t*)D.c, (int32_t*)A.c + off, (int32_t*)A.c, n), A)
    OTHERT("fill_u8", uint8_t, fill_u8(D.c + 3 + off, 0x1a5 + off, n), D)
    OTHERT("fill_f64", double, fill_f64((double*)D.c + off, 0.1, n), D)
    OTHERT("ctr_unsigned", int32_t, r_ = ctr_unsigned((int32_t*)D.c + off, (int32_t*)A.c, (unsigned)n), D)
    OTHERT("ctr_long", int32_t, r_ = ctr_long((int32_t*)D.c + off, (int32_t*)A.c, n), D)
    OTHERT("ctr_size", int32_t, r_ = ctr_size((int32_t*)D.c + off, (int32_t*)A.c, (size_t)n), D)
    OTHERT("ctr_after", int32_t, r_ = ctr_after((int32_t*)D.c + off, (int32_t*)A.c, n), D)
    OTHERT("ctr_mixed", int32_t, r_ = ctr_mixed((int32_t*)D.c, (int32_t*)A.c + off, n + off), D)
    OTHERT("two_acc", int32_t, r_ = (long)two_acc((int32_t*)A.c + off, (int32_t*)B.c, n), D)
    OTHERT("inv_elem", int32_t, inv_elem((int32_t*)D.c + off, (int32_t*)A.c, (int32_t*)B.c, n), D)
    OTHERT("inv_elem_in", int32_t, inv_elem((int32_t*)D.c, (int32_t*)A.c, (int32_t*)D.c + 5 * off, n), D)      // k[0], k[2] inside the destination
    OTHERT("inv_elem_end", int32_t, inv_elem((int32_t*)D.c + 3, (int32_t*)A.c, (int32_t*)D.c + n + off, n), D)  // just past / at its end
    OTHERT("inv_elem_f", float, inv_elem_f((float*)D.c + off, (float*)A.c, n), D)
    OTHERT("inv_elem_fs", float, inv_elem_f((float*)D.c + off, (float*)D.c, n), D)                             // a[1] is d[1 - off]
    OTHERT("gemm_row", double, gemm_row(1 + n % 7, 1 + n % 99, (void*)D.c, (void*)A.c, (void*)(E.c), 1.5), D)
    OTHERT("gemm_row_al", double, gemm_row(1 + n % 3, 1 + n % 50, (void*)D.c, (void*)D.c, (void*)(E.c), 1.5), D)   // A is C
    OTHERT("le_bound", int32_t, r_ = le_bound((int32_t*)D.c + off, (int32_t*)A.c, n), D)
    OTHERT("le_bound_u", int32_t, r_ = le_bound_u((int32_t*)D.c + off, (int32_t*)A.c, (unsigned)n), D)
    OTHERT("wrap_u32", uint32_t, { fill(0); r_ = (long)wrap_u32((uint32_t*)A.c + off, n); }, D)
    OTHERT("wrap_i32", uint32_t, { fill(0); wrap_i32((int32_t*)D.c + off, (uint32_t*)A.c, n); }, D)
    return 0;
}
