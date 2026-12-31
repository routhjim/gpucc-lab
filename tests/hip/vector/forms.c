// Loop vectoriser: every recognised form x element type x trip count x start alignment x overlap.
// Prints one line per kernel: name and a hash over all results (and the bytes around the destination).
// The hash must be the same from gcc, gpucc, and gpucc -fvectorize: integer results and element-wise
// floating-point results are bit-identical by design. Reductions over floating point are in
// fpred.c (they need -fvectorize-fp-reassoc and a tolerance).
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stddef.h>
#include <stdlib.h>
#include <math.h>
#include <errno.h>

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
// abs / labs / fabs / sqrt of the C library as vector operators
MAP(abs_i32, int32_t, int32_t, int32_t, abs(a[i] - b[i]) + abs(b[i]))
MAP(abs_u8, int32_t, uint8_t, uint8_t, abs(a[i] - b[i]))
MAP(abs_min, uint32_t, uint32_t, uint32_t, abs(a[i] | 0x80000000u) + b[i])     /* abs(INT_MIN) wraps in both */
MAP(labs_i64, int64_t, int64_t, int64_t, labs(a[i] - b[i]))
MAP(labs_i32, int64_t, int32_t, int32_t, llabs(a[i]) - b[i])
MAP(fabs_f64, double, double, double, fabs(a[i] - b[i]) * 0.5)
MAP(fabsf_f32, float, float, float, fabsf(a[i]) - fabsf(b[i] + 1.0f))
MAP(fabs_f32d, double, float, float, fabs(a[i] + b[i]))
MAP(sqrt_f64, double, double, double, sqrt(a[i] * a[i] + b[i] * b[i]))
MAP(sqrt_neg, double, double, double, sqrt(a[i]) + b[i])                        /* negative arguments: NaN */
MAP(sqrtf_f32, float, float, float, sqrtf(fabsf(a[i])) * b[i])
MAP(sqrt_f32d, double, float, float, sqrt(a[i] * b[i] + 4000000.0f))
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
    X(i32_to_u16, uint16_t, int32_t, int32_t) \
    X(abs_i32, int32_t, int32_t, int32_t) X(abs_u8, int32_t, uint8_t, uint8_t) X(abs_min, uint32_t, uint32_t, uint32_t) \
    X(labs_i64, int64_t, int64_t, int64_t) X(labs_i32, int64_t, int32_t, int32_t) X(fabs_f64, double, double, double) \
    X(fabsf_f32, float, float, float) X(fabs_f32d, double, float, float) X(sqrt_f64, double, double, double) \
    X(sqrt_neg, double, double, double) X(sqrtf_f32, float, float, float) X(sqrt_f32d, double, float, float)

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
RED(sad_u8, int, uint8_t, uint8_t, 3, s += abs(a[i] - b[i]))
RED(sad_u8q, uint64_t, uint8_t, uint8_t, 0, s += abs(b[i] - a[i]))
RED(sad_i16, int, int16_t, int16_t, 0, s += abs(a[i] - b[i]))
RED(sabs_i32, uint32_t, int32_t, int32_t, 0, s += abs(a[i]) ^ b[i])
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
    X(csub_i32, int32_t, int32_t) X(sum_u8acc, uint8_t, uint8_t) X(sad_u8, uint8_t, uint8_t) X(sad_u8q, uint8_t, uint8_t) \
    X(sad_i16, int16_t, int16_t) X(sabs_i32, int32_t, int32_t)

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

// ---- an element with invariant subscripts, or a variable in memory, as accumulator ----
// The vectoriser keeps it in a register over the loop and stores it once afterwards, behind a test
// that it lies outside everything else the loop reads or writes. main() calls these with the
// accumulator apart from, inside, at the first and last element of, and just past the other ranges.
typedef uint32_t u32;
NI void acc_mv(int n, int m, u32* x, const u32* A, const u32* y) {              // mvt, atax: x[i] += A[i][j] * y[j]
    for (int i = 0; i < n; i++) for (int j = 0; j < m; j++) x[i] += A[i * m + j] * y[j];
}
NI void acc_assign(int n, int m, u32* x, const u32* A, const u32* y) {          // written out, on either side
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < m; j++) x[i] = x[i] + A[i * m + j] * y[j];
        for (int j = 0; j < m; j++) x[i] = (A[i * m + j] ^ y[j]) + x[i];
        for (int j = 0; j < m; j++) x[i] = x[i] - (y[j] >> 3);
    }
}
NI void acc_two(int n, u32* t, u32* y, const u32* a, const u32* b, const u32* x, int i) {   // gesummv: two of them
    for (int j = 0; j < n; j++) { t[i] = a[j] * x[j] + t[i]; y[i] = b[j] * x[j] + y[i]; }
}
NI void acc_store(int n, u32* s, u32* q, const u32* r, const u32* a, const u32* p, int i) {   // bicg: next to a store
    for (int j = 0; j < n; j++) { s[j] = s[j] + r[i] * a[j]; q[i] = q[i] + a[j] * p[j]; }
}
NI void acc_tri(int n, u32* x, const u32* L) {                                  // trisolv: the same array is read
    for (int i = 0; i < n; i++) for (int j = 0; j < i; j++) x[i] -= L[i + j] * x[j];
}
NI void acc_2d(int n, u32 C[8][100], u32 A[8][100], int i, int j) { for (int k = 0; k < n; k++) C[i][j] -= A[i][k] * A[j][k]; }   // cholesky
NI void acc_f64(int n, double* x, const double* a, int k) { for (int j = 0; j < n; j++) x[k] += a[j] * 0.5; }   // stays scalar, in a register
NI void acc_f32(int n, float* x, const float* a, const float* b, int k) { for (int j = 0; j < n; j++) x[k] = x[k] - a[j] * b[j]; }
NI void acc_u8(int n, uint8_t* h, const uint8_t* a, int k) { for (int j = 0; j < n; j++) h[k] += a[j]; }
NI void acc_or(int n, u32* h, const u32* a, int k) { for (int j = 0; j < n; j++) h[k] |= a[j] << 1; }
NI void acc_i64(int n, int64_t* h, const int32_t* a, int k) { for (int j = 0; j < n; j++) h[k] += a[j]; }
NI void acc_rec(int n, u32* x, const u32* a, int k) { for (int j = 0; j < n; j++) x[k] = (x[k] ^ a[j]) * 3; }   // not a sum: scalar, still in a register
NI void acc_rec2(int n, u32* x, const u32* a, int k) { for (int j = 0; j < n; j++) { x[k] += a[j]; x[k + 1] = x[k] + x[k + 1] * 5; } }
static u32 g_acc; static int g_n; static u32* g_p; static const u32 g_k = 7; static double g_scale = 0.75;
NI void acc_global(int n, const u32* a) { for (int j = 0; j < n; j++) g_acc += a[j] * g_k; }
NI void acc_glob2(int n, const u32* a, u32* x, int k) { for (int j = 0; j < n; j++) { g_acc += a[j]; x[k] += a[j] >> 1; } }
NI long acc_static(int n, const u32* a) { static u32 s; for (int j = 0; j < n; j++) s ^= a[j] + 1; return s; }
NI long acc_addr(int n, const u32* a) { u32 s = 0; u32* ps = &s; for (int i = 0; i < n; i++) s += a[i]; return s + *ps; }
// ---- globals and variables whose address is taken, read by a loop that stores: read once, address in the guard ----
NI void glob_bound(u32* d, const u32* a) { for (int i = 0; i < g_n; i++) d[i] = a[i] * g_k + 1; }
NI void glob_ptr(const u32* a, int n) { for (int i = 0; i < n; i++) g_p[i] = a[i] - 2; }
NI void glob_scale(double* d, const double* a, int n) { for (int i = 0; i < n; i++) d[i] = d[i] - g_scale * (d[i] - a[i]); }   // lbm's relaxation
NI void addr_scalar(u32* d, const u32* a, int n) { u32 k = 5; u32* pk = &k; for (int i = 0; i < n; i++) d[i] = a[i] + k; *pk = 6; }
NI void addr_bound(u32* d, const u32* a, int n) { int* pn = &n; for (int i = 0; i < n; i++) d[i] = a[i] + 1; (void)pn; }
NI void addr_ptr(u32* d, const u32* a, int n) { const u32** pa = &a; for (int i = 0; i < n; i++) d[i] = a[i] ^ 9; (void)pa; }
NI void cast_addr(u32* d, const u32* a, int n) { u32 k = 3; unsigned char* pk = (unsigned char*)&k; for (int i = 0; i < n; i++) d[i] = a[i] * k; pk[0] = 4; }
// sqrt sets errno for a negative argument; the vector loop must too (and must not otherwise)
NI long sqrt_errno(double* d, const double* a, int n, double bias) { errno = 0; for (int i = 0; i < n; i++) d[i] = sqrt(a[i] + bias); return errno; }
NI long sqrtf_errno(float* d, const float* a, int n, float bias) { errno = 0; for (int i = 0; i < n; i++) d[i] = sqrtf(a[i] + bias) + 1.0f; return errno; }
// ---- a temporary declared outside the loop: the last iteration's value survives ----
NI long outer_tmp(int n, const int32_t* a, int mean) { int t = -1; long v = 0; for (int k = 0; k < n; k++) { t = a[k] - mean; v += t & 1023; } return v * 3 + t; }
NI long outer_tmp2(int n, u32* d, const u32* a) { u32 t = 1, u = 2; for (int k = 0; k < n; k++) { t = a[k] >> 1; u = t + a[k]; d[k] = u ^ t; } return (long)t + u; }
// ---- more invariants than registers: the rest live in stack slots ----
NI void many_inv(float* d, const float* a, const float* c, int n) {
    float c0 = c[0], c1 = c[1], c2 = c[2], c3 = c[3], c4 = c[4], c5 = c[5], c6 = c[6], c7 = c[7], c8 = c[8], c9 = c[9], c10 = c[10];
    for (int i = 1; i < n - 1; i++)
        d[i] = c0 * a[i] + c1 * a[i - 1] + c2 * a[i + 1] + c3 * d[i] + c4 + c5 * (a[i] - c6) + c7 * (a[i + 1] - c8) + c9 * (a[i - 1] + c10);
}
NI void many_inv_i(u32* d, const u32* a, const u32* c, int n) {
    u32 c0 = c[0], c1 = c[1], c2 = c[2], c3 = c[3], c4 = c[4], c5 = c[5], c6 = c[6], c7 = c[7], c8 = c[8], c9 = c[9];
    for (int i = 0; i < n; i++) d[i] = ((a[i] * c0 + c1) ^ (a[i] * c2 + c3)) + ((a[i] & c4) | c5) * c6 + (a[i] + c7) * (a[i] ^ c8) - c9;
}
// ---- constant trip counts: 16-byte vectors for short loops, straight-line code for up to 8 vectors ----
#define SADF(name, W, HT) NI long name(const uint8_t* p1, long s1, const uint8_t* p2, long s2) { \
    int sum = 0; for (int y = 0; y < HT; y++) { for (int x = 0; x < W; x++) { sum += abs(p1[x] - p2[x]); } p1 += s1; p2 += s2; } return sum; }
SADF(ct_sad16, 16, 16) SADF(ct_sad8, 8, 16) SADF(ct_sad4, 4, 8) SADF(ct_sad32, 32, 4) SADF(ct_sad64, 64, 2) SADF(ct_sad20, 20, 3) SADF(ct_sad3, 3, 3)
#define SSDF(name, W, HT) NI long name(const uint8_t* p1, long s1, const uint8_t* p2, long s2) { \
    int ssd = 0; for (int y = 0; y < HT; y++) { for (int x = 0; x < W; x++) { int d = p1[x] - p2[x]; ssd += d * d; } p1 += s1; p2 += s2; } return ssd; }
SSDF(ct_ssd16, 16, 16) SSDF(ct_ssd8, 8, 8) SSDF(ct_ssd4, 4, 4) SSDF(ct_ssd2, 2, 2)
NI void ct_f20(float* d, const float* a) { for (int i = 0; i < 20; i++) d[i] = a[i] * 2.0f + d[i]; }
NI void ct_f4(float* d, const float* a) { for (int i = 0; i < 4; i++) d[i] = a[i] - d[i]; }
NI void ct_d3(double* d, const double* a) { for (int i = 1; i <= 3; i++) d[i] = a[i] + 1.0; }
NI void ct_d2(double* d, const double* a, const int32_t* b) { for (int i = 0; i < 2; i++) d[i] = a[i] * b[i]; }
NI void ct_d64(double* d, const double* a) { for (int i = 0; i < 64; i++) d[i] = a[i] * 0.5 - d[i]; }          // 16 vectors: a loop
NI void ct_u8_16(uint8_t* d, const uint8_t* a) { for (int i = 0; i < 16; i++) d[i] = a[i]; }
NI void ct_u8_40(uint8_t* d, const uint8_t* a) { for (int i = 0; i < 40; i++) d[i] = a[i]; }
NI void ct_nar8(uint8_t* d, const uint8_t* a) { for (int i = 0; i < 8; i++) d[i] = (a[i] * 3 + 1) >> 1; }      // narrowing store: whole vectors only
NI void ct_nar4(uint8_t* d, const uint8_t* a) { for (int i = 0; i < 4; i++) d[i] = (a[i] * 3 + 1) >> 1; }      // (too short: stays scalar)
NI long ct_mix2(double* d, const double* a, const int32_t* b) { int s = 0; for (int i = 0; i < 2; i++) { s += b[i]; d[i] = a[i] + 1.0; } return s; }   // (scalar)
NI long ct_mix4(double* d, const double* a, const int32_t* b) { int s = 7; for (int i = 0; i < 4; i++) { s += b[i]; d[i] = a[i] + 1.0; } return s; }
NI long ct_w3(const uint8_t* a) { uint64_t s = 0; for (int i = 0; i < 3; i++) s += a[i]; return (long)s; }      // (scalar: bytes in two lanes)
NI long ct_w5(const uint8_t* a, const uint8_t* b) { uint64_t s = 0; for (int i = 0; i < 5; i++) s += a[i] * b[i]; return (long)s; }
NI void ct_acc(u32* x, const u32* a, const u32* b, int k) { for (int j = 0; j < 8; j++) x[k] += a[j] * b[j]; }
NI long ct_tmp(u32* d, const u32* a) { u32 t = 9; for (int k = 0; k < 16; k++) { t = a[k] >> 2; d[k] = t * t; } return t; }
NI long ct_sqrt4(float* d, const float* a) { errno = 0; for (int i = 0; i < 4; i++) d[i] = sqrtf(a[i]); return errno; }
NI long ct_sqrt2(double* d, const double* a, double bias) { errno = 0; for (int i = 0; i < 2; i++) d[i] = sqrt(a[i] + bias); return errno; }
NI long ct_max8(const int32_t* a) { int m = -5; for (int i = 0; i < 8; i++) if (a[i] > m) m = a[i]; return m; }
NI long ct_cnt12(const int32_t* a, const int32_t* b) { int c = 0; for (int i = 0; i < 12; i++) if (a[i] < b[i]) c++; return c; }
NI void ct_dist(u32* d) { for (int i = 0; i < 4; i++) d[i] = d[i + 4] + 1; }                                    // distance = trip count: fine
NI void ct_dist3(u32* d) { for (int i = 0; i < 4; i++) d[i] = d[i + 3] + 1; }                                   // (shorter: scalar)
NI void ct_zero(u32* d, const u32* a) { for (int i = 5; i < 5; i++) d[i] = a[i]; }
NI void ct_ul(u32* d, const u32* a) { for (unsigned long i = 2; i <= 9; i++) d[i] = a[i] | 1; }
// ---- nests whose inner loop walks down a column: the loops change places, behind a test at run time ----
// (every assigned element is selected by the outer counter alone; results are bit-identical, floating
// point included, because each element still receives its terms in the same order)
#define IW 24
NI void ix_mm(int ni, int nj, int nk, u32 C[][IW], u32 A[][IW], u32 B[][IW], u32 alpha) {                      // 2mm, 3mm
    for (int i = 0; i < ni; i++) for (int j = 0; j < nj; j++) { C[i][j] = 0; for (int k = 0; k < nk; ++k) C[i][j] += alpha * A[i][k] * B[k][j]; }
}
NI void ix_mvt(int n, u32* x, u32 A[][IW], const u32* y) { int i, j; for (i = 0; i < n; i++) for (j = 0; j < n; j++) x[i] = x[i] + A[j][i] * y[j]; }   // mvt, gemver
NI long ix_trmm(int m, int n, u32 B[][IW], u32 A[][IW], u32 alpha) {                                           // trmm: a statement after the inner loop
    int i, j = -3, k = -7;
    for (i = 0; i < m; i++) for (j = 0; j < n; j++) { for (k = i + 1; k < m; k++) B[i][j] += A[k][i] * B[k][j]; B[i][j] = alpha * B[i][j]; }
    return i * 10000 + j * 100 + k;
}
NI void ix_f64(int n, int m, double* s, double A[][IW], const double* c) {                                     // doitgen; floating point
    for (int p = 0; p < m; p++) { s[p] = 0.0; for (int q = 0; q < n; q++) s[p] += A[q][p] * c[q]; s[p] /= 3.0; }
}
NI long ix_le(unsigned n, u32* x, u32 A[][IW]) { unsigned i; unsigned long j = 99; for (i = 1; i <= n; i++) for (j = 2; j <= 7; j++) x[i] ^= A[j][i] + 1; return (long)(i * 100 + j); }
NI void ix_two(int n, int m, u32* x, u32* z, u32 A[][IW]) { for (int i = 0; i < n; i++) { for (int k = 0; k < m; k++) { x[i] += A[k][i]; z[i + 1] -= A[k][i + 1] * x[i]; } } }
// the mirrored nest: assigned elements selected by the inner counter (syrk); then one element accumulates along rows
NI void ix_syrk(int m, int i, u32 C[][IW], u32 A[][IW], u32 alpha) { for (int k = 0; k < m; k++) for (int j = 0; j <= i; j++) C[i][j] += alpha * A[i][k] * A[j][k]; }
NI void ix_syrk_f(int m, int i, double C[][IW], double A[][IW]) { int j, k; for (k = 0; k < m; k++) for (j = 0; j <= i; j++) C[i][j] += 0.5 * A[i][k] * A[j][k]; }
// ---- an old-style function definition ----
NI void kr_axpy(d, a, k, n) u32* d; const u32* a; u32 k; int n; { int i; for (i = 0; i < n; i++) d[i] += a[i] * k; }
NI long kr_sum(a, n) const int32_t a[]; int n; { long s = 0; for (int i = 0; i < n; i++) s += a[i]; return s; }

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
    // accumulator elements: apart from the other ranges; then inside them, at their ends, and just past them
    #define U(P) ((u32*)(P).c)
    OTHERT("acc_mv", u32, acc_mv(3, n % 300, U(D) + off, U(E), U(A)), D)
    OTHERT("acc_mv_in", u32, acc_mv(3, n % 300, U(A) + 5 + off, U(E), U(A)), A)                     // x[i] is one of y[j] (when the row is long enough)
    OTHERT("acc_mv_end", u32, acc_mv(3, n % 300, U(A) + n % 300 - 1 + off, U(E), U(A)), A)          // x[0] is y[m - 1], or the element just past y
    OTHERT("acc_mv_A", u32, acc_mv(3, n % 300, U(E) + n % 300 - off, U(E), U(A)), E)                // x[i] inside or next to the rows of A
    OTHERT("acc_assign", u32, acc_assign(2, n % 300, U(D) + off, U(E), U(A)), D)
    OTHERT("acc_asg_in", u32, acc_assign(2, n % 300, U(A) + off * (n % 300), U(E), U(A)), A)        // first element of y, or just past y
    OTHERT("acc_two", u32, acc_two(n, U(D), U(D) + 100, U(A), U(B), U(E), off), D)
    OTHERT("acc_two_same", u32, acc_two(n, U(D), U(D) + 1 - off, U(A), U(B), U(E), off), D)         // t[i] and y[i] are the same element, or neighbours
    OTHERT("acc_two_in", u32, acc_two(n, U(A) + 3, U(E) + n - off, U(A), U(B), U(E), off), A)       // t[i] in a, y[i] at the end of x
    OTHERT("acc_store", u32, acc_store(n, U(D) + 8, U(D), U(B), U(A), U(E), off), D)
    OTHERT("acc_store_in", u32, acc_store(n, U(D) + off, U(D), U(B), U(A), U(E), off * 3), D)       // q[i] in the stored range s
    OTHERT("acc_store_r", u32, acc_store(n, U(D) + 8, U(B), U(B), U(A), U(E), off), D)              // q[i] is the invariant r[i]
    OTHERT("acc_tri", u32, acc_tri(n, U(D), U(A)), D)
    OTHERT("acc_tri_L", u32, acc_tri(n % 200, U(A) + 100 + off, U(A)), A)                           // x inside L
    OTHERT("acc_2d", u32, acc_2d(n % 101, (void*)D.c, (void*)A.c, 1 + off, 3), D)
    OTHERT("acc_2d_same", u32, acc_2d(n % 101, (void*)D.c, (void*)D.c, 1 + off, 3 - 2 * off), D)    // C is A: C[i][j] in row i or row j when j < n
    OTHERT("acc_f64", double, acc_f64(n, (double*)D.c, (double*)A.c, 3 + off), D)
    OTHERT("acc_f64_in", double, acc_f64(n, (double*)A.c, (double*)A.c + off, n / 2), A)
    OTHERT("acc_f32", float, acc_f32(n, (float*)D.c, (float*)A.c, (float*)B.c, off), D)
    OTHERT("acc_f32_in", float, acc_f32(n, (float*)B.c + n - off, (float*)A.c, (float*)B.c, 0), B)
    OTHERT("acc_u8", uint8_t, acc_u8(n, D.c, A.c + off, 5), D)
    OTHERT("acc_u8_in", uint8_t, acc_u8(n, A.c, A.c + off, n - 1 + off), A)                         // the last element read, or the first
    OTHERT("acc_or", u32, acc_or(n, U(D), U(A) + off, 1), D)
    OTHERT("acc_i64", int32_t, acc_i64(n, (int64_t*)D.c, (int32_t*)A.c + off, 2), D)
    OTHERT("acc_i64_in", int32_t, acc_i64(n, (int64_t*)A.c, (int32_t*)A.c + off, n / 4), A)         // an 8-byte element over two 4-byte ones
    OTHERT("acc_rec", u32, acc_rec(n, U(D), U(A) + off, 7), D)
    OTHERT("acc_rec_in", u32, acc_rec(n, U(A), U(A) + off, n / 2), A)
    OTHERT("acc_rec2", u32, acc_rec2(n, U(D), U(A) + off, 7), D)
    OTHERT("acc_rec2_in", u32, acc_rec2(n, U(A), U(A) + 2 * off, n), A)                             // x[k] just past a, or x[k + 1] its neighbour
    OTHERT("acc_global", u32, { g_acc = 5 + off; acc_global(n, U(A) + off); r_ = g_acc; }, D)
    OTHERT("acc_glob2", u32, { g_acc = 5; acc_glob2(n, U(A) + off, U(D), 3); r_ = g_acc; }, D)
    OTHERT("acc_glob2_in", u32, { g_acc = 5; acc_glob2(n, U(A) + off, &g_acc, 0); r_ = g_acc; }, D)                // x[k] is the global itself
    OTHERT("acc_static", u32, r_ = acc_static(n, U(A) + off), D)
    OTHERT("acc_addr", u32, r_ = acc_addr(n, U(A) + off), D)
    OTHERT("glob_bound", u32, { g_n = n; glob_bound(U(D) + off, U(A)); }, D)
    OTHERT("glob_ptr", u32, { g_p = U(D) + off; glob_ptr(U(A), n); }, D)
    OTHERT("glob_scale", double, glob_scale((double*)D.c + off, (double*)A.c, n), D)
    OTHERT("addr_scalar", u32, addr_scalar(U(D) + off, U(A), n), D)
    OTHERT("addr_bound", u32, addr_bound(U(D) + off, U(A), n), D)
    OTHERT("addr_ptr", u32, addr_ptr(U(D) + off, U(A), n), D)
    OTHERT("cast_addr", u32, cast_addr(U(D) + off, U(A), n), D)
    OTHERT("sqrt_errno", double, r_ = sqrt_errno((double*)D.c + off, (double*)A.c, n, 0.0), D)            // some negative
    OTHERT("sqrt_noerr", double, r_ = sqrt_errno((double*)D.c + off, (double*)A.c, n, 1e9), D)            // none
    OTHERT("sqrt_err1", double, { ((double*)A.c)[n ? n - 1 : 0] = -1e12; r_ = sqrt_errno((double*)D.c + off, (double*)A.c, n, 1e9); }, D)   // the last element only
    OTHERT("sqrtf_errno", float, r_ = sqrtf_errno((float*)D.c + off, (float*)A.c, n, 100.0f * off), D)
    OTHERT("outer_tmp", int32_t, r_ = outer_tmp(n, (int32_t*)A.c + off, 17), D)
    OTHERT("outer_tmp2", u32, r_ = outer_tmp2(n, U(D) + off, U(A)), D)
    OTHERT("many_inv", float, many_inv((float*)D.c + off, (float*)A.c, (float*)B.c, n), D)
    OTHERT("many_inv_i", u32, many_inv_i(U(D) + off, U(A), U(B), n), D)
    // constant trip counts (n only moves the data; off: alignment, or the two arrays one element apart)
    #define P8(Pp) ((const uint8_t*)(Pp).c)
    OTHERT("ct_sad", uint8_t, r_ = ct_sad16(P8(A) + off, 16, P8(B) + 3 * off, 21) + 3 * ct_sad8(P8(A) + off, 9, P8(B), 16) + 5 * ct_sad4(P8(A), 4 + off, P8(B) + off, 7)
                                 + 7 * ct_sad32(P8(A) + off, 32, P8(B), 33) + 11 * ct_sad64(P8(A) + off, 64, P8(B) + off, 70) + 13 * ct_sad20(P8(A), 20, P8(B) + off, 20)
                                 + 17 * ct_sad3(P8(A) + off, 3, P8(B), 5) + 19 * ct_sad16(P8(A), 16, P8(A) + off, 16), D)
    OTHERT("ct_ssd", uint8_t, r_ = ct_ssd16(P8(A) + off, 16, P8(B), 19) + 3 * ct_ssd8(P8(A), 8, P8(B) + off, 8) + 5 * ct_ssd4(P8(A) + off, 4, P8(B) + off, 5) + 7 * ct_ssd2(P8(A), 2 + off, P8(B), 2), D)
    OTHERT("ct_f20", float, ct_f20((float*)D.c + off, (float*)A.c), D)
    OTHERT("ct_f20_ov", float, ct_f20((float*)D.c + 1 + off, (float*)D.c + 2 * off), D)                 // one element apart: the guard refuses; the same range: fine
    OTHERT("ct_f4", float, ct_f4((float*)D.c + off, (float*)A.c), D)
    OTHERT("ct_f4_ov", float, ct_f4((float*)D.c + 1, (float*)D.c + off), D)
    OTHERT("ct_d3", double, ct_d3((double*)D.c + off, (double*)A.c), D)
    OTHERT("ct_d3_ov", double, ct_d3((double*)D.c + off, (double*)D.c + 1), D)
    OTHERT("ct_d2", double, ct_d2((double*)D.c + off, (double*)A.c, (int32_t*)B.c), D)
    OTHERT("ct_d64", double, ct_d64((double*)D.c + off, (double*)A.c), D)
    OTHERT("ct_d64_ov", double, ct_d64((double*)D.c + 2 * off, (double*)D.c + off), D)
    OTHERT("ct_u8", uint8_t, { ct_u8_16(D.c + off, A.c); ct_u8_40(D.c + 100, A.c + off); ct_u8_16(D.c + 200 + off, D.c + 201); ct_u8_40(D.c + 301, D.c + 300 + off); }, D)
    OTHERT("ct_nar", uint8_t, { ct_nar8(D.c + off, A.c); ct_nar4(D.c + 40, A.c + off); ct_nar8(D.c + 81, D.c + 80 + off); }, D)
    OTHERT("ct_mix", double, r_ = ct_mix2((double*)D.c + off, (double*)A.c, (int32_t*)B.c) + 3 * ct_mix4((double*)D.c + 8, (double*)A.c + off, (int32_t*)B.c + off), D)
    OTHERT("ct_w", uint8_t, r_ = ct_w3(A.c + off) + 3 * ct_w5(A.c + off, B.c), D)
    OTHERT("ct_acc", u32, ct_acc(U(D), U(A) + off, U(B), 3), D)
    OTHERT("ct_acc_in", u32, ct_acc(U(D), U(D) + off, U(B), 7 + off), D)                               // x[k] is a[7], or just past a
    OTHERT("ct_tmp", u32, r_ = ct_tmp(U(D) + off, U(A)), D)
    OTHERT("ct_sqrt", double, { ((float*)A.c)[2] = off ? -4.0f : 4.0f; r_ = ct_sqrt4((float*)D.c + 64, (float*)A.c) + 100 * ct_sqrt2((double*)D.c + off, (double*)B.c, 0.0)
                                 + 10000 * ct_sqrt2((double*)D.c + 4, (double*)B.c, 1e12); }, D)
    OTHERT("ct_red", int32_t, r_ = ct_max8((int32_t*)A.c + off) + 1000 * ct_cnt12((int32_t*)A.c, (int32_t*)B.c + off), D)
    OTHERT("ct_misc", u32, { ct_dist(U(D) + off); ct_dist3(U(D) + 20 + off); ct_zero(U(D) + 40, U(A)); ct_ul(U(D) + 60 + off, U(A)); ct_ul(U(D) + 81, U(D) + 80 + off); }, D)
    // exchanged nests: apart; then the assigned elements inside what the nest reads, and the two assigned vectors on each other
    #define M2(Pp, o) ((u32(*)[IW])((Pp).c + 4 * (o)))
    OTHERT("ix_mm", u32, ix_mm(1 + n % 5, n % (IW + 1), (n / 3) % (IW + 1), M2(D, off), M2(A, 0), M2(B, 0), 3 + off), D)
    OTHERT("ix_mm_in", u32, ix_mm(1 + n % 5, n % (IW + 1), (n / 3) % (IW + 1), M2(A, IW * off), M2(A, 0), M2(B, 0), 5), A)            // C is A, or A one row down
    OTHERT("ix_mm_inB", u32, ix_mm(2, n % (IW + 1), 7, M2(B, IW * 6 + off * (n % (IW + 1))), M2(A, 0), M2(B, 0), 5), B)                // C's first row is B's row 6, or begins where the part read of it ends
    OTHERT("ix_mvt", u32, ix_mvt(n % (IW + 1), U(D) + off, M2(A, 0), U(B)), D)
    OTHERT("ix_mvt_in", u32, ix_mvt(n % (IW + 1), U(A) + off * IW * (n % (IW + 1)), M2(A, 0), U(B)), A)                                 // x is A's first row, or the row after the last one read
    OTHERT("ix_mvt_y", u32, ix_mvt(n % (IW + 1), U(B) + off * (n % (IW + 1)), M2(A, 0), U(B)), B)                                       // x is y, or follows it
    OTHERT("ix_trmm", u32, r_ = ix_trmm(n % 20, (n / 2) % (IW + 1), M2(D, off), M2(A, 0), 3), D)
    OTHERT("ix_trmm_in", u32, r_ = ix_trmm(n % 20, (n / 2) % (IW + 1), M2(D, 0), M2(D, off), 3), D)                                      // A is B
    OTHERT("ix_f64", double, ix_f64(n % 30, (n / 2) % (IW + 1), (double*)D.c + off, (double(*)[IW])A.c, (double*)B.c), D)
    OTHERT("ix_f64_in", double, ix_f64(n % 30, (n / 2) % (IW + 1), (double*)A.c + off * IW * (n % 30), (double(*)[IW])A.c, (double*)B.c), A)
    OTHERT("ix_f64_c", double, ix_f64(n % 30, (n / 2) % (IW + 1), (double*)B.c + 30 - off * ((n / 2) % (IW + 1)), (double(*)[IW])A.c, (double*)B.c), B)   // s follows c, or ends where c begins
    OTHERT("ix_le", u32, r_ = ix_le(n % IW, U(D) + off, M2(A, 0)), D)
    OTHERT("ix_two", u32, ix_two(n % (IW - 1), 1 + n % 9, U(D), U(D) + 100 + off, M2(A, 0)), D)
    OTHERT("ix_two_ov", u32, ix_two(n % (IW - 1), 1 + n % 9, U(D), U(D) + off * (n % (IW - 1)) - 1 + off, M2(A, 0)), D)                 // z[i + 1] is x[i], or z begins where x ends
    OTHERT("ix_syrk", u32, ix_syrk(n % (IW + 1), (n / 2) % 20, M2(D, off), M2(A, 0), 3), D)
    OTHERT("ix_syrk_in", u32, ix_syrk(n % (IW + 1), (n / 2) % 20, M2(A, IW * off), M2(A, 0), 3), A)                                     // C is A, or A one row down (row i of C is then outside the rows read)
    OTHERT("acc_f_syrk", double, ix_syrk_f(n % (IW + 1), (n / 2) % 20, (double(*)[IW])(D.c + 8 * off), (double(*)[IW])A.c), D)
    OTHERT("acc_f_syrk_in", double, ix_syrk_f(n % (IW + 1), (n / 2) % 20, (double(*)[IW])(A.c + 8 * IW * off), (double(*)[IW])A.c), A)
    OTHERT("kr", u32, { kr_axpy(U(D) + off, U(A), 7u, n); kr_axpy(U(D) + 1, U(D) + 2 * off, 3u, n); r_ = kr_sum((int32_t*)B.c + off, n); }, D)
    return 0;
}
