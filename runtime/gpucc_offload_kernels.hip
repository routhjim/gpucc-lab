// GPU kernels of the run-time library (docs/gpu-offload.md, "Same results, bit for bit").
//
// Matrix multiply that adds the products of every result element in the order of the source loop:
// each thread owns four elements of C and walks z = k0 .. k1-1 upwards, one multiplication and one
// addition per step, never fused (-ffp-contract=off). Elements are independent of each other, so
// all of them run in parallel and each still gets the value the sequential loop gives it.
//
// Compiled by runtime/build.sh for the architectures in GPU_ARCH and stored inside the library.
#include <hip/hip_runtime.h>
#include "gpucc_offload_mm.h"

namespace {
enum { TILE = 32, KB = 32, WG = 256 };   // a work group computes TILE x TILE elements, KB steps per load

template <typename T> __device__ inline bool is_nan(T v) { return v != v; }

template <typename T, bool POST>
__device__ inline void mm(const gpucc_mm_args& a, T s, T beta) {
    __shared__ T la[TILE][KB];
    __shared__ T lb[KB][TILE];
    const T* A = (const T*)a.A; const T* B = (const T*)a.B;
    const T* C0 = (const T*)a.C0; T* W = (T*)a.W;
    const int t = threadIdx.x;
    const long ti = (long)blockIdx.y * TILE, tj = (long)blockIdx.x * TILE;
    const int oi = (t / 16) * 2, oj = (t % 16) * 2;
    const bool first = a.k0 == 0, last = a.k1 == a.k;
    const bool from_zero = (a.mode & (GPUCC_MM_CLEAR | GPUCC_MM_ACC)) != 0;
    const int form = (a.mode & GPUCC_MM_FORM) >> GPUCC_MM_FORM_SHIFT;
    bool in[2][2];
    T v[2][2];
    for (int y = 0; y < 2; y++) for (int x = 0; x < 2; x++) {
        const long i = ti + oi + y, j = tj + oj + x;
        in[y][x] = i < a.n && j < a.m;
        v[y][x] = T(0);
        if (!in[y][x]) continue;
        if (!first) v[y][x] = W[i * a.ldc + j];
        else if (!from_zero) {
            v[y][x] = C0[i * a.ldc + j];
            if (a.mode & GPUCC_MM_SCALE) v[y][x] = v[y][x] * beta;
        }
    }
    for (long k = a.k0; k < a.k1; k += KB) {
        const int nk = (int)(a.k1 - k < KB ? a.k1 - k : KB);
        __syncthreads();
        for (int q = 0; q < TILE * KB / WG; q++) {
            const int e = t * (TILE * KB / WG) + q, r = e / KB, c = e % KB;
            if (c < nk) {
                T x = T(0), y = T(0);
                if (ti + r < a.n) x = a.ta ? A[(k + c) * a.lda + ti + r] : A[(ti + r) * a.lda + k + c];
                if (tj + r < a.m) y = a.tb ? B[(tj + r) * a.ldb + k + c] : B[(k + c) * a.ldb + tj + r];
                if (form == GPUCC_MM_SA) x = s * x;
                if (form == GPUCC_MM_SB) y = s * y;
                la[r][c] = x;
                lb[c][r] = y;
            }
        }
        __syncthreads();
        for (int c = 0; c < nk; c++) {
            const T a0 = la[oi][c], a1 = la[oi + 1][c], b0 = lb[c][oj], b1 = lb[c][oj + 1];
            T p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
            if (POST) { p00 = p00 * s; p01 = p01 * s; p10 = p10 * s; p11 = p11 * s; }
            v[0][0] = v[0][0] + p00; v[0][1] = v[0][1] + p01;
            v[1][0] = v[1][0] + p10; v[1][1] = v[1][1] + p11;
        }
    }
    bool nan = false;
    for (int y = 0; y < 2; y++) for (int x = 0; x < 2; x++) {
        if (!in[y][x]) continue;
        const long at = (ti + oi + y) * a.ldc + tj + oj + x;
        T r = v[y][x];
        if (last && (a.mode & GPUCC_MM_ACC) && !(a.mode & GPUCC_MM_CLEAR)) r = C0[at] + r;
        nan |= is_nan(r);
        W[at] = r;
    }
    if (last && nan) *a.nan = 1;   // every writer stores the same value
}
}  // namespace

#define MM_KERNEL(NAME, T, SCAL, BETA)                                                                     \
    extern "C" __global__ __launch_bounds__(WG) void NAME##_0(gpucc_mm_args a) { mm<T, false>(a, SCAL, BETA); } \
    extern "C" __global__ __launch_bounds__(WG) void NAME##_1(gpucc_mm_args a) { mm<T, true>(a, SCAL, BETA); }
MM_KERNEL(gpucc_mm_f32, float, (float)a.fs, (float)a.fb)
MM_KERNEL(gpucc_mm_f64, double, a.fs, a.fb)
// Unsigned arithmetic: the low bits of a product or a sum do not depend on the sign.
MM_KERNEL(gpucc_mm_i32, unsigned int, (unsigned int)a.is, (unsigned int)a.ib)
MM_KERNEL(gpucc_mm_i64, unsigned long, (unsigned long)a.is, (unsigned long)a.ib)
