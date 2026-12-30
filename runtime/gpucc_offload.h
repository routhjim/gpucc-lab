/* Run-time support for gpucc -fgpu-offload: matrix-multiply loop nests that gpucc recognised call
 * in here, and the nest's original loop runs whenever a call returns nonzero.
 *
 * All matrices are row-major, as C stores them: element (r, c) of X is X[r * ldx + c], and ldx
 * (the row stride, in elements) may be larger than the number of columns.
 *
 *   C(p, q) = alpha * sum over z of A'(p, z) * B'(z, q) + beta * C(p, q)     p < n, q < m, z < k
 *
 *   ta == 0: A'(p, z) = A[p * lda + z]  (A holds n rows of k)   ta == 1: A'(p, z) = A[z * lda + p]
 *   tb == 0: B'(z, q) = B[z * ldb + q]  (B holds k rows of m)   tb == 1: B'(z, q) = B[q * ldb + z]
 *
 * Return value: 0 = C holds the result. Anything else = nothing was written to C and the caller
 * must compute the result itself (GPUCC_RT_* below says why).
 */
#ifndef GPUCC_OFFLOAD_H
#define GPUCC_OFFLOAD_H
#ifdef __cplusplus
extern "C" {
#endif

enum {
    GPUCC_RT_OK        = 0,
    GPUCC_RT_NO_GPU    = 1, /* switched off, or the GPU libraries or the device could not be set up */
    GPUCC_RT_SMALL     = 2, /* n * m * k is under the threshold (GPUCC_OFFLOAD_MIN) */
    GPUCC_RT_OVERLAP   = 3, /* C shares bytes with A or B */
    GPUCC_RT_BAD_ARGS  = 4, /* a dimension under 1 or over INT_MAX, a row stride under the row length,
                               a result of one element, an unknown element type */
    GPUCC_RT_TOO_BIG   = 5, /* over the device-memory budget (GPUCC_OFFLOAD_MAX_MB) */
    GPUCC_RT_GPU_ERROR = 6, /* a device allocation, copy or the multiply itself failed */
    GPUCC_RT_WARMUP    = 7  /* the GPU is not started yet and the work seen so far does not justify
                               starting it (GPUCC_OFFLOAD_MIN_FIRST) */
};

int gpucc_rt_gemm_f64(int ta, int tb, long n, long m, long k, double alpha, const double* A, long lda,
                      const double* B, long ldb, double beta, double* C, long ldc);
int gpucc_rt_gemm_f32(int ta, int tb, long n, long m, long k, float alpha, const float* A, long lda,
                      const float* B, long ldb, float beta, float* C, long ldc);

/* What gpucc's generated code calls. tc: 2 = double, 1 = float, anything else is refused. */
int gpucc_rt_gemm(int tc, int ta, int tb, long n, long m, long k, double alpha, const void* A, long lda,
                  const void* B, long ldb, double beta, void* C, long ldc);
/* Generated code calls gpucc_rt_gemm only when one of n, m, k is at least this (the cube root of
 * the threshold, rounded down), so that small multiplies do not pay for a call. */
extern long gpucc_rt_gemm_min_dim;

/* Counters since program start: calls that ran on the GPU, calls that were refused. */
void gpucc_rt_stats(unsigned long* offloaded, unsigned long* refused);

#ifdef __cplusplus
}
#endif
#endif
