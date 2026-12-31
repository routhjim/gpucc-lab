/* What the matrix-multiply kernels and the run-time library agree on. */
#ifndef GPUCC_OFFLOAD_MM_H
#define GPUCC_OFFLOAD_MM_H
enum {
    GPUCC_MM_CLEAR = 1,       /* the old value of C is not used: sums start at 0 */
    GPUCC_MM_SCALE = 2,       /* C is multiplied by beta before the first addition */
    GPUCC_MM_FORM = 12, GPUCC_MM_FORM_SHIFT = 2, /* where the scalar s stands in the product: */
    GPUCC_MM_NOS = 0, GPUCC_MM_SA = 1, GPUCC_MM_SB = 2, GPUCC_MM_POST = 3, /* none, (s*a)*b, (s*b)*a, (a*b)*s */
    GPUCC_MM_ACC = 16,        /* summed in a variable that starts at 0 and is added to C (or, with CLEAR, stored) */
    GPUCC_MM_RELAXED = 32,    /* the program allows another order of additions (-ffast-math): a GPU BLAS may do it */
    GPUCC_MM_ANYFORM = 64     /* the scalars are scattered over the product: only with RELAXED */
};
struct gpucc_mm_args {
    const void *A, *B, *C0;   /* C0: C as the program had it */
    void* W;                  /* result, and the partial sums between two launches; may be C0 without ACC */
    unsigned int* nan;        /* set to 1 when a result is a NaN */
    long n, m, k, lda, ldb, ldc, k0, k1;
    double fs, fb;            /* scalar and beta for float and double ... */
    long is, ib;              /* ... and for integers */
    int ta, tb, mode, pad;
};
#endif
