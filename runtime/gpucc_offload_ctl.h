/* What the program side (gpucc_offload.c) and the helper process that holds the GPU (gpucc_offload_helper.c)
 * share: one small piece of memory. Exactly one side runs at a time; `turn` says which. Arrays do not
 * pass through it: the program writes them into the helper's own buffers and reads them from there
 * with process_vm_writev and process_vm_readv. */
#ifndef GPUCC_OFFLOAD_CTL_H
#define GPUCC_OFFLOAD_CTL_H
#include "gpucc_offload_mm.h"
#include <stdint.h>

void gpucc_rt_count(int ran);      /* for gpucc_rt_stats */

enum { T_HELPER = 1, T_PROGRAM = 2, T_GONE = 3 };           /* gone: the helper ended itself after a time without work */
enum { SLOT = 8 << 20 };                                    /* size of each of the helper's two transfer buffers */
enum {
    C_ALLOC = 1,    /* one block of `len` bytes on the device; NO_MEM when that would not leave `reserve` free */
    C_FREE,
    C_PUT,          /* `len` bytes from buffer `slot` to `off` in the block; answers when the other buffer is free */
    C_GET,          /* `len` bytes from `off` into buffer `slot`; starts on the next piece, next_len bytes at next_off */
    C_CODE,         /* the kernels of a file: `len` bytes of code object, already in the helper's memory at code */
    C_CODE_BUFFER,  /* make room for them: answers with the address */
    C_MM,           /* a matrix multiply: mm, mode as in gpucc_offload_mm.h */
    C_REGION,       /* a time loop: rg; on the way the helper may ask for host operations (H_CALL) */
    C_CONTINUE,     /* the host operation is done: rc nonzero gives the time loop up */
    C_QUIT
};
enum { H_ANSWER = 0, H_CALL = 1 };

enum { R_ARR = 12, R_KERN = 12, R_IV = 40, R_FV = 24, R_HEAD = 13, R_KER = 17, R_ITEM = 3, R_BOX = 10, R_D = 1536 };

struct gpucc_ctl {
    uint32_t turn;
    int32_t cmd, rc, ask;           /* ask: H_* of the helper's side */
    int32_t helper, program, verbose, test;
    char note[200];                 /* why something failed, for GPUCC_OFFLOAD_VERBOSE */
    double start_ms;
    int64_t off, len, next_off, next_len, reserve, code_key;
    int32_t slot, blas;
    void* slots[2]; void* code;     /* addresses in the helper */
    struct { int32_t tc, ta, tb, mode; int64_t n, m, k, lda, ldb, ldc; int64_t a, b, c, w; double fs, fb; int64_t is, ib, chunk; } mm;
    struct {
        int64_t D[R_D]; double F[3];
        int64_t at[R_ARR];          /* where each array's first copied byte lies in the block */
        int64_t iv[R_IV]; double fv[R_FV]; int64_t cells[4];
        int64_t t, op, steps;       /* a host operation: its number, the step; steps done at the end */
        int32_t holds[R_ARR]; char role[R_ARR][R_ARR];
        double launch_ns;
    } rg;
};
#endif
