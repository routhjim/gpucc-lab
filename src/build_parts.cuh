// Build parts: lets a build compile the device code of one .cu file in several pieces at once.
//
// By default (GPUCC_PARTS not given: the Makefile/nvcc build, or a plain compile of a .cu file) this
// header changes nothing and every kernel is compiled where it is written.
//
// build-hip.sh compiles a unit's device code once per part with -DGPUCC_PARTS=GPUCC_PART_<name>, in
// parallel, and links the pieces into the unit's one device image; the host side is compiled once,
// with all parts. Each kernel belongs to exactly one part. A source file says which with
//
//     #define GPUCC_KERNELS_IN GPUCC_PART_<name>
//     #include "build_parts.cuh"
//
// and every `__global__` kernel defined from there on (until the next such pair) belongs to that
// part. In a compile for another part those kernels stay declared, so host code can still launch
// them, but no code is generated for them (GNU `extern inline`: a definition that is never emitted),
// nor for the __device__ functions only they use. That trick does not work for `static` kernels or
// for cub's kernel templates; those belong to GPUCC_PART_HOST, the one device piece that also
// compiles the host-side code (which is what launches them), and are kept out of the other pieces
// with `#if GPUCC_PARTS & GPUCC_PART_HOST`.
//
// Adding a kernel: nothing to do, it joins the part of the code around it. A kernel generated in
// two pieces is a duplicate-symbol error when build-hip.sh links the device image.
//
// No include guard: the second half runs on every inclusion.
#ifndef GPUCC_PART_HOST
#define GPUCC_PART_HOST    0x0001u  // host code; static kernels; cub; lexer and structural index
#define GPUCC_PART_MISC    0x0002u  // arch_d.cu: every kernel not listed below
#define GPUCC_PART_DECL    0x0004u  // arch_d.cu: main declaration pass kernels
#define GPUCC_PART_DECL2   0x0200u  // arch_d.cu: deferred declaration kernels; k_decl_pass
#define GPUCC_PART_CG_ASM  0x0008u  // arch_d.cu: k_arch_d_parse_to_ir<true, true>
#define GPUCC_PART_CG      0x0010u  // arch_d.cu: k_arch_d_parse_to_ir<false, false>
#define GPUCC_PART_OPT     0x0020u  // gpu_ir.cuh, gpu_ir_opt2.cuh: optimizer and x86 lowering kernels
#define GPUCC_PART_VREG    0x0400u  // gpu_ir_vreg_k.cuh: registers for whole functions (GPUCC_VREGS)
#define GPUCC_PART_PP_VFS  0x0040u  // gpu_preprocess.cuh: pass 0 (per-file) kernels
#define GPUCC_PART_PP_SKEL 0x0080u  // gpu_preprocess.cuh: skeleton and splitting kernels
#define GPUCC_PART_PP_EXP  0x0100u  // gpu_preprocess.cuh: macro expansion kernels
#ifndef GPUCC_PARTS
#define GPUCC_PARTS 0xFFFFFFFFu
#endif
#endif

#ifdef GPUCC_KERNELS_IN
#if (GPUCC_PARTS) & (GPUCC_KERNELS_IN)
#ifdef GPUCC_KERNELS_SKIPPED
#undef GPUCC_KERNELS_SKIPPED
#pragma pop_macro("__global__")
#endif
#else
#ifndef GPUCC_KERNELS_SKIPPED
#define GPUCC_KERNELS_SKIPPED 1
#pragma push_macro("__global__")
#undef __global__
#define __global__ extern inline __attribute__((gnu_inline, global))
#endif
#endif
#undef GPUCC_KERNELS_IN
#endif
