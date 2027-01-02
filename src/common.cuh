#pragma once
#include <cuda_runtime.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <atomic>
#include "build_parts.cuh"

// Loads of memory another thread may be writing in the same kernel (see hip-compat/cuda_runtime.h).
#ifndef GPUCC_VLOAD
#define GPUCC_VLOAD(p) (*(const volatile __typeof__(*(p))*)(p))
#define GPUCC_VLOAD_ACQ(p) GPUCC_VLOAD(p)
#define GPUCC_ACQUIRE() ((void)0)
#endif
#ifndef GPUCC_REJOIN
#define GPUCC_REJOIN() ((void)0)  /* only needed on AMD (see hip-compat) */
#endif

#ifndef GPUCC_DEFAULT_STACK_BYTES
#define GPUCC_DEFAULT_STACK_BYTES 98304
#endif

// A port may define GPUCC_CUDA_FAIL_NOTE(err) to add detail to a failed call (hip-compat: memory asked
// for and free, other processes on the GPU, when the error is out of memory).
#ifndef GPUCC_CUDA_FAIL_NOTE
#define GPUCC_CUDA_FAIL_NOTE(err) ((void)0)
#endif
#ifndef GPUCC_CUDA_TRY_AGAIN
#define GPUCC_CUDA_TRY_AGAIN(err, tries) false
#endif
// The end after a failed GPU call: what main.cu registered (it removes the objects of this command, so that none is left
// half written or from an earlier compile), then exit status 1. Not by exit(): other threads may be in the middle of a GPU
// call, and the run-time's destructors under them end in abort().
inline void (*gpucc_fail_cleanup)() = nullptr;
inline void gpucc_gpu_give_up() {
    static std::atomic<int> once{0};
    if (once.exchange(1)) for (;;) pause();      // another thread is at it
    if (gpucc_fail_cleanup) gpucc_fail_cleanup();
    fflush(stdout);
    fflush(stderr);
    _exit(1);
}
// (`call` is made again when the device had no memory for it: a run-time call that failed has done nothing)
#define CUDA_CHECK(call) do { \
    cudaError_t _err; \
    for (int _tries = 0; (_err = (call)) != cudaSuccess && GPUCC_CUDA_TRY_AGAIN(_err, _tries); _tries++) {} \
    if (_err != cudaSuccess) { \
        fprintf(stderr, "[CUDA ERROR] %s:%d: %s (%d)\n", __FILE__, __LINE__, cudaGetErrorString(_err), (int)_err); \
        GPUCC_CUDA_FAIL_NOTE(_err); \
        gpucc_gpu_give_up(); \
    } \
} while (0)

// Per-thread GPU stack size. Upstream (NVIDIA) uses 48 KB; on this port SQLite needs 40 KB and the
// recursive parser kernels have no static bound, so the default is 96 KB. GPUCC_STACK_KB overrides it.
inline size_t gpucc_stack_bytes() {
    static const size_t v = []() -> size_t {
        const char* e = getenv("GPUCC_STACK_KB");
        long kb = e ? atol(e) : 0;
        return (kb >= 16 && kb <= 4096) ? (size_t)kb * 1024u : (size_t)GPUCC_DEFAULT_STACK_BYTES;
    }();
    return v;
}

struct GpuDevInfo {
    int    sm_count;
    int    cc_major;
    int    cc_minor;
    size_t vram_bytes;
};

inline const GpuDevInfo& gpu_dev_info() {
    static GpuDevInfo info = []() {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceProp p{};
        cudaGetDeviceProperties(&p, dev);
        return GpuDevInfo{
            p.multiProcessorCount > 0 ? p.multiProcessorCount : 40,
            p.major,
            p.minor,
            p.totalGlobalMem
        };
    }();
    return info;
}

template <typename KernelT>
inline void gpu_prefer_max_l1(KernelT kernel) {
    if (gpu_dev_info().cc_major >= 7) {
        cudaFuncSetAttribute((const void*)kernel,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxL1);
    }
}

// ============================================================
// Architecture Selection
// ============================================================
enum GpuArchMode : int {
    ARCH_A_TU_THREAD    = 0, // 1 TU per CUDA thread (naive SIMT baseline)
    ARCH_B_TU_WARP      = 1, // 1 TU per CUDA warp (warp-cooperative lex + sym)
    ARCH_C_FUNC_DIRECT  = 2, // Data-Parallel DFA Lexer + Structural Index + Length-Sorted 1-Thread-per-Func Direct Codegen
    ARCH_D_IR_PIPELINE  = 3, // Data-Parallel Frontend + Multi-Kernel IR (Parse->3AC IR, GPU Opt+RegAlloc, Parallel x86 Lower, Parallel ELF)
};

// Codegen / ABI compile flags (passed via CLI -> TuEnv::compile_flags)
enum CompileFlags : uint32_t {
    CF_NONE          = 0,
    CF_KERNEL_MODEL  = 1u << 0, // -mcmodel=kernel: direct RIP-rel PC32 (no GOTPCREL)
    CF_NO_SSE        = 1u << 1, // -mno-sse / -mno-sse2: never save XMM regs in variadic prologues!
    CF_UNSIGNED_CHAR = 1u << 2, // -funsigned-char: plain `char` is unsigned
    CF_INLINE_SMALL  = 1u << 3, // inline plain static helpers at their call sites (is_inline_asm == 5)
    CF_INLINE_LOOPS  = 1u << 4, // also inline helpers over INL5_SMALL_TOKS tokens that contain a loop (GPUCC_INLINE_LOOPS=1)
    // Tuning fields for CF_INLINE_SMALL (0 = built-in default; set by GPUCC_INLINE_MAX_TOKS / GPUCC_INLINE_BUDGET):
    CF_INL_GROWTH_SHIFT = 5,    // 3 bits: per-function budget = INL5_REL_BASE + this * (the function's own tokens)
    CF_INL_COLD_SHIFT   = 8,    // 8 bits: largest callee body inlined at a call site outside any loop, in units of 8 tokens
    CF_INL_MAXTOK_SHIFT = 16,   // 8 bits: largest callee body that may be inlined, in units of 32 tokens
    CF_INL_BUDGET_SHIFT = 24,   // 8 bits: callee tokens one function may absorb, in units of 256 tokens
};

// ---- Kernel mode: the one list of what it switches off ----
// Kernel code is built with -mcmodel=kernel and -mno-sse. What
// those two flags mean for code generation is decided by the functions below and nowhere else: a stage
// asks one of them instead of testing CF_KERNEL_MODEL / CF_NO_SSE itself, so a new consumer cannot
// forget a rule and the rules can be read in one place.
//   cf_hosted(cf)       not kernel mode. In kernel mode: globals are reached RIP-relative or by a 32-bit
//                       absolute address, never through the GOT (FuncCompilerT::is_kernel_model); no red
//                       zone, and only leaf functions with nothing in memory lose their frame (the
//                       optimizer's O2C_HOSTED bit is cleared: cf_red_zone); no instruction-set extension
//                       and no padding beyond 16-byte functions (target_cfg(): cf_target_ext)
//   cf_jump_tables(cf)  a dense switch and `goto *` dispatch through a table of offsets in .text. Not in
//                       kernel mode (retpoline builds allow no indirect jump of the compiler's own):
//                       compare trees / chains instead
//   cf_hosted_opt(cf)   the front end's expansions for hosted code: static helpers inlined at their call
//                       sites, small constant memcpy / memmove / memset and abs as moves, padding-only asm
//                       statements dropped. Kernel mode inlines only what it must (asm helpers and their
//                       wrappers, k_classify_trivial)
//   cf_sse(cf)          XMM registers may be used (variadic prologues save them, floating point exists)
//   cf_inline_math(cf)  fabs / sqrt / the classification builtins as SSE instructions
//   cf_vectorize(cf)    the loop vectoriser may run (the target table then decides: avx2, vector_bits)
//   cf_byte_loads(cf)   bytes read one by one and joined by shifts become one load (docs/cgfix.md). Not in
//                       kernel mode, where four reads of a device register must stay four reads (hosted code
//                       refuses the merge for what the volatile scan of docs/facts.md marks)
//   cf_tbaa(cf)         loads and stores may be told apart by the types of their lvalues (docs/facts.md). Not in
//                       kernel mode, which is built with -fno-strict-aliasing
//   cf_cold_layout(cf)  arms that __builtin_expect calls unlikely are marked for the lowering to place
//                       behind the function. Not in kernel mode (not tested there; the kernel's sections and
//                       objtool-style tools expect a function's code in one piece)
__host__ __device__ __forceinline__ bool cf_hosted(uint32_t cf)      { return (cf & CF_KERNEL_MODEL) == 0u; }
__host__ __device__ __forceinline__ bool cf_red_zone(uint32_t cf)    { return cf_hosted(cf); }
__host__ __device__ __forceinline__ bool cf_target_ext(uint32_t cf)  { return cf_hosted(cf); }
__host__ __device__ __forceinline__ bool cf_jump_tables(uint32_t cf) { return cf_hosted(cf); }
__host__ __device__ __forceinline__ bool cf_hosted_opt(uint32_t cf)  { return cf_hosted(cf) && (cf & CF_INLINE_SMALL) != 0u; }
__host__ __device__ __forceinline__ bool cf_sse(uint32_t cf)         { return (cf & CF_NO_SSE) == 0u; }
__host__ __device__ __forceinline__ bool cf_inline_math(uint32_t cf) { return cf_sse(cf); }
__host__ __device__ __forceinline__ bool cf_vectorize(uint32_t cf)   { return cf_hosted(cf) && cf_sse(cf); }
__host__ __device__ __forceinline__ bool cf_byte_loads(uint32_t cf)  { return cf_hosted(cf); }
__host__ __device__ __forceinline__ bool cf_tbaa(uint32_t cf)        { return cf_hosted(cf); }
__host__ __device__ __forceinline__ bool cf_cold_layout(uint32_t cf) { return cf_hosted(cf); }

// ---- Target configuration for device code ----
// The fields of the target table (src/target_desc.hpp) that GPU stages decide by, as one small
// struct: a member of every TuEnv (uploaded with it) and a by-value argument of the kernels that
// see no TuEnv. The host fills it per compile with target_cfg(); nothing on the device reads the
// environment. Placement (docs/autotune.md):
//   func_align   16|32|64: alignment of every function start and of .text
//   func_pad     every function starts this many bytes after an aligned address (measurement only)
//   loop_align   16|32|64: loop heads (targets of backward jumps) are padded with NOPs to this
//                alignment, counted from the aligned address before the function; 1 = "fit" only;
//                0 = none
//   loop_align_max_pad  a loop head that needs more padding than this is left where it is, except
//                that a loop of at most one cache line which would lie across a line boundary is
//                still moved ("fit"; needs func_align >= 64)
//   loop_align_max_ops  padding depends on the byte position, so a function with aligned loops is
//                lowered by one lane instead of 32: larger functions are not worth that, they are
//                lowered in parallel as without loop alignment
enum TgtIsa : uint32_t {
    TGT_BMI1 = 1u << 0, TGT_BMI2 = 1u << 1, TGT_LZCNT = 1u << 2, TGT_POPCNT = 1u << 3,
    TGT_MOVBE = 1u << 4, TGT_AVX2 = 1u << 5, TGT_FMA = 1u << 6, TGT_AVX512 = 1u << 7,
    // not an instruction set: the core forwards a store to a plain `mov reg, [rbp/rsp + disp]` load of the
    // same slot at rename (field mem_renaming), so such a load is better left as a mov than folded into
    // an instruction with a memory operand
    TGT_MEM_RENAME = 1u << 16,
    // not an instruction set either: GPUCC_NO_COLD_LAYOUT=1, the lowering leaves arms that __builtin_expect
    // calls unlikely where the source has them (ir_cold_mark; set by the host for the lowering kernel only)
    TGT_NO_COLD_LAYOUT = 1u << 17,
    TGT_JTAB_LINE = 1u << 18,     // nor this: the code in front of a jump table is kept inside one 64-byte line (field jtab_line)
    TGT_FP_CONTRACT = 1u << 20,   // nor this: a*b+c may become one fused operation (-ffp-contract=fast and what implies it; needs TGT_FMA)
    TGT_JTAB_MOVE = 1u << 19,     // and a dispatch block that one jump alone leads to stands in the place of that jump (jtab_line=2)
};
// An asm statement (IR_INLINE_ASM, IR_RAW_BYTES, IR_ASM_BARRIER) whose effects are known: r2 = IR_ASM_KNOWN | IR_ASM_*, aux = the general registers it
// reads | those it writes << 16 (its clobbers too). It always overwrites the flags. To the passes it is a call with registers of its own: it may read and
// write all memory that a callee could reach; one with IR_ASM_REGS touches registers only. r2 = 0: nothing is known, and no pass runs on the function
// (kernel code; `asm goto`; rsp, rbp or a callee-saved register among its registers; labels, sections or the stack in its text).
#define IR_ASM_KNOWN 0xA0u
#define IR_ASM_XMM   1u       // it reads or writes XMM registers: counts as all of them
#define IR_ASM_REGS  2u       // no memory, not volatile

// Transforms of the code generator that can be switched off (TargetCfg::fe_off; GPUCC_FE_OFF=<number>).
enum FeOff : uint16_t {
    FE_NO_EXTERN_INLINE = 1u << 0,   // keep calls of functions with external linkage (also set by -fPIC: they may be replaced at load time)
    FE_NO_SELF_INLINE   = 1u << 1,   // no copies of a recursive function inside itself
    FE_NO_UNROLL        = 1u << 2,   // short loops with a constant trip count stay loops
    FE_NO_CONST_CALL    = 1u << 3,   // __ctype_b_loc() and the like are called in the loop, every time (gpu_cg_constcall.cuh)
    FE_NO_FP_FOLD       = 1u << 5,   // floating-point arithmetic on constants happens when the program runs (also set by -frounding-math)
    FE_PIC              = 1u << 6,   // (no transform) -fPIC, -fpic: code for a shared library, see sym_via_got()
    FE_NO_TAIL_LOOP     = 1u << 8,   // a function that ends in a call of itself calls itself (also set by -fno-optimize-sibling-calls)
    FE_NO_WIDER_INLINE  = 1u << 7,   // the limits for inlining without their two exceptions: tables count as code, and recursive functions have the same limit as others
    FE_NO_RET_LAYOUT    = 1u << 9,   // `if (c) return x;` in a loop stays in the loop's code
    FE_NO_ONCE_INLINE   = 1u << 10,  // a static function that is used once, in a call, has the same limits for inlining as others
    FE_NONPIE           = 1u << 13,  // (no transform) the program is not position-independent: see cli_nonpie() and O2_SW_ABSMEM
    FE_NO_LABEL_TABLE   = 1u << 11,  // `goto *tab[i]` loads the label's number from tab and dispatches on that
    FE_NO_ASM_OPT       = 1u << 12,  // a function with an asm statement is not optimised (what the statement reads and writes is not written down, see IR_ASM_KNOWN)
    FE_NO_WIDE_INDEX    = 1u << 4,   // `int` arithmetic in a subscript wraps at 32 bits (also set by -fwrapv, -fno-strict-overflow)
};
struct TargetCfg {
    uint32_t isa;                 // TgtIsa bits: instruction sets the generated code may use (none in kernel builds), core properties
    uint8_t  func_align;
    uint8_t  func_pad;
    uint8_t  loop_align;
    uint8_t  loop_align_max_pad;
    uint16_t memcpy_inline_max;   // largest constant-size memcpy / memset expanded in line, bytes
    uint16_t jtab_max_entries;    // a switch gets a jump table when it has at least jtab_min_cases
    uint8_t  jtab_min_cases;      //   cases whose values span at most jtab_density * cases + 8 and at
    uint8_t  jtab_density;        //   most jtab_max_entries table entries
    uint8_t  cmov_max_ops;        // if-conversion: 0 = none, 1 = one-op arms, more = arms of up to that many ops (the optimizer does at most 4)
    uint16_t fe_off;              // FeOff bits: front-end transforms switched off (0 = all on)
    uint32_t loop_align_max_ops;  // functions of more IR ops than this get no loop alignment (0 = no limit)
};
// The values every field had before the table existed (also what a zero-filled TuEnv must not be used with).
__host__ __device__ __forceinline__ TargetCfg target_cfg_baseline() {
    TargetCfg c{}; c.func_align = 16; c.memcpy_inline_max = 64; c.jtab_max_entries = 1024;
    c.jtab_min_cases = 5; c.jtab_density = 4; c.cmov_max_ops = 4;
    return c;
}
__host__ __device__ __forceinline__ uint32_t place_func_mask(const TargetCfg& t) {
    return (t.func_align == 32u || t.func_align == 64u) ? (uint32_t)t.func_align - 1u : 15u;
}
// The entries are IR ops, so the bound on them also limits the IR's growth (at most 1024).
__host__ __device__ __forceinline__ bool sw_jtab_dense(const TargetCfg& t, uint32_t num_cases, uint64_t range) {
    const uint64_t cap = t.jtab_max_entries < 1024u ? t.jtab_max_entries : 1024u;
    return t.jtab_min_cases != 0u && num_cases >= t.jtab_min_cases && range <= cap &&
           range <= (uint64_t)t.jtab_density * num_cases + 8ull;
}

// ============================================================
// F: front-end facts per IR op (docs/facts.md). A side array parallel to the IR arena, one 32-bit
// word per op, written by the IR recorder for every op it emits and kept next to the op by every
// stage that copies or moves ops. 0 = nothing known; a pass that gets no array behaves as if every
// word were 0.
//   bits 0-2   loop depth of the op in the source (0..7, 7 = that or deeper; an inlined body adds
//              its own loops to those around the call)
//   bit  3     cold: on a path the source marks unlikely
//   for a load or store emitted for one C lvalue (everything else has these bits 0):
//   bits 4-6   type class of the lvalue (IRF_C_*). 0 = nothing is known about the access: it may
//              touch an object of any type and it may be volatile, so it is never removed, moved or
//              merged. Every other value says "an ordinary access of a non-volatile lvalue".
//   bit  7     class 0: no volatile access all the same (IRF_NONVOL). Else:
//              the struct id below is the type id itself (else a hash of it)
//   bits 8-18  struct id (0 = none): the struct type whose direct member the lvalue is, or lies in
//   bits 19-31 byte offset of that member in the struct
//   for a call:
//   bit  4     the callee writes no memory the program can read back (IRF_CALL_NOWRITE)
//   bit  5     the callee takes nothing and returns the same pointer every time (IRF_CALL_CONST)
//   for a jump (IR_JMP, IR_JCC):
//   bit  8     part of the dispatch of a `switch` (IRF_SWITCH). The dispatch stands behind the cases, so its jumps
//              go backward and are no loops
// ============================================================
#define IRF_DEPTH_MASK   7u
#define IRF_COLD         8u
#define IRF_CLS_SHIFT    4
#define IRF_CLS_MASK     (7u << IRF_CLS_SHIFT)
#define IRF_C_NONE       0u    // unknown access (see above)
#define IRF_C_I16        1u    // short, unsigned short, 2-byte enums
#define IRF_C_I32        2u    // int, unsigned, 4-byte enums
#define IRF_C_I64        3u    // long, long long and their unsigned variants, 8-byte enums
#define IRF_C_PTR        4u    // every pointer type (object and function pointers alike)
#define IRF_C_F32        5u
#define IRF_C_F64        6u    // double
#define IRF_C_ANY        7u    // ordinary access that may alias every type: character types, bool, long
                               // double, a member reached through a union, and everything when
                               // type-based rules are off
#define IRF_SID_EXACT    (1u << 7)
#define IRF_NONVOL       (1u << 7)        // on an access of class 0 (all else 0): what it touches is unknown, but nothing volatile was named
#define IRF_SID_SHIFT    8
#define IRF_SID_MASK     (0x7FFu << IRF_SID_SHIFT)
#define IRF_OFF_SHIFT    19
#define IRF_OFF_MAX      0x1FFFu
#define IRF_ACC_MASK     0xFFFFFFF0u      // everything that describes the access (not the place)
#define IRF_CALL_NOWRITE (1u << 4)
#define IRF_CALL_CONST   (1u << 5)
#define IRF_SWITCH       (1u << 8)
#define IRF_PLACE_MASK   (IRF_DEPTH_MASK | IRF_COLD)
__host__ __device__ __forceinline__ uint32_t irf_cls(uint32_t f) { return (f & IRF_CLS_MASK) >> IRF_CLS_SHIFT; }
// certainly no volatile access?
__host__ __device__ __forceinline__ bool irf_nonvol(uint32_t f) { return (f & (IRF_CLS_MASK | IRF_NONVOL)) != 0u; }
__host__ __device__ __forceinline__ uint32_t irf_sid(uint32_t f) { return (f & IRF_SID_MASK) >> IRF_SID_SHIFT; }
__host__ __device__ __forceinline__ uint32_t irf_off(uint32_t f) { return f >> IRF_OFF_SHIFT; }
// The struct part of a fact word for member offset `off` of struct type `tid` (0 when it does not fit).
__host__ __device__ __forceinline__ uint32_t irf_mk_field(uint32_t tid, uint32_t off) {
    if (off >= IRF_OFF_MAX) return 0u;
    const bool exact = (tid != 0u && tid < 0x7FFu);
    const uint32_t sid = exact ? tid : (1u + (uint32_t)(((uint64_t)tid * 0x9E3779B1ull) >> 7) % 0x7FFu);
    return (sid << IRF_SID_SHIFT) | (exact ? IRF_SID_EXACT : 0u) | (off << IRF_OFF_SHIFT);
}
// May two accesses through pointers overlap as far as their fact words tell? (true = cannot rule it
// out.) For accesses that are not known to be at the same address. An access of class 0 may overlap
// anything. Otherwise:
//   R1  both have a type class other than "any" and the classes differ: no overlap (C11 6.5p7: an
//       object is accessed through an lvalue of a compatible type, its signed / unsigned variant, or
//       a character type; the classes merge every pair of types that rule allows, and more).
//   R2  both name a member of the same struct type, at different offsets: no overlap (two objects of
//       one struct type are the same object or disjoint; direct members of one object are disjoint).
//       With a hashed struct id "the same type" is not certain; the claim then stands on R3's ground
//       and is made only where R3 would make it.
//   R3  (`r3`) both name a member, of different struct types, and both have a type class other than
//       "any": no overlap (an lvalue `p->m` designates a member of an object of p's struct type;
//       neither struct can hold the other's member at the place in question, because a fact names
//       the innermost struct of its access path).
// The code generator emits no struct ids and only the class "any" under -fno-strict-aliasing and
// -mcmodel=kernel, so none of the three rules can fire there.
__host__ __device__ __forceinline__ bool irf_may_alias(uint32_t fa, uint32_t fb, bool r3) {
    const uint32_t ca = irf_cls(fa), cb = irf_cls(fb);
    if (ca == IRF_C_NONE || cb == IRF_C_NONE) return true;
    const bool typed = (ca != IRF_C_ANY && cb != IRF_C_ANY);
    if (typed && ca != cb) return false;                                                               // R1
    const uint32_t sa = irf_sid(fa), sb = irf_sid(fb);
    if (sa == 0u || sb == 0u) return true;
    if (sa == sb && ((fa ^ fb) & IRF_SID_EXACT) == 0u) {
        if (irf_off(fa) == irf_off(fb)) return true;
        return !(((fa & fb & IRF_SID_EXACT) != 0u) || (typed && r3));                                 // R2
    }
    return !(typed && r3);                                                                           // R3
}

// `volatile` (the type system drops the qualifier; docs/facts.md). k_fx_vol (arch_d.cu) fills one
// buffer per compile:
//   words [0, FXV_BLOOM_WORDS)   Bloom filter (two bits per entry) over the hashes of identifiers that
//                                are, at file scope, declared with the keyword or with a type name that
//                                was: as a variable or function (FXV_VAR), as a member (FXV_MEMBER) or
//                                as a type name (FXV_TYPE). The kind is mixed into the hash.
//   word  FXV_COUNT              number of places found
//   word  FXV_CHANGED            the round added something to the filter
//   from  FXV_MAPS               one bit per 8 tokens of the wave's token stream, then of the PCH's:
//                                code compiled from this block may contain a volatile access that no
//                                name gives away (the keyword in a body or a parameter list, a
//                                volatile type name used there, __auto_type)
#define FXV_BLOOM_WORDS 2048u
#define FXV_COUNT       2048u
#define FXV_CHANGED     2049u
#define FXV_MAPS        2050u
#define FXV_BLK_SHIFT   3u                                    // tokens per map bit: 2^3
#define FXV_MAP_WORDS(ntok) (((ntok) >> (FXV_BLK_SHIFT + 5u)) + 1u)
#define FXV_VAR         1u
#define FXV_MEMBER      2u
#define FXV_TYPE        3u
__host__ __device__ __forceinline__ uint64_t fxv_mix(uint64_t h, uint32_t kind) { return (h ^ ((uint64_t)kind << 61)) * 0x9E3779B97F4A7C15ull; }
__host__ __device__ __forceinline__ bool fxv_has(const uint32_t* b, uint64_t h, uint32_t kind) {
    const uint64_t m = fxv_mix(h, kind);
    const uint32_t b1 = (uint32_t)(m >> 48), b2 = (uint32_t)(m >> 28) & 0xFFFFu;
    return ((b[b1 >> 5] >> (b1 & 31u)) & 1u) != 0u && ((b[b2 >> 5] >> (b2 & 31u)) & 1u) != 0u;
}

// F knobs (host): what the code generator may record. Bit 0 (FXE_RECORD): the facts array is written
// (GPUCC_FACTS=0 turns it off). Bit 1 (FXE_TBAA): type-based facts; cleared by -fno-strict-aliasing
// (gpucc_fx_strict(false)) and, in the back end, for -mcmodel=kernel.
inline __host__ bool& gpucc_fx_strict_ref() { static bool s = true; return s; }
inline __host__ void gpucc_fx_strict(bool on) { gpucc_fx_strict_ref() = on; }
// 32-bit pointers, `T * __attribute__((gpucc_ptr32))` (docs/ptr32.md): the forms of the stored value v.
//   4G        the address
//   34G, 10G  below 2^31 the address; from there on the address is v << 4 (34G) or v << 2 (10G), which makes an
//             overflow window [2^35, 2^36) or [2^33, 2^34) in units of 16 or 4 bytes. The codes from GPUCC_P32_TAB
//             on are no window: they number the pointers that fit neither form, and the pointer stands in a
//             table at address v * 8 (just below the 34G window).
// runtime/gpucc_ptr32.c has the same numbers.
#define GPUCC_P32_TAB 0xFC000000u
#define GPUCC_P32_ENC 0x1FFF0000u   // here lies the address of the function that stubs of IR_P32_ENC call
enum GpuccP32Form : uint8_t { P32_OFF, P32_4G, P32_34G, P32_10G };
inline __host__ GpuccP32Form& gpucc_p32_form_ref() { static GpuccP32Form f = P32_34G; return f; }
inline __host__ bool& gpucc_p32_nocheck_ref() { static bool off = false; return off; }   // -fno-ptr32-check (docs/ptr32.md)
inline __host__ bool& gpucc_short_enums() { static bool b = false; return b; }   // -fshort-enums (FXE_SHORT_ENUM)
inline __host__ uint32_t gpucc_fx_knobs() {
    static const bool rec = []() { const char* e = getenv("GPUCC_FACTS"); return !(e && e[0] == '0'); }();
    return rec ? (1u | (gpucc_fx_strict_ref() ? 2u : 0u)) : 0u;
}

// Inlining limits (class 5). A callee body of at most INL5_SMALL_TOKS tokens is "small".
static constexpr uint32_t INL5_SMALL_TOKS    = 96u;
static constexpr uint32_t INL5_DEF_MAX_TOKS  = 96u;
static constexpr uint32_t INL5_TABLE_TOKS    = 2048u;   // longest body looked through for tables, whose tokens do not count
static constexpr uint32_t INL5_DEF_BUDGET    = 4096u;
static constexpr uint32_t INL5_DEF_COLD_TOKS = 96u;    // = INL5_SMALL_TOKS: no extra limit outside loops by default
static constexpr uint32_t INL5_EXT_COLD_TOKS = 32u;    // the same for a callee with external linkage: its own copy stays in the object, so size only grows
static constexpr uint32_t INL5_MAX_DEPTH     = 8u;     // nested inlined bodies
static constexpr uint32_t INL5_REL_NUM       = 4u;     // per-function budget = min(budget, INL5_REL_BASE + INL5_REL_NUM * own tokens)
static constexpr uint32_t INL5_REL_BASE      = 256u;
inline __host__ __device__ uint32_t inl5_max_toks(uint32_t cf) {
    uint32_t v = (cf >> CF_INL_MAXTOK_SHIFT) & 255u;
    return v ? v * 32u : INL5_DEF_MAX_TOKS;
}
inline __host__ __device__ uint32_t inl5_budget(uint32_t cf) {
    uint32_t v = (cf >> CF_INL_BUDGET_SHIFT) & 255u;
    return v ? v * 256u : INL5_DEF_BUDGET;
}
inline __host__ __device__ uint32_t inl5_cold_toks(uint32_t cf) {
    uint32_t v = (cf >> CF_INL_COLD_SHIFT) & 255u;
    return v ? v * 8u : INL5_DEF_COLD_TOKS;
}
// Callee tokens a function (or parallel chunk) of `toks` body tokens may absorb: grows with the function, so that
// short wrappers do not each become a copy of everything below them.
inline __host__ __device__ uint32_t inl5_fn_budget(uint32_t cf, uint32_t toks) {
    uint32_t b = inl5_budget(cf);
    uint32_t g = (cf >> CF_INL_GROWTH_SHIFT) & 7u;
    uint32_t t = toks * (g ? g : INL5_REL_NUM) + INL5_REL_BASE;
    return (t < b) ? t : b;
}
// Self-inlining (docs/inlining.md): the callee tokens a recursive function of `toks` body tokens may absorb as copies
// of itself. (k_generate's IR arena is sized for a growth factor of 7.)
static constexpr uint32_t INL5_SELF1_TOKS = 256u;   // longest body of a function that calls itself from one place
static constexpr uint32_t INL5_ONCE_TOKS  = 256u;   // longest body of a static function that one call in its file uses, and nothing else
static constexpr uint32_t INL5_ONCE_ARRAY = 256u;   // ... unless it has an array of more elements: a caller that calls itself would need that stack every time
static constexpr uint32_t INL5_SELF_DEPTH = 4u;     // most levels of copies
inline __host__ __device__ uint32_t inl5_self_budget(uint32_t cf, uint32_t toks) {
    const uint32_t b = inl5_budget(cf), t = toks * 7u + INL5_REL_BASE;
    return (t < b) ? t : b;
}
// Levels of copies for a body of `toks` tokens with `calls` calls of itself: every level is complete or absent.
inline __host__ __device__ uint32_t inl5_self_levels(uint32_t cf, uint32_t toks, uint32_t calls) {
    const uint32_t cap = inl5_self_budget(cf, toks);
    uint32_t sum = 0u, lvl = toks, d = 0u;
    while (d < INL5_SELF_DEPTH) {
        lvl *= calls; sum += lvl;
        if (calls == 0u || sum > cap) break;
        d++;
    }
    return d;
}
// Extra IR room a function of `toks` body tokens gets for inlined callee bodies (ops).
inline __host__ __device__ uint32_t inl5_ir_allow(uint32_t cf, uint32_t toks, bool self_calls = false) {
    if (!cf_hosted_opt(cf)) return 0u;
    uint32_t t = inl5_fn_budget(cf, toks);
    if (self_calls) { const uint32_t s = inl5_self_budget(cf, toks); if (s > t) t = s; }
    return (t + (t >> 1) + 64u) * 6u;       // 6 IR ops per token, as for the function's own tokens
}
// Short loops with a constant trip count (try_unroll_for): limits.
static constexpr uint32_t UNR_MAX_TRIP = 8u;        // iterations
static constexpr uint32_t UNR_VEC_TRIP = 16u;       // ... when the body has intrinsics on vectors (the rounds of a cipher)
static constexpr uint32_t UNR_ARR_TRIP = 16u;       // ... when the body subscripts a local array by the counter
static constexpr uint32_t UNR_ARR_TOKS = 1280u;     // ... when the body subscripts a local array by the counter
static constexpr uint32_t UNR_VEC_TOKS = 2048u;     // ... when it has intrinsics, whose macros are many tokens for one instruction
static constexpr uint32_t UNR_MAX_TOKS = 288u;      // body tokens times iterations, inner loops multiplied out
static constexpr uint32_t JA_CALL2 = 1u << 24;     // d_job_alive: used in more than one place of its file, or not as a call
// Why a called function is not an inlining candidate (GPUCC_INLINE_TRACE=1 prints these per function).
enum InlFact : uint32_t {
    INLF_NOT_STATIC = 1u << 0,  // external linkage
    INLF_NO_INLINE  = 1u << 1,  // plain `static` without `inline` (informational: eligible)
    INLF_BIG        = 1u << 2,  // body over the token limit
    INLF_SIG        = 1u << 3,  // variadic, more than 8 parameters, or no usable type
    INLF_ASM        = 1u << 4,
    INLF_STATIC_LOC = 1u << 5,  // static local other than a `static const` object
    INLF_GOTO       = 1u << 6,
    INLF_SWITCH     = 1u << 7,  // informational: eligible
    INLF_VA         = 1u << 8,  // va_start / va_arg / va_end / va_copy
    INLF_ALLOCA     = 1u << 9,  // alloca, __builtin_return_address, __builtin_frame_address
    INLF_RECURSIVE  = 1u << 10,
    INLF_FUNC_NAME  = 1u << 11, // __func__ and friends would name the caller
    INLF_SHAPE      = 1u << 12, // body does not start with `{` or is tiny
    INLF_LOOP       = 1u << 13, // contains a loop (informational unless INLF_LOOP_BIG)
    INLF_LOOP_BIG   = 1u << 14, // loop in a body over INL5_SMALL_TOKS tokens: a function of its own gets registers
                                // for its loop variables, an inlined body mostly does not (see docs/inlining.md)
    INLF_ATTR_NO    = 1u << 15, // cgfix: __attribute__((noinline)) or ((cold)) on the definition
    INLF_REJECT     = INLF_LOOP_BIG | INLF_NOT_STATIC | INLF_BIG | INLF_SIG | INLF_ASM | INLF_STATIC_LOC | INLF_GOTO |
                      INLF_VA | INLF_ALLOCA | INLF_RECURSIVE | INLF_FUNC_NAME | INLF_SHAPE | INLF_ATTR_NO,
};

// ============================================================
// Device utility functions
// ============================================================
__host__ __device__ __forceinline__ uint64_t fnv1a_hash(const char* s, uint32_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (uint32_t i = 0; i < len; i++) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

__host__ __device__ __forceinline__ bool dev_streq(const char* a, uint32_t alen, const char* b, uint32_t blen) {
    if (alen != blen) return false;
    for (uint32_t i = 0; i < alen; i++) {
        if (a[i] != b[i]) return false;
    }
    return true;
}

__host__ __device__ __forceinline__ bool dev_streq_cstr(const char* a, uint32_t alen, const char* cstr) {
    uint32_t i = 0;
    for (; i < alen; i++) {
        if (cstr[i] == '\0' || a[i] != cstr[i]) return false;
    }
    return cstr[i] == '\0';
}

__host__ __device__ __forceinline__ uint32_t dev_strlen(const char* s) {
    uint32_t n = 0;
    while (s[n]) n++;
    return n;
}

__host__ __device__ __forceinline__ bool is_ident_start_ch(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c == '$';
}

__host__ __device__ __forceinline__ bool is_ident_cont_ch(unsigned char c) {
    return is_ident_start_ch(c) || (c >= '0' && c <= '9');
}

__host__ __device__ __forceinline__ bool is_digit_ch(unsigned char c) {
    return (c >= '0' && c <= '9');
}

__host__ __device__ __forceinline__ bool is_xdigit_ch(unsigned char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

__host__ __device__ __forceinline__ bool is_space_ch(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v';
}

__host__ __device__ __forceinline__ int decode_escape_char(const char* s, uint32_t& i, uint32_t end) {
    if (i >= end) return 0;
    char c = s[i++];
    switch (c) {
        case 'a': return '\a';
        case 'b': return '\b';
        case 'f': return '\f';
        case 'n': return '\n';
        case 'r': return '\r';
        case 't': return '\t';
        case 'v': return '\v';
        case '\\': return '\\';
        case '\'': return '\'';
        case '"': return '"';
        case '?': return '?';
        case 'e': return 27;
        case 'x': {
            int val = 0;
            while (i < end && is_xdigit_ch((unsigned char)s[i])) {
                char d = s[i++];
                int v = (d >= '0' && d <= '9') ? (d - '0') :
                        (d >= 'a' && d <= 'f') ? (d - 'a' + 10) : (d - 'A' + 10);
                val = (val << 4) | v;
            }
            return val;
        }
        default:
            if (c >= '0' && c <= '7') {
                int val = c - '0';
                for (int k = 0; k < 2 && i < end && s[i] >= '0' && s[i] <= '7'; k++) {
                    val = (val << 3) | (s[i++] - '0');
                }
                return val;
            }
            return (unsigned char)c;
    }
}
// Value of a character constant in a preprocessor condition, s[p] behind the opening quote; p moves behind the closing one.
// (Plain `char` counts as signed here, also with -funsigned-char.)
__host__ __device__ inline int64_t pp_char_const(const char* s, uint32_t& p, uint32_t n, bool wide) {
    uint64_t v = 0; uint32_t cnt = 0;
    while (p < n && s[p] != '\'') {
        int c;
        if (s[p] == '\\') { p++; c = decode_escape_char(s, p, n); } else c = (unsigned char)s[p++];
        v = wide ? (uint64_t)(int64_t)c : (v << 8) | (uint64_t)(c & 0xFF);
        cnt++;
    }
    if (p < n) p++;
    if (wide) return (int64_t)v;
    return cnt == 1u ? (int64_t)(int8_t)v : (int64_t)(int32_t)v;
}

// ============================================================
// Token Kinds (C99 + essential glibc/GNU compatibility tokens)
// ============================================================
enum TokKind : uint8_t {
    TK_EOF = 0,
    TK_IDENT,
    TK_INT,
    TK_FLOAT,
    TK_STR,
    TK_CHAR,

    // C99 Keywords
    TK_AUTO,
    TK_BOOL,        // _Bool
    TK_BREAK,
    TK_CASE,
    TK_CHAR_KW,
    TK_COMPLEX,     // _Complex
    TK_CONST,
    TK_CONTINUE,
    TK_DEFAULT,
    TK_DO,
    TK_DOUBLE,
    TK_ELSE,
    TK_ENUM,
    TK_EXTERN,
    TK_FLOAT_KW,
    TK_FOR,
    TK_GOTO,
    TK_IF,
    TK_INLINE,
    TK_INT_KW,
    TK_LONG,
    TK_REGISTER,
    TK_RESTRICT,
    TK_RETURN,
    TK_SHORT,
    TK_SIGNED,
    TK_SIZEOF,
    TK_STATIC,
    TK_STRUCT,
    TK_SWITCH,
    TK_TYPEDEF,
    TK_UNION,
    TK_UNSIGNED,
    TK_VOID,
    TK_VOLATILE,
    TK_WHILE,

    // Essential GNU / C11 / glibc keywords
    TK_ATTRIBUTE,      // __attribute__
    TK_EXTENSION,      // __extension__
    TK_ASM,            // __asm__ / __asm / asm
    TK_TYPEOF,         // __typeof__ / typeof
    TK_ALIGNOF,        // __alignof__ / _Alignof
    TK_ALIGNAS,        // _Alignas
    TK_STATIC_ASSERT,  // _Static_assert
    TK_NORETURN,       // _Noreturn
    TK_THREAD,         // __thread / _Thread_local
    TK_BUILTIN_VA_LIST,
    TK_BUILTIN_VA_START,
    TK_BUILTIN_VA_ARG,
    TK_BUILTIN_VA_END,
    TK_BUILTIN_VA_COPY,
    TK_BUILTIN_OFFSETOF,
    TK_BUILTIN_EXPECT,
    TK_BUILTIN_CONSTANT_P,
    TK_BUILTIN_UNREACHABLE,
    TK_BUILTIN_BSWAP16,
    TK_BUILTIN_BSWAP32,
    TK_BUILTIN_BSWAP64,
    TK_BUILTIN_CLZ,
    TK_BUILTIN_CLZLL,
    TK_BUILTIN_CTZ,
    TK_BUILTIN_CTZLL,
    TK_BUILTIN_POPCOUNT,
    TK_BUILTIN_POPCOUNTLL,
    TK_BUILTIN_INF,
    TK_BUILTIN_NAN,
    TK_GENERIC,             // _Generic
    TK_AUTO_TYPE,           // __auto_type
    TK_BUILTIN_CHOOSE_EXPR, // __builtin_choose_expr
    TK_BUILTIN_TYPES_COMPAT,// __builtin_types_compatible_p
    TK_BUILTIN_TRAP,        // __builtin_trap
    TK_BUILTIN_PREFETCH,    // __builtin_prefetch
    TK_BUILTIN_EXTRACT_RET, // __builtin_extract_return_addr
    TK_BUILTIN_FFS,         // __builtin_ffs
    TK_BUILTIN_FFSLL,       // __builtin_ffsl / __builtin_ffsll
    TK_BUILTIN_OBJ_SIZE,    // __builtin_object_size / __builtin_dynamic_object_size
    TK_BUILTIN_RET_ADDR,    // __builtin_return_address
    TK_BUILTIN_FRAME_ADDR,  // __builtin_frame_address
    TK_BUILTIN_MEMCPY,      // __builtin_memcpy
    TK_BUILTIN_MEMSET,      // __builtin_memset
    TK_BUILTIN_MEMMOVE,     // __builtin_memmove
    TK_BUILTIN_MEMCMP,      // __builtin_memcmp
    TK_BUILTIN_STRLEN,      // __builtin_strlen
    TK_BUILTIN_ADD_OVF,     // __builtin_add_overflow
    TK_BUILTIN_SUB_OVF,     // __builtin_sub_overflow
    TK_BUILTIN_MUL_OVF,     // __builtin_mul_overflow
    TK_BUILTIN_ALLOCA,      // __builtin_alloca / __builtin_alloca_uninitialized
    TK_BUILTIN_GPUCC_MM,    // __builtin_gpucc_mm: one intrinsic of the *mmintrin.h headers (gen_gpucc_mm)
    TK_BUILTIN_GPUCC_VEC,   // __builtin_gpucc_vec: one vector instruction (loop vectoriser, src/gpu_vec_ops.hpp)
    TK_INT128,         // __int128
    TK_FLOAT32,        // _Float32
    TK_FLOAT64,        // _Float64
    TK_FLOAT32X,       // _Float32x
    TK_FLOAT64X,       // _Float64x
    TK_FLOAT128,       // _Float128, __float128
    TK_FLOAT16,        // _Float16

    // Punctuators & Operators
    TK_LPAREN,      // (
    TK_RPAREN,      // )
    TK_LBRACK,      // [
    TK_RBRACK,      // ]
    TK_LBRACE,      // {
    TK_RBRACE,      // }
    TK_DOT,         // .
    TK_ARROW,       // ->
    TK_INC,         // ++
    TK_DEC,         // --
    TK_AMP,         // &
    TK_STAR,        // *
    TK_PLUS,        // +
    TK_MINUS,       // -
    TK_TILDE,       // ~
    TK_BANG,        // !
    TK_SLASH,       // /
    TK_PERCENT,     // %
    TK_SHL,         // <<
    TK_SHR,         // >>
    TK_LT,          // <
    TK_GT,          // >
    TK_LE,          // <=
    TK_GE,          // >=
    TK_EQ,          // ==
    TK_NE,          // !=
    TK_CARET,       // ^
    TK_PIPE,        // |
    TK_LAND,        // &&
    TK_LOR,         // ||
    TK_QUEST,       // ?
    TK_COLON,       // :
    TK_SEMI,        // ;
    TK_ELLIPSIS,    // ...
    TK_ASSIGN,      // =
    TK_MUL_ASSIGN,  // *=
    TK_DIV_ASSIGN,  // /=
    TK_MOD_ASSIGN,  // %=
    TK_ADD_ASSIGN,  // +=
    TK_SUB_ASSIGN,  // -=
    TK_SHL_ASSIGN,  // <<=
    TK_SHR_ASSIGN,  // >>=
    TK_AND_ASSIGN,  // &=
    TK_XOR_ASSIGN,  // ^=
    TK_OR_ASSIGN,   // |=
    TK_COMMA,       // ,
    TK_HASH,        // #
    TK_HASHHASH,    // ##

    TK_COUNT
};

// Token flags
enum TokFlags : uint16_t {
    TF_NONE     = 0,
    TF_UNSIGNED = 1 << 0,
    TF_LONG     = 1 << 1,
    TF_LLONG    = 1 << 2,
    TF_FLOAT32  = 1 << 3,
    TF_LDOUBLE  = 1 << 4,
    TF_WIDE     = 1 << 5,
    TF_HEX      = 1 << 6,
    TF_CHAR16   = 1 << 7,   // with TF_WIDE: u"...", u'...'; with TF_FLOAT32: the type of the literal is _Float16
    TF_CHAR32   = TF_UNSIGNED,   // with TF_WIDE: U"...", U'...' (char32_t is unsigned). The lexer keeps 8 bits of flags: there is no bit left.
};

// ============================================================
// GPU-Resident Virtual File System (VFS)
// ============================================================
struct VfsFileEntry {
    uint32_t path_off;      // offset in vfs_paths
    uint32_t path_len;
    uint32_t shown_off;     // the name as gcc has it in __FILE__: as the program's or the -I directory's name was given (HostVfsBuilder::shown_name)
    uint32_t shown_len;
    uint32_t dir_off;       // parent directory offset in vfs_paths
    uint32_t dir_len;
    uint32_t data_off;      // offset in vfs_data (NUL-terminated)
    uint32_t data_len;
    uint64_t path_hash;     // hash of canonical path
    int32_t  include_dir_id;// which -I index it came from (-1 if local)
    uint64_t guard_hash;    // 0 if no simple #ifndef GUARD, else FNV-1a of GUARD macro
    uint32_t guard_off;     // offset in vfs_paths
    uint32_t guard_len;
};

struct VfsLookupSlot {
    uint64_t key_hash;      // hash of lookup key (full path or "dir_idx:rel_path")
    uint32_t key_off;       // offset in vfs_keys
    uint32_t key_len;
    int32_t  file_id;       // -1 if empty
};

struct GpuVfs {
    char*          d_data;          // all unique file contents concatenated
    uint32_t       data_size;
    char*          d_paths;         // all file paths
    uint32_t       paths_size;
    VfsFileEntry*  d_files;
    uint32_t       num_files;

    // Open-addressing hash table mapping canonical path -> file_id
    VfsLookupSlot* d_hash;
    char*          d_keys;
    uint32_t       hash_cap;        // power of 2

    // Search paths (in priority order: -I dirs, builtin include/, /usr/include/x86_64-linux-gnu, /usr/include)
    uint32_t*      d_inc_off;
    uint32_t*      d_inc_len;
    uint32_t       num_inc_dirs;

    // CLI -D predefined macros buffer (already formatted as "#define NAME VAL\n")
    char*          d_predefs;
    uint32_t       predefs_len;

    // CLI -include forced header file IDs (processed before every TU)
    int32_t        force_inc_fids[8];
    uint32_t       num_force_inc;
};

// ============================================================
// Translation Unit (TU) Descriptor & SoA Token Stream
// ============================================================
struct TuDesc {
    uint32_t tu_id;
    int32_t  vfs_file_id;
    uint32_t pp_off;        // offset in d_pp_buf
    uint32_t pp_len;        // preprocessed byte length
    uint32_t tok_start;     // start index in global SoA token arrays
    uint32_t tok_count;     // number of tokens in this TU (including trailing TK_EOF)
    uint32_t func_start;    // start index in global function job list
    uint32_t func_count;    // number of defined functions in this TU
    int32_t  error_code;    // 0 if ok
    uint32_t error_line;
    char     error_msg[128];
};

struct TokenStreamSoA {
    char*     d_src;        // contiguous preprocessed source buffer for all TUs
    uint32_t  src_size;
    uint32_t  src_cap;
    uint8_t*  d_kind;       // [total_tokens]
    uint32_t* d_off;        // [total_tokens] byte offset in d_src
    uint32_t* d_len;        // [total_tokens] byte length
    uint64_t* d_val;        // [total_tokens] hash / int val / double bits
    uint16_t* d_flags;      // [total_tokens]
    uint32_t* d_match;      // [total_tokens] matching brace/paren/bracket index (UINT32_MAX if none)
    int32_t*  d_depth;      // [total_tokens] brace depth
    uint32_t* d_line;       // [total_tokens] line number within TU
    uint32_t  total_tokens;
    uint32_t  cap_tokens;
};

// ============================================================
// Function Compilation Job (Phase 3 -> Phase 4/5)
// ============================================================
struct FuncJob {
    uint32_t tu_id;
    uint32_t sym_id;        // symbol index in TU's symbol table
    uint32_t type_id;       // function TypeId in TU's type pool
    uint32_t body_start;    // global token index of '{'
    uint32_t body_end;      // global token index of matching '}'
    uint32_t tok_len;       // body_end - body_start + 1 (used for length-sorted scheduling!)
    uint32_t code_off;      // byte offset in function code arena
    uint32_t code_len;      // generated x86-64 machine code bytes
    uint32_t reloc_off;     // start index in reloc arena
    uint32_t reloc_count;   // number of relocations emitted
    uint32_t text_sec_off;  // final offset inside TU's .text section (after prefix sum)
    int32_t  error_code;
    uint32_t func_flags;    // bit 0: static inline candidate for dead-function elimination
};

// ============================================================
// Per-Stage Timing Profile
// ============================================================
struct CompileProfile {
    double host_vfs_ms;
    double h2d_ms;
    double gpu_preprocess_ms;
    double gpu_lex_dfa_ms;
    double gpu_lex_tok_ms;
    double gpu_struct_idx_ms;
    double gpu_decl_pass_ms;
    double gpu_func_sort_ms;
    double gpu_func_parse_ir_ms;   // Arch D stage 1 (or Arch C combined codegen)
    double gpu_ir_opt_regalloc_ms; // Arch D stage 2
    double gpu_x86_lower_ms;       // Arch D stage 3
    double gpu_elf_build_ms;
    double d2h_ms;
    double host_write_ms;
    double total_wall_ms;
    uint32_t total_tus;
    uint32_t total_funcs;
    uint32_t total_tokens;
    uint64_t total_pp_bytes;
    uint64_t total_code_bytes;
};

// ============================================================
// Shared 9-State Lexical DFA Monoid (used by Preprocessor & Lexer)
// ============================================================
enum LexDfaState : uint8_t {
    S_CODE  = 0,
    S_LCOM  = 1,
    S_BCOM  = 2,
    S_STR   = 3,
    S_STR_E = 4,
    S_CHR   = 5,
    S_CHR_E = 6,
    S_SLASH = 7,
    S_BSTAR = 8
};

static constexpr uint64_t DFA_IDENTITY = 0x0876543210ULL;

__device__ __forceinline__ uint64_t dfa_pack(
    uint64_t s0, uint64_t s1, uint64_t s2, uint64_t s3,
    uint64_t s4, uint64_t s5, uint64_t s6, uint64_t s7, uint64_t s8)
{
    return (s0) | (s1<<4) | (s2<<8) | (s3<<12) | (s4<<16) | (s5<<20) | (s6<<24) | (s7<<28) | (s8<<32);
}

__device__ __forceinline__ uint64_t dfa_char_trans(unsigned char c) {
    switch (c) {
        case '/':  return dfa_pack(S_SLASH, S_LCOM, S_BCOM, S_STR, S_STR, S_CHR, S_CHR, S_LCOM, S_CODE);
        case '*':  return dfa_pack(S_CODE,  S_LCOM, S_BSTAR, S_STR, S_STR, S_CHR, S_CHR, S_BCOM, S_BSTAR);
        case '"':  return dfa_pack(S_STR,   S_LCOM, S_BCOM, S_CODE, S_STR, S_CHR, S_CHR, S_STR,  S_BCOM);
        case '\'': return dfa_pack(S_CHR,   S_LCOM, S_BCOM, S_STR,  S_STR, S_CODE, S_CHR, S_CHR, S_BCOM);
        case '\\': return dfa_pack(S_CODE,  S_LCOM, S_BCOM, S_STR_E, S_STR, S_CHR_E, S_CHR, S_CODE, S_BCOM);
        case '\n': return dfa_pack(S_CODE,  S_CODE, S_BCOM, S_CODE, S_STR, S_CODE, S_CHR, S_CODE, S_BCOM);
        case '\0': return dfa_pack(S_CODE,  S_CODE, S_CODE, S_CODE, S_CODE, S_CODE, S_CODE, S_CODE, S_CODE);
        default:   return dfa_pack(S_CODE,  S_LCOM, S_BCOM, S_STR,  S_STR, S_CHR,  S_CHR, S_CODE, S_BCOM);
    }
}

struct DfaComposeOp {
    __device__ __forceinline__ uint64_t operator()(const uint64_t& f, const uint64_t& g) const {
        uint64_t r = 0;
        #pragma unroll
        for (int s = 0; s < 9; s++) {
            uint32_t mid = (uint32_t)((f >> (s * 4)) & 0xFULL);
            uint64_t dst = (g >> (mid * 4)) & 0xFULL;
            r |= (dst << (s * 4));
        }
        return r;
    }
};

__device__ __forceinline__ uint8_t dfa_apply(uint64_t f, uint8_t st) {
    return (uint8_t)((f >> (st * 4)) & 0xFULL);
}
