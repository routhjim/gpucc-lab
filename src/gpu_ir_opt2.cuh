#pragma once
// ============================================================
// Kernel D2b: dataflow optimizer over the x86-level IR ("opt2")
//
// Runs after the pattern peepholes and callee-saved promotion of opt_regalloc_warp().
// All 32 lanes of a warp work on one function, each on its own contiguous chunk of ops:
//   1. global register liveness (chunk-parallel Jacobi iteration to a fixed point)
//   2. PUSH/POP pair -> register move (expression temporaries leave the stack)
//   3. block-local copy propagation
//   4. dead instruction elimination (needs fresh liveness)
//   5. jump-to-next removal
// Every transformation only rewrites ops in place or turns them into IR_NOP, so IR
// indices (branch targets) stay valid.
//
// Register set bits: 0..15 = GPRs, 16 = EFLAGS, 17..31 = XMM0..XMM14 (XMM15 shares bit 31).
//
// XMM registers: every op of this IR reads or writes only the scalar in the low 32 / 64 bits of an
// XMM register (there are no packed operations). The optimizer relies on that: it replaces loads and
// merging moves by whole-register copies (IR_MOVAPS_XX), which changes only the upper bits.
// ============================================================

#define O2_G(r)      (1u << ((r) & 15u))
#define O2_FLAGS     (1u << 16)
#define O2_ALL       0xFFFFFFFFu
#define O2_XMM_ALL   0xFFFE0000u
#define O2_CALLER_SAVED (O2_G(RAX) | O2_G(RCX) | O2_G(RDX) | O2_G(RSI) | O2_G(RDI) | \
                         O2_G(R8) | O2_G(R9) | O2_G(R10) | O2_G(R11))
#define O2_CALLEE_SAVED (O2_G(RBX) | O2_G(R12) | O2_G(R13) | O2_G(R14) | O2_G(R15))
#define O2_ARG_REGS  (O2_G(RDI) | O2_G(RSI) | O2_G(RDX) | O2_G(RCX) | O2_G(R8) | O2_G(R9))

// op properties
#define O2P_PURE   1u   // no effect besides its register defs: removable when all defs are dead
#define O2P_BAIL   2u   // unknown / opaque op: do not optimize this function
#define O2P_STOP   4u   // control leaves here unconditionally (JMP / RET / UD2)
#define O2P_BRANCH 8u   // has a branch target in imm (JMP / JCC)
#define O2P_CALL   16u
#define O2P_STACK  32u  // touches RSP or control flow: a PUSH..POP region containing it is not convertible
#define O2P_MAYFLAGS 64u // may rewrite EFLAGS or leave them as they were (a shift by CL): neither a use nor a def

// Pass switches that have a name (the table of all of them is at opt2_run). `passes` is GPUCC_OPT2,
// `passes2` is GPUCC_OPT2B; both default to "everything on".
#define O2B_LOOPW      1u           // passes2: loop-weighted slot priorities in the frame-slot stage
#define O2B_IFC_LOAD   2u           // passes2: if-conversion of arms that load from the frame
#define O2B_VALS_RERUN 4u           // passes2: one more value pass after the frame-slot stage
#define O2B_ADDRSLOT   8u           // passes2: slots that only ever hold one frame address (o2_addrslot_stage)
#define O2B_SPLIT      (1u << 15)   // passes2: frame slots may change between register and memory along the way; address slots by flow
#define O2B_CSR_TRIM   16u          // passes2: no save / restore for a callee-saved register nobody names at the end
// What the optimizer knows of the target table, one word: cmov_max_ops, and whether the core renames memory.
#define O2_TGT_CMOV(t)    ((t) & 7u)          // bits 3-7: GPUCC_LATE2 (gpu_ir_latefold2.cuh)
#define O2_TGT_MEM_RENAME 0x100u
#define O2_TGT_EXIT  0x800u         // not the target: o2e_stage is on (GPUCC_EARLY_EXIT=0: off)
#define O2_TGT_XSLOT 0x400u         // not the target: o2_xslot_stage is on (both pass masks are full)
#define O2_TGT_LMEM  0x8000u        // not the target: o2p_stage is on (GPUCC_LOOPMEM=0: off)
#define O2_TGT_RANGES 0x2000u       // not the target: o2_range_stage is on
#define O2_TGT_CHECK 0x4000u        // not the target: the stages check each other's promises (GPUCC_O2_CHECK, see o2_check_live)
#define O2_TGT_RSPLIT 0x1000u       // ... and may keep a value in a register in parts of its live range
// Every flag of this word has a bit of its own (branches have picked the same one three times). Add new flags here.
static_assert((0xFFu + O2_TGT_MEM_RENAME + 0x200u /* O2_TGT_BMI2 */ + O2_TGT_XSLOT + O2_TGT_EXIT + O2_TGT_RSPLIT + O2_TGT_RANGES + O2_TGT_CHECK + O2_TGT_LMEM) ==
              (0xFFu | O2_TGT_MEM_RENAME | 0x200u | O2_TGT_XSLOT | O2_TGT_EXIT | O2_TGT_RSPLIT | O2_TGT_RANGES | O2_TGT_CHECK | O2_TGT_LMEM), "O2_TGT_* flags overlap");
static_assert(((O2_TGT_MEM_RENAME | 0x200u | O2_TGT_XSLOT | O2_TGT_EXIT | O2_TGT_RSPLIT | O2_TGT_RANGES | O2_TGT_CHECK | O2_TGT_LMEM) >> 16) == 0u, "bits 16 and up belong to GPUCC_OPT2C");
// The first word is full. Switches from here on go into the second one (kernel argument opt2_sw, `sw2` in opt2_run), each with a bit of its own.
#define O2_SW_VREG    0x1u          // GPUCC_VREGS: opt2_run stops behind the loop stage, k_vreg and k_vreg_tail go on
#define O2_SW_INVLD   0x2u          // GPUCC_INVLOAD: loads that do not change in a loop move in front of it (gpu_ir_invload.cuh)
#define O2_SW_FMIN    0x4u          // GPUCC_FMIN: smallest / largest value with its place without a branch (gpu_ir_fminmax.cuh)
#define O2_SW_HOME    0x8u          // GPUCC_ARGHOME: arguments passed in memory stay where the caller put them (gpu_ir_arghome.cuh)
#define O2_SW_FPFOLD  0x10u         // GPUCC_FPFOLD: floating-point arithmetic on constants (gpu_ir_fpfold.cuh)
#define O2_SW_P32CMP  0x20u         // GPUCC_P32CMP: small pointers compared in their stored form (gpu_ir_p32cmp.cuh)
#define O2_SW_XCALL   0x40u         // GPUCC_XCALL: a floating-point value stays in its register around a call it lives across, stored and loaded there (gpu_ir_xslot.cuh)
#define O2_SW_SEARCH  0x80u         // GPUCC_SEARCH: loops that look for an element, 32 bytes at a time (gpu_ir_search.cuh); needs AVX2, BMI1, BMI2
#define O2_SW_FPCONST 0x200u        // GPUCC_FPCONST: floating-point constants, signs and zero without general registers (gpu_ir_fpconst.cuh)
#define O2_SW_BCSE    0x100u        // GPUCC_BLOCKCSE: a value computed again in the same straight run of code is kept (gpu_ir_blockcse.cuh)
#define O2_SW_XMEM    0x800u        // GPUCC_XMEM: remembered memory: floating-point values in the part of the frame whose address is taken, and parked ones (o2m_stage)
#define O2_SW_GLOBMEM 0x400u        // GPUCC_GLOBMEM: what is known of the memory of named objects (o2m_stage, o2p_stage)
#define O2_SW_RIPMEM  0x1000u       // GPUCC_RIPMEM: the address of a named object in the operand (gpu_ir_ripmem.cuh)
#define O2_SW_FMA     0x2000u       // the target has FMA: operands of fma() are folded (gpu_ir_fma.cuh)
#define O2_SW_CONTRACT 0x4000u      // ... and a*b+c may become one operation (-ffp-contract=fast and what implies it)
#define O2_SW_BITSEL  0x8000u       // GPUCC_BITSEL: a choice by one bit of data without a branch (gpu_ir_bitsel.cuh)
#define O2_SW_SPLIT   0x10000u      // GPUCC_SPLITCOPY: copies of 8 bytes into locals that are read in parts, in two halves (gpu_ir_splitcopy.cuh)
#define O2_SW_SXDEF   0x20000u      // GPUCC_SXDEF: an `int` is sign-extended where it is made instead of at every use (gpu_ir_sxdef.cuh)
#define O2_SW_SHRINK  0x40000u      // GPUCC_SHRINK: the frame is made where it is needed (gpu_ir_shrink.cuh)
#define O2_SW_XVEC    0x80000u      // GPUCC_XVEC: vectors of 16 bytes stay in registers from one statement to the next (gpu_ir_xslot.cuh, gpu_ir_xvec.cuh)
#define O2_SW_XNAN    0x100000u     // GPUCC_XVEC=3, for tests: the operands of a vector addition or multiplication do not change places (which of two NaNs comes out depends on it)
#define O2_SW_BORDER  0x200000u     // GPUCC_BLOCKORDER: the likely way through a function in one line, unlikely blocks behind it (gpu_ir_blockorder.cuh)
#define O2_SW_GSLOT   0x400000u     // GPUCC_GLOBSLOT=0 clears it: named objects in registers across the whole function (gpu_ir_globslot.cuh)
#define O2_SW_XADDR   0x800000u     // GPUCC_XADDR=1: floating-point locals whose address was taken and is no longer (o2x_unmark)
#define O2_SW_BITFAR  0x4000000u    // GPUCC_BITSEL=1 clears it: where the tested value comes from is looked for behind joins too
#define O2_SW_BSWITCH 0x1000000u     // GPUCC_BLOCKORDER=1 clears it: the dispatch of a `switch` is counted in front of its cases
#define O2_SW_JUMPS   0x2000000u     // GPUCC_JUMPS=0 clears it: a jump to a question that is settled on the way goes on to the answer (gpu_ir_jumps.cuh)
#define O2_SW_ABSMEM  0x20000000u    // the program is not position-independent: the address of a named object beside an index in the operand (gpu_ir_ripmem.cuh)
#define O2_SW_GVN     0x8000000u     // GPUCC_GVN: values computed again over branches and joins (gpu_ir_gvn.cuh); with the next bit: how much a value must save
#define O2_SW_GVN2    0x10000000u
#define O2_SW_CMPJMP  0x100000000ull   // GPUCC_CMPJMP=0 clears it: compares made twice, floating-point conditions (gpu_ir_cmpjmp.cuh), short tests copied to the jumps that lead to them (gpu_ir_blockorder.cuh)   // (the lower 32 bits are full)
#define O2_SW_XCOPY   0x200000000ull  // GPUCC_XCOPY: copies of registers that one register can serve (gpu_ir_xcopy.cuh)
#define O2_SW_XCOPYG  0x400000000ull  // ... general registers too
#define O2_SW_EARLY   0x40000000u   // GPUCC_VREG_EARLY: opt2_run stops in front of the frame-slot stage, k_vreg takes its place
#define O2_SW_RESUME  0x80000000u   // ... and goes on behind it
static constexpr uint64_t O2_SW_LIST[] = {O2_SW_XCOPY, O2_SW_XCOPYG, O2_SW_CMPJMP, O2_SW_GVN, O2_SW_GVN2, O2_SW_ABSMEM, O2_SW_BITFAR, O2_SW_GSLOT, O2_SW_XADDR, O2_SW_XNAN, O2_SW_XVEC, O2_SW_SXDEF, O2_SW_VREG, O2_SW_INVLD, O2_SW_FMIN, O2_SW_HOME, O2_SW_FPFOLD, O2_SW_P32CMP, O2_SW_XCALL, O2_SW_FPCONST, O2_SW_SEARCH, O2_SW_BCSE, O2_SW_GLOBMEM, O2_SW_XMEM, O2_SW_RIPMEM, O2_SW_FMA, O2_SW_CONTRACT, O2_SW_BITSEL, O2_SW_SPLIT, O2_SW_SHRINK, O2_SW_BORDER, O2_SW_BSWITCH, O2_SW_JUMPS, O2_SW_EARLY, O2_SW_RESUME};      // all of them: add yours
constexpr bool o2_sw_distinct() { uint64_t seen = 0u; for (uint64_t x : O2_SW_LIST) { if (!x || (x & (x - 1u)) || (seen & x)) return false; seen |= x; } return true; }
static_assert(o2_sw_distinct(), "O2_SW_* flags overlap, or one is not a single bit");
__host__ __forceinline__ uint32_t o2_target_word(const TargetCfg& c) { return (c.cmov_max_ops > 7 ? 7u : (uint32_t)c.cmov_max_ops) | ((c.isa & TGT_MEM_RENAME) ? O2_TGT_MEM_RENAME : 0u) | ((c.isa & (TGT_BMI1 | TGT_BMI2)) == (TGT_BMI1 | TGT_BMI2) ? 0x200u : 0u); }
#define O2B_INV_ROOM   64u          // passes2: loop inversion makes room for the test at the bottom when the dead slots are not the last ones
#define O2B_TSEL       32u          // passes2: not a pass of this file: the target's instruction selection on the final IR
                                    //          (ir_target_select in the lowering kernel: BMI1 / BMI2 / LZCNT / MOVBE pairs)
// (bits 16 and up: step 3 of docs/gcc-gap-plan.md, see docs/facts.md)
#define O2B_FACTS      (1u << 16)   // passes2: the passes read the front-end facts (F); off = as if there were none
#define O2B_MEM        (1u << 17)   // passes2: remembered loads through pointers (o2m_stage)
#define O2B_MEM_KEEP   (1u << 18)   // passes2: ... a value no register holds any more is parked in a free one
#define O2B_MEM_DSE    (1u << 19)   // passes2: ... dead stores through pointers
#define O2B_MEM_JOIN   (1u << 20)   // passes2: ... entries live across jump targets (see above)
#define O2B_MEM_R3     (1u << 21)   // passes2: ... alias rule R3 (members of different struct types)
#define O2B_MEM_FRAME  (1u << 22)   // passes2: ... frame slots whose address is not taken are remembered the same way
#define O2B_MEM_SHIFT  (1u << 23)   // passes2: ... a second pass with the chunk boundaries shifted by half a chunk
// (bit 24 is O2B_CG_BUMP, gpu_ir_cgfix.cuh)
#define O2B_FACTW      (1u << 25)   // passes2: frame-slot priorities: loop depth from the facts (the source's) instead of from backward jumps
#define O2B_FACTW_COLD (1u << 26)   // passes2: frame-slot priorities: an access on a path the source marks cold counts nothing
#define O2B_MEM_LOOPS  (1u << 27)   // passes2: remembered memory only for code inside loops (by the facts); off = everywhere
#define O2B_ALL        0x0FFFFFFFu  // every switch of passes2; its top four bits carry GPUCC_OPT2_ROUNDS
// passes2 default: everything but rule R3 (no measured gain), the loop depth from the facts (the depth
// from backward jumps, which also sees loops made with goto, ranks better) and the restriction of the
// remembered-memory stage to loops (it saves 1 ms on SQLite and loses on Lua): see docs/facts.md
#define O2B_DEFAULT    (O2B_ALL & ~O2B_MEM_R3 & ~O2B_FACTW & ~O2B_MEM_LOOPS)

__host__ __device__ constexpr __forceinline__ uint32_t o2_x(uint8_t x) {
    uint32_t b = 17u + (uint32_t)(x & 15u);
    return 1u << (b > 31u ? 31u : b);
}

struct O2Du { uint32_t def, use, prop; };
// EFLAGS and a shift by CL (O2P_MAYFLAGS): the op is no definition (the old flags may come through, so
// "the flags are dead in front of it" does not follow from it) and no use (it does not keep their
// writer alive by itself). Whoever asks "do the flags some earlier op left survive this op", or "what
// does this op clobber where I put it", must count it as a writer: o2_fl_wr() / o2_wr().
__host__ __device__ __forceinline__ bool o2_fl_wr(const O2Du& d) { return (d.def & O2_FLAGS) != 0u || (d.prop & O2P_MAYFLAGS) != 0u; }
__host__ __device__ __forceinline__ uint32_t o2_wr(const O2Du& d) { return d.def | ((d.prop & O2P_MAYFLAGS) ? O2_FLAGS : 0u); }

// The definition of what every op reads and writes. The passes call o2_du() further down, which
// answers from a table that is derived from this function when the compiler is built: a new op only
// needs its arm here.
__host__ __device__ constexpr inline O2Du o2_du_ref(const IrOp& o) {
    O2Du d{0u, 0u, 0u};
    const uint32_t g1 = O2_G(o.r1), g2 = O2_G(o.r2);
    switch (o.op) {
        case IR_NOP: d.prop = O2P_PURE; break;
        case IR_FRAME_KILL: break;   // a marker for the frame-slot stage: no code, no register effect
        case IR_PROF_INC: d.def = O2_FLAGS; break;   // -fprofile counter: a store to its own static word, never removable
        case IR_UD2: d.prop = O2P_STOP | O2P_STACK; break;
        case IR_UD2_P32: d.use = g1; d.prop = O2P_STOP | O2P_STACK; break;
        case IR_RET:
            // opt2 records the registers that carry the return value in `aux` (bit 16 = recorded)
            // when the function's return type is known to be void, an integer / pointer, or float / double.
            if (o.aux & O2_FLAGS) d.use = (o.aux & ~O2_FLAGS) | O2_G(RSP) | O2_G(RBP) | O2_CALLEE_SAVED;
            else d.use = O2_G(RAX) | O2_G(RDX) | O2_G(RSP) | O2_G(RBP) | O2_CALLEE_SAVED | o2_x(XMM0) | o2_x(XMM1);
            d.prop = O2P_STOP | O2P_STACK; break;
        case IR_LEAVE:
            d.use = O2_G(RBP); d.def = O2_G(RSP) | O2_G(RBP) | O2_CALLEE_SAVED; d.prop = O2P_STACK; break;
        case IR_PROLOGUE_SUB_RSP:
            d.use = O2_G(RSP) | O2_G(RBP) | O2_CALLEE_SAVED; d.def = O2_G(RSP) | O2_FLAGS; d.prop = O2P_STACK; break;
        case IR_PUSH: d.use = g1 | O2_G(RSP); d.def = O2_G(RSP); break;
        case IR_POP:  d.use = O2_G(RSP); d.def = g1 | O2_G(RSP); break;

        case IR_MOV_RR64: case IR_MOV_RR32:
        case IR_MOVSX_RR8: case IR_MOVZX_RR8: case IR_MOVSX_RR16: case IR_MOVZX_RR16: case IR_MOVSXD_RR:
            d.def = g1; d.use = g2; d.prop = O2P_PURE; break;
        case IR_MOV_RI64: case IR_MOV_RI32:
            // The encoder emits `xor r32, r32` for a zero immediate, which overwrites EFLAGS.
            d.def = g1; d.prop = O2P_PURE;
            if ((o.op == IR_MOV_RI64) ? (o.imm == 0) : ((uint32_t)o.imm == 0)) d.def |= O2_FLAGS;
            break;
        case IR_LEA_RIP_RELOC: case IR_MOV_RIP_GOT: case IR_MOV_SYM_32S:
            d.def = g1; d.prop = O2P_PURE; break;
        case IR_MOV_RM64: case IR_MOV_RM32: case IR_MOVSXD_RM:
        case IR_MOVSX_RM8: case IR_MOVZX_RM8: case IR_MOVSX_RM16: case IR_MOVZX_RM16:
            // Only frame loads are removable: a load through a pointer may be a volatile / MMIO read.
            d.def = g1; d.use = g2;
            d.prop = (o.r2 == RBP && (o.flags & 0x30u) == 0) ? O2P_PURE : 0u; break;
        case IR_MOV_MR64: case IR_MOV_MR32: case IR_MOV_MR16: case IR_MOV_MR8:
            d.use = g1 | g2; break;
        case IR_LEA: d.def = g1; d.use = g2; d.prop = O2P_PURE; break;
        case IR_LEA_IDX: d.def = g1; d.use = g2; d.prop = O2P_PURE; break;   // + index, added below

        case IR_ADD_RR64: case IR_AND_RR64: case IR_OR_RR64:
        case IR_ADD_RR32: case IR_AND_RR32: case IR_OR_RR32:
        case IR_IMUL_RR64: case IR_IMUL_RR32:
            d.def = g1 | O2_FLAGS; d.use = g1 | g2; d.prop = O2P_PURE; break;
        case IR_SUB_RR64: case IR_XOR_RR64: case IR_SUB_RR32: case IR_XOR_RR32:
            d.def = g1 | O2_FLAGS; d.use = (o.r1 == o.r2) ? 0u : (g1 | g2); d.prop = O2P_PURE; break;
        case IR_CMP_RR64: case IR_TEST_RR64: case IR_CMP_RR32: case IR_TEST_RR32:
            d.def = O2_FLAGS; d.use = g1 | g2; d.prop = O2P_PURE; break;
        case IR_ADD_RI64: case IR_OR_RI64: case IR_AND_RI64: case IR_SUB_RI64: case IR_XOR_RI64:
        case IR_ADD_RI32: case IR_OR_RI32: case IR_AND_RI32: case IR_SUB_RI32: case IR_XOR_RI32:
            d.def = g1 | O2_FLAGS; d.use = g1; d.prop = O2P_PURE; break;
        case IR_CMP_RI64: case IR_CMP_RI32:
            d.def = O2_FLAGS; d.use = g1; d.prop = O2P_PURE; break;
        case IR_IMUL_RRI64: d.def = g1 | O2_FLAGS; d.use = g2; d.prop = O2P_PURE; break;
        case IR_CQO: case IR_CDQ: d.def = O2_G(RDX); d.use = O2_G(RAX); d.prop = O2P_PURE; break;
        case IR_P32_DEC: d.def = g1 | O2_FLAGS; d.use = g1; d.prop = O2P_PURE; break;
        case IR_P32_ENC: d.def = g1 | O2_FLAGS; d.use = g2; d.prop = O2P_PURE; break;
        case IR_IDIV64: case IR_DIV64: case IR_IDIV32: case IR_DIV32:
            d.def = O2_G(RAX) | O2_G(RDX) | O2_FLAGS; d.use = O2_G(RAX) | O2_G(RDX) | g1; break;
        case IR_MUL64:
            d.def = O2_G(RAX) | O2_G(RDX) | O2_FLAGS; d.use = O2_G(RAX) | g1; d.prop = O2P_PURE; break;
        case IR_NEG64: case IR_NEG32: d.def = g1 | O2_FLAGS; d.use = g1; d.prop = O2P_PURE; break;
        case IR_NOT64: case IR_NOT32: d.def = g1; d.use = g1; d.prop = O2P_PURE; break;
        case IR_SHL_CL64: case IR_SHR_CL64: case IR_SAR_CL64:
        case IR_SHL_CL32: case IR_SHR_CL32: case IR_SAR_CL32:
            // A zero count leaves EFLAGS untouched, any other count rewrites them: whoever reads EFLAGS
            // afterwards may see the old ones, so they pass through for liveness (O2P_MAYFLAGS).
            d.def = g1; d.use = g1 | O2_G(RCX); d.prop = O2P_PURE | O2P_MAYFLAGS; break;
        case IR_SHL_I64: case IR_SHR_I64: case IR_SAR_I64:
            // r2 is the constant count: a non-zero count always rewrites EFLAGS, a zero count never does.
            d.def = g1 | ((o.r2 & 63u) ? O2_FLAGS : 0u); d.use = g1; d.prop = O2P_PURE; break;
        case IR_ROL32_I: case IR_ROL64_I:
            // A rotate rewrites only CF and OF. opt2 creates one only where EFLAGS are dead after it
            // (in place of a shift, which had overwritten them all), so it counts as a full redefinition.
            d.def = g1 | O2_FLAGS; d.use = g1; d.prop = O2P_PURE; break;
        case IR_SETCC: d.def = g2; d.use = O2_FLAGS; d.prop = O2P_PURE; break;
        case IR_CMOV64: d.def = g1; d.use = g1 | g2 | O2_FLAGS; d.prop = O2P_PURE; break;
        case IR_JMP: d.prop = O2P_STOP | O2P_BRANCH | O2P_STACK; break;
        case IR_JCC: d.use = O2_FLAGS; d.prop = O2P_BRANCH | O2P_STACK; break;
        // Jump table dispatch: control goes on into the table entries behind it (IR_JCCs with
        // r1 = IR_CC_JTAB, which no pass may rewrite: o2_eval_cc() knows nothing about them).
        case IR_JTAB: d.use = g1; d.def = g1 | g2 | O2_FLAGS; d.prop = O2P_STACK; break;
        case IR_CALL_SYM: case IR_CALL_R64:
            // opt2 records the registers a call reads in `aux` (bit 16 = recorded) before rewriting anything.
            if (o.aux & O2_FLAGS) d.use = (o.aux & ~O2_FLAGS) | O2_G(RSP) | O2_G(RBP);
            else d.use = O2_ARG_REGS | O2_G(RAX) | O2_G(RSP) | O2_G(RBP) | (0xFFu << 17);
            if (o.op == IR_CALL_R64) d.use |= g1;
            d.def = O2_CALLER_SAVED | O2_FLAGS | O2_XMM_ALL;
            d.prop = O2P_CALL | O2P_STACK; break;
        case IR_REP_MOVSB:
            d.use = O2_G(RDI) | O2_G(RSI) | O2_G(RCX); d.def = O2_G(RDI) | O2_G(RSI) | O2_G(RCX); break;
        case IR_REP_STOSB:
            d.use = O2_G(RDI) | O2_G(RCX) | O2_G(RAX); d.def = O2_G(RDI) | O2_G(RCX); break;
        case IR_X87: {
            const uint32_t x = x87_rec(o.r1).regs;
            d.use = ((x & 1u) ? O2_G(RAX) : 0u) | ((x & 2u) ? O2_G(RCX) : 0u) | ((x & 4u) ? O2_G(RDX) : 0u);
            d.def = ((x & 0x10u) ? O2_G(RAX) : 0u) | ((x & 0x20u) ? O2_G(RCX) : 0u) | ((x & 0x40u) ? O2_G(RDX) : 0u) | ((x & 0x80u) ? O2_FLAGS : 0u); break;
        }
        case IR_BSWAP32: case IR_BSWAP64: d.def = g1; d.use = g1; d.prop = O2P_PURE; break;
        case IR_BSR32: case IR_BSR64: case IR_BSF32: case IR_BSF64:
            d.def = g1 | O2_FLAGS; d.use = g1 | g2; d.prop = O2P_PURE; break; // dst unchanged when src == 0
        case IR_POPCNT32: case IR_POPCNT64: d.def = g1 | O2_FLAGS; d.use = g2; d.prop = O2P_PURE; break;
        // Instruction-set extensions of the target. ir_target_select() creates them in the lowering kernel,
        // after the last pass, so no pass of this file meets one; only the tables that every op must be in
        // (this one and o2l_roles) know them.
        case IR_SHLX64: case IR_SHRX64: case IR_SARX64: case IR_SHLX32: case IR_SHRX32: case IR_SARX32:
            d.def = g1; d.use = g1 | g2; d.prop = O2P_PURE; break;                       // EFLAGS untouched
        case IR_RORX32: case IR_RORX64: d.def = g1; d.use = g2; d.prop = O2P_PURE; break;   // EFLAGS untouched
        case IR_ANDN32: case IR_ANDN64: d.def = g1 | O2_FLAGS; d.use = g1 | g2; d.prop = O2P_PURE; break;
        case IR_LZCNT32: case IR_LZCNT64: case IR_TZCNT32: case IR_TZCNT64:
            d.def = g1 | O2_FLAGS; d.use = g2; d.prop = O2P_PURE; break;
        case IR_MOVBE_RM32: case IR_MOVBE_RM64: case IR_RORX_RM32: case IR_RORX_RM64:
            d.def = g1; d.use = g2; break;          // + index, added below; a load through a pointer

        case IR_MOVSD_RR: case IR_MOVSS_RR:   // merges into the upper bits of dst
        case IR_ADDSD: case IR_SUBSD: case IR_MULSD: case IR_DIVSD:
        case IR_ADDSS: case IR_SUBSS: case IR_MULSS: case IR_DIVSS:
        case IR_CVTSS2SD: case IR_CVTSD2SS: case IR_SQRTSD: case IR_SQRTSS: case IR_MINSD: case IR_MAXSD: case IR_MINSS: case IR_MAXSS:
            d.def = o2_x(o.r1); d.use = o2_x(o.r1) | o2_x(o.r2); d.prop = O2P_PURE; break;
        case IR_MOVAPS_XX: d.def = o2_x(o.r1); d.use = o2_x(o.r2); d.prop = O2P_PURE; break;
        case IR_FPC:
            d.def = (o.r2 == FPC_UCOMISD || o.r2 == FPC_UCOMISS) ? O2_FLAGS : o2_x(o.r1);
            d.use = (o.r2 == FPC_MOVSD || o.r2 == FPC_MOVSS) ? 0u : o2_x(o.r1); d.prop = O2P_PURE;
            if (o.r2 == FPC_FMASD || o.r2 == FPC_FMASS) d.use |= o2_x((uint8_t)((o.aux >> 8) & 15u));
            break;
        case IR_PXOR_XX:
            d.def = o2_x(o.r1); d.use = (o.r1 == o.r2) ? 0u : (o2_x(o.r1) | o2_x(o.r2)); d.prop = O2P_PURE; break;
        case IR_UCOMISD: case IR_UCOMISS:
            d.def = O2_FLAGS; d.use = o2_x(o.r1) | o2_x(o.r2); d.prop = O2P_PURE; break;
        case IR_MOVSD_XM: case IR_MOVSS_XM:
            d.def = o2_x(o.r1); d.use = g2;
            d.prop = (o.r2 == RBP && (o.flags & 0x30u) == 0) ? O2P_PURE : 0u; break;
        case IR_MOVSD_MX: case IR_MOVSS_MX: d.use = g1 | o2_x(o.r2); break;
        case IR_MOVQ_XR: case IR_MOVD_XR: d.def = o2_x(o.r1); d.use = g2; d.prop = O2P_PURE; break;
        case IR_MOVQ_RX: case IR_MOVD_RX: d.def = g1; d.use = o2_x(o.r2); d.prop = O2P_PURE; break;
        case IR_CVTSI2SD64: case IR_CVTSI2SS64:
            d.def = o2_x(o.r1); d.use = o2_x(o.r1) | g2; d.prop = O2P_PURE; break;
        case IR_CVTTSD2SI64: case IR_CVTTSS2SI64:
            d.def = g1; d.use = o2_x(o.r2); d.prop = O2P_PURE; break;

        case IR_CLABEL:   // a C label marker: no code. Plain gotos are IR_JMPs (the only indirect jump is IR_JTAB).
            break;
        // ---- combiner (gpu_ir_opt2k.cuh): memory-operand ops; r2 = base, the index is added below ----
        // (a load through a pointer is never removable, see IR_MOV_RM64; the stage that creates these
        //  is the last one that would ask)
        case IR_ADD_RM64: case IR_OR_RM64: case IR_AND_RM64: case IR_SUB_RM64: case IR_XOR_RM64:
        case IR_ADD_RM32: case IR_OR_RM32: case IR_AND_RM32: case IR_SUB_RM32: case IR_XOR_RM32:
        case IR_IMUL_RM64: case IR_IMUL_RM32:
            d.def = g1 | O2_FLAGS; d.use = g1 | g2; break;
        case IR_CMP_RM64: case IR_CMP_RM32: case IR_TEST_RM64: case IR_TEST_RM32: case IR_CMP_MR64: case IR_CMP_MR32:
        case IR_CMP_MR16: case IR_CMP_MR8: case IR_RMW_MR:   // (IR_RMW_*: also a store, see o2k_mem_write)
            d.def = O2_FLAGS; d.use = g1 | g2; break;
        case IR_ADDSD_XM: case IR_MULSD_XM: case IR_SUBSD_XM: case IR_DIVSD_XM:
        case IR_ADDSS_XM: case IR_MULSS_XM: case IR_SUBSS_XM: case IR_DIVSS_XM:
            d.def = o2_x(o.r1); d.use = o2_x(o.r1) | g2; break;
        case IR_UCOMISD_XM: case IR_UCOMISS_XM:
            d.def = O2_FLAGS; d.use = o2_x(o.r1) | g2; break;
            d.def = O2_FLAGS; d.use = g1 | g2; break;
        case IR_CMP_MI64: case IR_CMP_MI32: case IR_CMP_MI16: case IR_CMP_MI8: case IR_TEST_MI32: case IR_TEST_MI8:
        case IR_RMW_MI:
            d.def = O2_FLAGS; d.use = g2; break;
        case IR_MOV_MI64: case IR_MOV_MI32: case IR_MOV_MI16: case IR_MOV_MI8:
            d.use = g2; break;
        // ---- late folding (gpu_ir_latefold.cuh) ----
        case IR_LEA32: d.def = g1; d.use = g2; d.prop = O2P_PURE; break;   // + index, added below
        case IR_SHL_I32: case IR_SHR_I32: case IR_SAR_I32: d.def = g1 | ((o.r2 & 63u) ? O2_FLAGS : 0u); d.use = g1; d.prop = O2P_PURE; break;
        case IR_IMUL_RRI32: d.def = g1 | O2_FLAGS; d.use = g2; d.prop = O2P_PURE; break;
        case IR_RESTORE64: d.def = g1; d.use = g2; break;       // (nothing may remove it)
        case IR_BZHI64: case IR_BZHI32: d.def = g1 | O2_FLAGS; d.use = g2 | O2_G((uint8_t)(o.aux & 15u)); d.prop = O2P_PURE; break;
        case IR_ROT16: case IR_ROT32: case IR_ROT64: d.def = g1; d.use = g1 | O2_G(RCX); d.prop = O2P_PURE | O2P_MAYFLAGS; break;
        case IR_BLSR64: case IR_BLSR32: d.def = g1 | O2_FLAGS; d.use = g2; d.prop = O2P_PURE; break;
        case IR_CMP8_RI: d.def = O2_FLAGS; d.use = g1; d.prop = O2P_PURE; break;
        case IR_CMP8_RR: d.def = O2_FLAGS; d.use = g1 | g2; d.prop = O2P_PURE; break;
        // ---- loop vectoriser: a VEX-encoded vector instruction (src/gpu_vec_ops.hpp) ----
        // It reads and writes whole XMM/YMM registers, and memory only through its one
        // memory operand, whose base is a general register.
        case IR_VEX: {
            const VecDu v = vec_du(o.r1, o.r2, o.aux);
            for (uint32_t x = 0; x < 16u; x++) {
                if ((v.xdef >> x) & 1u) d.def |= o2_x((uint8_t)x);
                if ((v.xuse >> x) & 1u) d.use |= o2_x((uint8_t)x);
            }
            d.def |= v.gdef & 0xFFFFu; d.use |= v.guse & 0xFFFFu;
            if (vec_sets_flags(o.aux)) d.def |= O2_FLAGS;
            // Between registers, and a load from the frame or of a constant: nothing but the result. (Others stay: no pass removes or moves them.)
            // (XMM14 and 15 share a bit: writing one of them would make the other one look dead)
            if (v.xdef & 0xC000u) break;
            if (!(o.aux & VX_MEM) ? (v.xdef | v.gdef) != 0u : (!v.store && v.xdef != 0u && (o.flags & 0x30u) == 0u && ((o.r2 == RBP && !(o.aux & VX_IDX)) || vec_is_const_load(o.aux)))) d.prop = O2P_PURE;
            break;
        }
        case IR_ASM_BARRIER: case IR_INLINE_ASM: case IR_RAW_BYTES:
            if (!ir_asm_known(o)) { d.prop = O2P_BAIL; break; }
            d.use = o.aux & 0xFFFFu; d.def = (o.aux >> 16) | O2_FLAGS;
            if (o.r2 & IR_ASM_XMM) { d.use |= O2_XMM_ALL; d.def |= O2_XMM_ALL; }
            d.prop = (o.r2 & IR_ASM_REGS) ? 0u : (O2P_CALL | O2P_STACK); break;
        default: // anything new
            d.prop = O2P_BAIL; break;
    }
    if (ir_has_idx(o)) d.use |= O2_G(ir_idx_reg(o));
    if ((d.use | d.def) & O2_G(RSP)) d.prop |= O2P_STACK;
    return d;
}

// ---- o2_du(): the same answers as o2_du_ref(), from a table ----
// o2_du_ref() is a switch with well over a hundred arms, and the 32 lanes of a warp (each looking at
// a different kind of op) walk through the arms they need one after the other: it was the largest
// single cost of this optimizer. For nearly every op the answer has one shape: fixed register sets,
// plus the bit of r1 and / or r2 as a general or as an XMM register, plus one of five small
// conditions. That shape is found per opcode at compile time, by calling o2_du_ref() on probe
// operands (o2_dsc_of), so o2_du_ref() stays the only place that describes an op. An op whose answers
// do not fit the shape (calls and returns, which read `aux`; IR_VEX) is marked O2D_SLOW and still goes
// through o2_du_ref(). GPUCC_DU_SELFCHECK=1 compares the two on every op with every operand
// combination that matters (o2_du_selfcheck, in the gate).
struct O2Dsc { uint32_t w, fdef, fuse; };
#define O2D_UG1  (1u << 0)    // use / def: the bit of r1, r2 as a general register ...
#define O2D_UG2  (1u << 1)
#define O2D_DG1  (1u << 2)
#define O2D_DG2  (1u << 3)
#define O2D_UX1  (1u << 4)    // ... and as an XMM register
#define O2D_UX2  (1u << 5)
#define O2D_DX1  (1u << 6)
#define O2D_DX2  (1u << 7)
#define O2D_EQZ  (1u << 8)    // r1 == r2: reads nothing but the fixed set (`xor r,r`)
#define O2D_Z64  (1u << 9)    // imm == 0: writes EFLAGS as well (`mov r,0` is encoded as xor)
#define O2D_Z32  (1u << 10)   // (uint32_t)imm == 0: the same
#define O2D_CNT  (1u << 11)   // (r2 & 63) == 0: does not write EFLAGS (a shift by a constant count)
#define O2D_FRM  (1u << 12)   // r2 == RBP without segment prefix: pure (a load from the frame)
#define O2D_SLOW (1u << 13)   // ask o2_du_ref()
#define O2D_PROP_SH 16        // the O2P_* bits

__host__ __device__ constexpr __forceinline__ O2Du o2_dsc_eval(const O2Dsc& t, const IrOp& o) {
    const uint32_t g1 = O2_G(o.r1), g2 = O2_G(o.r2), x1 = o2_x(o.r1), x2 = o2_x(o.r2), w = t.w;
    uint32_t use = ((w & O2D_UG1) ? g1 : 0u) | ((w & O2D_UG2) ? g2 : 0u) | ((w & O2D_UX1) ? x1 : 0u) | ((w & O2D_UX2) ? x2 : 0u);
    uint32_t def = t.fdef | ((w & O2D_DG1) ? g1 : 0u) | ((w & O2D_DG2) ? g2 : 0u) | ((w & O2D_DX1) ? x1 : 0u) | ((w & O2D_DX2) ? x2 : 0u);
    uint32_t prop = w >> O2D_PROP_SH;
    if ((w & O2D_EQZ) && o.r1 == o.r2) use = 0u;
    use |= t.fuse;
    if (((w & O2D_Z64) && o.imm == 0ull) || ((w & O2D_Z32) && (uint32_t)o.imm == 0u)) def |= O2_FLAGS;
    if ((w & O2D_CNT) && (o.r2 & 63u) == 0u) def &= ~O2_FLAGS;
    if ((w & O2D_FRM) && o.r2 == RBP && (o.flags & 0x30u) == 0u) prop |= O2P_PURE;
    if (ir_has_idx(o)) use |= O2_G(ir_idx_reg(o));
    if ((use | def) & O2_G(RSP)) prop |= O2P_STACK;
    return O2Du{def, use, prop};
}
__host__ __device__ constexpr __forceinline__ bool o2_du_eq(const O2Du& a, const O2Du& b) { return a.def == b.def && a.use == b.use && a.prop == b.prop; }
constexpr O2Du o2_dsc_probe(uint8_t op, uint8_t r1, uint8_t r2, uint8_t fl, uint32_t aux, uint64_t imm) {
    return o2_du_ref(IrOp{op, r1, r2, fl, aux, imm});
}
// The shape of opcode `op`, or O2D_SLOW. Every probe below is compared with what the shape found so
// far predicts; a difference is either one of the five known conditions or makes the op slow.
constexpr O2Dsc o2_dsc_of(uint8_t op) {
    const O2Dsc slow{O2D_SLOW, 0u, 0u};
    if (op == IR_VEX || op == IR_X87 || op == IR_FPC || ir_is_asm(op)) return slow;   // (vec_du() is not a constant expression; r1 of IR_X87 is no register)
    const uint32_t VA = O2_G(8) | O2_G(9) | o2_x(8) | o2_x(9), VB = O2_G(10) | O2_G(11) | o2_x(10) | o2_x(11);
    const O2Du a = o2_dsc_probe(op, 8, 9, 0, 0u, 1ull), b = o2_dsc_probe(op, 10, 11, 0, 0u, 1ull);
    if ((a.prop & O2P_BAIL) || (a.def & ~VA) != (b.def & ~VB) || (a.use & ~VA) != (b.use & ~VB) || a.prop != b.prop) return slow;
    if (((a.def | a.use) & VB) || ((b.def | b.use) & VA)) return slow;
    uint32_t w = 0u;
    const uint32_t ba[4] = {O2_G(8), O2_G(9), o2_x(8), o2_x(9)}, bb[4] = {O2_G(10), O2_G(11), o2_x(10), o2_x(11)};
    const uint32_t ub[4] = {O2D_UG1, O2D_UG2, O2D_UX1, O2D_UX2}, db[4] = {O2D_DG1, O2D_DG2, O2D_DX1, O2D_DX2};
    for (int i = 0; i < 4; i++) {
        if (((a.use & ba[i]) != 0u) != ((b.use & bb[i]) != 0u) || ((a.def & ba[i]) != 0u) != ((b.def & bb[i]) != 0u)) return slow;
        if (a.use & ba[i]) w |= ub[i];
        if (a.def & ba[i]) w |= db[i];
    }
    // (the "touches RSP" bit is added again from the sets)
    O2Dsc t{w | ((a.prop & ~O2P_STACK) << O2D_PROP_SH), a.def & ~VA, a.use & ~VA};
    if ((a.prop & O2P_STACK) && !((a.def | a.use) & O2_G(RSP))) t.w |= O2P_STACK << O2D_PROP_SH;
    if (!o2_du_eq(o2_dsc_eval(t, IrOp{op, 8, 9, 0, 0u, 1ull}), a)) return slow;
    // r1 == r2
    {
        const IrOp o{op, 8, 8, 0, 0u, 1ull};
        const O2Du c = o2_du_ref(o);
        if (!o2_du_eq(o2_dsc_eval(t, o), c)) {
            t.w |= O2D_EQZ;
            if (!o2_du_eq(o2_dsc_eval(t, o), c)) return slow;
        }
    }
    // imm == 0
    {
        const IrOp o{op, 8, 9, 0, 0u, 0ull}, o32{op, 8, 9, 0, 0u, 1ull << 32};
        const O2Du z = o2_du_ref(o), z32 = o2_du_ref(o32);
        if (!o2_du_eq(o2_dsc_eval(t, o), z) || !o2_du_eq(o2_dsc_eval(t, o32), z32)) {
            O2Dsc t64 = t, t32 = t; t64.w |= O2D_Z64; t32.w |= O2D_Z32;
            if (o2_du_eq(o2_dsc_eval(t64, o), z) && o2_du_eq(o2_dsc_eval(t64, o32), z32)) t = t64;
            else if (o2_du_eq(o2_dsc_eval(t32, o), z) && o2_du_eq(o2_dsc_eval(t32, o32), z32)) t = t32;
            else return slow;
        }
    }
    // r2 a count of zero
    {
        const IrOp o{op, 8, 0, 0, 0u, 1ull}, o64{op, 8, 64, 0, 0u, 1ull};
        const O2Du c = o2_du_ref(o);
        if (!o2_du_eq(o2_dsc_eval(t, o), c)) {
            t.w |= O2D_CNT;
            if (!o2_du_eq(o2_dsc_eval(t, o), c) || !o2_du_eq(o2_dsc_eval(t, o64), o2_du_ref(o64))) return slow;
        }
    }
    // a frame operand
    {
        const IrOp o{op, 8, RBP, 0, 0u, 1ull};
        const O2Du c = o2_du_ref(o);
        if (!o2_du_eq(o2_dsc_eval(t, o), c)) {
            t.w |= O2D_FRM;
            if (!o2_du_eq(o2_dsc_eval(t, o), c)) return slow;
        }
    }
    // everything else must not matter, or must matter the way the shape says (a sample here, to keep
    // the constant evaluation short; all of it in o2_du_selfcheck)
    const uint8_t rr[8] = {RAX, RCX, RSP, RBP, 8, 13, 14, 15}, ff[6] = {0x00, 0x01, 0x10, 0x20, 0x40, 0x89};
    const uint32_t aa[4] = {0u, O2_FLAGS | O2_G(RBX) | O2_G(RDI), IR_IDX_MAGIC | (2u << 8) | 12u, 0x00030007u};
    const uint64_t ii[4] = {0ull, 63ull, 64ull, 0xFFFFFFFFFFFFFFFFull};
    for (int i = 0; i < 8; i++) {
        const IrOp o{op, rr[i], rr[(i * 3 + 1) % 8], ff[i % 6], aa[i % 4], ii[(i + 1) % 4]};
        if (!o2_du_eq(o2_dsc_eval(t, o), o2_du_ref(o))) return slow;
    }
    for (int i = 0; i < 6; i++) {
        const IrOp o{op, 8, 9, ff[i], aa[(i + 1) % 4], ii[i % 4]};
        if (!o2_du_eq(o2_dsc_eval(t, o), o2_du_ref(o))) return slow;
    }
    return t;
}
// (eight pieces: each is one constant evaluation, with the compiler's step limit to itself)
struct O2DscPiece { O2Dsc e[32]; };
struct O2DscTab { O2Dsc e[256]; };
constexpr O2DscPiece o2_dsc_piece(uint32_t first) {
    O2DscPiece t{};
    for (uint32_t i = 0; i < 32u; i++) t.e[i] = o2_dsc_of((uint8_t)(first + i));
    return t;
}
static constexpr O2DscPiece O2_DSCP0 = o2_dsc_piece(0u), O2_DSCP1 = o2_dsc_piece(32u), O2_DSCP2 = o2_dsc_piece(64u),
                            O2_DSCP3 = o2_dsc_piece(96u), O2_DSCP4 = o2_dsc_piece(128u), O2_DSCP5 = o2_dsc_piece(160u),
                            O2_DSCP6 = o2_dsc_piece(192u), O2_DSCP7 = o2_dsc_piece(224u);
constexpr O2DscTab o2_dsc_join() {
    O2DscTab t{};
    for (uint32_t i = 0; i < 32u; i++) {
        t.e[i] = O2_DSCP0.e[i]; t.e[32u + i] = O2_DSCP1.e[i]; t.e[64u + i] = O2_DSCP2.e[i]; t.e[96u + i] = O2_DSCP3.e[i];
        t.e[128u + i] = O2_DSCP4.e[i]; t.e[160u + i] = O2_DSCP5.e[i]; t.e[192u + i] = O2_DSCP6.e[i]; t.e[224u + i] = O2_DSCP7.e[i];
    }
    return t;
}
static constexpr O2DscTab O2_DSC = o2_dsc_join();
constexpr uint32_t o2_dsc_nslow(uint32_t last) {
    uint32_t c = 0u;
    for (uint32_t i = 0; i <= last; i++) if (O2_DSC.e[i].w & O2D_SLOW) c++;
    return c;
}
// Slow today: the calls and the return (they read `aux`), IR_VEX, the three ops that have no arm in
// o2_du_ref (they stop the optimizer anyway). More than a dozen means a probe no longer fits.
static_assert(o2_dsc_nslow(IR_RESTORE64) <= 14u, "o2_du: too many ops off the table");
static_assert(!(O2_DSC.e[IR_MOV_RR64].w & O2D_SLOW) && !(O2_DSC.e[IR_MOV_RM64].w & O2D_SLOW) && !(O2_DSC.e[IR_MOV_RI64].w & O2D_SLOW) &&
              !(O2_DSC.e[IR_SUB_RR64].w & O2D_SLOW) && !(O2_DSC.e[IR_SHL_I64].w & O2D_SLOW) && !(O2_DSC.e[IR_JCC].w & O2D_SLOW), "o2_du table");

__host__ __device__ __forceinline__ O2Du o2_du(const IrOp& o) {
    const O2Dsc t = O2_DSC.e[o.op];
    if (t.w & O2D_SLOW) return o2_du_ref(o);
    return o2_dsc_eval(t, o);
}
// Host: o2_du() against o2_du_ref() for every opcode and operand combination; the number of differences.
inline uint32_t o2_du_selfcheck(bool verbose, uint64_t* checked = nullptr) {
    uint32_t bad = 0u; uint64_t cnt = 0u;
    const uint8_t ff[6] = {0x00, 0x01, 0x10, 0x20, 0x40, 0xB9};
    const uint32_t aa[6] = {0u, O2_FLAGS | O2_G(RBX) | O2_G(RDI), IR_IDX_MAGIC | (2u << 8) | 12u, IR_IDX_MAGIC | 4u, 0x00030007u, 0xFFFFFFFFu};
    const uint64_t ii[8] = {0ull, 1ull, 63ull, 64ull, 1ull << 32, 0xFFFFFFFFull, 0xFFFFFFFFFFFFFFFFull, 0x8000000000000040ull};
    for (uint32_t op = 0; op < 256u; op++) {
        if (op == IR_VEX || op == IR_X87) continue;   // (always through o2_du_ref)
        for (uint32_t r1 = 0; r1 < 16u; r1++) for (uint32_t r2 = 0; r2 < 80u; r2 += (r2 < 16u ? 1u : 16u))
        for (int f = 0; f < 6; f++) for (int a = 0; a < 6; a++) for (int i = 0; i < 8; i++) {
            const IrOp o{(uint8_t)op, (uint8_t)r1, (uint8_t)r2, ff[f], aa[a], ii[i]};
            const O2Du x = o2_du(o), y = o2_du_ref(o);
            cnt++;
            if (!o2_du_eq(x, y)) {
                if (verbose && bad < 20u) fprintf(stderr, "[o2_du selfcheck] op %u r1 %u r2 %u flags %02x aux %08x imm %llx: table %08x/%08x/%x ref %08x/%08x/%x\n",
                                                  op, r1, r2, ff[f], aa[a], (unsigned long long)ii[i], x.def, x.use, x.prop, y.def, y.use, y.prop);
                bad++;
            }
        }
    }
    if (checked) *checked = cnt;
    return bad;
}

// The registers a call reads, found from the untouched generator output.
// Every call emitter in gpucc loads the argument registers (plus AL for variadic callees and the
// function-pointer register) from temporaries in one straight run directly before the CALL, after
// the stack-alignment store. So the registers a call really reads are the ones defined in that run;
// treating all six argument registers as read would keep unrelated registers alive across the
// whole function.
// Must run before any pass rewrites the function: later passes may delete or change those loads.
__host__ __device__ inline uint32_t o2_call_arg_regs(const IrOp* ops, uint32_t i) {
    const uint32_t ARGSET = O2_ARG_REGS | O2_G(RAX) | O2_G(R10) | O2_G(R11) | (0xFFu << 17);
    uint32_t use = 0u;
    uint32_t seen = 0u;
    for (uint32_t j = i; j-- > 0u && seen < 48u;) {
        if (ops[j].op == IR_NOP) continue;
        const O2Du p = o2_du(ops[j]);
        const uint32_t pd = p.def & ~O2_FLAGS;
        const bool vec = ops[j].op == IR_VEX && (ops[j].aux & VX_MEM) && !(ops[j].aux & VX_STORE);      // (an argument of 16 or 32 bytes)
        if (!((p.prop & O2P_PURE) || vec) || pd == 0u || (pd & ~ARGSET) != 0u) break;
        use |= pd;
        seen++;
    }
    return use;
}

// live-out of op i given the converged/in-progress live-in array L
__host__ __device__ __forceinline__ uint32_t o2_live_out(const IrOp* ops, const uint32_t* L, uint32_t n,
                                                         uint32_t i, uint32_t prop) {
    uint32_t out = 0u;
    if (!(prop & O2P_STOP)) out |= (i + 1u < n) ? L[i + 1u] : O2_ALL;
    if (prop & O2P_BRANCH) {
        uint32_t t = (uint32_t)ops[i].imm;
        out |= (t < n) ? L[t] : O2_ALL;
    }
    return out;
}

// ---- pass 2: PUSH/POP pair -> register move (one chunk) ----
__host__ __device__ inline void o2_pushpop_chunk(IrOp* ops, const uint32_t* L, uint32_t n,
                                                 uint32_t c_s, uint32_t c_e) {
    const uint32_t MAXD = 8u;
    uint32_t st_idx[MAXD];
    uint32_t st_mask[MAXD];
    uint32_t dirty = 0u;   // bit d: open region d is not convertible
    uint32_t isx = 0u;     // bit d: open region d holds an XMM register (`sub rsp,8; movsd [rsp],x`)
    uint32_t pk_idx[MAXD][2];   // `mov X,[rsp]` inside region d: reads the pushed value back
    uint32_t pk_n[MAXD];
    uint32_t depth = 0u, lost = 0u;
    for (uint32_t i = c_s; i < c_e; i++) {
        const IrOp o = ops[i];
        // A deleted op keeps its branch-target mark, so test the mark before skipping NOPs.
        if ((o.flags & 1u) || o.op == IR_CLABEL) dirty = 0xFFu;   // a label inside every open region
        if (o.op == IR_NOP || o.op == IR_CLABEL) continue;
        if ((o.flags & 0x30u) != 0u) dirty = 0xFFu;
        // XMM temporary on the stack: `sub rsp,8; movsd [rsp],A` ... `movsd B,[rsp]; add rsp,8`
        if (o.op == IR_SUB_RI64 && o.r1 == RSP && o.imm == 8ull && i + 1u < c_e &&
            ops[i + 1u].op == IR_MOVSD_MX && ops[i + 1u].r1 == RSP && ops[i + 1u].imm == 0ull &&
            (ops[i + 1u].flags & 0x31u) == 0u && !ir_has_idx(ops[i + 1u])) {
            if (depth < MAXD) {
                st_idx[depth] = i; st_mask[depth] = 0u; pk_n[depth] = 0u;
                dirty &= ~(1u << depth); isx |= (1u << depth);
                depth++;
            } else { lost++; dirty = 0xFFu; }
            i++;
            continue;
        }
        if (o.op == IR_MOVSD_XM && o.r2 == RSP && o.imm == 0ull && !ir_has_idx(o) && i + 1u < c_e &&
            ops[i + 1u].op == IR_ADD_RI64 && ops[i + 1u].r1 == RSP && ops[i + 1u].imm == 8ull &&
            (ops[i + 1u].flags & 0x31u) == 0u) {
            if (lost > 0u) { lost--; dirty = 0xFFu; i++; continue; }
            if (depth == 0u) { i++; continue; }   // matches a push from before this chunk
            depth--;
            const uint32_t pi = st_idx[depth];
            uint32_t m = st_mask[depth];
            if (!((isx >> depth) & 1u)) {
                dirty = 0xFFu;   // pairs with a GPR push: leave everything around it alone
            } else {
                const uint8_t A = ops[pi + 1u].r2, B = o.r1;
                const uint32_t after = (i + 2u < n) ? L[i + 2u] : O2_ALL;
                uint8_t T = 0xFFu;
                // The removed `sub`/`add` wrote EFLAGS: nothing may read those flags.
                if (!(dirty & (1u << depth)) && !(L[pi + 1u] & O2_FLAGS) && !(after & O2_FLAGS)) {
                    if (!(m & o2_x(B))) {
                        T = B;
                    } else {
                        for (uint8_t r = 13u; r >= 3u; r--) {
                            if (!(m & o2_x(r)) && !(after & o2_x(r)) && r != A) { T = r; break; }
                        }
                    }
                }
                if (T != 0xFFu) {
                    ops[pi].op = IR_NOP;
                    if (T == A) ops[pi + 1u].op = IR_NOP;
                    else ops[pi + 1u] = IrOp{IR_MOVAPS_XX, T, A, ops[pi + 1u].flags, 0u, 0ull};
                    if (T == B) ops[i].op = IR_NOP;
                    else ops[i] = IrOp{IR_MOVAPS_XX, B, T, o.flags, 0u, 0ull};
                    ops[i + 1u].op = IR_NOP;
                    m |= o2_x(T);
                }
                m |= o2_x(A) | o2_x(B);
            }
            if (depth > 0u) st_mask[depth - 1u] |= m;
            i++;
            continue;
        }
        if (o.op == IR_MOV_RM64 && o.r2 == RSP && o.imm == 0ull && !ir_has_idx(o) && o.r1 != RSP &&
            depth > 0u && lost == 0u && !((isx >> (depth - 1u)) & 1u) && pk_n[depth - 1u] < 2u) {
            pk_idx[depth - 1u][pk_n[depth - 1u]++] = i;
            for (uint32_t d = 0; d < depth; d++) st_mask[d] |= O2_G(o.r1);
            continue;
        }
        if (o.op == IR_PUSH) {
            if (depth < MAXD) {
                st_idx[depth] = i; st_mask[depth] = 0u; pk_n[depth] = 0u;
                dirty &= ~(1u << depth); isx &= ~(1u << depth);
                depth++;
            } else { lost++; dirty = 0xFFu; }
            continue;
        }
        if (o.op == IR_POP) {
            if (lost > 0u) { lost--; dirty = 0xFFu; continue; }
            if (depth == 0u) continue;   // matches a PUSH from before this chunk
            depth--;
            const uint32_t pi = st_idx[depth];
            const uint8_t A = ops[pi].r1, B = o.r1;
            uint32_t m = st_mask[depth];
            uint8_t T = 0xFFu;
            if ((isx >> depth) & 1u) dirty = 0xFFu;   // pairs with an XMM push: not a register pair
            if (!(dirty & (1u << depth)) && A != RSP && B != RSP) {
                if (!(m & O2_G(B))) {
                    T = B;
                } else {
                    const uint32_t after = (i + 1u < n) ? L[i + 1u] : O2_ALL;
                    const uint8_t cand[7] = {R11, R10, R9, R8, RSI, RDI, RDX};
                    for (int c = 0; c < 7; c++) {
                        uint8_t r = cand[c];
                        if (!(m & O2_G(r)) && !(after & O2_G(r)) && r != A) { T = r; break; }
                    }
                }
            }
            if (T != 0xFFu) {
                ops[pi] = {IR_MOV_RR64, T, A, ops[pi].flags, 0u, 0ull};
                if (T == B) ops[i].op = IR_NOP;
                else ops[i] = {IR_MOV_RR64, B, T, o.flags, 0u, 0ull};
                for (uint32_t k = 0; k < pk_n[depth]; k++) {
                    const uint32_t x = pk_idx[depth][k];
                    ops[x] = IrOp{IR_MOV_RR64, ops[x].r1, T, ops[x].flags, 0u, 0ull};
                }
                m |= O2_G(T);
            }
            m |= O2_G(A) | O2_G(B);
            if (depth > 0u) st_mask[depth - 1u] |= m;
            continue;
        }
        const O2Du du = o2_du(o);
        if (du.prop & (O2P_STACK | O2P_BAIL)) dirty = 0xFFu;
        const uint32_t touched = du.def | du.use;
        for (uint32_t d = 0; d < depth; d++) st_mask[d] |= touched;
    }
}

// The object an `lea r,[rbp+disp]` points into, kept in its aux field so that the frame-slot stage knows
// which slots the address can reach:
//   0                      unknown
//   1 .. 0x3FFFFFFF        the object is [disp, disp + aux)   (what the code generator emits)
//   0x40000000 | back << 15 | size   the object is [disp - back, disp - back + size)   (after opt2 folded an offset in)
__host__ __device__ __forceinline__ void o2_lea_cover(const IrOp& o, int32_t& cd, uint32_t& cs) {
    const int32_t d = (int32_t)(int64_t)o.imm;
    if (o.aux == 0u || o.aux >= 0x80000000u) { cd = 0; cs = 0u; }
    else if (o.aux < 0x40000000u) { cd = d; cs = o.aux; }
    else { cd = d - (int32_t)((o.aux >> 15) & 0x7FFFu); cs = o.aux & 0x7FFFu; }
}
__host__ __device__ __forceinline__ uint32_t o2_lea_aux(int32_t disp, int32_t cd, uint32_t cs) {
    if (cs == 0u) return 0u;
    const int64_t back = (int64_t)disp - (int64_t)cd;
    if (back == 0 && cs < 0x40000000u) return cs;
    if (back >= 0 && back < 32768 && cs < 32768u) return 0x40000000u | ((uint32_t)back << 15) | cs;
    return 0u;
}

// ---- pass 3: block-local value tracking (one chunk) ----
// Per register it knows one of:
//   constant c
//   root + off, exact in 64 bits   (a copy when off == 0; root == RBP gives frame addresses)
//   low 32 bits equal to root's    (after a 32-bit move or sign extension)
// and uses that to: read the original register instead of a copy, fold address arithmetic into
// [root + disp] operands and LEAs, fold constant arithmetic, turn reg-reg ALU ops with a constant
// source into immediates, and resolve branches whose flags come from constants.
struct O2Vals {
    uint8_t  root[16];
    int32_t  off[16];
    uint64_t cval[16];
    uint16_t full;       // bit r: relation to root[r] is exact in 64 bits (else: low 32 bits, off == 0)
    uint16_t cst;        // bit r: register holds the constant cval[r]
    uint16_t deps[16];   // deps[s]: registers whose root is s
    uint8_t  fl_known;   // EFLAGS known: bit0 ZF, bit1 SF, bit2 CF, bit3 OF, bit7 = valid
    uint16_t zx;         // bit r: the upper 32 bits of r are zero
    uint16_t z8, z16, z31;   // (tidy) bit r: r < 2^8 / 2^16 / 2^31 as a 64-bit value; each implies zx
    // (tidy, see o2t_fuse) t_sxa is the sign extension of the low half of t_sxb.
    uint8_t  t_sxa, t_sxb;
    // frame slots whose current content is also in a register: low mbytes[k] bytes of mreg[k] == [rbp + mdisp[k]]
    int32_t  mdisp[12];
    uint8_t  mbytes[12]; // 0 = free
    uint8_t  mreg[12];
    uint8_t  mnext;
    // Shifted values, for rotate recognition: register r holds `v << k` or `v >> k` (logical), where v is
    // the current value of register sh_src[r], or of the 32-bit frame slot [rbp + sh_src[r]] (sh_slot).
    //   sh_32: holds for the low 32 bits of r, with v the low 32 bits of the source, zero-extended
    //   sh_64: holds in all 64 bits (register sources only)
    uint16_t sh_32, sh_64, sh_right, sh_slot;
    uint8_t  sh_k[16];
    int32_t  sh_src[16];
    uint32_t sh_idx[16];   // IR index of the shift op
    int32_t  sh_vnext;     // sources 16.. name values no register holds any more (see sh_name_shift)
    uint16_t sh_own;       // bit r: r is the register that op sh_idx[r] shifted (not a copy of it) and no op
                           // other than `mov r32,r32` has read r, or any flag, since
    // For a register with an exact relation to RBP: the frame object its address points into,
    // [cov_d, cov_d + cov_sp); cov_sp == 0 = unknown. Only read while that relation holds.
    int32_t  cov_d[16];
    uint32_t cov_sp[16];
    // The registers in sc_set all hold one value, which is non-zero exactly when condition sc_cc holds
    // for the current EFLAGS: the 0 / 1 result of an IR_SETCC (O2T_FUSE), or the result of an arithmetic
    // / logic op whose ZF is still in place (sc_cc = NE; pass bit 17), or a copy of either, and no op
    // has written EFLAGS since - a shift by CL counts as writing them. A `test R,R` / `cmp R,0` on one
    // of them can then go, and its readers read the flags that are still there (o2t_fuse). sc_w64: the
    // value is the result of a 64-bit op (a 32-bit test of it would look at half of it).
    uint16_t sc_set; uint8_t sc_cc; bool sc_w64;

    __host__ __device__ __forceinline__ void sh_drop(int x) { sh_32 &= (uint16_t)~(1u << x); sh_64 &= (uint16_t)~(1u << x); }
    __host__ __device__ __forceinline__ void mem_clear() {
        for (int k = 0; k < 12; k++) mbytes[k] = 0;
        sh_32 &= (uint16_t)~sh_slot; sh_64 &= (uint16_t)~sh_slot;
    }
    __host__ __device__ __forceinline__ void mem_kill_range(int32_t d, int32_t bytes) {
        for (int k = 0; k < 12; k++)
            if (mbytes[k] && d < mdisp[k] + (int32_t)mbytes[k] && mdisp[k] < d + bytes) mbytes[k] = 0;
        uint16_t m = (uint16_t)((sh_32 | sh_64) & sh_slot);
        while (m) {
            int x = 0; while (!((m >> x) & 1u)) x++;
            m &= (uint16_t)~(1u << x);
            if (d < sh_src[x] + 4 && sh_src[x] < d + bytes) sh_drop(x);
        }
    }
    __host__ __device__ __forceinline__ void mem_add(int32_t d, uint8_t bytes, uint8_t reg) {
        if (reg >= 16 || reg == RSP) return;
        int slot = -1;
        for (int k = 0; k < 12; k++) if (!mbytes[k]) { slot = k; break; }
        if (slot < 0) { slot = mnext; mnext = (uint8_t)((mnext + 1u) % 12u); }
        mdisp[slot] = d; mbytes[slot] = bytes; mreg[slot] = reg;
    }
    __host__ __device__ __forceinline__ int mem_find(int32_t d, uint8_t bytes) const {
        for (int k = 0; k < 12; k++) if (mbytes[k] >= bytes && mdisp[k] == d) return k;
        return -1;
    }
    __host__ __device__ __forceinline__ void reset() {
        for (int r = 0; r < 16; r++) { root[r] = (uint8_t)r; off[r] = 0; deps[r] = 0; }
        full = 0; cst = 0; fl_known = 0; zx = 0; mnext = 0;
        z8 = 0; z16 = 0; z31 = 0;
        t_sxa = 0xFFu; t_sxb = 0xFFu;
        sh_32 = 0; sh_64 = 0; sh_right = 0; sh_slot = 0; sh_own = 0; sh_vnext = 16;
        sc_set = 0; sc_cc = 0; sc_w64 = false;
        mem_clear();
    }
    __host__ __device__ __forceinline__ bool is_const(uint8_t r) const { return r < 16 && ((cst >> r) & 1u); }
    __host__ __device__ __forceinline__ bool has_full(uint8_t r) const {
        return r < 16 && root[r] != r && ((full >> r) & 1u);
    }
    __host__ __device__ __forceinline__ void unlink(uint8_t x) {
        if (root[x] != x) deps[root[x]] &= (uint16_t)~(1u << x);
        root[x] = x; off[x] = 0; full &= (uint16_t)~(1u << x);
    }
    __host__ __device__ __forceinline__ void link(uint8_t d, uint8_t s, int32_t o, bool is_full) {
        if (d == s || d >= 16 || s >= 16) return;
        root[d] = s; off[d] = o; deps[s] |= (uint16_t)(1u << d);
        if (is_full) full |= (uint16_t)(1u << d); else full &= (uint16_t)~(1u << d);
    }
    // r is about to be redefined
    __host__ __device__ inline void kill(uint8_t r) {
        uint16_t dm = deps[r];
        const uint8_t q = root[r];
        const bool rq = (q != r), rq_full = rq && ((full >> r) & 1u);
        const int32_t oq = off[r];
        deps[r] = 0;
        while (dm) {
            int x = 0; while (!((dm >> x) & 1u)) x++;
            dm &= (uint16_t)~(1u << x);
            const bool xf = ((full >> x) & 1u) != 0;
            const int32_t ox = off[x];
            root[x] = (uint8_t)x; off[x] = 0; full &= (uint16_t)~(1u << x);
            if (!rq || q == (uint8_t)x) continue;
            if (xf && rq_full) {
                const int64_t so = (int64_t)ox + (int64_t)oq;
                cov_sp[x] = 0u;
                if (so >= -2147483647LL && so <= 2147483647LL) link((uint8_t)x, q, (int32_t)so, true);
            } else if (ox == 0 && oq == 0) {
                link((uint8_t)x, q, 0, false);   // at least the low 32 bits still agree
            }
        }
        unlink(r);
        cst &= (uint16_t)~(1u << r);
        zx  &= (uint16_t)~(1u << r);
        z8 &= (uint16_t)~(1u << r); z16 &= (uint16_t)~(1u << r); z31 &= (uint16_t)~(1u << r);
        if (r == t_sxa || r == t_sxb) t_sxa = 0xFFu;
        for (int k = 0; k < 12; k++) if (mbytes[k] && mreg[k] == r) mbytes[k] = 0;
        sh_drop(r);
        uint16_t sm = (uint16_t)((sh_32 | sh_64) & ~sh_slot);
        while (sm) {
            int x = 0; while (!((sm >> x) & 1u)) x++;
            sm &= (uint16_t)~(1u << x);
            if (sh_src[x] == (int32_t)r) sh_drop(x);
        }
    }
    // r += c in place (64-bit, r is not RSP): a register known as r + k is now r + (k - c), and r keeps
    // its own relation to its root with the offset moved. Everything else known about r is dropped.
    __host__ __device__ inline void inplace_add(uint8_t r, int64_t c) {
        uint16_t dm = deps[r];
        while (dm) {
            int x = 0; while (!((dm >> x) & 1u)) x++;
            dm &= (uint16_t)~(1u << x);
            const int64_t no = (int64_t)off[x] - c;
            if (((full >> x) & 1u) && no > -2147483647LL && no <= 2147483647LL) { off[x] = (int32_t)no; continue; }
            root[x] = (uint8_t)x; off[x] = 0; full &= (uint16_t)~(1u << x); deps[r] &= (uint16_t)~(1u << x);
        }
        if (root[r] != r) {
            const int64_t no = (int64_t)off[r] + c;
            if (((full >> r) & 1u) && no > -2147483647LL && no <= 2147483647LL) off[r] = (int32_t)no; else unlink(r);
        }
        cst &= (uint16_t)~(1u << r);
        zx  &= (uint16_t)~(1u << r);
        z8 &= (uint16_t)~(1u << r); z16 &= (uint16_t)~(1u << r); z31 &= (uint16_t)~(1u << r);
        if (r == t_sxa || r == t_sxb) t_sxa = 0xFFu;
        for (int k = 0; k < 12; k++) if (mbytes[k] && mreg[k] == r) mbytes[k] = 0;
        sh_drop(r);
        uint16_t sm = (uint16_t)((sh_32 | sh_64) & ~sh_slot);
        while (sm) {
            int x = 0; while (!((sm >> x) & 1u)) x++;
            sm &= (uint16_t)~(1u << x);
            if (sh_src[x] == (int32_t)r) sh_drop(x);
        }
    }
    // Names the value register r holds right now: returns 0 = cannot, 1 = the low 32 bits of r equal those
    // of the source, 2 = r equals the source register in all 64 bits.
    __host__ __device__ inline int sh_name(uint8_t r, bool& is_slot, int32_t& src) const {
        if (r >= 16) return 0;
        if (root[r] != r && off[r] == 0 && root[r] != RSP) { is_slot = false; src = (int32_t)root[r]; return ((full >> r) & 1u) ? 2 : 1; }
        for (int k = 0; k < 12; k++) if (mbytes[k] == 4 && mreg[k] == r) { is_slot = true; src = mdisp[k]; return 1; }
        return 0;
    }
    // The same for a register that is about to be shifted in place. Besides sh_name's cases: another
    // register may hold a copy of r (the copy then names the value), or r may itself be the source of
    // existing relations - those are moved to a fresh name for "the value r had before this shift".
    __host__ __device__ inline int sh_name_shift(uint8_t r, bool& is_slot, int32_t& src) {
        const int nm = sh_name(r, is_slot, src);
        if (nm != 0 || r >= 16) return nm;
        uint16_t dm = deps[r];
        while (dm) {
            int x = 0; while (!((dm >> x) & 1u)) x++;
            dm &= (uint16_t)~(1u << x);
            if (off[x] == 0 && x != RSP) { is_slot = false; src = x; return ((full >> x) & 1u) ? 2 : 1; }
        }
        uint16_t sm = (uint16_t)((sh_32 | sh_64) & ~sh_slot);
        bool any = false;
        const int32_t vid = sh_vnext;
        while (sm) {
            int x = 0; while (!((sm >> x) & 1u)) x++;
            sm &= (uint16_t)~(1u << x);
            if (sh_src[x] == (int32_t)r && x != (int)r) { sh_src[x] = vid; any = true; }
        }
        if (!any) return 0;
        sh_vnext++;
        is_slot = false; src = vid;
        return 2;
    }
    __host__ __device__ __forceinline__ void sh_set(uint8_t r, bool right, bool is_slot, bool r32, bool r64,
                                                    int32_t src, uint8_t k, uint32_t idx) {
        const uint16_t b = (uint16_t)(1u << r);
        sh_32    = r32     ? (uint16_t)(sh_32 | b)    : (uint16_t)(sh_32 & ~b);
        sh_64    = r64     ? (uint16_t)(sh_64 | b)    : (uint16_t)(sh_64 & ~b);
        sh_right = right   ? (uint16_t)(sh_right | b) : (uint16_t)(sh_right & ~b);
        sh_slot  = is_slot ? (uint16_t)(sh_slot | b)  : (uint16_t)(sh_slot & ~b);
        sh_k[r] = k; sh_src[r] = src; sh_idx[r] = idx; sh_own &= (uint16_t)~b;
    }
    __host__ __device__ __forceinline__ bool is_zx(uint8_t r) const {
        return r < 16 && (((zx >> r) & 1u) || (((cst >> r) & 1u) && cval[r] <= 0xFFFFFFFFull));
    }
    __host__ __device__ __forceinline__ uint8_t r64(uint8_t r) const {
        return (has_full(r) && off[r] == 0) ? root[r] : r;
    }
    __host__ __device__ __forceinline__ uint8_t r32(uint8_t r) const {
        return (r < 16 && root[r] != r && off[r] == 0) ? root[r] : r;
    }
};

__host__ __device__ __forceinline__ bool o2_fits32(int64_t v) { return v >= -2147483648LL && v <= 2147483647LL; }

__host__ __device__ __forceinline__ uint8_t o2_flags_sub(uint64_t a, uint64_t b, bool w64) {
    uint8_t f = 0x80u;
    if (w64) {
        const uint64_t r = a - b;
        if (r == 0) f |= 1u;
        if (r >> 63) f |= 2u;
        if (a < b) f |= 4u;
        if (((a ^ b) & (a ^ r)) >> 63) f |= 8u;
    } else {
        const uint32_t x = (uint32_t)a, y = (uint32_t)b, r = x - y;
        if (r == 0) f |= 1u;
        if (r >> 31) f |= 2u;
        if (x < y) f |= 4u;
        if (((x ^ y) & (x ^ r)) >> 31) f |= 8u;
    }
    return f;
}
__host__ __device__ __forceinline__ uint8_t o2_flags_and(uint64_t a, uint64_t b, bool w64) {
    uint8_t f = 0x80u;
    const uint64_t r = w64 ? (a & b) : (uint64_t)(uint32_t)(a & b);
    if (r == 0) f |= 1u;
    if (w64 ? (r >> 63) : (r >> 31)) f |= 2u;
    return f;
}
// 1 = condition true, 0 = false, -1 = cannot tell
__host__ __device__ __forceinline__ int o2_eval_cc(uint8_t f, uint8_t cc) {
    if (!(f & 0x80u) || cc > 15u) return -1;   // (cc > 15: a jump table entry)
    const bool zf = f & 1u, sf = (f & 2u) != 0, cf = (f & 4u) != 0, of = (f & 8u) != 0;
    bool v;
    switch (cc & 0xEu) {
        case 0x0: v = of; break;
        case 0x2: v = cf; break;
        case 0x4: v = zf; break;
        case 0x6: v = cf || zf; break;
        case 0x8: v = sf; break;
        case 0xC: v = (sf != of); break;
        case 0xE: v = zf || (sf != of); break;
        default: return -1;   // parity
    }
    return ((cc & 1u) ? !v : v) ? 1 : 0;
}

__host__ __device__ __forceinline__ IrOp o2_mk_movi(uint8_t d, uint64_t c, uint8_t fl) {
    if (c <= 0xFFFFFFFFull) return IrOp{IR_MOV_RI32, d, 0, fl, 0u, c};
    return IrOp{IR_MOV_RI64, d, 0, fl, 0u, c};
}

// ============================================================
// "tidy": what the single-pass code generator leaves behind on branchy integer code.
// Five switches in the pass mask (the five highest bits):
//   bit 31 (O2T_FOLD)   a constant in the destination of a commutative op (`mov r,c; op r,s` ->
//                       `mov r,s; op r,c`), compares of a copy. (NOT / NEG of a constant and the shift
//                       for a multiplication by 2^k are folded in the value pass proper, pass bit 17:
//                       there the constant result is known even where the op has to stay, and an
//                       `imul` that the pass itself produced is seen too.)
//   bit 30 (O2T_FUSE)   branch / setcc / cmov on a materialised boolean reads the original flags
//                       (o2t_fuse; with pass bit 17 also on the result of an add / sub / and / or /
//                       xor / neg whose flags are still in place); `movsxd a,b; test a,a` tests b
//   bit 29 (O2T_RANGE)  value ranges (< 2^8, < 2^16, < 2^31) through masks, zero extensions, right
//                       shifts and copies: extensions and masks that change nothing are dropped
//   bit 28 (O2T_COAL)   a value computed in one register and copied to another is computed there
//   bit 27 (O2T_JUMPS)  `jcc A; jmp B; A:` -> `j!cc B`; a jump to a jump goes to the final target
// The first three live inside the value pass (hooks o2t_fuse / o2t_pre / o2t_range / o2t_apply).
// ============================================================
#define O2T_FOLD  0x80000000u
#define O2T_FUSE  0x40000000u
#define O2T_RANGE 0x20000000u
#define O2T_COAL  0x10000000u   // bit 28: o2t_coalesce_chunk
#define O2T_JUMPS 0x08000000u   // bit 27: o2t_jumps (jcc over jmp, jumps to jumps)

// range class of a constant: bit 0 = < 2^8, bit 1 = < 2^16, bit 2 = < 2^31, bit 3 = < 2^32
__host__ __device__ __forceinline__ uint32_t o2t_cls_const(uint64_t c) {
    return (c < 0x100ull ? 1u : 0u) | (c < 0x10000ull ? 2u : 0u) | (c < 0x80000000ull ? 4u : 0u) |
           (c <= 0xFFFFFFFFull ? 8u : 0u);
}
__host__ __device__ __forceinline__ uint32_t o2t_cls(const O2Vals& V, uint8_t r) {
    if (r >= 16) return 0u;
    if ((V.cst >> r) & 1u) return o2t_cls_const(V.cval[r]);
    return ((V.z8 >> r) & 1u) | (((V.z16 >> r) & 1u) << 1) | (((V.z31 >> r) & 1u) << 2) | (((V.zx >> r) & 1u) << 3);
}

// Per-opcode description for the two hooks, as one word so that the 32 lanes of a warp (each on a
// different kind of op) do not take the arms of a switch one after the other:
//   bits 0-2 / 3-5  operands a / b of the range rule: 0 = nothing, 1 = any, 2 = class of r1, 3 = class
//                   of r2, 4 = class of the immediate
//   bit 6   the rule is a & b (else a | b)     bits 7-10  mask over the result
//   bit 11  the immediate is 32 bits wide      bit 12     right shift by r2
//   bit 13  o2t_pre looks at this op           bit 14     nothing when r1 == r2
//   bit 15  o2t_fuse looks at this op
__host__ __device__ __forceinline__ uint32_t o2t_desc(uint8_t op) {
    switch (op) {
        case IR_MOV_RR64: case IR_MOV_RR32:               return 3u | (7u << 7);
        case IR_MOVZX_RM8: case IR_SETCC:                 return 1u | (15u << 7);
        case IR_MOVZX_RR8:                                return 1u | (15u << 7) | (1u << 13);
        case IR_MOVZX_RM16:                               return 1u | (14u << 7);
        case IR_MOVZX_RR16:                               return 1u | (14u << 7) | (1u << 13);
        case IR_AND_RI32:                                 return 2u | (4u << 3) | (7u << 7) | (1u << 11) | (1u << 13);
        case IR_AND_RI64:                                 return 2u | (4u << 3) | (15u << 7) | (1u << 13);
        case IR_AND_RR32:                                 return 2u | (3u << 3) | (7u << 7) | (1u << 13);
        case IR_AND_RR64:                                 return 2u | (3u << 3) | (15u << 7) | (1u << 13);
        case IR_OR_RR32: case IR_XOR_RR32:                return 2u | (3u << 3) | (1u << 6) | (7u << 7) | (1u << 13) | (1u << 14);
        case IR_OR_RR64: case IR_XOR_RR64:                return 2u | (3u << 3) | (1u << 6) | (15u << 7) | (1u << 13) | (1u << 14);
        case IR_CMOV64:                                   return 2u | (3u << 3) | (1u << 6) | (15u << 7) | (1u << 14);
        case IR_OR_RI32: case IR_XOR_RI32:                return 2u | (4u << 3) | (1u << 6) | (7u << 7) | (1u << 11);
        case IR_OR_RI64: case IR_XOR_RI64:                return 2u | (4u << 3) | (1u << 6) | (15u << 7);
        case IR_SHR_I64:                                  return 2u | (15u << 7) | (1u << 12);
        case IR_ADD_RR32:
        case IR_MOVSX_RR16: case IR_MOVSXD_RR:            return 1u << 13;
        case IR_CMP_RI64: case IR_CMP_RI32:               return (1u << 13) | (1u << 15);
        case IR_TEST_RR64: case IR_TEST_RR32:             return 1u << 15;
        default:                                          return 0u;
    }
}

// Range class of what `o` (in its final form) leaves in its destination, from the state before it.
__host__ __device__ __forceinline__ uint32_t o2t_range(const O2Vals& V, const IrOp& o) {
    const uint32_t d = o2t_desc(o.op);
    if (!(d & 7u)) return 0u;
    const uint32_t ci = (d & (1u << 11)) ? o2t_cls_const((uint64_t)(uint32_t)o.imm) :
                        (((int64_t)o.imm >= 0) ? o2t_cls_const(o.imm) : 0u);
    const uint32_t sa = d & 7u, sb = (d >> 3) & 7u;
    const uint32_t a = (sa == 1u) ? 15u : (sa == 2u) ? o2t_cls(V, o.r1) : o2t_cls(V, o.r2);
    const uint32_t b = (sb == 0u) ? 0u : (sb == 3u) ? o2t_cls(V, o.r2) : ci;
    uint32_t c = ((d & (1u << 6)) ? (a & b) : (a | b)) & ((d >> 7) & 15u);
    if ((d & (1u << 14)) && o.r1 == o.r2) c = 0u;
    if (d & (1u << 12)) {
        const uint32_t k = (uint32_t)o.r2 & 63u;
        if (c & 8u) c |= (k >= 1u ? 4u : 0u) | (k >= 16u ? 2u : 0u) | (k >= 24u ? 1u : 0u);
        c |= (k >= 32u ? 8u : 0u) | (k >= 33u ? 4u : 0u) | (k >= 48u ? 2u : 0u) | (k >= 56u ? 1u : 0u);
    }
    return c;
}
__host__ __device__ __forceinline__ void o2t_apply(O2Vals& V, uint8_t dst, uint32_t cls) {
    if (dst >= 16 || !cls) return;
    const uint16_t b = (uint16_t)(1u << dst);
    if (cls & 1u) V.z8 |= b;
    if (cls & 2u) V.z16 |= b;
    if (cls & 4u) V.z31 |= b;
    V.zx |= b;
}

// Rewrites of `o` (op i, not yet stored) that the value pass then treats like any other op.
__host__ __device__ inline void o2t_pre(IrOp* ops, O2Vals& V, IrOp& o, uint32_t i, uint32_t c_s,
                                        bool flags_dead, bool& changed, uint32_t passes) {
    const uint8_t fl = o.flags;
    if (passes & O2T_FOLD) {
        switch (o.op) {
        case IR_AND_RR32: case IR_OR_RR32: case IR_XOR_RR32: case IR_ADD_RR32:
        case IR_AND_RR64: case IR_OR_RR64: case IR_XOR_RR64: {
            // constant in the destination, variable source: swap the roles. The constant was loaded by a
            // `mov r1,c` a few ops back that nothing else read; that op becomes `mov r1,r2`.
            if (o.r1 == o.r2 || o.r1 >= 16 || o.r2 >= 16 || o.r2 == RSP || !V.is_const(o.r1) || V.is_const(o.r2)) break;
            const bool w64 = (o.op == IR_AND_RR64 || o.op == IR_OR_RR64 || o.op == IR_XOR_RR64);
            const uint64_t c = V.cval[o.r1];
            if (w64 && !o2_fits32((int64_t)c)) break;
            uint32_t k = i; bool found = false;
            for (int steps = 0; k > c_s && steps < 8; steps++) {
                if (ops[k].flags & 1u) break;          // a jump lands between the load and here
                k--;
                const IrOp q = ops[k];
                if (q.op == IR_NOP) continue;
                if (q.op == IR_CLABEL || (q.flags & 0x30u)) break;
                const O2Du dq = o2_du(q);
                if (dq.prop & (O2P_BAIL | O2P_STOP | O2P_BRANCH | O2P_CALL | O2P_STACK)) break;
                if (dq.def & O2_G(o.r1)) {
                    found = (q.op == IR_MOV_RI32 || q.op == IR_MOV_RI64) && q.r1 == o.r1 && !(dq.def & O2_FLAGS);
                    break;
                }
                if ((dq.use & O2_G(o.r1)) || (dq.def & O2_G(o.r2))) break;
            }
            if (!found) break;
            ops[k] = IrOp{(uint8_t)(w64 ? IR_MOV_RR64 : IR_MOV_RR32), o.r1, o.r2, ops[k].flags, 0u, 0ull};
            const uint8_t nop = (o.op == IR_AND_RR32) ? IR_AND_RI32 : (o.op == IR_OR_RR32) ? IR_OR_RI32 :
                                (o.op == IR_XOR_RR32) ? IR_XOR_RI32 : (o.op == IR_ADD_RR32) ? IR_ADD_RI32 :
                                (o.op == IR_AND_RR64) ? IR_AND_RI64 : (o.op == IR_OR_RR64) ? IR_OR_RI64 : IR_XOR_RI64;
            const uint32_t keep = o2t_cls(V, o.r2);
            o = IrOp{nop, o.r1, 0, fl, 0u, w64 ? c : (uint64_t)(int64_t)(int32_t)(uint32_t)c};
            changed = true;
            V.kill(o.r1);                      // r1 now is a copy of r2 (not recorded as a relation)
            if (passes & O2T_RANGE) o2t_apply(V, o.r1, w64 ? keep : (keep & 7u));
            if (!w64) V.zx |= (uint16_t)(1u << o.r1);
            break;
        }
        case IR_CMP_RI64: case IR_CMP_RI32: {
            if (o.r1 >= 16 || V.is_const(o.r1)) break;
            const uint8_t a = (o.op == IR_CMP_RI64) ? V.r64(o.r1) : V.r32(o.r1);
            if (a != o.r1 && a != RSP) { o.r1 = a; changed = true; }
            break;
        }
        default: break;
        }
    }
    if (passes & O2T_RANGE) {
        switch (o.op) {
        case IR_MOVZX_RR8: case IR_MOVZX_RR16: case IR_MOVSX_RR16: case IR_MOVSXD_RR: {
            // an extension of a value that is already that small is a plain copy
            if (o.r1 >= 16 || o.r2 >= 16 || o.r2 == RSP || V.is_const(o.r2)) break;
            const uint32_t c = o2t_cls(V, o.r2);
            const uint32_t need = (o.op == IR_MOVZX_RR8 || o.op == IR_MOVSX_RR16) ? 1u : (o.op == IR_MOVZX_RR16) ? 2u : 4u;
            if (c & need) { o.op = IR_MOV_RR64; changed = true; }
            break;
        }
        case IR_AND_RI32: case IR_AND_RI64: {
            if (!flags_dead || o.r1 >= 16 || V.is_const(o.r1)) break;
            const uint32_t c = o2t_cls(V, o.r1);
            const uint64_t m = (o.op == IR_AND_RI32) ? (uint64_t)(uint32_t)o.imm : o.imm;
            if (((c & 1u) && (m & 0xFFull) == 0xFFull) || ((c & 2u) && (m & 0xFFFFull) == 0xFFFFull) ||
                ((c & 4u) && (m & 0x7FFFFFFFull) == 0x7FFFFFFFull)) { o.op = IR_NOP; changed = true; }
            break;
        }
        default: break;
        }
    }
}

// ---- copy coalescing (one chunk; uses no liveness, only the straight run it looks at) ----
//     A = <def>; mov B,A; ...uses of A...; <A redefined>
// The accumulator-style generator computes into RAX / RCX and then moves the value to where it is
// wanted. When every read of A between the copy and A's next definition can read B instead (B is not
// rewritten before, and the run reaches that definition without a label, branch or unknown op), the
// value is computed in B directly and the copy goes:
//     B = <def>; ...uses of B...
// <def> is any op that writes A without reading it through the same field (load, mov, lea, extension,
// setcc, imul r,r,imm, ...); `add A,imm` / `sub A,imm` become `lea B,[A+imm]` when their flags are dead.
// A renamed op is accepted only if o2_du() says that it reads B where it read A and writes what it wrote.
__host__ __device__ inline bool o2t_rename_use(const IrOp& q, const O2Du& dq, uint8_t A, uint8_t B, IrOp& out) {
    const bool idx = ir_has_idx(q);
    const bool f1 = (q.r1 == A), f2 = (q.r2 == A), fi = idx && ir_idx_reg(q) == A;
    const uint32_t want_use = (dq.use & ~O2_G(A)) | O2_G(B);
    // every non-empty subset of the fields that hold A (r2 first: the usual source field)
    for (uint32_t m = 1u; m < 8u; m++) {
        if (((m & 1u) && !f2) || ((m & 2u) && !f1) || ((m & 4u) && !fi)) continue;
        IrOp t = q;
        if (m & 1u) t.r2 = B;
        if (m & 2u) t.r1 = B;
        if (m & 4u) t.aux = ir_mk_idx(B, ir_idx_scale(q));
        const O2Du dt = o2_du(t);
        if (dt.use == want_use && dt.def == dq.def && dt.prop == dq.prop) { out = t; return true; }
    }
    return false;
}
__host__ __device__ inline uint32_t o2t_coalesce_chunk(IrOp* ops, const uint32_t* L, uint32_t n, uint32_t c_s, uint32_t c_e) {
    uint32_t nchg = 0u;
    for (uint32_t i = c_s; i < c_e; i++) {
        const IrOp o = ops[i];
        if (o.op != IR_MOV_RR64 || (o.flags & 0x31u) || o.r1 == o.r2) continue;
        const uint8_t B = o.r1, A = o.r2;
        if (A >= 16 || B >= 16 || A == RSP || A == RBP || B == RSP || B == RBP) continue;
        // the op in front, with no jump landing in between
        uint32_t j = i; bool okp = false;
        while (j > c_s) {
            j--;
            if (ops[j].op == IR_NOP || ops[j].op == IR_FRAME_KILL) { if (ops[j].flags & 1u) break; continue; }
            okp = true; break;
        }
        if (!okp) continue;
        const IrOp d = ops[j];
        if ((d.flags & 0x30u) || d.op == IR_CLABEL) continue;
        const O2Du dd = o2_du(d);
        if ((dd.def & 0xFFFFu) != O2_G(A) || (dd.def & O2_XMM_ALL) ||
            (dd.prop & (O2P_BAIL | O2P_STOP | O2P_BRANCH | O2P_CALL | O2P_STACK))) continue;
        // the definition, retargeted to B
        IrOp d2 = d; bool have = false, need_fl_dead = false;
        if ((d.op == IR_ADD_RI64 || d.op == IR_SUB_RI64) && d.r1 == A) {
            const int64_t v = (int64_t)d.imm, dv = (d.op == IR_ADD_RI64) ? v : -v;
            if (o2_fits32(dv) && dv != -2147483648LL) {
                d2 = IrOp{IR_LEA, B, A, d.flags, 0u, (uint64_t)dv}; have = true; need_fl_dead = true;
            }
        } else {
            for (int f = 0; f < 2 && !have; f++) {
                IrOp t = d;
                if (f == 0) { if (d.r1 != A) continue; t.r1 = B; } else { if (d.r2 != A) continue; t.r2 = B; }
                const O2Du dt = o2_du(t);
                if (dt.use == dd.use && dt.def == ((dd.def & ~O2_G(A)) | O2_G(B)) && dt.prop == dd.prop) { d2 = t; have = true; }
            }
        }
        if (!have) continue;
        // the run behind the copy, up to the next definition of A
        uint32_t ren[6]; IrOp rq[6]; int nr = 0;
        bool dead = false, b_gone = false, fl_def = false, fl_used = false;
        uint32_t k = i + 1u;
        for (; k < c_e && k < i + 14u; k++) {
            const IrOp q = ops[k];
            if ((q.flags & 1u) || q.op == IR_CLABEL) break;
            if (q.op == IR_NOP) continue;
            const O2Du dq = o2_du(q);
            if (dq.prop & O2P_BAIL) break;
            if (!fl_def) { if (dq.use & O2_FLAGS) fl_used = true; if (dq.def & O2_FLAGS) fl_def = true; }
            if (q.op == IR_RET) { dead = !(dq.use & O2_G(A)); fl_def = true; break; }
            if (dq.use & O2_G(A)) {
                if (b_gone || nr == 6 || (q.flags & 0x30u) || !o2t_rename_use(q, dq, A, B, rq[nr])) break;
                ren[nr++] = k;
            }
            if (dq.def & O2_G(A)) { dead = true; break; }
            if (dq.def & O2_G(B)) b_gone = true;
            if (dq.prop & (O2P_STOP | O2P_BRANCH)) break;
        }
        if (!dead) continue;
        if (need_fl_dead && !fl_def && !fl_used) {
            // the flags of the add / sub: follow the run until something rewrites them. Where the run
            // ends at a label or a jump, the liveness of EFLAGS there decides (no pass of this round
            // changes it at a block boundary, see the value pass's flags_dead).
            for (k++; k < c_e && k < i + 30u; k++) {
                const IrOp q = ops[k];
                if ((q.flags & 1u) || q.op == IR_CLABEL) { fl_def = !(L[k] & O2_FLAGS); break; }
                if (q.op == IR_NOP) continue;
                const O2Du dq = o2_du(q);
                if ((dq.prop & O2P_BAIL) || (dq.use & O2_FLAGS)) break;
                if ((dq.def & O2_FLAGS) || q.op == IR_RET) { fl_def = true; break; }
                if (q.op == IR_JMP) { const uint32_t t = (uint32_t)q.imm; fl_def = (t < n) && !(L[t] & O2_FLAGS); break; }
                if (dq.prop & (O2P_STOP | O2P_BRANCH)) break;
            }
            if (k == c_e && !fl_def) fl_def = (c_e >= n) || !(L[c_e] & O2_FLAGS);
        }
        if (need_fl_dead && (fl_used || !fl_def)) continue;
        ops[j] = d2;
        for (int r = 0; r < nr; r++) ops[ren[r]] = rq[r];
        ops[i].op = IR_NOP;
        nchg++;
    }
    return nchg;
}

// Tests of a value whose zero-ness the flags already say (block-local, inside the value pass):
//     <flags>; setcc R; ...; test R,R (or cmp R,0); ...; jcc / setcc / cmov on E or NE
//     add R,x (sub, and, or, xor, neg); ...; test R,R; ...; je / jne
// `setcc R` leaves 0 / 1 in all of R, an arithmetic op sets ZF by its result. While nothing has written
// EFLAGS since (O2Vals::sc_set keeps track; a shift by CL counts as a write), the test tells nothing
// new: it goes, and its readers take the condition the value stands for (inverted for E). Every reader
// of the test's flags must be found in the straight run after it, all of them on E / NE, and the flags
// must be dead where the run is left. A shift by CL in that run does not end it - the flags may come
// through - but a reader behind it would read flags that the shift may have replaced: no fusion then.
// The producer itself stays for dead code removal (R may have other readers).
// Also `movsxd A,B; ...; test A,A` -> `test B32,B32`: same ZF and SF, and CF = OF = 0 either way.
// `o` is op i, a TEST_RR or CMP_RI without segment prefix. Returns true when the op is to be deleted.
__host__ __device__ inline bool o2t_fuse(IrOp* ops, const uint32_t* L, uint32_t n, uint32_t c_e,
                                         const O2Vals& V, IrOp& o, uint32_t i, bool& changed) {
    const bool w64 = (o.op == IR_TEST_RR64 || o.op == IR_CMP_RI64);
    const bool is_test = (o.op == IR_TEST_RR64 || o.op == IR_TEST_RR32);
    // (the test may be on a copy: the value pass has not replaced its operands yet. A register whose
    //  constant is known is left to the value pass, which then knows the branch as well.)
    auto holds = [&](uint8_t x) -> bool {
        if (x >= 16u) return false;
        if ((V.sc_set >> x) & 1u) return true;
        const uint8_t a = w64 ? V.r64(x) : V.r32(x);
        return a < 16u && ((V.sc_set >> a) & 1u);
    };
    if (V.sc_set && (w64 || !V.sc_w64) && !V.is_const(o.r1) && holds(o.r1) &&
        (is_test ? (o.r2 == o.r1 || holds(o.r2)) : ((uint32_t)o.imm == 0u && (o.op == IR_CMP_RI32 || o.imm == 0ull)))) {
        uint32_t rd[4]; int nr = 0; bool ok = false, fail = false, mayw = false;
        uint32_t k = i + 1u;
        for (; k < c_e && k < i + 16u; k++) {
            const IrOp q = ops[k];
            if ((q.flags & 1u) || q.op == IR_CLABEL) { ok = !(L[k] & O2_FLAGS); break; }
            if (q.op == IR_NOP) continue;
            const O2Du dq = o2_du(q);
            if (dq.prop & O2P_BAIL) { fail = true; break; }
            if (dq.prop & O2P_MAYFLAGS) mayw = true;
            if (dq.use & O2_FLAGS) {
                const uint8_t cc = (q.op == IR_JCC || q.op == IR_SETCC) ? q.r1 :
                                   (q.op == IR_CMOV64) ? (uint8_t)q.imm : (uint8_t)0xFFu;
                if (mayw || (cc != CC_E && cc != CC_NE) || nr == 4 || (q.flags & 0x30u)) { fail = true; break; }
                if (q.op == IR_JCC) {
                    const uint32_t t = (uint32_t)q.imm;
                    if (t >= n || (L[t] & O2_FLAGS)) { fail = true; break; }
                }
                rd[nr++] = k;
                continue;
            }
            if (dq.def & O2_FLAGS) { ok = true; break; }
            if (dq.prop & O2P_STOP) {
                if (q.op == IR_JMP) { const uint32_t t = (uint32_t)q.imm; ok = (t < n) && !(L[t] & O2_FLAGS); }
                else ok = (q.op == IR_RET);
                break;
            }
        }
        if (!ok && !fail && k == c_e) ok = (c_e >= n) || !(L[c_e] & O2_FLAGS);
        if (ok && !fail) {
            for (int r = 0; r < nr; r++) {
                IrOp q = ops[rd[r]];
                const uint8_t cc = (q.op == IR_CMOV64) ? (uint8_t)q.imm : q.r1;
                const uint8_t nc = (cc == CC_NE) ? V.sc_cc : (uint8_t)(V.sc_cc ^ 1u);
                if (q.op == IR_CMOV64) q.imm = (uint64_t)nc; else q.r1 = nc;
                ops[rd[r]] = q;
            }
            return true;         // EFLAGS, and with them what the value stands for, stay as they are
        }
    }
    if (o.op == IR_TEST_RR64 && o.r1 == o.r2 && o.r1 == V.t_sxa && V.t_sxa != 0xFFu) {
        o = IrOp{IR_TEST_RR32, V.t_sxb, V.t_sxb, o.flags, 0u, 0ull};
        changed = true;
    }
    return false;
}

__host__ __device__ inline void o2_values_chunk(IrOp* ops, const uint32_t* L, uint32_t n,
                                                uint32_t c_s, uint32_t c_e, uint32_t passes = 0u) {
    O2Vals V; V.reset();
    for (uint32_t i = c_s; i < c_e; i++) {
        IrOp o = ops[i];
        if ((o.flags & 1u) || o.op == IR_CLABEL) V.reset();   // branch target (the mark survives on deleted ops)
        if (o.op == IR_NOP || o.op == IR_CLABEL) continue;
        if ((o.flags & 0x30u) != 0u) {   // segment-prefixed op: leave it alone, just apply its defs
            const O2Du du0 = o2_du(o);
            uint32_t dm0 = du0.def & 0xFFFFu;
            while (dm0) { int r = 0; while (!((dm0 >> r) & 1u)) r++; dm0 &= ~(1u << r); V.kill((uint8_t)r); }
            if (o2_fl_wr(du0)) V.fl_known = 0;
            V.sh_own = ((du0.use & O2_FLAGS) || (du0.prop & O2P_MAYFLAGS)) ? (uint16_t)0 : (uint16_t)(V.sh_own & ~du0.use);
            V.sc_set = 0;
            continue;
        }
        if (ir_has_idx(o)) {   // indexed operand (made by the narrowing pass): only apply its effects
            {
                // ... after reading base and index through exact copies
                const bool st = (o.op == IR_MOV_MR64 || o.op == IR_MOV_MR32 || o.op == IR_MOV_MR16 || o.op == IR_MOV_MR8 ||
                                 o.op == IR_MOVSD_MX || o.op == IR_MOVSS_MX);
                const uint8_t b0 = st ? o.r1 : o.r2, x0 = ir_idx_reg(o);
                uint8_t b1 = V.r64(b0), x1 = V.r64(x0);
                if (b1 == RSP || b1 == RBP) b1 = b0;
                if (x1 == RSP || x1 == RBP) x1 = x0;
                // (a base known as another register plus a constant: the constant joins the displacement)
                if ((passes & 131072u) && b1 == b0 && V.has_full(b0) && V.root[b0] != RSP && V.root[b0] != RBP) {
                    const int64_t nd = (int64_t)(int32_t)(int64_t)o.imm + (int64_t)V.off[b0];
                    if (o2_fits32(nd)) { b1 = V.root[b0]; o.imm = (uint64_t)nd; }
                }
                if (b1 != b0 || x1 != x0) {
                    if (st) o.r1 = b1; else o.r2 = b1;
                    o.aux = ir_mk_idx(x1, ir_idx_scale(o));
                    ops[i] = o;
                }
                // an index that is a constant joins the displacement (`v[i * 4 + 3]` in a loop that is written out)
                if ((passes & 131072u) && o.op < IR_K_FIRST && o.op != IR_LEA_IDX && o.op != IR_LEA32 && !(o.flags & 0x30u) && V.is_const(ir_idx_reg(o))) {
                    const int64_t c = (int64_t)V.cval[ir_idx_reg(o)];
                    const int64_t nd = (int64_t)(int32_t)(int64_t)o.imm + c * (int64_t)(1u << ir_idx_scale(o));
                    if (o2_fits32(c) && o2_fits32(nd)) { o.aux = 0u; o.imm = (uint64_t)nd; ops[i] = o; }
                }
            }
            const O2Du du0 = o2_du(o);
            uint32_t dm0 = du0.def & 0xFFFFu;
            while (dm0) { int r = 0; while (!((dm0 >> r) & 1u)) r++; dm0 &= ~(1u << r); V.kill((uint8_t)r); }
            if (du0.def == 0u) V.mem_clear();   // a store through a computed address
            V.sh_own = (uint16_t)(V.sh_own & ~du0.use);
            V.sc_set &= (uint16_t)~du0.def;
            continue;
        }
        const uint8_t fl = o.flags;
        // Flags are dead after this op if liveness says so AND no op further down this straight run
        // reads them before they are rewritten. The second test matters because earlier passes of the
        // same round (if-conversion) add flag readers after L was computed; L alone would be stale.
        bool flags_dead = !(((i + 1u < n) ? L[i + 1u] : O2_ALL) & O2_FLAGS);
        if (flags_dead) {
            for (uint32_t k = i + 1u; k < c_e && k < i + 24u; k++) {
                if (ops[k].op == IR_NOP) continue;
                const O2Du fd = o2_du(ops[k]);
                if (fd.use & O2_FLAGS) { flags_dead = false; break; }
                if ((fd.def & O2_FLAGS) || (fd.prop & (O2P_STOP | O2P_BRANCH | O2P_CALL))) break;
            }
        }
        bool changed = false;
        {   // tidy
            const uint32_t td = o2t_desc(o.op);
            if ((passes & (O2T_FUSE | 131072u)) && (td & (1u << 15)) && o2t_fuse(ops, L, n, c_e, V, o, i, changed)) {
                ops[i].op = IR_NOP; continue;
            }
            if ((passes & (O2T_FOLD | O2T_RANGE)) && (td & (1u << 13))) o2t_pre(ops, V, o, i, c_s, flags_dead, changed, passes);
        }

        // ---- rotates: `(v << k) | (v >> (w - k))` with the second shift directly in front of the OR ----
        // The shift becomes the rotate and the OR disappears; the other half is left for dead code removal.
        if ((passes & 2048u) && flags_dead && o.r1 < 16 && o.r2 < 16 && o.r1 != o.r2 &&
            (o.op == IR_OR_RR32 || o.op == IR_XOR_RR32 || o.op == IR_ADD_RR32 ||
             o.op == IR_OR_RR64 || o.op == IR_XOR_RR64 || o.op == IR_ADD_RR64)) {
            const uint8_t D = o.r1, E = o.r2;
            const uint16_t bd = (uint16_t)(1u << D), be = (uint16_t)(1u << E);
            const bool w64 = (o.op == IR_OR_RR64 || o.op == IR_XOR_RR64 || o.op == IR_ADD_RR64);
            const uint16_t rel = w64 ? V.sh_64 : V.sh_32;
            if ((rel & bd) && (rel & be) && (V.sh_own & bd) &&
                ((V.sh_slot & bd) != 0) == ((V.sh_slot & be) != 0) && V.sh_src[D] == V.sh_src[E] &&
                ((V.sh_right & bd) != 0) != ((V.sh_right & be) != 0) &&
                (uint32_t)V.sh_k[D] + (uint32_t)V.sh_k[E] == (w64 ? 64u : 32u)) {
                const uint8_t kl = (V.sh_right & bd) ? V.sh_k[E] : V.sh_k[D];
                const uint32_t si = V.sh_idx[D];
                ops[si] = IrOp{(uint8_t)(w64 ? IR_ROL64_I : IR_ROL32_I), D, kl, ops[si].flags, 0u, 0ull};
                ops[i].op = IR_NOP;
                V.kill(D);
                if (!w64) V.zx |= bd;
                V.fl_known = 0;
                continue;
            }
        }
        // a shift by a constant: note what is shifted, before the op's effects are applied
        bool sh_a32 = false, sh_a64 = false, sh_is_slot = false; int32_t sh_from = 0;
        if ((passes & 2048u) && (o.op == IR_SHL_I64 || o.op == IR_SHR_I64) && o.r1 < 16 && (o.r2 & 63u) != 0u) {
            const int nm = V.sh_name_shift(o.r1, sh_is_slot, sh_from);
            // low-32 relation: a left shift needs equal low halves, a right shift a zero-extended value
            sh_a32 = (nm >= 1) && (o.r2 & 63u) < 32u && (o.op == IR_SHL_I64 || V.is_zx(o.r1));
            sh_a64 = (nm == 2);
        }
        // a copy of a shifted value carries the relation along
        int cp_from = -1;
        // (`mov r32,r32` on the shifted register itself keeps the low-32 relation)
        if ((passes & 2048u) && (o.op == IR_MOV_RR64 || o.op == IR_MOV_RR32) && o.r1 < 16 && o.r2 < 16 &&
            (o.r1 != o.r2 || o.op == IR_MOV_RR32) && (((V.sh_32 | V.sh_64) >> o.r2) & 1u)) cp_from = (int)o.r2;
        const bool cp_self = (cp_from >= 0 && o.r1 == o.r2);
        const bool cp_own = cp_self && ((V.sh_own >> o.r1) & 1u);
        bool cp_32 = false, cp_64 = false, cp_right = false, cp_slot = false; uint8_t cp_k = 0; int32_t cp_src = 0; uint32_t cp_idx = 0;
        if (cp_from >= 0) {
            const uint16_t bs = (uint16_t)(1u << cp_from);
            cp_right = (V.sh_right & bs) != 0; cp_slot = (V.sh_slot & bs) != 0;
            cp_k = V.sh_k[cp_from]; cp_src = V.sh_src[cp_from]; cp_idx = V.sh_idx[cp_from];
            if (o.op == IR_MOV_RR64) { cp_32 = (V.sh_32 & bs) != 0; cp_64 = (V.sh_64 & bs) != 0; }
            else cp_32 = ((V.sh_32 & bs) != 0) || (((V.sh_64 & bs) != 0) && !cp_right && cp_k < 32u);
        }
        const uint8_t sh_op = o.op, sh_reg = o.r1, sh_cnt = (uint8_t)(o.r2 & 63u);

        // result of this op for its destination register
        int      res = 0;          // 0 unknown, 1 constant, 2 relation
        uint64_t res_c = 0;
        uint8_t  res_root = 0; int32_t res_off = 0; bool res_full = false;
        uint8_t  new_fl = 0xFFu;   // 0xFF: derive from du (unknown if flags are written)
        int32_t  rec_disp = 0; uint8_t rec_bytes = 0, rec_reg = 0xFFu;   // frame slot <-> register equality to record
        bool     res_zx = false;
        int32_t  res_cd = 0; uint32_t res_cs = 0u;   // for a relation to RBP: the object pointed into (see cov_d)

        for (int redo = 0; redo < 4; redo++) {
            bool again = false;
            switch (o.op) {
            // ---- memory operands: fold a known base ----
            case IR_MOV_RM64: case IR_MOV_RM32: case IR_MOVSXD_RM:
            case IR_MOVSX_RM8: case IR_MOVZX_RM8: case IR_MOVSX_RM16: case IR_MOVZX_RM16:
            case IR_MOVSD_XM: case IR_MOVSS_XM: case IR_LEA: {
                bool rebased = false;
                const uint8_t base0 = o.r2;
                if (V.has_full(o.r2)) {
                    const int64_t nd = (int64_t)(int32_t)(int64_t)o.imm + (int64_t)V.off[o.r2];
                    if (o2_fits32(nd)) { o.r2 = V.root[o.r2]; o.imm = (uint64_t)nd; changed = true; rebased = true; }
                }
                if (o.op != IR_LEA && o.op != IR_MOVSD_XM && o.op != IR_MOVSS_XM && o.r2 == RBP) {
                    const int32_t d = (int32_t)(int64_t)o.imm;
                    const uint8_t w = (o.op == IR_MOV_RM64) ? 8 : (o.op == IR_MOV_RM32 || o.op == IR_MOVSXD_RM) ? 4 :
                                      (o.op == IR_MOVSX_RM16 || o.op == IR_MOVZX_RM16) ? 2 : 1;
                    const int k = V.mem_find(d, w);
                    if (k >= 0) {
                        // the slot's value is already in a register: turn the load into a register op
                        const uint8_t rop = (o.op == IR_MOV_RM64) ? IR_MOV_RR64 : (o.op == IR_MOV_RM32) ? IR_MOV_RR32 :
                                            (o.op == IR_MOVSXD_RM) ? IR_MOVSXD_RR : (o.op == IR_MOVSX_RM16) ? IR_MOVSX_RR16 :
                                            (o.op == IR_MOVZX_RM16) ? IR_MOVZX_RR16 : (o.op == IR_MOVSX_RM8) ? IR_MOVSX_RR8 :
                                            IR_MOVZX_RR8;
                        o = IrOp{rop, o.r1, V.mreg[k], fl, 0u, 0ull}; changed = true; again = true;
                        break;
                    }
                    rec_disp = d; rec_bytes = w; rec_reg = o.r1;
                }
                if (o.op == IR_MOV_RM32 || o.op == IR_MOVZX_RM8 || o.op == IR_MOVZX_RM16) res_zx = true;
                if (o.op == IR_LEA) {
                    const int64_t disp = (int64_t)(int32_t)(int64_t)o.imm;
                    if (V.is_const(o.r2)) {
                        res = 1; res_c = V.cval[o.r2] + (uint64_t)disp;
                        if (res_c != 0 || flags_dead) { o = o2_mk_movi(o.r1, res_c, fl); changed = true; }
                    } else if (o.r2 != RSP && o.r2 != o.r1) {
                        res = 2; res_root = o.r2; res_off = (int32_t)disp; res_full = true;
                        // aux of `lea r,[rbp+d]` describes the frame object pointed into (o2_lea_cover);
                        // a rebased lea points into the object its old base register pointed into.
                        uint32_t naux = 0u;
                        if (o.r2 == RBP) {
                            if (rebased) { res_cd = V.cov_d[base0 & 15u]; res_cs = V.cov_sp[base0 & 15u]; }
                            else o2_lea_cover(o, res_cd, res_cs);
                            naux = o2_lea_aux((int32_t)disp, res_cd, res_cs);
                        }
                        if (o.aux != naux) { o.aux = naux; changed = true; }
                    }
                }
                break;
            }
            case IR_MOV_MR64: case IR_MOV_MR32: case IR_MOV_MR16: case IR_MOV_MR8:
            case IR_MOVSD_MX: case IR_MOVSS_MX: {
                if (V.has_full(o.r1)) {
                    const int64_t nd = (int64_t)(int32_t)(int64_t)o.imm + (int64_t)V.off[o.r1];
                    if (o2_fits32(nd)) { o.r1 = V.root[o.r1]; o.imm = (uint64_t)nd; changed = true; }
                }
                if (o.op == IR_MOV_MR64) { uint8_t s = V.r64(o.r2); if (s != o.r2) { o.r2 = s; changed = true; } }
                else if (o.op == IR_MOV_MR32 || o.op == IR_MOV_MR16 || o.op == IR_MOV_MR8) {
                    uint8_t s = V.r32(o.r2); if (s != o.r2) { o.r2 = s; changed = true; }
                }
                {
                    const bool is_x = (o.op == IR_MOVSD_MX || o.op == IR_MOVSS_MX);
                    const uint8_t w = (o.op == IR_MOV_MR64 || o.op == IR_MOVSD_MX) ? 8 :
                                      (o.op == IR_MOV_MR32 || o.op == IR_MOVSS_MX) ? 4 : (o.op == IR_MOV_MR16) ? 2 : 1;
                    if (o.r1 == RBP) {
                        V.mem_kill_range((int32_t)(int64_t)o.imm, w);
                        if (!is_x) { rec_disp = (int32_t)(int64_t)o.imm; rec_bytes = w; rec_reg = o.r2; }
                    } else if (o.r1 != RSP) {
                        V.mem_clear();   // a store through a pointer may hit any address-taken local
                    }
                }
                break;
            }
            // ---- moves ----
            case IR_MOV_RI64: res = 1; res_c = o.imm; break;
            case IR_MOV_RI32: res = 1; res_c = (uint64_t)(uint32_t)o.imm; break;
            case IR_MOV_RR64: {
                // `add S,c; mov D,S` with S dead afterwards: `lea D,[S+c]` - S keeps the value everything
                // before knew it by, and D is S plus a constant that the uses of D can absorb.
                if ((passes & 131072u) && flags_dead && o.r1 != o.r2 && o.r1 < 16 && o.r2 < 16 && o.r2 != RSP && o.r2 != RBP &&
                    o.r1 != RSP && o.r1 != RBP && !V.is_const(o.r2) && !V.has_full(o.r2) && !(fl & 1u)) {
                    uint32_t pv = i; bool okp = false;
                    for (; pv-- > c_s;) { if (ops[pv].op != IR_NOP) { okp = true; break; } if (ops[pv].flags & 1u) break; }
                    if (okp && (ops[pv].op == IR_ADD_RI64 || ops[pv].op == IR_SUB_RI64) && ops[pv].r1 == o.r2 && (ops[pv].flags & 0x30u) == 0u) {
                        const int64_t c = (ops[pv].op == IR_ADD_RI64) ? (int64_t)ops[pv].imm : -(int64_t)ops[pv].imm;
                        bool s_dead = false;
                        for (uint32_t k = i + 1u; k < c_e && k < i + 16u; k++) {
                            if (ops[k].flags & 1u) break;
                            if (ops[k].op == IR_NOP) continue;
                            const O2Du sd = o2_du(ops[k]);
                            if (sd.use & O2_G(o.r2)) break;
                            if (sd.def & O2_G(o.r2)) { s_dead = true; break; }
                            if (sd.prop & (O2P_STOP | O2P_BRANCH | O2P_BAIL)) break;
                        }
                        if (s_dead && c > -2147483647LL && c <= 2147483647LL) {
                            ops[pv].op = IR_NOP;
                            V.inplace_add(o.r2, -c);   // (S is back to the value it had in front of the add)
                            // (the add is gone and its flags with it: S no longer stands for them. S has
                            //  no reader left, but o2t_fuse also accepts a register whose root is S.)
                            V.sc_set = 0;
                            o = IrOp{IR_LEA, o.r1, o.r2, fl, 0u, (uint64_t)c}; changed = true; again = true;
                            break;
                        }
                    }
                }
                if (V.is_const(o.r2)) { res = 1; res_c = V.cval[o.r2]; if (res_c != 0 || flags_dead) { o = o2_mk_movi(o.r1, res_c, fl); changed = true; } break; }
                if (V.has_full(o.r2) && V.root[o.r2] != RSP) {
                    res = 2; res_root = V.root[o.r2]; res_off = V.off[o.r2]; res_full = true;
                    if (res_root == RBP) { res_cd = V.cov_d[o.r2]; res_cs = V.cov_sp[o.r2]; }
                    if (res_off == 0) { o.r2 = res_root; changed = true; }
                    else if (res_root != o.r1 && res_root != RSP) {
                        o = IrOp{IR_LEA, o.r1, res_root, fl, (res_root == RBP) ? o2_lea_aux(res_off, res_cd, res_cs) : 0u,
                                 (uint64_t)(int64_t)res_off};
                        changed = true;
                    } else if ((passes & 131072u) && res_root == o.r1 && o.r1 != RSP && o.r1 != RBP) {
                        // `mov D,S` with S known as D + k: D += k in place (handled as such below)
                        o = IrOp{IR_LEA, o.r1, o.r1, fl, 0u, (uint64_t)(int64_t)res_off};
                        changed = true; res = 0;
                    }
                } else if (o.r2 != RSP) { res = 2; res_root = o.r2; res_off = 0; res_full = true; }
                if (res == 2 && res_off == 0 && V.is_zx(res_root)) res_zx = true;
                break;
            }
            case IR_MOV_RR32: {
                if (V.is_const(o.r2)) { res = 1; res_c = (uint64_t)(uint32_t)V.cval[o.r2]; if (res_c != 0 || flags_dead) { o = o2_mk_movi(o.r1, res_c, fl); changed = true; } break; }
                if (V.is_zx(o.r2)) {
                    // source already zero-extended: a 32-bit move is an exact 64-bit copy
                    if (o.r1 == o.r2) { o.op = IR_NOP; changed = true; break; }
                    o.op = IR_MOV_RR64; changed = true; again = true; break;
                }
                uint8_t s = V.r32(o.r2); if (s != o.r2) { o.r2 = s; changed = true; }
                if (o.r2 != RSP) { res = 2; res_root = o.r2; res_off = 0; res_full = false; }
                res_zx = true;
                break;
            }
            case IR_MOVSXD_RR: {
                if (V.is_const(o.r2)) {
                    res = 1; res_c = (uint64_t)(int64_t)(int32_t)V.cval[o.r2];
                    if (res_c != 0 || flags_dead) { o = o2_mk_movi(o.r1, res_c, fl); changed = true; } break;
                }
                uint8_t s = V.r32(o.r2); if (s != o.r2) { o.r2 = s; changed = true; }
                if (o.r2 != RSP) { res = 2; res_root = o.r2; res_off = 0; res_full = false; }
                break;
            }
            case IR_MOVZX_RR8: case IR_MOVZX_RR16: case IR_MOVSX_RR8: case IR_MOVSX_RR16: {
                if (V.is_const(o.r2)) {
                    const uint64_t c = V.cval[o.r2];
                    res = 1;
                    res_c = (o.op == IR_MOVZX_RR8) ? (c & 0xFFull) : (o.op == IR_MOVZX_RR16) ? (c & 0xFFFFull) :
                            (o.op == IR_MOVSX_RR8) ? (uint64_t)(int64_t)(int8_t)c : (uint64_t)(int64_t)(int16_t)c;
                    if (res_c != 0 || flags_dead) { o = o2_mk_movi(o.r1, res_c, fl); changed = true; } break;
                }
                uint8_t s = V.r32(o.r2); if (s != o.r2) { o.r2 = s; changed = true; }
                if (o.op == IR_MOVZX_RR8 || o.op == IR_MOVZX_RR16) res_zx = true;
                break;
            }
            // ---- 64-bit ALU with immediate ----
            case IR_ADD_RI64: case IR_SUB_RI64: {
                const int64_t c = (o.op == IR_ADD_RI64) ? (int64_t)o.imm : -(int64_t)o.imm;
                if (V.is_const(o.r1)) {
                    res = 1; res_c = V.cval[o.r1] + (uint64_t)c;
                    if (flags_dead) { if (res_c != 0 || flags_dead) { o = o2_mk_movi(o.r1, res_c, fl); changed = true; } }
                } else if (V.has_full(o.r1)) {
                    const int64_t so = (int64_t)V.off[o.r1] + c;
                    if (o2_fits32(so) && so != -2147483648LL) {
                        res = 2; res_root = V.root[o.r1]; res_off = (int32_t)so; res_full = true;
                        if (res_root == RBP) { res_cd = V.cov_d[o.r1]; res_cs = V.cov_sp[o.r1]; }
                        if (flags_dead && res_root != RSP) {
                            o = IrOp{IR_LEA, o.r1, res_root, fl, (res_root == RBP) ? o2_lea_aux((int32_t)so, res_cd, res_cs) : 0u,
                                     (uint64_t)so};
                            changed = true;
                        }
                    }
                }
                break;
            }
            case IR_AND_RI64: case IR_OR_RI64: case IR_XOR_RI64: {
                if ((passes & 131072u) && flags_dead && !V.is_const(o.r1) &&
                    ((o.op == IR_AND_RI64) ? ((int64_t)o.imm == -1) : (o.imm == 0ull))) { o.op = IR_NOP; changed = true; break; }
                if (o.op == IR_AND_RI64 && o.imm <= 0xFFFFFFFFull) res_zx = true;
                if (V.is_const(o.r1)) {
                    const uint64_t a = V.cval[o.r1], b = o.imm;
                    res = 1; res_c = (o.op == IR_AND_RI64) ? (a & b) : (o.op == IR_OR_RI64) ? (a | b) : (a ^ b);
                    if (flags_dead) { if (res_c != 0 || flags_dead) { o = o2_mk_movi(o.r1, res_c, fl); changed = true; } }
                }
                break;
            }
            case IR_ADD_RI32: case IR_SUB_RI32: case IR_AND_RI32: case IR_OR_RI32: case IR_XOR_RI32: {
                res_zx = true;
                if (flags_dead && V.is_zx(o.r1) && !V.is_const(o.r1) &&
                    ((o.op == IR_AND_RI32) ? ((uint32_t)o.imm == 0xFFFFFFFFu) : ((uint32_t)o.imm == 0u))) {
                    o.op = IR_NOP; changed = true; break;   // identity on an already zero-extended value
                }
                if (V.is_const(o.r1)) {
                    const uint32_t a = (uint32_t)V.cval[o.r1], b = (uint32_t)o.imm;
                    const uint32_t r = (o.op == IR_ADD_RI32) ? (a + b) : (o.op == IR_SUB_RI32) ? (a - b) :
                                       (o.op == IR_AND_RI32) ? (a & b) : (o.op == IR_OR_RI32) ? (a | b) : (a ^ b);
                    res = 1; res_c = (uint64_t)r;
                    if (flags_dead) { if (res_c != 0 || flags_dead) { o = o2_mk_movi(o.r1, res_c, fl); changed = true; } }
                }
                break;
            }
            case IR_IMUL_RRI64: {
                if (V.is_const(o.r2)) {
                    res = 1; res_c = V.cval[o.r2] * (uint64_t)(int64_t)o.imm;
                    if (flags_dead) { if (res_c != 0 || flags_dead) { o = o2_mk_movi(o.r1, res_c, fl); changed = true; } }
                } else {
                    uint8_t s = V.r64(o.r2); if (s != o.r2) { o.r2 = s; changed = true; }
                    // a multiplication by 2^k in place is a shift (their EFLAGS differ)
                    const uint64_t m = o.imm;
                    if ((passes & 131072u) && flags_dead && o.r1 == o.r2 && m >= 2ull && m <= 0x40000000ull && (m & (m - 1ull)) == 0ull) {
                        uint8_t k = 0; while (!((m >> k) & 1ull)) k++;
                        o = IrOp{IR_SHL_I64, o.r1, k, fl, 0u, 0ull}; changed = true;
                    }
                }
                break;
            }
            case IR_SHL_I64: case IR_SHR_I64: case IR_SAR_I64: {
                // a logical right shift of a zero-extended value stays zero-extended
                if (o.op == IR_SHR_I64 && V.is_zx(o.r1)) res_zx = true;
                if (V.is_const(o.r1)) {
                    const uint64_t a = V.cval[o.r1]; const uint32_t k = (uint32_t)o.r2 & 63u;
                    res = 1; res_c = (o.op == IR_SHL_I64) ? (a << k) : (o.op == IR_SHR_I64) ? (a >> k) :
                                     (uint64_t)((int64_t)a >> k);
                    if (flags_dead) { if (res_c != 0 || flags_dead) { o = o2_mk_movi(o.r1, res_c, fl); changed = true; } }
                }
                break;
            }
            // ---- 64-bit ALU reg,reg ----
            case IR_ADD_RR64: {
                const bool cd = V.is_const(o.r1), cs = V.is_const(o.r2);
                if (cs && o2_fits32((int64_t)V.cval[o.r2])) {
                    o = IrOp{IR_ADD_RI64, o.r1, 0, fl, 0u, V.cval[o.r2]}; changed = true; again = true;
                } else if (cd && !cs && flags_dead && o.r2 != RSP && o2_fits32((int64_t)V.cval[o.r1])) {
                    // constant + register: an address computation
                    uint8_t b = o.r2; int64_t so = (int64_t)V.cval[o.r1];
                    if (V.has_full(b) && o2_fits32(so + (int64_t)V.off[b])) {
                        so += (int64_t)V.off[b];
                        if (V.root[b] == RBP) { res_cd = V.cov_d[b]; res_cs = V.cov_sp[b]; }
                        b = V.root[b];
                    }
                    if (b != RSP && b != o.r1 && so != -2147483648LL) {
                        res = 2; res_root = b; res_off = (int32_t)so; res_full = true;
                        o = IrOp{IR_LEA, o.r1, b, fl, (b == RBP) ? o2_lea_aux((int32_t)so, res_cd, res_cs) : 0u, (uint64_t)so};
                        changed = true;
                    } else { res_cd = 0; res_cs = 0u; }
                } else { uint8_t s = V.r64(o.r2); if (s != o.r2) { o.r2 = s; changed = true; } }
                break;
            }
            case IR_SUB_RR64: case IR_AND_RR64: case IR_OR_RR64: case IR_XOR_RR64: case IR_CMP_RR64: {
                if (o.r1 == o.r2 && (o.op == IR_SUB_RR64 || o.op == IR_XOR_RR64)) { res = 1; res_c = 0; break; }
                if (o.op == IR_CMP_RR64) { uint8_t a = V.r64(o.r1); if (a != o.r1 && !V.is_const(o.r1)) { o.r1 = a; changed = true; } }
                if (V.is_const(o.r2) && o2_fits32((int64_t)V.cval[o.r2])) {
                    const uint8_t nop = (o.op == IR_SUB_RR64) ? IR_SUB_RI64 : (o.op == IR_AND_RR64) ? IR_AND_RI64 :
                                        (o.op == IR_OR_RR64) ? IR_OR_RI64 : (o.op == IR_XOR_RR64) ? IR_XOR_RI64 : IR_CMP_RI64;
                    o = IrOp{nop, o.r1, 0, fl, 0u, V.cval[o.r2]}; changed = true; again = true;
                } else { uint8_t s = V.r64(o.r2); if (s != o.r2) { o.r2 = s; changed = true; } }
                break;
            }
            case IR_IMUL_RR64: {
                if (V.is_const(o.r2) && o2_fits32((int64_t)V.cval[o.r2])) {
                    o = IrOp{IR_IMUL_RRI64, o.r1, o.r1, fl, 0u, V.cval[o.r2]}; changed = true; again = true;
                } else if ((passes & 131072u) && V.is_const(o.r1) && o2_fits32((int64_t)V.cval[o.r1]) && o.r2 != RSP) {
                    o = IrOp{IR_IMUL_RRI64, o.r1, V.r64(o.r2), fl, 0u, V.cval[o.r1]}; changed = true; again = true;   // c * x
                } else { uint8_t s = V.r64(o.r2); if (s != o.r2) { o.r2 = s; changed = true; } }
                break;
            }
            case IR_TEST_RR64: case IR_TEST_RR32: {
                const bool w = (o.op == IR_TEST_RR64);
                if (V.is_const(o.r1) && V.is_const(o.r2)) { new_fl = o2_flags_and(V.cval[o.r1], V.cval[o.r2], w); break; }
                uint8_t a = w ? V.r64(o.r1) : V.r32(o.r1), b = w ? V.r64(o.r2) : V.r32(o.r2);
                if (a != o.r1 || b != o.r2) { o.r1 = a; o.r2 = b; changed = true; }
                break;
            }
            // ---- 32-bit ALU reg,reg ----
            case IR_ADD_RR32: case IR_SUB_RR32: case IR_AND_RR32: case IR_OR_RR32: case IR_XOR_RR32: case IR_CMP_RR32: {
                if (o.r1 == o.r2 && (o.op == IR_SUB_RR32 || o.op == IR_XOR_RR32)) { res = 1; res_c = 0; break; }
                if (o.op == IR_CMP_RR32) { uint8_t a = V.r32(o.r1); if (a != o.r1 && !V.is_const(o.r1)) { o.r1 = a; changed = true; } }
                if (V.is_const(o.r2)) {
                    const uint8_t nop = (o.op == IR_ADD_RR32) ? IR_ADD_RI32 : (o.op == IR_SUB_RR32) ? IR_SUB_RI32 :
                                        (o.op == IR_AND_RR32) ? IR_AND_RI32 : (o.op == IR_OR_RR32) ? IR_OR_RI32 :
                                        (o.op == IR_XOR_RR32) ? IR_XOR_RI32 : IR_CMP_RI32;
                    o = IrOp{nop, o.r1, 0, fl, 0u, (uint64_t)(int64_t)(int32_t)V.cval[o.r2]}; changed = true; again = true;
                } else { uint8_t s = V.r32(o.r2); if (s != o.r2) { o.r2 = s; changed = true; } }
                if (o.op != IR_CMP_RR32 && o.op != IR_CMP_RI32) res_zx = true;
                break;
            }
            case IR_IMUL_RR32: { uint8_t s = V.r32(o.r2); if (s != o.r2) { o.r2 = s; changed = true; } res_zx = true; break; }
            case IR_NEG32: case IR_NOT32: case IR_NEG64: case IR_NOT64: {
                const bool w64 = (o.op == IR_NEG64 || o.op == IR_NOT64), neg = (o.op == IR_NEG32 || o.op == IR_NEG64);
                if (!w64) res_zx = true;
                // (NOT leaves EFLAGS alone; a NEG whose flags are read stays)
                if ((passes & 131072u) && V.is_const(o.r1) && (!neg || flags_dead)) {
                    uint64_t c = neg ? (0ull - V.cval[o.r1]) : ~V.cval[o.r1];
                    if (!w64) c = (uint64_t)(uint32_t)c;
                    res = 1; res_c = c;
                    if (res_c != 0 || flags_dead) { o = o2_mk_movi(o.r1, res_c, fl); changed = true; }
                }
                break;
            }
            case IR_SHL_CL64: case IR_SHR_CL64: case IR_SAR_CL64: {
                // a known count: nothing at all for 0 (which leaves EFLAGS alone too), else the immediate form
                if ((passes & 131072u) && V.is_const(RCX) && o.r1 != RCX) {
                    const uint8_t k = (uint8_t)(V.cval[RCX] & 63u);
                    if (k == 0u) { o.op = IR_NOP; changed = true; break; }
                    o = IrOp{(uint8_t)((o.op == IR_SHL_CL64) ? IR_SHL_I64 : (o.op == IR_SHR_CL64) ? IR_SHR_I64 : IR_SAR_I64), o.r1, k, fl, 0u, 0ull};
                    changed = true; again = true;
                }
                break;
            }
            case IR_SHL_CL32: case IR_SHR_CL32: case IR_SAR_CL32:
                // (`(1u << k) + 1` with a k the parser did not see as a constant)
                if ((passes & 131072u) && flags_dead && o.r1 != RCX && V.is_const(RCX) && V.is_const(o.r1)) {
                    const uint32_t a = (uint32_t)V.cval[o.r1], k = (uint32_t)V.cval[RCX] & 31u;
                    res = 1; res_c = (uint64_t)((o.op == IR_SHL_CL32) ? (a << k) : (o.op == IR_SHR_CL32) ? (a >> k) : (uint32_t)((int32_t)a >> k));
                    o = o2_mk_movi(o.r1, res_c, fl); changed = true;
                    break;
                }
                res_zx = true; break;
            case IR_BSWAP32: case IR_POPCNT32:
                res_zx = true; break;
            case IR_CALL_SYM: case IR_REP_MOVSB: case IR_REP_STOSB: case IR_X87:
                V.mem_clear(); break;
            case IR_INLINE_ASM: case IR_RAW_BYTES: case IR_ASM_BARRIER: if (!(o.r2 & IR_ASM_REGS)) V.mem_clear(); break;
            // loop vectoriser: a vector store through a pointer may hit any address-taken local.
            // (Deliberately one test and nothing else: see docs/vectorize.md, "A fragile spot".)
            case IR_VEX: if (o.aux & VX_STORE) V.mem_clear(); else if (vec_zx32(o.aux)) res_zx = true; break;
            // ---- compares against an immediate: constant flags ----
            case IR_CMP_RI64:
                if (V.is_const(o.r1)) new_fl = o2_flags_sub(V.cval[o.r1], o.imm, true);
                break;
            case IR_CMP_RI32:
                if (V.is_const(o.r1)) new_fl = o2_flags_sub(V.cval[o.r1], o.imm, false);
                break;
            case IR_JCC: {
                const int t = o2_eval_cc(V.fl_known, o.r1);
                if (t == 1) { o.op = IR_JMP; o.r1 = 0; changed = true; }
                else if (t == 0) { o.op = IR_NOP; changed = true; }
                break;
            }
            case IR_SETCC: {
                const int t = o2_eval_cc(V.fl_known, o.r1);
                if (t >= 0) { res = 1; res_c = (uint64_t)t; if (res_c != 0 || flags_dead) { o = o2_mk_movi(o.r2, res_c, fl); changed = true; } }
                res_zx = true;
                break;
            }
            // ---- other plain register reads ----
            case IR_PUSH: case IR_CALL_R64: {
                uint8_t s = V.r64(o.r1); if (s != o.r1) { o.r1 = s; changed = true; }
                if (o.op == IR_CALL_R64) V.mem_clear();
                break;
            }
            case IR_MOVQ_XR: case IR_CVTSI2SD64: case IR_CVTSI2SS64: {
                uint8_t s = V.r64(o.r2); if (s != o.r2) { o.r2 = s; changed = true; } break;
            }
            case IR_MOVD_XR: { uint8_t s = V.r32(o.r2); if (s != o.r2) { o.r2 = s; changed = true; } break; }
            default: break;
            }
            if (!again) break;
        }

        if (o.op == IR_MOV_RR64 && o.r1 == o.r2) { o.op = IR_NOP; changed = true; }
        if (changed) ops[i] = o;
        if (o.op == IR_NOP) continue;

        const O2Du du = o2_du(o);
        const uint32_t t_cls = (passes & O2T_RANGE) ? o2t_range(V, o) : 0u;   // tidy: from the state before the op
        uint32_t dm = du.def & 0xFFFFu;
        // `add r,c` / `sub r,c` / `lea r,[r+c]`: what is known relative to r stays known (`*p++`)
        if ((passes & 131072u) && o.r1 < 16 && o.r1 != RSP && o.r1 != RBP && (o.flags & 0x30u) == 0u &&
            (o.op == IR_ADD_RI64 || o.op == IR_SUB_RI64 || (o.op == IR_LEA && o.r2 == o.r1))) {
            const int64_t c = (o.op == IR_SUB_RI64) ? -(int64_t)o.imm : (o.op == IR_ADD_RI64) ? (int64_t)o.imm : (int64_t)(int32_t)(int64_t)o.imm;
            if (c > -2147483647LL && c <= 2147483647LL) { V.inplace_add(o.r1, c); dm &= ~O2_G(o.r1); }
        }
        while (dm) {
            int r = 0; while (!((dm >> r) & 1u)) r++;
            dm &= ~(1u << r);
            V.kill((uint8_t)r);
        }
        if (new_fl != 0xFFu) V.fl_known = new_fl;
        else if (o2_fl_wr(du)) V.fl_known = 0;
        V.sh_own = ((du.use & O2_FLAGS) || (du.prop & O2P_MAYFLAGS)) ? (uint16_t)0 : (uint16_t)(V.sh_own & ~du.use);
        if (V.sc_set) {
            const bool keep = (o.op == IR_MOV_RR64 || (o.op == IR_MOV_RR32 && !V.sc_w64)) && o.r1 < 16u && o.r2 < 16u && ((V.sc_set >> o.r2) & 1u);
            if (o2_fl_wr(du)) V.sc_set = 0;   // (the flags the value stood for are gone, or may be)
            else { V.sc_set &= (uint16_t)~du.def; if (keep) V.sc_set |= (uint16_t)(1u << o.r1); }
        }
        if (o.op == IR_SETCC && o.r2 < 16u) { if (passes & O2T_FUSE) { V.sc_set = (uint16_t)(1u << o.r2); V.sc_cc = o.r1; V.sc_w64 = false; } }
        else if ((passes & 131072u) && o.r1 < 16u && o.r1 != RSP) {
            // ZF of these says whether the (zero-extended / 64-bit) result is zero
            int zw = 0;
            switch (o.op) {
                case IR_ADD_RI32: case IR_SUB_RI32: case IR_AND_RI32: case IR_OR_RI32: case IR_XOR_RI32:
                case IR_ADD_RR32: case IR_SUB_RR32: case IR_AND_RR32: case IR_OR_RR32: case IR_XOR_RR32: case IR_NEG32:
                    zw = 1; break;
                case IR_ADD_RI64: case IR_SUB_RI64: case IR_AND_RI64: case IR_OR_RI64: case IR_XOR_RI64:
                case IR_ADD_RR64: case IR_SUB_RR64: case IR_AND_RR64: case IR_OR_RR64: case IR_XOR_RR64: case IR_NEG64:
                case IR_P32_DEC:
                    zw = 2; break;
                default: break;
            }
            if (zw) { V.sc_set = (uint16_t)(1u << o.r1); V.sc_cc = CC_NE; V.sc_w64 = (zw == 2); }
        }

        // the destination register of every op that produced a result
        const uint8_t dst = (o.op == IR_SETCC) ? o.r2 : o.r1;
        if (res == 1 && (du.def & O2_G(dst)) && dst < 16) {
            V.cst |= (uint16_t)(1u << dst); V.cval[dst] = res_c;
        } else if (res == 2 && (du.def & O2_G(dst)) && dst < 16 && res_root != dst && res_root < 16) {
            if (res_full || res_off == 0) V.link(dst, res_root, res_off, res_full);
            if (res_root == RBP) { V.cov_d[dst] = res_cd; V.cov_sp[dst] = res_cs; }
        }
        if (res_zx && dst < 16 && (du.def & O2_G(dst))) V.zx |= (uint16_t)(1u << dst);
        if (t_cls && (du.def & O2_G(dst))) o2t_apply(V, dst, t_cls);   // tidy
        if (passes & O2T_FUSE) {   // tidy: state for o2t_fuse (the kills above dropped what this op overwrote)
            // (also at a conditional jump: the op after one may become a jump target in the threading
            //  pass, which trusts the liveness computed before this pass)
            if (du.prop & (O2P_CALL | O2P_STOP | O2P_BAIL | O2P_BRANCH)) V.t_sxa = 0xFFu;
            if (o.op == IR_MOVSXD_RR && o.r1 < 16 && o.r2 < 16 && o.r2 != RSP) { V.t_sxa = o.r1; V.t_sxb = o.r2; }
        }
        if (rec_bytes && rec_reg < 16) V.mem_add(rec_disp, rec_bytes, rec_reg);

        // shift relations (set after the kills above; only when the op was left as it was)
        if ((sh_a32 || sh_a64) && o.op == sh_op && o.r1 == sh_reg && (sh_is_slot || sh_from != (int32_t)sh_reg)) {
            V.sh_set(sh_reg, sh_op == IR_SHR_I64, sh_is_slot, sh_a32, sh_a64, sh_from, sh_cnt, i);
            V.sh_own |= (uint16_t)(1u << sh_reg);
        } else if (cp_from >= 0 && (cp_32 || cp_64) && (o.op == IR_MOV_RR64 || o.op == IR_MOV_RR32) &&
                   o.r1 == sh_reg && (cp_slot || cp_src != (int32_t)sh_reg)) {
            // (the copy may have been redirected to the root of its source: the value copied is the same)
            V.sh_set(sh_reg, cp_right, cp_slot, cp_32, cp_64 && o.op == IR_MOV_RR64, cp_src, cp_k, cp_idx);
            if (cp_self && o.r2 == sh_reg && cp_own) V.sh_own |= (uint16_t)(1u << sh_reg);
        }
    }
}

// ---- pass 4: dead instruction elimination (one chunk, backward) ----
__host__ __device__ inline uint32_t o2_dce_chunk(IrOp* ops, const uint32_t* L, uint32_t n,
                                                 uint32_t c_s, uint32_t c_e) {
    uint32_t removed = 0u;
    uint32_t live_next = (c_e < n) ? L[c_e] : O2_ALL;   // live-in of op c_e (converged, an over-approximation)
    for (uint32_t i = c_e; i-- > c_s;) {
        const IrOp o = ops[i];
        if (o.op == IR_NOP) continue;   // live_next passes through
        const O2Du du = o2_du(o);
        uint32_t out = 0u;
        if (!(du.prop & O2P_STOP)) out |= live_next;
        if (du.prop & O2P_BRANCH) {
            uint32_t t = (uint32_t)o.imm;
            out |= (t < n) ? L[t] : O2_ALL;
        }
        if (((du.prop & O2P_PURE) || ((o.flags & IR_FL_INV) && ir_is_mem_op(o.op))) && du.def != 0u && (du.def & out) == 0u && (o.flags & 0x30u) == 0u &&
            !((du.prop & O2P_MAYFLAGS) && (out & O2_FLAGS))) {
            ops[i].op = IR_NOP;
            removed++;
            continue;                  // live_next unchanged: the op is gone
        }
        live_next = du.use | (out & ~du.def);
    }
    return removed;
}


// ---- upper-half demand ----
// The GPRs whose upper 32 bits `o` reads, given the registers whose upper half is still wanted
// after it (`up_out`) and whether its EFLAGS result is read (`flags_live`).
// A 64-bit add/sub/logic/multiply/left-shift whose own upper half and flags are unwanted needs only
// the low halves of its inputs.
__host__ __device__ inline uint32_t o2_upper_use(const IrOp& o, uint32_t up_out, bool flags_live) {
    const uint32_t g1 = O2_G(o.r1), g2 = O2_G(o.r2);
    const bool low_only = !(up_out & g1) && !flags_live;
    switch (o.op) {
        case IR_NOP: case IR_CLABEL:
        case IR_MOV_RR32: case IR_MOVSXD_RR:
        case IR_MOVSX_RR8: case IR_MOVZX_RR8: case IR_MOVSX_RR16: case IR_MOVZX_RR16:
        case IR_ADD_RR32: case IR_SUB_RR32: case IR_AND_RR32: case IR_OR_RR32: case IR_XOR_RR32:
        case IR_CMP_RR32: case IR_TEST_RR32: case IR_IMUL_RR32:
        case IR_ADD_RI32: case IR_OR_RI32: case IR_AND_RI32: case IR_SUB_RI32: case IR_XOR_RI32: case IR_CMP_RI32:
        case IR_NEG32: case IR_NOT32: case IR_SHL_CL32: case IR_SHR_CL32: case IR_SAR_CL32:
        case IR_BSWAP32: case IR_MOVD_XR: case IR_CDQ: case IR_IDIV32: case IR_DIV32: case IR_ROL32_I:
        case IR_MOV_RI64: case IR_MOV_RI32: case IR_SETCC:
            return 0u;
        case IR_MOV_MR32: case IR_MOV_MR16: case IR_MOV_MR8:
            return g1 | (ir_has_idx(o) ? O2_G(ir_idx_reg(o)) : 0u);   // the address is 64-bit, the stored value is not
        case IR_MOV_RR64: return (up_out & g1) ? g2 : 0u;
        case IR_CMOV64:   return (up_out & g1) ? (g1 | g2) : 0u;
        case IR_LEA:      return (up_out & g1) ? g2 : 0u;
        case IR_ADD_RR64: case IR_SUB_RR64: case IR_AND_RR64: case IR_OR_RR64: case IR_XOR_RR64: case IR_IMUL_RR64:
            return low_only ? 0u : (g1 | g2);
        case IR_ADD_RI64: case IR_OR_RI64: case IR_AND_RI64: case IR_SUB_RI64: case IR_XOR_RI64:
        case IR_NEG64: case IR_NOT64:
            return low_only ? 0u : g1;
        case IR_IMUL_RRI64: return low_only ? 0u : g2;
        case IR_SHL_I64:    return low_only ? 0u : g1;
        case IR_RET:      return o2_du(o).use & 0xFFFFu & ~(o.r1 ? O2_G(RAX) : 0u);      // (r1: the function returns 32 bits or less)
        default: return o2_du(o).use & 0xFFFFu;
    }
}

// Reads only the low 32 bits of its register inputs and zero-extends its result.
// The registers whose upper half `o` may read, whatever comes after it. The save and restore of the
// callee-saved registers (prologue, IR_LEAVE, and their mention at a RET) do not count: nothing in
// this function depends on what they move. What a RET hands back does count.
#define O2_NUP_REGS (0xFFFFu & ~(O2_G(RSP) | O2_G(RBP)))
__host__ __device__ __forceinline__ uint32_t o2_upper_any(const IrOp& o) {
    if (o.op == IR_NOP || o.op == IR_LEAVE || o.op == IR_PROLOGUE_SUB_RSP) return 0u;
    if (o.op == IR_RET) return o2_du(o).use & 0xFFFFu & ~(O2_CALLEE_SAVED | (o.r1 ? O2_G(RAX) : 0u));
    return o2_upper_use(o, 0xFFFFu, true);
}

__host__ __device__ __forceinline__ bool o2_is_op32(uint8_t op) {
    switch (op) {
        case IR_ADD_RR32: case IR_SUB_RR32: case IR_AND_RR32: case IR_OR_RR32: case IR_XOR_RR32: case IR_IMUL_RR32:
        case IR_ADD_RI32: case IR_OR_RI32: case IR_AND_RI32: case IR_SUB_RI32: case IR_XOR_RI32:
        case IR_NEG32: case IR_NOT32: case IR_SHL_CL32: case IR_SHR_CL32: case IR_SAR_CL32:
        case IR_MOV_RR32:
            return true;
        default: return false;
    }
}
// An op of the form `T = f(T [, other registers])` that the in-place update may rename T in.
// Returns 0 = no, 1 = yes (64-bit), 2 = yes (32-bit op), 3 = yes (64-bit op that has a 32-bit twin
// computing the same low half, see o2_twin32).
__host__ __device__ __forceinline__ uint8_t o2_twin32(uint8_t op) {
    switch (op) {
        case IR_ADD_RR64: return IR_ADD_RR32; case IR_SUB_RR64: return IR_SUB_RR32;
        case IR_AND_RR64: return IR_AND_RR32; case IR_OR_RR64:  return IR_OR_RR32;
        case IR_XOR_RR64: return IR_XOR_RR32; case IR_IMUL_RR64: return IR_IMUL_RR32;
        case IR_ADD_RI64: return IR_ADD_RI32; case IR_SUB_RI64: return IR_SUB_RI32;
        case IR_AND_RI64: return IR_AND_RI32; case IR_OR_RI64:  return IR_OR_RI32;
        case IR_XOR_RI64: return IR_XOR_RI32; case IR_NEG64:    return IR_NEG32;
        case IR_NOT64:    return IR_NOT32;
        default: return op;
    }
}
__host__ __device__ inline int o2_chain_op(const IrOp& o, uint8_t T, uint8_t P) {
    if ((o.flags & 0x30u) != 0u || o.r1 != T) return 0;
    switch (o.op) {
        case IR_ADD_RR64: case IR_SUB_RR64: case IR_AND_RR64: case IR_OR_RR64: case IR_XOR_RR64: case IR_IMUL_RR64:
            return (o.r2 != T && o.r2 != P && o.r2 != RSP) ? 3 : 0;
        case IR_ADD_RI64: case IR_OR_RI64: case IR_AND_RI64: case IR_SUB_RI64: case IR_XOR_RI64:
        case IR_NEG64: case IR_NOT64:
            return 3;
        case IR_ADD_RR32: case IR_SUB_RR32: case IR_AND_RR32: case IR_OR_RR32: case IR_XOR_RR32: case IR_IMUL_RR32:
            return (o.r2 != T && o.r2 != P && o.r2 != RSP) ? 2 : 0;
        case IR_SHL_I64: case IR_SHR_I64: case IR_SAR_I64: case IR_P32_DEC:
            return 1;
        case IR_ADD_RI32: case IR_OR_RI32: case IR_AND_RI32: case IR_SUB_RI32: case IR_XOR_RI32:
        case IR_NEG32: case IR_NOT32:
            return 2;
        case IR_SHL_CL64: case IR_SHR_CL64: case IR_SAR_CL64: return (T != RCX && P != RCX) ? 1 : 0;
        case IR_SHL_CL32: case IR_SHR_CL32: case IR_SAR_CL32: return (T != RCX && P != RCX) ? 2 : 0;
        case IR_IMUL_RRI64: return (o.r2 == T) ? 1 : 0;
        case IR_MOV_RR32:   return (o.r2 == T) ? 2 : 0;
        default: return 0;
    }
}

// ---- pass 6: narrowing and in-place update (one chunk, backward) ----
// Carries exact liveness and upper-half demand backward through the chunk (L supplies them at
// branch targets and at the chunk end; `nup` = registers whose upper half no op in the function reads).
//   * a sign extension whose upper half nobody reads becomes a 32-bit move (or disappears),
//     64-bit arithmetic whose upper half and flags nobody reads becomes 32-bit arithmetic;
//   * `mov T,P; op T,..; mov P,T` with T dead afterwards becomes `op P,..`.
__host__ __device__ inline uint32_t o2_narrow_chunk(IrOp* ops, const uint32_t* L, uint32_t n,
                                                    uint32_t c_s, uint32_t c_e, uint32_t nup, uint32_t passes) {
    uint32_t nchg = 0u;
    uint32_t live_next = (c_e < n) ? L[c_e] : O2_ALL;
    uint32_t up_next = live_next & 0xFFFFu & ~nup;
    for (uint32_t i = c_e; i-- > c_s;) {
        IrOp o = ops[i];
        if (o.op == IR_NOP || o.op == IR_CLABEL) continue;
        O2Du du = o2_du(o);
        uint32_t out = 0u, up_out = 0u;
        if (!(du.prop & O2P_STOP)) { out |= live_next; up_out |= up_next; }
        if (du.prop & O2P_BRANCH) {
            const uint32_t t = (uint32_t)o.imm;
            const uint32_t lt = (t < n) ? L[t] : O2_ALL;
            out |= lt; up_out |= lt & 0xFFFFu & ~nup;
        }
        const bool seg = (o.flags & 0x30u) != 0u;
        const bool fdead = !(out & O2_FLAGS);

        // in-place update: this op is the copy back `mov P,T`
        if (!seg && (o.op == IR_MOV_RR64 || o.op == IR_MOV_RR32 || o.op == IR_MOVSXD_RR) &&
            o.r1 != o.r2 && !(out & O2_G(o.r2)) && o.r1 != RSP && o.r2 != RSP && !(o.flags & 1u)) {
            const uint8_t P = o.r1, T = o.r2;
            // When the copy back reads only the low half and its flags are unused, 64-bit ops in the
            // chain may be replaced by their 32-bit twins.
            const bool narrow_ok = (o.op != IR_MOV_RR64) && fdead;
            uint32_t idx[4]; int cn = 0; bool all32 = true, ok = true, last32 = false;
            uint32_t j = i; int head = -1;
            while (ok && j-- > c_s) {
                const IrOp q = ops[j];
                if (q.op == IR_NOP) { if (q.flags & 1u) ok = false; continue; }
                if ((q.flags & 0x30u) == 0u && q.r1 == T && q.r2 == P &&
                    (q.op == IR_MOV_RR64 || q.op == IR_MOV_RR32 || q.op == IR_MOVSXD_RR)) { head = (int)j; break; }
                const int k = o2_chain_op(q, T, P);
                if (k == 0 || cn >= 4 || (q.flags & 1u)) { ok = false; break; }
                const bool is32 = (k == 2) || (k == 3 && narrow_ok);
                if (cn == 0) last32 = (k == 2);
                if (!is32) all32 = false;
                idx[cn++] = j;
            }
            // commutative form: `op T,P; mov P,T` -> `op P,T`
            if (cn == 0 && !ok && j < i && j >= c_s) {
                const IrOp q = ops[j];
                const bool c64 = (q.op == IR_ADD_RR64 || q.op == IR_AND_RR64 || q.op == IR_OR_RR64 ||
                                  q.op == IR_XOR_RR64 || q.op == IR_IMUL_RR64);
                const bool c32 = (q.op == IR_ADD_RR32 || q.op == IR_AND_RR32 || q.op == IR_OR_RR32 ||
                                  q.op == IR_XOR_RR32 || q.op == IR_IMUL_RR32);
                if ((c64 || c32) && (q.flags & 0x31u) == 0u && q.r1 == T && q.r2 == P &&
                    ((c64 && o.op == IR_MOV_RR64) || (c32 && o.op != IR_MOVSXD_RR) || (c32 && o.op == IR_MOVSXD_RR))) {
                    ops[j].r1 = P; ops[j].r2 = T;
                    if (o.op == IR_MOVSXD_RR) ops[i].r2 = P; else ops[i].op = IR_NOP;
                    o = ops[i];
                    if (o.op == IR_NOP) continue;
                    du = o2_du(o);
                }
            }
            if (ok && head >= 0 && cn > 0) {
                const bool head64 = (ops[head].op == IR_MOV_RR64);
                if (head64 || all32) {
                    nchg++;
                    ops[head].op = IR_NOP;
                    for (int c = 0; c < cn; c++) {
                        IrOp q = ops[idx[c]];
                        q.r1 = P; if (q.r2 == T && (q.op == IR_IMUL_RRI64 || q.op == IR_MOV_RR32)) q.r2 = P;
                        if (all32) q.op = o2_twin32(q.op);   // (all32 with a 64-bit op in it implies narrow_ok)
                        ops[idx[c]] = q;
                    }
                    if (o.op == IR_MOVSXD_RR) { ops[i].r2 = P; }
                    else if (o.op == IR_MOV_RR32 && !last32 && !all32) { ops[i].r2 = P; }
                    else { ops[i].op = IR_NOP; }
                    o = ops[i];
                    if (o.op == IR_NOP) continue;
                    du = o2_du(o);
                }
            }
        }

        // previous real op, provided no branch lands between it and this op
        auto prev_op = [&](uint32_t from, bool& okp) -> uint32_t {
            okp = false;
            if (ops[from].flags & 1u) return 0u;
            uint32_t j = from;
            while (j-- > c_s) {
                if (ops[j].op == IR_NOP) { if (ops[j].flags & 1u) return 0u; continue; }
                if (ops[j].op == IR_CLABEL || (ops[j].flags & 0x30u)) return 0u;
                okp = true; return j;
            }
            return 0u;
        };

        // a repeated extension / copy: the register still holds exactly this value
        if (!seg && (o.op == IR_MOVSXD_RR || o.op == IR_MOV_RR32 || o.op == IR_MOV_RR64 ||
                     o.op == IR_MOVZX_RR8 || o.op == IR_MOVZX_RR16 || o.op == IR_MOVSX_RR8 || o.op == IR_MOVSX_RR16) &&
            o.r1 != o.r2 && o.r1 < 16 && o.r2 < 16) {
            const uint32_t both = O2_G(o.r1) | O2_G(o.r2);
            uint32_t j = i; bool okp = true, dup = false;
            for (int back = 0; back < 8 && okp; back++) {
                j = prev_op(j, okp);
                if (!okp) break;
                const IrOp q = ops[j];
                if (q.op == o.op && q.r1 == o.r1 && q.r2 == o.r2) { dup = true; break; }
                const O2Du qd = o2_du(q);
                if ((qd.def & both) || (qd.prop & (O2P_STOP | O2P_BRANCH | O2P_BAIL))) break;
            }
            if (dup) { ops[i].op = IR_NOP; nchg++; continue; }
        }

        // `mov $5,R; cvtsi2sd R,X` (R dead) -> `mov $<bits of 5.0>,R; movq R,X`, when the conversion is exact
        if (!seg && (passes & 128u) && (o.op == IR_CVTSI2SD64 || o.op == IR_CVTSI2SS64) && !(out & O2_G(o.r2))) {
            uint32_t j = i; bool okp = true;
            for (int back = 0; back < 6; back++) {
                j = prev_op(j, okp);
                if (!okp) break;
                const IrOp q = ops[j];
                const O2Du qd = o2_du(q);
                if ((q.op == IR_MOV_RI64 || q.op == IR_MOV_RI32) && q.r1 == o.r2) {
                    const int64_t v = (q.op == IR_MOV_RI32) ? (int64_t)(uint32_t)q.imm : (int64_t)q.imm;
                    const int64_t lim = (o.op == IR_CVTSI2SD64) ? (1ll << 53) : (1ll << 24);
                    if (v < -lim || v > lim) break;
                    IrOp q2 = q;
                    if (o.op == IR_CVTSI2SD64) { const double dv = (double)v; uint64_t b; memcpy(&b, &dv, 8); q2.op = IR_MOV_RI64; q2.imm = b; o.op = IR_MOVQ_XR; }
                    else { const float fv = (float)v; uint32_t b; memcpy(&b, &fv, 4); q2.op = IR_MOV_RI32; q2.imm = b; o.op = IR_MOVD_XR; }
                    ops[j] = q2; ops[i] = o; du = o2_du(o);
                    break;
                }
                if (((qd.use | qd.def) & O2_G(o.r2)) || (qd.prop & (O2P_CALL | O2P_STOP | O2P_BRANCH | O2P_BAIL))) break;
            }
        }

        // XMM copies
        if (!seg && (passes & 128u)) {
            const bool mrg = (o.op == IR_MOVSD_RR || o.op == IR_MOVSS_RR);
            // `op S,D; movs D,S` -> `op D,S` (+ `movaps S,D` while S is still wanted) for commutative op.
            // Only the scalar in the low bits of an XMM register is ever read (see the note at the top).
            // (IR_MOVAPS_XX, the form the code generator emits, only when S dies: else the two orders would alternate)
            if ((mrg || (o.op == IR_MOVAPS_XX && !(out & o2_x(o.r2)))) && o.r1 != o.r2) {
                bool okp; const uint32_t j = prev_op(i, okp);
                if (okp) {
                    const IrOp q = ops[j];
                    const bool cm = (o.op != IR_MOVSS_RR && (q.op == IR_ADDSD || q.op == IR_MULSD)) ||
                                    (o.op != IR_MOVSD_RR && (q.op == IR_ADDSS || q.op == IR_MULSS));
                    if (cm && q.r1 == o.r2 && q.r2 == o.r1) {
                        ops[j].r1 = o.r1; ops[j].r2 = o.r2;
                        if (!(out & o2_x(o.r2))) { ops[i].op = IR_NOP; continue; }
                        o = IrOp{IR_MOVAPS_XX, o.r2, o.r1, o.flags, 0u, 0ull};
                        ops[i] = o; du = o2_du(o);
                    }
                }
            }
            // `movaps S,T; <reads S>` (S dead) -> `<reads T>`
            const bool rd2 = (o.op == IR_ADDSD || o.op == IR_SUBSD || o.op == IR_MULSD || o.op == IR_DIVSD ||
                              o.op == IR_ADDSS || o.op == IR_SUBSS || o.op == IR_MULSS || o.op == IR_DIVSS ||
                              o.op == IR_UCOMISD || o.op == IR_UCOMISS || o.op == IR_CVTSS2SD || o.op == IR_CVTSD2SS ||
                              o.op == IR_MOVAPS_XX || mrg);
            const bool rdx = (o.op == IR_MOVSD_MX || o.op == IR_MOVSS_MX || o.op == IR_MOVQ_RX || o.op == IR_MOVD_RX ||
                              o.op == IR_CVTTSD2SI64 || o.op == IR_CVTTSS2SI64);
            // (a merging `movsd S,T` / `movss S,T` counts as a copy: only the scalar is read; the copy
            //  may sit up to three ops back when the ops in between leave S and T alone)
            if (((rd2 && o.r1 != o.r2) || rdx) && !(out & o2_x(o.r2))) {
                const uint8_t S = o.r2;
                uint32_t defd = 0u; uint32_t j = i; bool okp = true;
                for (int back = 0; back < 4 && okp; back++) {
                    j = prev_op(j, okp);
                    if (!okp) break;
                    const IrOp q = ops[j];
                    const O2Du qd = o2_du(q);
                    if ((q.op == IR_MOVAPS_XX || q.op == IR_MOVSD_RR || q.op == IR_MOVSS_RR) && q.r1 == S && q.r2 != S) {
                        if (!(defd & o2_x(q.r2)) && q.r2 < 14u && S < 14u) {
                            o.r2 = q.r2; ops[i] = o; ops[j].op = IR_NOP;
                            du = o2_du(o);
                        }
                        break;
                    }
                    if (((qd.use | qd.def) & o2_x(S)) || (qd.prop & (O2P_CALL | O2P_STOP | O2P_BRANCH | O2P_BAIL))) break;
                    defd |= qd.def;
                }
            }
            // `<def S>; movaps D,S` (S dead) -> `<def D>`
            if (o.op == IR_MOVAPS_XX && o.r1 != o.r2 && !(out & o2_x(o.r2))) {
                bool okp; const uint32_t j = prev_op(i, okp);
                if (okp) {
                    const IrOp q = ops[j];
                    if ((q.op == IR_MOVSD_XM || q.op == IR_MOVSS_XM || q.op == IR_MOVQ_XR || q.op == IR_MOVD_XR ||
                         q.op == IR_MOVAPS_XX) && q.r1 == o.r2) {
                        ops[j].r1 = o.r1;
                        ops[i].op = IR_NOP;
                        continue;
                    }
                }
            }
            if (o.op == IR_MOVAPS_XX && o.r1 == o.r2) { ops[i].op = IR_NOP; continue; }
        }

        // `<R = ...>; mov D,R` (R dead) -> `<D = ...>`
        if (!seg && (passes & 128u) && (o.op == IR_MOV_RR64 || o.op == IR_MOV_RR32) && o.r1 != o.r2 &&
            o.r1 != RSP && o.r2 != RSP && !(out & O2_G(o.r2))) {
            bool okp; const uint32_t j = prev_op(i, okp);
            if (okp && ops[j].r1 == o.r2) {
                const IrOp q = ops[j];
                bool z32 = false, full = false;   // q writes r1 only: zero-extended 32-bit result / any result
                switch (q.op) {
                    case IR_MOV_RM32: case IR_MOV_RR32: case IR_MOVZX_RM8: case IR_MOVZX_RM16:
                    case IR_MOVZX_RR8: case IR_MOVZX_RR16: case IR_MOV_RI32:
                        z32 = true; break;
                    case IR_MOV_RI64: z32 = (q.imm <= 0xFFFFFFFFull); full = true; break;
                    case IR_LEA: case IR_LEA_IDX: case IR_MOV_RM64: case IR_MOVSXD_RM: case IR_MOVSX_RM8: case IR_MOVSX_RM16:
                    case IR_MOVSXD_RR: case IR_MOVSX_RR8: case IR_MOVSX_RR16: case IR_MOV_RR64:
                    case IR_LEA_RIP_RELOC: case IR_MOV_RIP_GOT: case IR_MOV_SYM_32S: case IR_IMUL_RRI64:
                        full = true; break;
                    default: break;
                }
                if (z32 || (full && o.op == IR_MOV_RR64)) {
                    ops[j].r1 = o.r1;
                    ops[i].op = IR_NOP; nchg++;
                    continue;
                }
            }
        }

        // indexed addressing
        if (!seg && (passes & 64u)) {
            // `shl A,k` (k = 1..3) or `imul A,A,2^k`
            auto scale_of = [&](const IrOp& q, uint8_t A) -> int {
                if (q.op == IR_SHL_I64 && q.r1 == A && q.r2 >= 1u && q.r2 <= 3u) return (int)q.r2;
                if (q.op == IR_IMUL_RRI64 && q.r1 == A && q.r2 == A) {
                    if (q.imm == 2ull) return 1; if (q.imm == 4ull) return 2; if (q.imm == 8ull) return 3;
                }
                return -1;
            };
            const bool is_load = (o.op == IR_MOV_RM64 || o.op == IR_MOV_RM32 || o.op == IR_MOVSXD_RM ||
                                  o.op == IR_MOVSX_RM8 || o.op == IR_MOVZX_RM8 || o.op == IR_MOVSX_RM16 ||
                                  o.op == IR_MOVZX_RM16 || o.op == IR_MOVSD_XM || o.op == IR_MOVSS_XM);
            const bool is_gstore = (o.op == IR_MOV_MR64 || o.op == IR_MOV_MR32 || o.op == IR_MOV_MR16 || o.op == IR_MOV_MR8);
            const bool is_xstore = (o.op == IR_MOVSD_MX || o.op == IR_MOVSS_MX);
            if ((is_load || is_gstore || is_xstore) && !ir_has_idx(o)) {
                // fold the address computation into the operand when the address register dies here
                const uint8_t A = is_load ? o.r2 : o.r1;
                const bool a_dies = !(out & O2_G(A)) || ((du.def & O2_G(A)) != 0u);
                bool okp; uint32_t j = prev_op(i, okp);
                if (okp && A != RSP && A != RBP && a_dies && !(is_gstore && o.r2 == A)) {
                    int64_t d0 = (int64_t)(int32_t)(int64_t)o.imm;
                    // `add A,imm` in front (its flags die with ours): part of the displacement
                    uint32_t kadd[2]; int nadd = 0;
                    while (okp && nadd < 2 && fdead && (ops[j].op == IR_ADD_RI64 || ops[j].op == IR_SUB_RI64) && ops[j].r1 == A) {
                        const int64_t v = (int64_t)ops[j].imm;
                        d0 += (ops[j].op == IR_ADD_RI64) ? v : -v;
                        kadd[nadd++] = j;
                        j = prev_op(j, okp);
                    }
                    const IrOp q = okp ? ops[j] : IrOp{IR_NOP, 0, 0, 0, 0u, 0ull};
                    uint8_t nb = 0xFFu; uint32_t naux = 0u; int64_t nd = d0; uint32_t kill2 = 0xFFFFFFFFu;
                    if (nadd > 0 && o2_fits32(d0)) { nb = A; naux = o.aux; }   // at least the displacement
                    bool kill_j = false;
                    if (q.op == IR_LEA_IDX && q.r1 == A && q.r2 != RSP && q.r2 != RBP) {
                        kill_j = true;
                        nb = q.r2; naux = q.aux; nd = d0 + (int64_t)(int32_t)(int64_t)q.imm;
                    } else if (q.op == IR_ADD_RR64 && q.r1 == A && q.r2 != A && q.r2 != RSP && q.r2 != RBP && fdead) {
                        kill_j = true;
                        nb = q.r2; naux = ir_mk_idx(A, 0);
                        bool okq; const uint32_t j2 = prev_op(j, okq);
                        if (okq) { const int sc = scale_of(ops[j2], A); if (sc > 0) { naux = ir_mk_idx(A, (uint8_t)sc); kill2 = j2; } }
                    }
                    if (nb != 0xFFu && o2_fits32(nd)) {
                        if (kill_j) ops[j].op = IR_NOP;
                        for (int c = 0; c < nadd; c++) ops[kadd[c]].op = IR_NOP;
                        if (kill2 != 0xFFFFFFFFu) ops[kill2].op = IR_NOP;
                        if (is_load) o.r2 = nb; else o.r1 = nb;
                        o.aux = naux; o.imm = (uint64_t)nd;
                        ops[i] = o; du = o2_du(o);
                    }
                }
            } else if ((is_load || is_gstore || is_xstore) && ir_idx_scale(o) == 0u && fdead) {
                // `shl A,k; op [B + A]` -> `op [B + A*2^k]` when A dies here
                const uint8_t A = ir_idx_reg(o), B = is_load ? o.r2 : o.r1;
                const bool a_dies = !(out & O2_G(A)) || ((du.def & O2_G(A)) != 0u);
                bool okp; const uint32_t j = prev_op(i, okp);
                if (okp && a_dies && A != B && A != RSP && !(is_gstore && o.r2 == A)) {
                    const int sc = scale_of(ops[j], A);
                    if (sc > 0) {
                        ops[j].op = IR_NOP;
                        o.aux = ir_mk_idx(A, (uint8_t)sc);
                        ops[i] = o; du = o2_du(o); nchg++;
                    }
                }
            } else if (o.op == IR_ADD_RR64 && fdead && o.r1 != o.r2 && o.r1 != RSP && o.r1 != RBP &&
                       o.r2 != RSP && o.r2 != RBP) {
                // `shl A,k; add A,B` -> `lea A,[B + A*2^k]`
                bool okp; const uint32_t j = prev_op(i, okp);
                if (okp) {
                    const int sc = scale_of(ops[j], o.r1);
                    if (sc > 0) {
                        ops[j].op = IR_NOP;
                        o = IrOp{IR_LEA_IDX, o.r1, o.r2, o.flags, ir_mk_idx(o.r1, (uint8_t)sc), 0ull};
                        ops[i] = o; du = o2_du(o);
                    }
                }
            }
        }

        // narrowing
        if (!seg && o.r1 < 16 && !(up_out & O2_G(o.r1))) {
            uint8_t nop = o.op;
            switch (o.op) {
                case IR_MOVSXD_RR: nop = (o.r1 == o.r2) ? IR_NOP : IR_MOV_RR32; break;
                case IR_MOV_RR32:  if (o.r1 == o.r2) nop = IR_NOP; break;
                case IR_MOVSXD_RM: nop = IR_MOV_RM32; break;
                case IR_NOT64:     nop = IR_NOT32; break;
                default: break;
            }
            if (fdead) {
                switch (o.op) {
                    case IR_ADD_RR64: nop = IR_ADD_RR32; break;
                    case IR_SUB_RR64: nop = IR_SUB_RR32; break;
                    case IR_AND_RR64: nop = IR_AND_RR32; break;
                    case IR_OR_RR64:  nop = IR_OR_RR32;  break;
                    case IR_XOR_RR64: nop = IR_XOR_RR32; break;
                    case IR_IMUL_RR64: nop = IR_IMUL_RR32; break;
                    case IR_ADD_RI64: nop = IR_ADD_RI32; break;
                    case IR_SUB_RI64: nop = IR_SUB_RI32; break;
                    case IR_AND_RI64: nop = IR_AND_RI32; break;
                    case IR_OR_RI64:  nop = IR_OR_RI32;  break;
                    case IR_XOR_RI64: nop = IR_XOR_RI32; break;
                    case IR_NEG64:    nop = IR_NEG32;    break;
                    default: break;
                }
            }
            if (nop != o.op) {
                o.op = nop; ops[i].op = nop;
                if (nop == IR_NOP) continue;
                du = o2_du(o);
            }
        }
        const uint32_t uu = o2_upper_use(o, up_out, !fdead);
        live_next = du.use | (out & ~du.def);
        up_next = (uu | (up_out & ~du.def)) & 0xFFFFu & ~nup;
    }
    return nchg;
}


// ---- pass 8: branch threading (one chunk) ----
// A jump whose target only tests a constant is sent straight to where that test leads:
//   jmp/jcc T          T: mov R,c; test R,R (or cmp R,imm); jcc X      -> X or the op after the jcc
//   mov R,c; jmp T     T: test R,R (or cmp R,imm); jcc X               -> likewise
// (how `a && b` and `!x` reach an `if` after a boolean was materialized). Skipping the target's ops
// is sound when what they would have written (R, EFLAGS) is dead at the new target.
// Only targets inside the chunk are looked at, so nothing another lane writes is read.
__host__ __device__ inline void o2_thread_chunk(IrOp* ops, const uint32_t* L, uint32_t n,
                                                uint32_t c_s, uint32_t c_e) {
    auto next_real = [&](uint32_t from) -> uint32_t {
        uint32_t j = from;
        while (j < c_e && ops[j].op == IR_NOP) j++;
        return j;
    };
    for (uint32_t i = c_s; i < c_e; i++) {
        if ((ops[i].op != IR_JMP && ops[i].op != IR_JCC) || (ops[i].flags & 0x30u)) continue;
        for (int rep = 0; rep < 3; rep++) {
            const uint32_t t = (uint32_t)ops[i].imm;
            if (t < c_s || t >= c_e) break;
            uint32_t a = next_real(t);
            if (a >= c_e) break;
            bool have_c = false; uint64_t c = 0; uint8_t R = 0xFFu; bool skip_mov = false;
            if ((ops[a].op == IR_MOV_RI64 || ops[a].op == IR_MOV_RI32) && !(ops[a].flags & 0x30u)) {
                have_c = true; skip_mov = true; R = ops[a].r1;
                c = (ops[a].op == IR_MOV_RI64) ? ops[a].imm : (uint64_t)(uint32_t)ops[a].imm;
                a = next_real(a + 1u);
                if (a >= c_e) break;
            } else if (ops[i].op == IR_JMP && !(ops[i].flags & 1u)) {
                // the constant comes from the op in front of the jump
                uint32_t pj = i; bool okp = false;
                while (pj-- > c_s) {
                    if (ops[pj].op == IR_NOP) { if (ops[pj].flags & 1u) break; continue; }
                    okp = true; break;
                }
                if (okp && (ops[pj].op == IR_MOV_RI64 || ops[pj].op == IR_MOV_RI32) && !(ops[pj].flags & 0x30u)) {
                    have_c = true; R = ops[pj].r1;
                    c = (ops[pj].op == IR_MOV_RI64) ? ops[pj].imm : (uint64_t)(uint32_t)ops[pj].imm;
                }
            }
            if (!have_c || R >= 16u) break;
            const IrOp tst = ops[a];
            if (tst.flags & 0x30u) break;
            uint8_t f;
            if ((tst.op == IR_TEST_RR64 || tst.op == IR_TEST_RR32) && tst.r1 == R && tst.r2 == R)
                f = o2_flags_and(c, c, tst.op == IR_TEST_RR64);
            else if ((tst.op == IR_CMP_RI64 || tst.op == IR_CMP_RI32) && tst.r1 == R)
                f = o2_flags_sub(c, tst.imm, tst.op == IR_CMP_RI64);
            else break;
            const uint32_t jc = next_real(a + 1u);
            if (jc >= c_e || ops[jc].op != IR_JCC || (ops[jc].flags & 0x30u)) break;
            const int tk = o2_eval_cc(f, ops[jc].r1);
            if (tk < 0) break;
            const uint32_t nt = tk ? (uint32_t)ops[jc].imm : (jc + 1u);
            if (nt >= n || nt == t) break;
            const uint32_t dead_need = O2_FLAGS | (skip_mov ? O2_G(R) : 0u);
            if (L[nt] & dead_need) break;
            ops[i].imm = (uint64_t)nt;
        }
    }
}

// ---- pass 9: unreachable code and if-conversion (one chunk; needs exact branch-target marks) ----
// Flag bit 3 on an op means: some jump reaches it from behind or from more than 8 ops before it.
//   * ops after an unconditional jump / return up to the next branch target can never run: removed;
//   * `jcc A; R=x; jmp B; A: R=y; B:`  ->  `T=y; R=x; cmovcc R,T`
//   * `jcc S; R=x; S:`                 ->  `T=x; cmov!cc R,T`   (also `add R,imm` through an LEA)
//     for register moves and non-zero constants, which neither fault nor touch EFLAGS.
// `nup` = registers whose upper half no op reads (a 32-bit add on one may leave garbage there).
__host__ __device__ inline uint32_t o2_ifconv_chunk(IrOp* ops, const uint32_t* L, uint32_t n,
                                                    uint32_t c_s, uint32_t c_e, uint32_t nup, uint32_t passes,
                                                    uint32_t passes2 = 0u) {
    uint32_t nchg = 0u;
    bool reach = true;
    for (uint32_t i = c_s; i < c_e; i++) {
        const IrOp o = ops[i];
        if ((o.flags & 1u) || o.op == IR_CLABEL) reach = true;
        if (o.op == IR_NOP) continue;
        if (!reach) { ops[i].op = IR_NOP; continue; }
        if (o.op == IR_JMP && (o.flags & 0x30u) == 0u) {
            // a jump to the next real op does nothing
            const uint32_t t = (uint32_t)o.imm;
            if (t > i && t <= n && t - i <= 16u) {
                bool only_nops = true;
                for (uint32_t k = i + 1u; k < t; k++) if (ops[k].op != IR_NOP) { only_nops = false; break; }
                if (only_nops) { ops[i].op = IR_NOP; continue; }
            }
        }
        if (o2_du(o).prop & O2P_STOP) reach = false;
    }
    if (!(passes & 512u)) return 0u;
    auto next_real = [&](uint32_t from) -> uint32_t {
        uint32_t j = from;
        while (j < c_e && ops[j].op == IR_NOP) j++;
        return j;
    };
    // no jump lands on the dead slots strictly between a and b
    auto no_label = [&](uint32_t a, uint32_t b) -> bool {
        for (uint32_t k = a + 1u; k < b; k++) if (ops[k].flags & 1u) return false;
        return true;
    };
    // an arm: `R = value` without side effects on EFLAGS or memory; returns its source register (0xFF = none)
    auto arm_ok = [&](const IrOp& q, uint8_t& src) -> bool {
        if ((q.flags & 0x31u) != 0u || q.r1 >= 16u || q.r1 == RSP) return false;
        switch (q.op) {
            case IR_MOV_RR64: case IR_MOV_RR32: case IR_MOVSXD_RR:
            case IR_MOVZX_RR8: case IR_MOVZX_RR16: case IR_MOVSX_RR8: case IR_MOVSX_RR16:
                src = q.r2; return q.r2 != RSP;
            case IR_MOV_RI64: src = 0xFFu; return q.imm != 0ull;
            case IR_MOV_RI32: src = 0xFFu; return (uint32_t)q.imm != 0u;
            // A plain load from the frame neither faults nor has a side effect: it may run on both
            // paths. (While a local still lives in its slot this is what `c ? a : b` reads; once the
            // slot has a register every caller-saved register may be taken and no temporary is left.)
            case IR_MOV_RM64: case IR_MOV_RM32: case IR_MOVSXD_RM:
            case IR_MOVZX_RM8: case IR_MOVSX_RM8: case IR_MOVZX_RM16: case IR_MOVSX_RM16:
                src = 0xFFu; return (passes2 & O2B_IFC_LOAD) && q.r2 == RBP && !ir_has_idx(q);
            default: return false;
        }
    };
    auto pick_temp = [&](uint32_t dead_at, uint8_t x0, uint8_t x1, uint8_t x2) -> uint8_t {
        const uint8_t cand[8] = {R11, R10, R9, R8, RDI, RSI, RDX, RCX};
        const uint32_t lv = (dead_at < n) ? L[dead_at] : O2_ALL;
        for (int c = 0; c < 8; c++) {
            const uint8_t r = cand[c];
            if (!(lv & O2_G(r)) && r != x0 && r != x1 && r != x2) return r;
        }
        return 0xFFu;
    };
    for (uint32_t i = c_s; i < c_e; i++) {
        const IrOp jc = ops[i];
        if (jc.op != IR_JCC || (jc.flags & 0x30u) || jc.r1 > 15u) continue;
        if (jc.flags & 0x40u) continue;   // -fprofile-use: measured to go one way nearly always; it stays a branch
        const uint32_t tA = (uint32_t)jc.imm;
        if (tA <= i || tA > c_e) continue;
        const uint32_t x1 = next_real(i + 1u);
        if (x1 >= c_e || x1 >= tA || !no_label(i, x1)) continue;
        const IrOp X = ops[x1];
        const uint32_t x2 = next_real(x1 + 1u);
        // ---- triangle: the arm is the only op before the branch target ----
        if (x2 >= tA) {
            if ((X.flags & 0x31u) != 0u) continue;
            uint8_t sx = 0xFFu;
            if (X.op == IR_MOV_RR64 && X.r1 < 16u && X.r1 != RSP && X.r2 != RSP) {
                ops[i].op = IR_NOP;
                ops[x1] = IrOp{IR_CMOV64, X.r1, X.r2, X.flags, 0u, (uint64_t)(jc.r1 ^ 1u)}; nchg++;
            } else if (arm_ok(X, sx)) {
                const uint8_t T = pick_temp(tA, X.r1, sx, 0xFFu);
                if (T == 0xFFu) continue;
                IrOp q = X; q.r1 = T; q.flags = (uint8_t)(jc.flags & 1u);
                ops[i] = q;
                ops[x1] = IrOp{IR_CMOV64, X.r1, T, 0, 0u, (uint64_t)(jc.r1 ^ 1u)}; nchg++;
            } else if ((X.op == IR_ADD_RI64 || X.op == IR_SUB_RI64 ||
                        ((X.op == IR_ADD_RI32 || X.op == IR_SUB_RI32) && (nup & O2_G(X.r1)))) &&
                       X.r1 != RSP && X.r1 != RBP && !(((tA < n) ? L[tA] : O2_ALL) & O2_FLAGS)) {
                const int64_t v = (int64_t)(int32_t)(int64_t)X.imm;
                const int64_t d = (X.op == IR_ADD_RI64 || X.op == IR_ADD_RI32) ? v : -v;
                const uint8_t T = pick_temp(tA, X.r1, 0xFFu, 0xFFu);
                if (T == 0xFFu || !o2_fits32(d)) continue;
                ops[i] = IrOp{IR_LEA, T, X.r1, (uint8_t)(jc.flags & 1u), 0u, (uint64_t)d};
                ops[x1] = IrOp{IR_CMOV64, X.r1, T, 0, 0u, (uint64_t)(jc.r1 ^ 1u)}; nchg++;
            }
            continue;
        }
        // ---- diamond ----
        if (x2 >= c_e || ops[x2].op != IR_JMP || (ops[x2].flags & 0x31u) != 0u || !no_label(x1, x2)) continue;
        const uint32_t a1 = next_real(x2 + 1u);
        if (a1 >= c_e || tA <= x2 || tA > a1) continue;
        const uint32_t tB = (uint32_t)ops[x2].imm;
        if (tB <= a1 || tB > c_e || next_real(a1 + 1u) < tB) continue;
        const IrOp A = ops[a1];
        uint8_t sx = 0xFFu, sa = 0xFFu;
        IrOp Aq = A; Aq.flags &= (uint8_t)~1u;   // A itself is the branch target
        if (!arm_ok(X, sx) || !arm_ok(Aq, sa) || X.r1 != A.r1) continue;
        // nothing else may jump to A: no far jump (bit 3), and no other near jump in the 8 ops before
        bool sole = (x2 >= c_s + 8u);
        for (uint32_t k = x2 + 1u; sole && k <= a1; k++) if (ops[k].flags & 8u) sole = false;
        for (uint32_t k = x2 - 8u; sole && k < a1; k++) {
            if (k == i || (ops[k].op != IR_JMP && ops[k].op != IR_JCC)) continue;
            const uint32_t tk = (uint32_t)ops[k].imm;
            if (tk > x2 && tk <= a1) sole = false;
        }
        if (!sole) continue;
        const uint8_t T = pick_temp(tB, X.r1, sx, sa);
        if (T == 0xFFu) continue;
        IrOp q = A; q.r1 = T; q.flags = (uint8_t)(jc.flags & 1u);
        ops[i] = q;                                  // T = value of the taken arm (reads the old R, if at all)
        ops[x2] = IrOp{IR_CMOV64, X.r1, T, 0, 0u, (uint64_t)jc.r1};
        ops[a1].op = IR_NOP; nchg++;
    }
    return nchg;
}

// Per-op liveness transfer function, cached once per round so the fixed-point sweeps do not
// re-run the o2_du() switch (32 lanes on 32 different op kinds take every arm of it one after
// the other). nx: bit 31 = control does not fall through; low 31 bits = 0 (no branch),
// target + 1, or O2_NX_OUT for a branch that leaves the function.
struct O2Pre { uint32_t use, def, nx; };
#define O2_NX_STOP 0x80000000u
#define O2_NX_OUT  0x7FFFFFFFu
__host__ __device__ __forceinline__ O2Pre o2_pre(const IrOp& o, const O2Du& du, uint32_t n) {
    uint32_t nx = (du.prop & O2P_STOP) ? O2_NX_STOP : 0u;
    if (du.prop & O2P_BRANCH) { const uint32_t t = (uint32_t)o.imm; nx |= (t < n) ? (t + 1u) : O2_NX_OUT; }
    return O2Pre{du.use, du.def, nx};
}

// ---- loop vectoriser: address arithmetic into the memory operand of a vector instruction ----
// The code generator computes every vector operand's address into a register and uses [reg]:
//     lea A,[B + X*2^s + d] ; vop ..,[A]      ->   vop ..,[B + X*2^s + d]
//     lea A,[B + d] / mov A,B / add A,imm ; vop ..,[A + e]   ->   vop ..,[B + d + e]
// when A dies at the instruction (and, for `add`, EFLAGS are dead). One chunk, backward, with its own
// running liveness; the folded op and the ones it replaces are adjacent, so no live-in set that
// another chunk or a branch reads changes. Returns the number of instructions folded.
__host__ __device__ inline uint32_t o2_vex_fold_chunk(IrOp* ops, const uint32_t* L, uint32_t n, uint32_t c_s, uint32_t c_e) {
    uint32_t nchg = 0u;
    uint32_t live_next = (c_e < n) ? L[c_e] : O2_ALL;
    for (uint32_t i = c_e; i-- > c_s;) {
        IrOp o = ops[i];
        if (o.op == IR_NOP || o.op == IR_CLABEL) continue;
        O2Du du = o2_du(o);
        uint32_t out = 0u;
        if (!(du.prop & O2P_STOP)) out |= live_next;
        if (du.prop & O2P_BRANCH) { const uint32_t t = (uint32_t)o.imm; out |= (t < n) ? L[t] : O2_ALL; }
        if (o.op == IR_VEX && (o.aux & VX_MEM) && (o.flags & 0x31u) == 0u) {
            bool any = false;
            uint32_t j = i;
            bool ai = false;      // A is the index by now (behind `shl A,k`)
            for (int step = 0; step < 6; step++) {
                const uint8_t A = ai ? (uint8_t)VX_AUX_S2(o.aux) : o.r2;
                if (A == RSP || A == RBP || (out & O2_G(A))) break;
                if ((o.aux & VX_IDX) && VX_AUX_S2(o.aux) == o.r2) break;   // A is the index as well
                // the previous instruction, with nothing that could be jumped to in between
                bool okp = false;
                while (j-- > c_s) {
                    if (ops[j].op == IR_NOP) { if (ops[j].flags & 1u) break; continue; }
                    if (ops[j].op == IR_CLABEL || (ops[j].flags & 0x30u)) break;
                    okp = true; break;
                }
                if (!okp) break;
                const IrOp q = ops[j];
                int64_t nd = (int64_t)(int32_t)(int64_t)o.imm;
                uint8_t nb = 0xFFu; uint32_t naux = o.aux;
                if (ai) {
                    const uint32_t sc = VX_AUX_SCALE(o.aux); uint8_t nx = A;
                    if ((q.op == IR_ADD_RI64 || q.op == IR_SUB_RI64) && q.r1 == A && !(out & O2_FLAGS)) nd += ((q.op == IR_ADD_RI64) ? (int64_t)q.imm : -(int64_t)q.imm) * (1ll << sc);
                    else if (q.op == IR_LEA && q.r1 == A && q.r2 != RSP && q.r2 != RBP) { nd += (int64_t)(int32_t)(int64_t)q.imm * (1ll << sc); nx = q.r2; }
                    else if (q.op == IR_MOV_RR64 && q.r1 == A && q.r2 != RSP && q.r2 != RBP) nx = q.r2;
                    else break;
                    if (!o2_fits32(nd) || (nx != A && nx == o.r2)) break;
                    ops[j].op = IR_NOP;
                    o.aux = (o.aux & ~(15u << 24)) | ((uint32_t)nx << 24); o.imm = (uint64_t)nd;
                    any = true; nchg++;
                    if (nx != A && q.op != IR_MOV_RR64 && q.op != IR_LEA) break;
                    continue;
                }
                if (q.op == IR_SHL_I64 && q.r1 == A && (q.r2 & 63u) >= 1u && (q.r2 & 63u) <= 3u && (o.aux & VX_IDX) && VX_AUX_SCALE(o.aux) == 0u && !(out & O2_FLAGS)) {
                    // [A + C] with A = A' << k: the two change places
                    const uint8_t C = (uint8_t)VX_AUX_S2(o.aux);
                    ops[j].op = IR_NOP;
                    o.r2 = C; o.aux = (o.aux & ~((15u << 24) | (3u << 29))) | ((uint32_t)A << 24) | ((uint32_t)(q.r2 & 63u) << 29);
                    ai = true; any = true; nchg++;
                    continue;
                }
                if (q.op == IR_ADD_RR64 && q.r1 == A && q.r2 != A && !(o.aux & VX_IDX) && !(out & O2_FLAGS) && q.r2 != RSP && q.r2 != RBP) {
                    nb = A; naux = (o.aux & ~((15u << 24) | (3u << 29))) | VX_IDX | ((uint32_t)q.r2 << 24);
                } else if ((q.op == IR_ADD_RI64 || q.op == IR_SUB_RI64) && q.r1 == A && !(out & O2_FLAGS)) {
                    nd += (q.op == IR_ADD_RI64) ? (int64_t)q.imm : -(int64_t)q.imm; nb = A;
                } else if (q.op == IR_LEA && q.r1 == A && q.r2 != RSP && (q.r2 != RBP || !(o.aux & VX_IDX))) {
                    nd += (int64_t)(int32_t)(int64_t)q.imm; nb = q.r2;
                } else if (q.op == IR_MOV_RR64 && q.r1 == A && q.r2 != RSP && q.r2 != RBP) {
                    nb = q.r2;
                } else if (q.op == IR_LEA_IDX && q.r1 == A && ir_has_idx(q) && !(o.aux & VX_IDX) && q.r2 != RSP && q.r2 != RBP &&
                           ir_idx_reg(q) != RSP && ir_idx_reg(q) != RBP) {
                    nd += (int64_t)(int32_t)(int64_t)q.imm; nb = q.r2;
                    naux = (o.aux & ~(15u << 24)) | VX_IDX | ((uint32_t)ir_idx_reg(q) << 24) | ((uint32_t)ir_idx_scale(q) << 29);
                }
                if (nb == 0xFFu || !o2_fits32(nd)) break;
                ops[j].op = IR_NOP;
                o.r2 = nb; o.aux = naux; o.imm = (uint64_t)nd;
                any = true; nchg++;
                if (nb != A && q.op != IR_MOV_RR64 && q.op != IR_LEA) break;
            }
            if (any) { ops[i] = o; du = o2_du(o); }
        }
        live_next = du.use | (out & ~du.def);
    }
    return nchg;
}

// ---- driver: 32 lanes, one function ----
// L: n words of scratch, P: n O2Pre records of scratch. Returns nothing; leaves ops untouched when the function is not eligible.
// passes: bit 0 push/pop, bit 1 copy propagation, bit 2 dead code, bit 3 jump-to-next,
//         bit 4 narrowing and in-place update, bit 5 loop inversion, bit 6 indexed addressing,
//         bit 7 XMM copy cleanup, bit 8 branch threading and unreachable code, bit 9 if-conversion,
//         bit 10 return-value registers from the function type, bit 11 rotates,
//         bit 12 frame-slot stage (dead frame stores, registers for frame slots), bit 13 flow-sensitive
//         address escapes in it, bit 14 it may claim more callee-saved registers, bit 15 it honours
//         IR_FRAME_KILL markers, bit 16 static call alignment, bit 17 more folding in the value pass
//         (NOT / NEG of constants, shifts for multiplications by 2^k and for known counts, address
//         arithmetic through copies, tests of arithmetic results whose flags are still in place)
//         and dead code removal in front of the frame-slot stage, bit 18 stack temporaries that the
//         pair pass left move into frame slots, bit 19 byte and word scalars are frame slots too,
//         bit 20 loop stage (loop-invariant code motion), bit 21 it may take a free register for a
//         hoisted value, bit 22 or a new frame slot, bit 23 it uses a loop counter directly as index
//         in place of its sign-extended copies,
//         bit 24 shifted chunk boundaries for the second push/pop pass,
//         bit 25 functions without a frame (O2C_FRAME), bit 26 not a pass: the code is hosted
//         (O2C_HOSTED, see o2c_frame_stage; the host clears it for -mcmodel=kernel),
//         bits 27-31 "tidy" (O2T_JUMPS / O2T_COAL / O2T_RANGE / O2T_FUSE / O2T_FOLD, see there)
//         (All 32 bits are taken: a new pass goes into passes2.)
// passes2 (GPUCC_OPT2B): bit 0 loop-weighted slot priorities, bit 1 if-conversion of arms that load
//         from the frame, bit 2 the value pass runs once more after the frame-slot stage when
//         if-conversion or narrowing changed something, bit 3 loads of a slot that only ever holds one
//         frame address become that address, bit 4 no save / restore for a callee-saved register that
//         ended up unused. Bits 28-31 are not passes: a non-zero value there stops the driver after
//         that many rounds (GPUCC_OPT2_ROUNDS, to look at the code in between).
// S: O2S_W * n words of scratch for the frame-slot and call-alignment stages (null: skip them);
// fm: the function's metadata.
// ret_use: registers a RET reads besides the preserved ones, with bit 16 set; 0 = unknown.
// The driver runs in two settings, selected by the sync policy SY:
//   O2SyncWarp  - the 32 lanes of one warp, lane = chunk number (opt2_warp)
//   O2SyncBlock - lane 0 of each of the 32 warps of one 1024-thread block, warp = chunk number
//                 (k_opt2_big). The passes branch on the op kind, so 32 lanes of one warp on 32
//                 different ops run one after the other; separate warps really run side by side.
// Both produce the same result: the chunk boundaries and the order of passes are identical.
struct O2SyncWarp {
    __device__ __forceinline__ void sync() { __syncwarp(); }
    // any() and or_all() are synchronisation points as well
    __device__ __forceinline__ bool any(bool x) { __syncwarp(); return __any_sync(0xFFFFFFFFu, x) != 0; }
    // OR of x over all chunks
    __device__ __forceinline__ uint32_t or_all(uint32_t x) {
        __syncwarp();
        for (int off = 16; off > 0; off >>= 1) x |= __shfl_xor_sync(0xFFFFFFFFu, x, off);
        return x;
    }
    // maximum of x over all chunks
    __device__ __forceinline__ uint32_t max_all(uint32_t x) {
        __syncwarp();
        for (int off = 16; off > 0; off >>= 1) {
            const uint32_t y = __shfl_xor_sync(0xFFFFFFFFu, x, off);
            x = (y > x) ? y : x;
        }
        return x;
    }
};
struct O2SyncBlock {
    uint32_t* f;      // nine shared words, zero at entry: three each for any(), or_all() and max_all()
    uint32_t  k;      // number of any() calls so far (the same in every thread)
    bool      first;  // exactly one thread of the block has this set
    uint32_t  kg;     // number of or_all() calls so far (the same in every thread)
    uint32_t  km;     // number of max_all() calls so far (the same in every thread)
    __device__ __forceinline__ void sync() { __syncthreads(); }
    // Call k sets f[k % 3] before the barrier and reads it after; the flag for call k + 1 is cleared
    // before the barrier too, when nobody reads or sets it.
    __device__ __forceinline__ bool any(bool x) {
        const uint32_t a = k % 3u, b = (k + 1u) % 3u;
        if (first) f[b] = 0u;
        if (x) f[a] = 1u;
        __syncthreads();
        k++;
        return f[a] != 0u;
    }
    // The same scheme on its own three words (f[3..5]), with the values ORed together.
    __device__ __forceinline__ uint32_t or_all(uint32_t x) {
        uint32_t* g = f + 3;
        const uint32_t a = kg % 3u, b = (kg + 1u) % 3u;
        if (first) g[b] = 0u;
        if (x) atomicOr(g + a, x);
        __syncthreads();
        kg++;
        return g[a];
    }
    // The same scheme on f[6..8], with the maximum.
    __device__ __forceinline__ uint32_t max_all(uint32_t x) {
        uint32_t* g = f + 6;
        const uint32_t a = km % 3u, b = (km + 1u) % 3u;
        if (first) g[b] = 0u;
        if (x) atomicMax(g + a, x);
        __syncthreads();
        km++;
        return g[a];
    }
};

// Marks op t as a branch target (flag bit 0; bit 3 as well when `far`). Jumps in different chunks
// may mark the same op with different bits in the same step, so the update of the flags byte
// (the top byte of the op's first word) has to be atomic. Nothing else writes ops during that step.
__device__ __forceinline__ void o2_mark_target(IrOp* ops, uint32_t t, bool far) {
    atomicOr((uint32_t*)(void*)&ops[t], (far ? 9u : 1u) << 24);
}

// ---- frame-slot stage: dead frame stores and registers for frame slots ----
// Works on up to 32 "slots": 4- or 8-byte ranges of the frame that the function only touches with
// whole 4- / 8-byte GPR loads and stores at one displacement (besides taking addresses, see below).
//
// Five dataflow problems over the op array, each solved chunk-parallel like register liveness
// (every word of them has one bit per slot):
//   E    forward   the address of the slot may have escaped: an `lea` that covers it was executed
//                  and no IR_FRAME_KILL covering it since
//   lo/hi backward the low / high half of the slot may still be read (an escaped slot counts as read)
//   T    both ways the slot is in "memory mode": on every path on which its value is live it stays in
//                  the frame, because the value can reach a point where the slot has escaped
//   X    both ways the slot's live range contains a call
// A slot that is live but not in memory mode at a point is in "register mode" there: all its
// accesses on the connected live range are direct loads and stores, so that range can be renamed to a
// register, and a direct store whose value nobody reads can be deleted.
//
// Keep this stage light on registers: per-chunk arrays that the compiler can turn into registers (it
// unrolls fixed loops over them) cut the occupancy of the whole kernel - the first version, with a few
// 32-entry local arrays, made every opt2 pass 1.6x slower even when the stage never ran. Everything
// per-slot therefore lives in the shared work area W.
//
// Register choice: a slot's register-mode ranges form two allocation units, those without a call
// inside and those with one (X, spread over connected live ranges like T); each unit gets one
// register for all its ranges. A unit S and register R
// clash when R is written while S is live across the write, or S is written while R is live across
// the write (the classic "defined while the other is live" rule; a copy between the two is no clash),
// or both are live at function entry. Clashes with calls come for free: a call writes every
// caller-saved register. Two units clash the same way and then get different registers.
// Callee-saved registers that the function does not save yet are added to used_callee_mask (the
// prologue / epilogue code is generated from that mask at IR_PROLOGUE_SUB_RSP / IR_LEAVE).
//
// Scratch: S = O2S_W words per op {E, lo, hi, T, X, slot mask, access kind}.
#define O2S_W 7u
#define O2S_NONE 0u
#define O2S_L64  1u   // mov r64,[slot]
#define O2S_L32  2u   // mov r32,[slot] / movsxd r64,[slot]
#define O2S_S64  3u   // mov [slot],r64
#define O2S_S32  4u   // mov [slot],r32
#define O2S_ESC  5u   // the address of the slots in the mask escapes here (their content counts as read)
#define O2S_KILL 6u   // IR_FRAME_KILL covering the slots in the mask
#define O2S_END  8u   // the frame goes away here: the slots in the mask are dead in front of it
#define O2S_BAD  7u   // something this stage does not understand: leave the function alone

#define O2S_CELLS 4096u   // 4-byte cells of the frame that can hold a slot: the top 16 KB
#define O2S_F_H4  1u      // a 4-byte access starts at this cell
#define O2S_F_H8  2u      // an 8-byte access starts at this cell (its upper half is the cell above)
#define O2S_F_TL  4u      // upper half of an 8-byte access
#define O2S_F_BAD 8u      // touched in some other way
#define O2S_F_L1  16u     // a 1-byte load (zero- or sign-extending) starts at this cell
#define O2S_F_S1  32u     // a 1-byte store starts at this cell
#define O2S_F_L2  64u     // the same for 2 bytes
#define O2S_F_S2  128u
#define O2S_F_ODD 256u    // a byte / word access starts inside this cell (the cell holds several small fields)

// Shared work area of the function being optimized (O2S_WORK words, one per warp / per block):
// the slots, most used first, and what the stage finds out about them.
#define O2S_WORK   1024u   // (from 448 on: gpu_ir_ranges.cuh)
#define O2S_DISP   0u     // [32] displacement of slot j (int32)
#define O2S_WT     32u    // [32] number of accesses (the selection key while the slots are being chosen)
// per allocation unit: u = j for the live ranges of slot j without a call, 32 + j for those with one
#define O2S_CL     64u    // [64] low 16 bits: registers the unit clashes with; high 16 bits: registers it is copied from / to
#define O2S_SSA    128u   // [64] units 0..31 that clash with the unit
#define O2S_SSB    192u   // [64] units 32..63 that clash with the unit
#define O2S_REG    256u   // [64] register given to the unit, 0xFF = none
#define O2S_NC     320u   // number of slots
#define O2S_W8     321u   // bit j: slot j is 8 bytes wide
#define O2S_W2     322u   // bit j: slot j is a 2-byte scalar (only ever stored with 2-byte moves)
#define O2S_W1     323u   // bit j: slot j is a 1-byte scalar
#define O2S_BEN    324u   // [32] accesses a slot saves by being split, minus the moves that costs (signed, weighted)
#define O2S_SKIP   384u   // [64] displacements of the slots of earlier batches (see `batch`)
#define O2S_BATCHES 3u    // the stage runs up to this many times per function, on 32 new slots each time,
#define O2S_BATCH_MAX_N 6000u   // ... if the function has fewer IR ops than this

// A jump of the dispatch of a `switch`: it goes back to a case and is no loop.
__host__ __device__ __forceinline__ bool o2_is_dispatch(const IrOp& o, const uint32_t* F, uint32_t i) {
    return (o.op == IR_JCC && o.r1 == IR_CC_JTAB) || (F != nullptr && (o.op == IR_JCC || o.op == IR_JMP) && (F[i] & IRF_SWITCH) != 0u);
}

// kind and mask of op i for the slot dataflow
__host__ __device__ inline uint32_t o2s_classify(const IrOp& o, uint32_t i, const uint32_t* W, uint32_t nc, uint32_t w8,
                                                 bool use_kill, uint32_t& mask, bool narrow = false, uint32_t w2 = 0u, uint32_t w1 = 0u) {
    mask = 0u;
    if (o.op == IR_NOP) return O2S_NONE;
    const uint32_t all = (nc >= 32u) ? 0xFFFFFFFFu : ((1u << nc) - 1u);
    const int32_t* const disp = (const int32_t*)(W + O2S_DISP);
    if (o.op == IR_FRAME_KILL) {
        if (o.r1 == 2u) {   // a volatile object
            const int64_t a = (int64_t)(int32_t)(int64_t)o.imm, b = a + (int64_t)o.aux;
            for (uint32_t j = 0; j < nc; j++) if (disp[j] < b && a < disp[j] + (((w8 >> j) & 1u) ? 8 : 4)) mask |= (1u << j);
            return mask ? O2S_ESC : O2S_NONE;
        }
        if (!use_kill || o.r1 != 0u) return O2S_NONE;
        const int32_t x = (int32_t)(int64_t)o.imm;
        for (uint32_t j = 0; j < nc; j++)
            if (disp[j] + (((w8 >> j) & 1u) ? 8 : 4) <= x) mask |= (1u << j);
        return mask ? O2S_KILL : O2S_NONE;
    }
    const bool seg = (o.flags & 0x30u) != 0u;
    if (ir_is_mem_op(o.op)) {
        const bool is_st = (o.op == IR_MOV_MR64 || o.op == IR_MOV_MR32 || o.op == IR_MOV_MR16 || o.op == IR_MOV_MR8 ||
                            o.op == IR_MOVSD_MX || o.op == IR_MOVSS_MX);
        const uint8_t base = is_st ? o.r1 : o.r2;
        const bool idx = ir_has_idx(o);
        if (idx && ir_idx_reg(o) == RBP) { mask = all; return O2S_ESC; }
        if (base == RBP) {
            if (idx || seg || o.op == IR_LEA_IDX) { mask = all; return O2S_ESC; }
            if (is_st && (o.op == IR_MOV_MR64 || o.op == IR_MOV_MR32 || o.op == IR_MOV_MR16 || o.op == IR_MOV_MR8) && o.r2 == RBP)
                return O2S_BAD;   // stores the frame pointer itself
            const int32_t d = (int32_t)(int64_t)o.imm;
            uint32_t kd = O2S_NONE; int32_t w = 8;
            switch (o.op) {
                case IR_MOV_RM64: kd = O2S_L64; break;
                case IR_MOV_RM32: case IR_MOVSXD_RM: kd = O2S_L32; w = 4; break;
                case IR_MOV_MR64: kd = O2S_S64; break;
                case IR_MOV_MR32: kd = O2S_S32; w = 4; break;
                case IR_MOVSX_RM16: case IR_MOVZX_RM16: case IR_MOV_MR16: w = 2; break;
                case IR_MOVSX_RM8: case IR_MOVZX_RM8: case IR_MOV_MR8: w = 1; break;
                case IR_MOVSS_XM: case IR_MOVSS_MX: w = 4; break;
                default: break;
            }
            if (kd != O2S_NONE)
                for (uint32_t j = 0; j < nc; j++) if (disp[j] == d) { mask = (1u << j); return kd; }
            // Byte and word accesses at the start of a slot: a load no wider than the slot reads (part of)
            // its low half, a store of exactly the slot's width replaces a byte / word scalar.
            if (narrow && (w == 1 || w == 2)) {
                const bool nst = (o.op == IR_MOV_MR8 || o.op == IR_MOV_MR16);
                for (uint32_t j = 0; j < nc; j++) if (disp[j] == d) {
                    const int32_t sw = ((w8 >> j) & 1u) ? 8 : ((w2 >> j) & 1u) ? 2 : ((w1 >> j) & 1u) ? 1 : 4;
                    if (nst ? (w == sw) : (w <= sw)) { mask = (1u << j); return nst ? O2S_S32 : O2S_L32; }
                    break;
                }
            }
            // Any other way of touching a slot's bytes (a byte, word, floating-point or overlapping access):
            // the slot stays in memory around it, exactly as if its address had been taken here.
            for (uint32_t j = 0; j < nc; j++) {
                const int32_t a0 = disp[j], b0 = a0 + (((w8 >> j) & 1u) ? 8 : 4);
                if (a0 < d + w && d < b0) mask |= (1u << j);
            }
            return mask ? O2S_ESC : O2S_NONE;
        }
        if (is_st && (o.op == IR_MOV_MR64 || o.op == IR_MOV_MR32 || o.op == IR_MOV_MR16 || o.op == IR_MOV_MR8) && o.r2 == RBP) {
            mask = all; return O2S_ESC;   // the frame pointer is stored somewhere
        }
        return O2S_NONE;
    }
    if (o.op == IR_LEA && o.r2 == RBP) {
        const int32_t d = (int32_t)(int64_t)o.imm;
        int32_t cd; uint32_t cs;
        o2_lea_cover(o, cd, cs);
        if (cs == 0u) {
            // unknown extent. A non-negative displacement is the caller's side of the frame (stack
            // arguments, the register save area walk of va_start): no local is reached from there.
            if (d >= 0) return O2S_NONE;
            mask = all; return O2S_ESC;
        }
        const int64_t lo = cd, hi = (int64_t)cd + (int64_t)cs;
        for (uint32_t j = 0; j < nc; j++) {
            const int64_t a = disp[j], b = a + (((w8 >> j) & 1u) ? 8 : 4);
            if (a < hi && lo < b) mask |= (1u << j);
        }
        return mask ? O2S_ESC : O2S_NONE;
    }
    if (o.op == IR_VEX && (o.aux & (VX_MEM | VX_IDX)) == VX_MEM && o.r2 == RBP && !seg) {       // a vector in the frame: an access like those above
        const int32_t d = (int32_t)(int64_t)o.imm, w = (int32_t)vec_mem_bytes(o.aux);
        for (uint32_t j = 0; j < nc; j++) {
            const int32_t a0 = disp[j], b0 = a0 + (((w8 >> j) & 1u) ? 8 : 4);
            if (a0 < d + w && d < b0) mask |= (1u << j);
        }
        return mask ? O2S_ESC : O2S_NONE;
    }
    // any other op that reads or writes RBP as a plain register
    switch (o.op) {
        case IR_RET: case IR_LEAVE: case IR_PROLOGUE_SUB_RSP: case IR_CALL_SYM: case IR_UD2: case IR_UD2_P32:
        case IR_JMP: case IR_JCC: case IR_CLABEL:
            return O2S_NONE;
        case IR_CALL_R64:
            if (o.r1 == RBP) return O2S_BAD;
            return O2S_NONE;
        default: break;
    }
    if (i < 2u && ((o.op == IR_PUSH && o.r1 == RBP) || (o.op == IR_MOV_RR64 && o.r1 == RBP && o.r2 == RSP))) return O2S_NONE;
    const O2Du du = o2_du(o);
    if (du.def & O2_G(RBP)) return O2S_BAD;
    if (du.use & O2_G(RBP)) { mask = all; return O2S_ESC; }
    return O2S_NONE;
}

// Cell of the frame <-> row of the table when the table leaves out unused pages (see `paged`).
__device__ inline uint32_t o2s_cell_row(const uint32_t* W, uint32_t k) {
    if (k >= 32768u) return 0xFFFFFFFFu;
    const uint32_t b = W[O2S_CL + (k >> 9)], s = (k >> 4) & 31u;
    return ((b >> s) & 1u) ? ((W[O2S_REG + (k >> 9)] + (uint32_t)__popc(b & ((1u << s) - 1u))) << 4) + (k & 15u) : 0xFFFFFFFFu;
}
__device__ inline uint32_t o2s_row_cell(const uint32_t* W, uint32_t c) {
    uint32_t q = 0u, left = c >> 4;
    while (q < 63u && W[O2S_REG + q + 1u] <= left) q++;
    left -= W[O2S_REG + q];
    uint32_t b = W[O2S_CL + q];
    while (left--) b &= b - 1u;
    uint32_t s = 0u; while (s < 31u && !((b >> s) & 1u)) s++;
    return (((q << 5) + s) << 4) + (c & 15u);
}

// ---- splitting (GPUCC_OPT2B bit 15) ----
// Without it a slot has one home per connected live range: a single place that needs the value in
// memory (an element read by a variable index, the struct handed to a function at the end) keeps
// every access of the range there. With it only the places that need memory have it, and the value
// moves between its register and its frame slot on the edges in between:
//   - What needs memory. Taking an address is no access. o2s_prov follows the address: which
//     registers may hold a value derived from a frame address (R, 16 bits), and which slots those
//     addresses belong to (A). An access through such a register touches the slots in A there and
//     nowhere else. When the address goes anywhere the analysis does not follow - into memory, to a
//     call, into an XMM register - the slots in A have escaped (E) from there on, for good.
//   - Where it may change. On a fall-through edge (the moves go between the two ops, in front of the
//     label) and in front of a plain JMP; never on the taken edge of a conditional jump, around a
//     jump table or in the prologue. Between two ops at the same loop depth other than zero it does not
//     change either, so that a loop that touches a slot is left as a whole: moves stand in front of and
//     behind loops, not in them.
//   - Whether it pays. A register stretch without any access of the slot becomes memory (U); a slot
//     whose moves weigh as much as the accesses they save is not split and the dataflow is redone.
//     Nor is one that a direct store narrower than the slot touches (the load behind it would stall).
//   - Slots with an access that may be volatile (irf_nonvol) are never split.
// The moves need room among the ops: stretches of ops are shifted into the dead slots among them
// (phase 8); a function with too few of those keeps the slots that need moves in memory.
// The slots whose value has to be stored (register -> frame) and loaded on the edge from op i to op s.
// (behind a store the slot is where the next op wants it: the store itself goes there)
__device__ __forceinline__ void o2s_moves(const uint32_t* S, uint32_t i, uint32_t s, uint32_t ns, uint32_t& st, uint32_t& ld) {
    const uint32_t* a = S + O2S_W * i; const uint32_t* b = S + O2S_W * s;
    const uint32_t kd = a[6] & 0xFFu;
    uint32_t m = (a[1] | a[2]) & (b[1] | b[2]) & ~ns;
    if (kd == O2S_S64 || kd == O2S_S32) m &= ~a[5];
    const uint32_t df = (a[3] ^ b[3]) & m;
    st = df & b[3]; ld = df & a[3];
}
struct O2Prov { uint32_t leak, touch, rold, rnew, anew; };
// What op i does with frame addresses. kd / m: its class and slot mask; R, A: state in front of it.
// leak: slots that have escaped behind it; touch: slots accessed through memory by it; rold: registers
// that hold an address out of A behind it; rnew: registers that hold an address of the slots in anew.
__device__ inline O2Prov o2s_prov(const IrOp& o, const O2Pre& p, uint32_t kd, uint32_t m, uint32_t ns, uint32_t R, uint32_t A) {
    O2Prov v{0u, 0u, R & ~p.def, 0u, 0u};
    const bool mem = ir_is_mem_op(o.op) && o.op != IR_LEA_IDX;
    const bool gst = (o.op == IR_MOV_MR64 || o.op == IR_MOV_MR32 || o.op == IR_MOV_MR16 || o.op == IR_MOV_MR8);
    if (kd == O2S_ESC) {
        v.leak |= m & ns;
        const uint32_t s = m & ~ns;
        if (o.op == IR_LEA || o.op == IR_LEA_IDX) { v.rnew = O2_G(o.r1); v.anew = s; }
        else if (mem && !(gst && o.r2 == RBP) && o.op < IR_K_FIRST) v.touch |= s;
        else if (o.op == IR_VEX && (o.aux & VX_MEM) && (o.r2 == RBP || ((o.aux & VX_IDX) && VX_AUX_S2(o.aux) == RBP))) v.touch |= s;
        else { v.leak |= s; v.touch |= s; }
    }
    const uint32_t t = p.use & R;
    if (t == 0u) return v;
    const uint32_t gd = p.def & 0xFFFFu & ~(O2_G(RSP) | O2_G(RBP));
    if (mem && o.op < IR_K_FIRST) {
        v.touch |= A;
        if (gst && (t & O2_G(o.r2))) v.leak |= A;                      // the address itself is stored
    } else if (o.op == IR_REP_MOVSB || o.op == IR_REP_STOSB || o.op == IR_X87) {
        v.touch |= A; v.rold |= gd;
        if (o.op == IR_REP_STOSB && (t & O2_G(RAX))) v.leak |= A;
    } else if (o.op == IR_VEX) {
        uint32_t ad = 0u;
        if (o.aux & VX_MEM) { ad = O2_G(o.r2); if (o.aux & VX_IDX) ad |= O2_G(VX_AUX_S2(o.aux)); }
        v.touch |= A;
        if (t & ~ad) v.leak |= A;
    } else if (o.op == IR_RET) {
        // the frame is gone
    } else if (o2_du(o).prop & O2P_PURE) {
        if (p.def & ~(0xFFFFu | O2_FLAGS)) v.leak |= A; else v.rold |= gd;
    } else {
        v.touch |= A; v.leak |= A; v.rold |= gd;                       // calls, PUSH, anything else
    }
    return v;
}

// Phase 8 of the frame-slot stage: the moves of split slots go between the ops (stay: the slots without any).
// (A function of its own because the stage as one piece got device code in which the moves were lost, at -O3
// only: docs/amd-toolchain.md.)
#define O2S_UR(x, j) W[O2S_REG + ((((x) >> (j)) & 1u) ? (32u + (j)) : (j))]
#define O2S_EACH(mask, ...) do { uint32_t m_ = (mask); while (m_) { uint32_t j = 0; while (!((m_ >> j) & 1u)) j++; m_ &= ~(1u << j); __VA_ARGS__; } } while (0)
template <class SY>
__device__ __noinline__ void o2s_lay_moves(SY& sy, IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ L, O2Pre* __restrict__ P,
                                           uint32_t* __restrict__ S, uint32_t* __restrict__ F, const uint32_t* __restrict__ W,
                                           uint32_t l_s, uint32_t l_e, uint32_t stay, uint32_t w8, uint32_t w2, uint32_t w1, bool fp = false) {   // fp: XMM registers, w2: the slots of 16 bytes, w1: VX_LEGACY or 0
    #define O2S_E(i)  S[O2S_W * (i)]
    #define O2S_LO(i) S[O2S_W * (i) + 1u]
    #define O2S_HI(i) S[O2S_W * (i) + 2u]
    #define O2S_T(i)  S[O2S_W * (i) + 3u]
    #define O2S_X(i)  S[O2S_W * (i) + 4u]
    #define O2S_KW(i) S[O2S_W * (i) + 6u]
    #define O2S_D(i)  ((O2S_KW(i) >> 10) & 7u)
    #define O2S_FALLS(i) (!(P[i].nx & O2_NX_STOP) && (i) + 1u < n)
    // ---- phase 8: the moves ----
    // In front of op s: the moves of the edge from op s - 1, then the label of s, then (s a JMP) the
    // moves of its jump, then the op. Every chunk lays its stretch of the ops out again, each as close to its old
    // place as the moves allow. First the masks: E / LO = stores / loads of the fall-through edge,
    // M / KW = those of the jump, and in HI / P[].def which of the loads belong to a unit with a call
    // (X[s - 1] and X[s] stay for the others).
    for (uint32_t i = l_s; i < l_e; i++) {
        uint32_t fs = 0u, fl = 0u, js = 0u, jl = 0u, jx = 0u;
        if (i > 0u && O2S_FALLS(i - 1u)) o2s_moves(S, i - 1u, i, stay, fs, fl);
        const uint32_t bt = P[i].nx & O2_NX_OUT;
        if (ops[i].op == IR_JMP && bt && bt != O2_NX_OUT) { o2s_moves(S, i, bt - 1u, stay, js, jl); jx = O2S_X(bt - 1u); }
        const uint32_t xp = (i > 0u) ? O2S_X(i - 1u) : 0u, xi = O2S_X(i);
        uint32_t a = 0u;
        O2S_EACH(fs, if (O2S_UR(xp, j) != 0xFFu) a |= 1u << j); fs = a; a = 0u;
        O2S_EACH(fl, if (O2S_UR(xi, j) != 0xFFu) a |= 1u << j); fl = a; a = 0u;
        O2S_EACH(js, if (O2S_UR(xi, j) != 0xFFu) a |= 1u << j); js = a; a = 0u;
        O2S_EACH(jl, if (O2S_UR(jx, j) != 0xFFu) a |= 1u << j); jl = a;
        // (nobody but this chunk reads these: P is computed anew after this stage, but its `nx` is
        //  still read by the chunk behind)
        L[i] = 0u; P[i].use = fs; P[i].def = fl; O2S_E(i) = js; L[i] = jl;
        if (js | jl) atomicOr(&O2S_KW(i), 0x2000u);
    }
    sy.sync();
    // from here on nobody needs T, LO, HI, M: T = the new place of the label of op i, LO = jx
    uint32_t rem = (l_e == n && l_s < n && ops[n - 1u].op == IR_NOP) ? 1u : 0u;   // (no label moves to the end of the array)
    for (uint32_t i = l_s; i < l_e; i++) {
        const uint32_t bt = P[i].nx & O2_NX_OUT;
        O2S_LO(i) = (O2S_KW(i) & 0x2000u) ? O2S_X(bt - 1u) : 0u;
        rem += (uint32_t)__popc(P[i].use) + __popc(P[i].def) + __popc(O2S_E(i)) + __popc(L[i]) + (ops[i].op != IR_NOP ? 1u : 0u);
    }
    uint32_t q = l_s;
    for (uint32_t i = l_s; i < l_e; i++) {
        const uint32_t f = (uint32_t)__popc(P[i].use) + __popc(P[i].def), g = (uint32_t)__popc(O2S_E(i)) + __popc(L[i]);
        const uint32_t sz = f + g + (ops[i].op != IR_NOP ? 1u : 0u);
        if (sz) {
            uint32_t at = (i + 1u > sz) ? (i + 1u - sz) : 0u;   // the op itself stays where it is
            if (at < q) at = q;
            if (at > l_e - rem) at = l_e - rem;
            O2S_T(i) = at + f; q = at + sz; rem -= sz;
        } else O2S_T(i) = q;
    }
    sy.sync();
    // jump targets, then the ops: those that go up in the array from the last one, then the others
    for (uint32_t i = l_s; i < l_e; i++) {
        if ((ops[i].op == IR_JMP || ops[i].op == IR_JCC) && (uint32_t)ops[i].imm < n) {
            const uint32_t t = (uint32_t)ops[i].imm, nt = O2S_T(t);
            // (the mark of an unlikely arm is the target itself, see ir_cold_mark: it goes along)
            if (!(ops[i].op == IR_JCC && ops[i].r1 == IR_CC_JTAB) && ops[i].aux == (IR_COLD_MAGIC | t)) ops[i].aux = IR_COLD_MAGIC | nt;
            ops[i].imm = (uint64_t)nt;
        }
        ops[i].flags &= (uint8_t)~9u;
    }
    #define O2S_NP(i) (O2S_T(i) + (uint32_t)__popc(O2S_E(i)) + (uint32_t)__popc(L[i]))
    for (uint32_t i = l_e; i-- > l_s;) {
        if (ops[i].op == IR_NOP) { O2S_HI(i) = 0u; continue; }
        O2S_HI(i) = 1u;
    }
    for (uint32_t i = l_e; i-- > l_s;) {
        if (!O2S_HI(i)) continue;
        const uint32_t t = O2S_NP(i);
        if (t > i) { ops[t] = ops[i]; F[t] = F[i]; ops[i] = IrOp{IR_NOP, 0, 0, 0, 0u, 0ull}; }
    }
    for (uint32_t i = l_s; i < l_e; i++) {
        if (!O2S_HI(i)) continue;
        const uint32_t t = O2S_NP(i);
        if (t < i) { ops[t] = ops[i]; F[t] = F[i]; ops[i] = IrOp{IR_NOP, 0, 0, 0, 0u, 0ull}; }
    }
    const int32_t* const disp = (const int32_t*)(W + O2S_DISP);
    for (uint32_t i = l_s; i < l_e; i++) {
        const uint32_t fs = P[i].use, fl = P[i].def, js = O2S_E(i), jl = L[i];
        if ((fs | fl | js | jl) == 0u) continue;
        const uint32_t xp = (i > 0u) ? O2S_X(i - 1u) : 0u, xi = O2S_X(i), jx = O2S_LO(i);
        // (what the fact word says about the place: that of the op these moves stand in front of)
        const uint32_t place = (O2S_HI(i) ? F[O2S_NP(i)] : 0u) & IRF_PLACE_MASK;
        uint32_t w = O2S_T(i) - (uint32_t)__popc(fs) - (uint32_t)__popc(fl);
        for (uint32_t k = 0; k < 4u; k++) {
            const uint32_t mk = (k == 0u) ? fs : (k == 1u) ? fl : (k == 2u) ? js : jl;
            const uint32_t x = (k == 0u) ? xp : (k == 3u) ? jx : xi;
            O2S_EACH(mk, {
                const uint8_t r = (uint8_t)O2S_UR(x, j);
                const uint64_t d = (uint64_t)(int64_t)disp[j];
                const uint32_t w32 = fp ? (W[O2S_W1] >> j) & 1u : 0u, sz = ((w8 >> j) & 1u) ? 0u : w32 ? 2u : ((w2 >> j) & 1u) ? 2u : (!fp && ((w1 >> j) & 1u)) ? 3u : 1u;
                if (fp && sz == 2u) ops[w] = (k & 1u) ? IrOp{IR_VEX, r, RBP, 0, vec_mk_aux(VI_VMOVUPS_LD, w32, 0u, 0u, 0u, true) | (w32 ? VX_YMM : w1), d} : IrOp{IR_VEX, 0, RBP, 0, vec_mk_aux(VI_VMOVUPS_ST, w32, r, 0u, 0u, true) | (w32 ? VX_YMM : w1), d};
                else if (fp) ops[w] = (k & 1u) ? IrOp{(uint8_t)(sz == 0u ? IR_MOVSD_XM : IR_MOVSS_XM), r, RBP, 0, 0u, d} : IrOp{(uint8_t)(sz == 0u ? IR_MOVSD_MX : IR_MOVSS_MX), RBP, r, 0, 0u, d};
                else if (k & 1u) ops[w] = IrOp{(uint8_t)(sz == 0u ? IR_MOV_RM64 : sz == 1u ? IR_MOV_RM32 : sz == 2u ? IR_MOVZX_RM16 : IR_MOVZX_RM8), r, RBP, 0, 0u, d};
                else        ops[w] = IrOp{(uint8_t)(sz == 0u ? IR_MOV_MR64 : sz == 1u ? IR_MOV_MR32 : sz == 2u ? IR_MOV_MR16 : IR_MOV_MR8), RBP, r, 0, 0u, d};
                F[w] = place | (IRF_C_ANY << IRF_CLS_SHIFT);
                w++;
            });
        }
    }
    #undef O2S_NP
    sy.sync();
    for (uint32_t i = l_s; i < l_e; i++)
        if (ops[i].op == IR_JMP || ops[i].op == IR_JCC) {
            const uint32_t t = (uint32_t)ops[i].imm;
            if (t < n) o2_mark_target(ops, t, !(t > i && t - i <= 8u));
        }
    sy.sync();
    #undef O2S_E
    #undef O2S_LO
    #undef O2S_HI
    #undef O2S_T
    #undef O2S_X
    #undef O2S_KW
    #undef O2S_D
    #undef O2S_FALLS
}

// Returns true (in every chunk alike) when it changed the function.
// passes: bit 12 = this stage, bit 13 = flow-sensitive address escapes (off: a slot whose address is
// taken anywhere is left alone), bit 14 = may claim callee-saved registers the function does not use
// yet, bit 15 = honour IR_FRAME_KILL markers.
template <class SY>
__device__ __noinline__ bool o2_slot_stage(SY& sy, uint32_t lane, IrOp* __restrict__ ops, uint32_t n,
                                     uint32_t* __restrict__ L, O2Pre* __restrict__ P, uint32_t* __restrict__ S,
                                     IrFuncMeta* fm, uint32_t passes, uint32_t c_s, uint32_t c_e, uint32_t* __restrict__ W,
                                     uint32_t batch, uint32_t passes2,
                                     uint32_t* __restrict__ F = nullptr) {   // step 3: front-end facts, or null
    const uint32_t cap = (n < O2S_CELLS) ? n : O2S_CELLS;
    // Debug aid (-DGPUCC_O2S_DIAG): how far the stage got is added to the frame size, shifted left by
    // 20 bits, so that it shows in the disassembly of the prologue. Not for code that is run.
#ifdef GPUCC_O2S_DIAG
    #define O2S_DIAG(code) do { if (lane == 0u) for (uint32_t q_ = 0; q_ < 8u && q_ < c_e; q_++) \
        if (ops[q_].op == IR_PROLOGUE_SUB_RSP) { ops[q_].imm += (uint64_t)(code) << 20; break; } } while (0)
#else
    #define O2S_DIAG(code) ((void)0)
#endif
    #define O2S_E(i)  S[O2S_W * (i)]
    #define O2S_LO(i) S[O2S_W * (i) + 1u]
    #define O2S_HI(i) S[O2S_W * (i) + 2u]
    #define O2S_T(i)  S[O2S_W * (i) + 3u]
    #define O2S_X(i)  S[O2S_W * (i) + 4u]
    #define O2S_M(i)  S[O2S_W * (i) + 5u]
    #define O2S_KW(i) S[O2S_W * (i) + 6u]           // bits 0-7 kind, 8-9 the edges a slot may change on, 10-12 loop depth, 13 op has moves of its jump, 16-31 R
    #define O2S_D(i)  ((O2S_KW(i) >> 10) & 7u)
    #define O2S_K(i)  (S[O2S_W * (i) + 6u] & 0xFFu)
    #define O2S_LV(i) (O2S_LO(i) | O2S_HI(i))
    #define O2S_FALLS(i) (!(P[i].nx & O2_NX_STOP) && (i) + 1u < n)

    const bool flow = (passes & 8192u) != 0u;
    const bool may_split = flow && F != nullptr && (passes2 & O2B_SPLIT) != 0u;

    // ---- phase 0: the frame cells this function touches ----
    for (uint32_t i = c_s; i < c_e; i++) { O2S_E(i) = 0u; O2S_LO(i) = 0u; O2S_HI(i) = 0u; O2S_T(i) = 0u; }
    if (lane == 0u) W[O2S_NC] = 0u;   // (the driver reads it to see whether there may be more slots)
    sy.sync();
    // The table has a row per op, so that a large array in a short function would push the locals behind it out of
    // the table. There the table leaves out the parts of the frame that no access names: CL = the 64-byte
    // pages in use (up to 128 KB), REG = pages in use before each word of CL.
    const bool paged = n < 1024u;
    if (paged) {
        if (lane == 0u) for (uint32_t q = 0; q < 64u; q++) W[O2S_CL + q] = 0u;
        sy.sync();
        for (uint32_t i = c_s; i < c_e; i++) {
            const IrOp o = ops[i];
            if (!ir_is_mem_op(o.op) || (o.r1 != RBP && o.r2 != RBP) || (int32_t)(int64_t)o.imm >= 0) continue;
            const uint32_t k = (uint32_t)(-(int32_t)(int64_t)o.imm - 1) >> 2;
            for (uint32_t x = k ? k - 1u : 0u; x <= k; x++) if (x < 32768u) atomicOr(&W[O2S_CL + (x >> 9)], 1u << ((x >> 4) & 31u));
        }
        sy.sync();
        if (lane == 0u) { uint32_t r = 0u; for (uint32_t q = 0; q < 64u; q++) { W[O2S_REG + q] = r; r += (uint32_t)__popc(W[O2S_CL + q]); } }
        sy.sync();
    }
    #define O2S_CK(k)   (paged ? o2s_cell_row(W, (k)) : (k))
    #define O2S_CELL(c) (paged ? o2s_row_cell(W, (c)) : (c))
    uint32_t my_bad = 0u, my_nokill = 0u;
    const bool narrow = (passes & 524288u) != 0u;   // byte and word scalars are slots too
    // Loop depth of every op, for the weights: an access inside a loop counts 4x per level (up to 4
    // levels). A backward branch from b to t puts [t, b] one level deeper: +1 at t, -1 behind b in the
    // (still unused) LO word, then a running sum over the function; W carries the sums across chunks.
    // (only for the first batch: the later ones pick among what is left, where plain counts will do)
    // step 3 (docs/facts.md): with the front-end facts the weight of an access comes from its fact word
    // instead: 4x per loop level of the source (up to 4 levels), and nothing at all on a path the source
    // marks cold - a slot that is only touched there stays in the frame and holds no register. In every
    // batch, since it costs nothing to compute.
    const bool factw = F != nullptr && (passes2 & O2B_FACTW) != 0u && (passes2 & O2B_LOOPW) != 0u;
    const bool factc = F != nullptr && (passes2 & O2B_FACTW_COLD) != 0u;
    const bool loopw = (passes2 & O2B_LOOPW) != 0u && batch == 0u && !factw;
    uint32_t depth = 0u;
    if (loopw) {
        for (uint32_t i = c_s; i < c_e; i++) {
            const uint32_t bt = P[i].nx & O2_NX_OUT;
            if (bt && bt != O2_NX_OUT && bt - 1u <= i && !o2_is_dispatch(ops[i], F, i)) {
                atomicAdd(&O2S_LO(bt - 1u), 1u);
                if (i + 1u < n) atomicAdd(&O2S_LO(i + 1u), 0xFFFFFFFFu);
            }
        }
        sy.sync();
        uint32_t sum = 0u;
        for (uint32_t i = c_s; i < c_e; i++) sum += O2S_LO(i);
        W[O2S_SSA + (lane & 31u)] = sum;
        sy.sync();
        for (uint32_t l = 0; l < (lane & 31u); l++) depth += W[O2S_SSA + l];
    }
    // Splitting asks for the loop depth of every op, again from the backward jumps: `do { } while (0)` is a
    // loop in the source's depth. One loop per target, up to its last backward jump; jumps from code
    // the source marks cold do not count (it stands behind the function). KW holds it, bits 10-12.
    if (may_split) {
        for (uint32_t i = c_s; i < c_e; i++) { O2S_X(i) = 0u; O2S_M(i) = 0u; }
        sy.sync();
        for (uint32_t i = c_s; i < c_e; i++) {
            const uint32_t bt = P[i].nx & O2_NX_OUT;
            if (bt && bt != O2_NX_OUT && bt - 1u <= i && !(F[i] & IRF_COLD) && !o2_is_dispatch(ops[i], F, i)) atomicMax(&O2S_X(bt - 1u), i + 1u);
        }
        sy.sync();
        for (uint32_t i = c_s; i < c_e; i++) {
            const uint32_t b = O2S_X(i);
            if (b) { atomicAdd(&O2S_M(i), 1u); if (b < n) atomicAdd(&O2S_M(b), 0xFFFFFFFFu); }
        }
        sy.sync();
        uint32_t d = 0u;
        for (uint32_t i = c_s; i < c_e; i++) d += O2S_M(i);
        W[O2S_SSB + (lane & 31u)] = d;
        sy.sync();
        d = 0u;
        for (uint32_t l = 0; l < (lane & 31u); l++) d += W[O2S_SSB + l];
        for (uint32_t i = c_s; i < c_e; i++) { d += O2S_M(i); O2S_KW(i) = ((d > 7u) ? 7u : d) << 10; }
        sy.sync();
    }
    for (uint32_t i = c_s; i < c_e; i++) {
        const IrOp o = ops[i];
        if (loopw) depth += O2S_LO(i);
        uint32_t wt_i = 1u << (2u * ((depth > 4u) ? 4u : depth));
        if (factw) { const uint32_t f = F[i] & IRF_DEPTH_MASK; wt_i = 1u << (2u * ((f > 4u) ? 4u : f)); }
        if (factc && (F[i] & IRF_COLD)) wt_i = 0u;
        if (o.op == IR_NOP) continue;
        if (o.op == IR_FRAME_KILL) {
            if (o.r1 == 1u) my_nokill = 1u;
            if (o.r1 == 2u) {   // a volatile object: none of its cells is a slot
                const int64_t a = -(int64_t)(int32_t)(int64_t)o.imm, b = a - (int64_t)o.aux;   // rbp - a .. rbp - b
                for (int64_t k = (b > 0) ? (b >> 2) : 0; 4 * k < a && k < 32768; k++) { const uint32_t c = O2S_CK((uint32_t)k); if (c < cap) atomicOr(&S[O2S_W * c], O2S_F_BAD); }
            }
            continue;
        }
        if (!ir_is_mem_op(o.op) || o.op == IR_LEA_IDX || ir_has_idx(o) || (o.flags & 0x30u) != 0u) continue;
        const bool is_st = (o.op == IR_MOV_MR64 || o.op == IR_MOV_MR32 || o.op == IR_MOV_MR16 || o.op == IR_MOV_MR8 ||
                            o.op == IR_MOVSD_MX || o.op == IR_MOVSS_MX);
        if ((is_st ? o.r1 : o.r2) != RBP) continue;
        const int32_t d = (int32_t)(int64_t)o.imm;
        if (d >= 0) continue;
        int32_t w = 8; bool gpr = false;
        switch (o.op) {
            case IR_MOV_RM64: case IR_MOV_MR64: w = 8; gpr = true; break;
            case IR_MOV_RM32: case IR_MOVSXD_RM: case IR_MOV_MR32: w = 4; gpr = true; break;
            case IR_MOVSX_RM16: case IR_MOVZX_RM16: case IR_MOV_MR16: w = 2; break;
            case IR_MOVSX_RM8: case IR_MOVZX_RM8: case IR_MOV_MR8: w = 1; break;
            case IR_MOVSS_XM: case IR_MOVSS_MX: w = 4; break;
            default: w = 8; break;
        }
        if (d + w > 0) { my_bad = 1u; continue; }   // reaches into the saved frame pointer
        if (gpr && (d & 3) == 0) {
            const uint32_t k0 = (uint32_t)(-d - 4) >> 2, k = O2S_CK(k0);
            if (k < cap) {
                atomicOr(&S[O2S_W * k], (w == 8) ? O2S_F_H8 : O2S_F_H4);
                atomicAdd(&S[O2S_W * k + 3u], wt_i);
                if (w == 8) atomicOr(&S[O2S_W * (k - 1u)], O2S_F_TL);
            } else if (w == 8) {
                const uint32_t u = O2S_CK(k0 - 1u);
                if (u < cap) atomicOr(&S[O2S_W * u], O2S_F_BAD);
            }
        } else if (narrow && (w == 1 || w == 2) && (d & 3) == 0 && o.op != IR_MOVSS_XM && o.op != IR_MOVSS_MX) {
            const uint32_t k = O2S_CK((uint32_t)(-d - 4) >> 2);
            if (k < cap) {
                const bool nst = (o.op == IR_MOV_MR8 || o.op == IR_MOV_MR16);
                atomicOr(&S[O2S_W * k], (w == 1) ? (nst ? O2S_F_S1 : O2S_F_L1) : (nst ? O2S_F_S2 : O2S_F_L2));
                atomicAdd(&S[O2S_W * k + 3u], wt_i);
            }
        } else if (narrow && (w == 1 || w == 2)) {
            const uint32_t k = O2S_CK((uint32_t)(-d - 1) >> 2);
            if (k < cap) atomicOr(&S[O2S_W * k], O2S_F_ODD);
        }
        // (any other access - bytes, words, floating point, unaligned - is handled where it happens:
        //  o2s_classify makes it an escape of the slots it overlaps)
    }
    if (sy.any(my_bad != 0u)) { O2S_DIAG(1); return false; }
    const bool use_kill = (passes & 32768u) && !sy.any(my_nokill != 0u);

    // The 32 most used clean slots, most used first (k: rows of the table, see O2S_CELL)
    //: lane 0 walks the table once and keeps the best
    // in the work area, sorted (key = weight << 12 | 4095 - cell).
    if (lane == 0u) {
        uint32_t* const K = W + O2S_WT;
        uint32_t cnt = 0u;
        for (uint32_t k = 0; k < cap; k++) {
            const uint32_t wt = S[O2S_W * k + 3u];
            if (wt == 0u) continue;
            const uint32_t f = S[O2S_W * k];
            // (a cell that is only read and written in bytes / words: a slot if it is ever stored that way)
            if (!(f & (O2S_F_H4 | O2S_F_H8 | O2S_F_S1 | O2S_F_S2)) || (f & (O2S_F_TL | O2S_F_BAD))) continue;
            if (!(f & (O2S_F_H4 | O2S_F_H8)) && (f & O2S_F_ODD)) continue;
            if ((f & O2S_F_H8) && (S[O2S_W * (k - 1u)] & (O2S_F_H4 | O2S_F_H8 | O2S_F_BAD))) continue;
            const uint32_t key = (((wt > 0xFFFFFu) ? 0xFFFFFu : wt) << 12) | (4095u - k);
            if (cnt == 32u && key <= K[31]) continue;
            if (batch) {   // not the slots of an earlier batch again
                const int32_t d = -(int32_t)(4u * O2S_CELL(k) + 4u);
                bool seen = false;
                for (uint32_t q = 0; q < 32u * batch && q < 64u; q++) if ((int32_t)W[O2S_SKIP + q] == d) { seen = true; break; }
                if (seen) continue;
            }
            uint32_t j = (cnt < 32u) ? cnt : 31u;
            while (j > 0u && K[j - 1u] < key) { K[j] = K[j - 1u]; j--; }
            K[j] = key;
            if (cnt < 32u) cnt++;
        }
        uint32_t w8m = 0u, w2m = 0u, w1m = 0u;
        for (uint32_t j = 0; j < cnt; j++) {
            const uint32_t k = 4095u - (K[j] & 4095u);
            ((int32_t*)(W + O2S_DISP))[j] = -(int32_t)(4u * O2S_CELL(k) + 4u);
            K[j] >>= 12;
            const uint32_t f = S[O2S_W * k];
            if (f & O2S_F_H8) w8m |= (1u << j);
            else if (!(f & O2S_F_H4)) { if (f & O2S_F_S2) w2m |= (1u << j); else w1m |= (1u << j); }
        }
        W[O2S_W2] = w2m; W[O2S_W1] = w1m;
        for (uint32_t u = 0; u < 64u; u++) { W[O2S_CL + u] = 0u; W[O2S_SSA + u] = 0u; W[O2S_SSB + u] = 0u; W[O2S_REG + u] = 0xFFu; }
        if (batch < 2u) for (uint32_t j = 0; j < 32u; j++) W[O2S_SKIP + 32u * batch + j] = (j < cnt) ? W[O2S_DISP + j] : 0u;
        W[O2S_NC] = cnt; W[O2S_W8] = w8m;
    }
    sy.sync();
    #undef O2S_CK
    #undef O2S_CELL
    const uint32_t nc = W[O2S_NC], w8 = W[O2S_W8], w2 = W[O2S_W2], w1 = W[O2S_W1];
    if (nc == 0u) { O2S_DIAG(2); return false; }

    const uint32_t all_sl = (nc >= 32u) ? 0xFFFFFFFFu : ((1u << nc) - 1u);
    uint32_t ns = may_split ? 0u : 0xFFFFFFFFu;   // slots that are not split
    uint32_t esc_any = 0u, rej = 0u;              // rej: slots left entirely in memory
    bool split = false;
    uint32_t mvs = 0u;                            // slots that need moves
    // (once; again without the slots for which splitting does not pay)
    for (uint32_t attempt = 0u;; attempt++) {
    // ---- phase 1: classify every op; clear the scratch ----
    uint32_t my_esc = 0u, my_ns = 0u; my_bad = 0u;
#ifdef GPUCC_O2S_DIAG
    uint32_t diag_op = 0u;
#endif
    for (uint32_t i = c_s; i < c_e; i++) {
        uint32_t m = 0u;
        const uint32_t kd = o2s_classify(ops[i], i, W, nc, w8, use_kill, m, narrow, w2, w1);
        if (kd == O2S_BAD) my_bad = 1u;
        if (kd == O2S_ESC) my_esc |= m;
#ifdef GPUCC_O2S_DIAG
        if (kd == O2S_ESC && m == ((nc >= 32u) ? 0xFFFFFFFFu : ((1u << nc) - 1u)) && !diag_op)
            diag_op = 0x800u | ((uint32_t)ops[i].op << 2) | ((ops[i].aux != 0u) ? 2u : 0u) | ((ops[i].r2 == RBP) ? 1u : 0u);
#endif
        if (may_split && kd >= O2S_L64 && kd <= O2S_S32 && !irf_nonvol(F[i])) my_ns |= m;
        // A store narrower than the slot: a move that loads the slot behind it would wait for the store to reach
        // the cache (no forwarding from a part), which costs more than the register saves.
        if (may_split && kd == O2S_ESC && ops[i].r1 == RBP && !ir_has_idx(ops[i])) {
            const uint8_t so = ops[i].op;
            const uint32_t sw = (so == IR_MOV_MR8) ? 1u : (so == IR_MOV_MR16) ? 2u : (so == IR_MOV_MR32 || so == IR_MOVSS_MX) ? 4u : 0u;
            if (sw) my_ns |= m & ((sw < 4u) ? ~((sw == 2u) ? (w2 | w1) : w1) : w8);
        }
        O2S_M(i) = m; O2S_KW(i) = kd | (may_split ? (O2S_KW(i) & 0x1C00u) : 0u);
        O2S_E(i) = 0u; O2S_LO(i) = 0u; O2S_HI(i) = 0u; O2S_T(i) = 0u; O2S_X(i) = 0u;
    }
    if (sy.any(my_bad != 0u)) { O2S_DIAG(3); return false; }
    esc_any = sy.or_all(my_esc);
    if (may_split) ns |= sy.or_all(my_ns);
    split = (esc_any & ~ns) != 0u;
#ifdef GPUCC_O2S_DIAG
    diag_op = sy.max_all(diag_op);
#ifdef GPUCC_O2S_DIAG_ESC
    if (diag_op) { O2S_DIAG(diag_op); return false; }   // which op makes every slot escape
#endif
#endif
    rej = flow ? 0u : esc_any;

    // ---- phase 2: E, forward (with splitting: and R, A, see o2s_prov; A sits in the X word) ----
    if (flow && esc_any) {
        bool again = true; uint32_t iters = 0u;
        while (again && iters < 400u) {
            uint32_t my_ch = 0u;
            for (uint32_t i = c_s; i < c_e; i++) {
                const uint32_t kw = O2S_KW(i), kd = kw & 0xFFu, R = kw >> 16;
                uint32_t e = O2S_E(i);
                if (e == 0u && R == 0u && kd != O2S_ESC) continue;
                const uint32_t nx = P[i].nx, bt = nx & O2_NX_OUT;
                uint32_t A = O2S_X(i);
                O2Prov v{0u, 0u, 0u, 0u, 0u};
                if (kd == O2S_KILL) { e &= ~O2S_M(i); A &= ~O2S_M(i); }
                if (R || (split && kd == O2S_ESC)) v = o2s_prov(ops[i], P[i], kd, O2S_M(i), ns, R, A);
                else if (kd == O2S_ESC) v.leak = O2S_M(i);
                e |= v.leak;
                for (uint32_t k = 0; k < 2u; k++) {
                    uint32_t s;
                    if (k == 0u) { if (!O2S_FALLS(i)) continue; s = i + 1u; }
                    else { if (!bt || bt == O2_NX_OUT) continue; s = bt - 1u; }
                    if (e & ~O2S_E(s)) { atomicOr(&O2S_E(s), e); my_ch = 1u; }
                    const uint32_t ro = v.rold & L[s] & 0xFFFFu, rn = v.rnew & L[s] & 0xFFFFu;
                    if ((ro | rn) == 0u) continue;
                    const uint32_t a = (ro ? A : 0u) | (rn ? v.anew : 0u);
                    if (a == 0u) continue;
                    if (((ro | rn) << 16) & ~O2S_KW(s)) { atomicOr(&O2S_KW(s), (ro | rn) << 16); my_ch = 1u; }
                    if (a & ~O2S_X(s)) { atomicOr(&O2S_X(s), a); my_ch = 1u; }
                }
            }
            again = sy.any(my_ch != 0u);
            iters++;
        }
        if (again) { O2S_DIAG(4); return false; }
        if (split) {
            // The addresses have been followed: what is left of every op is what it touches (O2S_ESC).
            for (uint32_t i = c_s; i < c_e; i++) {
                const uint32_t kw = O2S_KW(i), kd = kw & 0xFFu, R = kw >> 16;
                uint32_t nk = kd;
                const uint32_t di = O2S_D(i);
                if (kd < O2S_L64 || kd > O2S_S32) {
                    uint32_t t = 0u;
                    if (R || kd == O2S_ESC) t = o2s_prov(ops[i], P[i], kd, O2S_M(i), ns, R, O2S_X(i)).touch;
                    if (kd == O2S_ESC) t |= O2S_M(i) & ns;
                    if (t) { nk = O2S_ESC; O2S_M(i) = t; }
                    else if (kd == O2S_ESC) { nk = O2S_NONE; O2S_M(i) = 0u; }
                    if (ops[i].op == IR_LEAVE) { nk = O2S_END; O2S_M(i) = all_sl & ~ns; }
                }
                // edges on which a slot may change its place: bit 8 to the next op, bit 9 the jump
                const uint32_t nx = P[i].nx, bt = nx & O2_NX_OUT;
                if (i >= 8u) {
                    const bool tab = ops[i].op == IR_JTAB || (ops[i].op == IR_JCC && ops[i].r1 == IR_CC_JTAB);
                    if (!tab && O2S_FALLS(i) && !(ops[i + 1u].op == IR_JCC && ops[i + 1u].r1 == IR_CC_JTAB)) {
                        const uint32_t ds = O2S_D(i + 1u);
                        if (di == 0u || di != ds) nk |= 0x100u;
                    }
                    if (ops[i].op == IR_JMP && (ops[i].flags & 0x30u) == 0u && bt && bt != O2_NX_OUT) {
                        const uint32_t ds = O2S_D(bt - 1u);
                        if (di == 0u || di != ds) nk |= 0x200u;
                    }
                }
                O2S_KW(i) = nk | (di << 10); O2S_X(i) = 0u;
            }
            sy.sync();
        }
    }

    // ---- phase 3: lo / hi, backward ----
    {
        bool again = true; uint32_t iters = 0u;
        while (again && iters < 400u) {
            uint32_t my_ch = 0u;
            uint32_t nlo = (c_e < n) ? O2S_LO(c_e) : 0u, nhi = (c_e < n) ? O2S_HI(c_e) : 0u;
            for (uint32_t i = c_e; i-- > c_s;) {
                const uint32_t nx = P[i].nx, kd = O2S_K(i), m = O2S_M(i);
                uint32_t olo = (nx & O2_NX_STOP) ? 0u : nlo, ohi = (nx & O2_NX_STOP) ? 0u : nhi;
                const uint32_t bt = nx & O2_NX_OUT;
                if (bt && bt != O2_NX_OUT) { olo |= O2S_LO(bt - 1u); ohi |= O2S_HI(bt - 1u); }
                const uint32_t e = O2S_E(i);
                switch (kd) {
                    // (core1: a 4-byte slot has no upper half. Counting one as read at an escape made it
                    //  "live" all the way up through every 32-bit store, and the slot was rejected below.)
                    case O2S_L64: case O2S_ESC: nlo = olo | m; nhi = ohi | (m & w8); break;
                    case O2S_L32: nlo = olo | m; nhi = ohi; break;
                    case O2S_S64: case O2S_KILL: nlo = olo & ~m; nhi = ohi & ~m; break;
                    case O2S_S32: nlo = olo & ~m; nhi = ohi; break;
                    case O2S_END: nlo = (olo | e) & ~m; nhi = (ohi | (e & w8)) & ~m; break;
                    default: nlo = olo; nhi = ohi; break;
                }
                if (kd != O2S_END) { nlo |= e; nhi |= (e & w8); }
                if (nlo != O2S_LO(i)) { O2S_LO(i) = nlo; my_ch = 1u; }
                if (nhi != O2S_HI(i)) { O2S_HI(i) = nhi; my_ch = 1u; }
            }
            again = sy.any(my_ch != 0u);
            iters++;
        }
        if (again) { O2S_DIAG(5); return false; }
    }

    // ---- phase 4: T (memory mode), then X (the live range holds a call), both ways ----
    // Both spread along the edges on which the slot is live, so that a connected live range ends up
    // with one answer. X splits each slot into two allocation units: the ranges without a call
    // (unit j, free to use caller-saved registers) and those with one (unit 32 + j).
    // T does not spread over an edge on which a split slot may change its place; X (and U: the range
    // has an access, in the E word, which is done with) spread between places in register mode only.
    {
        const bool esc = flow && esc_any;
        for (uint32_t i = c_s; i < c_e; i++) {
            O2S_T(i) = esc ? (O2S_E(i) | ((O2S_K(i) == O2S_ESC) ? O2S_M(i) : 0u)) : 0u;
            O2S_X(i) = 0u;
        }
        for (uint32_t pass = esc ? 0u : 1u; pass < 2u; pass++) {
            bool again = true;
            if (pass == 1u) {
                sy.sync();
                uint32_t my_x = 0u;
                for (uint32_t i = c_s; i < c_e; i++) {
                    O2S_X(i) = ((P[i].def & O2_CALLER_SAVED) == O2_CALLER_SAVED) ? (O2S_LV(i) & ~O2S_T(i)) : 0u;
                    my_x |= O2S_X(i);
                    if (split) {
                        const uint32_t kd = O2S_K(i);
                        uint32_t u = 0u;
                        if (kd == O2S_L64 || kd == O2S_L32) u = O2S_M(i) & ~O2S_T(i);
                        if (i > 0u && (O2S_K(i - 1u) == O2S_S64 || O2S_K(i - 1u) == O2S_S32)) u |= O2S_M(i - 1u) & O2S_LV(i) & ~O2S_T(i);
                        O2S_E(i) = u;
                    }
                }
                again = sy.any(split || my_x != 0u);
            } else sy.sync();
            uint32_t iters = 0u;
            while (again && iters < 800u) {
                uint32_t my_ch = 0u;
                const bool fwd = (iters & 1u) != 0u;
                for (uint32_t x = c_s; x < c_e; x++) {
                    const uint32_t i = fwd ? x : (c_e - 1u - (x - c_s));
                    const uint32_t nx = P[i].nx, kw = O2S_KW(i), kd = kw & 0xFFu;
                    const uint32_t s1 = O2S_FALLS(i) ? (i + 1u) : 0xFFFFFFFFu;
                    const uint32_t bt = nx & O2_NX_OUT;
                    const uint32_t s2 = (bt && bt != O2_NX_OUT) ? (bt - 1u) : 0xFFFFFFFFu;
                    uint32_t l1 = (s1 != 0xFFFFFFFFu) ? O2S_LV(s1) : 0u;
                    uint32_t l2 = (s2 != 0xFFFFFFFFu) ? O2S_LV(s2) : 0u;
                    if ((l1 | l2) == 0u) continue;   // nothing live after this op
                    uint32_t la = O2S_LV(i);
                    const uint32_t sb = (kd == O2S_S64 || kd == O2S_S32) ? O2S_M(i) : 0u;   // the slot this op stores
                    if (pass == 0u) {
                        if (kw & 0x100u) l1 &= ns | sb;
                        if (kw & 0x200u) l2 &= ns | sb;
                    } else {
                        if (l1) l1 &= ~O2S_T(s1);
                        if (l2) l2 &= ~O2S_T(s2);
                        la &= ~O2S_T(i);
                    }
                    for (uint32_t q = 0u; q < ((pass == 1u && split) ? 2u : 1u); q++) {
                        const uint32_t w = (pass == 0u) ? 3u : (q ? 0u : 4u);
                        uint32_t g = 0u;
                        if (l1) g |= S[O2S_W * s1 + w] & l1;
                        if (l2) g |= S[O2S_W * s2 + w] & l2;
                        uint32_t my = S[O2S_W * i + w];
                        const uint32_t need = g & la & ~sb & ~my;
                        if (need) { atomicOr(&S[O2S_W * i + w], need); my |= need; my_ch = 1u; }
                        // the answer for each slot after this op: that of the value it stores, else the one before it
                        const uint32_t out = (my & la & ~sb) | (g & sb);
                        if (out) {
                            if (l1) { const uint32_t nd = out & l1 & ~S[O2S_W * s1 + w]; if (nd) { atomicOr(&S[O2S_W * s1 + w], nd); my_ch = 1u; } }
                            if (l2) { const uint32_t nd = out & l2 & ~S[O2S_W * s2 + w]; if (nd) { atomicOr(&S[O2S_W * s2 + w], nd); my_ch = 1u; } }
                        }
                    }
                }
                again = sy.any(my_ch != 0u);
                iters++;
            }
            if (again) { O2S_DIAG(6); return false; }
        }
    }
    if (!split) { mvs = 0u; break; }
    // a register range nobody accesses is one in memory
    for (uint32_t i = c_s; i < c_e; i++) O2S_T(i) |= O2S_LV(i) & ~O2S_E(i) & ~ns & esc_any;
    if (lane == 0u) for (uint32_t j = 0; j < 32u; j++) W[O2S_BEN + j] = 0u;
    sy.sync();
    // Does it pay? (4x per loop level, as for the weights above)
    {
        uint32_t my_tr = 0u;
        #ifndef O2S_MVW
        #define O2S_MVW 2u   // a move weighs as much as this many accesses: the accesses may lie on another path
        #endif
        #define O2S_WTF(d) (1u << (2u * (((d) > 4u) ? 4u : (d))))
        for (uint32_t i = c_s; i < c_e; i++) {
            const uint32_t kd = O2S_K(i), di = O2S_D(i);
            const bool cold = factc && (F[i] & IRF_COLD);
            uint32_t got = 0u;
            if (kd == O2S_L64 || kd == O2S_L32) got = O2S_M(i) & ~O2S_T(i);
            else if ((kd == O2S_S64 || kd == O2S_S32) && i + 1u < n) got = O2S_M(i) & ~(O2S_T(i + 1u) & O2S_LV(i + 1u));
            got &= esc_any & ~ns;
            if (!cold) O2S_EACH(got, atomicAdd(&W[O2S_BEN + j], O2S_WTF(di)));
            uint32_t st = 0u, ld = 0u;
            for (uint32_t k = 0; k < 2u; k++) {
                uint32_t s;
                if (k == 0u) { if (!O2S_FALLS(i)) continue; s = i + 1u; }
                else { if (ops[i].op != IR_JMP) continue; const uint32_t bt = P[i].nx & O2_NX_OUT; if (!bt || bt == O2_NX_OUT) continue; s = bt - 1u; }
                o2s_moves(S, i, s, ns, st, ld);
                const uint32_t mv = st | ld, ds = O2S_D(s);
                my_tr |= mv;
                if (!(factc && ((F[i] | F[s]) & IRF_COLD))) O2S_EACH(mv, atomicAdd(&W[O2S_BEN + j], 0u - O2S_MVW * O2S_WTF((ds < di) ? ds : di)));
            }
        }
        const uint32_t tr = sy.or_all(my_tr);
        mvs = tr;
        uint32_t my_no = 0u;
        if (lane == 0u) O2S_EACH(tr, if ((int32_t)W[O2S_BEN + j] <= 0) my_no |= 1u << j);
        const uint32_t no = sy.or_all(my_no);
        if (no == 0u) break;
        ns |= (attempt >= 2u) ? 0xFFFFFFFFu : no;
    }
    }

    // ---- phase 5: clashes ----
    // (gathered in the work area: every chunk ORs its findings into the unit's words)
    #define O2S_OR(idx, bits) do { const uint32_t b_ = (bits); if (b_ & ~W[idx]) atomicOr(&W[idx], b_); } while (0)
    uint32_t my_rej = 0u, my_has_a = 0u, my_has_b = 0u;
    for (uint32_t i = c_s; i < c_e; i++) {
        // P still describes the ops: nothing was changed since the liveness run of this round
        const O2Pre p = P[i];
        const uint32_t kd = O2S_K(i);
        const uint32_t D = p.def & 0xFFFFu;
        if (split) {
            // a move into a register on an edge from this op writes it in front of op s
            for (uint32_t k = 0; k < 2u; k++) {
                uint32_t s, ms, ml;
                if (k == 0u) { if (!O2S_FALLS(i)) continue; s = i + 1u; }
                else { if (ops[i].op != IR_JMP) continue; const uint32_t t = p.nx & O2_NX_OUT; if (!t || t == O2_NX_OUT) continue; s = t - 1u; }
                o2s_moves(S, i, s, ns, ms, ml);
                if (ml == 0u) continue;
                const uint32_t sr = O2S_LV(s) & ~O2S_T(s), xs = O2S_X(s);
                O2S_EACH(ml, {
                    const uint32_t b = 1u << j; const uint32_t u = (xs & b) ? (32u + j) : j;
                    if (u >= 32u) my_has_b |= b; else my_has_a |= b;
                    O2S_OR(O2S_CL + u, L[s] & 0xFFFFu);
                    O2S_OR(O2S_SSA + u, sr & ~b & ~xs);
                    O2S_OR(O2S_SSB + u, sr & ~b & xs);
                });
            }
        }
        if (D == 0u && kd == O2S_NONE) continue;
        const uint32_t s1 = (!(p.nx & O2_NX_STOP) && i + 1u < n) ? (i + 1u) : 0xFFFFFFFFu;
        const uint32_t bt = p.nx & O2_NX_OUT;
        const uint32_t s2 = (bt && bt != O2_NX_OUT) ? (bt - 1u) : 0xFFFFFFFFu;
        uint32_t so_lo = 0u, so_hi = 0u, st = 0u, sx = 0u;
        if (s1 != 0xFFFFFFFFu) { const uint32_t l = O2S_LO(s1) | O2S_HI(s1); so_lo |= O2S_LO(s1); so_hi |= O2S_HI(s1); st |= O2S_T(s1) & l; sx |= O2S_X(s1) & l; }
        if (s2 != 0xFFFFFFFFu) { const uint32_t l = O2S_LO(s2) | O2S_HI(s2); so_lo |= O2S_LO(s2); so_hi |= O2S_HI(s2); st |= O2S_T(s2) & l; sx |= O2S_X(s2) & l; }
        // behind this op (in front of the moves on its edges) a slot it does not store is where it was before
        if (split) {
            const uint32_t keep = O2S_LV(i) & ~((kd == O2S_S64 || kd == O2S_S32) ? O2S_M(i) : 0u);
            st = (O2S_T(i) & keep) | (st & ~keep); sx = (O2S_X(i) & ~O2S_T(i) & keep) | (sx & ~keep);
        }
        const uint32_t so_r = (so_lo | so_hi) & ~st;   // slots live after this op, in register mode
        uint32_t excl = 0u;
        if (kd == O2S_L64 || kd == O2S_L32) {
            const uint32_t b = O2S_M(i); uint32_t j = 0; while (!((b >> j) & 1u)) j++;
            if (!(O2S_T(i) & b)) {
                const uint32_t u = (O2S_X(i) & b) ? (32u + j) : j;
                if (u >= 32u) my_has_b |= b; else my_has_a |= b;
                O2S_OR(O2S_CL + u, O2_G(ops[i].r1) << 16);
                // loading the slot into its own register keeps both: a 32-bit load rewrites the upper half,
                // a byte / word load everything above (which only a byte / word slot does not need)
                const uint8_t lop = ops[i].op;
                const bool n1 = (lop == IR_MOVZX_RM8 || lop == IR_MOVSX_RM8), n2 = (lop == IR_MOVZX_RM16 || lop == IR_MOVSX_RM16);
                if ((kd == O2S_L64 || !(so_hi & b)) && (!n1 || ((w1 >> j) & 1u)) && (!n2 || ((w2 >> j) & 1u))) excl = b;
            }
        } else if (kd == O2S_S64 || kd == O2S_S32) {
            const uint32_t b = O2S_M(i); uint32_t j = 0; while (!((b >> j) & 1u)) j++;
            if (kd == O2S_S32 && (so_hi & b)) my_rej |= b;   // the old upper half is still read: not a plain scalar
            if (!(st & b) && ((so_lo | so_hi) & b)) {
                const uint32_t u = (sx & b) ? (32u + j) : j;
                const uint8_t src = ops[i].r2;
                uint32_t rout = (s1 != 0xFFFFFFFFu) ? L[s1] : 0u;   // (a store neither branches nor stops)
                if (i + 1u >= n) rout = O2_ALL;
                if (u >= 32u) my_has_b |= b; else my_has_a |= b;
                O2S_OR(O2S_CL + u, (O2_G(src) << 16) | (rout & 0xFFFFu & ~O2_G(src)));
                O2S_OR(O2S_SSA + u, so_r & ~b & ~sx);
                O2S_OR(O2S_SSB + u, so_r & ~b & sx);
            }
        }
        if (D) {
            uint32_t m = so_r & ~excl;
            while (m) { uint32_t j = 0; while (!((m >> j) & 1u)) j++; m &= ~(1u << j); O2S_OR(O2S_CL + (((sx >> j) & 1u) ? (32u + j) : j), D); }
        }
    }
    if (c_s == 0u && c_e > 0u) {
        const uint32_t ein = (O2S_LO(0u) | O2S_HI(0u)) & ~O2S_T(0u), ex = O2S_X(0u);
        uint32_t m = ein;
        while (m) {
            uint32_t j = 0; while (!((m >> j) & 1u)) j++; m &= ~(1u << j);
            const uint32_t u = ((ex >> j) & 1u) ? (32u + j) : j;
            O2S_OR(O2S_CL + u, L[0] & 0xFFFFu);
            O2S_OR(O2S_SSA + u, ein & ~(1u << j) & ~ex);
            O2S_OR(O2S_SSB + u, ein & ~(1u << j) & ex);
        }
    }
    rej |= sy.or_all(my_rej);
    const uint32_t has_a = sy.or_all(my_has_a) & ~rej, has_b = sy.or_all(my_has_b) & ~rej;
    const uint32_t has = has_a | has_b;
    #undef O2S_OR

    // ---- phase 6: registers (lane 0) ----
    uint32_t n_asg = 0u;
    if (lane == 0u) {
        static const uint8_t CSR[5] = {RBX, R12, R13, R14, R15};
        uint32_t* const cl = W + O2S_CL; uint32_t* const ssa = W + O2S_SSA; uint32_t* const ssb = W + O2S_SSB;
        uint32_t* const reg = W + O2S_REG;
        // make the clash relation symmetric
        for (uint32_t u = 0; u < 64u; u++) {
            const uint32_t j = u & 31u;
            if (j >= nc) continue;
            uint32_t m = ssa[u];
            while (m) { uint32_t k = 0; while (!((m >> k) & 1u)) k++; m &= ~(1u << k); if (u < 32u) ssa[k] |= (1u << j); else ssb[k] |= (1u << j); }
            m = ssb[u];
            while (m) { uint32_t k = 0; while (!((m >> k) & 1u)) k++; m &= ~(1u << k); if (u < 32u) ssa[32u + k] |= (1u << j); else ssb[32u + k] |= (1u << j); }
        }
        uint32_t pro = 0u;   // index + 1 of the frame allocation
        for (uint32_t i = 0; i < c_e && i < 8u; i++) if (ops[i].op == IR_PROLOGUE_SUB_RSP) { pro = i + 1u; break; }
        const uint32_t old_mask = fm ? (uint32_t)fm->used_callee_mask : 0u;
        const bool may_claim = fm != nullptr && pro != 0u && (passes & 16384u);
        uint32_t saved = 0u;   // callee-saved registers the function saves, as a register set
        for (int r = 0; r < 5; r++) if ((old_mask >> r) & 1u) saved |= O2_G(CSR[r]);
        // Most used first. A split slot counts with what splitting saves, not with the accesses that stay in
        // memory, and it takes a new callee-saved register (a save and a restore) only for a good deal more.
        uint32_t done = 0u;
        for (uint32_t turn = 0; turn < nc; turn++) {
            uint32_t j = 0u, eff = 0u; bool have = false;
            for (uint32_t k = 0; k < nc; k++) {
                if ((done >> k) & 1u) continue;
                const uint32_t w = ((mvs >> k) & 1u) ? W[O2S_BEN + k] : W[O2S_WT + k];
                if (!have || w > eff) { have = true; j = k; eff = w; }
            }
            done |= 1u << j;
            for (uint32_t half = 0; half < 2u; half++) {
                // (the ranges with a call first: they compete for the few callee-saved registers)
                const uint32_t u = half ? j : (32u + j);
                if (!(((half ? has_a : has_b) >> j) & 1u)) continue;
                uint32_t busy = cl[u] & 0xFFFFu;
                uint32_t m = ssa[u];
                while (m) { uint32_t k = 0; while (!((m >> k) & 1u)) k++; m &= ~(1u << k); if (reg[k] != 0xFFu) busy |= O2_G(reg[k]); }
                m = ssb[u];
                while (m) { uint32_t k = 0; while (!((m >> k) & 1u)) k++; m &= ~(1u << k); if (reg[32u + k] != 0xFFu) busy |= O2_G(reg[32u + k]); }
                const uint32_t avail = 0xFFFFu & ~(O2_G(RSP) | O2_G(RBP)) & ~busy;
                const uint32_t hint = cl[u] >> 16;
                uint32_t pick = avail & hint & (O2_CALLER_SAVED | saved);
                if (!pick) {
                    static const uint8_t pref[9] = {R8, R9, R10, R11, RSI, RDI, RDX, RCX, RAX};
                    for (int c = 0; c < 9; c++) if (avail & O2_G(pref[c])) { pick = O2_G(pref[c]); break; }
                }
                if (!pick) pick = avail & saved;
                if (!pick && may_claim && eff >= (((mvs >> j) & 1u) ? 6u : 3u)) {
                    pick = avail & O2_CALLEE_SAVED & ~saved;
                    if (pick) { pick &= (0u - pick); saved |= pick; }
                }
                if (!pick) continue;
                uint32_t r = 0; while (!((pick >> r) & 1u)) r++;
                reg[u] = r;
                n_asg++;
            }
        }
        uint32_t new_mask = 0u;
        for (int r = 0; r < 5; r++) if (saved & O2_G(CSR[r])) new_mask |= (1u << r);
        if (new_mask != old_mask) {
            // grow the save area (see Step 2C of opt_regalloc_warp for the layout)
            const uint32_t i = pro - 1u;
            const uint32_t old_bytes = ((uint32_t)__popc(old_mask) * 8u + 15u) & ~15u;
            const uint32_t new_bytes = ((uint32_t)__popc(new_mask) * 8u + 15u) & ~15u;
            const uint32_t orig = (uint32_t)ops[i].imm - old_bytes;
            ops[i].imm = orig + new_bytes;
            fm->callee_save_base = -(int32_t)(orig + 8u);
            fm->used_callee_mask = (uint8_t)new_mask;
        }
    }
    sy.sync();

    // ---- room for the moves (see phase 8) ----
    bool moves = false;
    uint32_t l_s = c_s, l_e = c_e;   // the ops this chunk lays out in phase 8
    if (split) {
        // (stretches of a chunk, the last one with the rest; longer ones if some stretch is too full)
        uint32_t len = (((n + 31u) >> 5) < 192u) ? 192u : ((n + 31u) >> 5);
        for (;; len *= 4u) {
            const uint32_t nl = (n / len) ? (n / len) : 1u;
            l_s = (lane < nl) ? lane * len : n;
            l_e = (lane + 1u < nl) ? l_s + len : n;
            uint32_t my_mv = 0u, cnt = (l_e == n && l_s < n && ops[n - 1u].op == IR_NOP) ? 1u : 0u;
            for (uint32_t i = l_s; i < l_e; i++) {
                if (ops[i].op != IR_NOP) cnt++;
                uint32_t ms = 0u, ml = 0u;
                if (i > 0u && O2S_FALLS(i - 1u)) {
                    o2s_moves(S, i - 1u, i, ns | rej, ms, ml);
                    O2S_EACH(ms, if (O2S_UR(O2S_X(i - 1u), j) != 0xFFu) { cnt++; my_mv |= 1u << j; });
                    O2S_EACH(ml, if (O2S_UR(O2S_X(i), j) != 0xFFu) { cnt++; my_mv |= 1u << j; });
                }
                const uint32_t bt = P[i].nx & O2_NX_OUT;
                if (ops[i].op == IR_JMP && bt && bt != O2_NX_OUT) {
                    o2s_moves(S, i, bt - 1u, ns | rej, ms, ml);
                    O2S_EACH(ms, if (O2S_UR(O2S_X(i), j) != 0xFFu) { cnt++; my_mv |= 1u << j; });
                    O2S_EACH(ml, if (O2S_UR(O2S_X(bt - 1u), j) != 0xFFu) { cnt++; my_mv |= 1u << j; });
                }
            }
            const uint32_t mv = sy.or_all(my_mv);
            moves = mv != 0u;
            if (!moves || !sy.any(cnt > l_e - l_s)) break;
            if (nl > 1u) continue;
            if (lane == 0u) O2S_EACH(mv, W[O2S_REG + j] = 0xFFu; W[O2S_REG + 32u + j] = 0xFFu);
            sy.sync();
            moves = false;
            break;
        }
    }

    // ---- phase 7: rewrite ----
    uint32_t my_chg = 0u;
    for (uint32_t i = c_s; i < c_e; i++) {
        const uint32_t kd = O2S_K(i);
        if (kd < O2S_L64 || kd > O2S_S32) continue;
        const O2Pre p = P[i];
        const uint32_t b = O2S_M(i);
        if (rej & b) continue;
        uint32_t j = 0; while (!((b >> j) & 1u)) j++;
        const IrOp o = ops[i];
        if (kd == O2S_L64 || kd == O2S_L32) {
            if (O2S_T(i) & b) continue;
            const uint8_t r = (uint8_t)W[O2S_REG + ((O2S_X(i) & b) ? (32u + j) : j)];
            if (r == 0xFFu) continue;
            if (o.op == IR_MOV_RM64) {
                if (o.r1 == r) ops[i].op = IR_NOP; else ops[i] = IrOp{IR_MOV_RR64, o.r1, r, o.flags, 0u, 0ull};
            } else {
                const uint8_t rop = (o.op == IR_MOVSXD_RM) ? IR_MOVSXD_RR : (o.op == IR_MOVZX_RM8) ? IR_MOVZX_RR8 :
                                    (o.op == IR_MOVSX_RM8) ? IR_MOVSX_RR8 : (o.op == IR_MOVZX_RM16) ? IR_MOVZX_RR16 :
                                    (o.op == IR_MOVSX_RM16) ? IR_MOVSX_RR16 : IR_MOV_RR32;
                ops[i] = IrOp{rop, o.r1, r, o.flags, 0u, 0ull};
            }
            my_chg = 1u;
        } else {
            const uint32_t s1 = (!(p.nx & O2_NX_STOP) && i + 1u < n) ? (i + 1u) : 0xFFFFFFFFu;
            const uint32_t bt = p.nx & O2_NX_OUT;
            const uint32_t s2 = (bt && bt != O2_NX_OUT) ? (bt - 1u) : 0xFFFFFFFFu;
            uint32_t so = 0u, st = 0u, sx = 0u;
            if (s1 != 0xFFFFFFFFu) { const uint32_t l = O2S_LO(s1) | O2S_HI(s1); so |= l; st |= O2S_T(s1) & l; sx |= O2S_X(s1) & l; }
            if (s2 != 0xFFFFFFFFu) { const uint32_t l = O2S_LO(s2) | O2S_HI(s2); so |= l; st |= O2S_T(s2) & l; sx |= O2S_X(s2) & l; }
            if (st & b) continue;
            if (!(so & b)) { ops[i].op = IR_NOP; my_chg = 1u; continue; }   // nobody reads this value
            const uint8_t r = (uint8_t)W[O2S_REG + ((sx & b) ? (32u + j) : j)];
            if (r == 0xFFu) continue;
            if (o.r2 == r) ops[i].op = IR_NOP;
            else ops[i] = IrOp{(uint8_t)((o.op == IR_MOV_MR64) ? IR_MOV_RR64 : IR_MOV_RR32), r, o.r2, o.flags, 0u, 0ull};
            my_chg = 1u;
        }
    }
    if (moves) {
        o2s_lay_moves(sy, ops, n, L, P, S, F, W, l_s, l_e, ns | rej, w8, w2, w1);
        my_chg = 1u;
    }
    #undef O2S_UR
    #undef O2S_EACH
    #undef O2S_WTF
    (void)n_asg;
#ifdef GPUCC_O2S_DIAG
    {
        uint32_t my_k = 0u;
        for (uint32_t i = c_s; i < c_e; i++) if (O2S_K(i) == O2S_KILL) my_k = 1u;
        const bool any_k = sy.any(my_k != 0u);
        // bits 0-5: 8 + slots, 6: every slot escapes somewhere, 7: some slot has a register-mode range,
        // 8: markers honoured, 9: a marker covers a slot, 10-11: registers given (capped at 3)
        O2S_DIAG((8u + ((nc > 31u) ? 31u : nc)) | ((esc_any == ((nc >= 32u) ? 0xFFFFFFFFu : ((1u << nc) - 1u))) ? 64u : 0u) |
                 (has ? 128u : 0u) | (use_kill ? 256u : 0u) | (any_k ? 512u : 0u) | (((n_asg > 3u) ? 3u : n_asg) << 10));
    }
#endif
    #undef O2S_DIAG
    #undef O2S_E
    #undef O2S_LO
    #undef O2S_HI
    #undef O2S_T
    #undef O2S_X
    #undef O2S_M
    #undef O2S_K
    #undef O2S_KW
    #undef O2S_D
    #undef O2S_LV
    #undef O2S_FALLS
    return sy.any(my_chg != 0u);
}

// ---- frame slots that only ever hold one frame address ----
// An inlined call keeps each parameter in a frame slot, and so does `T* p = &local;`. When every store
// to an 8-byte slot is `lea r,[rbp+D]; mov [slot],r` with one and the same D, every load of the slot
// yields rbp+D (a load that no store reaches reads an uninitialized variable), so the loads become
// `lea r,[rbp+D]` and the stores go away. The value pass then folds the address into the accesses
// made through it, and the object at D - a struct handed to inlined helpers by address - no longer
// looks escaped to the frame-slot stage.
// A slot qualifies when all its accesses are whole 8-byte loads and stores at its displacement, no
// address computation covers it and nothing else can reach it (o2s_classify decides, as for the
// frame-slot stage).
// Cell table (indexed like the one of the frame-slot stage): S[O2S_W * k + ..] = {flags, min D, max D,
// address stores, min extent word, max extent word}; D is biased by 2^31 so that it orders as unsigned.
// Returns true (in every chunk alike) when it changed the function.
template <class SY>
__device__ inline bool o2_addrslot_stage(SY& sy, uint32_t lane, IrOp* __restrict__ ops, uint32_t n,
                                         uint32_t* __restrict__ S, uint32_t c_s, uint32_t c_e, uint32_t* __restrict__ W) {
    const uint32_t cap = (n < O2S_CELLS) ? n : O2S_CELLS;
    for (uint32_t i = c_s; i < c_e && i < cap; i++) {
        S[O2S_W * i] = 0u; S[O2S_W * i + 1u] = 0xFFFFFFFFu; S[O2S_W * i + 2u] = 0u;
        S[O2S_W * i + 3u] = 0u; S[O2S_W * i + 4u] = 0xFFFFFFFFu; S[O2S_W * i + 5u] = 0u;
    }
    if (lane == 0u) W[O2S_NC] = 0u;
    sy.sync();
    uint32_t my_any = 0u;
    for (uint32_t i = c_s; i < c_e; i++) {
        const IrOp o = ops[i];
        if (o.op != IR_MOV_RM64 && o.op != IR_MOV_MR64 && o.op != IR_MOV_RM32 && o.op != IR_MOVSXD_RM && o.op != IR_MOV_MR32) continue;
        if (ir_has_idx(o) || (o.flags & 0x30u) != 0u) continue;
        const bool is_st = (o.op == IR_MOV_MR64 || o.op == IR_MOV_MR32);
        if ((is_st ? o.r1 : o.r2) != RBP) continue;
        const int32_t d = (int32_t)(int64_t)o.imm;
        if (d >= 0 || (d & 3) != 0) continue;   // (anything unaligned is an escape of what it overlaps, see o2s_classify)
        const uint32_t k = (uint32_t)(-d - 4) >> 2;
        if (k >= cap) continue;
        if (o.op != IR_MOV_RM64 && o.op != IR_MOV_MR64) { atomicOr(&S[O2S_W * k], O2S_F_H4); continue; }
        if (k == 0u) continue;                  // (reaches into the saved frame pointer)
        atomicOr(&S[O2S_W * k], O2S_F_H8); atomicOr(&S[O2S_W * (k - 1u)], O2S_F_TL);
        if (!is_st) continue;
        // the stored value: an `lea` of a frame address directly in front, in the same straight run?
        uint32_t pv = i; bool ok = false;
        if (!(o.flags & 1u)) for (; pv-- > 0u;) { if (ops[pv].op != IR_NOP) { ok = true; break; } if (ops[pv].flags & 1u) break; }
        if (ok && ops[pv].op == IR_LEA && ops[pv].r2 == RBP && ops[pv].r1 == o.r2 && o.r2 != RBP && o.r2 != RSP &&
            (ops[pv].flags & 0x30u) == 0u) {
            const uint32_t D = (uint32_t)(int32_t)(int64_t)ops[pv].imm ^ 0x80000000u, ax = ops[pv].aux;
            atomicMin(&S[O2S_W * k + 1u], D); atomicMax(&S[O2S_W * k + 2u], D);
            atomicMin(&S[O2S_W * k + 4u], ax); atomicMax(&S[O2S_W * k + 5u], ax);
            atomicAdd(&S[O2S_W * k + 3u], 1u);
            my_any = 1u;
        } else {
            atomicOr(&S[O2S_W * k], O2S_F_BAD);
        }
    }
    if (!sy.any(my_any != 0u)) return false;
    if (lane == 0u) {
        uint32_t cnt = 0u;
        for (uint32_t k = 1u; k < cap && cnt < 32u; k++) {
            if (S[O2S_W * k + 3u] == 0u || S[O2S_W * k] != O2S_F_H8 || S[O2S_W * (k - 1u)] != O2S_F_TL) continue;
            if (S[O2S_W * k + 1u] != S[O2S_W * k + 2u] || S[O2S_W * k + 4u] != S[O2S_W * k + 5u]) continue;
            ((int32_t*)(W + O2S_DISP))[cnt] = -(int32_t)(4u * k + 4u);
            W[O2S_CL + cnt] = S[O2S_W * k + 1u] ^ 0x80000000u;   // the address held: rbp + this
            W[O2S_SSA + cnt] = S[O2S_W * k + 4u];                // the extent word of its `lea`
            cnt++;
        }
        W[O2S_NC] = cnt; W[O2S_W8] = (cnt >= 32u) ? 0xFFFFFFFFu : ((1u << cnt) - 1u); W[O2S_W2] = 0u; W[O2S_W1] = 0u;
    }
    sy.sync();
    const uint32_t nc = W[O2S_NC], w8 = W[O2S_W8];
    if (nc == 0u) return false;
    uint32_t my_rej = 0u, my_bad = 0u;
    for (uint32_t i = c_s; i < c_e; i++) {
        uint32_t m = 0u;
        const uint32_t kd = o2s_classify(ops[i], i, W, nc, w8, false, m);
        if (kd == O2S_BAD) my_bad = 1u;
        else if (kd == O2S_ESC) my_rej |= m;
    }
    if (sy.any(my_bad != 0u)) return false;
    const uint32_t rej = sy.or_all(my_rej);
    if ((w8 & ~rej) == 0u) return false;
    uint32_t my_chg = 0u;
    const int32_t* const disp = (const int32_t*)(W + O2S_DISP);
    for (uint32_t i = c_s; i < c_e; i++) {
        const IrOp o = ops[i];
        if (o.op != IR_MOV_RM64 && o.op != IR_MOV_MR64) continue;
        if (ir_has_idx(o) || (o.flags & 0x30u) != 0u) continue;
        const bool is_st = (o.op == IR_MOV_MR64);
        if ((is_st ? o.r1 : o.r2) != RBP) continue;
        const int32_t d = (int32_t)(int64_t)o.imm;
        for (uint32_t j = 0; j < nc; j++) {
            if (disp[j] != d) continue;
            if ((rej >> j) & 1u) break;
            if (is_st) ops[i].op = IR_NOP;
            else ops[i] = IrOp{IR_LEA, o.r1, RBP, o.flags, W[O2S_SSA + j], (uint64_t)(int64_t)(int32_t)W[O2S_CL + j]};
            my_chg = 1u;
            break;
        }
    }
    return sy.any(my_chg != 0u);
}

// The same by flow (GPUCC_OPT2B bit 15). The code generator gives the frame of one scope to the next, so
// one slot holds the address argument of one inlined call and an ordinary value of another, and the test
// above, which wants one content for the whole function, fails. Here a "pair" is a slot and one address
// stored to it; per op and pair,
//   H  forward, on all paths: the slot holds this address (or was never written: as above)
//   V  backward: a load that stays may still read the slot
// A load of the slot becomes `lea` where H says so; a store of a pair goes when V is clear behind it.
// Up to 32 pairs per call, `skip` of them passed over. Returns 1 when it changed the function, plus 2
// when there are more pairs (in every chunk alike).
template <class SY>
__device__ __noinline__ uint32_t o2_addrflow_stage(SY& sy, uint32_t lane, IrOp* __restrict__ ops, uint32_t n, O2Pre* __restrict__ P,
                                             uint32_t* __restrict__ S, uint32_t c_s, uint32_t c_e, uint32_t* __restrict__ W, uint32_t skip) {
    #define O2A_H(i) S[O2S_W * (i)]
    #define O2A_V(i) S[O2S_W * (i) + 1u]
    #define O2A_M(i) S[O2S_W * (i) + 2u]   // the pairs of the slot this op accesses
    #define O2A_Q(i) S[O2S_W * (i) + 3u]   // bits 0-3 kind, 8.. pair of a store + 1
    #define O2A_C(i) S[O2S_W * (i) + 4u]   // the chunk's own list of its pair stores; then V of the upper half
    // (LO: the low half or part of it. The slots are shared with 4-byte values too.)
    enum : uint32_t { A_LD = 1u, A_ST = 2u, A_READ = 3u, A_PART = 4u, A_LDLO = 5u, A_STLO = 6u };
    // the stores of a frame address, packed at the start of each chunk
    uint32_t cnt = 0u;
    for (uint32_t i = c_s; i < c_e; i++) {
        O2A_H(i) = 0xFFFFFFFFu; O2A_V(i) = 0u; O2A_C(i) = 0u; O2A_Q(i) = 0u; O2A_M(i) = 0u;
        const IrOp o = ops[i];
        if (o.op != IR_MOV_MR64 || o.r1 != RBP || o.r2 == RBP || o.r2 == RSP || ir_has_idx(o) || (o.flags & 0x31u) != 0u) continue;
        const int32_t d = (int32_t)(int64_t)o.imm;
        if (d > -8 || (d & 3) != 0) continue;
        uint32_t pv = i; bool ok = false;
        while (pv-- > c_s) { if (ops[pv].op != IR_NOP) { ok = true; break; } if (ops[pv].flags & 1u) break; }
        if (!ok || ops[pv].op != IR_LEA || ops[pv].r2 != RBP || ops[pv].r1 != o.r2 || (ops[pv].flags & 0x30u) != 0u) continue;
        O2A_Q(i) = (pv + 1u) << 8;
        O2A_C(c_s + cnt) = i + 1u; cnt++;
    }
    if (!sy.any(cnt != 0u)) return 0u;
    int32_t* const disp = (int32_t*)(W + O2S_DISP);
    int32_t* const val = (int32_t*)(W + O2S_CL);
    uint32_t* const ext = W + O2S_SSA;
    if (lane == 0u) {
        const uint32_t chunk = c_e - c_s;
        uint32_t np = 0u, seen = 0u; bool more = false;
        for (uint32_t c = 0u; c < n && !more; c += chunk)
            for (uint32_t k = c; k < n && k < c + chunk; k++) {
                const uint32_t at = O2A_C(k);
                if (at == 0u) break;
                const IrOp st = ops[at - 1u], le = ops[(O2A_Q(at - 1u) >> 8) - 1u];
                const int32_t d = (int32_t)(int64_t)st.imm, D = (int32_t)(int64_t)le.imm;
                bool dup = false;
                for (uint32_t j = 0; j < np; j++) if (disp[j] == d && val[j] == D && ext[j] == le.aux) { dup = true; break; }
                if (dup) continue;
                if (seen < skip) { seen++; continue; }   // (counts a pair of an earlier call once per store: only skips more)
                if (np == 32u) { more = true; break; }
                disp[np] = d; val[np] = D; ext[np] = le.aux; np++;
            }
        W[O2S_NC] = np; W[O2S_W8] = (np >= 32u) ? 0xFFFFFFFFu : ((1u << np) - 1u); W[O2S_W2] = 0u; W[O2S_W1] = 0u;
        W[O2S_REG] = more ? 2u : 0u;
        // pairs of one slot
        for (uint32_t j = 0; j < np; j++) { uint32_t g = 0u; for (uint32_t k = 0; k < np; k++) if (disp[k] == disp[j]) g |= 1u << k; W[O2S_SSB + j] = g; }
    }
    sy.sync();
    const uint32_t nc = W[O2S_NC], w8 = W[O2S_W8], more = W[O2S_REG];
    if (nc == 0u) return 0u;
    uint32_t my_rej = 0u, my_bad = 0u;
    for (uint32_t i = c_s; i < c_e; i++) {
        const IrOp o = ops[i];
        uint32_t m = 0u;
        const uint32_t kd = o2s_classify(o, i, W, nc, w8, false, m), pv = O2A_Q(i) >> 8;
        O2A_Q(i) = 0u; O2A_C(i) = 0u;
        if (kd == O2S_NONE) continue;
        if (kd == O2S_BAD) { my_bad = 1u; continue; }
        const bool direct = ir_is_mem_op(o.op) && o.op != IR_LEA_IDX && !ir_has_idx(o) && (o.flags & 0x30u) == 0u;
        if (kd == O2S_L64 || kd == O2S_S64) {
            uint32_t j = 0; while (!((m >> j) & 1u)) j++;
            uint32_t q = 0u;
            if (kd == O2S_S64 && pv) {
                const int32_t D = (int32_t)(int64_t)ops[pv - 1u].imm;
                for (uint32_t k = 0; k < nc; k++) if (disp[k] == disp[j] && val[k] == D && ext[k] == ops[pv - 1u].aux) { q = k + 1u; break; }
            }
            // (a slot that overlaps this one: some of its bytes are read or written here)
            uint32_t ov = 0u;
            for (uint32_t k = 0; k < nc; k++) if (disp[k] != disp[j] && disp[k] < disp[j] + 8 && disp[j] < disp[k] + 8) ov |= 1u << k;
            my_rej |= ov;
            O2A_M(i) = W[O2S_SSB + j]; O2A_Q(i) = ((kd == O2S_L64) ? A_LD : A_ST) | (q << 8);
        } else if (kd == O2S_L32 || kd == O2S_S32 || (kd == O2S_ESC && direct && ((o.op == IR_MOV_MR64 || o.op == IR_MOV_MR32 || o.op == IR_MOV_MR16 || o.op == IR_MOV_MR8 ||
                                                       o.op == IR_MOVSD_MX || o.op == IR_MOVSS_MX) ? o.r1 : o.r2) == RBP && !(o.op == IR_MOV_MR64 && o.r2 == RBP))) {
            uint32_t g = 0u;
            for (uint32_t k = 0; k < nc; k++) if ((m >> k) & 1u) g |= W[O2S_SSB + k];
            const bool st = (o.op == IR_MOV_MR64 || o.op == IR_MOV_MR32 || o.op == IR_MOV_MR16 || o.op == IR_MOV_MR8 || o.op == IR_MOVSD_MX || o.op == IR_MOVSS_MX);
            O2A_M(i) = g; O2A_Q(i) = (kd == O2S_L32) ? A_LDLO : (kd == O2S_S32) ? A_STLO : st ? A_PART : A_READ;
        } else my_rej |= m;
    }
    if (sy.any(my_bad != 0u)) return more;
    const uint32_t rej = sy.or_all(my_rej);
    if ((w8 & ~rej) == 0u) return more;
    // H
    {
        bool again = true; uint32_t iters = 0u;
        while (again && iters < 400u) {
            uint32_t my_ch = 0u;
            for (uint32_t i = c_s; i < c_e; i++) {
                const uint32_t q = O2A_Q(i), nx = P[i].nx, bt = nx & O2_NX_OUT;
                uint32_t h = O2A_H(i);
                if ((q & 15u) == A_ST || (q & 15u) == A_PART || (q & 15u) == A_STLO) { h &= ~O2A_M(i); if (q >> 8) h |= 1u << ((q >> 8) - 1u); }
                if (h == 0xFFFFFFFFu) continue;
                if (!(nx & O2_NX_STOP) && i + 1u < n && (O2A_H(i + 1u) & ~h)) { atomicAnd(&O2A_H(i + 1u), h); my_ch = 1u; }
                if (bt && bt != O2_NX_OUT && (O2A_H(bt - 1u) & ~h)) { atomicAnd(&O2A_H(bt - 1u), h); my_ch = 1u; }
            }
            again = sy.any(my_ch != 0u);
            iters++;
        }
        if (again) return more;
    }
    // V
    {
        bool again = true; uint32_t iters = 0u;
        while (again && iters < 400u) {
            uint32_t my_ch = 0u;
            uint32_t nv = (c_e < n) ? O2A_V(c_e) : 0u, nw = (c_e < n) ? O2A_C(c_e) : 0u;
            for (uint32_t i = c_e; i-- > c_s;) {
                const uint32_t q = O2A_Q(i) & 15u, m = O2A_M(i), nx = P[i].nx, bt = nx & O2_NX_OUT;
                uint32_t v = (nx & O2_NX_STOP) ? 0u : nv, w = (nx & O2_NX_STOP) ? 0u : nw;
                if (bt && bt != O2_NX_OUT) { v |= O2A_V(bt - 1u); w |= O2A_C(bt - 1u); }
                if (q == A_ST) { v &= ~m; w &= ~m; }
                else if (q == A_STLO) v &= ~m;
                else if (q == A_LDLO) v |= m;
                else if (q == A_READ || (q == A_LD && (O2A_H(i) & m & ~rej) == 0u)) { v |= m; w |= m; }
                nv = v; nw = w;
                if (v != O2A_V(i)) { O2A_V(i) = v; my_ch = 1u; }
                if (w != O2A_C(i)) { O2A_C(i) = w; my_ch = 1u; }
            }
            again = sy.any(my_ch != 0u);
            iters++;
        }
        if (again) return more;
    }
    uint32_t my_chg = 0u;
    for (uint32_t i = c_s; i < c_e; i++) {
        const uint32_t q = O2A_Q(i), m = O2A_M(i);
        if ((q & 15u) == A_LD) {
            const uint32_t h = O2A_H(i) & m & ~rej;
            if (h == 0u) continue;
            uint32_t j = 0; while (!((h >> j) & 1u)) j++;
            ops[i] = IrOp{IR_LEA, ops[i].r1, RBP, (uint8_t)(ops[i].flags & ~IR_FL_PLAIN), ext[j], (uint64_t)(int64_t)val[j]};
            my_chg = 1u;   // (P says the same of both: rbp in, r1 out)
        } else if ((q & 15u) == A_ST && (q >> 8) && !(m & rej) && i + 1u < n && !((O2A_V(i + 1u) | O2A_C(i + 1u)) & m)) {
            ops[i].op = IR_NOP; P[i].use = 0u; my_chg = 1u;
        }
    }
    #undef O2A_H
    #undef O2A_V
    #undef O2A_M
    #undef O2A_Q
    #undef O2A_C
    return (sy.any(my_chg != 0u) ? 1u : 0u) | more;
}

// ---- expression temporaries: stack -> frame slots ----
// The code generator keeps the left operand of a binary expression on the stack while it evaluates
// the right one (PUSH ... POP, or `sub rsp,8; movsd [rsp],x` ... `movsd x,[rsp]; add rsp,8` for a
// floating-point value, and `mov r,[rsp]` to read the top again). The pair pass turns the simple
// regions into register moves; a region that holds a call, a branch or a label stays. This stage moves
// every remaining temporary into a frame slot of its own nesting depth:
//     push r   ->  mov [rbp + slot(d)], r          pop r  ->  mov r,[rbp + slot(d)]
// so that the frame-slot stage can give it a register like any other local (a callee-saved one where
// the region holds a call), and so that rsp no longer moves between the prologue and the calls (the
// alignment stage then drops the run-time alignment everywhere).
// The nesting depth in front of every op is a forward dataflow problem (bit d of S[O2S_W * i] = depth
// d is possible there); the function is left alone unless every temporary op has exactly one depth,
// and unless every other use of rsp is one this stage knows (prologue, epilogue, the alignment
// sequence around calls, stack arguments).
// The slots go between the locals and the callee-saved save area, which moves down:
// slot(d) = -(frame + 8 * (d + 1)), floating-point temporaries get a second row below (a slot used both
// ways would stay in memory). Every IR_FRAME_KILL marker covers them: a temporary never lives across
// a statement, which is where the markers are.
// Scratch: S[O2S_W * i] = possible depths before op i, S[O2S_W * i + 1] = role of op i (below).
// Returns true (in every chunk alike) when it changed the function.
#define O2T_MAXD 12u
template <class SY>
__device__ inline bool o2_tmpslot_stage(SY& sy, uint32_t lane, IrOp* __restrict__ ops, uint32_t n,
                                        const O2Pre* __restrict__ P, uint32_t* __restrict__ S, IrFuncMeta* fm,
                                        uint32_t c_s, uint32_t c_e) {
    enum : uint32_t { T_PUSH = 1u, T_POP = 2u, T_PEEK = 3u, T_XSUB = 4u, T_XST = 5u, T_XLD = 6u, T_XADD = 7u };
    for (uint32_t i = c_s; i < c_e; i++) { S[O2S_W * i] = 0u; S[O2S_W * i + 1u] = 0u; }
    sy.sync();
    uint32_t my_bad = 0u, my_any = 0u, my_x = 0u, my_pro = 0u;
    if (lane == 0u) {
        if (!(c_e > 1u && ops[0].op == IR_PUSH && ops[0].r1 == RBP) || fm == nullptr) my_bad = 1u;
        for (uint32_t i = 0; i < c_e && i < 8u; i++) if (ops[i].op == IR_PROLOGUE_SUB_RSP) { my_pro = i + 1u; break; }
        if (my_pro == 0u) my_bad = 1u;
    }
    for (uint32_t i = (c_s == 0u) ? 1u : c_s; i < c_e; i++) {
        const IrOp o = ops[i];
        if (o.op == IR_NOP) continue;
        if (o.r1 != RSP && o.r2 != RSP && o.op != IR_PUSH && o.op != IR_POP) continue;   // (cheap filter)
        const bool plain = (o.flags & 0x30u) == 0u;
        switch (o.op) {
            case IR_PUSH: if (o.r1 == RSP || !plain) my_bad = 1u; else { atomicOr(&S[O2S_W * i + 1u], T_PUSH); my_any = 1u; } break;
            case IR_POP:  if (o.r1 == RSP || !plain) my_bad = 1u; else { atomicOr(&S[O2S_W * i + 1u], T_POP); my_any = 1u; } break;
            case IR_MOV_RM64:
                if (o.r2 != RSP) { if (o.r1 == RSP) my_bad = 1u; break; }
                if (ir_has_idx(o) || !plain || o.imm != 0ull) { my_bad = 1u; break; }
                if (o.r1 != RSP) atomicOr(&S[O2S_W * i + 1u], T_PEEK);   // (`mov rsp,[rsp]` ends an alignment sequence)
                break;
            case IR_SUB_RI64:
                if (o.r1 != RSP) break;
                if (o.imm == 8ull) {
                    uint32_t nx = i + 1u; bool ok = false;
                    for (; nx < n; nx++) { if (ops[nx].flags & 1u) break; if (ops[nx].op != IR_NOP) { ok = true; break; } }
                    if (ok && plain && ops[nx].op == IR_MOVSD_MX && ops[nx].r1 == RSP && ops[nx].imm == 0ull &&
                        !ir_has_idx(ops[nx]) && (ops[nx].flags & 0x30u) == 0u) {
                        atomicOr(&S[O2S_W * i + 1u], T_XSUB); atomicOr(&S[O2S_W * nx + 1u], T_XST); my_any = 1u; my_x = 1u;
                    } else my_bad = 1u;
                } else if (o.imm & 15ull) my_bad = 1u;
                break;
            case IR_ADD_RI64:
                if (o.r1 != RSP) break;
                if (o.imm == 8ull) {
                    uint32_t pv = i; bool ok = false;
                    if (!(o.flags & 1u)) for (; pv-- > 0u;) { if (ops[pv].op != IR_NOP) { ok = true; break; } if (ops[pv].flags & 1u) break; }
                    if (ok && plain && ops[pv].op == IR_MOVSD_XM && ops[pv].r2 == RSP && ops[pv].imm == 0ull &&
                        !ir_has_idx(ops[pv]) && (ops[pv].flags & 0x30u) == 0u) {
                        atomicOr(&S[O2S_W * i + 1u], T_XADD); atomicOr(&S[O2S_W * pv + 1u], T_XLD); my_any = 1u;
                    } else my_bad = 1u;
                } else if (o.imm & 15ull) my_bad = 1u;
                break;
            case IR_MOVSD_MX: case IR_MOVSD_XM:   // (r1 / r2 may be XMM4: only a base of RSP matters)
                break;
            case IR_AND_RI64: if (o.r1 == RSP && (int64_t)o.imm != -16) my_bad = 1u; break;
            case IR_MOV_MR64: if (o.r1 == RSP && (ir_has_idx(o) || !plain)) my_bad = 1u; if (o.r2 == RSP) my_bad = 1u; break;
            case IR_MOV_RR64: if (o.r1 == RSP || (o.r2 == RSP && o.r1 != R11 && o.r1 != RBP)) my_bad = 1u; break;
            default: {
                const O2Du du = o2_du(o);
                if (((du.use | du.def) & O2_G(RSP)) && o.op != IR_RET && o.op != IR_LEAVE && o.op != IR_PROLOGUE_SUB_RSP &&
                    !(du.prop & O2P_CALL)) my_bad = 1u;
                break;
            }
        }
    }
    if (sy.any(my_bad != 0u)) return false;
    if (!sy.any(my_any != 0u)) return false;
    const bool any_x = sy.any(my_x != 0u);
    // every floating-point store / load through rsp must be half of a temporary
    my_bad = 0u;
    for (uint32_t i = c_s; i < c_e; i++) {
        const IrOp o = ops[i];
        const uint32_t role = S[O2S_W * i + 1u];
        if (role > T_XADD) my_bad = 1u;   // two roles
        if ((o.op == IR_MOVSD_MX && o.r1 == RSP && role != T_XST) || (o.op == IR_MOVSD_XM && o.r2 == RSP && role != T_XLD) ||
            ((o.op == IR_MOVSS_MX) && o.r1 == RSP) || ((o.op == IR_MOVSS_XM) && o.r2 == RSP)) my_bad = 1u;
    }
    if (sy.any(my_bad != 0u)) return false;

    // depths
    if (lane == 0u && c_e > 0u) S[0] = 1u;
    sy.sync();
    {
        bool again = true; uint32_t iters = 0u; uint32_t my_err = 0u;
        while (again && iters < 400u) {
            uint32_t my_ch = 0u;
            for (uint32_t i = c_s; i < c_e; i++) {
                uint32_t a = S[O2S_W * i];
                if (a == 0u) continue;
                const uint32_t role = S[O2S_W * i + 1u];
                if (role == T_PUSH || role == T_XSUB) { a <<= 1; if (a >> O2T_MAXD) { my_err = 1u; a &= (1u << O2T_MAXD) - 1u; } }
                else if (role == T_POP || role == T_XADD) { if (a & 1u) my_err = 1u; a >>= 1; }
                if (a == 0u) continue;
                const O2Pre p = P[i];
                if (!(p.nx & O2_NX_STOP) && i + 1u < n && (a & ~S[O2S_W * (i + 1u)])) { atomicOr(&S[O2S_W * (i + 1u)], a); my_ch = 1u; }
                const uint32_t bt = p.nx & O2_NX_OUT;
                if (bt && bt != O2_NX_OUT && (a & ~S[O2S_W * (bt - 1u)])) { atomicOr(&S[O2S_W * (bt - 1u)], a); my_ch = 1u; }
            }
            again = sy.any(my_ch != 0u);
            iters++;
        }
        if (again) return false;
        uint32_t my_max = 0u;
        for (uint32_t i = c_s; i < c_e; i++) {
            const uint32_t role = S[O2S_W * i + 1u];
            if (role == 0u) continue;
            const uint32_t a = S[O2S_W * i];
            if (a == 0u) continue;                     // never reached: left as it is
            if (a & (a - 1u)) { my_err = 1u; continue; }   // more than one depth
            uint32_t d = 0u; while (!((a >> d) & 1u)) d++;
            if ((role == T_PEEK || role == T_XLD) && d == 0u) my_err = 1u;
            if (role == T_PUSH || role == T_XSUB) { if (d + 1u > my_max) my_max = d + 1u; }
        }
        if (sy.any(my_err != 0u)) return false;
        const uint32_t maxd = sy.max_all(my_max);
        if (maxd == 0u) return false;
        // grow the frame (lane 0) and tell every chunk where the slots are
        uint32_t my_orig = 0u;
        if (lane == 0u) {
            const uint32_t i = my_pro - 1u;
            const uint32_t old_bytes = ((uint32_t)__popc((uint32_t)fm->used_callee_mask) * 8u + 15u) & ~15u;
            const uint32_t orig = (uint32_t)ops[i].imm - old_bytes;
            const uint32_t extra = (maxd * (any_x ? 16u : 8u) + 15u) & ~15u;
            ops[i].imm = orig + extra + old_bytes;
            fm->callee_save_base = -(int32_t)(orig + extra + 8u);
            my_orig = orig + 1u;
        }
        const uint32_t orig = sy.max_all(my_orig) - 1u;
        for (uint32_t i = c_s; i < c_e; i++) {
            const uint32_t role = S[O2S_W * i + 1u];
            if (role == 0u) continue;
            const uint32_t a = S[O2S_W * i];
            if (a == 0u) continue;
            uint32_t d = 0u; while (!((a >> d) & 1u)) d++;
            const IrOp o = ops[i];
            // (the depth in front of the op: a push fills slot d, everything else reads slot d - 1)
            const uint32_t sl = (role == T_PUSH || role == T_XSUB) ? d : (d - 1u);
            const uint64_t gdisp = (uint64_t)(int64_t)(-(int32_t)(orig + 8u * (sl + 1u)));
            const uint64_t xdisp = (uint64_t)(int64_t)(-(int32_t)(orig + 8u * maxd + 8u * (sl + 1u)));
            switch (role) {
                case T_PUSH: ops[i] = IrOp{IR_MOV_MR64, RBP, o.r1, o.flags, 0u, gdisp}; break;
                case T_POP:  ops[i] = IrOp{IR_MOV_RM64, o.r1, RBP, o.flags, 0u, gdisp}; break;
                case T_PEEK: ops[i] = IrOp{IR_MOV_RM64, o.r1, RBP, o.flags, 0u, gdisp}; break;
                case T_XSUB: case T_XADD: ops[i].op = IR_NOP; break;
                case T_XST:  ops[i] = IrOp{IR_MOVSD_MX, RBP, o.r2, o.flags, 0u, xdisp}; break;
                case T_XLD:  ops[i] = IrOp{IR_MOVSD_XM, o.r1, RBP, o.flags, 0u, xdisp}; break;
                default: break;
            }
        }
    }
    sy.sync();
    return true;
}

// ---- call alignment ----
// The code generator aligns the stack before every call at run time:
//     mov r11,rsp; sub rsp,16; and rsp,-16; mov [rsp],r11; [sub rsp,args]; ...; call; [add rsp,args]; mov rsp,[rsp]
// At function entry rsp is 8 mod 16 (SysV), the prologue's `push rbp` and frame (a multiple of 16) make
// it 0 mod 16, and afterwards only PUSH / POP / `sub|add rsp,8` (expression temporaries) change it. So
// rsp mod 16 at each call site is a small forward dataflow problem: bit 0 = may be 0, bit 1 = may be 8.
// Where it is known the sequence shrinks to nothing (0) or to `sub rsp,8` ... `add rsp,8` (8).
// A function that moves rsp in any other way (alloca, variable-length arrays) is left alone.
// Scratch: S[O2S_W * i] = rsp mod 16 before op i, S[O2S_W * i + 1] = role of op i in an alignment sequence (1..5).
// Returns true (in every chunk alike) when it changed the function.
template <class SY>
__device__ inline bool o2_align_stage(SY& sy, uint32_t lane, IrOp* __restrict__ ops, uint32_t n,
                                      const O2Pre* __restrict__ P, uint32_t* __restrict__ S, uint32_t c_s, uint32_t c_e) {
    for (uint32_t i = c_s; i < c_e; i++) { S[O2S_W * i] = 0u; S[O2S_W * i + 1u] = 0u; }
    sy.sync();
    uint32_t my_bad = 0u, my_dance = 0u, my_var = 0u;
    if (lane == 0u && !(c_e > 0u && ops[0].op == IR_PUSH && ops[0].r1 == RBP)) my_bad = 1u;
    for (uint32_t i = c_s; i < c_e; i++) {
        const IrOp o = ops[i];
        if (o.op == IR_NOP) continue;
        // (cheap filter: an op that writes RSP names it in r1 or is one of these four)
        if (o.r1 != RSP && o.op != IR_PUSH && o.op != IR_POP && o.op != IR_LEAVE && o.op != IR_PROLOGUE_SUB_RSP) continue;
        if (o.op == IR_AND_RI64 && o.r1 == RSP) {
            // the whole head must be there, in a straight line (only its first op may be a branch target)
            uint32_t p1 = i, p2 = i, nx = i; bool ok = ((int64_t)o.imm == -16) && (o.flags & 0x31u) == 0u;
            if (ok) { ok = false; for (p1 = i; p1-- > 0u;) { if (ops[p1].op != IR_NOP) { ok = true; break; } if (ops[p1].flags & 1u) break; } }
            if (ok) ok = ops[p1].op == IR_SUB_RI64 && ops[p1].r1 == RSP && ops[p1].imm == 16ull && (ops[p1].flags & 0x31u) == 0u;
            if (ok) { ok = false; for (p2 = p1; p2-- > 0u;) { if (ops[p2].op != IR_NOP) { ok = true; break; } if (ops[p2].flags & 1u) break; } }
            if (ok) ok = ops[p2].op == IR_MOV_RR64 && ops[p2].r1 == R11 && ops[p2].r2 == RSP && (ops[p2].flags & 0x30u) == 0u;
            if (ok) { ok = false; for (nx = i + 1u; nx < n; nx++) { if (ops[nx].flags & 1u) break; if (ops[nx].op != IR_NOP) { ok = true; break; } } }
            if (ok) ok = ops[nx].op == IR_MOV_MR64 && ops[nx].r1 == RSP && ops[nx].r2 == R11 && ops[nx].imm == 0ull &&
                         !ir_has_idx(ops[nx]) && (ops[nx].flags & 0x30u) == 0u;
            if (!ok) { my_bad = 1u; continue; }
            atomicOr(&S[O2S_W * p2 + 1u], 1u); atomicOr(&S[O2S_W * p1 + 1u], 2u);
            atomicOr(&S[O2S_W * i + 1u], 3u);  atomicOr(&S[O2S_W * nx + 1u], 4u);
            my_dance = 1u;
            continue;
        }
        if (o.op == IR_MOV_RM64 && o.r1 == RSP) {
            if (o.r2 == RSP && o.imm == 0ull && !ir_has_idx(o) && (o.flags & 0x30u) == 0u) atomicOr(&S[O2S_W * i + 1u], 5u);
            else my_bad = 1u;
            continue;
        }
        if (!(o2_du(o).def & O2_G(RSP))) continue;
        switch (o.op) {
            case IR_PUSH: if (o.r1 == RSP) my_bad = 1u; else if (i != 0u) my_var = 1u; break;
            case IR_POP:  if (o.r1 == RSP) my_bad = 1u; else my_var = 1u; break;
            case IR_SUB_RI64: case IR_ADD_RI64:
                if (o.r1 != RSP || (o.flags & 0x30u)) my_bad = 1u;
                else if ((o.imm & 15ull) == 8ull) my_var = 1u;
                else if ((o.imm & 15ull) != 0ull) my_bad = 1u;
                break;
            case IR_PROLOGUE_SUB_RSP: if (o.imm & 15ull) my_bad = 1u; break;
            case IR_LEAVE: break;
            default: my_bad = 1u; break;
        }
    }
    if (sy.any(my_bad != 0u)) return false;
    if (!sy.any(my_dance != 0u)) return false;
    const bool var = sy.any(my_var != 0u);
    if (var) {
        if (lane == 0u && c_e > 0u) S[0] = 2u;
        sy.sync();
        bool again = true; uint32_t iters = 0u;
        while (again && iters < 400u) {
            uint32_t my_ch = 0u;
            for (uint32_t i = c_s; i < c_e; i++) {
                uint32_t a = S[O2S_W * i];
                if (a == 0u) continue;
                const IrOp o = ops[i];
                if (o.op != IR_NOP && S[O2S_W * i + 1u] == 0u) {
                    if (o.op == IR_PUSH || o.op == IR_POP ||
                        ((o.op == IR_SUB_RI64 || o.op == IR_ADD_RI64) && o.r1 == RSP && (o.imm & 15ull) == 8ull))
                        a = ((a & 1u) << 1) | ((a >> 1) & 1u);
                    else if (o.op == IR_LEAVE) a = 2u;
                }
                const O2Pre p = P[i];
                if (!(p.nx & O2_NX_STOP) && i + 1u < n && (a & ~S[O2S_W * (i + 1u)])) { atomicOr(&S[O2S_W * (i + 1u)], a); my_ch = 1u; }
                const uint32_t bt = p.nx & O2_NX_OUT;
                if (bt && bt != O2_NX_OUT && (a & ~S[O2S_W * (bt - 1u)])) { atomicOr(&S[O2S_W * (bt - 1u)], a); my_ch = 1u; }
            }
            again = sy.any(my_ch != 0u);
            iters++;
        }
        if (again) return false;
        uint32_t my_conf = 0u;
        for (uint32_t i = c_s; i < c_e; i++) if (S[O2S_W * i + 1u] != 0u && S[O2S_W * i] == 3u) my_conf = 1u;
        if (sy.any(my_conf != 0u)) return false;
    }
    uint32_t my_chg = 0u;
    for (uint32_t i = c_s; i < c_e; i++) {
        const uint32_t role = S[O2S_W * i + 1u];
        if (role == 0u || role > 5u) continue;
        const uint32_t a = var ? S[O2S_W * i] : 1u;
        if (a != 1u && a != 2u) continue;   // not reached
        if (a == 2u && role == 2u) ops[i].imm = 8ull;
        else if (a == 2u && role == 5u) ops[i] = IrOp{IR_ADD_RI64, RSP, 0, ops[i].flags, 0u, 8ull};
        else ops[i].op = IR_NOP;
        my_chg = 1u;
    }
    return sy.any(my_chg != 0u);
}

// ============================================================
// Loop stage: loop-invariant code motion
// ============================================================
// Runs last (after loop inversion), on the cleaned-up code. `passes` bit 20 turns it on, bit 21 lets
// it give a hoisted value a register of its own (off: only values whose register is free anyway move),
// bit 22 lets it keep a hoisted value in a new frame slot when no register is free, bit 23 turns on
// the use of loop counters as 64-bit index registers (o2l_counter).
//
// Region. A back edge is a JMP / JCC at index e to an index t <= e. The region of t is the index
// range [t, e_max], e_max being the last back edge to t. Regions are used only when they nest
// properly and are entered at t alone: no branch from outside the range targets an op inside it, t
// included. Control then enters the range only by falling into t from t - 1, and while it stays
// inside, a register that no op of the range writes keeps its value. (The range may hold more than
// the natural loop of t - code that jumps back from an `if`, say; that only makes the set of written
// registers larger.)
//
// Place for hoisted code. The region's first ops up to its first branch target are slid towards
// that target over the NOPs between them (their order is kept; none of them is a branch target, so
// no jump can tell). The NOPs collected at the start of the region are the slots. Hoisted ops are
// written into them and every back edge to t is then retargeted to the first op after the used
// slots, which leaves them in front of the loop: executed once per entry, on the only way in.
//
// What moves. Within a basic block the stage tracks the registers that hold a region-invariant
// value: at the block start those the region never writes, then the result of every "simple" op
// (single register result in r1, no side effect, cannot fault, no segment prefix, not RSP / RBP /
// EFLAGS as input) whose inputs are all invariant. Loads count only from the frame through
// [rbp + disp], and only if the region has no direct store to those bytes and the function never
// takes the address of those bytes (no `lea` covering them, no indexed access off rbp, rbp never
// used as a value). Loads through pointers never move: a store, a call, another thread or a signal
// handler may change the memory, and the IR does not say which loads are volatile.
// The "slice" of an invariant value is the ops of the block it is computed from, back to registers
// the region never writes. Copied in order into the slots it computes the same value there, because
// every input of a slice op is either never written in the region or produced by an earlier slice op.
//   move:    an invariant op whose result register X has no other definition in the region and is
//            not live at t (so every reader in the region reads this op's value): its slice is
//            copied to the slots and the op deleted.
//   rename:  an op that is not invariant reads a computed invariant value X: the slice is copied
//            with its result in a register H that the region never mentions and that is not live at
//            t (hence dead from the slots to every exit); the defining op becomes `mov X,H` and the
//            reader takes H directly where the encoding allows. For an indexed memory operand whose
//            base and index are both invariant the slots get `lea H,[base + index * scale]`.
// Registers a copied slice clobbers on the way (temporaries, EFLAGS) must not be live at t, and a
// deleted or replaced op must not have been the source of live EFLAGS.
//   frame:   the same when no register is free and the slice is long enough to pay for a load: the
//            slots store the value to a frame slot of its own, the defining op becomes a load of it.
//            The slots lie below everything the frame holds so far (the frame grows; this stage runs
//            last). A region at nesting depth d uses slots 2d and 2d + 1: regions of equal depth are
//            disjoint, and a slot is written on the way into its region and read only inside it.
// Registers a copied slice clobbers on the way (temporaries, EFLAGS) must not be live at t, and a
// deleted or replaced op must not have been the source of live EFLAGS.
// Nothing executed in the slots can fault or write memory other than those private frame slots, so
// running it when the loop body would not have executed the original op (zero trips, an `if` inside
// the loop, an early exit) is harmless.
//
// Order. All regions are worked on at once, each by the lane that owns its header, and each touches
// only ops of its own nesting level (inner regions are skipped). The decisions of nested regions
// must not contradict each other, though, since each is taken on the liveness from before the round:
// a register given out as H in a region must stay unmentioned in all regions inside it and dead
// around all regions outside it. So one round works at one height (0 = a region with no region
// inside), innermost loops first: regions of that height may rename, regions of lower height may
// only move (a move brings no new register into a region and writes only registers the region wrote
// before), higher regions wait for a later round. Two regions of one height are never nested.
// Heights 0, 1 and 2 get a round each; a last round moves, without renaming, at every height.
//
// Scratch: S (O2S_W words per op). Per op: word 0 = innermost region, as header index + 1.
// Per header: word 1 = last back edge + 1 | (counter register + 1) << 24, word 2 = parent header + 1 | flags | depth | height, 3 = registers written
// in the region, 4 = written by two or more ops, 5 = registers read, 6 = frame bytes stored directly
// (hashed, 8-byte cells), later the new loop top.
#define O2L_LP(i)  S[O2S_W * (i)]
#define O2L_EW(i)  S[O2S_W * (i) + 1u]
#define O2L_E(i)   (O2L_EW(i) & 0x007FFFFFu)
#define O2L_CTR(i) ((O2L_EW(i) >> 24) & 31u)   // loop counter register + 1 (see o2l_counter), 0 = none
#define O2L_PF(i)  S[O2S_W * (i) + 2u]
#define O2L_D1(i)  S[O2S_W * (i) + 3u]
#define O2L_D2(i)  S[O2S_W * (i) + 4u]
#define O2L_U(i)   S[O2S_W * (i) + 5u]
#define O2L_X(i)   S[O2S_W * (i) + 6u]
#define O2L_PMASK  0x003FFFFFu
// A region is scanned by one lane, op after op. Longer ones are left alone (the regions inside them
// are not): hoisting pays in small hot loops, and a 100,000-op interpreter loop would hold up the kernel.
#define O2L_MAX_SPAN 6144u
#define O2L_LONG_FN  16384u
#define O2L_BAD    (1u << 22)   // not properly nested, entered other than at its first op, or too long
#define O2L_POT    (1u << 23)   // has something that might be hoisted
#define O2L_DEPTH(pf) (((pf) >> 24) & 15u)   // number of enclosing regions, 15 = that many or more (such a region is left alone)
// bits 28..30: the region has a region 1 / 2 / 3 or more levels further in. Height = how deep the nest inside it is, 3 = 3 or more.
#define O2L_HBIT(rel) (1u << (27u + ((rel) > 3u ? 3u : (rel))))
__host__ __device__ __forceinline__ uint32_t o2l_height(uint32_t pf) {
    const uint32_t hm = (pf >> 28) & 7u;
    return (hm & 4u) ? 3u : ((hm & 2u) ? 2u : (hm & 1u));
}
#define O2L_NEVER  (O2_FLAGS | O2_G(RSP) | (1u << 31))   // never tracked as invariant (bit 31 is shared by XMM14 / XMM15)

// Register fields of an op: bits 0..1 = class of r1, bits 2..3 = class of r2 (0 = not a register, 1 = GPR, 2 = XMM).
__host__ __device__ inline uint32_t o2l_roles(uint8_t op) {
    switch (op) {
        case IR_PUSH: case IR_POP: case IR_MOV_RI64: case IR_MOV_RI32:
        case IR_LEA_RIP_RELOC: case IR_MOV_RIP_GOT: case IR_MOV_SYM_32S:
        case IR_ADD_RI64: case IR_OR_RI64: case IR_AND_RI64: case IR_SUB_RI64: case IR_XOR_RI64: case IR_CMP_RI64:
        case IR_ADD_RI32: case IR_OR_RI32: case IR_AND_RI32: case IR_SUB_RI32: case IR_XOR_RI32: case IR_CMP_RI32:
        case IR_IDIV64: case IR_DIV64: case IR_MUL64: case IR_IDIV32: case IR_DIV32:
        case IR_NEG64: case IR_NOT64: case IR_NEG32: case IR_NOT32:
        case IR_SHL_CL64: case IR_SHR_CL64: case IR_SAR_CL64: case IR_SHL_CL32: case IR_SHR_CL32: case IR_SAR_CL32:
        case IR_SHL_I64: case IR_SHR_I64: case IR_SAR_I64: case IR_ROL32_I: case IR_ROL64_I:
        case IR_CMP8_RI: case IR_CALL_R64: case IR_BSWAP32: case IR_BSWAP64: case IR_UD2_P32: case IR_P32_DEC: case IR_ROT16: case IR_ROT32: case IR_ROT64:
            return 1u;
        case IR_SETCC: return 4u;
        case IR_MOV_RR64: case IR_MOV_RR32:
        case IR_MOVSX_RR8: case IR_MOVZX_RR8: case IR_MOVSX_RR16: case IR_MOVZX_RR16: case IR_MOVSXD_RR: case IR_P32_ENC:
        case IR_MOV_RM64: case IR_MOV_RM32: case IR_MOVSXD_RM:
        case IR_MOVSX_RM8: case IR_MOVZX_RM8: case IR_MOVSX_RM16: case IR_MOVZX_RM16:
        case IR_MOV_MR64: case IR_MOV_MR32: case IR_MOV_MR16: case IR_MOV_MR8:
        case IR_LEA: case IR_LEA_IDX:
        case IR_ADD_RR64: case IR_SUB_RR64: case IR_AND_RR64: case IR_OR_RR64: case IR_XOR_RR64: case IR_CMP_RR64: case IR_TEST_RR64:
        case IR_ADD_RR32: case IR_SUB_RR32: case IR_AND_RR32: case IR_OR_RR32: case IR_XOR_RR32: case IR_CMP_RR32: case IR_TEST_RR32:
        case IR_IMUL_RR64: case IR_IMUL_RR32: case IR_IMUL_RRI64: case IR_CMOV64:
        case IR_BSR32: case IR_BSR64: case IR_BSF32: case IR_BSF64: case IR_POPCNT32: case IR_POPCNT64:
        case IR_SHLX64: case IR_SHRX64: case IR_SARX64: case IR_SHLX32: case IR_SHRX32: case IR_SARX32:
        case IR_RORX32: case IR_RORX64: case IR_ANDN32: case IR_ANDN64: case IR_BLSR64: case IR_BLSR32: case IR_CMP8_RR:
        case IR_LZCNT32: case IR_LZCNT64: case IR_TZCNT32: case IR_TZCNT64: case IR_MOVBE_RM32: case IR_MOVBE_RM64:
        case IR_RORX_RM32: case IR_RORX_RM64: case IR_RESTORE64:
            return 5u;
        case IR_MOVSD_RR: case IR_MOVSS_RR:
        case IR_ADDSD: case IR_SUBSD: case IR_MULSD: case IR_DIVSD:
        case IR_ADDSS: case IR_SUBSS: case IR_MULSS: case IR_DIVSS:
        case IR_CVTSS2SD: case IR_CVTSD2SS: case IR_MOVAPS_XX: case IR_PXOR_XX: case IR_UCOMISD: case IR_UCOMISS:
        case IR_SQRTSD: case IR_SQRTSS: case IR_MINSD: case IR_MAXSD: case IR_MINSS: case IR_MAXSS:
            return 10u;
        case IR_MOVSD_XM: case IR_MOVSS_XM: case IR_MOVQ_XR: case IR_MOVD_XR: case IR_CVTSI2SD64: case IR_CVTSI2SS64:
            return 6u;
        case IR_MOVSD_MX: case IR_MOVSS_MX: case IR_MOVQ_RX: case IR_MOVD_RX: case IR_CVTTSD2SI64: case IR_CVTTSS2SI64:
            return 9u;
        default: return 0u;
    }
}
__host__ __device__ __forceinline__ uint32_t o2l_fbit(uint32_t cls, uint8_t r) {
    return cls == 1u ? O2_G(r) : (cls == 2u ? o2_x(r) : 0u);
}
__host__ __device__ __forceinline__ bool o2l_is_store(uint8_t op) {
    return op == IR_MOV_MR64 || op == IR_MOV_MR32 || op == IR_MOV_MR16 || op == IR_MOV_MR8 || op == IR_MOVSD_MX || op == IR_MOVSS_MX;
}
// width of a load / store in bytes
__host__ __device__ __forceinline__ int32_t o2l_width(uint8_t op) {
    switch (op) {
        case IR_MOV_RM32: case IR_MOVSXD_RM: case IR_MOV_MR32: case IR_MOVSS_XM: case IR_MOVSS_MX: return 4;
        case IR_MOVSX_RM16: case IR_MOVZX_RM16: case IR_MOV_MR16: return 2;
        case IR_MOVSX_RM8: case IR_MOVZX_RM8: case IR_MOV_MR8: return 1;
        default: return 8;
    }
}
// Frame bytes [d, d + w) as a set of 8-byte cells, hashed into 32 bits (cells 256 bytes apart share a bit).
__host__ __device__ __forceinline__ uint32_t o2l_cells(int64_t d, int64_t w) {
    if (w <= 0) return 0u;
    if (w >= 248) return 0xFFFFFFFFu;
    uint32_t m = 0u;
    for (int64_t c = d >> 3; c <= ((d + w - 1) >> 3); c++) m |= 1u << ((uint32_t)c & 31u);
    return m;
}
// What op i does to frame memory. fst: cells it stores to directly. Returns the cells whose address it
// may make available to code that is not a direct [rbp + disp] access (all cells when in doubt).
__host__ __device__ inline uint32_t o2l_frame_fx(const IrOp& o, const O2Du& du, uint32_t i, uint32_t& fst) {
    fst = 0u;
    const bool seg = (o.flags & 0x30u) != 0u;
    if (ir_is_mem_op(o.op)) {
        const bool st = o2l_is_store(o.op);
        const uint8_t base = st ? o.r1 : o.r2;
        const bool idx = ir_has_idx(o);
        uint32_t fa = 0u;
        if (base == RBP && !idx && !seg && o.op != IR_LEA_IDX) {
            if (st) fst = o2l_cells((int64_t)(int32_t)(int64_t)o.imm, o2l_width(o.op));
        } else if (base == RBP || (idx && ir_idx_reg(o) == RBP)) {
            fa = 0xFFFFFFFFu;
        }
        if (st && o.op != IR_MOVSD_MX && o.op != IR_MOVSS_MX && o.r2 == RBP) fa = 0xFFFFFFFFu;   // stores the frame pointer
        return fa;
    }
    if (o.op == IR_VEX && !seg && (o.aux & (VX_MEM | VX_IDX)) == VX_MEM && o.r2 == RBP) {
        if (o.aux & VX_STORE) fst = o2l_cells((int64_t)(int32_t)(int64_t)o.imm, (int64_t)vec_mem_bytes(o.aux));
        return 0u;
    }
    if (o.op == IR_LEA && o.r2 == RBP) {
        const int32_t d = (int32_t)(int64_t)o.imm;
        int32_t cd; uint32_t cs;
        o2_lea_cover(o, cd, cs);
        // (unknown extent with a non-negative displacement: the caller's side of the frame, as in the frame-slot stage)
        if (cs == 0u) return (d >= 0) ? 0u : 0xFFFFFFFFu;
        return o2l_cells((int64_t)cd, (int64_t)cs);
    }
    switch (o.op) {
        case IR_RET: case IR_LEAVE: case IR_PROLOGUE_SUB_RSP: case IR_CALL_SYM: case IR_CALL_R64: case IR_UD2: case IR_UD2_P32:
        case IR_JMP: case IR_JCC: case IR_CLABEL: case IR_FRAME_KILL: case IR_NOP:
            return 0u;
        default: break;
    }
    if (i < 2u && ((o.op == IR_PUSH && o.r1 == RBP) || (o.op == IR_MOV_RR64 && o.r1 == RBP && o.r2 == RSP))) return 0u;
    return ((du.use | du.def) & O2_G(RBP)) ? 0xFFFFFFFFu : 0u;
}
// A "simple" op (see above): returns its result register as a set bit, 0 if the op is not simple.
// fsta: frame cells that are stored to in the region or whose address is taken in the function.
__host__ __device__ inline uint32_t o2l_simple(const IrOp& o, const O2Du& du, uint32_t fsta) {
    if (o.op == IR_NOP || (o.flags & 0x30u) != 0u) return 0u;
    const bool inv = (o.flags & IR_FL_INV) && ir_is_mem_op(o.op);   // (o2i_stage; never a frame access)
    if (!((du.prop & O2P_PURE) || inv) || (du.prop & (O2P_BAIL | O2P_STOP | O2P_BRANCH | O2P_CALL | O2P_STACK))) return 0u;
    const uint32_t x = du.def & ~O2_FLAGS;
    if (x == 0u || (x & (x - 1u)) != 0u || (x & (O2L_NEVER | O2_G(RBP)))) return 0u;
    if (du.use & O2L_NEVER) return 0u;
    if (o.op == IR_VEX && !vec_names_d(o.aux)) return 0u;
    if (o.op == IR_VEX) {       // (between registers, or a constant from .rodata; fma() stays as it was. 32 bytes only where no vzeroupper can be in the loop)
        if ((VX_AUX_L(o.aux) && !(o.aux & VX_YMM)) || ((o.aux & VX_MEM) && !vec_is_const_load(o.aux)) || vec_is_fma_scalar(VX_AUX_INSN(o.aux))) return 0u;
        return x == ((x >> 17) ? o2_x(o.r1) : O2_G(o.r1)) ? x : 0u;
    }
    if (o2l_fbit(o2l_roles(o.op) & 3u, o.r1) != x) return 0u;
    if (ir_is_mem_op(o.op) && o.op != IR_LEA_IDX) {   // a load (stores are not pure)
        if (inv) return x;
        if (o.r2 != RBP || ir_has_idx(o)) return 0u;
        if (o2l_cells((int64_t)(int32_t)(int64_t)o.imm, o2l_width(o.op)) & fsta) return 0u;
    }
    return x;
}
// Makes op o read register `to` instead of the register with set bit xb, in every field that only reads it.
__host__ __device__ inline void o2l_rename_use(IrOp& o, const O2Du& du, uint32_t xb, uint8_t to) {
    if (o.op == IR_VEX) {
        const bool xm = (xb >> 17) != 0u;
        if (!(du.def & xb)) vec_rename(o.r1, o.r2, o.aux, (uint32_t)__builtin_ctz(xb) - (xm ? 17u : 0u), to, xm, true);
        return;
    }
    const uint32_t roles = o2l_roles(o.op);
    if (ir_has_idx(o) && O2_G(ir_idx_reg(o)) == xb) o.aux = (o.aux & ~15u) | (uint32_t)(to & 15u);
    if (o.op != IR_SETCC && o2l_fbit((roles >> 2) & 3u, o.r2) == xb) o.r2 = to;
    if (!(du.def & xb) && o2l_fbit(roles & 3u, o.r1) == xb) o.r1 = to;
}
__host__ __device__ __forceinline__ void o2l_put(IrOp* ops, uint32_t s, IrOp q) {
    q.flags = (uint8_t)((q.flags & ~9u) | (ops[s].flags & 9u));   // bits 0 and 3 belong to the index, not to the op
    ops[s] = q;
}
// The slice that computes the registers `need` as they are before op `from + 1`, walking back to
// the block start blk. Returns the number of ops (0: failed) and what they write: clob_first for the
// first op met (the last of the slice), clob_rest for the others. With dst != 0xFFFFFFFF the k ops
// are also copied, in order, to ops[dst .. dst + k).
__host__ __device__ inline uint32_t o2l_slice(IrOp* ops, uint32_t blk, uint32_t from, uint32_t need, uint32_t inv0,
                                              uint32_t& clob_first, uint32_t& clob_rest, bool& heavy,
                                              uint32_t dst, uint32_t k_copy) {
    uint32_t k = 0u, steps = 0u;
    clob_first = 0u; clob_rest = 0u; heavy = false;
    need &= ~inv0;
    if (!need) return 0u;
    for (uint32_t j = from; ; j--) {
        const IrOp o = ops[j];
        if (o.op != IR_NOP && o.op != IR_FRAME_KILL) {
            const O2Du du = o2_du(o);
            if (du.def & need) {
                if (o.op == IR_LEA && (o.flags & 0x10u)) return 0u;     // (marked by opt2_run)
                // (what the copy writes where it is put: a shift by CL counts as writing EFLAGS)
                if (k == 0u) clob_first = o2_wr(du); else clob_rest |= o2_wr(du);
                if (o.op == IR_IMUL_RR64 || o.op == IR_IMUL_RR32 || o.op == IR_IMUL_RRI64 || o.op == IR_VEX || (ir_is_mem_op(o.op) && o.op != IR_LEA_IDX)) heavy = true;
                k++;
                if (dst != 0xFFFFFFFFu) { if (k > k_copy) return 0u; IrOp q = o; if (ir_is_mem_op(q.op)) q.flags &= (uint8_t)~IR_FL_INV; o2l_put(ops, dst + k_copy - k, q); }
                need = (need & ~du.def) | (du.use & ~inv0);
            }
        }
        if (!need) break;
        if (j <= blk || ++steps > 160u) return 0u;
    }
    return k;
}
// Is the slice of `need` before op from + 1 (see o2l_slice) the same k ops, in the same order, as
// ops[last - k + 1 .. last]? any_dst: the result register of the last op may differ.
__host__ __device__ inline bool o2l_slice_eq(const IrOp* ops, uint32_t blk, uint32_t from, uint32_t need, uint32_t inv0,
                                             uint32_t last, uint32_t k, bool any_dst) {
    uint32_t m = 0u, steps = 0u;
    need &= ~inv0;
    if (!need) return false;
    for (uint32_t j = from; ; j--) {
        const IrOp o = ops[j];
        if (o.op != IR_NOP && o.op != IR_FRAME_KILL) {
            const O2Du du = o2_du(o);
            if (du.def & need) {
                if (m >= k) return false;
                const IrOp q = ops[last - m];
                if (q.op != o.op || q.r2 != o.r2 || q.imm != o.imm || q.aux != o.aux || ((q.flags ^ o.flags) & 0x30u) ||
                    (q.r1 != o.r1 && !(m == 0u && any_dst))) return false;
                m++;
                need = (need & ~du.def) | (du.use & ~inv0);
            }
        }
        if (!need) break;
        if (j <= blk || ++steps > 160u) return false;
    }
    return m == k;
}
// Every group of slots filled for one value is described in the scratch words of its last slot
// (unless that is the header itself), so that a later reader of the same value can share it:
// word 3 = slots in the group, word 4 = kind | home register << 8 | slice ops << 16, word 5 = frame displacement.
#define O2L_G_REG   1u   // the slice, its last op writing the home register
#define O2L_G_REGMV 2u   // the slice, then `mov H,X`
#define O2L_G_FRAME 3u   // the slice, then a store to the frame slot
#define O2L_G_ADDR  4u   // the slice, then `lea H,[base + index * scale]`
#define O2L_G_MOVED 5u   // a moved op with its slice
// The loop counter of region t: a register C whose only definition in the region is an `add C32,1`
// that leads in a straight line to the closing `cmp C32,x; jl t`, and which is in [0, INT_MAX - 1]
// with a zero upper half whenever control is in the region and not between that add and the jl. Then C as a 64-bit
// value equals the C `int` it holds, and so does C + c for small c - which lets an index register
// that was computed as (int)(C + c), sign-extended, be replaced by C itself.
// Proof, from the code alone: by induction C < x (signed, 32 bits) holds after every back edge, so
// the increment cannot wrap. On entry the same holds because the region is entered by falling out of
// a guard `cmp C32,y; jge <behind the region>`, with only ops that leave C alone in between, and C
// was set before the guard in the same straight line to a constant in [0, INT_MAX - 1], or copied
// (plus 1 at most) from the counter of an enclosing region - which is at most INT_MAX - 1 there.
// Returns C, or 0xFF.
__host__ __device__ inline uint32_t o2l_counter(const IrOp* ops, const uint32_t* S, uint32_t n, uint32_t t) {
    uint32_t want = 0xFFu, res = 0xFFu;
    for (int level = 0; level < 4; level++) {
        const uint32_t e = O2L_E(t);
        if (e < 3u || e > n || (O2L_PF(t) & O2L_BAD)) return 0xFFu;
        // closing test
        uint32_t j = e - 1u;
        if (ops[j].op != IR_JCC || ops[j].r1 != 0xCu || (uint32_t)ops[j].imm != t || (ops[j].flags & 0x31u)) return 0xFFu;
        uint32_t st = 0u;
        do { if (j <= t + 1u || ++st > 8u) return 0xFFu; j--; } while (ops[j].op == IR_NOP && !(ops[j].flags & 1u));
        if ((ops[j].op != IR_CMP_RR32 && ops[j].op != IR_CMP_RI32) || (ops[j].flags & 0x31u)) return 0xFFu;
        const uint32_t C = ops[j].r1;
        if (C == RSP || C == RBP || C > 15u) return 0xFFu;
        if (ops[j].op == IR_CMP_RR32 && ops[j].r2 == C) return 0xFFu;
        // (the bound may be computed between the increment and the test)
        for (;;) {
            if (ops[j].flags & 1u) return 0xFFu;
            if (j <= t || ++st > 24u) return 0xFFu;
            j--;
            const IrOp o = ops[j];
            if (o.op == IR_NOP || o.op == IR_FRAME_KILL) continue;
            const O2Du du = o2_du(o);
            if ((du.prop & (O2P_STOP | O2P_BRANCH | O2P_BAIL | O2P_CALL)) || o.op == IR_CLABEL) return 0xFFu;
            if (du.def & O2_G(C)) break;
        }
        if (ops[j].op != IR_ADD_RI32 || ops[j].r1 != C || ops[j].imm != 1ull || (ops[j].flags & 0x30u)) return 0xFFu;
        if (!(O2L_D1(t) & O2_G(C)) || (O2L_D2(t) & O2_G(C))) return 0xFFu;
        if (want != 0xFFu && want != C) {
            // not the counter asked for: try the region around this one
            const uint32_t par = O2L_PF(t) & O2L_PMASK;
            if (!par) return 0xFFu;
            t = par - 1u;
            continue;
        }
        if (res == 0xFFu) res = C;
        // entry: the guard
        if (t == 0u) return 0xFFu;
        j = t; st = 0u;
        for (;;) {
            if (j == 0u || ++st > 96u) return 0xFFu;
            j--;
            const IrOp o = ops[j];
            if (o.flags & 1u) return 0xFFu;
            if (o.op == IR_NOP || o.op == IR_FRAME_KILL) continue;
            if (o.op == IR_JCC) break;
            const O2Du du = o2_du(o);
            if ((du.prop & (O2P_STOP | O2P_BRANCH | O2P_BAIL)) || (du.def & O2_G(C)) || o.op == IR_CLABEL) return 0xFFu;
        }
        if (ops[j].r1 != 0xDu || (uint32_t)ops[j].imm < e || (ops[j].flags & 0x30u)) return 0xFFu;
        st = 0u;
        do { if (j == 0u || ++st > 8u) return 0xFFu; j--; } while (ops[j].op == IR_NOP && !(ops[j].flags & 1u));
        if ((ops[j].op != IR_CMP_RR32 && ops[j].op != IR_CMP_RI32) || ops[j].r1 != C || (ops[j].flags & 0x30u)) return 0xFFu;
        if (ops[j].op == IR_CMP_RR32 && ops[j].r2 == C) return 0xFFu;
        // entry: the initial value, set in the same straight line (no branch target from there to the guard)
        bool plus1 = false;
        st = 0u;
        for (;;) {
            if (ops[j].flags & 1u) return 0xFFu;
            if (j == 0u || ++st > 48u) return 0xFFu;
            j--;
            const IrOp o = ops[j];
            if (o.op == IR_NOP || o.op == IR_FRAME_KILL) continue;
            const O2Du du = o2_du(o);
            if ((du.prop & (O2P_STOP | O2P_BRANCH | O2P_BAIL)) || o.op == IR_CLABEL || (o.flags & 0x30u)) return 0xFFu;
            if (!(du.def & O2_G(C))) continue;
            if ((o.op == IR_MOV_RI32 || o.op == IR_MOV_RI64) && o.r1 == C && o.imm <= (plus1 ? 0x7FFFFFFDull : 0x7FFFFFFEull)) return res;
            if (o.op == IR_ADD_RI32 && o.r1 == C && o.imm == 1ull && !plus1) { plus1 = true; continue; }
            if (o.op == IR_MOV_RR32 && o.r1 == C && o.r2 != C && o.r2 < 16u && o.r2 != RSP && o.r2 != RBP) {
                // a copy of another register: that one must be the counter of a region around this op
                want = o.r2;
                const uint32_t in = O2L_LP(j);
                if (!in) return 0xFFu;
                t = in - 1u;
                break;
            }
            return 0xFFu;
        }
        if (want == 0xFFu) return 0xFFu;
    }
    return 0xFFu;
}
__host__ __device__ inline uint32_t o2l_pick_gpr(uint32_t cand) {
    static const uint8_t pref[14] = {R11, R10, R9, R8, RSI, RDI, RDX, RCX, RAX, RBX, R12, R13, R14, R15};
    for (int c = 0; c < 14; c++) if (cand & O2_G(pref[c])) return pref[c];
    return 0xFFu;
}
// One region, by the lane that owns its header t. dry: only tell whether anything might be hoisted
// (needs no liveness). Otherwise hoists into the NOPs at the start of the region and returns the
// index of the new loop top (t if no slot was used, 0xFFFFFFFF if nothing at all was changed).
// fh_disp: displacement of the first frame slot this region may use for hoisted values (0: none),
// the second is 8 below; fh_used: set to the number used.
__host__ __device__ inline uint32_t o2l_region(IrOp* ops, const uint32_t* L, uint32_t* S, uint32_t n, uint32_t t,
                                               uint32_t fa, uint32_t saved, bool own_reg, bool dry,
                                               int32_t fh_disp, uint32_t& fh_used, uint32_t fh_max = 2u) {
    fh_used = 0u;
    uint32_t nl = 0u;   // registers whose live range the changes extend inside the region
    const uint32_t e = O2L_E(t);
    const uint32_t d1 = O2L_D1(t), d2 = O2L_D2(t), fsta = O2L_X(t) | fa;
    uint32_t ref = d1 | O2L_U(t);            // registers the region mentions
    uint32_t inv0 = ~d1 & ~O2L_NEVER;        // registers that hold one value while control is in the region
    uint32_t lt = dry ? 0u : L[t];           // live where the slots are
    uint32_t s = t, s_end = t;
    if (!dry) {
        while (s_end + 1u < e && ops[s_end].op == IR_NOP && (s_end == t || !(ops[s_end].flags & 1u))) s_end++;
    }
    const uint32_t lt0 = lt;
    bool chg = false;
    // loop counter and the register that currently holds counter + aoff (see o2l_counter)
    const uint32_t C = O2L_CTR(t) ? (O2L_CTR(t) - 1u) : 0xFFu;
    // ... and the counters of the regions around this one: they hold everywhere in here. (Not in a dry
    // run: their owners are still writing them.)
    uint32_t cmask = (C != 0xFFu) ? O2_G(C) : 0u;
    if (!dry) {
        uint32_t guard = 0u;
        for (uint32_t a = O2L_PF(t) & O2L_PMASK; a && guard++ < 8u; a = O2L_PF(a - 1u) & O2L_PMASK)
            if (O2L_CTR(a - 1u) && !(O2L_PF(a - 1u) & O2L_BAD)) cmask |= O2_G(O2L_CTR(a - 1u) - 1u);
        cmask &= ~(d1 & ~((C != 0xFFu) ? O2_G(C) : 0u));   // (an outer counter is never written in here; make sure)
    }
    bool a64 = false;
    uint32_t A = 0xFFu, AB = 0xFFu; int64_t aoff = 0;   // register A == counter AB + aoff
    uint32_t inv = inv0, blk = s_end;
    for (uint32_t i = s_end; i < e; i++) {
        if (i != t && O2L_E(i) != 0u) {      // an inner region: not ours
            i = O2L_E(i) - 1u; inv = inv0; blk = i + 1u; A = 0xFFu;
            continue;
        }
        IrOp o = ops[i];
        if ((o.flags & 1u) || o.op == IR_CLABEL) { inv = inv0; blk = i; A = 0xFFu; }
        if (o.op == IR_NOP || o.op == IR_CLABEL || o.op == IR_FRAME_KILL) continue;
        // ---- the loop counter as index ----
        bool alias_op = false;
        if (cmask && (o.flags & 0x30u) == 0u) {
            if ((o.op == IR_MOVSXD_RR || o.op == IR_MOV_RR32 || o.op == IR_MOV_RR64) && o.r2 < 16u && (cmask & O2_G(o.r2)) &&
                o.r1 < 16u && !(cmask & O2_G(o.r1))) {
                if (dry && o.op == IR_MOVSXD_RR) return 1u;
                A = o.r1; AB = o.r2; aoff = 0; a64 = true; alias_op = true;   // the register equals the counter in all 64 bits
            } else if (A != 0xFFu) {
                const bool add = (o.op == IR_ADD_RI32 || o.op == IR_ADD_RI64), sub = (o.op == IR_SUB_RI32 || o.op == IR_SUB_RI64);
                if ((add || sub) && o.r1 == A) {
                    const bool w64 = (o.op == IR_ADD_RI64 || o.op == IR_SUB_RI64);
                    const int64_t c = (int64_t)(int32_t)(uint32_t)o.imm;
                    aoff += add ? c : -c;
                    if (!w64) a64 = false;   // only the low 32 bits are counter + aoff now
                    if (aoff < -0x100000 || aoff > 0x100000) A = 0xFFu;
                    alias_op = true;
                } else if (o.op == IR_MOVSXD_RR && o.r2 == A && o.r1 < 16u && !(cmask & O2_G(o.r1))) {
                    // (int)(counter + aoff), sign-extended: exact when it cannot exceed INT_MAX
                    if (aoff <= 1) { A = o.r1; a64 = true; alias_op = true; } else A = 0xFFu;
                } else if (a64 && ir_is_mem_op(o.op) && ir_has_idx(o) && ir_idx_reg(o) == A) {
                    const int64_t nd = (int64_t)(int32_t)(int64_t)o.imm + aoff * (int64_t)(1u << ir_idx_scale(o));
                    if (o2_fits32(nd) && !dry) {
                        o.aux = (o.aux & ~15u) | AB; o.imm = (uint64_t)nd;
                        ops[i] = o; chg = true; nl |= O2_G(AB);
                    }
                }
                if (A != 0xFFu && !alias_op && a64 && aoff == 0 && !dry) {
                    // any other plain read of the copy: read the counter
                    const O2Du du0 = o2_du(o);
                    if (du0.use & O2_G(A)) {
                        const IrOp o0 = o;
                        o2l_rename_use(o, du0, O2_G(A), (uint8_t)AB);
                        if (o.r1 != o0.r1 || o.r2 != o0.r2 || o.aux != o0.aux) { ops[i] = o; chg = true; nl |= O2_G(AB); }
                    }
                }
            }
        }
        const O2Du du = o2_du(o);
        if (cmask && !alias_op && A != 0xFFu && (du.def & O2_G(A))) A = 0xFFu;
        if (C != 0xFFu && (du.def & O2_G(C))) { cmask &= ~O2_G(C); if (AB == C) A = 0xFFu; }   // behind the increment
        const uint32_t X = o2l_simple(o, du, fsta);
        uint32_t cf, cr; bool heavy;
        if (X && !(du.use & ~inv)) {
            // ---- an invariant op ----
            if (!(d2 & X)) {
                if (dry) return 1u;
                const uint32_t fl_out = (i + 1u < n) ? L[i + 1u] : O2_ALL;
                if (!(lt & X) && (!o2_fl_wr(du) || !(fl_out & O2_FLAGS))) {
                    const uint32_t k = o2l_slice(ops, blk, i, X, inv0, cf, cr, heavy, 0xFFFFFFFFu, 0u);
                    if (k && s + k <= s_end && !(((cf & ~X) | cr) & lt)) {
                        o2l_slice(ops, blk, i, X, inv0, cf, cr, heavy, s, k);
                        s += k;
                        if (s - 1u > t) { O2L_D1(s - 1u) = k; O2L_D2(s - 1u) = O2L_G_MOVED; }
                        ops[i].op = IR_NOP;
                        inv0 |= X; inv |= X; lt |= X; nl |= X;
                        continue;
                    }
                }
            }
            inv |= X;
            continue;
        }
        // ---- an op that is not invariant: does it read computed invariant values? ----
        uint32_t cu = du.use & inv & ~inv0;
        bool wr = false;
        if (cu && (own_reg || dry) && ir_is_mem_op(o.op) && ir_has_idx(o)) {
            // an indexed address with invariant base and index: one register for the sum
            const uint8_t base = o2l_is_store(o.op) ? o.r1 : o.r2;
            const uint32_t ab = O2_G(base) | O2_G(ir_idx_reg(o));
            if (!(ab & ~inv) && (ab & cu) && i > blk) {
                const uint32_t k = o2l_slice(ops, blk, i - 1u, ab, inv0, cf, cr, heavy, 0xFFFFFFFFu, 0u);
                if (k && (k >= 2u || heavy)) {
                    if (dry) return 1u;
                    // the same address already in a register?
                    uint32_t H = 0xFFu; bool shared = false;
                    for (uint32_t g = s; g > t + 1u;) {
                        g--;
                        const uint32_t len = O2L_D1(g), rec = O2L_D2(g);
                        if (len == 0u || len > g - t + 1u) break;
                        if ((rec & 0xFFu) == O2L_G_ADDR && (rec >> 16) == k && ops[g].r2 == base && ops[g].aux == o.aux &&
                            o2l_slice_eq(ops, blk, i - 1u, ab, inv0, g - 1u, k, false)) { H = (rec >> 8) & 0xFFu; shared = true; break; }
                        g -= len - 1u;
                    }
                    if (!shared) {
                        const uint32_t cand = ~ref & ~lt & 0xFFFFu & ~(O2_G(RSP) | O2_G(RBP)) & (O2_CALLER_SAVED | saved);
                        H = o2l_pick_gpr(cand);
                        if (H != 0xFFu && !(s + k + 1u <= s_end && !((cf | cr) & lt))) H = 0xFFu;
                    }
                    if (H != 0xFFu) {
                        if (!shared) {
                            o2l_slice(ops, blk, i - 1u, ab, inv0, cf, cr, heavy, s, k);
                            o2l_put(ops, s + k, IrOp{IR_LEA_IDX, (uint8_t)H, base, 0, o.aux, 0ull});
                            s += k + 1u;
                            O2L_D1(s - 1u) = k + 1u; O2L_D2(s - 1u) = O2L_G_ADDR | (H << 8) | (k << 16);
                        }
                        if (o2l_is_store(o.op)) o.r1 = (uint8_t)H; else o.r2 = (uint8_t)H;
                        o.aux = 0u;
                        if (o.op == IR_LEA_IDX) o.op = IR_LEA;
                        wr = true;
                        const uint32_t hb = O2_G(H);
                        inv0 |= hb; inv |= hb; lt |= hb; ref |= hb; nl |= hb;
                        cu &= ~ab;
                    }
                }
            }
        }
        while (cu) {
            uint32_t xb = cu & (0u - cu);
            cu &= ~xb;
            // the op that computed it
            uint32_t p = i; bool found = false; uint32_t steps = 0u;
            while (p > blk && steps++ < 160u) { p--; if (ops[p].op != IR_NOP && (o2_du(ops[p]).def & xb)) { found = true; break; } }
            if (!found) continue;
            const IrOp po = ops[p];
            const bool xmm = (xb >> 17) != 0u;
            if ((po.flags & 0x30u) == 0u && (po.op == IR_MOV_RR64 || po.op == IR_MOVAPS_XX) &&
                (o2l_fbit(xmm ? 2u : 1u, po.r2) & inv0)) {
                // a copy of a register the region never writes: read that register
                if (!dry) { o2l_rename_use(o, du, xb, po.r2); wr = true; nl |= o2l_fbit(xmm ? 2u : 1u, po.r2); }
                continue;
            }
            if (!own_reg && !dry) continue;
            const uint32_t k = o2l_slice(ops, blk, p, xb, inv0, cf, cr, heavy, 0xFFFFFFFFu, 0u);
            if (!k || !(k >= 2u || heavy)) continue;
            if (dry) return 1u;
            const O2Du pdu = o2_du(po);
            const bool nd = !(pdu.use & xb);   // the last op does not read its own result register
            const uint32_t fl_out = (p + 1u < n) ? L[p + 1u] : O2_ALL;
            if (o2_fl_wr(pdu) && (fl_out & O2_FLAGS)) continue;
            const uint32_t clob = cr | (cf & ~xb) | (nd ? 0u : xb);
            uint32_t H = 0xFFu;
            // the same value already hoisted in this round? Then share its register or frame slot.
            {
                bool shared = false;
                for (uint32_t g = s; g > t + 1u;) {
                    g--;
                    const uint32_t len = O2L_D1(g), rec = O2L_D2(g), kd = rec & 0xFFu;
                    if (len == 0u || len > g - t + 1u) break;
                    if ((rec >> 16) == k && kd >= O2L_G_REG && kd <= O2L_G_FRAME) {
                        const bool gx = (kd == O2L_G_REG) ? (ops[g].op == IR_VEX ? vec_du(ops[g].r1, ops[g].r2, ops[g].aux).xdef != 0u : (o2l_roles(ops[g].op) & 3u) == 2u) :
                                        (kd == O2L_G_REGMV) ? (ops[g].op == IR_MOVAPS_XX) : (ops[g].op == IR_MOVSD_MX);
                        if (gx == xmm && o2l_slice_eq(ops, blk, p, xb, inv0, (kd == O2L_G_REG) ? g : (g - 1u), k, kd == O2L_G_REG)) {
                            if (kd == O2L_G_FRAME) {
                                ops[p] = IrOp{(uint8_t)(xmm ? IR_MOVSD_XM : IR_MOV_RM64), po.r1, RBP, (uint8_t)(po.flags & 9u), 0u, (uint64_t)(int64_t)(int32_t)O2L_U(g)};
                                chg = true;
                            } else {
                                const uint32_t Hs = (rec >> 8) & 0xFFu;
                                ops[p] = IrOp{(uint8_t)(xmm ? IR_MOVAPS_XX : IR_MOV_RR64), po.r1, (uint8_t)Hs, (uint8_t)(po.flags & 9u), 0u, 0ull};
                                o2l_rename_use(o, du, xb, (uint8_t)Hs);
                                wr = true;
                                nl |= xmm ? o2_x((uint8_t)Hs) : O2_G(Hs);
                            }
                            shared = true;
                            break;
                        }
                    }
                    g -= len - 1u;
                }
                if (shared) continue;
            }
            if (xmm) {
                const uint32_t cand = ~ref & ~lt & 0x7FFE0000u;
                for (uint32_t r = 13u; ; r--) { if (cand & o2_x((uint8_t)r)) { H = r; break; } if (r == 0u) break; }
            } else {
                const uint32_t cand = ~ref & ~lt & 0xFFFFu & ~(O2_G(RSP) | O2_G(RBP)) & (O2_CALLER_SAVED | saved);
                H = o2l_pick_gpr(cand);
            }
            if (H == 0xFFu) {
                // no register: a frame slot, if the slice is worth a load per iteration
                if (po.op == IR_VEX || po.op == IR_MOVAPS_XX) continue;         // (a slot has 8 bytes)
                if (fh_disp == 0 || fh_used >= fh_max || !(k >= 3u || (heavy && k >= 2u))) continue;
                if (((cf | cr) & lt) || s + k + 1u > s_end) continue;
                const uint64_t D = (uint64_t)(int64_t)(fh_disp - 8 * (int32_t)fh_used);
                fh_used++;
                o2l_slice(ops, blk, p, xb, inv0, cf, cr, heavy, s, k);
                o2l_put(ops, s + k, IrOp{(uint8_t)(xmm ? IR_MOVSD_MX : IR_MOV_MR64), RBP, po.r1, 0, 0u, D});
                s += k + 1u;
                O2L_D1(s - 1u) = k + 1u; O2L_D2(s - 1u) = O2L_G_FRAME | (k << 16); O2L_U(s - 1u) = (uint32_t)D;
                ops[p] = IrOp{(uint8_t)(xmm ? IR_MOVSD_XM : IR_MOV_RM64), po.r1, RBP, (uint8_t)(po.flags & 9u), 0u, D};
                continue;
            }
            if ((clob & lt) || s + k + (nd ? 0u : 1u) > s_end) continue;
            o2l_slice(ops, blk, p, xb, inv0, cf, cr, heavy, s, k);
            if (nd) ops[s + k - 1u].r1 = (uint8_t)H;
            else o2l_put(ops, s + k, IrOp{(uint8_t)(xmm ? IR_MOVAPS_XX : IR_MOV_RR64), (uint8_t)H, po.r1, 0, 0u, 0ull});
            s += k + (nd ? 0u : 1u);
            if (s - 1u > t) { O2L_D1(s - 1u) = k + (nd ? 0u : 1u); O2L_D2(s - 1u) = (nd ? O2L_G_REG : O2L_G_REGMV) | (H << 8) | (k << 16); }
            ops[p] = IrOp{(uint8_t)(xmm ? IR_MOVAPS_XX : IR_MOV_RR64), po.r1, (uint8_t)H, (uint8_t)(po.flags & 9u), 0u, 0ull};
            o2l_rename_use(o, du, xb, (uint8_t)H);
            wr = true;
            const uint32_t hb = xmm ? o2_x((uint8_t)H) : O2_G(H);
            inv0 |= hb; inv |= hb; lt |= hb; ref |= hb; nl |= hb;
        }
        if (wr) ops[i] = o;
        inv &= ~du.def;
    }
    if (dry) return 0u;
    // For the liveness update (see o2_loop_stage): what became live in the region, what was live at
    // its start, and every register the filled slots mention.
    uint32_t us = 0u;
    for (uint32_t i = t; i < s; i++) { const O2Du du = o2_du(ops[i]); us |= (du.use | du.def) & ~O2_FLAGS; }
    O2L_D1(t) = nl; O2L_D2(t) = lt0; O2L_U(t) = us;
    return (s != t || nl != 0u || chg) ? s : 0xFFFFFFFFu;
}

// Register liveness of the whole function into L (the same iteration as in opt2_run). False: no fixed point.
template <class SY>
__device__ inline bool o2l_liveness(SY& sy, IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ L,
                                    O2Pre* __restrict__ P, uint32_t c_s, uint32_t c_e) {
    for (uint32_t i = c_s; i < c_e; i++) { P[i] = o2_pre(ops[i], o2_du(ops[i]), n); L[i] = 0u; }
    sy.sync();
    bool again = true;
    uint32_t iters = 0u;
    while (again && iters < 200u) {
        uint32_t my_ch = 0u;
        uint32_t nxt = (c_e < n) ? L[c_e] : O2_ALL;
        for (uint32_t i = c_e; i-- > c_s;) {
            const O2Pre p = P[i];
            uint32_t out = (p.nx & O2_NX_STOP) ? 0u : nxt;
            const uint32_t bt = p.nx & O2_NX_OUT;
            if (bt) out |= (bt == O2_NX_OUT) ? O2_ALL : L[bt - 1u];
            nxt = p.use | (out & ~p.def);
            if (nxt != L[i]) { L[i] = nxt; my_ch = 1u; }
        }
        again = sy.any(my_ch != 0u);
        iters++;
    }
    return !again;
}
// Rebuilds the branch-target marks (flag bits 0 and 3) from the branches.
template <class SY>
__device__ inline void o2l_marks(SY& sy, IrOp* __restrict__ ops, uint32_t n, uint32_t c_s, uint32_t c_e) {
    for (uint32_t i = c_s; i < c_e; i++) ops[i].flags &= (uint8_t)~9u;
    sy.sync();
    for (uint32_t i = c_s; i < c_e; i++) {
        if (ops[i].op == IR_JMP || ops[i].op == IR_JCC) {
            const uint32_t t = (uint32_t)ops[i].imm;
            if (t < n) o2_mark_target(ops, t, false);
        }
    }
    sy.sync();
}

template <class SY>
__device__ inline void o2_loop_stage(SY& sy, uint32_t lane, IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ L,
                                     O2Pre* __restrict__ P, uint32_t* __restrict__ S, IrFuncMeta* fm, uint32_t passes,
                                     uint32_t c_s, uint32_t c_e, uint32_t fhn = 2u) {   // fhn: frame slots per nesting depth
    if (n > O2L_PMASK) return;
    uint32_t saved = 0u;   // callee-saved registers the function saves and restores
    if (fm != nullptr) {
        static const uint8_t CSR[5] = {RBX, R12, R13, R14, R15};
        const uint32_t m = (uint32_t)fm->used_callee_mask;
        for (int r = 0; r < 5; r++) if ((m >> r) & 1u) saved |= O2_G(CSR[r]);
    }
    const bool own_reg = (passes & (1u << 21)) != 0u;
    // Frame slots for hoisted values go below the frame as it is now (the standard prologue only).
    uint32_t my_f0 = 0u;
    if (lane == 0u && (passes & (1u << 22)) && c_e >= 8u && ops[0].op == IR_PUSH && ops[0].r1 == RBP &&
        ops[1].op == IR_MOV_RR64 && ops[1].r1 == RBP && ops[1].r2 == RSP) {
        for (uint32_t i = 2u; i < 8u; i++)
            if (ops[i].op == IR_PROLOGUE_SUB_RSP && ops[i].imm < 0x10000000ull && (ops[i].imm & 15ull) == 0ull) { my_f0 = (uint32_t)ops[i].imm + 1u; break; }
    }
    const uint32_t f0 = sy.max_all(my_f0);   // frame size + 1, 0 = no frame slots
    uint32_t my_fh = 0u;                     // frame slots used, as highest slot number + 1
    bool changed = false, dce_due = false, have_L = false;
    uint32_t hnext = 0u;
    // (A round is a dozen passes over the whole function. A very long function gets one, for its
    // innermost loops: more would hold up the whole kernel for little.)
    const int max_rounds = (n > O2L_LONG_FN) ? 1 : 4;
    for (int round = 0; round < max_rounds; round++) {
        // ---- branch-target marks, regions ----
        // (S words 0 and 2 keep the values of the round before: the iteration below then starts next to
        // its fixed point, which does not depend on where it starts)
        for (uint32_t i = c_s; i < c_e; i++) {
            ops[i].flags &= (uint8_t)~9u;
            if (round == 0) { O2L_LP(i) = 0u; O2L_PF(i) = 0u; }
            O2L_EW(i) = 0u; O2L_D1(i) = 0u; O2L_D2(i) = 0u; O2L_U(i) = 0u; O2L_X(i) = 0u;
        }
        // The originals of what the round before copied are dead: remove them. (L is an upper bound
        // of the liveness by then, see below.)
        if (dce_due && (passes & 4u)) o2_dce_chunk(ops, L, n, c_s, c_e);
        dce_due = false;
        sy.sync();
        uint32_t my_be = 0u;
        for (uint32_t i = c_s; i < c_e; i++) {
            if (ops[i].op != IR_JMP && ops[i].op != IR_JCC) continue;
            const uint32_t t = (uint32_t)ops[i].imm;
            if (t < n) o2_mark_target(ops, t, false);
            if (t <= i) { atomicMax(&O2L_EW(t), i + 1u); my_be = 1u; }
        }
        if (!sy.any(my_be != 0u)) break;
        // innermost region of every op and parent of every region: each chunk continues from the state
        // at the end of the chunk before it, until nothing changes (the fixed point is unique)
        {
            bool again = true; uint32_t iters = 0u;
            while (again && iters < 48u) {
                uint32_t cur = (c_s > 0u && c_s < n) ? O2L_LP(c_s - 1u) : 0u;
                sy.sync();
                uint32_t my_ch = 0u;
                for (uint32_t i = c_s; i < c_e; i++) {
                    uint32_t guard = 0u;
                    while (cur && O2L_E(cur - 1u) <= i && guard++ < 64u) cur = O2L_PF(cur - 1u) & O2L_PMASK;
                    if (O2L_E(i) != 0u) {
                        uint32_t dep = cur ? (O2L_DEPTH(O2L_PF(cur - 1u)) + 1u) : 0u;
                        if (dep > 15u) dep = 15u;
                        const uint32_t pf = cur | (dep << 24);
                        if (O2L_PF(i) != pf) { O2L_PF(i) = pf; my_ch = 1u; }
                        cur = i + 1u;
                    } else if (O2L_PF(i) != 0u) {
                        O2L_PF(i) = 0u;   // was a header in the round before
                    }
                    if (O2L_LP(i) != cur) { O2L_LP(i) = cur; my_ch = 1u; }
                }
                again = sy.any(my_ch != 0u);
                iters++;
            }
            if (again) break;
        }
        // ---- what each region writes and reads; which regions are usable ----
        uint32_t my_fa = 0u;
        {
            uint32_t cur = 0u, a1 = 0u, a2 = 0u, au = 0u, af = 0u;
            for (uint32_t i = c_s; i <= c_e; i++) {
                const uint32_t r = (i < c_e) ? O2L_LP(i) : 0u;
                if (r != cur || i == c_e) {
                    if (cur && (a1 | au | af)) {
                        uint32_t guard = 0u;
                        for (uint32_t a = cur; a && guard++ < 64u; a = O2L_PF(a - 1u) & O2L_PMASK) {
                            if (a2) atomicOr(&O2L_D2(a - 1u), a2);
                            if (a1) { const uint32_t old = atomicOr(&O2L_D1(a - 1u), a1); if (old & a1) atomicOr(&O2L_D2(a - 1u), old & a1); }
                            if (au) atomicOr(&O2L_U(a - 1u), au);
                            if (af) atomicOr(&O2L_X(a - 1u), af);
                        }
                    }
                    cur = r; a1 = 0u; a2 = 0u; au = 0u; af = 0u;
                }
                if (i == c_e) break;
                if (O2L_E(i) != 0u) {   // proper nesting: no enclosing region may end before this one
                    if (O2L_E(i) - i > O2L_MAX_SPAN) atomicOr(&O2L_PF(i), O2L_BAD);
                    uint32_t guard = 0u;
                    for (uint32_t a = O2L_PF(i) & O2L_PMASK; a && guard++ < 64u; a = O2L_PF(a - 1u) & O2L_PMASK) {
                        if (O2L_E(i) > O2L_E(a - 1u)) { atomicOr(&O2L_PF(i), O2L_BAD); atomicOr(&O2L_PF(a - 1u), O2L_BAD); }
                        atomicOr(&O2L_PF(a - 1u), O2L_HBIT(guard));   // (guard = levels between the two)
                    }
                    if (guard >= 64u) atomicOr(&O2L_PF(i), O2L_BAD);
                }
                const IrOp o = ops[i];
                if (o.op == IR_NOP) continue;
                const O2Du du = o2_du(o);
                if (du.prop & O2P_BRANCH) {   // single entry: every region that holds the target must hold the branch
                    const uint32_t T = (uint32_t)o.imm;
                    if (T < n) {
                        uint32_t guard = 0u;
                        for (uint32_t a = O2L_LP(T); a && guard++ < 64u; a = O2L_PF(a - 1u) & O2L_PMASK)
                            if (i < a - 1u || i >= O2L_E(a - 1u)) atomicOr(&O2L_PF(a - 1u), O2L_BAD);
                        if (guard >= 64u) { for (uint32_t a = O2L_LP(T), g = 0u; a && g++ < 64u; a = O2L_PF(a - 1u) & O2L_PMASK) atomicOr(&O2L_PF(a - 1u), O2L_BAD); }
                    }
                }
                uint32_t fst;
                my_fa |= o2l_frame_fx(o, du, i, fst);
                if (cur) { a2 |= a1 & du.def; a1 |= du.def; au |= du.use; af |= fst; }
            }
        }
        const uint32_t fa = sy.or_all(my_fa);
        // ---- anything to do? The lowest height not handled yet that has a candidate is this round's. ----
        uint32_t my_pot = 0u, fhu = 0u;
        for (uint32_t t = c_s; t < c_e; t++) {
            if (O2L_E(t) == 0u || (O2L_PF(t) & O2L_BAD) || O2L_DEPTH(O2L_PF(t)) >= 15u) continue;
            if (passes & (1u << 23)) {
                const uint32_t ctr = o2l_counter(ops, S, n, t);
                if (ctr < 16u) atomicOr(&O2L_EW(t), (ctr + 1u) << 24);
            }
            if (o2l_region(ops, L, S, n, t, fa, saved, own_reg, true, 0, fhu)) {
                atomicOr(&O2L_PF(t), O2L_POT);
                const uint32_t h = o2l_height(O2L_PF(t));
                if (h >= hnext) my_pot |= 1u << h;
            }
        }
        const uint32_t hsel = sy.or_all(my_pot);
        if (hsel == 0u) break;
        uint32_t hcur = 0u;
        while (!((hsel >> hcur) & 1u)) hcur++;
        hnext = hcur + 1u;
        // ---- make room: slide the first ops of each such region up to its first branch target ----
        for (uint32_t t = c_s; t < c_e; t++) {
            if (O2L_E(t) == 0u || !(O2L_PF(t) & O2L_POT) || o2l_height(O2L_PF(t)) > hcur) continue;
            const uint32_t e = O2L_E(t);
            uint32_t x = t + 1u;   // [t, x): up to the first branch target, never the last back edge
            while (x + 1u < e && !(ops[x].flags & 1u) && ops[x].op != IR_CLABEL) x++;
            if (x >= e) continue;
            uint32_t w = x;
            const uint32_t l0 = L[t];
            for (uint32_t r = x; r-- > t;) {
                if (ops[r].op == IR_NOP) continue;
                w--;
                if (w != r) {
                    o2l_put(ops, w, ops[r]);
                    ops[r].op = IR_NOP; ops[r].flags &= (uint8_t)9u;
                    if (have_L) L[w] = L[r];   // the live-in set travels with the op
                }
            }
            if (have_L) for (uint32_t i = t; i < w; i++) L[i] = l0;
        }
        sy.sync();
        // Liveness is computed once. Later rounds work on an upper bound of it, kept up to date below:
        // a register counted as live, or a region counted as writing one, only prevents a hoist.
        if (!have_L) { if (!o2l_liveness(sy, ops, n, L, P, c_s, c_e)) break; have_L = true; }
        // ---- hoist ----
        uint32_t my_h = 0u;
        for (uint32_t t = c_s; t < c_e; t++) {
            if (O2L_E(t) == 0u) continue;
            uint32_t nt = 0u;
            const uint32_t dep = O2L_DEPTH(O2L_PF(t)), h = o2l_height(O2L_PF(t));
            bool done = false;
            if ((O2L_PF(t) & O2L_POT) && h <= hcur) {
                const bool ren = own_reg && h == hcur && hcur < 3u;
                const int32_t fhd = (f0 != 0u && dep < 8u) ? -(int32_t)(f0 - 1u + 8u * (fhn * dep + 1u)) : 0;
                const uint32_t s = o2l_region(ops, L, S, n, t, fa, saved, ren, false, fhd, fhu, fhn);
                if (s != 0xFFFFFFFFu) { done = true; my_h = 1u; if (s != t) nt = s; }
                if (fhu && fhn * dep + fhu > my_fh) my_fh = fhn * dep + fhu;
            }
            if (!done) O2L_D1(t) = 0u;
            O2L_X(t) = nt;
        }
        const bool hoisted = sy.any(my_h != 0u);
        if (!hoisted) continue;   // (higher regions may still have something)
        changed = true;
        // Liveness after the changes, as an upper bound. Inside a region (and all regions in it) the
        // registers in word 3 of its header became live: the new registers H, the moved results, the
        // registers a reader now takes directly. The filled slots get what was live at the region's
        // start plus every register they mention. Nothing changes in front of the slots (what a
        // copied slice reads was live there already: the original op read it inside the region) nor
        // behind the region (the registers that became live are not read there, or were live already).
        {
            uint32_t cur = 0u, m = 0u;
            for (uint32_t i = c_s; i < c_e; i++) {
                const uint32_t r = O2L_LP(i);
                if (r != cur) {
                    cur = r; m = 0u;
                    uint32_t guard = 0u;
                    for (uint32_t a = r; a && guard++ < 64u; a = O2L_PF(a - 1u) & O2L_PMASK) m |= O2L_D1(a - 1u);
                }
                uint32_t add = m;
                if (r && O2L_X(r - 1u) != 0u && i < O2L_X(r - 1u)) add |= O2L_D2(r - 1u) | O2L_U(r - 1u);
                if (add) L[i] |= add;
            }
        }
        for (uint32_t i = c_s; i < c_e; i++) {
            if (ops[i].op != IR_JMP && ops[i].op != IR_JCC) continue;
            const uint32_t t = (uint32_t)ops[i].imm;
            if (t < n && O2L_E(t) != 0u && O2L_X(t) != 0u) ops[i].imm = (uint64_t)O2L_X(t);
        }
        sy.sync();
        dce_due = true;
    }
    // Final clean-up on exact liveness (the upper bound used between rounds leaves a few dead ops
    // behind). The branch-target marks are exact unless the last round moved a loop top.
    if (changed) {
        if (o2l_liveness(sy, ops, n, L, P, c_s, c_e) && (passes & 4u)) o2_dce_chunk(ops, L, n, c_s, c_e);
        sy.sync();
        if (dce_due) o2l_marks(sy, ops, n, c_s, c_e);
    }
    const uint32_t fh = sy.max_all(my_fh);
    if (fh != 0u && f0 != 0u && lane == 0u) {
        for (uint32_t i = 2u; i < 8u && i < c_e; i++)
            if (ops[i].op == IR_PROLOGUE_SUB_RSP) { ops[i].imm = (uint64_t)(f0 - 1u) + (uint64_t)((8u * fh + 15u) & ~15u); break; }
    }
    sy.sync();
}
#undef O2L_LP
#undef O2L_E
#undef O2L_EW
#undef O2L_CTR
#undef O2L_PF
#undef O2L_D1
#undef O2L_D2
#undef O2L_U
#undef O2L_X

// ---- core1: a frame address that is only the base of the next memory operands ----
// `lea R,[rbp+D]; ...; mov eax,[R+rax*4+d]` -> `mov eax,[rbp+rax*4+D+d]` when every use of R up to
// its next definition is the base of a memory operand and that definition comes before any branch or
// label. The value pass leaves these alone on purpose: the lea is what tells the frame-slot stage and
// the loop stage which object a computed address points into. Here, behind both, nobody asks any more
// (under GPUCC_OPT2 bit 6, the switch for indexed operands). Works inside one chunk and needs no liveness.
//
// With it, under bit 4 (narrowing): an in-place extension whose value is only stored narrower.
// `movzx eax,ax; mov [rcx],ax` - the cast to the type of the left side that an assignment `p->w = v`
// ends with - goes away when the register is written again before anything else reads it.
#define O2C_ADDR (1u << 6)
__device__ inline void o2c_addr_chunk(IrOp* __restrict__ ops, uint32_t c_s, uint32_t c_e, uint32_t passes) {
    for (uint32_t i = c_s; i < c_e; i++) {
        const IrOp o = ops[i];
        if ((passes & 16u) && o.r1 == o.r2 && o.r1 != RSP && (o.flags & 0x30u) == 0u &&
            (o.op == IR_MOVZX_RR8 || o.op == IR_MOVSX_RR8 || o.op == IR_MOVZX_RR16 || o.op == IR_MOVSX_RR16 ||
             o.op == IR_MOV_RR32 || o.op == IR_MOVSXD_RR)) {
            const uint32_t we = (o.op == IR_MOVZX_RR8 || o.op == IR_MOVSX_RR8) ? 1u : ((o.op == IR_MOVZX_RR16 || o.op == IR_MOVSX_RR16) ? 2u : 4u);
            const uint32_t rb = O2_G(o.r1);
            bool stored = false, ok = false;
            for (uint32_t j = i + 1u; j < c_e && j < i + 24u; j++) {
                const IrOp q = ops[j];
                if (q.flags & 1u) break;   // reached from elsewhere
                if (q.op == IR_NOP || q.op == IR_FRAME_KILL) continue;
                const O2Du du = o2_du(q);
                if (du.prop & (O2P_BRANCH | O2P_STOP | O2P_BAIL)) break;
                if (du.use & rb) {
                    const uint32_t ws = (q.op == IR_MOV_MR8) ? 1u : ((q.op == IR_MOV_MR16) ? 2u : ((q.op == IR_MOV_MR32) ? 4u : 0u));
                    if (ws == 0u || ws > we || q.r2 != o.r1 || q.r1 == o.r1 || (ir_has_idx(q) && ir_idx_reg(q) == o.r1)) break;
                    stored = true;
                    continue;   // (a store defines no register)
                }
                if (du.def & rb) { ok = true; break; }
            }
            if (ok && stored) ops[i].op = IR_NOP;
            continue;
        }
        if (o.op != IR_LEA || o.r2 != RBP || o.r1 == RSP || o.r1 == RBP || (o.flags & 0x30u)) continue;
        const uint8_t R = o.r1;
        const uint32_t rb = O2_G(R);
        const int64_t D = (int64_t)(int32_t)(int64_t)o.imm;
        uint32_t use[6]; uint32_t nu = 0u; bool ok = false;
        for (uint32_t j = i + 1u; j < c_e && j < i + 40u; j++) {
            const IrOp q = ops[j];
            if (q.flags & 1u) break;   // reached from elsewhere
            if (q.op == IR_NOP || q.op == IR_FRAME_KILL) continue;
            const O2Du du = o2_du(q);
            if (du.prop & (O2P_BRANCH | O2P_STOP | O2P_BAIL)) break;
            if (du.use & rb) {
                if (!ir_is_mem_op(q.op) || (q.flags & 0x30u) || nu >= 6u) break;
                const bool st_g = (q.op == IR_MOV_MR64 || q.op == IR_MOV_MR32 || q.op == IR_MOV_MR16 || q.op == IR_MOV_MR8);
                const bool st_x = (q.op == IR_MOVSD_MX || q.op == IR_MOVSS_MX);
                if (((st_g || st_x) ? q.r1 : q.r2) != R || (st_g && q.r2 == R) || (ir_has_idx(q) && ir_idx_reg(q) == R)) break;
                if (ir_k_r1_gpr(q.op) && q.r1 == R) break;   // combiner op that also reads R as its register operand
                if (!o2_fits32(D + (int64_t)(int32_t)(int64_t)q.imm)) break;
                use[nu++] = j;
            }
            if (du.def & rb) { ok = true; break; }
        }
        if (!ok) continue;
        for (uint32_t u = 0; u < nu; u++) {
            IrOp& q = ops[use[u]];
            const bool st = (q.op == IR_MOV_MR64 || q.op == IR_MOV_MR32 || q.op == IR_MOV_MR16 || q.op == IR_MOV_MR8 ||
                             q.op == IR_MOVSD_MX || q.op == IR_MOVSS_MX);
            if (st) q.r1 = RBP; else q.r2 = RBP;
            q.imm = ir_set_disp(q, D + (int64_t)(int32_t)(int64_t)q.imm);
        }
        ops[i].op = IR_NOP;
    }
}

// ---- core1: functions without a frame ----
// Every function starts with `push rbp; mov rbp,rsp; sub rsp,N; <callee-saved registers to the frame>`
// and ends with `<reload them>; leave; ret`: four instructions plus two per saved register on every
// call. Once the frame-slot stage has put the locals into registers, many functions have no use for
// the frame. This last step of opt2 removes it when nothing but the prologue, the IR_LEAVEs and the
// calls reads or writes RSP (no push, pop, stack argument, alloca), and
//   - RBP is not used at all, or
//   - the function calls nothing, uses RBP only as the base of memory operands, and its whole frame
//     fits into the 128-byte red zone that the SysV ABI leaves below RSP to leaf functions: then
//     [rbp+d] is [rsp+d-8] with the prologue gone.
// Callee-saved registers are pushed and popped instead (IR_PROLOGUE_SUB_RSP with r2 != 0 and
// IR_LEAVE with r1 != 0 are lowered that way); a function that makes calls pushes one more word when
// their number is even, which keeps RSP at 0 mod 16 at its call sites as the old prologue did.
// The other prologue ops become NOPs (their branch-target marks stay). RBP keeps the caller's value.
// passes: bit 25 (O2C_FRAME) = this stage. Bit 26 (O2C_HOSTED) = code that may rely on the red zone
// and need not keep a frame-pointer chain through functions that make calls; the host clears it for
// -mcmodel=kernel (interrupts use the stack below RSP, the kernel's unwinder walks RBP), which leaves
// only leaf functions that keep nothing in memory.
#define O2C_FRAME   (1u << 25)
#define O2C_HOSTED  (1u << 26)
template <class SY>
__device__ inline void o2c_frame_stage(SY& sy, uint32_t lane, IrOp* __restrict__ ops, uint32_t n, IrFuncMeta* fm,
                                       uint32_t passes, uint32_t c_s, uint32_t c_e) {
    // my: bit 0 = keep the frame, bit 1 = RBP is a memory base somewhere, bit 2 = the function makes a call,
    //     bits 8.. = number of callee-saved registers it saves (from lane 0)
    uint32_t my = 0u, my_frame = 0u;
    if (lane == 0u) {
        if (fm == nullptr || c_e < 3u || !(ops[0].op == IR_PUSH && ops[0].r1 == RBP) ||
            !(ops[1].op == IR_MOV_RR64 && ops[1].r1 == RBP && ops[1].r2 == RSP)) my |= 1u;
        else my |= (uint32_t)__popc((uint32_t)fm->used_callee_mask & 31u) << 8;
    }
    for (uint32_t i = c_s; i < c_e; i++) {
        const IrOp o = ops[i];
        if (i < 2u || o.op == IR_NOP || o.op == IR_FRAME_KILL || o.op == IR_LEAVE || o.op == IR_RET) continue;
        if (o.op == IR_PROLOGUE_SUB_RSP) {
            if (i >= 8u || my_frame != 0u || o.imm > 0x7FFFFFFFull || o.r2 != 0u) my |= 1u;
            my_frame = (uint32_t)o.imm + 1u;
            continue;
        }
        const O2Du du = o2_du(o);
        if (du.prop & O2P_BAIL) { my |= 1u; break; }
        if (du.prop & O2P_CALL) {
            if (o.op == IR_CALL_R64 && (o.r1 == RBP || o.r1 == RSP)) { my |= 1u; break; }
            if (!ir_is_asm(o.op)) my |= 4u;             // (an asm statement calls nobody: no alignment of the stack for it)
            continue;
        }
        const uint32_t sp = (du.use | du.def) & (O2_G(RSP) | O2_G(RBP));
        if (sp == 0u) continue;
        bool base_only = false;
        if (!(sp & O2_G(RSP)) && !(du.def & O2_G(RBP)) && (ir_is_mem_op(o.op) || o.op == IR_LEA)) {
            const bool st_g = (o.op == IR_MOV_MR64 || o.op == IR_MOV_MR32 || o.op == IR_MOV_MR16 || o.op == IR_MOV_MR8);
            const bool st_x = (o.op == IR_MOVSD_MX || o.op == IR_MOVSS_MX);
            const uint8_t base = (st_g || st_x) ? o.r1 : o.r2;
            base_only = (base == RBP) && !(st_g && o.r2 == RBP) && !(ir_k_r1_gpr(o.op) && o.r1 == RBP) && !(ir_has_idx(o) && ir_idx_reg(o) == RBP);
        }
        if (o.op == IR_VEX && !(sp & O2_G(RSP)) && (o.aux & VX_MEM) && o.r2 == RBP && !((o.aux & VX_IDX) && VX_AUX_S2(o.aux) == RBP)) base_only = true;
        if (!base_only) { my |= 1u; break; }
        my |= 2u;
    }
    const uint32_t all = sy.or_all(my);
    const uint32_t frame = sy.max_all(my_frame);
    if ((all & 1u) || frame == 0u) return;
    const bool has_call = (all & 4u) != 0u, in_mem = (all & 2u) != 0u, hosted = (passes & O2C_HOSTED) != 0u;
    const uint32_t nsave = all >> 8;
    if (has_call && (in_mem || !hosted)) return;
    if (in_mem && (!hosted || frame - 1u > 112u)) return;
    const uint8_t how = (uint8_t)((has_call && (nsave & 1u) == 0u) ? 2u : (nsave ? 1u : 0u));
    for (uint32_t i = c_s; i < c_e; i++) {
        const IrOp o = ops[i];
        if (i < 2u) { ops[i].op = IR_NOP; continue; }
        if (o.op == IR_PROLOGUE_SUB_RSP) { if (how) { ops[i].r2 = how; ops[i].imm = 0ull; } else ops[i].op = IR_NOP; continue; }
        if (o.op == IR_LEAVE) { if (how) ops[i].r1 = how; else ops[i].op = IR_NOP; continue; }
        if (!in_mem || !(ir_is_mem_op(o.op) || o.op == IR_LEA || (o.op == IR_VEX && (o.aux & VX_MEM)))) continue;
        const bool st = (o.op == IR_MOV_MR64 || o.op == IR_MOV_MR32 || o.op == IR_MOV_MR16 || o.op == IR_MOV_MR8 ||
                         o.op == IR_MOVSD_MX || o.op == IR_MOVSS_MX);
        if ((st ? o.r1 : o.r2) != RBP) continue;
        if (st) ops[i].r1 = RSP; else ops[i].r2 = RSP;
        // locals move below the pushed registers; what the caller put above the return address stays
        const int64_t d = (int64_t)(int32_t)(int64_t)o.imm;
        ops[i].imm = ir_set_disp(o, (d < 0) ? (d - 8) : (d - 8 + 8 * (int64_t)nsave));
        if (o.op == IR_LEA) ops[i].aux = 0u;   // (the frame-object note of an lea is relative to rbp)
    }
    sy.sync();
}

// ============================================================
// step 3 of docs/gcc-gap-plan.md: remembered memory ("o2m"; docs/facts.md)
//
// What the value pass does for frame slots, for memory reached through a pointer: a table of
// locations [base register + displacement] whose content is known to equal a register. With it
//   - a second load of a location takes the value from the register that still holds it;
//   - a load after a store takes the stored register;
//   - if no register holds the value any more but one was free all the way, the value is parked in
//     it (a `mov` in a dead slot behind the first access; O2B_MEM_KEEP);
//   - a store that is overwritten before anything can read it goes (O2B_MEM_DSE).
// It only ever touches loads and stores whose fact word has an access class (IRF_C_*): the code
// generator gives none to an access that may be volatile or that it does not describe exactly.
//
// What ends an entry: a store that may overlap it (same base register: by the byte ranges; else by
// irf_may_alias() on the two fact words; a store of class 0 overlaps everything), a call (unless the
// facts say it writes nothing), a redefinition of the base register (`add base,c` moves the
// displacement instead), a store into a part of the frame whose address was taken anywhere in the
// function, any op this stage does not know.
// A jump target ends the entries made before the first jump that reaches it, and all of them if a
// jump from behind reaches it: an entry lives on only where every way into the label passes its
// first access (O2B_MEM_JOIN; without the bit every jump target ends everything). Registers that took
// the value after the first of those jumps are forgotten at the label.
//
// A location in a named object (`lea r,[rip + sym]` or its address from the GOT, and what is a known distance from it) is filed under
// the symbol, not under the register: every access makes the address anew, often in the same register. Two different symbols are
// different objects unless one of them may share its storage (IR_SYM_SHARED: an alias, an assembler name, a weak symbol).
//
// One table of O2M_K entries per chunk, kept in the stage scratch S (words 2..6 of the chunk's
// first ops; words 0 and 1 of every op hold the lowest and highest index of the jumps to it).
// The stage enters every live range it lengthens in the liveness array L, which therefore still covers
// the code for the passes that follow in the same round.
// ============================================================

#define O2M_K 12u
#define O2M_FW 8u                    // words per entry
#define O2M_JMIN(i) S[O2S_W * (i)]
#define O2M_JMAX(i) S[O2S_W * (i) + 1u]
#define O2M_TB(e, k) S[O2S_W * (c_s + (16u + (e) * O2M_FW + (k)) / 5u) + 2u + (16u + (e) * O2M_FW + (k)) % 5u]
#define O2M_OFF(r) S[O2S_W * (c_s + ((r) & 15u) / 5u) + 2u + ((r) & 15u) % 5u]   // see `roots` in o2m_scan
// entry words
#define O2M_KEY  0u    // base (bits 0-7) | width (8-11) | O2M_F_* | load opcode (16-23)
#define O2M_DISP 1u
#define O2M_HOLD 2u    // registers whose low `width` bytes equal the location (O2 register bits)
#define O2M_STRG 3u    // ... those that hold exactly what the load opcode of the entry leaves in a register
#define O2M_FACT 4u
#define O2M_IDX  5u    // first access (bits 0-15) and last time a register joined HOLD (16-31), relative to c_s
#define O2M_LOST 6u    // when the last holder went: index relative to c_s << 8 | was strong << 7 | its register bit number; ~0 = not yet
#define O2M_PAT  7u    // the liveness array knows the holders as live up to this op (relative to c_s)
#define O2M_F_STORE 0x1000u
#define O2M_F_XMM   0x2000u
#define O2M_F_DSE   0x4000u   // a store entry nothing can have read yet
#define O2M_F_VALID 0x8000u
#define O2M_F_ESC   0x1000000u   // a frame slot a pointer may reach (XMM values only): ends like a location behind a pointer, by its fact word

__host__ __device__ __forceinline__ uint32_t o2m_width(uint8_t op) {
    switch (op) {
        case IR_MOV_RM64: case IR_MOV_MR64: case IR_MOVSD_XM: case IR_MOVSD_MX: return 8u;
        case IR_MOV_RM32: case IR_MOVSXD_RM: case IR_MOV_MR32: case IR_MOVSS_XM: case IR_MOVSS_MX: return 4u;
        case IR_MOVSX_RM16: case IR_MOVZX_RM16: case IR_MOV_MR16: return 2u;
        case IR_MOVSX_RM8: case IR_MOVZX_RM8: case IR_MOV_MR8: return 1u;
        default: return 0u;
    }
}
// 1 = load into a general register, 2 = load into an XMM register, 3 = store from a general register,
// 4 = store from an XMM register, 0 = neither
__host__ __device__ __forceinline__ uint32_t o2m_kind(uint8_t op) {
    switch (op) {
        case IR_MOV_RM64: case IR_MOV_RM32: case IR_MOVSXD_RM:
        case IR_MOVSX_RM16: case IR_MOVZX_RM16: case IR_MOVSX_RM8: case IR_MOVZX_RM8: return 1u;
        case IR_MOVSD_XM: case IR_MOVSS_XM: return 2u;
        case IR_MOV_MR64: case IR_MOV_MR32: case IR_MOV_MR16: case IR_MOV_MR8: return 3u;
        case IR_MOVSD_MX: case IR_MOVSS_MX: return 4u;
        default: return 0u;
    }
}
// the register-to-register form of a load
__host__ __device__ __forceinline__ uint8_t o2m_rr(uint8_t op) {
    switch (op) {
        case IR_MOV_RM64: return IR_MOV_RR64;
        case IR_MOV_RM32: return IR_MOV_RR32;
        case IR_MOVSXD_RM: return IR_MOVSXD_RR;
        case IR_MOVSX_RM16: return IR_MOVSX_RR16;
        case IR_MOVZX_RM16: return IR_MOVZX_RR16;
        case IR_MOVSX_RM8: return IR_MOVSX_RR8;
        case IR_MOVZX_RM8: return IR_MOVZX_RR8;
        default: return IR_MOVAPS_XX;   // IR_MOVSD_XM / IR_MOVSS_XM
    }
}
__host__ __device__ __forceinline__ uint32_t o2m_low(uint32_t m) { uint32_t b = 0u; while (!((m >> b) & 1u)) b++; return b; }
// O2 register bit number -> register number of an op (general: 0-15, XMM: 17-30 -> 0-13)
__host__ __device__ __forceinline__ uint8_t o2m_regno(uint32_t bit) { return (uint8_t)(bit >= 17u ? bit - 17u : bit); }

// Finds a dead slot behind the first access of an entry and a register that is free from there to op i,
// and parks the value there (`allowed`: registers of the kind of src_bit). `lo` < slot < `hi` (indices), `src_bit` holds the value in that range.
// `want` (a register bit, or 0): the register the load at i writes, the best home if it is free.
// `known`: the op up to which the liveness array has the holders as live (O2M_PAT). Returns the register bit number, or 0xFF.
__device__ inline uint32_t o2m_park(IrOp* __restrict__ ops, uint32_t* __restrict__ L, const uint32_t* __restrict__ S,
                                    uint32_t* __restrict__ F, uint32_t n, uint32_t lo, uint32_t hi, uint32_t i,
                                    uint32_t src_bit, uint32_t allowed, uint32_t want, uint32_t known) {
    if (hi > i) hi = i;
    if (i - lo > 96u || hi <= lo + 1u) return 0xFFu;
    // First the earliest dead slot in (lo, hi): directly behind the first access the copy coalesces
    // with it. Then the latest one, where fewer ops lie between the slot and op i.
    for (int attempt = 0; attempt < 2; attempt++) {
        uint32_t h = 0xFFFFFFFFu;
        if (attempt == 0) {
            for (uint32_t k = lo + 1u; k < hi; k++)
                if (ops[k].op == IR_NOP && !(ops[k].flags & 1u) && O2M_JMIN(k) == 0xFFFFFFFFu) { h = k; break; }
        } else {
            for (uint32_t k = hi; k-- > lo + 1u;)
                if (ops[k].op == IR_NOP && !(ops[k].flags & 1u) && O2M_JMIN(k) == 0xFFFFFFFFu) { h = k; break; }
        }
        if (h == 0xFFFFFFFFu) return 0xFFu;
        // registers nobody reads or writes in (h, i), and no jump from in front of h lands in (h, i]
        uint32_t busy = 0u; bool bad = false;
        for (uint32_t k = h + 1u; k <= i; k++) {
            if (O2M_JMIN(k) != 0xFFFFFFFFu && O2M_JMIN(k) < h) { bad = true; break; }
            if (k == i || ops[k].op == IR_NOP) continue;
            const O2Du d = o2_du(ops[k]);
            busy |= d.use | d.def;
        }
        if (bad) continue;
        const uint32_t live = (h + 1u < n) ? L[h + 1u] : O2_ALL;
        const uint32_t cand = allowed & ~busy & ~live & ~(1u << src_bit);
        if (cand == 0u) continue;
        const uint32_t r = (want != 0u && (cand & want)) ? o2m_low(want) : o2m_low(cand);
        ops[h] = IrOp{(uint8_t)(src_bit >= 17u ? IR_MOVAPS_XX : IR_MOV_RR64), o2m_regno(r), o2m_regno(src_bit), 0, 0u, 0ull};
        if (F != nullptr) F[h] &= IRF_PLACE_MASK;
        // The liveness array learns the two ranges this lengthens: the source up to the slot, the register from there to op i.
        // (Not from `lo`: that is where the last register got the value, and the source may be another one, which got it
        //  earlier and whose last reader stands in front of `lo`. Dead code removal then took the op that wrote it.)
        for (uint32_t k = known + 1u; k <= h; k++) L[k] |= 1u << src_bit;
        for (uint32_t k = h + 1u; k <= i; k++) L[k] |= 1u << r;
        return r;
    }
    return 0xFFu;
}

// The entry a new one replaces when the table (of kk entries) is full: one whose value no register holds and none
// can be given back (an unusable O2M_LOST), else the one whose first access is the oldest.
__device__ inline uint32_t o2m_victim(const uint32_t* __restrict__ S, uint32_t c_s, uint32_t kk) {
    uint32_t best = 0u, best_i = 0xFFFFFFFFu;
    for (uint32_t e = 0; e < kk; e++) {
        if (O2M_TB(e, O2M_HOLD) == 0u && (O2M_TB(e, O2M_LOST) & 31u) == 31u) return e;
        const uint32_t i1 = O2M_TB(e, O2M_IDX) & 0xFFFFu;
        if (i1 < best_i) { best_i = i1; best = e; }
    }
    return best;
}

// One pass of the stage over ops [c_s, c_e) (a chunk, or a chunk shifted by half its length), with its
// own table in the scratch of the first ops of the range. Returns 1 if it changed something. `dirty`: registers whose live ranges an earlier pass over the function lengthened - the
// liveness array does not know, so nothing is parked in them; `touched` collects the same for this pass.
struct O2MCtx {
    uint32_t esc_lo, esc_hi; bool esc_all;
    uint32_t passes2, park_g, dirty;
    bool xmem;      // floating-point values: escaped frame slots and parking (O2_SW_XMEM, and no volatile object in the frame)
    bool vol;       // the frame has a volatile object
    bool syms;
};
#define O2M_SYMS 12u         // named objects told apart at a time
#define O2M_SYMB 0x20u       // entry base: O2M_SYMB + place in the table of symbols
#define O2M_KG(key) (((key) & O2M_SYMB) ? 0u : O2_G((key) & 0xFFu))   // the register an entry depends on
// Not inlined: it is called twice, needs no sync, and with its body in opt2_run ROCm's register allocator
// produces the stale-register defect of docs/amd-toolchain.md there (the build check reports it).
__device__ __noinline__ uint32_t o2m_scan(IrOp* __restrict__ ops, uint32_t* __restrict__ L, uint32_t* __restrict__ S,
                                    uint32_t* __restrict__ F, uint32_t n, uint32_t c_s, uint32_t c_e,
                                    const O2MCtx& cx, uint32_t& touched) {
    // (the scratch of the range holds 16 words for the registers' offsets, see `roots`, and behind them
    //  the table: as many entries as fit, at most O2M_K)
    if (c_e <= c_s + 7u || c_e - c_s > 0xFFFFu) return 0u;
    const uint32_t kk = (((c_e - c_s) * 5u - 16u) / O2M_FW < O2M_K) ? ((c_e - c_s) * 5u - 16u) / O2M_FW : O2M_K;
    for (uint32_t e = 0; e < kk; e++) O2M_TB(e, O2M_KEY) = 0u;
    const uint32_t passes2 = cx.passes2, esc_lo = cx.esc_lo, esc_hi = cx.esc_hi;
    const bool esc_all = cx.esc_all;
    const bool keep_on = (passes2 & O2B_MEM_KEEP) != 0u, dse_on = (passes2 & O2B_MEM_DSE) != 0u;
    const bool join_on = (passes2 & O2B_MEM_JOIN) != 0u, r3 = (passes2 & O2B_MEM_R3) != 0u;
    const bool frame_on = (passes2 & O2B_MEM_FRAME) != 0u, loops_only = (passes2 & O2B_MEM_LOOPS) != 0u;
    // sum: every register that is the base of an entry or holds one's value (a superset, exact after each
    // walk over the table below): an op that writes none of them and copies none leaves the table alone
    uint32_t sum = 0u;
    const uint32_t park_g = cx.park_g & ~cx.dirty, park_x = cx.xmem ? 0x7FFE0000u & ~cx.dirty : 0u;
    uint32_t nval = 0u, my_chg = 0u;
    const bool xesc = cx.xmem && !cx.vol && !esc_all && frame_on;
    bool any_dse = false;
    // roots: nibble r = the register that register r is a known distance from: r = root + O2M_OFF(r),
    // exact in 64 bits (itself, and no offset, if of none). A location is filed under the root of its
    // base register, so `mov t,p; add t,8; load [t]` and `load [p+8]` meet - the stage runs in front of
    // the value pass that would fold such addresses. root_al: the registers that have another as root.
    uint64_t roots = 0xFEDCBA9876543210ull; uint32_t root_al = 0u;
    #define O2M_ROOT(r) ((uint8_t)((roots >> (4u * ((r) & 15u))) & 15u))
    // symr: the registers that hold the address of symbol sy_id[sy_of[r]] + sy_at[r]
    uint32_t symr = 0u, nsym = 0u; uint64_t sy_id[O2M_SYMS]; uint8_t sy_of[16]; int32_t sy_at[16];
    #define O2M_BASE(r, sg) ((r) >= 16u ? (uint8_t)(r) : ((symr >> (r)) & 1u) && !(sg) ? (uint8_t)(O2M_SYMB + sy_of[r]) : O2M_ROOT(r))
    #define O2M_DIST(r, sg) ((r) < 16u && ((symr >> (r)) & 1u) && !(sg) ? sy_at[r] : (((root_al >> ((r) & 15u)) & 1u) ? (int32_t)O2M_OFF(r) : 0))
    // two accesses with different bases, both in named objects: different objects?
    #define O2M_APART(x, y) (((x) & O2M_SYMB) && ((y) & O2M_SYMB) && ((sy_id[(x) & 15u] | sy_id[(y) & 15u]) & IR_SYM_SHARED) == 0ull)
    #define O2M_SETROOT(r, v) (roots = (roots & ~(15ull << (4u * ((r) & 15u)))) | ((uint64_t)((v) & 15u) << (4u * ((r) & 15u))))

    for (uint32_t i = c_s; i < c_e; i++) {
        // ---- code outside every loop: nothing is remembered through it ----
        if (loops_only && (F[i] & IRF_DEPTH_MASK) == 0u) {
            if (nval != 0u) { for (uint32_t e = 0; e < kk; e++) O2M_TB(e, O2M_KEY) = 0u; nval = 0u; any_dse = false; sum = 0u; }
            if (root_al != 0u) { roots = 0xFEDCBA9876543210ull; root_al = 0u; }
            symr = 0u;
            continue;
        }
        IrOp o = ops[i];
        // ---- a jump target ----
        if (O2M_JMIN(i) != 0xFFFFFFFFu || o.op == IR_CLABEL) symr = 0u;
        if (root_al != 0u && (O2M_JMIN(i) != 0xFFFFFFFFu || o.op == IR_CLABEL)) { roots = 0xFEDCBA9876543210ull; root_al = 0u; }
        if (nval != 0u && (O2M_JMIN(i) != 0xFFFFFFFFu || o.op == IR_CLABEL)) {
            const uint32_t jmin = O2M_JMIN(i), jmax = O2M_JMAX(i);
            for (uint32_t e = 0; e < kk; e++) {
                const uint32_t key = O2M_TB(e, O2M_KEY);
                if (!(key & O2M_F_VALID)) continue;
                const uint32_t ix = O2M_TB(e, O2M_IDX), i1 = c_s + (ix & 0xFFFFu), ad = c_s + (ix >> 16);
                if (!join_on || o.op == IR_CLABEL || !(i1 < jmin && jmax < i)) { O2M_TB(e, O2M_KEY) = 0u; nval--; continue; }
                if (ad >= jmin) {   // some holder joined behind a jump that skips it: trust none
                    O2M_TB(e, O2M_HOLD) = 0u; O2M_TB(e, O2M_STRG) = 0u; O2M_TB(e, O2M_LOST) = ((i - c_s) << 8) | 31u;
                }
                O2M_TB(e, O2M_KEY) = key & ~O2M_F_DSE;
            }
        }
        if (o.op == IR_NOP || o.op == IR_FRAME_KILL || o.op == IR_CLABEL || o.op == IR_PROF_INC) continue;
        O2Du du = o2_du(o);
        const uint32_t mk = o2m_kind(o.op);
        const bool seg = (o.flags & 0x30u) != 0u, idx = ir_has_idx(o);
        const uint32_t fo = (F != nullptr) ? (F[i] & IRF_ACC_MASK) : 0u;
        const uint32_t w = o2m_width(o.op);
        const int32_t d0 = (int32_t)(int64_t)o.imm;
        if (mk != 0u) sum = 0xFFFFFFFFu;   // (a load or store may change the table: the next walk makes sum exact again)
        uint32_t new_e = kk;       // entry to give the destination register of this op to, behind its definitions
        bool new_strong = false;
        bool kill_all = false, kill_ptr = false, read_all = false;

        if (mk == 1u || mk == 2u) {
            // ---- a load ----
            const uint8_t base = O2M_BASE(o.r2, seg);
            const int32_t d = d0 + O2M_DIST(o.r2, seg);
            const bool xmm = (mk == 2u);
            const uint32_t dbit = xmm ? ((o.r1 < 14u) ? 17u + o.r1 : 31u) : (uint32_t)o.r1;
            bool look = false, esc = false;   // esc: a frame slot a pointer may reach
            if (base == RSP) {
                // (stack temporaries and outgoing arguments: nothing a pointer names)
            } else if (base == RBP && !seg) {
                // (a frame load reads what a pointer store may have written only inside the escaped part;
                //  a slot outside it is a location like any other, and needs no facts: nothing else reaches it)
                const uint32_t a = (uint32_t)d + 0x80000000u;
                if (idx || esc_all) read_all = true;
                else if (a < esc_hi && esc_lo < a + w) {
                    if (xesc && xmm && dbit != 31u && irf_cls(fo) != IRF_C_NONE) look = esc = true; else read_all = true;
                }
                else look = frame_on && dbit != 31u && (xmm || (o.r1 != RSP && o.r1 != RBP));
            } else if (idx && !seg && (base & O2M_SYMB) && irf_cls(fo) != IRF_C_NONE) {
                // (an element of a named array: no other named object is read)
                for (uint32_t e = 0; e < kk && any_dse; e++) {
                    const uint32_t key = O2M_TB(e, O2M_KEY);
                    if (!((key & 0xFFu) != base && O2M_APART(key & 0xFFu, base))) O2M_TB(e, O2M_KEY) = key & ~O2M_F_DSE;
                }
            } else if (seg || idx || irf_cls(fo) == IRF_C_NONE || dbit == 31u || (!xmm && (o.r1 == RSP || o.r1 == RBP))) {
                read_all = true;
            } else look = true;
            if (look) {
                // a plain load: look it up
                uint32_t hit = kk;
                for (uint32_t e = 0; e < kk; e++) {
                    const uint32_t key = O2M_TB(e, O2M_KEY);
                    if (!(key & O2M_F_VALID)) continue;
                    if ((key & 0xFFu) == base) {
                        const int32_t ed = (int32_t)O2M_TB(e, O2M_DISP); const uint32_t ew = (key >> 8) & 15u;
                        if (ed == d && ew == w && ((key & O2M_F_XMM) != 0u) == xmm) { hit = e; continue; }
                        if (d < ed + (int32_t)ew && ed < d + (int32_t)w) O2M_TB(e, O2M_KEY) = key & ~O2M_F_DSE;   // overlapping read
                    } else if ((key & O2M_F_DSE) && (base != RBP || esc) && !O2M_APART(key & 0xFFu, base) && irf_may_alias(O2M_TB(e, O2M_FACT), fo, r3)) {
                        O2M_TB(e, O2M_KEY) = key & ~O2M_F_DSE;
                    }
                }
                bool done = false;
                if (hit < kk) {
                    const uint32_t key = O2M_TB(hit, O2M_KEY);
                    uint32_t hold = O2M_TB(hit, O2M_HOLD), strg = O2M_TB(hit, O2M_STRG);
                    if (hold == 0u && keep_on && O2M_TB(hit, O2M_LOST) != 0xFFFFFFFFu && (O2M_TB(hit, O2M_LOST) & 31u) != 31u) {
                        const uint32_t lost = O2M_TB(hit, O2M_LOST), ix = O2M_TB(hit, O2M_IDX);
                        const uint32_t i1 = c_s + (ix & 0xFFFFu), ad = c_s + (ix >> 16);
                        // Any free register will do, the one this load writes first. (Parking in another one
                        // only from the second reload on was tried: it saves instructions on zstd (1.2%)
                        // and costs them on zlib (2.4%) and Lua (0.9%); cycles are the same within 1%.) An
                        // XMM value is parked only if the first access is a store: scalar floating-point
                        // code changes its operands in place, so every further use needs a copy of its own,
                        // and a load would have become the operand of its one reader. Behind a store the
                        // reader waits for the store, and the store may be for nothing.
                        // (Not in the base of this very location: some other register holds that address now, as a copy, and is
                        //  known as one of it. A value in its place would leave the entry naming a location by a register that
                        //  has become something else, and the next load through the value itself would be taken for this one.)
                        const uint32_t pk = xmm ? ((key & O2M_F_STORE) ? park_x : 0u) : (base < 16u) ? park_g & ~(1u << base) : park_g;
                        const uint32_t r = pk == 0u ? 0xFFu
                                               : o2m_park(ops, L, S, F, n, (ad > i1) ? ad : i1, c_s + (lost >> 8), i, lost & 31u, pk, 1u << dbit, c_s + O2M_TB(hit, O2M_PAT));
                        if (r != 0xFFu) {
                            touched |= (1u << r) | (1u << (lost & 31u));
                            // (the register has a new value from the slot on: it is no copy of anything, and nothing of it)
                            if (r < 16u) {
                                for (uint32_t x = 0; x < 16u; x++) if (O2M_ROOT(x) == r) { O2M_SETROOT(x, x); root_al &= ~(1u << x); }
                                O2M_SETROOT(r, r); root_al &= ~(1u << r);
                                symr &= ~(1u << r);   // (nor the address of a named object)
                            }
                            // every other entry forgets the register (it has a new value from the slot on)
                            for (uint32_t e = 0; e < kk; e++) {
                                const uint32_t k2 = O2M_TB(e, O2M_KEY);
                                if (!(k2 & O2M_F_VALID) || e == hit) continue;
                                if (r < 16u && (k2 & 0xFFu) == r) { O2M_TB(e, O2M_KEY) = 0u; nval--; continue; }   // (its base register)
                                const uint32_t h2 = O2M_TB(e, O2M_HOLD);
                                if (!(h2 & (1u << r))) continue;
                                O2M_TB(e, O2M_HOLD) = h2 & ~(1u << r); O2M_TB(e, O2M_STRG) = O2M_TB(e, O2M_STRG) & ~(1u << r);
                                if ((h2 & ~(1u << r)) == 0u) O2M_TB(e, O2M_LOST) = ((i - c_s) << 8) | 31u;
                            }
                            hold = 1u << r; strg = (lost & 0x80u) ? hold : 0u;
                            O2M_TB(hit, O2M_HOLD) = hold; O2M_TB(hit, O2M_STRG) = strg; O2M_TB(hit, O2M_LOST) = 0xFFFFFFFFu;
                            O2M_TB(hit, O2M_IDX) = (ix & 0xFFFFu) | ((i - c_s) << 16);
                            O2M_TB(hit, O2M_PAT) = i - c_s;
                        }
                    }
                    if (hold != 0u) {
                        // the value is in a register: no load
                        const uint8_t lop = (uint8_t)(key >> 16);
                        IrOp q;
                        touched |= hold;
                        // (a holder is read here, later than the liveness array knows: tell it, for every
                        //  register that holds the value, from where it last knew)
                        for (uint32_t k = c_s + O2M_TB(hit, O2M_PAT) + 1u; k <= i; k++) L[k] |= hold;
                        O2M_TB(hit, O2M_PAT) = i - c_s;
                        if (lop == o.op && strg != 0u) {
                            const uint32_t r = (strg & (1u << dbit)) ? dbit : o2m_low(strg);
                            q = IrOp{(uint8_t)(xmm ? IR_MOVAPS_XX : IR_MOV_RR64), o.r1, o2m_regno(r), o.flags, 0u, 0ull};
                            if (r == dbit) q.op = IR_NOP;
                            new_strong = true;
                        } else {
                            const uint32_t r = (hold & (1u << dbit)) ? dbit : o2m_low(hold);
                            q = IrOp{o2m_rr(o.op), o.r1, o2m_regno(r), o.flags, 0u, 0ull};
                            if (r == dbit && (xmm || w == 8u)) q.op = IR_NOP;
                            new_strong = (lop == o.op);   // (what this load would have left in the register)
                        }
                        ops[i] = q; o = q; my_chg = 1u;
                        if (F != nullptr) F[i] &= IRF_PLACE_MASK;
                        if (q.op == IR_NOP) continue;   // the register keeps what it had
                        du = o2_du(o);
                        new_e = hit; done = true;
                    } else {
                        // a real load of a known location: it becomes the entry's first access
                        O2M_TB(hit, O2M_KEY) = 0u; nval--;
                    }
                }
                if (!done && (xmm || o.r1 != base)) {
                    uint32_t e = kk;
                    for (uint32_t k = 0; k < kk; k++) if (!(O2M_TB(k, O2M_KEY) & O2M_F_VALID)) { e = k; break; }
                    if (e == kk) { e = o2m_victim(S, c_s, kk); nval--; }
                    O2M_TB(e, O2M_KEY) = (uint32_t)base | (w << 8) | (xmm ? O2M_F_XMM : 0u) | (esc ? O2M_F_ESC : 0u) | O2M_F_VALID | ((uint32_t)o.op << 16);
                    O2M_TB(e, O2M_DISP) = (uint32_t)d; O2M_TB(e, O2M_HOLD) = 0u; O2M_TB(e, O2M_STRG) = 0u; O2M_TB(e, O2M_FACT) = fo;
                    O2M_TB(e, O2M_IDX) = (i - c_s) | ((i - c_s) << 16); O2M_TB(e, O2M_LOST) = 0xFFFFFFFFu;
                    O2M_TB(e, O2M_PAT) = i - c_s;
                    nval++;
                    new_e = e; new_strong = true;
                }
            }
        } else if (mk == 3u || mk == 4u) {
            // ---- a store ----
            const uint8_t base = O2M_BASE(o.r1, seg);
            const int32_t d = d0 + O2M_DIST(o.r1, seg);
            const bool xmm = (mk == 4u);
            const bool fr = (base == RBP);
            bool fr_esc = false;   // a frame store into the part of the frame a pointer may reach
            if (fr && !seg) {
                const uint32_t a = (uint32_t)d + 0x80000000u;
                if (idx) kill_all = true; else fr_esc = esc_all || (a < esc_hi && esc_lo < a + w);
            }
            if (seg) kill_ptr = true;
            else if (base == RSP || kill_all) { }
            else {
                for (uint32_t e = 0; e < kk && nval != 0u; e++) {
                    const uint32_t key = O2M_TB(e, O2M_KEY);
                    if (!(key & O2M_F_VALID)) continue;
                    const bool ef = (key & 0xFFu) == RBP;
                    bool gone;
                    if (!idx && (key & 0xFFu) == base) {
                        const int32_t ed = (int32_t)O2M_TB(e, O2M_DISP); const uint32_t ew = (key >> 8) & 15u;
                        gone = (d < ed + (int32_t)ew && ed < d + (int32_t)w);
                        // the store before, to the same place and no wider, was never read: it goes
                        if (gone && dse_on && (key & O2M_F_STORE) && (key & O2M_F_DSE) && ed == d && ew <= w) {
                            const uint32_t i1 = c_s + (O2M_TB(e, O2M_IDX) & 0xFFFFu);
                            if (o2m_kind(ops[i1].op) >= 3u) { ops[i1].op = IR_NOP; my_chg = 1u; }
                        }
                    }
                    else if (fr) gone = !ef && fr_esc;   // (two places in the frame: by the bytes, above)
                    else if (ef && !(key & O2M_F_ESC)) gone = false;           // (a pointer does not reach a slot whose address is not taken)
                    else gone = !((key & 0xFFu) != base && irf_cls(fo) != IRF_C_NONE && O2M_APART(key & 0xFFu, base)) && irf_may_alias(O2M_TB(e, O2M_FACT), fo, r3);
                    if (gone) { O2M_TB(e, O2M_KEY) = 0u; nval--; }
                }
                const uint32_t sbit = xmm ? ((o.r2 < 14u) ? 17u + o.r2 : 31u) : (uint32_t)o.r2;
                const bool esc = fr && fr_esc && xesc && xmm && irf_cls(fo) != IRF_C_NONE;
                if (!idx && sbit != 31u && (fr ? (frame_on && (!fr_esc || esc)) : (irf_cls(fo) != IRF_C_NONE))) {
                    uint32_t e = kk;
                    for (uint32_t k = 0; k < kk; k++) if (!(O2M_TB(k, O2M_KEY) & O2M_F_VALID)) { e = k; break; }
                    if (e == kk) { e = o2m_victim(S, c_s, kk); nval--; }
                    const bool holds = xmm || (o.r2 != RSP && o.r2 != RBP);
                    const bool strong = holds && (xmm || w == 8u);
                    const bool dse = dse_on && !fr;   // (dead frame stores are the frame-slot stage's business)
                    O2M_TB(e, O2M_KEY) = (uint32_t)base | (w << 8) | O2M_F_STORE | (xmm ? O2M_F_XMM : 0u) | (dse ? O2M_F_DSE : 0u) | (esc ? O2M_F_ESC : 0u) | O2M_F_VALID |
                                         ((uint32_t)(xmm ? ((w == 8u) ? IR_MOVSD_XM : IR_MOVSS_XM) : ((w == 8u) ? IR_MOV_RM64 : IR_NOP)) << 16);
                    O2M_TB(e, O2M_DISP) = (uint32_t)d; O2M_TB(e, O2M_HOLD) = holds ? (1u << sbit) : 0u;
                    O2M_TB(e, O2M_STRG) = strong ? (1u << sbit) : 0u; O2M_TB(e, O2M_FACT) = (fr && !esc) ? 0u : fo;
                    O2M_TB(e, O2M_IDX) = (i - c_s) | ((i - c_s) << 16);
                    O2M_TB(e, O2M_LOST) = holds ? 0xFFFFFFFFu : (((i - c_s) << 8) | 31u);
                    O2M_TB(e, O2M_PAT) = i - c_s;
                    nval++;
                    if (dse) any_dse = true;
                }
            }
        } else if (du.prop & O2P_CALL) {
            // (a callee cannot reach the frame slots whose address is not taken)
            if (o.op == IR_CALL_SYM && (fo & IRF_CALL_NOWRITE)) read_all = true; else kill_ptr = true;
        } else if (o.op == IR_REP_MOVSB || o.op == IR_REP_STOSB || o.op == IR_X87 || seg) {
            kill_ptr = true;
        } else if (o.op == IR_VEX && (o.aux & VX_STORE)) {
            if (o.r2 == RBP) kill_all = true; else kill_ptr = true;
        } else if (ir_is_mem_op(o.op) && o.op != IR_LEA_IDX) {
            kill_all = true;   // a memory op this stage does not know
        } else if (o.op == IR_VEX || (du.prop & (O2P_BRANCH | O2P_STOP)) || o.op == IR_JTAB) {
            read_all = true;   // (a way out of the run: whatever was stored may be read there)
        }
        // ---- the registers this op writes: first what is a known distance from what ----
        {
            const uint32_t dg = du.def & 0xFFFFu;
            if (dg != 0u) {
                const uint32_t sy0 = symr;
                symr &= ~dg;
                if (cx.syms && o.r1 < 16u && ((o.op == IR_LEA_RIP_RELOC && o.r2 == REL_SYM) || (o.op == IR_MOV_RIP_GOT && o.r2 == 0u)) && (o.flags & 0x30u) == 0u) {
                    uint32_t k = 0u;
                    while (k < nsym && sy_id[k] != o.imm) k++;
                    if (k == nsym) {
                        if (nsym < O2M_SYMS) nsym++;
                        else {
                            // full: start again, without the entries that name a symbol
                            for (uint32_t e = 0; e < kk; e++) {
                                const uint32_t key = O2M_TB(e, O2M_KEY);
                                if ((key & O2M_F_VALID) && (key & O2M_SYMB)) { O2M_TB(e, O2M_KEY) = 0u; nval--; }
                            }
                            k = 0u; nsym = 1u; symr = 0u;
                        }
                        sy_id[k] = o.imm;
                    }
                    symr |= 1u << o.r1; sy_of[o.r1] = (uint8_t)k; sy_at[o.r1] = (o.op == IR_LEA_RIP_RELOC) ? (int32_t)o.aux : 0;
                }
                // x = y + c in 64 bits (a copy, an add / sub of a constant, an lea)?
                bool arith = false; uint8_t ax = 0, ay = 0; int64_t ac = 0;
                if ((o.flags & 0x30u) == 0u && o.r1 < 16u && o.r1 != RSP && o.r1 != RBP) {
                    if (o.op == IR_ADD_RI64) { arith = true; ax = ay = o.r1; ac = (int64_t)o.imm; }
                    else if (o.op == IR_SUB_RI64) { arith = true; ax = ay = o.r1; ac = -(int64_t)o.imm; }
                    else if (o.op == IR_LEA && o.r2 < 16u && o.r2 != RSP) { arith = true; ax = o.r1; ay = o.r2; ac = (int64_t)(int32_t)(int64_t)o.imm; }
                    else if (o.op == IR_MOV_RR64 && o.r2 < 16u && o.r2 != RSP && o.r1 != o.r2) { arith = true; ax = o.r1; ay = o.r2; }
                }
                if (arith && ((sy0 >> ay) & 1u)) {
                    const int64_t so = (int64_t)sy_at[ay] + ac;
                    if (so > -0x20000000LL && so < 0x20000000LL) { symr |= 1u << ax; sy_of[ax] = sy_of[ay]; sy_at[ax] = (int32_t)so; }
                }
                // (from the state in front of the op)
                const uint8_t nr = arith ? O2M_ROOT(ay) : 0;
                const int64_t no = arith ? ((int64_t)(((root_al >> ay) & 1u) ? (int32_t)O2M_OFF(ay) : 0) + ac) : 0;
                const bool lim = arith && ac > -0x20000000LL && ac < 0x20000000LL && no > -0x20000000LL && no < 0x20000000LL;
                if (root_al != 0u) {
                    for (uint32_t x = 0; x < 16u; x++) {
                        if (!((root_al >> x) & 1u)) continue;
                        const uint8_t r = O2M_ROOT(x);
                        if ((dg >> x) & 1u) { O2M_SETROOT(x, x); root_al &= ~(1u << x); }
                        else if ((dg >> r) & 1u) {
                            // its root moved by a constant in place: the distance changes with it
                            const int64_t xo = (int64_t)(int32_t)O2M_OFF(x) - ac;
                            if (lim && ax == ay && r == ax && xo > -0x20000000LL && xo < 0x20000000LL) O2M_OFF(x) = (uint32_t)(int32_t)xo;
                            else { O2M_SETROOT(x, x); root_al &= ~(1u << x); }
                        }
                    }
                }
                if (lim && nr != ax) { O2M_SETROOT(ax, nr); O2M_OFF(ax) = (uint32_t)(int32_t)no; root_al |= 1u << ax; }
            }
        }
        if (nval == 0u) continue;
        if (kill_all || kill_ptr) {
            for (uint32_t e = 0; e < kk; e++) {
                const uint32_t key = O2M_TB(e, O2M_KEY);
                if ((key & O2M_F_VALID) && (kill_all || (key & 0xFFu) != RBP || (key & O2M_F_ESC))) { O2M_TB(e, O2M_KEY) = 0u; nval--; }
            }
            any_dse = false;
            if (nval == 0u) continue;
        }
        if (read_all && any_dse) {
            for (uint32_t e = 0; e < kk; e++) O2M_TB(e, O2M_KEY) = O2M_TB(e, O2M_KEY) & ~O2M_F_DSE;
            any_dse = false;
        }
        // ---- the registers this op writes ----
        const uint32_t dm = du.def & ~O2_FLAGS;
        // (`add r,c` / `sub r,c` / `lea r,[r+c]`: what is known at [r + k] is now at [r + k - c])
        bool bump = false; int64_t bump_c = 0;
        if (o.r1 < 16u && o.r1 != RSP && o.r1 != RBP && (o.flags & 0x30u) == 0u &&
            (o.op == IR_ADD_RI64 || o.op == IR_SUB_RI64 || (o.op == IR_LEA && o.r2 == o.r1))) {
            bump = true;
            bump_c = (o.op == IR_SUB_RI64) ? -(int64_t)o.imm : (o.op == IR_ADD_RI64) ? (int64_t)o.imm : (int64_t)(int32_t)(int64_t)o.imm;
        }
        // cp_w: a move or extension from register to register leaves this many low bytes of the source in the
        // destination; a location no wider than that is then held by the destination as well. An extension in
        // place (`mov ecx,ecx`) keeps what the register holds, though not in the form a load would leave.
        const uint32_t cp_w = (o.op == IR_MOV_RR64) ? 8u : (o.op == IR_MOV_RR32 || o.op == IR_MOVSXD_RR) ? 4u :
                              (o.op == IR_MOVZX_RR16 || o.op == IR_MOVSX_RR16) ? 2u : (o.op == IR_MOVZX_RR8 || o.op == IR_MOVSX_RR8) ? 1u : 0u;
        const bool cp_r = cp_w != 0u && o.r1 < 16u && o.r2 < 16u && o.r1 != RSP && o.r1 != RBP;
        const bool cp_g = cp_r && o.r1 != o.r2, cp_in = cp_r && o.r1 == o.r2;
        const bool cp_x = (o.op == IR_MOVAPS_XX) && o.r1 < 14u && o.r2 < 14u && o.r1 != o.r2;
        const uint32_t cp_src = cp_g ? O2_G(o.r2) : cp_x ? (1u << (17u + o.r2)) : 0u;
        if (new_e < kk || ((dm | cp_src) & sum) != 0u) {
            uint32_t nsum = 0u;
            for (uint32_t e = 0; e < kk; e++) {
                const uint32_t key = O2M_TB(e, O2M_KEY);
                if (!(key & O2M_F_VALID)) continue;
                if (dm & O2M_KG(key)) {
                    const int64_t nd = (int64_t)(int32_t)O2M_TB(e, O2M_DISP) - bump_c;
                    if (bump && o.r1 == (uint8_t)(key & 0xFFu) && nd > -2147483647LL && nd < 2147483647LL) O2M_TB(e, O2M_DISP) = (uint32_t)(int32_t)nd;
                    else { O2M_TB(e, O2M_KEY) = 0u; nval--; continue; }
                }
                uint32_t hold = O2M_TB(e, O2M_HOLD), strg = O2M_TB(e, O2M_STRG);
                const uint32_t h0 = hold;
                bool joined = false;
                if (cp_in && !(key & O2M_F_XMM) && ((key >> 8) & 15u) <= cp_w) {
                    if (cp_w < 8u) strg &= ~dm;
                } else if (hold & dm) {
                    const uint32_t gone = hold & dm;
                    hold &= ~dm;
                    if (hold == 0u) O2M_TB(e, O2M_LOST) = ((i - c_s) << 8) | ((strg & (1u << o2m_low(gone))) ? 0x80u : 0u) | o2m_low(gone);
                    strg &= ~dm;
                }
                // a copy of a holder holds the value too (the source is no destination of the same op)
                if (cp_g && !(key & O2M_F_XMM) && (h0 & O2_G(o.r2))) {
                    if (o.op == IR_MOV_RR64) { hold |= O2_G(o.r1); if (strg & O2_G(o.r2)) strg |= O2_G(o.r1); joined = true; }
                    else if (((key >> 8) & 15u) <= cp_w) { hold |= O2_G(o.r1); joined = true; }
                } else if (cp_x && (key & O2M_F_XMM) && (h0 & (1u << (17u + o.r2)))) {
                    hold |= 1u << (17u + o.r1); if (strg & (1u << (17u + o.r2))) strg |= 1u << (17u + o.r1); joined = true;
                }
                if (e == new_e) {
                    const uint32_t db = (key & O2M_F_XMM) ? (17u + o.r1) : (uint32_t)o.r1;
                    hold |= 1u << db; if (new_strong) strg |= 1u << db;
                    joined = true;
                }
                if (joined) {
                    O2M_TB(e, O2M_IDX) = (O2M_TB(e, O2M_IDX) & 0xFFFFu) | ((i - c_s) << 16);
                    if (h0 == 0u || (h0 & dm) == h0) O2M_TB(e, O2M_LOST) = 0xFFFFFFFFu;
                }
                if (hold != h0 || joined || cp_in) { O2M_TB(e, O2M_HOLD) = hold; O2M_TB(e, O2M_STRG) = strg; }
                nsum |= O2M_KG(key) | hold;
            }
            sum = nsum;
        }
    }
    #undef O2M_ROOT
    #undef O2M_BASE
    #undef O2M_DIST
    #undef O2M_APART
    #undef O2M_SETROOT
    return my_chg;
}

// What o2m_stage and o2p_stage need to know of the function: the jump sources of every op (O2M_JMIN / O2M_JMAX, which the caller has
// cleared), the part of the frame whose address is taken, and the registers that may take a value.
template <class SY>
__device__ inline void o2m_escapes(SY& sy, const IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ S, uint32_t c_s, uint32_t c_e,
                                   O2MCtx& cx, const IrFuncMeta* fm) {
    uint32_t my_all = 0u, my_hi = 0u, my_nlo = 0u;   // escaped frame bytes [lo, hi), displacements + 2^31 (my_nlo = ~lo)
    for (uint32_t i = c_s; i < c_e; i++) {
        const IrOp o = ops[i];
        if (o.op == IR_NOP) continue;
        if (o.op == IR_FRAME_KILL && o.r1 == 2u) {   // a volatile object: nothing of it is remembered
            const uint32_t a = (uint32_t)(int32_t)(int64_t)o.imm + 0x80000000u, b = a + o.aux;
            if (b > my_hi) my_hi = b;
            if (~a > my_nlo) my_nlo = ~a;
            my_all |= 2u;
            continue;
        }
        if (o.op == IR_JMP || o.op == IR_JCC) {
            const uint32_t t = (uint32_t)o.imm;
            if (t < n) { atomicMin(&O2M_JMIN(t), i); atomicMax(&O2M_JMAX(t), i); }
            continue;
        }
        // (an op that reads RBP names it in one of its register fields, or is one of those let through below)
        if (o.r1 != RBP && o.r2 != RBP && !(ir_has_idx(o) && ir_idx_reg(o) == RBP)) continue;
        const O2Du du = o2_du(o);
        if (!(du.use & O2_G(RBP))) continue;
        if (o.op == IR_LEA && o.r2 == RBP) {
            int32_t cd; uint32_t cs;
            o2_lea_cover(o, cd, cs);
            if (cs == 0u) my_all |= 1u;
            else {
                const uint32_t a = (uint32_t)cd + 0x80000000u, b = a + cs;
                if (b > my_hi) my_hi = b;
                if (~a > my_nlo) my_nlo = ~a;
            }
            continue;
        }
        const uint32_t mk = o2m_kind(o.op);
        // a frame access (the address stays in the operand), or one of the ops that name RBP for bookkeeping
        if (mk != 0u && ((mk >= 3u) ? o.r1 : o.r2) == RBP && !(mk == 3u && o.r2 == RBP)) continue;
        if (o.op == IR_VEX && (o.aux & (VX_MEM | VX_IDX)) == VX_MEM) continue;      // (a store among them ends all that is remembered)
        if (o.op == IR_RET || o.op == IR_LEAVE || o.op == IR_PROLOGUE_SUB_RSP || o.op == IR_PUSH || (du.prop & O2P_CALL)) continue;
        my_all |= 1u;   // RBP as a value: anything in the frame may be reached through a pointer
    }
    const uint32_t all_f = sy.or_all(my_all);
    const bool esc_all = (all_f & 1u) != 0u;
    const uint32_t esc_hi = sy.max_all(my_hi), esc_lo = ~sy.max_all(my_nlo);
    cx.esc_lo = esc_lo; cx.esc_hi = esc_hi; cx.esc_all = esc_all; cx.dirty = 0u; cx.xmem = false; cx.vol = (all_f & 2u) != 0u;
    // registers a value may be parked in: the call-clobbered ones, and call-preserved ones the function saves anyway
    cx.park_g = O2_CALLER_SAVED;
    if (fm != nullptr) {
        const uint32_t m = fm->used_callee_mask;
        if (m & 1u) cx.park_g |= O2_G(RBX);
        if (m & 2u) cx.park_g |= O2_G(R12);
        if (m & 4u) cx.park_g |= O2_G(R13);
        if (m & 8u) cx.park_g |= O2_G(R14);
        if (m & 16u) cx.park_g |= O2_G(R15);
    }
}
template <class SY>
__device__ inline bool o2m_stage(SY& sy, uint32_t lane, IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ L,
                                 uint32_t* __restrict__ S, uint32_t* __restrict__ F, const IrFuncMeta* fm,
                                 uint32_t c_s, uint32_t c_e, uint32_t passes2, bool syms, bool xmem) {
    // ---- jump sources of every op, and the part of the frame whose address is taken ----
    // (with O2B_MEM_LOOPS the stage only looks at code inside loops: that is where the executed
    //  instructions are, and most functions have none - they cost one look at their fact words)
    const bool loops_only = (passes2 & O2B_MEM_LOOPS) != 0u;
    uint32_t my_hot = loops_only ? 0u : 1u;
    for (uint32_t i = c_s; i < c_e; i++) {
        O2M_JMIN(i) = 0xFFFFFFFFu; O2M_JMAX(i) = 0u;
        if (F[i] & IRF_DEPTH_MASK) my_hot = 1u;
    }
    if (!sy.any(my_hot != 0u)) return false;
    O2MCtx cx;
    o2m_escapes(sy, ops, n, S, c_s, c_e, cx, fm);
    cx.passes2 = passes2; cx.syms = syms; cx.xmem = xmem;
    uint32_t touched = 0u;
    uint32_t my_chg = o2m_scan(ops, L, S, F, n, c_s, c_e, cx, touched);
    // Once more with the boundaries half a chunk further up (as the push / pop pass does): a table
    // starts empty at its boundary, and in a long loop body that boundary costs every iteration.
    // (the lanes' ranges are again disjoint; what the first pass touched is no place to park)
    const uint32_t chunk = (((n + 31u) >> 5) < 192u) ? 192u : ((n + 31u) >> 5);
    cx.dirty = sy.or_all(touched);
    if (n > chunk && (passes2 & O2B_MEM_SHIFT)) {
        const uint32_t h = chunk >> 1;
        uint32_t p_s = lane ? (lane * chunk - h) : 0u;
        uint32_t p_e = (lane == 31u) ? n : ((lane + 1u) * chunk - h);
        if (p_s > n) p_s = n;
        if (p_e > n) p_e = n;
        my_chg |= o2m_scan(ops, L, S, F, n, p_s, p_e, cx, touched);
    }
    return sy.any(my_chg != 0u);
}
#include "gpu_ir_cgfix.cuh"   // cgfix: late clean-ups of pointer steps and counted loops (GPUCC_OPT2B bits 24..)
#include "gpu_ir_opt2k.cuh"   // the combiner stage (o2k_stage)
#include "gpu_ir_ranges.cuh"  // general-purpose slots again, a register per live range (o2_range_stage)
#include "gpu_ir_loopmem.cuh" // memory a loop reads again and again, in a register (o2p_stage)
#include "gpu_ir_globslot.cuh" // named objects in registers across the whole function (ogs_stage)
#include "gpu_ir_invload.cuh" // loads that do not change in a loop (o2i_stage)
#include "gpu_ir_fpfold.cuh" // floating-point arithmetic on constants (o2q_stage)
#include "gpu_ir_p32cmp.cuh"  // small pointers compared in their stored form (o2j_stage)
#include "gpu_ir_jumps.cuh"    // jumps to questions that are settled (ojt_stage)
#include "gpu_ir_blockcse.cuh" // values computed again (o2u_stage)
#include "gpu_ir_splitcopy.cuh" // copies of small structures in halves (o2sc_stage)
#include "gpu_ir_search.cuh" // loops that look for an element (o2v_stage)
#include "gpu_ir_fminmax.cuh" // smallest / largest without a branch (o2n_stage)
#include "gpu_ir_fpconst.cuh"  // floating-point constants from memory (o2w_stage)
#include "gpu_ir_fma.cuh"     // fused multiply-add (o2y_stage)
#include "gpu_ir_xvec.cuh"    // vectors: copies, loads as operands (o2vx_stage)
#include "gpu_ir_xslot.cuh"   // floating-point frame slots in XMM registers (o2_xslot_stage)
#include "gpu_ir_arghome.cuh" // arguments passed in memory (o2h_stage)
#include "gpu_ir_exit.cuh"   // early exits in front of the prologue (o2e_stage)
#include "gpu_ir_cmpjmp.cuh"
#include "gpu_ir_blockorder.cuh" // the order of the blocks (obo_stage)
#include "gpu_ir_shrink.cuh" // the frame is made where it is needed (shr_stage)
#include "gpu_ir_latefold.cuh"   // late folding, around it (o2f_facts_stage, o2f_stage)

// The branch-target marks from scratch (bit 0 = target, bit 3 = reached from behind or from more than 8
// ops before): deleted jumps leave stale ones.
template <class SY>
__device__ inline void o2_remark(SY& sy, IrOp* __restrict__ ops, uint32_t n, uint32_t c_s, uint32_t c_e) {
    for (uint32_t i = c_s; i < c_e; i++) ops[i].flags &= (uint8_t)~9u;
    sy.sync();
    for (uint32_t i = c_s; i < c_e; i++)
        if (ops[i].op == IR_JMP || ops[i].op == IR_JCC) {
            const uint32_t t = (uint32_t)ops[i].imm;
            if (t < n) o2_mark_target(ops, t, !(t > i && t - i <= 8u));
        }
    sy.sync();
}

// Code no path from the entry reaches goes away (a branch on a constant leaves its other arm behind,
// `if (sizeof(void*) == 4) f(&s);`): dead code would count as a use of what it names.
// What is left falls into the code behind it, so L has to say there what is live in that code. It is not enough that
// nothing reaches the hole: a later pass may drop a `jmp` over it, and then a chunk that ends inside the hole takes
// what the code behind it needs for dead.
template <class SY>
__device__ __noinline__ bool o2_unreach_stage(SY& sy, uint32_t lane, IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ L, O2Pre* __restrict__ P,
                                        uint32_t* __restrict__ S, uint32_t c_s, uint32_t c_e) {
    for (uint32_t i = c_s; i < c_e; i++) S[O2S_W * i] = (i == 0u) ? 1u : 0u;
    bool again = !sy.any(false);
    uint32_t iters = 0u;
    while (again && iters < 400u) {
        uint32_t my_ch = 0u;
        for (uint32_t i = c_s; i < c_e; i++) {
            if (!S[O2S_W * i]) continue;
            const uint32_t nx = P[i].nx, bt = nx & O2_NX_OUT;
            if (!(nx & O2_NX_STOP) && i + 1u < n && !S[O2S_W * (i + 1u)]) { S[O2S_W * (i + 1u)] = 1u; if (i + 1u >= c_e) my_ch = 1u; }
            if (bt && bt != O2_NX_OUT && !S[O2S_W * (bt - 1u)]) { S[O2S_W * (bt - 1u)] = 1u; if (bt - 1u < i || bt - 1u >= c_e) my_ch = 1u; }
        }
        again = sy.any(my_ch != 0u);
        iters++;
    }
    if (again) return false;
    uint32_t my_chg = 0u;
    for (uint32_t i = c_s; i < c_e; i++) {
        const uint8_t op = ops[i].op;
        if (S[O2S_W * i] || op == IR_NOP || op == IR_CLABEL || op == IR_FRAME_KILL || op == IR_LEAVE || op == IR_RET || op == IR_UD2) continue;
        ops[i].op = IR_NOP; P[i] = O2Pre{0u, 0u, 0u}; my_chg = 1u;
    }
    if (!sy.any(my_chg != 0u)) return false;
    for (again = true; again;) {
        uint32_t my_ch = 0u, nxt = (c_e < n) ? L[c_e] : 0u;
        for (uint32_t i = c_e; i-- > c_s;) {
            if (!S[O2S_W * i] && !(P[i].nx & O2_NX_STOP) && (nxt & ~L[i])) { L[i] |= nxt; my_ch = 1u; }
            nxt = L[i];
        }
        again = sy.any(my_ch != 0u);
    }
    return true;
}

// `lea r,[rbp+D]` and the accesses through r further down in the same straight run: [r + d] -> [rbp + D + d].
// (The value pass does this inside a chunk; here the run may cross into the next one, and a base has one
// definition in a straight run, so no two lanes write the same op.) An `lea r2,[r + d]` becomes one of rbp
// as well; it is followed in the second pass (S marks the ones a pass starts with, so that the result does
// not depend on which lane is faster).
template <class SY>
__device__ __noinline__ void o2_leafold_stage(SY& sy, IrOp* __restrict__ ops, O2Pre* __restrict__ P, uint32_t* __restrict__ S, uint32_t n, uint32_t c_s, uint32_t c_e) {
  for (int pass = 0; pass < 2; pass++) {
    for (uint32_t i = c_s; i < c_e; i++) S[O2S_W * i] = (ops[i].op == IR_LEA && ops[i].r2 == RBP && (ops[i].flags & 0x30u) == 0u) ? 1u : 0u;
    sy.sync();
    uint32_t my_lea = 0u;
    for (uint32_t i = c_s; i < c_e; i++) {
        if (!S[O2S_W * i]) continue;
        const uint8_t r = ops[i].r1;
        if (r == RSP || r == RBP) continue;
        int32_t cd; uint32_t cs;
        o2_lea_cover(ops[i], cd, cs);
        if (cs == 0u) continue;
        const int64_t D = (int64_t)(int32_t)(int64_t)ops[i].imm;
        for (uint32_t x = i + 1u, cnt = 0u; x < n && cnt < 64u; x++) {
            if (ops[x].flags & 1u) break;
            const uint8_t op = ops[x].op;
            if (op == IR_NOP) continue;
            if (op == IR_CLABEL) break;
            cnt++;
            if (ir_is_mem_op(op) && op != IR_LEA_IDX && op < IR_K_FIRST && !ir_has_idx(ops[x]) && (ops[x].flags & 0x30u) == 0u) {
                const bool st = (op == IR_MOV_MR64 || op == IR_MOV_MR32 || op == IR_MOV_MR16 || op == IR_MOV_MR8 || op == IR_MOVSD_MX || op == IR_MOVSS_MX);
                const int64_t nd = D + (int64_t)(int32_t)(int64_t)ops[x].imm;
                // (inside the object the address belongs to: the slots go by the displacement)
                if ((st ? ops[x].r1 : ops[x].r2) == r && nd >= cd && nd < (int64_t)cd + (int64_t)cs) {
                    ops[x].imm = (uint64_t)nd;
                    if (st) ops[x].r1 = RBP; else ops[x].r2 = RBP;
                    P[x].use = o2_du(ops[x]).use;
                }
            } else if (op == IR_LEA && ops[x].r2 == r) {
                const int64_t nd = D + (int64_t)(int32_t)(int64_t)ops[x].imm;
                const uint32_t ax = o2_fits32(nd) ? o2_lea_aux((int32_t)nd, cd, cs) : 0u;
                if (ax) { ops[x].imm = (uint64_t)nd; ops[x].aux = ax; ops[x].r2 = RBP; P[x].use = O2_G(RBP); my_lea = 1u; }
            }
            if ((P[x].def & O2_G(r)) || (P[x].nx & O2_NX_STOP)) break;
        }
    }
    if (!sy.any(my_lea != 0u)) break;
  }
}

// o2_addrflow_stage on all pairs, again while it finds something (a parameter handed on to a nested
// inlined call is a copy of a slot the run before resolved). True when it changed the function.
template <class SY>
__device__ inline bool o2_addrflow_run(SY& sy, uint32_t lane, IrOp* __restrict__ ops, uint32_t n, O2Pre* __restrict__ P,
                                       uint32_t* __restrict__ S, uint32_t c_s, uint32_t c_e, uint32_t* __restrict__ W) {
    bool any = false;
    for (uint32_t rep = 0u, skip = 0u; rep < 8u; rep++) {
        const uint32_t r = o2_addrflow_stage(sy, lane, ops, n, P, S, c_s, c_e, W, skip);
        sy.sync();
        if (r & 1u) { any = true; skip = 0u; }
        else if (r & 2u) skip += 32u;
        else break;
    }
    return any;
}

// Debug aid (GPUCC_O2_CHECK=1, O2_TGT_CHECK; the first failure is kept in the function's IrFuncMeta): the registers that really are live, computed in scratch, against L, which the
// stages that rewrite ops within a round promise to keep an upper bound.
//   every op:   behind the stages that enter what they lengthen in L
//   cuts only:  behind the value pass, which lengthens live ranges inside a straight run without telling L. Dead code
//               removal follows those backward from the end of its chunk; it reads L there and at the targets of jumps.
template <class SY>
__device__ __noinline__ void o2_check_live(SY& sy, const IrOp* __restrict__ ops, uint32_t n, const uint32_t* __restrict__ L,
                                           uint32_t* __restrict__ S, uint32_t c_s, uint32_t c_e, bool cuts, IrFuncMeta* fm, uint32_t what) {
    if (S == nullptr || fm == nullptr) return;
    #define O2C_X(i) S[O2S_W * (i)]
    sy.sync();
    for (uint32_t i = c_s; i < c_e; i++) O2C_X(i) = 0u;
    sy.sync();
    bool again = true;
    for (uint32_t it = 0; again && it < 400u; it++) {
        uint32_t my = 0u;
        for (uint32_t i = c_e; i-- > c_s;) {
            const O2Pre p = o2_pre(ops[i], o2_du(ops[i]), n);
            uint32_t out = ((p.nx & O2_NX_STOP) || i + 1u >= n) ? 0u : O2C_X(i + 1u);
            const uint32_t bt = p.nx & O2_NX_OUT;
            if (bt && bt != O2_NX_OUT) out |= O2C_X(bt - 1u);
            if (ops[i].op == IR_FRAME_KILL && ops[i].r1 == 0u) out &= ~ops[i].aux;   // (see o2_range_stage)
            const uint32_t v = p.use | (out & ~p.def);
            if (v != O2C_X(i)) { O2C_X(i) = v; my = 1u; }
        }
        again = sy.any(my != 0u);
    }
    if (again) o2_check_fail(fm, O2CHK_NOT_DONE, 0u, 0u);
    else for (uint32_t i = c_s; i < c_e; i++) {
        uint32_t at = i;
        if (cuts && i != c_s) {
            const uint32_t bt = o2_pre(ops[i], o2_du(ops[i]), n).nx & O2_NX_OUT;
            if (bt == 0u || bt == O2_NX_OUT) continue;
            at = bt - 1u;
        }
        const uint32_t m = O2C_X(at) & ~L[at];
        if (m) { o2_check_fail(fm, what, at, m); break; }
    }
    sy.sync();
    #undef O2C_X
}
// The code in front of (k = 0) and behind (k = 1) the remembered-memory stage, for opt_value_check.hpp
#define O2_CHECK_KEEP(k) do { if ((tgt & O2_TGT_CHECK) && fm && fm->chk_ops && n <= fm->chk_cap) { sy.sync(); \
    for (uint32_t i = c_s; i < c_e; i++) { fm->chk_ops[(k) * n + i] = ops[i]; if ((k) == 0u) ((uint32_t*)(fm->chk_ops + 2u * n))[i] = F ? F[i] : 0u; } \
    sy.sync(); if (lane == 0u && (k) == 1u) fm->chk_len = n; sy.sync(); } } while (0)
#define O2_CHECK_LIVE(what) do { if (tgt & O2_TGT_CHECK) o2_check_live(sy, ops, n, L, S, c_s, c_e, false, fm, what); } while (0)
#define O2_CHECK_CUTS(what) do { if (tgt & O2_TGT_CHECK) o2_check_live(sy, ops, n, L, S, c_s, c_e, true, fm, what); } while (0)
// What comes behind the loop stage: combiner, late folding, jump clean-up, callee-saved trim, frame removal.
#include "gpu_ir_sxdef.cuh"   // sign extensions at the definition (osx_stage)
#include "gpu_ir_bitsel.cuh"  // a choice by one bit of data without a branch (obs_stage)
#include "gpu_ir_xcopy.cuh"   // register copies (oxc_stage)
#include "gpu_ir_ripmem.cuh"  // the address of a named object in the operand (o2rm_stage)
template <class SY>
__device__ inline void opt2_tail(SY& sy, uint32_t lane, IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ L,
                                 O2Pre* __restrict__ P, uint32_t passes, uint32_t* __restrict__ S, IrFuncMeta* fm,
                                 uint32_t passes2, uint32_t tgt, uint32_t c_s, uint32_t c_e, int rounds_used, uint64_t sw2, uint32_t cap = 0u) {   // cap: places the function has in all arrays (0: n)
    if (sw2 & O2_SW_HOME) o2h_stage(sy, lane, ops, n, c_s, c_e);
    if ((sw2 & O2_SW_SEARCH) && S != nullptr) o2v_stage(sy, lane, ops, n, L, P, S, c_s, c_e);
    if (sw2 & O2_SW_FMIN) o2n_stage(sy, ops, n, L, P, c_s, c_e, (passes & (1u << 20)) && S != nullptr && n <= O2L_PMASK);
    if (sw2 & O2_SW_XVEC) o2vx_stage(sy, ops, n, L, P, c_s, c_e, (passes & (1u << 20)) && S != nullptr && n <= O2L_PMASK, (sw2 & O2_SW_XNAN) != 0u);
    // combiner (gpu_ir_opt2k.cuh; GPUCC_OPT2B bits 8-11): behind the loop stage, on liveness of its own
    // late folding (gpu_ir_latefold.cuh; GPUCC_OPT2C): needless extensions in front of it, a second sweep behind it
    if ((sw2 & O2_SW_SXDEF) && (O2_TGT_FOLD(tgt) & O2F_FACTS) && (passes2 & O2K_ALL) && S != nullptr) osx_stage(sy, ops, n, L, P, S, c_s, c_e);
    if ((O2_TGT_FOLD(tgt) & O2F_FACTS) && S != nullptr) o2f_facts_stage(sy, ops, n, S, c_s, c_e);
    o2k_stage(sy, ops, n, L, P, passes2, c_s, c_e, (passes & (1u << 20)) && S != nullptr && n <= O2L_PMASK, tgt, (O2_TGT_FOLD(tgt) & (O2F_FIRST | O2F_AGAIN)) != O2F_AGAIN);
    o2f_stage(sy, lane, ops, n, L, P, passes2, c_s, c_e, tgt);
    // (again: an `int` that is the place is a plain copy only now, and a value in the frame is part of the compare by now)
    if (sw2 & O2_SW_FMIN) o2n_stage(sy, ops, n, L, P, c_s, c_e, (passes & (1u << 20)) && S != nullptr && n <= O2L_PMASK);
    if (sw2 & O2_SW_BITSEL) {
        obs_stage(sy, ops, n, L, P, c_s, c_e, (sw2 & O2_SW_BITFAR) != 0u, fm);
        // again with the lanes' parts shifted by half: a choice that lay across a boundary was not seen
        const uint32_t ch = (((n + 31u) >> 5) < 192u) ? 192u : ((n + 31u) >> 5), h = ch >> 1;
        if (n > ch) { const uint32_t a = lane ? lane * ch - h : 0u, b = lane == 31u ? n : (lane + 1u) * ch - h; obs_stage(sy, ops, n, L, P, a < n ? a : n, b < n ? b : n, (sw2 & O2_SW_BITFAR) != 0u, fm); }
    }
    if (sw2 & O2_SW_FPCONST) o2w_stage(sy, ops, n, L, P, c_s, c_e);
    if (sw2 & O2_SW_FMA) o2y_stage(sy, ops, n, L, P, c_s, c_e, (sw2 & O2_SW_CONTRACT) != 0u);
    if ((sw2 & O2_SW_XVEC) && S != nullptr) o2vz_stage(sy, ops, n, S, c_s, c_e);
    if (sw2 & O2_SW_XCOPY) oxc_stage(sy, ops, n, L, P, c_s, c_e, (sw2 & O2_SW_XCOPYG) ? 3u : 1u);
    if (sw2 & O2_SW_CMPJMP) ocj_stage(sy, ops, n, L, P, c_s, c_e);
    // tidy: `jcc A; jmp B; A:` -> `j!cc B`, then jumps to jumps. Liveness is not needed any more, so L
    // holds the new targets between the step that reads other chunks' ops and the step that writes.
    if (passes & O2T_JUMPS) {
        for (uint32_t i = c_s; i < c_e; i++) {
            const IrOp jc = ops[i];
            if (jc.op != IR_JCC || jc.r1 > 15u || (jc.flags & 0x30u)) continue;
            uint32_t x = i + 1u;
            while (x < c_e && ops[x].op == IR_NOP && !(ops[x].flags & 1u)) x++;
            if (x >= c_e || ops[x].op != IR_JMP || (ops[x].flags & 0x31u)) continue;
            const uint32_t tA = (uint32_t)jc.imm;
            if (tA <= x || tA > c_e || tA - x > 8u) continue;
            bool gap = true;
            for (uint32_t k = x + 1u; k < tA; k++) if (ops[k].op != IR_NOP) { gap = false; break; }
            if (!gap) continue;
            ops[i].r1 = (uint8_t)(jc.r1 ^ 1u); ops[i].r2 = ir_odds_inv(jc.r2); ops[i].imm = ops[x].imm;
            ops[x].op = IR_NOP;
        }
        sy.sync();
        for (uint32_t i = c_s; i < c_e; i++) {
            if (ops[i].op != IR_JMP && ops[i].op != IR_JCC) continue;
            uint32_t t = (uint32_t)ops[i].imm;
            for (int hop = 0; hop < 4 && t < n; hop++) {
                uint32_t a = t;
                while (a < n && (ops[a].op == IR_NOP || ops[a].op == IR_FRAME_KILL)) a++;
                if (a >= n || a == i || ops[a].op != IR_JMP || (ops[a].flags & 0x30u) || (uint32_t)ops[a].imm == t) break;
                t = (uint32_t)ops[a].imm;
            }
            L[i] = t;
        }
        sy.sync();
        for (uint32_t i = c_s; i < c_e; i++) {
            if ((ops[i].op == IR_JMP || ops[i].op == IR_JCC) && (ops[i].flags & 0x30u) == 0u && (uint32_t)ops[i].imm < n)
                ops[i].imm = (uint64_t)L[i];
        }
        sy.sync();
    }

    // 5. JMP to the next real op
    uint32_t my_regs = 0u;   // GPRs some op still names (for the callee-saved clean-up below)
    for (uint32_t i = c_s; i < c_e; i++) {
        if (fm != nullptr && ops[i].op != IR_NOP && ops[i].op != IR_RET && ops[i].op != IR_LEAVE && ops[i].op != IR_PROLOGUE_SUB_RSP) {
            const O2Du du = o2_du(ops[i]);
            my_regs |= du.use | du.def;
        }
        if ((passes & 8u) && ops[i].op == IR_JMP && (ops[i].flags & 0x30u) == 0u) {
            uint32_t t = (uint32_t)ops[i].imm;
            if (t > i && t <= n && t - i <= 16u) {
                bool only_nops = true;
                for (uint32_t k = i + 1u; k < t; k++) if (ops[k].op != IR_NOP) { only_nops = false; break; }
                if (only_nops) ops[i].op = IR_NOP;
            }
        }
    }
    sy.sync();
    // 6. A callee-saved register that no op names any more (its slot was propagated away) needs no
    //    save and restore: both are generated from the mask, and so are their places in the save area.
    //    (In front of core1's frame stage, which counts the registers that are saved: with an even
    //    number of pushes a frameless function that makes calls pushes one more word.)
    if (fm != nullptr && (passes2 & O2B_CSR_TRIM)) {
        const uint32_t regs = sy.or_all(my_regs);
        if (lane == 0u && fm->used_callee_mask) {
            static const uint8_t CSR[5] = {RBX, R12, R13, R14, R15};
            uint32_t m = (uint32_t)fm->used_callee_mask;
            for (int r = 0; r < 5; r++) if (((m >> r) & 1u) && !(regs & O2_G(CSR[r]))) m &= ~(1u << r);
            fm->used_callee_mask = (uint8_t)m;
        }
        sy.sync();
    }
    // core1: last of all, when nothing will look at frame slots or RSP again
    if (passes & O2C_ADDR) { o2c_addr_chunk(ops, c_s, c_e, passes); sy.sync(); }
    // cgfix: several steps of one pointer in a straight run (behind the stage above: both only read their own chunk)
    if (passes2 & O2B_CG_BUMP) { cgf_bump_chunk(ops, c_s, c_e); sy.sync(); }
    // Debug aid (-DGPUCC_O2_ROUNDS_DIAG): the number of rounds the driver took for this function is
    // added to its frame size, shifted left by 20 (and every function keeps its frame, to show it).
    // The code is not meant to run; read the counts off the `sub $...,%rsp` of each function with objdump.
#ifdef GPUCC_O2_ROUNDS_DIAG
    if (lane == 0u) for (uint32_t q_ = 0; q_ < 8u && q_ < c_e; q_++)
        if (ops[q_].op == IR_PROLOGUE_SUB_RSP) { ops[q_].imm += (uint64_t)rounds_used << 20; break; }
    sy.sync();
#else
    (void)rounds_used;
    if (passes & O2C_FRAME) o2c_frame_stage(sy, lane, ops, n, fm, passes, c_s, c_e);
    const bool shr = (passes & O2C_HOSTED) && (sw2 & O2_SW_SHRINK);
    const bool shrunk = shr && shr_stage(sy, lane, ops, n, L, P, S, fm, c_s, c_e);
    if (!shrunk && (passes & O2C_HOSTED) && (tgt & O2_TGT_EXIT)) o2e_stage(sy, lane, ops, n, c_s, c_e);
    if (shr) shr_exits(sy, ops, n, L, fm, c_s, c_e);
    if ((sw2 & O2_SW_RIPMEM) && (passes & 6u) == 6u) { sy.sync(); o2rm_stage(sy, ops, n, L, P, c_s, c_e, (sw2 & O2_SW_ABSMEM) != 0u); }
    if ((passes & O2C_HOSTED) && (sw2 & O2_SW_BORDER)) obo_stage(sy, lane, ops, n, L, P, S, fm, cap > n ? cap : n, c_s, c_e, (sw2 & O2_SW_BSWITCH) != 0u, (sw2 & O2_SW_CMPJMP) != 0u);
#endif
}

template <class SY>
__device__ inline void opt2_run(SY& sy, uint32_t lane, IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ L,
                                O2Pre* __restrict__ P, uint32_t passes, uint32_t ret_use,
                                uint32_t* __restrict__ S = nullptr, IrFuncMeta* fm = nullptr,
                                uint32_t* __restrict__ W = nullptr, uint32_t passes2 = O2B_DEFAULT, uint32_t tgt = 4u,
                                uint32_t* __restrict__ F = nullptr, uint64_t sw2 = 0u) {   // F: front-end facts, one word per op (IRF_*), or null; sw2: O2_SW_*
    if (!(passes2 & O2B_FACTS)) F = nullptr;
    if (n < 8u || L == nullptr) return;
    if (n >= O2S_BATCH_MAX_N) passes2 &= ~O2B_SPLIT;   // (the longest functions decide the compile time)
    // Small functions stay on few lanes: PUSH..POP regions and basic blocks must not straddle chunks.
    const uint32_t chunk = (((n + 31u) >> 5) < 192u) ? 192u : ((n + 31u) >> 5);
    const uint32_t c_s = (lane * chunk < n) ? lane * chunk : n;
    const uint32_t c_e = (c_s + chunk < n) ? (c_s + chunk) : n;

    // 0. eligibility + clear
    uint32_t my_bail = 0u;
    for (uint32_t i = c_s; i < c_e; i++) {
        if (ops[i].op == IR_RET && (ret_use & O2_FLAGS) && (passes & 1024u) && !(sw2 & O2_SW_RESUME)) ops[i].aux = ret_use;
        O2Du du = o2_du(ops[i]);
        if (du.prop & O2P_BAIL) my_bail = 1u;
        if ((du.prop & O2P_CALL) && !ir_is_asm(ops[i].op) && !(sw2 & O2_SW_RESUME)) { ops[i].aux = o2_call_arg_regs(ops, i) | O2_FLAGS; du = o2_du(ops[i]); }
        // (after aux is final: the cached transfer function of a CALL / RET depends on it)
        P[i] = o2_pre(ops[i], du, n);
        L[i] = 0u;
    }
    if (sy.any(my_bail != 0u)) return;

    // ---- Order of the stages that lay out the frame (tests/hip/stages.c has all of them in one function) ----
    // The frame, from rbp downwards: the code generator's locals | expression temporaries (an integer
    // row, then a floating-point row) | the save area of the callee-saved registers | hoisted values.
    //   round 0    push / pop pairs (a second time with shifted chunk boundaries), value pass, branch
    //              threading, if-conversion, value pass.
    //   round 1    o2_addrslot_stage (it needs the `lea`s the value pass of round 0 made; it only
    //              deletes stores and turns loads into `lea`s, the frame keeps its shape);
    //              push / pop pairs again; o2_tmpslot_stage for the temporaries the pair pass left: the
    //              one stage that moves the save area (it grows the frame between the locals and the
    //              save area and sets callee_save_base); o2_align_stage (rsp no longer moves between
    //              the prologue and the calls once the temporaries are off the stack); value pass.
    //   round 2..  dead code in front of the frame-slot stage, then o2_slot_stage (up to three
    //              batches): registers for the locals and for the temporaries' slots alike. It may
    //              claim callee-saved registers; the save area then grows downwards at the bottom of
    //              the frame, which is where the temporaries stage left it. Value pass after each
    //              batch, and once more when if-conversion or narrowing changed something later.
    //   afterwards loop inversion, then o2_loop_stage. It must stay the LAST stage that touches the
    //              frame layout: its slots lie below the frame size the prologue has at that moment
    //              (-(size + 8), -(size + 16), ...), that is below the save area wherever the stages
    //              above put it, and it only grows the size. A stage that computes the save area from
    //              the prologue size (o2_slot_stage, o2_tmpslot_stage) run after it would put the save
    //              area over its slots, and one that honours IR_FRAME_KILL would take its slots for
    //              dead: every marker covers them.
    //   at the end the jump clean-up (L is scratch from there on: no liveness after it), jump-to-next
    //              and the callee-saved trim. The trim only clears bits of used_callee_mask: the save
    //              area keeps its size and its place, the saves that remain move up inside it. A
    //              callee-saved register the loop stage took for a hoisted value is named by an op and
    //              stays.
    //   last       core1's two steps: frame addresses into memory operands (o2c_addr_chunk), then
    //              o2c_frame_stage, which removes the frame of a function that does not need one. It
    //              sees the frame as all the stages above left it - temporaries, save area and hoisted
    //              slots are plain [rbp + d] operands that move into the red zone together - and it must
    //              come behind the trim: it decides from the number of saved registers whether a
    //              function that makes calls needs one more push to keep rsp aligned.
    const bool resume = (sw2 & O2_SW_RESUME) != 0u;     // k_vreg has given the slots their registers
    bool slots_done = resume || (S == nullptr) || (W == nullptr) || !(passes & 4096u);
    bool xslots_first = false;
    bool xslots_done = (S == nullptr) || (W == nullptr) || !(tgt & O2_TGT_XSLOT);
    bool ranges_done = slots_done || F == nullptr || n > O2R_MAX_N || !(tgt & O2_TGT_RANGES);
    uint32_t range_batch = 0u;
    bool vals_again = resume, vals_rerun = false, addr_done = false;
    bool mem_done = (F == nullptr) || (S == nullptr) || !(passes2 & O2B_MEM);   // step 3: o2m_stage has run
    uint32_t slot_batch = 0u;
    int max_round = resume ? 5 : 4;
    // Debug aid (GPUCC_OPT2_ROUNDS=N, carried in the top four bits of passes2): stop the driver after
    // N rounds, to look at the code in between. 0 = no limit.
    const int round_lim = (int)(passes2 >> 28);
    int rounds_used = 0;
    for (int round = resume ? 2 : 0; round < max_round; round++) {
        if (round_lim && round >= round_lim) break;
        rounds_used++;
        // 1. liveness: Jacobi over chunks. L only grows, so racy reads of other chunks are safe;
        //    the result is exact once a whole sweep changes nothing.
        if (round > 0) {
            for (uint32_t i = c_s; i < c_e; i++) { P[i] = o2_pre(ops[i], o2_du(ops[i]), n); L[i] = 0u; }
            sy.sync();
        }
        bool again = true;
        uint32_t iters = 0u;
        while (again && iters < 200u) {
            uint32_t my_ch = 0u;
            uint32_t nxt = (c_e < n) ? L[c_e] : O2_ALL;   // live-in of the op after i
            for (uint32_t i = c_e; i-- > c_s;) {
                const O2Pre p = P[i];
                uint32_t out = (p.nx & O2_NX_STOP) ? 0u : nxt;
                const uint32_t bt = p.nx & O2_NX_OUT;
                if (bt) out |= (bt == O2_NX_OUT) ? O2_ALL : L[bt - 1u];
                nxt = p.use | (out & ~p.def);
                if (nxt != L[i]) { L[i] = nxt; my_ch = 1u; }
            }
            again = sy.any(my_ch != 0u);
            iters++;
        }
        if (again) return;   // did not converge: leave the function as it is (everything so far is sound)

        // Frame slots, once, on the cleaned-up code (the liveness just computed is exact for it).
        // Afterwards the renamed values go through copy propagation and dead code removal again.
        // A function with more than 32 slots gets the stage again for the next 32 (this round still if
        // nothing was renamed, else after the next liveness run).
        if (round >= 2 && !slots_done) {
            bool chg = false;
            // Dead address computations left behind by the value pass would count as escapes: remove
            // them first. (L and P then describe a superset of what is left, which is all the stage needs.)
            if ((passes & 4u) && (passes & 131072u)) {
                o2_dce_chunk(ops, L, n, c_s, c_e);
                for (uint32_t i = c_s; i < c_e; i++) if (ops[i].op == IR_NOP) { P[i].use = 0u; P[i].def = 0u; }
                sy.sync();
            }
            // Addresses kept in slots, once more: the temporaries have become slots since round 1, and the value
            // pass has moved values around. (What this finds only takes uses away: L stays an upper bound and P is
            // kept exact. o2_leafold_stage puts the addresses into the accesses.)
            if (!addr_done && (passes2 & O2B_SPLIT) && (passes2 & O2B_ADDRSLOT)) {
                addr_done = true;
                o2_unreach_stage(sy, lane, ops, n, L, P, S, c_s, c_e);
                sy.sync();
                o2_remark(sy, ops, n, c_s, c_e);
                o2_addrflow_run(sy, lane, ops, n, P, S, c_s, c_e, W);
            }
            if (passes2 & O2B_SPLIT) o2_leafold_stage(sy, ops, P, S, n, c_s, c_e);
            if ((sw2 & O2_SW_EARLY) && fm != nullptr) {       // k_vreg goes on from here
                if (lane == 0u) {
                    fm->frame0 = 0u;
                    for (uint32_t i = 0u; i < 16u && i < n; i++) if (ops[i].op == IR_PROLOGUE_SUB_RSP) fm->frame0 = (uint32_t)ops[i].imm;
                    fm->vr = 1u;
                }
                sy.sync();
                return;
            }
            while (!slots_done && !chg) {
                chg = o2_slot_stage(sy, lane, ops, n, L, P, S, fm, passes, c_s, c_e, W, slot_batch, passes2, F);
                slot_batch++;
                // (not for the longest functions: there every extra liveness run shows in the compile time)
                if (W[O2S_NC] < 32u || slot_batch >= O2S_BATCHES || n >= O2S_BATCH_MAX_N) slots_done = true;
            }
            if (chg) { vals_again = true; max_round = round + 3; continue; }
        }
        // What is still in memory, live range by live range (gpu_ir_ranges.cuh). Moves between the ops
        // end the round, whole renamed ranges do not: L and P are kept up to date.
        if (round >= 2 && slots_done && !ranges_done) {
            const bool big = n >= O2S_BATCH_MAX_N;
            uint32_t r = 0u;
            while (!ranges_done && !(r & 2u)) {
                r |= o2_range_stage(sy, lane, ops, n, L, P, S, fm, c_s, c_e, W, F, range_batch, big ? 4u : 5u, (tgt & O2_TGT_RSPLIT) ? 3u : 0u, (tgt & O2_TGT_CHECK) != 0u);
                if (!(r & 2u)) O2_CHECK_LIVE(O2CHK_RANGES);
                range_batch++;
                if (W[O2S_NC] < 32u || range_batch >= (big ? 1u : 2u)) ranges_done = true;
            }
            if (r) { vals_again = true; max_round = round + 3; continue; }
        }
        // Floating-point slots, once, on exact liveness: behind the general ones, in front of the stage
        // below, which would otherwise remember the slots this one renames.
        if (round >= 2 && slots_done && !xslots_done) {
            if (!xslots_first) {
                xslots_first = true;
                if (!(sw2 & O2_SW_XADDR) || F == nullptr || !(passes & 4u)) xslots_done = true;
                if (o2_xslot_stage(sy, lane, ops, n, L, P, S, c_s, c_e, W, (sw2 & O2_SW_XCALL) ? F : nullptr, (sw2 & O2_SW_XVEC) != 0u)) { vals_again = true; max_round = round + 3; continue; }
            }
            // Then the slots whose address was taken and is no longer: they get what the others have left.
            if (!xslots_done) {
                xslots_done = true;
                if (o2x_unmark(sy, ops, F, c_s, c_e)) {
                    // (an address nobody uses any more would keep its slot in memory; L and P then describe more than is left, which is all the stage needs)
                    o2_dce_chunk(ops, L, n, c_s, c_e);
                    for (uint32_t i = c_s; i < c_e; i++) if (ops[i].op == IR_NOP) { P[i].use = 0u; P[i].def = 0u; }
                    sy.sync();
                    if (o2_xslot_stage(sy, lane, ops, n, L, P, S, c_s, c_e, W, (sw2 & O2_SW_XCALL) ? F : nullptr, (sw2 & O2_SW_XVEC) != 0u)) { vals_again = true; max_round = round + 3; continue; }
                }
            }
        }
        // ---- step 3 (docs/facts.md): remembered memory, once, on the code the frame-slot stage left. ----
        //      In the first round that starts with the frame slots done: its liveness is exact, and its
        //      value pass (due anyway after the frame-slot stage) and dead code removal take what the
        //      stage turns into register copies, so the stage costs no round of its own. It lengthens
        //      live ranges and enters every one of them in L, which therefore still covers the code.
        if (round >= 2 && slots_done && !mem_done) {
            mem_done = true;
            O2_CHECK_LIVE(O2CHK_BEFORE_MEM);
            O2_CHECK_KEEP(0u);
            if (o2m_stage(sy, lane, ops, n, L, S, F, fm, c_s, c_e, passes2, (sw2 & O2_SW_GLOBMEM) != 0u, (sw2 & O2_SW_XMEM) != 0u)) vals_again = true;
            O2_CHECK_KEEP(1u);
            O2_CHECK_LIVE(O2CHK_MEM);
        }
        // Settled jumps (gpu_ir_jumps.cuh) go over ops whose results L says nobody reads: so here, where L still covers the code. The value pass below puts one
        // register in the place of another (`cmp eax, 3` becomes `cmp esi, 3`) and does not enter that in L (until 01-01 the stage stood behind it: wrong code).
        bool jumped = false;
        if (round >= 1 && S != nullptr && (passes & 256u) && (sw2 & O2_SW_JUMPS)) jumped = ojt_stage(sy, ops, L, S, n, c_s, c_e);
        if (round <= 1) {
            if (round == 1 && S != nullptr && (passes2 & O2B_SPLIT)) { o2_unreach_stage(sy, lane, ops, n, L, P, S, c_s, c_e); sy.sync(); }
            // (after the value pass of round 0 has put every frame address into one `lea`; the one of this
            //  round folds the addresses this stage hands out)
            if (round == 1 && S != nullptr && W != nullptr && (passes2 & O2B_ADDRSLOT)) {
                // (again while it finds something: a parameter handed on to a nested inlined call is a
                //  copy of a slot the run before resolved)
                for (int rep = 0; rep < 3; rep++) {
                    const bool chg = o2_addrslot_stage(sy, lane, ops, n, S, c_s, c_e, W);
                    sy.sync();
                    if (!chg) break;
                }
                if (passes2 & O2B_SPLIT) o2_addrflow_run(sy, lane, ops, n, P, S, c_s, c_e, W);
            }
            if (passes & 1u) o2_pushpop_chunk(ops, L, n, c_s, c_e);
            sy.sync();
            // A PUSH..POP pair that straddles a chunk boundary is not converted above; in a long loop
            // body that costs a push, a pop and the stack traffic of everything nested inside on every
            // iteration. So once more with the boundaries half a chunk further up (bit 24).
            // Only in round 0, which ends by recomputing the liveness: dead code removal trusts L at
            // its own chunk boundaries, and a pair converted here keeps a register alive across one.
            // The choice of registers stays sound on this round's L: a pair converted here cannot lie
            // inside a pair converted above (that one would straddle the same boundary), pairs inside
            // it show their registers in the ops, and pairs beside it do not overlap it.
            if (round == 0 && (passes & 1u) && (passes & (1u << 24)) && n > chunk) {
                const uint32_t h = chunk >> 1;
                uint32_t p_s = lane ? (lane * chunk - h) : 0u;
                uint32_t p_e = (lane == 31u) ? n : ((lane + 1u) * chunk - h);
                if (p_s > n) p_s = n;
                if (p_e > n) p_e = n;
                o2_pushpop_chunk(ops, L, n, p_s, p_e);
                sy.sync();
            }
            // Once the expression temporaries are off the stack. (It only removes uses and definitions
            // of RSP, R11 and EFLAGS in front of a call, so the liveness of this round stays an upper bound.)
            if (round == 1 && S != nullptr && fm != nullptr && (passes & 262144u)) o2_tmpslot_stage(sy, lane, ops, n, P, S, fm, c_s, c_e);
            if (round == 1 && S != nullptr && (passes & 65536u)) o2_align_stage(sy, lane, ops, n, P, S, c_s, c_e);
        }
        if (round <= 1 || vals_again) {
            vals_again = false;
            if (passes & 2u) o2_values_chunk(ops, L, n, c_s, c_e, passes);
            sy.sync();
        }
        if (round == 0) {
            if (passes & 2u) {
                if (passes & 256u) { o2_thread_chunk(ops, L, n, c_s, c_e); sy.sync(); }
                // Constant-folded and threaded branches leave stale branch-target marks: rebuild them
                // (bit 0 = target, bit 3 = reached by a jump from behind or from more than 8 ops before)
                // and run the value pass again so knowledge is no longer dropped at labels nobody jumps to.
                for (uint32_t i = c_s; i < c_e; i++) ops[i].flags &= (uint8_t)~9u;
                sy.sync();
                for (uint32_t i = c_s; i < c_e; i++) {
                    if (ops[i].op == IR_JMP || ops[i].op == IR_JCC) {
                        const uint32_t t = (uint32_t)ops[i].imm;
                        if (t < n) o2_mark_target(ops, t, !(t > i && t - i <= 8u));
                    }
                }
                sy.sync();
                if (passes & 256u) {
                    uint32_t my_up = 0u;
                    for (uint32_t i = c_s; i < c_e; i++) my_up |= o2_upper_any(ops[i]);
                    my_up = sy.or_all(my_up);
                    o2_ifconv_chunk(ops, L, n, c_s, c_e, O2_NUP_REGS & ~my_up, passes, passes2);
                    sy.sync();
                }
                o2_values_chunk(ops, L, n, c_s, c_e, passes);
                sy.sync();
            }
            continue;        // liveness is stale now: recompute before the next step
        }
        O2_CHECK_CUTS(O2CHK_VALUES);
        uint32_t rem = (passes & 4u) ? o2_dce_chunk(ops, L, n, c_s, c_e) : 0u;
        uint32_t rem_late = 0u;   // changes by if-conversion and narrowing (they run behind the value pass)
        sy.sync();
        // (after dead code is gone, so that related ops are adjacent)
        if (passes & (16u | 256u)) {
            // Registers whose upper half no op reads (flow-insensitive): a 32-bit local that lives in
            // a register is only ever read through 32-bit moves and extensions.
            uint32_t my_up = 0u;
            for (uint32_t i = c_s; i < c_e; i++) my_up |= o2_upper_any(ops[i]);
            my_up = sy.or_all(my_up);
            uint32_t nup = O2_NUP_REGS & ~my_up;
            if (passes & 256u) {
                // Marks left behind by deleted jumps would hide most patterns: rebuild them first.
                for (uint32_t i = c_s; i < c_e; i++) ops[i].flags &= (uint8_t)~9u;
                sy.sync();
                for (uint32_t i = c_s; i < c_e; i++) {
                    if (ops[i].op == IR_JMP || ops[i].op == IR_JCC) {
                        const uint32_t t = (uint32_t)ops[i].imm;
                        if (t < n) o2_mark_target(ops, t, !(t > i && t - i <= 8u));
                    }
                }
                sy.sync();
                if (jumped) rem_late++;
                const uint32_t nsel = o2_ifconv_chunk(ops, L, n, c_s, c_e, nup, passes, passes2);
                rem_late += nsel;
                // A select reads all 64 bits of a register that nobody read so far (the arm's value in a fresh one): what was found above no longer
                // holds, and narrowing would make the sign extension in front of it a 32-bit move (`long r = 1; if (c) r = w;` with w < 0).
                if (sy.any(nsel != 0u)) {
                    my_up = 0u;
                    for (uint32_t i = c_s; i < c_e; i++) my_up |= o2_upper_any(ops[i]);
                    nup = O2_NUP_REGS & ~sy.or_all(my_up);
                }
            }
            // (loop vectoriser: addresses into vector operands. Not counted as "late": the value pass has
            //  nothing to gain from it, so it does not ask for the extra value pass.)
            if (passes & 64u) rem += o2_vex_fold_chunk(ops, L, n, c_s, c_e);
            if (passes & 16u) rem_late += o2_narrow_chunk(ops, L, n, c_s, c_e, nup, passes);
            rem += rem_late;
            sy.sync();
        }
        // tidy: last in the round, because it lengthens live ranges behind the liveness computed above.
        // (Not counted in `rem`: it leaves nothing behind that another round would have to clean up.)
        if (passes & O2T_COAL) { o2t_coalesce_chunk(ops, L, n, c_s, c_e); sy.sync(); }
        {
            const bool more = sy.any(rem != 0u);
            const bool late = sy.any(rem_late != 0u);
            if (round >= 2 && !more && slots_done && ranges_done && xslots_done) break;
            // What dead code removal, if-conversion and narrowing just changed (an index folded into an
            // operand, a copy gone) is input for the value pass: it runs again in the next round.
            // (once, when the frame-slot stage is through: later rounds only tidy up)
            if (late && slots_done && !vals_rerun && (passes2 & O2B_VALS_RERUN)) { vals_again = true; vals_rerun = true; }
        }
    }

    // 7. loop inversion: `top: <h1..hk>; jcc exit; body...; jmp top; exit:` gets the test at the bottom.
    //    The header (at most 3 ops and the JCC) is copied over the JMP and the dead slots before it:
    //    `...; <h1..hk>; j!cc body; exit:`. Headers are never written here (a header holds no JMP, so
    //    none of its NOPs is one of the slots in front of a JMP), which makes the copies race-free.
    if (passes & 32u) {
        uint32_t my_inv = 0u;
        for (uint32_t i = c_s; i < c_e; i++) {
            if (ops[i].op != IR_JMP || (ops[i].flags & 0x31u) != 0u) continue;
            const uint32_t t = (uint32_t)ops[i].imm;
            if (t >= i) continue;
            // header (slots the loop stage and dead code have left may stand in front of it)
            IrOp h[4]; uint32_t hx[4]; int k = 0; uint32_t hj = t; bool ok = false;
            for (; hj < i && hj < t + 48u; hj++) {
                const IrOp q = ops[hj];
                if (q.op == IR_NOP) continue;
                if (q.op == IR_JCC) { ok = (q.r1 <= 15u); break; }
                const uint32_t pr = o2_du(q).prop;
                if (k >= 3 || q.op == IR_CLABEL || (pr & (O2P_STOP | O2P_BRANCH | O2P_BAIL | O2P_CALL))) break;
                hx[k] = hj; h[k++] = q;
            }
            if (!ok) continue;
            // the conditional exit must be the code right after the JMP
            const uint32_t ex = (uint32_t)ops[hj].imm;
            if (ex <= i || ex > n) continue;
            bool gap = true;
            for (uint32_t x = i + 1u; x < ex; x++) if (ops[x].op != IR_NOP) { gap = false; break; }
            if (!gap) continue;
            // k dead slots directly before the JMP; only the first may be a branch target
            if (i < c_s + (uint32_t)k || i - (uint32_t)k <= hj) continue;
            const uint32_t s0 = i - (uint32_t)k;
            bool free_slots = true;
            for (uint32_t x = s0; x < i; x++)
                if (ops[x].op != IR_NOP || (x > s0 && (ops[x].flags & 1u))) { free_slots = false; break; }
            if (!free_slots && (passes2 & O2B_INV_ROOM)) {
                // The dead slots are not always the ones in front of the JMP: a pass that keeps the last
                // op of a group (the value pass with bit 17 folds `mov t, c; add t, k; mov c, t` into an
                // `lea c, [c + k]` in the last of the three slots) leaves them in front of the loop's
                // last ops, and the loop then kept its test at the top (every vector loop did). Close
                // the gap: the ops between the nearest k dead slots and the JMP move down over them,
                // in order. Only plain ops move, none of them or of the slots is a branch target (so
                // no jump lands inside the run and its meaning is the same before and after), and the
                // run lies behind this loop's header and inside this lane's chunk (no other lane reads
                // it as a header: it holds no JCC). The end of a scope (IR_FRAME_KILL) keeps its place among them, and
                // what the copies of the header read belongs to the scopes around the loop.
                uint32_t lo = (hj + 1u > c_s) ? hj + 1u : c_s;
                if (i >= 64u && lo < i - 64u) lo = i - 64u;
                int nf = 0; uint32_t p = i; bool can = true;
                while (p > lo && nf < k) {
                    p--;
                    const IrOp q = ops[p];
                    if (q.flags & 1u) { can = false; break; }
                    if (q.op == IR_NOP) { nf++; continue; }
                    const uint32_t pr = o2_du(q).prop;
                    if (q.op == IR_CLABEL || (pr & (O2P_STOP | O2P_BRANCH | O2P_BAIL | O2P_CALL))) { can = false; break; }
                }
                if (can && nf == k) {
                    uint32_t w = p;
                    for (uint32_t x = p; x < i; x++) if (ops[x].op != IR_NOP) { const IrOp q = ops[x]; if (F != nullptr) F[w] = F[x]; ops[w++] = q; }
                    for (; w < i; w++) ops[w] = IrOp{IR_NOP, 0, 0, 0, 0u, 0ull};
                    free_slots = true;
                }
            }
            if (!free_slots) continue;
            for (int c = 0; c < k; c++) {
                IrOp q = h[c];
                q.flags = (uint8_t)((q.flags & (0x30u | IR_FL_PLAIN)) | (ops[s0 + (uint32_t)c].flags & 1u));
                ops[s0 + (uint32_t)c] = q;
                if (F != nullptr) F[s0 + (uint32_t)c] = F[hx[c]];
            }
            ops[i] = IrOp{IR_JCC, (uint8_t)(ops[hj].r1 ^ 1u), ir_odds_inv(ops[hj].r2), (uint8_t)(ops[i].flags & 1u), 0u, (uint64_t)(hj + 1u)};
            my_inv = 1u;
        }
        if (sy.any(my_inv != 0u)) {
            // the new branches need their target marks (the host assembler path prints labels from them)
            for (uint32_t i = c_s; i < c_e; i++) ops[i].flags &= (uint8_t)~9u;
            sy.sync();
            for (uint32_t i = c_s; i < c_e; i++) {
                if (ops[i].op == IR_JMP || ops[i].op == IR_JCC) {
                    const uint32_t t = (uint32_t)ops[i].imm;
                    if (t < n) o2_mark_target(ops, t, false);
                }
            }
            sy.sync();
        }
    }

    if ((sw2 & O2_SW_FPFOLD) && (passes & 6u) == 6u) o2q_stage(sy, ops, n, L, P, c_s, c_e);

    // Named objects in slots of their own (gpu_ir_globslot.cuh). It sets fm->frame0: its slots lie below every scope, as those of the loop stage do.
    const bool gslots = F != nullptr && S != nullptr && fm != nullptr && (sw2 & O2_SW_GSLOT) && (sw2 & O2_SW_VREG) && (passes & 6u) == 6u && ogs_stage(sy, lane, ops, n, L, P, S, F, fm, passes, c_s, c_e);

    // Memory a loop reads again and again, in a register (gpu_ir_loopmem.cuh): behind loop inversion, which carries the fact words
    // along, because then the body is certain to run once its first op is reached. The copies it leaves go the usual way.
    if (F != nullptr && S != nullptr && (tgt & O2_TGT_LMEM) && (passes & 6u) == 6u) {
        if (o2p_stage(sy, lane, ops, n, L, P, S, F, fm, c_s, c_e, (sw2 & O2_SW_GLOBMEM) != 0u) && o2l_liveness(sy, ops, n, L, P, c_s, c_e)) {
            o2_values_chunk(ops, L, n, c_s, c_e, passes);
            sy.sync();
            if (o2l_liveness(sy, ops, n, L, P, c_s, c_e)) {
                o2_dce_chunk(ops, L, n, c_s, c_e);
                sy.sync();
                if (passes & O2T_COAL) o2t_coalesce_chunk(ops, L, n, c_s, c_e);
            }
        }
        sy.sync();
    }

    if (F != nullptr && S != nullptr && (sw2 & O2_SW_SPLIT) && (passes & 4u)) o2sc_stage(sy, ops, n, L, P, S, F, c_s, c_e);
    if (F != nullptr && S != nullptr && (sw2 & O2_SW_INVLD) && (passes & (1u << 20))) o2i_stage(sy, ops, n, S, F, fm, c_s, c_e);

    // ---- step 3 (docs/facts.md): from here on ops are copied and moved (the loop stage)
    //      without their fact words. What a word says about the place (loop depth, cold) holds for
    //      whatever op lands there; what it says about one access does not, so that part goes. ----
    if (F != nullptr) {
        for (uint32_t i = c_s; i < c_e; i++) F[i] &= ((sw2 & O2_SW_VREG) && (ops[i].op == IR_JMP || ops[i].op == IR_JCC)) ? (IRF_PLACE_MASK | IRF_SWITCH) : IRF_PLACE_MASK;
        sy.sync();
    }

    // (Not frame addresses, if k_vreg comes next: it takes a local for out of reach once its scope has ended, and an
    //  address moved out of a loop outlives the scopes inside. The mark, a segment prefix, keeps the stage off.)
    if ((sw2 & O2_SW_VREG) && fm != nullptr) {
        if (lane == 0u && !gslots) {
            fm->frame0 = 0u;
            for (uint32_t i = 0u; i < 16u && i < n; i++) if (ops[i].op == IR_PROLOGUE_SUB_RSP) fm->frame0 = (uint32_t)ops[i].imm;
        }
        for (uint32_t i = c_s; i < c_e; i++) if (ops[i].op == IR_LEA && ops[i].r2 == RBP) ops[i].flags |= 0x10u;
        sy.sync();
    }
    if ((sw2 & O2_SW_P32CMP) && (passes & (1u << 20)) && S != nullptr) o2j_stage(sy, ops, n, L, P, c_s, c_e);
    // loop stage: loop-invariant code out of loops (leaves the branch-target marks exact)
    if ((passes & (1u << 20)) && S != nullptr) o2_loop_stage(sy, lane, ops, n, L, P, S, fm, passes, c_s, c_e, (sw2 & O2_SW_INVLD) ? 16u : 2u);
    if (sw2 & O2_SW_INVLD) {
        for (uint32_t i = c_s; i < c_e; i++) if (ir_is_mem_op(ops[i].op)) ops[i].flags &= (uint8_t)~IR_FL_INV;
        sy.sync();
    }
    if ((sw2 & O2_SW_VREG) && fm != nullptr) {
        for (uint32_t i = c_s; i < c_e; i++) if (ops[i].op == IR_LEA && ops[i].r2 == RBP) ops[i].flags &= (uint8_t)~0x10u;
        sy.sync();
        if ((sw2 & O2_SW_BCSE) && S != nullptr && (passes & (1u << 22))) o2u_stage(sy, lane, ops, n, L, P, S, F, W, fm, c_s, c_e, ((sw2 & O2_SW_GVN) ? 1u : 0u) | ((sw2 & O2_SW_GVN2) ? 2u : 0u), (sw2 & O2_SW_ABSMEM) != 0u);
        if (lane == 0u) fm->vr = 1u;
        sy.sync();
        return;
    }   // k_vreg goes on from here
    opt2_tail(sy, lane, ops, n, L, P, passes, S, fm, passes2, tgt, c_s, c_e, rounds_used, sw2);
}

__device__ inline void opt2_warp(uint32_t lane, IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ L,
                                 O2Pre* __restrict__ P, uint32_t passes, uint32_t ret_use = 0u,
                                 uint32_t* __restrict__ S = nullptr, IrFuncMeta* fm = nullptr,
                                 uint32_t* __restrict__ W = nullptr, uint32_t passes2 = O2B_DEFAULT, uint32_t tgt = 4u,
                                 uint32_t* __restrict__ F = nullptr, uint64_t sw2 = 0u) {
    O2SyncWarp sy;
    opt2_run(sy, lane, ops, n, L, P, passes, ret_use, S, fm, W, passes2, tgt, F, sw2);
}

// Control words shared by the opt2 kernels (see k_opt2_measure and k_arch_d_opt_regalloc).
#define O2C_MAX_LEN  0u   // longest function of the batch, in IR ops
#define O2C_SUM_LEN  1u   // IR ops of all functions together: the size of the O2Pre buffer
#define O2C_PRE_BUMP 2u   // O2Pre records handed out so far
#define O2C_BIG_CNT  3u   // functions set aside for k_opt2_big (may exceed O2_BIG_CAP)
#define O2C_LIST     4u   // {ir_off, ir_len, pre_off, ret_use, job id} of each function set aside
#define O2C_ENT      5u   // words per list entry

#define O2_BIG_THREADS 1024
#define O2_BIG_MIN 2048u         // never set aside a function shorter than this
#define O2_BIG_CAP 256u          // room in the list; functions beyond it stay in the main kernel
#define O2_BIG_BATCH_DIV 3480u   // set aside only if the longest function has >= (reserved IR ops) / this
// One block per function set aside as too long for one warp, one warp per chunk.
__global__ void k_opt2_big(const uint32_t* __restrict__ d_list, IrOp* __restrict__ d_ir_arena,
                           uint32_t* __restrict__ d_opt2_scratch, O2Pre* __restrict__ d_opt2_pre, uint32_t passes,
                           uint32_t* __restrict__ d_opt2_slot, IrFuncMeta* __restrict__ d_meta,
                           uint32_t* __restrict__ d_opt2_work,     // O2S_WORK words per block
                           uint32_t passes2, uint32_t tgt,
                           uint32_t* __restrict__ d_ir_facts = nullptr, uint64_t opt2_sw = 0u) {   // F: one word per op of the IR arena, or null
    __shared__ uint32_t s_f[9];
    if (threadIdx.x & 31u) return;
    const uint32_t* e = d_list + O2C_ENT * blockIdx.x;
    const uint32_t off = e[0], len = e[1], pre_off = e[2], ret_use = e[3];
    if (threadIdx.x == 0u) { for (int i = 0; i < 9; i++) s_f[i] = 0u; }
    __syncthreads();
    O2SyncBlock sy{s_f, 0u, threadIdx.x == 0u, 0u, 0u};
    opt2_run(sy, threadIdx.x >> 5, d_ir_arena + off, len, d_opt2_scratch + off, d_opt2_pre + pre_off, passes, ret_use,
             d_opt2_slot ? d_opt2_slot + O2S_W * (size_t)pre_off : nullptr, d_meta + e[4],
             d_opt2_work ? d_opt2_work + O2S_WORK * (size_t)blockIdx.x : nullptr, passes2, tgt,
             d_ir_facts ? d_ir_facts + off : nullptr, opt2_sw);
}
