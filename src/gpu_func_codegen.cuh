#pragma once
#include "common.cuh"
#include "gpu_x86_enc.cuh"
#include "gpu_types.cuh"
#include "gpu_decl_pass.cuh"

// ============================================================
// Arch C: Massively Parallel Function-Per-Thread C99 Compiler
// (Direct Single-Pass C99 Parser -> x86-64 SysV AMD64 Machine Code)
// ============================================================
// All per-function mutable tables live in a VRAM FuncScratch workspace
// (zero large stack arrays -> tiny CUDA stack, handles giant functions like sqlite3VdbeExec!).

static constexpr uint32_t FC_MAX_LOCALS   = 2048;
static constexpr uint32_t FC_MAX_SCOPES   = 64;
static constexpr uint32_t FC_ASM_TPL_CAP  = 16384;   // longer inline-asm statements are refused (TUD_ASM_LONG)
static constexpr uint32_t FC_ASM_INST_CAP = 32768;
static constexpr uint32_t FC_MAX_BREAKS   = 1024;
static constexpr uint32_t FC_MAX_CONTS    = 512;
static constexpr uint32_t FC_MAX_CASES    = 1024;
static constexpr uint32_t FC_MAX_SWITCHES = 32;
static constexpr uint32_t FC_MAX_LOOPS    = 64;
static constexpr uint32_t FC_MAX_LABELS   = 512;
static constexpr uint32_t FC_MAX_GOTOS    = 1024;
static constexpr uint32_t FC_MAX_CGTAB    = 512;    // entries of a table that `goto *tab[i]` reads
static constexpr uint32_t FC_MAX_ALABELS  = 384;    // labels of one function whose address is taken (&&label)
static constexpr uint32_t FC_MAX_RETS     = 512;

struct SwitchCaseRec {
    int64_t  val;
    uint32_t target_pos;  // code offset of case body
    uint64_t span;        // `case lo ... hi` in one record: hi - lo (0: one value)
    uint32_t w;           // -fprofile-use: its weight (prof_weight; 0: not known)
};

struct SwitchFrame {
    uint32_t dispatch_jmp; // jmp from switch(expr) to dispatch table at end
    uint32_t case_start;
    uint32_t case_count;
    int32_t  default_pos;  // -1 if none
    uint32_t break_start;
    uint32_t expr_tid;
    int32_t  expr_slot;    // rbp offset holding switch value
    uint32_t default_w;    // -fprofile-use: weight of `default`
};

struct LoopFrame {
    uint32_t break_start;
    uint32_t cont_start;
    bool     is_switch;    // if true, break targets switch, continue searches outer loop!
    uint32_t local_base;   // num_locals at loop/switch body entry (for __attribute__((cleanup)))
    uint32_t pre = 0u, top = 0u;   // the two dead ops described at VlaLoop (0: none)
    uint32_t vla = 0u;     // index + 1 in vla_loops when the body declares an array of variable length
};
// Such an array is gone at the end of its block, that is, before the next pass of the loop: two dead ops, in front of the loop
// and at its top, become `slot = rsp` and `rsp = slot` once such an array is met (vla_in_loop, vla_patch); behind it stands another.
struct VlaLoop { uint32_t pre, top, out; };
static constexpr uint32_t FC_MAX_VLA_LOOPS = 64;

struct LabelRec {
    uint64_t hash;
    uint32_t off;
    uint32_t len;
    uint32_t code_pos;
    uint32_t inline_id;
    // where the label stands (see label_back_unsafe)
    uint16_t sdepth;   // scope_depth
    uint16_t nloc;     // num_locals
    uint16_t anc;      // locals of the enclosing scopes when the label's block was entered
};

struct GotoPatch {
    uint64_t hash;
    uint32_t off;
    uint32_t len;
    uint32_t jmp_disp_at;
    uint32_t inline_id;
};

struct FuncProf {
    uint64_t clk_const;
    uint64_t clk_inval;
    uint64_t clk_inline;
    uint64_t clk_asm;
    uint64_t clk_assign_rw;
    uint64_t clk_decl;
    uint64_t clk_sym;
    uint64_t clk_type_probe;
    uint32_t cnt_const;
    uint32_t cnt_inval;
    uint32_t toks_inval;
    uint32_t cnt_inl1;
    uint32_t cnt_inl4;
    uint32_t toks_inl;
    uint32_t inl5[8];       // class 5 call sites: [0] inlined, [1] tokens inlined, then rejected by
                            // [2] arity, [3] IR room, [4] budget, [5] nesting depth, [6] callee already being inlined,
                            // [7] body over the cold-code limit at a call site outside any loop
    uint32_t cnt_asm;
    uint32_t cnt_assign_rw;
    uint32_t cnt_decl;
    uint32_t cnt_sym;
    uint32_t cnt_type_probe;
    uint32_t in_const_depth;
};

struct ConstMemoEntry {
    uint32_t s;
    uint32_t e;
    uint32_t epoch;
    uint8_t  status;       // 0=empty, 1=pure_true, 2=pure_false, 3=bool_true_nose, 4=bool_true_se, 5=bool_false
    uint8_t  is_bool_expr; // 1 if top-level || / && / ! -> guaranteed C99 type int (TID_I32)
    uint16_t pad;
    int64_t  val;
};

struct FieldCacheEntry {
    uint32_t agg_tid;
    uint32_t name_len;
    uint32_t extra_off;
    uint32_t pad;
    uint64_t name_hash;
    FieldRec field;
};

struct SymCacheEntry {
    uint64_t name_hash;
    uint32_t name_len;
    int32_t  sid;
    uint32_t epoch;
    uint32_t pad;
};

// One evaluated argument of a call (gen_call)
struct CallArg {
    uint32_t tid;
    int32_t  rbp_off;
    uint8_t  cls_lo, cls_hi, n_eb; // for structs <= 16B
    bool     is_agg_mem;
    bool     on_stack;
    bool     half;      // only the lower 32 bits mean anything: a prototype says `int` or shorter
};
#include "gpu_cg_tailloop.cuh"
#define CALL_ARGS_MAX 1024u   // arguments of all calls that are open at one point (calls inside arguments)

struct FuncScratch {
    // Hot per-function prefix (~6 KB contiguous -> L1D/L2 resident for 99% of functions!)
    int16_t           local_hash[256];
    uint32_t          scope_base[FC_MAX_SCOPES];
    uint32_t          ltypedef_base[FC_MAX_SCOPES];
    int32_t           scope_frame_base[FC_MAX_SCOPES];
    uint32_t          scope_label_base[FC_MAX_SCOPES];
    uint8_t           scope_mark[FC_MAX_SCOPES];   // the scope has IR_FRAME_KILL markers; 2: only one at its end (a block in a function that is taken in)
    uint32_t          scope_pos[FC_MAX_SCOPES];    // its first op
    int32_t           scope_top[FC_MAX_SCOPES];    // frame_top of the scope around it
    uint16_t          const_local_list[64];
    uint32_t          if_jmp_sp;
    uint32_t          memo_epoch;
    uint32_t          cache_epoch;
    FieldCacheEntry   field_cache[64];
    SymCacheEntry     sym_cache[64];
    LocalVar          locals[FC_MAX_LOCALS];
    // Cold / large-function-only arrays
    LocalTypedefEntry ltypedefs[128];
    VlaLoop           vla_loops[FC_MAX_VLA_LOOPS]; uint32_t num_vla_loops;
    uint32_t          fn_mark; bool seen_vla, seen_alloca;   // for a goto back out of the scope of such an array (vla_goto_back)
    uint32_t          break_patches[FC_MAX_BREAKS];
    uint32_t          cont_patches[FC_MAX_CONTS];
    SwitchCaseRec     cases[FC_MAX_CASES];
    SwitchFrame       switches[FC_MAX_SWITCHES];
    LoopFrame         loops[FC_MAX_LOOPS];
    LabelRec          labels[FC_MAX_LABELS];
    GotoPatch         gotos[FC_MAX_GOTOS];
    uint32_t          ret_patches[FC_MAX_RETS];
    uint32_t          if_end_jmps[512];
    ConstMemoEntry    const_memo[256];
    FnALabel          alabels[FC_MAX_ALABELS];
    uint16_t          cg_map[FC_MAX_CGTAB];   // the table of `goto *tab[i]`: for every i the label's number (see cg_table)
    struct LocalLabel { uint64_t hash; uint32_t len, id, owner, depth; } llab[32];   // `__label__ x;`: x in this block is a label of its own
    uint32_t          num_llab; bool llab_addr;
    char              asm_tpl[FC_ASM_TPL_CAP];    // one inline-asm template, decoded
    char              asm_inst[FC_ASM_INST_CAP];  // the same with its operands substituted
    DeclScratch       dscr;
    FuncProf          prof_buf;
    CallArg           call_args[CALL_ARGS_MAX];   // last: rarely more than a few entries are touched
};

// Expression result metadata
struct ExprVal {
    uint32_t type_id;
    bool     is_lval;
    uint8_t  bit_off;
    uint8_t  bit_width;
    uint8_t  addr_space; // 0=normal, 1=__seg_gs, 2=__seg_fs
    uint32_t af;         // F: access path of an lvalue (FXA_*, see fx_acc); 0 = unknown
};
// F: ExprVal::af. FXA_TYPED: a C lvalue whose type is the ExprVal's type, reached by a path the code
// generator followed (a variable, `*p`, `p[i]`, `.m`, `->m`). FXA_UNION: a union member (or a member
// found through an anonymous member) lies on that path. The bits of FXA_LABEL are those of the fact
// word: the member of the innermost struct on the path that is not below a union.
#define FXA_TYPED 1u
#define FXA_UNION 2u
#define FXA_LABEL (IRF_SID_EXACT | IRF_SID_MASK | (IRF_OFF_MAX << IRF_OFF_SHIFT))
// TuEnv::fx
#define FXE_RECORD 1u    // the IR recorder writes the facts array
#define FXE_TBAA   2u    // type-based facts allowed (off under -fno-strict-aliasing and -mcmodel=kernel)

#ifdef GPUCC_ARCH_D_ONLY
static constexpr uint32_t PAR_MAX_FUNCS           = 256;
static constexpr uint32_t PAR_MAX_CHUNKS_PER_FUNC = 32;
static constexpr uint32_t PAR_MIN_FUNC_TOKS       = 1000;
static constexpr uint32_t PAR_MIN_REGION_TOKS     = 650;
static constexpr uint32_t PAR_TARGET_CHUNK_TOKS   = 600;
static constexpr uint32_t DEF_STATIC_CAP          = 256;

struct DeferredLocalStaticInit {
    uint32_t tu_id;
    uint32_t doff;
    uint32_t decl_tid;
    uint32_t brace_pos;
    uint32_t rb_pos;
    uint32_t arr_len;
    uint8_t  in_pch;
    uint8_t  ssec;
    uint16_t pad;
};

enum ParSplitMode : uint8_t {
    PAR_NONE    = 0,
    PAR_SWITCH  = 1,
    PAR_IFCHAIN = 2,
    PAR_SEQ     = 3,
};

struct ParChunkResult {
    uint32_t par_fid;
    uint32_t chunk_idx;
    uint32_t tok_start;
    uint32_t tok_end;
    uint32_t ir_off;
    uint32_t ir_len;
    int32_t  frame_used;
    int32_t  default_pos;
    uint32_t default_w;    // (SwitchFrame)
    uint32_t num_cases;
    uint32_t num_breaks;
    uint32_t num_exits;
    uint32_t num_conts;
    uint32_t num_rets;
    uint32_t num_labels;
    uint32_t num_gotos;
    uint32_t abort_flag;
    int32_t  err_code;
    uint32_t ended_dead;

    SwitchCaseRec cases[256];
    uint32_t      break_patches[256];
    uint32_t      exit_patches[128];
    uint32_t      cont_patches[128];
    uint32_t      ret_patches[128];
    LabelRec      labels[128];
    GotoPatch     gotos[256];
};

struct ParFuncDesc {
    uint32_t jid;
    uint8_t  mode;
    uint8_t  has_outer_loop;
    uint8_t  has_const_local;
    uint8_t  pad0;
    uint32_t split_lbrace;
    uint32_t split_rbrace;
    uint32_t seq_start_tok;
    uint32_t seq_end_tok;
    uint32_t num_chunks;
    uint32_t chunk_base;
    uint32_t chunk_start[PAR_MAX_CHUNKS_PER_FUNC];
    uint32_t chunk_end[PAR_MAX_CHUNKS_PER_FUNC];

    // Filled by Skeleton Pass:
    uint32_t skel_ok;
    uint32_t skel_ir_off;
    uint32_t skel_ir_len;
    uint32_t hole_ir_pos;
    uint32_t suffix_skel_pos;
    uint32_t frame_imm_at;
    uint32_t sw_j_disp;
    int32_t  sw_expr_slot;
    uint32_t sw_expr_tid;
    int32_t  skel_frame_used;
    uint32_t skel_epi_pos;
    uint32_t skel_cont_pos;
    uint32_t skel_brk_pos;
    uint32_t skel_num_labels;
    uint32_t skel_num_gotos;
    uint32_t ret_tid;
    int32_t  sret_rbp_off;
    int32_t  rsa_rbp_off;
    uint32_t va_gp_start;
    uint32_t va_fp_start;
    int32_t  va_overflow_off;
    uint32_t snap_num_locals;
    uint32_t snap_num_ltypedefs;
    uint32_t snap_local_tags;     // DeclScratchHdr::func_local_tags of the skeleton
    uint32_t fn_tok_start, fn_tok_end;   // tokens of the whole function body
    uint32_t snap_scope_depth;
    uint32_t snap_num_const_locals;
    int32_t  snap_branch_depth;
    int32_t  snap_fx_depth;   // F: loops around the part compiled elsewhere
    uint32_t snap_fx_plain;   // F: nothing volatile named up to there

    LocalVar          snap_locals[FC_MAX_LOCALS];
    int16_t           snap_local_hash[256];
    LocalTypedefEntry snap_ltypedefs[128];
    uint32_t          snap_scope_base[FC_MAX_SCOPES];
    uint32_t          snap_ltypedef_base[FC_MAX_SCOPES];
    uint16_t          snap_const_local_list[64];
    LabelRec          skel_labels[FC_MAX_LABELS];
    GotoPatch         skel_gotos[FC_MAX_GOTOS];
};
#endif

__host__ __device__ constexpr uint64_t fc_cexpr_hash(const char* s) {
    uint64_t h = 14695981039346656037ULL;
    while (*s) { h ^= (unsigned char)*s++; h *= 1099511628211ULL; }
    return h;
}

template <typename AsmT = X64Asm, bool ENABLE_INLINE_ASM = false, bool KERNEL_MODEL = true>
struct FuncCompilerT {
    TokCursor    cur;
    const TokenStreamSoA* wave_ts;
    const TokenStreamSoA* pch_ts;
    TuEnv*       env;
    AsmT         a;
    FuncScratch* sc;
    uint32_t call_arg_sp = 0u;   // entries of sc->call_args in use (gen_call)
    int16_t*         local_hash_ptr;
    SymCacheEntry*   sym_cache_ptr;
    FieldCacheEntry* field_cache_ptr;
    uint32_t         sym_cache_mask;
    uint32_t         field_cache_mask;
    uint32_t         func_sym_id;
    uint32_t     func_type_id;
    uint32_t     ret_tid;
    uint32_t     vec_end = UINT32_MAX;   // see mm_result
    uint32_t     vec_const = UINT32_MAX; // the last op gives the address of a vector constant in .rodata (mm_ld_rax)
    int32_t      vec_up = 0;             // gen_mm_set
    uint32_t     f80_end = UINT32_MAX;   // see f80_result
    int32_t      sret_rbp_off;   // non-zero if returning >16B struct via hidden RDI ptr
    int32_t      rsa_rbp_off;    // non-zero if variadic (176-byte Reg Save Area at [rbp + rsa_rbp_off])
    uint32_t     va_gp_start;
    uint32_t     va_fp_start;
    int32_t      va_overflow_off;

    int32_t      frame_used;     // positive bytes allocated below rbp
    int32_t      max_frame_used; // peak frame_used across scope/call slot reuse
    int32_t      frame_top;      // ... since the innermost scope began
    uint32_t     num_locals;
    uint32_t     num_ltypedefs;
    uint32_t     scope_depth;
    uint32_t     num_breaks;
    uint32_t     num_conts;
    uint32_t     num_cases;
    uint32_t     switch_depth;
    uint32_t     loop_depth;
    uint32_t     fn_loops = 0;           // loop_depth where the body being compiled, an inlined one maybe, begins
    uint32_t     ret_end = UINT32_MAX;   // where the code of the last `return` ends
    uint32_t     num_labels;
    uint32_t     num_gotos;
    uint32_t     num_alabels;      // computed goto: see scan_addr_labels / gen_computed_goto
    uint32_t     cg_entries;       // table entries emitted so far for `goto *` statements
    uint64_t     cgt_h; uint32_t cgt_l, cgt_n, cgt_tok;     // the table in sc->cg_map: its name, entries (0: no such table), token of its declaration
    uint32_t     cg_shared_tab, cgt_shared_tok, cgt_shared_nm, cgt_shared_n;   // like cg_shared_head, for jumps with the index of that table in RAX
    uint32_t     cg_shared_head;   // newest `goto *` that jumps to the function's one shared dispatcher (they are
                                   // chained through their target fields until it exists), UINT32_MAX: none
    uint32_t     fn_tok_start, fn_tok_end;   // tokens of the whole function body (also in a part compiled on its own)
    const TokenStreamSoA* fn_ts;             // ... and where they are
    bool         amp_ready;                  // amp_names is filled in (vec_may_be_named)
    uint64_t     amp_names[2];               // names behind a `&` in them, by 7 bits of their hash
    uint32_t     realign_at, realign_al, realign_sub;   // a frame with more alignment (realign_frame): the free ops (0: none), the alignment (0: no), the op that makes the frame
    uint32_t     num_rets;
    uint32_t     static_seq;
    uint32_t     asm_seq;
    uint32_t     inline_depth;
    uint32_t     vis_local_base; // first local / local typedef visible to name lookup: the caller's are hidden
    uint32_t     vis_ltd_base;   //   while an inlined body is generated (its names mean its own locals or globals)
    bool         inl5_chunk;     // generating one chunk of a split function
    uint32_t     inl5_cap;       // most callee body tokens this function may absorb
    uint32_t     inl5_toks;      // callee body tokens this function has absorbed (class 5 budget)
    struct TailLoop { uint32_t top, sym, n, loops, se, end; const int32_t* slot; const uint32_t* tid; };
    TailLoop     tl;             // the body being compiled can be jumped back to (gpu_cg_tailloop.cuh); top UINT32_MAX: it cannot
    int32_t      inl_active[INL5_MAX_DEPTH]; // callee symbols of the inlined bodies being generated
    uint32_t     se_depth;           // nesting of statement expressions
    bool         par_hole_emitted;   // skeleton pass: a part compiled elsewhere lies behind us
    uint32_t     inline_seq;     // monotonic unique ID per inlined helper call (disambiguates C labels in asm goto!)
    uint32_t     cur_inline_id;  // 0 = top-level function, >0 = active inlined helper instance
    uint32_t     body_tok, body_end;   // tokens of the body of the function or inlined helper being compiled (cur.end may be that of a part)
    uint32_t     fn_local_base;  // local base of current function / inlined helper (for return cleanups)
    int32_t      branch_depth;
    bool         stmt_terminated;
    int32_t      fx_depth;       // F: loops around the code being generated (inlined bodies and split chunks included)
    uint8_t      p32_safe;       // p32_rhs, for the next store of a 32-bit pointer: 0 = test and encode RAX, 1 = RAX fits as it is, 2 = RAX is the stored form
    uint32_t     fx_noret_at;    // F: IR position behind the last call to a function that does not return (0 = none)
    // F: `volatile`. The type system does not carry the qualifier, so the code generator goes by names
    // and places (k_fx_vol in arch_d.cu): fx_vol is the set of identifiers declared volatile (a Bloom
    // filter, FXV_*), fx_vmap[0 / 1] say which blocks of the wave's / the PCH's token stream
    // hold something volatile that no name gives away (one bit per 8 tokens).
    // fx_plain_fn: the body being compiled (the function's, or an inlined one) is from unmarked blocks.
    // fx_plain: and nothing volatile has been named in the statement being compiled. Only then does a
    // load or store get an access class. A statement starts with fx_plain = fx_plain_fn.
    const uint32_t* fx_vol;      // nullptr: no identifier is volatile
    const uint32_t* fx_vmap[2];  // nullptr: nothing marked
    bool            fx_vmap_ok;  // the scan ran (else nothing counts as plain)
    bool            fx_plain_fn;
    mutable bool    fx_plain;
    bool         has_any_const_local; // O(1) guard for invalidate_mutated_locals!
    bool         addr_of_ctx = false;       // inside the operand of unary `&`
    bool         kernel_rip_access = true;  // -mcmodel=kernel: loads/stores of globals are RIP-relative
    bool         has_any_cleanup;     // O(1) guard for has_cleanup_in!
    uint32_t     num_const_locals;    // tracked known_kind==1 locals in sc->const_local_list
    uint64_t     const_local_bloom;   // 64-bit bloom filter of known_kind==1 local name_hashes!
    uint32_t     tu_id;
    uint32_t     const_local_gen;     // bumped when a new known_kind==1 local is added
    uint32_t     last_inval_gen;      // const_local_gen at last scan
    uint32_t     last_inval_end;      // exclusive token end already scanned for last_inval_gen
    uint32_t     const_memo_epoch;    // bumped whenever cur.ts or any known_kind==1 local changes
    uint32_t     cache_epoch;         // epoch for field_cache & sym_cache (zero per-func clears!)
    int32_t      err_code;
    FuncProf*    prof;
#ifdef GPUCC_ARCH_D_ONLY
    ParFuncDesc*             par_desc;
    ParChunkResult*          par_chunk_res;
    DeferredLocalStaticInit* d_def_static;
    uint32_t*                d_def_static_cnt;
    uint32_t                 par_root_scope_depth;
    bool                     par_in_chunk;
    bool                     par_chunk_abort;
    bool                     par_ifchain_top;
    bool                     par_ifchain_has_more;
#endif

    // ---- -fprofile / -fprofile-use (docs/profile.md, gpu_prof.cuh) -------------------------------
    // All zero after `fc = {}`; the kernel sets pgo_tok0.
    uint32_t     pgo_tok0;       // token of this function's opening brace
    uint32_t     pgo_c_fn;       // line cache: function symbol + 1 (0 = empty),
    uint32_t     pgo_c_off;      //   the source offset the count has reached,
    uint32_t     pgo_c_line;     //   the lines with code on them between the function's brace and that offset,
    uint32_t     pgo_c_lstart;   //   the offset at which the current line starts,
    uint32_t     pgo_c_code;     //   and whether there is code on it before pgo_c_off
    uint8_t      pgo_heat;       // -fprofile-use: heat of this function (ProfHeat; 0 = not in the profile)

    // The function whose source text is being generated (the callee inside an inlined body) and the
    // token of its opening brace. UINT32_MAX: not known (inlined deeper than is recorded).
    __device__ inline uint32_t pgo_fn(uint32_t& tok0) const {
        if (inline_depth == 0u) { tok0 = pgo_tok0; return func_sym_id; }
        if (inline_depth > INL5_MAX_DEPTH) return UINT32_MAX;
        const int32_t s = inl_active[inline_depth - 1u];
        if (s < 0 || (uint32_t)s >= env->num_syms) return UINT32_MAX;
        tok0 = env->syms[s].body_start & 0x7FFFFFFFu;
        return (uint32_t)s;
    }
    // Line of token `pos`: the number of lines with code on them from the line of the brace of its
    // function (line 0) down to its own, in the preprocessed text. Empty lines do not count: the
    // preprocessor adds some of its own. `seq`: how many keywords of the same kind (`if`, or `for` /
    // `while` / `do`) stand before the token on its line.
    __device__ __noinline__ uint32_t pgo_line(uint32_t fs, uint32_t tok0, uint32_t pos, uint32_t kind, uint32_t& seq) {
        const uint32_t o_fn = __ldg(cur.offs + tok0), o_tk = __ldg(cur.offs + pos);
        uint32_t off = o_fn, line = 0u, lstart = o_fn, code = 0u;
        if (pgo_c_fn == fs + 1u && pgo_c_off <= o_tk && pgo_c_off >= o_fn) { off = pgo_c_off; line = pgo_c_line; lstart = pgo_c_lstart; code = pgo_c_code; }
        const char* s = cur.src;
        for (; off < o_tk; off++) {
            const char c = s[off];
            if (c == '\n') { line += code; code = 0u; lstart = off + 1u; }
            else if (c != ' ' && c != '\t' && c != '\r' && c != '\f' && c != '\v' && c != '\0') code = 1u;
        }
        pgo_c_fn = fs + 1u; pgo_c_off = off; pgo_c_line = line; pgo_c_lstart = lstart; pgo_c_code = code;
        seq = 0u;
        for (uint32_t t = pos, k = 0u; t > tok0 && k < 1024u; k++) {
            t--;
            if (__ldg(cur.offs + t) < lstart) break;
            const uint8_t tk = __ldg(cur.kinds + t);
            if ((kind == PROF_K_IF) ? (tk == TK_IF) : (tk == TK_FOR || tk == TK_WHILE || tk == TK_DO)) seq++;
        }
        if (seq > 255u) seq = 255u;
        return line;
    }
    // -fprofile-use: the profile's entry for the site at token `pos`, or for function `fs` (kind PROF_K_FN).
    __device__ __noinline__ const ProfEnt* pgo_lookup(uint32_t kind, uint32_t pos) {
        uint32_t tok0 = 0u; const uint32_t fs = pgo_fn(tok0);
        if (fs == UINT32_MAX || fs >= env->max_syms || !env->prof.sums[fs]) return nullptr;
        uint32_t seq = 0u, line = 0u;
        if (kind != PROF_K_FN) line = pgo_line(fs, tok0, pos, kind, seq);
        return prof_find(env->prof, prof_site_key(env->syms[fs].name_hash, kind, line, seq));
    }
    __device__ inline const ProfEnt* pgo_lookup_fn(uint32_t fs) const {
        return prof_fn_ent(*env, fs);
    }
    // -fprofile: a new counter record for the site at token `pos`. Returns the .data offset of its first
    // counter (the second one is 8 bytes on), or UINT32_MAX when there is no room.
    __device__ __noinline__ uint32_t pgo_site(uint32_t kind, uint32_t pos, uint32_t tag = 0u, uint32_t inv = 0u) {
        uint32_t tok0 = 0u; const uint32_t fs = pgo_fn(tok0);
        if (fs == UINT32_MAX || fs >= env->max_syms || !env->data) return UINT32_MAX;
        uint32_t seq = tag, line = pos - tok0;
        if (kind == PROF_K_FN) line = 0u;
        else if (kind != PROF_K_BR) line = pgo_line(fs, tok0, pos, kind, seq);
        uint32_t off = tu_alloc_data(*env, (uint32_t)sizeof(ProfSiteRec), 8u);
        if (off == 0u) off = tu_alloc_data(*env, (uint32_t)sizeof(ProfSiteRec), 8u);   // 0 also means "full"
        if (off == 0u || off + (uint32_t)sizeof(ProfSiteRec) > env->data_cap) return UINT32_MAX;
        ProfSiteRec* r = (ProfSiteRec*)(env->data + off);
        const uint64_t fk = prof_fn_key(env->syms[fs].name_hash, env->prof.salt, env->prof.sums[fs]);
        r->magic = PROF_MAGIC_SITE; r->magic2 = PROF_MAGIC_2 ^ fk; r->fn_key = fk;
        r->line = line; r->kind = (uint8_t)kind; r->seq = (uint8_t)seq; r->inv = (uint16_t)inv;
        r->c0 = 0ULL; r->c1 = 0ULL;
        return off + 32u;
    }
    // -fprofile, start of a function compiled on its own: its name record and its entry counter.
    __device__ __noinline__ void pgo_fn_top() {
        const SymRec& s = env->syms[func_sym_id];
        uint32_t fl = 0u; while (fl < 39u && env->prof.file[fl]) fl++;
        const uint32_t nl = (s.name_len < 200u) ? s.name_len : 200u;
        const uint32_t bytes = (uint32_t)sizeof(ProfFnRec) + fl + nl;
        uint32_t off = tu_alloc_data(*env, bytes, 8u);
        if (off == 0u) off = tu_alloc_data(*env, bytes, 8u);
        if (off != 0u && off + bytes <= env->data_cap) {
            ProfFnRec* r = (ProfFnRec*)(env->data + off);
            const uint64_t fk = prof_fn_key(s.name_hash, env->prof.salt, env->prof.sums[func_sym_id]); r->sum = env->prof.sums[func_sym_id]; r->dir = env->prof.dir_key;
            char* d = (char*)(r + 1);
            const char* nm = tu_str_ptr(*env, cur.ts->d_src, s.name_off);
            for (uint32_t i = 0; i < fl; i++) d[i] = env->prof.file[i];
            for (uint32_t i = 0; i < nl; i++) d[fl + i] = nm[i];
            r->fn_key = fk; r->file_len = fl; r->name_len = nl;
            r->magic2 = PROF_MAGIC_2 ^ fk; r->magic = PROF_MAGIC_FN;
        }
        if (env->prof.dir_len && atomicExch(env->prof.dir_done, 1u) == 0u) {
            const uint32_t db = (uint32_t)sizeof(ProfDirRec) + env->prof.dir_len;
            off = tu_alloc_data(*env, db, 8u);
            if (off == 0u) off = tu_alloc_data(*env, db, 8u);
            if (off != 0u && off + db <= env->data_cap) {
                ProfDirRec* r = (ProfDirRec*)(env->data + off);
                for (uint32_t i = 0; i < env->prof.dir_len; i++) ((char*)(r + 1))[i] = env->prof.dir[i];
                r->key = env->prof.dir_key; r->len = env->prof.dir_len; r->magic2 = PROF_MAGIC_2 ^ r->key; r->magic = PROF_MAGIC_DIR;
            }
        }
        pgo_count(pgo_site(PROF_K_FN, cur.pos));
    }
    __device__ __forceinline__ void pgo_count(uint32_t ctr) { if (ctr != UINT32_MAX) a.prof_inc(ctr); }
    // -fprofile-use, at the start of a function or chunk: its heat, and the larger inlining budget of a
    // hot or warm function (PROF_USE_INLINE).
    __device__ inline void pgo_fn_setup() {
        pgo_heat = 0;
        if (!(env->prof.mode & 2u)) return;
        const ProfEnt* pe = prof_fn_ent(*env, func_sym_id);
        if (!pe) return;
        pgo_heat = pe->heat;
        const uint32_t b = prof_fn_budget(*env, func_sym_id, (cur.end > cur.pos) ? (cur.end - cur.pos) : 0u);
        if (b > inl5_cap) inl5_cap = b;
    }
    // -fprofile-use, PROF_USE_ALIGN: the alignment code (1 / 2 / 3 = 16 / 32 / 64 bytes) for the head of the
    // loop whose keyword is token `pos`: non-zero when the profile ranks the loop hot and it averages
    // enough iterations per entry to pay for the padding. 0 without a profile.
    __device__ inline uint8_t pgo_loop_align(uint32_t pos) {
        if (!(env->prof.mode & 2u) || !(env->prof.use & PROF_USE_ALIGN) || env->prof.loop_align == 0) return 0;
        const ProfEnt* pe = pgo_lookup(PROF_K_LOOP, pos);
        if (!pe || pe->heat < PROF_HEAT_HOT || pe->val < (uint32_t)env->prof.align_min_trip * 16u) return 0;
        return (uint8_t)(env->prof.loop_align == 64 ? 3 : (env->prof.loop_align == 32 ? 2 : 1));
    }
    // -fprofile-use, PROF_USE_BRANCH: true when the `if` at token `pos` ran often enough to matter and its
    // condition came out the same way in at least bias_keep percent of the runs. Such a branch is
    // predicted well, and a conditional move in its place would only add a dependency.
    __device__ inline bool pgo_if_biased(uint32_t pos) {
        if (!(env->prof.mode & 2u) || !(env->prof.use & PROF_USE_BRANCH)) return false;
        const ProfEnt* pe = pgo_lookup(PROF_K_IF, pos);
        if (!pe || pe->heat < PROF_HEAT_WARM) return false;
        const uint32_t k = (uint32_t)env->prof.bias_keep * 10u;
        return pe->bias >= k || pe->bias <= 1000u - k;
    }
    // -fprofile-use, inlining by heat at a call site of a class 5 callee. 0: no opinion (no profile, or
    // the pair is unknown), 1: refuse (the caller is cold, or the body only qualified because it is hot
    // and this caller is not), 2: hot caller and hot callee: the "outside a loop" limit does not apply.
    __device__ inline uint32_t pgo_inline_rule(int32_t callee, uint32_t callee_toks) const {
        if (!(env->prof.mode & 2u) || !(env->prof.use & PROF_USE_INLINE)) return 0u;
        const bool caller_hot = pgo_heat >= PROF_HEAT_WARM;
        if (env->prof.inl_cold_toks && pgo_heat != 0 && !caller_hot && callee_toks > env->prof.inl_cold_toks) return 1u;
        const ProfEnt* ce = prof_fn_ent(*env, (uint32_t)callee);
        const bool callee_hot = prof_inline_hot(env->prof, ce);
        if (callee_toks > inl5_max_toks(env->compile_flags) && !(caller_hot && callee_hot)) return 1u;
        return (caller_hot && callee_hot) ? 2u : 0u;
    }
    // -fprofile at a loop / `if` keyword (token `pos`): count the statement as reached, and return the
    // counter to pass to pgo_count() where the body / the true arm begins. UINT32_MAX without -fprofile.
    __device__ __forceinline__ uint32_t pgo_reach(uint32_t kind, uint32_t pos) {
        if (!(env->prof.mode & 1u)) return UINT32_MAX;
        const uint32_t c = pgo_site(kind, pos);
        if (c == UINT32_MAX) return UINT32_MAX;
        a.prof_inc(c);
        return c + 8u;
    }

    __device__ __forceinline__ bool is_kernel_model() const {
        if constexpr (!KERNEL_MODEL) return false;
        return (env->compile_flags & CF_KERNEL_MODEL) != 0;
    }

    __device__ __forceinline__ uint32_t memo_idx(uint32_t s, uint32_t e) const {
        return ((s * 2654435761u) ^ (e * 40503u)) & 255u;
    }
    __device__ __forceinline__ void bump_const_memo() {
        const_memo_epoch++;
    }
    // Is the code being generated inside a loop of this function (or of a body inlined into it)? A chunk of a
    // function split for parallel parsing counts as inside one: those are the arms of interpreter-style loops.
    __device__ __noinline__ bool ret_leaves_loop(uint32_t j_else) const {      // `if (c) return x;` in a loop of this body happens once: behind the function
        if (!cf_cold_layout(env->compile_flags) || (env->tgt.fe_off & FE_NO_RET_LAYOUT) || !goto_final() || a.pos - j_else > 64u) return false;
        for (uint32_t i = fn_loops; i < loop_depth && i < FC_MAX_LOOPS; i++) if (!sc->loops[i].is_switch) return true;
        return false;
    }
    __device__ inline bool inl5_in_loop() const {
        if (inl5_chunk) return true;
        for (uint32_t i = 0; i < loop_depth && i < FC_MAX_LOOPS; i++) if (!sc->loops[i].is_switch) return true;
        return false;
    }
    // The value a scalar local of type `tid` holds after `v` is stored to it (truncated / extended to the type).
    // False for types whose locals are not tracked as known constants (floating point, aggregates, 128-bit).
    __device__ inline bool known_fit(uint32_t tid, int64_t& v) const {
        if (tid >= env->max_types) return false;
        const TypeRec& t = env->types[tid];
        if (t.kind == TY_PTR) return true;
        if (t.kind == TY_BOOL) { v = (v != 0) ? 1 : 0; return true; }
        if (!ty_is_int(t)) return false;
        const bool u = (t.is_unsigned != 0);
        switch (t.size) {
            case 1: v = u ? (int64_t)(uint8_t)v  : (int64_t)(int8_t)v;  return true;
            case 2: v = u ? (int64_t)(uint16_t)v : (int64_t)(int16_t)v; return true;
            case 4: v = u ? (int64_t)(uint32_t)v : (int64_t)(int32_t)v; return true;
            case 8: return true;
            default: return false;
        }
    }
    __device__ __forceinline__ void register_const_local(uint32_t idx) {
        has_any_const_local = true;
        const_local_gen++;
        const_memo_epoch++;
        const_local_bloom |= (1ULL << (sc->locals[idx].name_hash & 63u));
        if (num_const_locals < 64u) sc->const_local_list[num_const_locals++] = (uint16_t)idx;
        else num_const_locals = 65u; // overflow sentinel -> scan locals[]
    }

    // ---- Locals with one value (hosted code) ----
    // `const unsigned mask = entries - 1;` with an initialiser whose value is known, and a parameter of a function put in line that gets a number
    // and is never changed in the body, are numbers wherever they are read, in loops too, like a local enumerator (kind 3; the slot is written all
    // the same, for an address that is taken). known_kind 1 is weaker: it ends at the next loop or branch.
    __device__ __forceinline__ bool fixed_type(uint32_t tid) const {
        const TypeRec& t = env->types[tid];
        return !is_kernel_model() && (ty_is_int(t) || t.kind == TY_BOOL) && t.size <= 8u && !ty_is_atomic(t) && !ty_is_wide(t);
    }
    __device__ __noinline__ void fixed_local(uint32_t li, int64_t v) {
        LocalVar& lv = sc->locals[li];
        lv.kind = 3; lv.known_kind = 0; lv.enum_val = v;
        const_memo_epoch++;
    }
    // Is nothing but read what the name stands for in these tokens? (Another object of that name counts as the same one: safe.)
    __device__ __noinline__ bool never_changed(uint64_t nh, uint32_t nl, const TokenStreamSoA* ts, uint32_t s, uint32_t e) const {
        for (uint32_t p = s; p < e; p++) {
            const uint8_t k = __ldg(ts->d_kind + p);
            if (k == TK_ASM) return false;
            if (k != TK_IDENT || __ldg(ts->d_val + p) != nh || __ldg(ts->d_len + p) != nl) continue;
            uint32_t l = p, r = p + 1u;
            while (l > s && r < e && __ldg(ts->d_kind + l - 1u) == TK_LPAREN && __ldg(ts->d_kind + r) == TK_RPAREN) { l--; r++; }
            const uint8_t pk = l > s ? __ldg(ts->d_kind + l - 1u) : (uint8_t)0, nk = r < e ? __ldg(ts->d_kind + r) : (uint8_t)0;
            if (pk == TK_INC || pk == TK_DEC || nk == TK_INC || nk == TK_DEC || (nk >= TK_ASSIGN && nk <= TK_OR_ASSIGN)) return false;
            if (pk == TK_AMP) {        // `a & x` reads, `&x` does not
                const uint8_t qk = l >= s + 2u ? __ldg(ts->d_kind + l - 2u) : (uint8_t)0;
                if (qk != TK_IDENT && qk != TK_INT && qk != TK_RBRACK) return false;
            }
        }
        return true;
    }
    // The value of the initialiser at the cursor.
    __device__ __noinline__ bool fixed_init(int64_t& v) {
        const uint32_t is = cur.pos;
        uint32_t ie = is;
        for (int d = 0; ie < cur.end; ie++) {
            const uint8_t tk = __ldg(cur.kinds + ie);
            if (tk == TK_LPAREN) d++;
            else if (tk == TK_RPAREN) { if (--d < 0) return false; }
            else if (tk == TK_LBRACE || tk == TK_STR || tk == TK_FLOAT || tk == TK_LBRACK || tk == TK_ARROW || tk == TK_DOT) return false;
            else if ((tk == TK_COMMA || tk == TK_SEMI) && d == 0) break;
            if (ie - is > 64u) return false;
        }
        if (ie == is) return false;
        if (call_value(is, ie, v)) return true;
        for (uint32_t p = is; p < ie; p++) {        // names of numbers and types only
            if (__ldg(cur.kinds + p) != TK_IDENT) continue;
            const char* nm = cur.src + __ldg(cur.offs + p);
            const int32_t li = find_local(__ldg(cur.vals + p), nm, __ldg(cur.lens + p));
            if (li >= 0) {
                if (sc->locals[li].kind != 2 && sc->locals[li].kind != 3) return false;
                continue;
            }
            const int32_t sid = find_global_sym_cached(__ldg(cur.vals + p), nm, __ldg(cur.lens + p));
            if (sid >= 0 && env->syms[sid].kind != SYM_ENUMVAL && env->syms[sid].kind != SYM_TYPEDEF) return false;
        }
        return is_range_pure_const(is, ie, v);
    }
    // `f(x, 3)` with a static function whose body is `{ (void)x; return 1; }`: 1. The arguments are names and numbers only.
    __device__ __noinline__ bool call_value(uint32_t s, uint32_t e, int64_t& v) {
        if (e - s < 3u || __ldg(cur.kinds + s) != TK_IDENT || __ldg(cur.kinds + s + 1u) != TK_LPAREN || __ldg(cur.kinds + e - 1u) != TK_RPAREN) return false;
        for (uint32_t p = s + 2u; p + 1u < e; p++) { const uint8_t k = __ldg(cur.kinds + p); if (k != TK_IDENT && k != TK_INT && k != TK_COMMA) return false; }
        const char* nm = cur.src + __ldg(cur.offs + s);
        const uint64_t h = __ldg(cur.vals + s);
        const uint32_t nl = __ldg(cur.lens + s);
        if (find_local(h, nm, nl) >= 0) return false;
        const int32_t sid = find_global_sym_cached(h, nm, nl);
        if (sid < 0) return false;
        const SymRec& fs = env->syms[sid];
        if (fs.kind != SYM_FUNC || fs.linkage != LINK_STATIC || (fs.body_start & 0x80000000u) || fs.body_end <= fs.body_start) return false;
        const TypeRec& ft = env->types[fs.type_id];
        if (ft.kind != TY_FUNC || !fixed_type(ft.base)) return false;
        uint32_t p = fs.body_start, q = fs.body_end;
        auto K = [&](uint32_t i) { return i < q ? __ldg(cur.kinds + i) : (uint8_t)0; };
        if (K(p) == TK_LBRACE) p++;
        for (;;) {                 // `(void)x;`, `((void)0);` and empty statements
            if (K(p) == TK_SEMI) { p++; continue; }
            uint32_t n = 0, t = p;
            while (K(t) == TK_LPAREN) { t++; n++; }
            if (n == 0u || n > 3u || K(t) != TK_VOID || K(t + 1u) != TK_RPAREN || (K(t + 2u) != TK_IDENT && K(t + 2u) != TK_INT)) break;
            t += 3u; n--;
            while (n && K(t) == TK_RPAREN) { t++; n--; }
            if (n || K(t) != TK_SEMI) break;
            p = t + 1u;
        }
        if (K(p) != TK_RETURN || K(p + 1u) != TK_INT || K(p + 2u) != TK_SEMI) return false;
        v = (int64_t)__ldg(cur.vals + p + 1u);
        return known_fit(ft.base, v);
    }

    __device__ __noinline__ void invalidate_mutated_locals(uint32_t s, uint32_t e) {
        if (!has_any_const_local || num_locals == 0 || s >= e) return;
        uint64_t pt0 = prof ? clock64() : 0ULL;
        // Fast O(k) invalidation in non-kernel C99 builds (C99 doesn't rely on cross-loop mutable local const folding!)
        if (!is_kernel_model()) {
            if (num_const_locals <= 64u) {
                for (uint32_t i = 0; i < num_const_locals; i++) {
                    uint32_t li = sc->const_local_list[i];
                    if (li < num_locals && sc->locals[li].known_kind == 1) sc->locals[li].known_kind = 0;
                }
            } else {
                for (uint32_t i = 0; i < num_locals; i++) {
                    if (sc->locals[i].known_kind == 1) sc->locals[i].known_kind = 0;
                }
            }
            num_const_locals = 0;
            has_any_const_local = false;
            const_local_bloom = 0ULL;
            const_memo_epoch++;
            if (prof) { prof->clk_inval += (clock64() - pt0); prof->cnt_inval++; }
            return;
        }
        if constexpr (KERNEL_MODEL) {
        // Kernel mode: verify at least one known_kind==1 local is still live + build 64-bit hash bloom filter!
        bool any_k1 = false;
        uint64_t cl_bloom = 0ULL;
        if (num_const_locals <= 64u) {
            uint32_t w = 0;
            for (uint32_t i = 0; i < num_const_locals; i++) {
                uint32_t li = sc->const_local_list[i];
                if (li < num_locals && sc->locals[li].known_kind == 1) {
                    sc->const_local_list[w++] = (uint16_t)li;
                    cl_bloom |= (1ULL << (sc->locals[li].name_hash & 63u));
                    any_k1 = true;
                }
            }
            num_const_locals = w;
        } else {
            for (uint32_t i = 0; i < num_locals; i++) {
                if (sc->locals[i].known_kind == 1) {
                    cl_bloom |= (1ULL << (sc->locals[i].name_hash & 63u));
                    any_k1 = true;
                }
            }
        }
        if (!any_k1) {
            has_any_const_local = false;
            if (prof) { prof->clk_inval += (clock64() - pt0); prof->cnt_inval++; }
            return;
        }
        // Amortized O(N) scan: skip tokens already scanned for this exact const_local_gen!
        // The scan must reach the end of the range: a window (it used to be 4096 tokens) misses an
        // assignment that follows a long condition, and the local then stays "known" across it
        // (`bool warn = false; if (<two long macro conditions>) warn = true; if (warn) ...` lost the last
        // statement: Linux amd_cppc_supported). The cost is amortized by last_inval_end below.
        uint32_t lim = e;
        uint32_t scan_s = s;
        if (last_inval_gen == const_local_gen && last_inval_end > s) {
            if (last_inval_end >= lim) {
                if (prof) { prof->clk_inval += (clock64() - pt0); prof->cnt_inval++; }
                return;
            }
            scan_s = last_inval_end;
        }
        last_inval_gen = const_local_gen;
        last_inval_end = lim;
        if (prof) prof->toks_inval += (lim - scan_s);
        bool any_cleared = false;
        for (uint32_t p = scan_s; p < lim; p++) {
            if (__ldg(cur.kinds + p) == TK_IDENT) {
                uint8_t pk = (p > s) ? __ldg(cur.kinds + p - 1) : 0;
                uint8_t nk = (p + 1 < lim) ? __ldg(cur.kinds + p + 1) : 0;
                bool mut = (pk == TK_AMP || pk == TK_INC || pk == TK_DEC) ||
                           (nk == TK_INC || nk == TK_DEC || (nk >= TK_ASSIGN && nk <= TK_OR_ASSIGN));
                if (mut) {
                    uint64_t vh = __ldg(cur.vals + p);
                    if (((cl_bloom >> (vh & 63u)) & 1ULL) == 0ULL) continue;
                    int32_t li = find_local(vh, cur.src + __ldg(cur.offs + p), __ldg(cur.lens + p));
                    if (li >= 0 && sc->locals[li].known_kind == 1) {
                        sc->locals[li].known_kind = 0;
                        any_cleared = true;
                    }
                }
            }
        }
        if (any_cleared) const_memo_epoch++;
        if (prof) { prof->clk_inval += (clock64() - pt0); prof->cnt_inval++; }
        }
    }

    __device__ inline int32_t alloc_stack(uint32_t size, uint32_t align) {
        if (align < 8) align = 8;
        if (size == 0) size = 8;
        frame_used = (int32_t)(((uint32_t)frame_used + size + align - 1u) & ~(align - 1u));
        if (frame_used > max_frame_used) max_frame_used = frame_used;
        if (frame_used > frame_top) frame_top = frame_used;
        return -frame_used;
    }

    __device__ inline uint32_t tag_cur_off(uint32_t off) const {
        if (pch_ts && cur.ts == pch_ts && !(off & 0xC0000000u)) return off | 0x40000000u;
        return off;
    }

    // A table of the code generator is full: report it, the code would be wrong. (A part of a function compiled on its own
    // gives up instead, and the function is compiled in one piece.)
    // Every label of the function is known when its end is reached (not in a skeleton whose parts are compiled elsewhere)
    __device__ __forceinline__ bool goto_final() const {
#ifdef GPUCC_ARCH_D_ONLY
        return !par_in_chunk && par_desc == nullptr;
#else
        return true;
#endif
    }
    __device__ __forceinline__ bool in_part() const {
#ifdef GPUCC_ARCH_D_ONLY
        return par_in_chunk;
#else
        return false;
#endif
    }
    __device__ __forceinline__ void table_full() {
#ifdef GPUCC_ARCH_D_ONLY
        if (par_in_chunk) { par_chunk_abort = true; return; }
#endif
        if (err_code == 0) err_code = -97;
    }
    // Remember jump j, which goes to where the `break`s (`continue`s, `return`s) of this statement go; `from`: first
    // entry of this statement. With the list full it goes to an earlier jump of the same kind, which leads there.
    __device__ __noinline__ void note_jump(uint32_t* list, uint32_t& cnt, uint32_t cap, uint32_t from, uint32_t j) {
        if (cnt < cap) { list[cnt++] = j; return; }
#ifdef GPUCC_ARCH_D_ONLY
        if (cnt > from) { a.patch_branch(j, list[cnt - 1u]); return; }
#endif
        table_full();
    }
    __device__ __forceinline__ void note_break_of(uint32_t from, uint32_t j) { note_jump(sc->break_patches, num_breaks, FC_MAX_BREAKS, from, j); }
    __device__ __forceinline__ void note_break(uint32_t j) { note_jump(sc->break_patches, num_breaks, FC_MAX_BREAKS, loop_depth ? sc->loops[loop_depth - 1u].break_start : 0u, j); }

    __device__ inline void add_local(uint64_t nh, uint32_t no, uint32_t nl, uint32_t tid, int32_t rbp_off, uint8_t kind, int64_t eval = 0, uint8_t known_kind = 0, int32_t known_sym_id = -1) {
        // a known constant is recorded as the variable holds it (`unsigned char c = 300` is 44), or not at all
        if (kind == 0 && known_kind == 1 && !known_fit(tid, eval)) known_kind = 0;
        if (num_locals < FC_MAX_LOCALS) {
            uint32_t idx = num_locals++;
            uint32_t b = (uint32_t)(nh & 255u);
            LocalVar& lv = sc->locals[idx];
            lv.name_hash    = nh;
            lv.name_off     = tag_cur_off(no);
            lv.name_len     = nl;
            lv.type_id      = tid;
            if (kind <= 1) tu_need_type(*env, tid, lv.name_off, nl);
            lv.rbp_off      = rbp_off;
            lv.kind         = kind;
            lv.known_kind   = known_kind;
            if (known_kind == 1) register_const_local(idx);
            if ((kind == 0 || kind == 5) && known_kind == 4 && known_sym_id >= 0) has_any_cleanup = true;
            lv.prev_local   = local_hash_ptr[b];
            lv.known_sym_id = known_sym_id;
            lv.enum_val     = eval;
            local_hash_ptr[b] = (int16_t)idx;
        } else table_full();
    }

    // ---- Automatic objects with more alignment than the stack has (16, in kernel code 8) ----
    // Their place in the frame has room to spare, and the aligned address inside it is worked out wherever the object is used (LocalVar::kind 5,
    // the alignment in the upper half of enum_val): nothing has to have run before, so a jump past the declaration does no harm, and the
    // frame, parameters on the stack, alloca and variable arrays are as in any other function.
    // Two cases do without that: an object whose address nobody can see (seen_address) is placed like any other, and a function of a kernel
    // with inline assembly, which is not optimised, aligns its frame (realign_frame), after which alignments in the frame hold by themselves.
    __device__ __forceinline__ bool over_aligned(uint32_t tid, uint32_t al) {
        return al > (is_kernel_model() ? 8u : 16u) && env->types[tid].kind != TY_VA_LIST && !realign_frame(al);
    }
    __device__ __noinline__ bool ty_has_array(uint32_t tid, int depth) const {
        const TypeRec& t = env->types[tid];
        if (t.kind == TY_ARRAY || depth > 15) return true;
        if (t.kind != TY_STRUCT && t.kind != TY_UNION) return false;
        for (uint32_t i = 0; i < t.members_count; i++) if (ty_has_array(env->fields[t.members_start + i].type_id, depth + 1)) return true;
        return false;
    }
    // Can the code from cur on see where the local named h of type tid lies? Judged by the tokens, and yes in case of doubt: `&` in front of
    // the name, an array (in it), inline assembly.
    __device__ __noinline__ bool seen_address(uint64_t h, uint32_t tid) const {
        if (ty_has_array(tid, 0)) return true;
        for (uint32_t p = cur.pos; p < cur.end; p++) {
            const uint8_t k = __ldg(cur.kinds + p);
            if (k == TK_ASM) return true;
            if (k != TK_GENERIC && k != TK_BUILTIN_CHOOSE_EXPR && (k != TK_IDENT || __ldg(cur.vals + p) != h)) continue;   // (`&_Generic(..)` may be of it)
            uint32_t q = p;
            while (q > 0u && (__ldg(cur.kinds + q - 1u) == TK_LPAREN || __ldg(cur.kinds + q - 1u) == TK_EXTENSION)) q--;
            if (q > 0u && __ldg(cur.kinds + q - 1u) == TK_AMP) return true;
        }
        return false;
    }
    // The frame of a function with inline assembly in a kernel gets the alignment al (the ops kept free at its start, see finish_realign).
    // false: not in this function. The barrier keeps the optimiser away for certain, also if the assembly is not reached after all.
    __device__ __noinline__ bool realign_frame(uint32_t al) {
#ifdef GPUCC_ARCH_D_ONLY
        if (realign_at == 0u || !is_kernel_model() || par_in_chunk || par_desc != nullptr || va_overflow_off != 16 || rsa_rbp_off != 0 || al > 4096u) return false;
        if (realign_al == 0u) a.asm_barrier();
        if (al > realign_al) realign_al = al;
        return true;
#else
        return false;
#endif
    }
    // Inline assembly in the function, its own or that of a helper (which is inlined then)
    __device__ __noinline__ bool body_has_asm() const {
        for (uint32_t p = fn_tok_start; p < fn_tok_end; p++) {
            const uint8_t k = __ldg(fn_ts->d_kind + p);
            if (k == TK_ASM) return true;
            if (k != TK_IDENT || __ldg(fn_ts->d_kind + p + 1u) != TK_LPAREN) continue;
            const int32_t f = tu_find_sym(*env, fn_ts->d_src, env->sym_hash, fn_ts->d_val[p], fn_ts->d_src + fn_ts->d_off[p], fn_ts->d_len[p]);
            if (f >= 0 && env->syms[f].is_inline_asm == 1) return true;
        }
        return false;
    }
    static constexpr uint32_t REALIGN_OPS = 9u;
    // Start of such a function, from its `push rbp; mov rbp, rsp` on: below the aligned place the return address and the caller's rbp once
    // more, so that a walk along the frame pointers sees what it expects, then the frame. Its last word keeps the first rbp for the end.
    __device__ __noinline__ void finish_realign() {
#ifdef GPUCC_ARCH_D_ONLY
        if (realign_al == 0u || realign_at + REALIGN_OPS > a.cap) return;
        max_frame_used = ((max_frame_used + 7) & ~7) + 8;
        const int32_t keep = -max_frame_used;
        a.mov_rm64(RBP, RBP, keep);
        const uint32_t end = a.pos, sub = realign_at - 1u;
        const auto frame = a.ops[sub];
        a.pos = sub;
        a.and_ri64(RSP, -(int32_t)realign_al);
        if (realign_al > 16u) a.sub_ri64(RSP, (int32_t)realign_al - 16); else a.nop();
        a.mov_rm64(R11, RBP, 8); a.push(R11);
        a.mov_rm64(R11, RBP, 0); a.push(R11);
        a.mov_rr64(R11, RBP);
        a.mov_rr64(RBP, RSP);
        a.ops[a.pos] = frame; realign_sub = a.pos; a.pos++;
        a.mov_mr64(RBP, keep, R11);
        a.pos = end;
#endif
    }
    // rsp is a multiple of 16 here already: a call needs no alignment of its own
    __device__ __forceinline__ bool call_aligned() const {
#ifdef GPUCC_ARCH_D_ONLY
        return realign_al != 0u && a.pending_pushes() == 0u;
#else
        return false;
#endif
    }
    __device__ __forceinline__ bool no_pushes() const {
#ifdef GPUCC_ARCH_D_ONLY
        return a.pending_pushes() == 0u;
#else
        return false;
#endif
    }
    __device__ __noinline__ bool returns_twice(uint32_t sid) const {
        const uint64_t h = env->syms[sid].name_hash;
        return h == fc_cexpr_hash("_setjmp") || h == fc_cexpr_hash("setjmp") || h == fc_cexpr_hash("__sigsetjmp") || h == fc_cexpr_hash("sigsetjmp");
    }
    __device__ __forceinline__ int32_t over_slot(uint32_t size, uint32_t al) { return alloc_stack(size + al, 16); }
    __device__ __noinline__ void over_addr(int32_t slot, uint32_t size, int64_t ev) {   // to RAX; ev: alignment << 32
        const uint32_t al = (uint32_t)((uint64_t)ev >> 32);
        a.lea(RAX, RBP, slot, size + al);
        a.add_ri64(RAX, (int32_t)al - 8);      // (the slot is a multiple of 8 at least)
        a.and_ri64(RAX, -(int32_t)al);
    }
    // A local whose value is in the ordinary place `slot` already (parameters, __auto_type); false: no such alignment
    __device__ __noinline__ bool over_local(uint64_t nh, uint32_t no, uint32_t nl, uint32_t tid, int32_t slot, bool here = true) {   // here: its scope begins at cur
        const uint32_t al = env->types[tid].align, size = env->types[tid].size ? env->types[tid].size : 8u;
        if (al <= 8u || (here && !seen_address(nh, tid)) || !over_aligned(tid, al)) return false;
        const int32_t to = over_slot(size, al);
        over_copy(to, size, al, slot);
        add_local(nh, no, nl, tid, to, 5, (int64_t)((uint64_t)al << 32), 0, -1);
        return true;
    }
    // The initialiser at cur for such an object: made in an ordinary place and copied
    __device__ __noinline__ void over_init(uint32_t tid, int32_t slot, uint32_t al, int depth) {
        const uint32_t size = env->types[tid].size ? env->types[tid].size : 8u;
        const int32_t tmp = alloc_stack(size, 16);
        gen_local_init(tid, tmp, false, depth);
        over_copy(slot, size, al, tmp);
    }
    __device__ __noinline__ void over_copy(int32_t slot, uint32_t size, uint32_t al, int32_t tmp) {   // from the ordinary place tmp; changes RAX only
        if (size <= 64u && (size & 15u) == 0u && !is_kernel_model() && cf_sse(env->compile_flags)) {
            over_addr(slot, size, (int64_t)al << 32);
            const uint32_t w = a.vec_mark && (size & 31u) == 0u ? 32u : 16u;
            for (uint32_t i = 0; i < size; i += w) { mm_ld(XMM3, RBP, tmp + (int32_t)i, w); mm_st(RAX, (int32_t)i, XMM3, w); }
            return;
        }
        a.push(RDI); a.push(RSI); a.push(RCX);
        over_addr(slot, size, (int64_t)al << 32);
        a.mov_rr64(RDI, RAX);
        a.lea(RSI, RBP, tmp, size);
        a.mov_ri64(RCX, size);
        a.rep_movsb();
        a.pop(RCX); a.pop(RSI); a.pop(RDI);
    }
    __device__ inline bool has_cleanup_in(uint32_t target) const {
        if (!has_any_cleanup) return false;
        for (int32_t i = (int32_t)num_locals - 1; i >= (int32_t)target; i--) {
            if ((sc->locals[i].kind == 0 || sc->locals[i].kind == 5) && sc->locals[i].known_kind == 4 && sc->locals[i].known_sym_id >= 0) return true;
        }
        return false;
    }

    // ---- goto out of blocks with cleanup functions ----
    __device__ __noinline__ void emit_goto(uint32_t tok, uint32_t id) {
        const uint32_t jp = a.jmp_rel32();
        if (num_gotos < FC_MAX_GOTOS) sc->gotos[num_gotos++] = {__ldg(cur.vals + tok), tag_cur_off(__ldg(cur.offs + tok)), __ldg(cur.lens + tok), jp, id};
        else table_full();
    }
    // The token behind the statement at p
    __device__ __noinline__ uint32_t stmt_end_at(uint32_t p) const {
        const uint8_t* const K = cur.kinds;
        auto balanced = [&](uint32_t q) { int d = 0; for (; q < body_end; q++) { const uint8_t k = __ldg(K + q); if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) d++; else if (k == TK_RPAREN || k == TK_RBRACE || k == TK_RBRACK) { if (--d <= 0) return q + 1u; } } return body_end; };
        uint32_t ifs = 0;   // `if`s that may still have an else; do: 32 nested ones are enough for a statement without braces
        uint32_t dos = 0;
        while (p < body_end) {
            const uint8_t k = __ldg(K + p);
            if (k == TK_IF) { ifs++; p = balanced(p + 1u); continue; }
            if (k == TK_FOR || k == TK_WHILE || k == TK_SWITCH) { p = balanced(p + 1u); continue; }
            if (k == TK_DO) { dos++; p++; continue; }
            if (k == TK_ELSE) { p++; continue; }
            if (k == TK_IDENT && p + 1u < body_end && __ldg(K + p + 1u) == TK_COLON) { p += 2u; continue; }
            if (k == TK_CASE || k == TK_DEFAULT) { while (p < body_end && __ldg(K + p) != TK_COLON) p++; p++; continue; }
            if (k == TK_LBRACE) p = balanced(p);
            else { int d = 0; for (; p < body_end; p++) { const uint8_t q = __ldg(K + p); if (q == TK_LPAREN || q == TK_LBRACE || q == TK_LBRACK) d++; else if (q == TK_RPAREN || q == TK_RBRACE || q == TK_RBRACK) { if (d-- == 0) break; } else if (q == TK_SEMI && d == 0) { p++; break; } } }
            if (dos && p < body_end && __ldg(K + p) == TK_WHILE) { dos--; p = balanced(p + 1u); if (p < body_end && __ldg(K + p) == TK_SEMI) p++; }
            if (ifs && p < body_end && __ldg(K + p) == TK_ELSE) { ifs--; continue; }
            break;
        }
        return p;
    }
    // The token where the region of a variable declared at p ends: the brace of its block, or the end of the `for` in whose head it stands
    __device__ __noinline__ uint32_t region_end(uint32_t p) const {
        int pd = 0, bd = 0;
        for (; p < body_end; p++) {
            const uint8_t k = __ldg(cur.kinds + p);
            if (k == TK_LPAREN) pd++;
            else if (k == TK_RPAREN) { if (pd == 0) return stmt_end_at(p + 1u); pd--; }
            else if (k == TK_LBRACE) bd++;
            else if (k == TK_RBRACE) { if (bd == 0) return p; bd--; }
        }
        return p;
    }
    // Does the block that opens at brace b declare the name with `__label__`?
    __device__ __noinline__ bool block_has_llab(uint32_t b, uint64_t h, uint32_t len) const {
        uint32_t p = b + 1u;
        while (p < body_end && __ldg(cur.kinds + p) == TK_IDENT && __ldg(cur.lens + p) == 9u && __ldg(cur.vals + p) == fc_cexpr_hash("__label__"))
            for (p++; p < body_end; p++) { if (__ldg(cur.kinds + p) == TK_IDENT && __ldg(cur.vals + p) == h && __ldg(cur.lens + p) == len) return true; if (__ldg(cur.kinds + p) == TK_SEMI) { p++; break; } }
        return false;
    }
    // The token of the label a jump at `from` goes to: that of the nearest block around it that declares the name with `__label__`, else the
    // one of the function. Blocks inside that have their own label of the name are passed over. UINT32_MAX: not here.
    __device__ __noinline__ uint32_t label_token(uint32_t from, uint64_t h, uint32_t len) const {
        uint32_t lo = from; int d = 0;
        while (lo > 0u) {
            const uint8_t k = __ldg(cur.kinds + --lo);
            if (k == TK_RBRACE) d++;
            else if (k == TK_LBRACE) { if (d > 0) d--; else if (block_has_llab(lo, h, len)) break; else if (lo <= body_tok) break; }
            if (lo < body_tok) { lo = body_tok; break; }
        }
        d = __ldg(cur.kinds + lo) == TK_LBRACE ? 0 : 1;
        for (uint32_t p = lo; p + 1u < body_end; p++) {
            const uint8_t k = __ldg(cur.kinds + p);
            if (k == TK_LBRACE) {
                if (p != lo && block_has_llab(p, h, len) && !(p < from && from < region_end(p + 1u))) { p = region_end(p + 1u); continue; }
                d++;
            } else if (k == TK_RBRACE) { if (--d <= 0) break; }
            else if (k == TK_IDENT && __ldg(cur.vals + p) == h && __ldg(cur.kinds + p + 1u) == TK_COLON && __ldg(cur.lens + p) == len && p > lo) {
                const uint8_t b = __ldg(cur.kinds + p - 1u);
                if (b == TK_SEMI || b == TK_LBRACE || b == TK_RBRACE || b == TK_COLON || b == TK_RPAREN || b == TK_ELSE || b == TK_DO) return p;
            }
        }
        return UINT32_MAX;
    }
    // How many locals stay when control goes from here to that label: those behind them whose region - from the declaration to the end of
    // the block - does not hold the label are left. (Regions nest: the first that holds it ends the search.)
    __device__ __noinline__ uint32_t cleanups_to_label(uint64_t h, uint32_t len) {
        const uint32_t to = label_token(cur.pos, h, len);
        if (to == UINT32_MAX) { table_full(); return num_locals; }
        for (uint32_t i = num_locals; i-- > fn_local_base;) {
            const LocalVar& lv = sc->locals[i];
            if ((lv.kind != 0 && lv.kind != 5) || lv.known_kind != 4 || lv.known_sym_id < 0) continue;
            const uint32_t p = (uint32_t)lv.enum_val;
            if (to > p && to < region_end(p)) return i + 1u;
        }
        return fn_local_base;
    }
    __device__ __noinline__ void emit_cleanups_down_to(uint32_t target) {
        for (int32_t i = (int32_t)num_locals - 1; i >= (int32_t)target; i--) {
            const LocalVar& lv = sc->locals[i];
            if ((lv.kind == 0 || lv.kind == 5) && lv.known_kind == 4 && lv.known_sym_id >= 0) {
                uint32_t lsz = env->types[lv.type_id].size ? env->types[lv.type_id].size : 8;
                if (lv.kind == 5) over_addr(lv.rbp_off, lsz, lv.enum_val); else a.lea(RAX, RBP, lv.rbp_off, lsz);
                int32_t tmp = alloc_stack(8, 8);
                a.mov_mr64(RBP, tmp, RAX);
                a.mov_rr64(R11, RSP);
                a.sub_ri64(RSP, 16);
                a.and_ri64(RSP, -16);
                a.mov_mr64(RSP, 0, R11);
                a.mov_rm64(RDI, RBP, tmp);
                a.call_sym((uint32_t)lv.known_sym_id);
                a.mov_rm64(RSP, RSP, 0);
            }
        }
    }

    __device__ __forceinline__ uint32_t loop_mark() {   // a dead op, its place
#ifdef GPUCC_ARCH_D_ONLY
        const uint32_t at = a.pos; a.nop(); return at;
#else
        return 0u;
#endif
    }
    __device__ __noinline__ void vla_in_loop() {
        sc->seen_vla = true;
        for (int32_t li = (int32_t)loop_depth - 1; li >= 0; li--) {
            LoopFrame& lf = sc->loops[li];
            if (lf.is_switch || lf.pre == 0u) continue;
            if (lf.vla) return;
            if (sc->num_vla_loops >= FC_MAX_VLA_LOOPS) { table_full(); return; }
            sc->vla_loops[sc->num_vla_loops++] = {lf.pre, lf.top, UINT32_MAX};
            lf.vla = sc->num_vla_loops;
            a.frame_kill(0, 1);   // (the slot lies below everything the markers know)
            return;
        }
        if (in_part()) table_full();   // the loop may be in the other part of the function
    }
    // In front of a goto back to label l, where no such array is in scope: the stack as it was when the function began.
    // (Not when alloca has been called: its memory lives on.)
    __device__ __noinline__ void vla_goto_back(const LabelRec& l) {
        if (!sc->seen_vla || sc->seen_alloca || in_part() || inline_depth || se_depth || sc->fn_mark == 0u) return;
        for (uint32_t i = 0; i < l.nloc && i < num_locals; i++) if (sc->locals[i].kind == 4) return;
        if (sc->num_vla_loops >= FC_MAX_VLA_LOOPS) { table_full(); return; }
        const uint32_t at = loop_mark();
        sc->vla_loops[sc->num_vla_loops++] = {sc->fn_mark, at, UINT32_MAX};
        a.frame_kill(0, 1);
    }
    // The other parts of a function compiled in parallel would use the slots as frame: compile it in one piece
    __device__ __forceinline__ bool par_vla_conflict() const {
#ifdef GPUCC_ARCH_D_ONLY
        return par_desc && par_desc->skel_ok && sc->num_vla_loops != 0u;
#else
        return false;
#endif
    }
    __device__ __forceinline__ void vla_loop_out(const LoopFrame& lf) { if (lf.vla) sc->vla_loops[lf.vla - 1u].out = loop_mark(); }
    // At the end of the function (of the part): the slots, below all others
    __device__ __noinline__ void vla_patch() {
#ifdef GPUCC_ARCH_D_ONLY
        int32_t fn_slot = 0;
        for (uint32_t i = 0; i < sc->num_vla_loops; i++) {
            const VlaLoop& v = sc->vla_loops[i];
            int32_t d;
            if (v.pre == sc->fn_mark && fn_slot) d = fn_slot;
            else { max_frame_used = ((max_frame_used + 7) & ~7) + 8; d = -max_frame_used; if (v.pre == sc->fn_mark) fn_slot = d; }
            a.patch_rsp_save(v.pre, d);
            a.patch_rsp_restore(v.top, d);
            a.patch_rsp_restore(v.out, d);
        }
#endif
    }

    // alloca / variable-length array: RAX bytes (rounded up to 16) from the stack, address in RAX. The expression around it
    // may have pushed values it is still going to pop (`p[i] = alloca(n)`): they move down, below the block.
    __device__ __noinline__ void gen_stack_block() {
        uint32_t k = 0u;
#ifdef GPUCC_ARCH_D_ONLY
        k = a.pending_pushes();
#endif
        a.add_ri64(RAX, 15);
        a.and_ri64(RAX, -16);
        if (k) a.mov_rr64(R11, RSP);
        a.sub_rr64(RSP, RAX);
        for (uint32_t w = 0u; w < k; w++) { a.mov_rm64(RCX, R11, (int32_t)(8u * w)); a.mov_mr64(RSP, (int32_t)(8u * w), RCX); }
        a.mov_rr64(RAX, RSP);
        if (k) a.add_ri64(RAX, (int32_t)(8u * k));
    }

    // mark: tell the optimizer that the frame below the current watermark holds no live object here
    // (IR_FRAME_KILL), at the entry of the scope and again where its frame is given back. The frame
    // allocator hands those bytes to the next declaration anyway. Only for statement-level blocks:
    // inside an inlined call or a statement expression the extra op would get in the way of the
    // single-op constant checks.
    __device__ inline void push_scope(bool mark = false) {
        if (scope_depth < FC_MAX_SCOPES) {
            sc->scope_base[scope_depth] = num_locals;
            sc->ltypedef_base[scope_depth] = num_ltypedefs;
            sc->scope_frame_base[scope_depth] = frame_used;
            sc->scope_label_base[scope_depth] = num_labels;
            sc->scope_mark[scope_depth] = 0;
            sc->scope_top[scope_depth] = frame_top; frame_top = frame_used;
            if (mark && inline_depth == 0 && se_depth == 0) {
                sc->scope_mark[scope_depth] = 1;
                a.frame_kill(-frame_used);
            } else if (mark && se_depth == 0) { sc->scope_mark[scope_depth] = 2; sc->scope_pos[scope_depth] = a.pos; }
            scope_depth++;
        } else table_full();        // (pop_scope would take back the scope around it)
    }
    // The instance of a label a name means here: that of the inlined copy we are in, or of the block that declares it with `__label__`
    __device__ __noinline__ uint32_t label_id(uint64_t h, uint32_t len) const {
        for (uint32_t i = sc->num_llab; i-- > 0u;) {
            const auto& l = sc->llab[i];
            if (l.hash == h && l.len == len && l.owner == cur_inline_id) return l.id;
        }
        return cur_inline_id;
    }
    // `__label__ a, b;` with the cursor on it
    __device__ __forceinline__ bool at_local_labels() const { return cur.kind() == TK_IDENT && cur.tok_len() == 9u && cur.tok_val() == fc_cexpr_hash("__label__"); }
    __device__ __noinline__ void gen_local_labels() {
        cur.pos++;
        while (cur.kind() == TK_IDENT) {
            const uint64_t h = cur.tok_val(); const uint32_t l = cur.tok_len();
            for (uint32_t k = 0; k < num_alabels; k++) if (sc->alabels[k].hash == h && sc->alabels[k].len == l) { sc->llab_addr = true; if (cg_entries) tu_diag(*env, TUD_COMPUTED_GOTO); }
            if (sc->num_llab < 32u) sc->llab[sc->num_llab++] = {h, l, ++inline_seq, cur_inline_id, scope_depth};
            else table_full();
            cur.pos++;
            if (!cur.match(TK_COMMA)) break;
        }
        cur.match(TK_SEMI);
    }
    __device__ inline void label_note(LabelRec& l) {
        l.sdepth = (uint16_t)scope_depth; l.nloc = (uint16_t)num_locals;
        l.anc = (uint16_t)(scope_depth ? sc->scope_base[scope_depth - 1u] : 0u);
    }
    // A jump from here back to label l does not leave the block of some local that was declared after
    // the label: C keeps that object (and pointers to it) alive across the jump, while the frame
    // allocator and the IR_FRAME_KILL markers between the label and the declaration treat its bytes as
    // free. Conservative: also true when the scopes around the label cannot be matched up.
    __device__ inline bool label_back_unsafe(const LabelRec& l) const {
        const uint32_t d = l.sdepth;
        if (d == 0u || scope_depth < d || d > FC_MAX_SCOPES) return true;
        if (sc->scope_base[d - 1u] != (uint32_t)l.anc) return true;
        const uint32_t cnt = (scope_depth > d && d < FC_MAX_SCOPES) ? sc->scope_base[d] : num_locals;
        return cnt > (uint32_t)l.nloc;
    }
    __device__ inline void pop_scope(bool run_cleanups = true, bool reclaim_frame = true) {
        if (scope_depth > 0) {
            scope_depth--;
            while (sc->num_llab > 0u && sc->llab[sc->num_llab - 1u].depth > scope_depth) sc->num_llab--;
            uint32_t target = sc->scope_base[scope_depth];
            if (run_cleanups && !stmt_terminated && has_cleanup_in(target)) {
                emit_cleanups_down_to(target);
            }
            bool popped_const = false;
            while (num_locals > target) {
                num_locals--;
                if (sc->locals[num_locals].known_kind == 1) popped_const = true;
                uint32_t b = (uint32_t)(sc->locals[num_locals].name_hash & 255u);
                local_hash_ptr[b] = sc->locals[num_locals].prev_local;
            }
            if (popped_const) const_memo_epoch++;
            num_ltypedefs = sc->ltypedef_base[scope_depth];
            if (reclaim_frame && scope_depth >= 1u &&
                num_labels == sc->scope_label_base[scope_depth] &&
                frame_used > sc->scope_frame_base[scope_depth]) {
                frame_used = sc->scope_frame_base[scope_depth];
                if (sc->scope_mark[scope_depth] == 1) a.frame_kill(-frame_used);
            }
            // In a function that is taken in, values of the expression around the call may be waiting below the frame: a marker that names its bytes, for the
            // register stage only. (Not behind a few ops: what is looked at for being a constant must stay one op.)
            if (sc->scope_mark[scope_depth] == 2 && reclaim_frame && num_labels == sc->scope_label_base[scope_depth] && frame_top > frame_used &&
                frame_used == sc->scope_frame_base[scope_depth] && a.pos > sc->scope_pos[scope_depth] + 12u) a.frame_kill(-frame_used, 3, (uint32_t)frame_top);
            if (sc->scope_top[scope_depth] > frame_top) frame_top = sc->scope_top[scope_depth];
        }
    }
    __device__ inline LocalTypedefTable get_ltabs() const {
        return {sc->ltypedefs, num_ltypedefs, sc->locals, local_hash_ptr, env, vis_ltd_base, (int32_t)vis_local_base};
    }

    // F: an identifier with hash h is being looked up as a variable / function (FXV_VAR) or as a member
    // (FXV_MEMBER). One that was declared volatile ends fx_plain for the rest of the statement.
    __device__ __forceinline__ void fx_name(uint64_t h, uint32_t kind) const {
        if (fx_plain && fx_vol != nullptr && fxv_has(fx_vol, h, kind)) { fx_plain = false; a.f_nonvol(false); }
    }
    // F: tokens [lo, hi) of stream `tsp` are about to be compiled into this function.
    __device__ __forceinline__ void fx_enter_toks(const TokenStreamSoA* tsp, uint32_t lo, uint32_t hi) {
        const uint32_t* m = fx_vmap[(pch_ts != nullptr && tsp == pch_ts) ? 1 : 0];
        if (!fx_plain_fn || m == nullptr || hi <= lo) return;
        const uint32_t b0 = lo >> FXV_BLK_SHIFT, b1 = (hi - 1u) >> FXV_BLK_SHIFT;
        for (uint32_t w = b0 >> 5; w <= (b1 >> 5); w++) {
            uint32_t bits = m[w];
            if (bits == 0u) continue;
            if (w == (b0 >> 5)) bits &= 0xFFFFFFFFu << (b0 & 31u);
            if (w == (b1 >> 5)) bits &= 0xFFFFFFFFu >> (31u - (b1 & 31u));
            if (bits != 0u) { fx_plain_fn = false; fx_plain = false; a.f_nonvol(false); return; }
        }
    }
    __device__ inline int32_t find_local(uint64_t h, const char* /*nm*/, uint32_t len) const {
        fx_name(h, FXV_VAR);
        int32_t i = (int32_t)local_hash_ptr[(uint32_t)(h & 255u)];
        while (i >= (int32_t)vis_local_base) {   // newest first; the caller's locals are hidden in an inlined body
            const LocalVar& lv = sc->locals[i];
            if (lv.name_hash == h && lv.name_len == len) {
                return i;
            }
            i = (int32_t)lv.prev_local;
        }
        return -1;
    }

    __device__ __forceinline__ int32_t find_global_sym_cached(uint64_t h, const char* nm, uint32_t nl) const {
        fx_name(h, FXV_VAR);
        SymCacheEntry& ce = sym_cache_ptr[(uint32_t)h & sym_cache_mask];
        if (ce.epoch == cache_epoch && ce.sid >= 0 && ce.name_hash == h && ce.name_len == nl) return ce.sid;
        int32_t sid = tu_find_sym(*env, cur.ts->d_src, env->sym_hash, h, nm, nl);
        if (sid >= 0) { ce.name_hash = h; ce.name_len = nl; ce.sid = sid; ce.epoch = cache_epoch; }
        return sid;
    }

    __device__ __forceinline__ bool find_field_cached(uint32_t agg_tid, uint64_t h, const char* nm, uint32_t nl,
                                                      FieldRec& out_f, uint32_t& out_ex) const {
        fx_name(h, FXV_MEMBER);
        FieldCacheEntry& fe = field_cache_ptr[(((agg_tid * 2654435761u) ^ (uint32_t)h) & field_cache_mask)];
        if (fe.pad == cache_epoch && fe.agg_tid == agg_tid && fe.name_hash == h && fe.name_len == nl) {
            out_f = fe.field; out_ex = fe.extra_off; return true;
        }
        if (tu_find_field(*env, cur.ts->d_src, agg_tid, h, nm, nl, out_f, out_ex)) {
            // A packed bit-field wider than one access unit can reach (see the struct layout).
            if (out_f.pad & 2) tu_diag(*env, TUD_PACKED_BITFIELD);
            {   // F: in the copy handed out, is_anon = "found through an anonymous member" (the record of a
                // named member has it 0, and nothing reads it from the copy except fx_member)
                const TypeRec& fx_t = env->types[agg_tid];
                bool fx_direct = false;
                for (uint32_t i = 0; i < fx_t.members_count && fx_t.members_start + i < env->max_fields; i++) {
                    const FieldRec& fx_f = env->fields[fx_t.members_start + i];
                    if (!fx_f.is_anon && fx_f.name_off == out_f.name_off && fx_f.name_hash == out_f.name_hash && fx_f.offset == out_f.offset) { fx_direct = true; break; }
                }
                out_f.is_anon = fx_direct ? 0 : 1;
            }
            fe.agg_tid = agg_tid; fe.name_len = nl; fe.extra_off = out_ex; fe.pad = cache_epoch; fe.name_hash = h; fe.field = out_f;
            return true;
        }
        return false;
    }

    __device__ inline bool is_local_or_global_type_start() const {
        uint8_t k0 = cur.kind();
        // O(1) fast-reject for statements that can NEVER start a local declaration!
        if (k0 == TK_IF || k0 == TK_WHILE || k0 == TK_FOR || k0 == TK_DO || k0 == TK_SWITCH ||
            k0 == TK_CASE || k0 == TK_DEFAULT || k0 == TK_RETURN || k0 == TK_GOTO || k0 == TK_BREAK ||
            k0 == TK_CONTINUE || k0 == TK_LBRACE || k0 == TK_SEMI || k0 == TK_ASM || k0 == TK_LPAREN ||
            k0 == TK_STAR || k0 == TK_INC || k0 == TK_DEC) return false;
        if (k0 == TK_IDENT) {
            uint8_t k1 = cur.kind(1);
            if (k1 == TK_ARROW || k1 == TK_DOT || k1 == TK_LBRACK || k1 == TK_COLON ||
                k1 == TK_INC || k1 == TK_DEC || (k1 >= TK_ASSIGN && k1 <= TK_OR_ASSIGN)) return false;
            if (k1 == TK_LPAREN) {
                uint8_t k2 = cur.kind(2);
                if (k2 != TK_STAR && k2 != TK_LPAREN && k2 != TK_ATTRIBUTE &&
                    !(k2 == TK_IDENT && cur.kind(3) == TK_RPAREN)) return false;
            }
        }
        uint64_t pt0 = prof ? clock64() : 0ULL;
        bool res;
        if (k0 == TK_AUTO_TYPE) res = true;
        else if (k0 == TK_IDENT) {
            int32_t li = find_local(cur.tok_val(), cur.tok_str(), cur.tok_len());
            if (li >= 0) res = (sc->locals[li].kind == 2); // local typedef (shadows global!)
            else res = is_type_start(cur, *env);
        } else {
            res = is_type_start(cur, *env);
        }
        if (prof) { prof->clk_type_probe += (clock64() - pt0); prof->cnt_type_probe++; }
        return res;
    }

    // ---- Strict Compile-Time Integer Constant Checker & Dead-Branch Skippers ----
    struct ConstProfGuard {
        FuncProf* p;
        uint64_t  t0;
        __device__ __forceinline__ ConstProfGuard(FuncProf* pf)
            : p((pf && pf->in_const_depth == 0) ? pf : nullptr), t0(0) {
            if (p) { p->in_const_depth++; t0 = clock64(); }
        }
        __device__ __forceinline__ ~ConstProfGuard() {
            if (p) { p->in_const_depth--; p->clk_const += (clock64() - t0); p->cnt_const++; }
        }
    };
    __device__ __forceinline__ void peel_outer_parens(uint32_t& s, uint32_t& e) const {
        const uint32_t* dm = cur.ts->d_match;
        while (s + 1 < e && __ldg(cur.kinds + s) == TK_LPAREN && __ldg(cur.kinds + e - 1) == TK_RPAREN) {
            if (dm) {
                uint32_t m = __ldg(dm + s);
                if (m != UINT32_MAX) {
                    if (m == e - 1) { s++; e--; continue; }
                    break;
                }
            }
            int d = 0; bool encloses = true;
            for (uint32_t p = s; p < e - 1; p++) {
                uint8_t k = __ldg(cur.kinds + p);
                if (k == TK_LPAREN) d++;
                else if (k == TK_RPAREN) { d--; if (d == 0) { encloses = false; break; } }
            }
            if (encloses) { s++; e--; } else break;
        }
    }

    // Zero-ABI-call iterative Shunting-Yard integer constant evaluator for pure arithmetic ranges!
    // Returns: 1 = evaluated cleanly (out_val set), 0 = definitely impure (runtime var/call), -1 = needs ConstEval fallback.
    __device__ __noinline__ int try_eval_fast_const(uint32_t s, uint32_t e, int64_t& out_val) const {
        int64_t vst[24];
        uint8_t ust[24];
        uint8_t ost[24];
        vst[0] = 0; ust[0] = 0; ost[0] = 0;
        int vsp = 0, osp = 0;
        bool expect_val = true;
        auto op_prec = [](uint8_t op) -> int {
            if (op >= 200u) return 11;
            switch (op) {
                case TK_STAR: case TK_SLASH: case TK_PERCENT: return 10;
                case TK_PLUS: case TK_MINUS:                  return 9;
                case TK_SHL:  case TK_SHR:                    return 8;
                case TK_LT: case TK_LE: case TK_GT: case TK_GE: return 7;
                case TK_EQ: case TK_NE:                       return 6;
                case TK_AMP:                                  return 5;
                case TK_CARET:                                return 4;
                case TK_PIPE:                                 return 3;
                case TK_LAND:                                 return 2;
                case TK_LOR:                                  return 1;
                default: return 0;
            }
        };
        auto apply_top = [&]() -> bool {
            uint8_t op = ost[--osp];
            // (ust: the type class of a value, as in ConstEval: 0 int, 1 unsigned, 2 long, 3 unsigned long)
            if (op >= 200u) {
                if (vsp < 1) return false;
                ConstEval::ce_apply_unary((uint8_t)(op - 170u), vst[vsp - 1], ust[vsp - 1]);   // 200 .. 203: + - ~ !
                return true;
            }
            if (vsp < 2) return false;
            const int64_t r = vst[--vsp]; const uint8_t rc = ust[vsp];
            uint8_t o = 0;
            switch (op) {
                case TK_STAR: o = 2; break;   case TK_SLASH: o = 3; break;  case TK_PERCENT: o = 4; break;
                case TK_PLUS: o = 5; break;   case TK_MINUS: o = 6; break;  case TK_SHL: o = 7; break;   case TK_SHR: o = 8; break;
                case TK_LT: o = 9; break;     case TK_LE: o = 10; break;    case TK_GT: o = 11; break;   case TK_GE: o = 12; break;
                case TK_EQ: o = 13; break;    case TK_NE: o = 14; break;    case TK_AMP: o = 15; break;  case TK_CARET: o = 16; break;
                case TK_PIPE: o = 17; break;  case TK_LAND: o = 18; break;  case TK_LOR: o = 19; break;
                default: return false;
            }
            if ((o == 3 || o == 4) && r == 0) return false;
            ConstEval::ce_apply_binary(o, vst[vsp - 1], ust[vsp - 1], r, rc);
            return true;
        };
        for (uint32_t p = s; p < e; p++) {
            uint8_t k = __ldg(cur.kinds + p);
            if (expect_val) {
                if (k == TK_INT) {
                    if (vsp >= 24) return -1;
                    vst[vsp] = (int64_t)__ldg(cur.vals + p);
                    ust[vsp] = ConstEval::ce_int_lit_ct(__ldg(cur.vals + p), __ldg(cur.ts->d_flags + p));
                    vsp++; expect_val = false;
                } else if (k == TK_CHAR) {
                    if (vsp >= 24) return -1;
                    vst[vsp] = (int64_t)__ldg(cur.vals + p);
                    ust[vsp] = 0u;
                    vsp++; expect_val = false;
                } else if (k == TK_LPAREN) {
                    if (osp >= 24) return -1;
                    ost[osp++] = 0u; // OP_LPAREN
                } else if (k == TK_PLUS || k == TK_MINUS || k == TK_TILDE || k == TK_BANG) {
                    if (osp >= 24) return -1;
                    ost[osp++] = (k == TK_PLUS) ? 200u : (k == TK_MINUS) ? 201u : (k == TK_TILDE) ? 202u : 203u;
                } else if (k == TK_IDENT) {
                    uint64_t h = __ldg(cur.vals + p);
                    const char* nm = cur.src + __ldg(cur.offs + p);
                    uint32_t nl = __ldg(cur.lens + p);
                    int32_t li = find_local(h, nm, nl);
                    if (li >= 0) {
                        const LocalVar& lv = sc->locals[li];
                        if (lv.kind == 0 && lv.known_kind == 1) {
                            if (vsp >= 24) return -1;
                            vst[vsp] = lv.enum_val;
                            const TypeRec& kt = env->types[ty_int_promote(*env, lv.type_id)];
                            ust[vsp] = (uint8_t)((kt.size >= 8u ? 2u : 0u) + ((kt.is_unsigned || kt.kind == TY_PTR) ? 1u : 0u));
                            vsp++; expect_val = false;
                        } else if (lv.kind == 3) {
                            if (vsp >= 24) return -1;
                            vst[vsp] = lv.enum_val; ust[vsp] = enumval_ct(*env, lv.type_id, lv.enum_val);
                            vsp++; expect_val = false;
                        } else if (lv.kind == 2) {
                            return -1; // local typedef (possible cast)
                        } else {
                            return 0;  // runtime local variable!
                        }
                    } else {
                        int32_t sid = tu_find_sym(*env, cur.src, env->sym_hash, h, nm, nl);
                        if (sid >= 0 && env->syms[sid].kind == SYM_ENUMVAL) {
                            if (vsp >= 24) return -1;
                            vst[vsp] = env->syms[sid].val; ust[vsp] = enumval_ct(*env, env->syms[sid].type_id, env->syms[sid].val);
                            vsp++; expect_val = false;
                        } else if (sid >= 0 && (env->syms[sid].kind == SYM_TYPEDEF ||
                                                (env->syms[sid].kind == SYM_FUNC && env->syms[sid].is_inline_asm == 2))) {
                            return -1; // typedef cast or const-return helper -> ConstEval fallback
                        } else {
                            return 0;  // runtime global / func / unknown!
                        }
                    }
                } else if (k == TK_STR || k == TK_FLOAT || k == TK_INC || k == TK_DEC ||
                           k == TK_LBRACE || k == TK_ASM || k == TK_GENERIC || k == TK_STAR || k == TK_AMP) {
                    return 0;
                } else {
                    return -1; // sizeof, cast keyword, __builtin_*, etc. -> ConstEval fallback
                }
            } else {
                if (k == TK_RPAREN) {
                    while (osp > 0 && ost[osp - 1] != 0u) { if (!apply_top()) return -1; }
                    if (osp == 0) return -1;
                    osp--; // pop OP_LPAREN
                } else {
                    int pr = op_prec(k);
                    if (pr > 0) {
                        while (osp > 0 && ost[osp - 1] != 0u && op_prec(ost[osp - 1]) >= pr) {
                            if (!apply_top()) return -1;
                        }
                        if (osp >= 24) return -1;
                        ost[osp++] = k;
                        expect_val = true;
                    } else if (k == TK_ARROW || k == TK_DOT || k == TK_LBRACK || k == TK_LPAREN ||
                               k == TK_INC || k == TK_DEC || k == TK_COMMA ||
                               (k >= TK_ASSIGN && k <= TK_OR_ASSIGN)) {
                        return 0;
                    } else {
                        return -1;
                    }
                }
            }
        }
        if (expect_val) return -1;
        while (osp > 0) {
            if (ost[osp - 1] == 0u) return -1;
            if (!apply_top()) return -1;
        }
        if (vsp != 1) return -1;
        out_val = vst[0];
        return 1;
    }

    // True if the `&` at token `p` follows `(type)` (then it takes an address), or a `)` that cannot be matched.
    __device__ __noinline__ bool amp_follows_cast(uint32_t s, uint32_t p) {
        if (p <= s || __ldg(cur.kinds + p - 1) != TK_RPAREN) return false;
        const uint32_t* dmc = cur.ts->d_match;
        uint32_t lp = dmc ? __ldg(dmc + p - 1) : UINT32_MAX;
        if (lp == UINT32_MAX || lp + 1u >= p) return true;
        TokCursor tc{cur.ts, lp + 1u, p - 1u, cur.dscr};
        LocalTypedefTable ltc = get_ltabs();
        return is_type_start(tc, *env, &ltc);
    }

    // v, the value of the arm that the `?:` [s, e) selects, in the type of the whole (only a negative int changes: `1 ? -1 : 0u`)
    __device__ __forceinline__ int64_t arm_value(uint32_t s, uint32_t e, int64_t v) { return (v < 0) ? arm_value_neg(s, e, v) : v; }
    __device__ __noinline__ int64_t arm_value_neg(uint32_t s, uint32_t e, int64_t v) {
        LocalTypedefTable lt = get_ltabs();
        TokCursor r{cur.ts, s, e, cur.dscr};
        const uint32_t t = resolve_expr_type_id(r, *env, &lt, 0);
        return (t != UINT32_MAX && t < env->max_types && env->types[t].size == 4u && env->types[t].is_unsigned) ? (int64_t)(uint32_t)v : v;
    }
    __device__ __noinline__ bool is_range_pure_const(uint32_t s, uint32_t e, int64_t& out_val, int pdep = 0) {
        ConstProfGuard _pg(prof);
        if (pdep > 48 || s >= e || e - s > 16384) return false;
        uint32_t orig_s = s, orig_e = e;
        if (orig_e - orig_s >= 6u) {
            const ConstMemoEntry& me = sc->const_memo[memo_idx(orig_s, orig_e)];
            if (me.epoch == const_memo_epoch && me.s == orig_s && me.e == orig_e) {
                if (me.status == 1u) { out_val = me.val; return true; }
                if (me.status == 2u || me.status == 5u) return false;
            }
        }
        // O(1) fast path for 1-token expressions
        if (e - s == 1) {
            uint8_t k0 = __ldg(cur.kinds + s);
            if (k0 == TK_INT || k0 == TK_CHAR) { out_val = (int64_t)__ldg(cur.vals + s); return true; }
            if (k0 == TK_IDENT) {
                int32_t li = find_local(__ldg(cur.vals + s), cur.src + __ldg(cur.offs + s), __ldg(cur.lens + s));
                if (li >= 0) {
                    if (sc->locals[li].kind == 0 && sc->locals[li].known_kind == 1) { out_val = sc->locals[li].enum_val; return true; }
                    if (sc->locals[li].kind == 3) { out_val = sc->locals[li].enum_val; return true; }
                    return false;
                }
                int32_t sid = tu_find_sym(*env, cur.src, env->sym_hash, __ldg(cur.vals + s), cur.src + __ldg(cur.offs + s), __ldg(cur.lens + s));
                if (sid >= 0 && env->syms[sid].kind == SYM_ENUMVAL) { out_val = env->syms[sid].val; return true; }
                return false;
            }
            return false;
        }
        // O(1) peel outer wrapping parentheses `(...)` using d_match!
        peel_outer_parens(s, e);
        if (e - s == 1) {
            uint8_t k0 = __ldg(cur.kinds + s);
            if (k0 == TK_INT || k0 == TK_CHAR) { out_val = (int64_t)__ldg(cur.vals + s); return true; }
            if (k0 == TK_IDENT) {
                int32_t li = find_local(__ldg(cur.vals + s), cur.src + __ldg(cur.offs + s), __ldg(cur.lens + s));
                if (li >= 0) {
                    if (sc->locals[li].kind == 0 && sc->locals[li].known_kind == 1) { out_val = sc->locals[li].enum_val; return true; }
                    if (sc->locals[li].kind == 3) { out_val = sc->locals[li].enum_val; return true; }
                    return false;
                }
                int32_t sid = tu_find_sym(*env, cur.src, env->sym_hash, __ldg(cur.vals + s), cur.src + __ldg(cur.offs + s), __ldg(cur.lens + s));
                if (sid >= 0 && env->syms[sid].kind == SYM_ENUMVAL) { out_val = env->syms[sid].val; return true; }
                return false;
            }
            return false;
        }
        auto memo_store = [&](bool ok, int64_t v, uint8_t is_b) -> bool {
            if (orig_e - orig_s >= 6u) {
                sc->const_memo[memo_idx(orig_s, orig_e)] = {orig_s, orig_e, const_memo_epoch, ok ? (uint8_t)1u : (uint8_t)2u, is_b, 0u, v};
            }
            if (s != orig_s || e != orig_e) {
                if (e - s >= 6u) {
                    sc->const_memo[memo_idx(s, e)] = {s, e, const_memo_epoch, ok ? (uint8_t)1u : (uint8_t)2u, is_b, 0u, v};
                }
            }
            return ok;
        };
        const uint32_t* dm = cur.ts->d_match;
        // O(1) Fast-path for `__builtin_constant_p(arg)` (avoids full ConstEval on Linux `static_cpu_has` / `cpu_feature_enabled`!)
        if (dm && s + 3 < e && __ldg(cur.kinds + s) == TK_BUILTIN_CONSTANT_P &&
            __ldg(cur.kinds + s + 1) == TK_LPAREN && __ldg(dm + s + 1) == e - 1) {
            int64_t dummy = 0;
            out_val = is_range_pure_const(s + 2, e - 1, dummy, pdep + 1) ? 1 : 0;
            return memo_store(true, out_val, 1);
        }
        // O(1) Fast-path for Linux `BUILD_BUG_ON_ZERO(e)` = `(int)(sizeof(struct { int : (-!!(e)); }))` -> always 0!
        if (dm && e - s >= 9u) {
            uint32_t ps = s, pe = e;
            if (__ldg(cur.kinds + ps) == TK_LPAREN && __ldg(cur.kinds + ps + 1) == TK_INT_KW &&
                __ldg(cur.kinds + ps + 2) == TK_RPAREN) {
                ps += 3;
                peel_outer_parens(ps, pe);
            }
            if (pe - ps >= 8u && __ldg(cur.kinds + ps) == TK_SIZEOF &&
                __ldg(cur.kinds + ps + 1) == TK_LPAREN && __ldg(dm + ps + 1) == pe - 1 &&
                __ldg(cur.kinds + ps + 2) == TK_STRUCT && __ldg(cur.kinds + ps + 3) == TK_LBRACE) {
                uint32_t rb = __ldg(dm + ps + 3);
                if (rb == pe - 2 && __ldg(cur.kinds + ps + 4) == TK_INT_KW &&
                    __ldg(cur.kinds + ps + 5) == TK_COLON && __ldg(cur.kinds + rb - 1) == TK_SEMI) {
                    // Verify single unnamed bitfield (no other ';' inside `{ ... }`)
                    bool single_bf = true;
                    for (uint32_t q = ps + 6; q + 1 < rb; q++) {
                        uint8_t qk = __ldg(cur.kinds + q);
                        if (qk == TK_LPAREN || qk == TK_LBRACE) {
                            uint32_t m = __ldg(dm + q);
                            if (m != UINT32_MAX && m < rb) { q = m; continue; }
                        }
                        if (qk == TK_SEMI) { single_bf = false; break; }
                    }
                    if (single_bf) { out_val = 0; return memo_store(true, 0, 0); }
                }
            }
        }
        // Single O(top-level tokens) scan for `?:`, `||`, `&&` using O(1) d_match jumps!
        uint32_t qpos = UINT32_MAX, cpos = UINT32_MAX;
        uint32_t first_lor = UINT32_MAX, first_land = UINT32_MAX;
        {
            int pd = 0, bd = 0, sd = 0, qd = 0;
            for (uint32_t p = s; p < e; p++) {
                uint8_t k = __ldg(cur.kinds + p);
                if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                    if (dm) {
                        uint32_t m = __ldg(dm + p);
                        if (m != UINT32_MAX && m < e) { p = m; continue; }
                    }
                    if (k == TK_LPAREN) pd++; else if (k == TK_LBRACE) bd++; else sd++;
                } else if (k == TK_RPAREN) pd--;
                else if (k == TK_RBRACE) bd--;
                else if (k == TK_RBRACK) sd--;
                else if (pd == 0 && bd == 0 && sd == 0) {
                    if (k == TK_COMMA) return memo_store(false, 0, 0);
                    if (k == TK_QUEST) { if (qd == 0 && qpos == UINT32_MAX) qpos = p; qd++; }
                    else if (k == TK_COLON && qd > 0) { qd--; if (qd == 0 && cpos == UINT32_MAX) cpos = p; }
                    else if (k == TK_LOR && first_lor == UINT32_MAX) first_lor = p;
                    else if (k == TK_LAND && first_land == UINT32_MAX) first_land = p;
                }
            }
        }
        // 1. Top-level ternary `C ? T : F` (ITERATIVE loop + try_eval_fast_const avoids 24-deep ABI recursion on Linux REQUIRED_MASK_BIT_SET!)
        if (qpos != UINT32_MAX && cpos != UINT32_MAX) {
            uint32_t ts = s, te = e, tq = qpos, tc = cpos;
            for (int t_iter = 0; t_iter < 48; t_iter++) {
                int64_t cv = 0;
                int fr = try_eval_fast_const(ts, tq, cv);
                if (fr == 0) return memo_store(false, 0, 0);
                if (fr < 0 && !is_range_pure_const(ts, tq, cv, pdep + 1)) return memo_store(false, 0, 0);
                if (cv != 0) {
                    if (tq + 1 == tc) { out_val = arm_value(s, e, cv); return memo_store(true, out_val, 0); }
                    ts = tq + 1; te = tc;
                } else {
                    ts = tc + 1;
                }
                peel_outer_parens(ts, te);
                tq = UINT32_MAX; tc = UINT32_MAX;
                int pd = 0, bd = 0, sd = 0, qd = 0;
                for (uint32_t p = ts; p < te; p++) {
                    uint8_t k = __ldg(cur.kinds + p);
                    if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                        if (dm) { uint32_t m = __ldg(dm + p); if (m != UINT32_MAX && m < te) { p = m; continue; } }
                        if (k == TK_LPAREN) pd++; else if (k == TK_LBRACE) bd++; else sd++;
                    } else if (k == TK_RPAREN) pd--;
                    else if (k == TK_RBRACE) bd--;
                    else if (k == TK_RBRACK) sd--;
                    else if (pd == 0 && bd == 0 && sd == 0) {
                        if (k == TK_QUEST) { if (qd == 0 && tq == UINT32_MAX) tq = p; qd++; }
                        else if (k == TK_COLON && qd > 0) { qd--; if (qd == 0 && tc == UINT32_MAX) tc = p; }
                    }
                }
                if (tq == UINT32_MAX || tc == UINT32_MAX) {
                    int fr2 = try_eval_fast_const(ts, te, out_val);
                    if (fr2 == 1) { out_val = arm_value(s, e, out_val); return memo_store(true, out_val, 0); }
                    if (fr2 == 0) return memo_store(false, 0, 0);
                    bool ok = is_range_pure_const(ts, te, out_val, pdep + 1);
                    if (ok) out_val = arm_value(s, e, out_val);
                    return memo_store(ok, out_val, 0);
                }
            }
            return memo_store(false, 0, 0);
        }
        // 2. Top-level `||` short-circuit (ITERATIVE O(N) with O(1) d_match jumps!)
        if (first_lor != UINT32_MAX) {
            uint32_t seg_s = s;
            uint32_t p = first_lor;
            int pd = 0, bd = 0, sd = 0;
            while (true) {
                int64_t sv = 0;
                if (!is_range_pure_const(seg_s, p, sv, pdep + 1)) return memo_store(false, 0, 0);
                if (sv != 0) { out_val = 1; return memo_store(true, 1, 1); }
                if (p >= e) { out_val = 0; return memo_store(true, 0, 1); }
                seg_s = p + 1;
                p = seg_s;
                while (p < e) {
                    uint8_t k = __ldg(cur.kinds + p);
                    if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                        if (dm) { uint32_t m = __ldg(dm + p); if (m != UINT32_MAX && m < e) { p = m + 1; continue; } }
                        if (k == TK_LPAREN) pd++; else if (k == TK_LBRACE) bd++; else sd++;
                    } else if (k == TK_RPAREN) pd--;
                    else if (k == TK_RBRACE) bd--;
                    else if (k == TK_RBRACK) sd--;
                    else if (pd == 0 && bd == 0 && sd == 0 && k == TK_LOR) break;
                    p++;
                }
            }
        }
        // 3. Top-level `&&` short-circuit (ITERATIVE O(N) with O(1) d_match jumps!)
        if (first_land != UINT32_MAX) {
            uint32_t seg_s = s;
            uint32_t p = first_land;
            int pd = 0, bd = 0, sd = 0;
            while (true) {
                int64_t sv = 0;
                if (!is_range_pure_const(seg_s, p, sv, pdep + 1)) return memo_store(false, 0, 0);
                if (sv == 0) { out_val = 0; return memo_store(true, 0, 1); }
                if (p >= e) { out_val = 1; return memo_store(true, 1, 1); }
                seg_s = p + 1;
                p = seg_s;
                while (p < e) {
                    uint8_t k = __ldg(cur.kinds + p);
                    if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                        if (dm) { uint32_t m = __ldg(dm + p); if (m != UINT32_MAX && m < e) { p = m + 1; continue; } }
                        if (k == TK_LPAREN) pd++; else if (k == TK_LBRACE) bd++; else sd++;
                    } else if (k == TK_RPAREN) pd--;
                    else if (k == TK_RBRACE) bd--;
                    else if (k == TK_RBRACK) sd--;
                    else if (pd == 0 && bd == 0 && sd == 0 && k == TK_LAND) break;
                    p++;
                }
            }
        }
        // Fast zero-ABI-call iterative Shunting-Yard evaluator (handles >95% of pure integer clauses in ~120 cycles!)
        {
            int fr = try_eval_fast_const(s, e, out_val);
            if (fr == 1) return memo_store(true, out_val, 0);
            if (fr == 0) return memo_store(false, 0, 0);
        }
        // Quick purity scan across [s, e) (fallback for sizeof / casts / __builtin_* / const-return helpers)
        for (uint32_t p = s; p < e; p++) {
            uint8_t k = __ldg(cur.kinds + p);
            if (k == TK_STR || k == TK_FLOAT || k == TK_INC || k == TK_DEC ||
                (k >= TK_ASSIGN && k <= TK_OR_ASSIGN) || k == TK_COMMA ||
                k == TK_LBRACE || k == TK_RBRACE || k == TK_ARROW || k == TK_DOT ||
                k == TK_LBRACK || k == TK_RBRACK || k == TK_GENERIC || k == TK_ASM) {
                return memo_store(false, 0, 0);
            }
            if (k == TK_SIZEOF || k == TK_ALIGNOF || k == TK_BUILTIN_OFFSETOF ||
                k == TK_BUILTIN_TYPES_COMPAT || k == TK_BUILTIN_CONSTANT_P) {
                if (p + 1 < e && __ldg(cur.kinds + p + 1) == TK_LPAREN) {
                    if (dm) {
                        uint32_t m = __ldg(dm + p + 1);
                        if (m != UINT32_MAX && m < e) { p = m; continue; }
                    }
                    int d = 1; p += 2;
                    while (p < e && d > 0) {
                        if (cur.kinds[p] == TK_LPAREN) d++;
                        else if (cur.kinds[p] == TK_RPAREN) d--;
                        p++;
                    }
                    p--;
                    continue;
                }
                return memo_store(false, 0, 0);
            }
            if (k == TK_BUILTIN_EXPECT && p + 1 < e && cur.kinds[p + 1] == TK_LPAREN) {
                // Allow `__builtin_expect(const_expr, 0/1)` by scanning its balanced args (allowing top-level comma inside)!
                int d = 1; uint32_t q = p + 2;
                uint32_t comma_at = UINT32_MAX;
                while (q < e && d > 0) {
                    if (cur.kinds[q] == TK_LPAREN) d++;
                    else if (cur.kinds[q] == TK_RPAREN) d--;
                    else if (cur.kinds[q] == TK_COMMA && d == 1 && comma_at == UINT32_MAX) comma_at = q;
                    q++;
                }
                if (d == 0 && comma_at != UINT32_MAX) {
                    int64_t tmp1 = 0, tmp2 = 0;
                    if (is_range_pure_const(p + 2, comma_at, tmp1) && is_range_pure_const(comma_at + 1, q - 1, tmp2)) {
                        p = q - 1;
                        continue;
                    }
                }
                return false;
            }
            if (k == TK_IDENT) {
                uint64_t h = cur.vals[p];
                const char* nm = cur.src + cur.offs[p];
                uint32_t nl = cur.lens[p];
                int32_t li = find_local(h, nm, nl);
                if (li >= 0) {
                    if (sc->locals[li].kind == 3 || sc->locals[li].kind == 2 ||
                        (sc->locals[li].kind == 0 && sc->locals[li].known_kind == 1)) continue; // local enumval/typedef/known const
                    return false; // local variable!
                }
                int32_t sid = tu_find_sym(*env, cur.src, env->sym_hash, h, nm, nl);
                if (sid >= 0 && (env->syms[sid].kind == SYM_ENUMVAL || env->syms[sid].kind == SYM_TYPEDEF)) continue;
                if (sid >= 0 && env->syms[sid].kind == SYM_FUNC && env->syms[sid].is_inline_asm == 2 &&
                    p + 1 < e && cur.kinds[p + 1] == TK_LPAREN) {
                    // Constant-return `static inline` helper (e.g. `pgtable_l5_enabled()`, `folio_test_hugetlb(f)`)!
                    // Verify args have no side effects (`=`, `++`, `--`, calls)!
                    int d = 1; uint32_t q = p + 2; bool safe = true;
                    while (q < e && d > 0) {
                        uint8_t ak = cur.kinds[q];
                        if (ak == TK_INC || ak == TK_DEC || ak == TK_ASM || ak == TK_LBRACE ||
                            (ak >= TK_ASSIGN && ak <= TK_OR_ASSIGN)) { safe = false; break; }
                        if (ak == TK_IDENT && q + 1 < e && cur.kinds[q + 1] == TK_LPAREN) {
                            int32_t asid = tu_find_sym(*env, cur.src, env->sym_hash, cur.vals[q], cur.src + cur.offs[q], cur.lens[q]);
                            if (asid < 0 || env->syms[asid].is_inline_asm != 2) { safe = false; break; }
                        }
                        if (ak == TK_LPAREN) d++; else if (ak == TK_RPAREN) d--;
                        q++;
                    }
                    if (safe && d == 0) { p = q - 1; continue; }
                }
                return false; // global variable, function, or unknown!
            }
            if (k == TK_LPAREN && p + 1 < e) {
                // Allow casts `(type)` and parenthesized expressions; disallow function calls `)(`
                if (p > s && (cur.kinds[p - 1] == TK_RPAREN)) return false;
            }
            // `(type) &x` is the address of x under a cast, not a bitwise and: never a constant. (With x a known
            // constant 0 the evaluator below would otherwise read it as `(...) & 0`.)
            if (k == TK_AMP && p > s && amp_follows_cast(s, p)) return false;
            // Disallow unary deref `*x` or address-of `&x` (heuristic: `*` after unary/open, `&` after unary/open)
            if ((k == TK_STAR || k == TK_AMP) && (p == s || cur.kinds[p - 1] == TK_LPAREN ||
                cur.kinds[p - 1] == TK_QUEST || cur.kinds[p - 1] == TK_COLON)) {
                // Could be pointer cast `(int*)` -> check if followed by `)` or `*`
                if (k == TK_STAR && p + 1 < e && (cur.kinds[p + 1] == TK_RPAREN || cur.kinds[p + 1] == TK_STAR ||
                    cur.kinds[p + 1] == TK_CONST || cur.kinds[p + 1] == TK_VOLATILE || cur.kinds[p + 1] == TK_RESTRICT)) {
                    continue;
                }
                return false;
            }
        }
        // Evaluate using ConstEval on [s, e) with local variable visibility for sizeof(*(ptr))!
        TokCursor ec{cur.ts, s, e, cur.dscr};
        LocalTypedefTable lt = get_ltabs();
        ConstEval ev{ec, *env, 0, &lt};
        out_val = ev.eval_cond();
        bool ok = (ec.pos == e && !ev.failed);
        return memo_store(ok, out_val, 0);
    }

    // Helper: check if token range [a, b) may have runtime side effects
    __device__ __noinline__ bool range_may_have_se(uint32_t a, uint32_t b) {
        for (uint32_t p = a; p < b; p++) {
            uint8_t k = cur.kinds[p];
            if (k == TK_INC || k == TK_DEC || k == TK_ASM || k == TK_LBRACE ||
                (k >= TK_ASSIGN && k <= TK_OR_ASSIGN)) return true;
            if (k == TK_IDENT && p + 1 < b && cur.kinds[p + 1] == TK_LPAREN) {
                int32_t sid = tu_find_sym(*env, cur.src, env->sym_hash, cur.vals[p], cur.src + cur.offs[p], cur.lens[p]);
                if (sid < 0 || (env->syms[sid].is_inline_asm != 2 && env->syms[sid].is_inline_asm != 3)) return true;
            }
        }
        return false;
    }

    // Short-circuit constant-boolean evaluator for `if (cond)` dead-branch elimination:
    // Handles `0 && runtime()`, `runtime() && 0`, `1 || runtime()`, `runtime() || 1`,
    // `likely(0 && ...)`, `flags & 0`, `!1`, and constant-return `static inline`!
    // If `out_has_se` is non-null, sets `*out_has_se = true` when a runtime operand must still
    // be evaluated for side effects before taking the known constant branch!
    __device__ __noinline__ bool is_range_const_bool(uint32_t s, uint32_t e, int64_t& out_val, int bdep = 0, bool* out_has_se = nullptr) {
        ConstProfGuard _pg(prof);
        if (bdep > 48 || s >= e || e - s > 16384) return false;
        uint32_t orig_s = s, orig_e = e;
        if (orig_e - orig_s >= 6u) {
            const ConstMemoEntry& me = sc->const_memo[memo_idx(orig_s, orig_e)];
            if (me.epoch == const_memo_epoch && me.s == orig_s && me.e == orig_e) {
                if (me.status == 1u || me.status == 3u) { out_val = me.val; return true; }
                if (me.status == 4u) {
                    if (out_has_se) { *out_has_se = true; out_val = me.val; return true; }
                    return false;
                }
                if (me.status == 5u) return false;
                if (me.status == 6u && !out_has_se) return false;
            }
        }
        // O(1) fast path / fast reject for 1-token expressions
        if (e - s == 1) {
            uint8_t k0 = __ldg(cur.kinds + s);
            if (k0 == TK_INT || k0 == TK_CHAR) { out_val = (int64_t)__ldg(cur.vals + s); return true; }
            if (k0 == TK_IDENT) {
                int32_t li = find_local(__ldg(cur.vals + s), cur.src + __ldg(cur.offs + s), __ldg(cur.lens + s));
                if (li >= 0) {
                    if (sc->locals[li].kind == 0 && sc->locals[li].known_kind == 1) { out_val = sc->locals[li].enum_val; return true; }
                    if (sc->locals[li].kind == 3) { out_val = sc->locals[li].enum_val; return true; }
                    return false;
                }
                int32_t sid = tu_find_sym(*env, cur.src, env->sym_hash, __ldg(cur.vals + s), cur.src + __ldg(cur.offs + s), __ldg(cur.lens + s));
                if (sid >= 0 && env->syms[sid].kind == SYM_ENUMVAL) { out_val = env->syms[sid].val; return true; }
                return false;
            }
            return false;
        }
        // O(1) peel wrapping parentheses `( ... )` using d_match!
        peel_outer_parens(s, e);
        // `sizeof v`, `sizeof *p` without parentheses, v and p locals (`memcpy(&v, q, sizeof v)` is then a load, not a call)
        if ((e - s == 2u || (e - s == 3u && __ldg(cur.kinds + s + 1u) == TK_STAR)) && __ldg(cur.kinds + s) == TK_SIZEOF && __ldg(cur.kinds + e - 1u) == TK_IDENT) {
            const int32_t li = find_local(__ldg(cur.vals + e - 1u), cur.src + __ldg(cur.offs + e - 1u), __ldg(cur.lens + e - 1u));
            if (li >= 0 && sc->locals[li].kind == 0) {
                uint32_t t = sc->locals[li].type_id;
                if (e - s == 3u) t = env->types[t].kind == TY_PTR ? env->types[t].base : UINT32_MAX;
                if (t < env->max_types && env->types[t].size > 0 && env->types[t].kind != TY_VOID && env->types[t].kind != TY_FUNC) { out_val = (int64_t)env->types[t].size; return true; }
            }
        }
        if (e - s == 1) {
            uint8_t k0 = __ldg(cur.kinds + s);
            if (k0 == TK_INT || k0 == TK_CHAR) { out_val = (int64_t)__ldg(cur.vals + s); return true; }
            if (k0 == TK_IDENT) {
                int32_t li = find_local(__ldg(cur.vals + s), cur.src + __ldg(cur.offs + s), __ldg(cur.lens + s));
                if (li >= 0) {
                    if (sc->locals[li].kind == 0 && sc->locals[li].known_kind == 1) { out_val = sc->locals[li].enum_val; return true; }
                    if (sc->locals[li].kind == 3) { out_val = sc->locals[li].enum_val; return true; }
                    return false;
                }
                int32_t sid = tu_find_sym(*env, cur.src, env->sym_hash, __ldg(cur.vals + s), cur.src + __ldg(cur.offs + s), __ldg(cur.lens + s));
                if (sid >= 0 && env->syms[sid].kind == SYM_ENUMVAL) { out_val = env->syms[sid].val; return true; }
                return false;
            }
            return false;
        }
        // is_b: the value is 0 or 1 and an int (`a || b`), so that the code generator may use it without knowing the type
        auto memo_bstore = [&](bool ok, int64_t v, bool has_se_flag, bool pure_bool, bool is_b = true) -> bool {
            if (orig_e - orig_s >= 6u) {
                uint32_t mi = memo_idx(orig_s, orig_e);
                const ConstMemoEntry& cur_m = sc->const_memo[mi];
                // Never downgrade an existing pure_true entry for the same range!
                if (!(cur_m.epoch == const_memo_epoch && cur_m.s == orig_s && cur_m.e == orig_e && cur_m.status == 1u)) {
                    uint8_t st = ok ? (has_se_flag ? 4u : (pure_bool ? 1u : 3u)) : (out_has_se ? 5u : 6u);
                    if (st != 0u) sc->const_memo[mi] = {orig_s, orig_e, const_memo_epoch, st, (pure_bool && is_b) ? (uint8_t)1u : (uint8_t)0u, 0u, v};
                }
            }
            if ((s != orig_s || e != orig_e) && e - s >= 6u) {
                uint32_t mi = memo_idx(s, e);
                const ConstMemoEntry& cur_m = sc->const_memo[mi];
                if (!(cur_m.epoch == const_memo_epoch && cur_m.s == s && cur_m.e == e && cur_m.status == 1u)) {
                    uint8_t st = ok ? (has_se_flag ? 4u : (pure_bool ? 1u : 3u)) : (out_has_se ? 5u : 6u);
                    if (st != 0u) sc->const_memo[mi] = {s, e, const_memo_epoch, st, (pure_bool && is_b) ? (uint8_t)1u : (uint8_t)0u, 0u, v};
                }
            }
            return ok;
        };
        const uint32_t* dm = cur.ts->d_match;
        // O(1) Fast-path for `__builtin_constant_p(arg)` (avoids full ConstEval on Linux `cpu_feature_enabled` / `static_cpu_has`!)
        if (dm && s + 3 < e && __ldg(cur.kinds + s) == TK_BUILTIN_CONSTANT_P &&
            __ldg(cur.kinds + s + 1) == TK_LPAREN && __ldg(dm + s + 1) == e - 1) {
            int64_t dummy = 0;
            out_val = is_range_pure_const(s + 2, e - 1, dummy, bdep + 1) ? 1 : 0;
            return memo_bstore(true, out_val, false, true);
        }
        // Unwrap `__builtin_expect(inner, expected)` using O(1) d_match jumps!
        if (s + 3 < e && __ldg(cur.kinds + s) == TK_BUILTIN_EXPECT && __ldg(cur.kinds + s + 1) == TK_LPAREN && __ldg(cur.kinds + e - 1) == TK_RPAREN) {
            if (!dm || __ldg(dm + s + 1) == e - 1) {
                uint32_t comma_at = UINT32_MAX;
                int d = 0;
                for (uint32_t p = s + 2; p < e - 1; p++) {
                    uint8_t k = __ldg(cur.kinds + p);
                    if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                        if (dm) { uint32_t m = __ldg(dm + p); if (m != UINT32_MAX && m < e - 1) { p = m; continue; } }
                        d++;
                    } else if (k == TK_RPAREN || k == TK_RBRACE || k == TK_RBRACK) d--;
                    else if (k == TK_COMMA && d == 0) { comma_at = p; break; }
                }
                if (comma_at != UINT32_MAX) {
                    bool se = false;
                    bool ok = is_range_const_bool(s + 2, comma_at, out_val, bdep + 1, out_has_se ? &se : nullptr);
                    if (ok && out_has_se && se) *out_has_se = true;
                    return memo_bstore(ok, out_val, se, false);
                }
            }
        }
        // SINGLE O(top-level tokens) scan using O(1) d_match jumps over `(...)`, `{...}`, `[...]`!
        uint32_t qpos = UINT32_MAX, cpos = UINT32_MAX;
        uint32_t first_lor = UINT32_MAX, first_land = UINT32_MAX, first_amp = UINT32_MAX;
        bool has_or_xor = false, has_bin_after_s = false, has_impure = false, has_meta_kw = false;
        {
            int pd = 0, bd = 0, sd = 0, qd = 0;
            for (uint32_t p = s; p < e; p++) {
                uint8_t k = __ldg(cur.kinds + p);
                if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                    if (k != TK_LPAREN && pd == 0) has_impure = true;
                    if (dm) {
                        uint32_t m = __ldg(dm + p);
                        if (m != UINT32_MAX && m < e) { p = m; continue; }
                    }
                    if (k == TK_LPAREN) pd++; else if (k == TK_LBRACE) bd++; else sd++;
                    continue;
                }
                if (k == TK_RPAREN) { pd--; continue; }
                if (k == TK_RBRACE) { bd--; continue; }
                if (k == TK_RBRACK) { sd--; continue; }
                if (k == TK_SIZEOF || k == TK_ALIGNOF || k == TK_BUILTIN_OFFSETOF ||
                    k == TK_BUILTIN_TYPES_COMPAT || k == TK_BUILTIN_CONSTANT_P || k == TK_BUILTIN_EXPECT) {
                    has_meta_kw = true;
                } else if (k == TK_INC || k == TK_DEC || (k >= TK_ASSIGN && k <= TK_OR_ASSIGN) || k == TK_ASM) {
                    has_impure = true;
                } else if (pd == 0 && (k == TK_ARROW || k == TK_DOT || k == TK_STR || k == TK_GENERIC)) {
                    has_impure = true;
                }
                if (pd == 0 && bd == 0 && sd == 0) {
                    if (k == TK_COMMA) return memo_bstore(false, 0, false, false);
                    if (k == TK_QUEST) { if (qd == 0 && qpos == UINT32_MAX) qpos = p; qd++; }
                    else if (k == TK_COLON && qd > 0) { qd--; if (qd == 0 && cpos == UINT32_MAX) cpos = p; }
                    else if (k == TK_LOR && first_lor == UINT32_MAX) first_lor = p;
                    else if (k == TK_LAND && first_land == UINT32_MAX) first_land = p;
                    else if (k == TK_PIPE || k == TK_CARET) { has_or_xor = true; if (p > s) has_bin_after_s = true; }
                    else if (k == TK_AMP && p > s) {
                        uint8_t pk = __ldg(cur.kinds + p - 1);
                        if (pk == TK_IDENT || pk == TK_INT || pk == TK_CHAR || pk == TK_RPAREN ||
                            pk == TK_RBRACK || pk == TK_RBRACE || pk == TK_INC || pk == TK_DEC) {
                            if (first_amp == UINT32_MAX) first_amp = p;
                            has_bin_after_s = true;
                        }
                    } else if (p > s && (k == TK_EQ || k == TK_NE || k == TK_LT || k == TK_LE || k == TK_GT || k == TK_GE ||
                                         k == TK_SHL || k == TK_SHR || k == TK_PLUS || k == TK_MINUS ||
                                         k == TK_STAR || k == TK_SLASH || k == TK_PERCENT ||
                                         (k >= TK_ASSIGN && k <= TK_OR_ASSIGN))) {
                        has_bin_after_s = true;
                    }
                }
            }
        }
        // 1. Ternary `C ? T : F` (lowest precedence after comma)
        if (qpos != UINT32_MAX && cpos != UINT32_MAX) {
            int64_t cv = 0; bool cse = false;
            if (is_range_const_bool(s, qpos, cv, bdep + 1, out_has_se ? &cse : nullptr)) {
                if (cv != 0) {
                    if (qpos + 1 == cpos) { if (out_has_se && cse) *out_has_se = true; out_val = arm_value(s, e, cv); return memo_bstore(true, out_val, cse, false); }
                    bool tse = false;
                    if (is_range_const_bool(qpos + 1, cpos, out_val, bdep + 1, out_has_se ? &tse : nullptr)) {
                        if (out_has_se && (cse || tse)) *out_has_se = true;
                        out_val = arm_value(s, e, out_val);
                        return memo_bstore(true, out_val, cse || tse, false);
                    }
                } else {
                    bool fse = false;
                    if (is_range_const_bool(cpos + 1, e, out_val, bdep + 1, out_has_se ? &fse : nullptr)) {
                        if (out_has_se && (cse || fse)) *out_has_se = true;
                        out_val = arm_value(s, e, out_val);
                        return memo_bstore(true, out_val, cse || fse, false);
                    }
                }
            }
            return memo_bstore(false, 0, false, false);
        }
        // 2. Logical OR `||` (ITERATIVE O(N) with O(1) d_match jumps!)
        if (first_lor != UINT32_MAX) {
            uint32_t seg_s = s, p = first_lor;
            bool all_const = true, any_se = false;
            bool is_kern = is_kernel_model();
            int pd = 0, bd = 0, sd = 0;
            while (true) {
                int64_t sv = 0; bool sse = false;
                bool try_seg = all_const || is_kern || (p - seg_s <= 4u);
                if (try_seg && is_range_const_bool(seg_s, p, sv, bdep + 1, out_has_se ? &sse : nullptr)) {
                    if (sse) any_se = true;
                    if (sv != 0) {
                        if (all_const || out_has_se || !any_se) {
                            if (out_has_se && any_se) *out_has_se = true;
                            out_val = 1;
                            return memo_bstore(true, 1, any_se, all_const && !any_se);
                        }
                        return memo_bstore(false, 0, false, false);
                    }
                } else {
                    all_const = false;
                    if (!any_se && range_may_have_se(seg_s, p)) any_se = true;
                    if (any_se && !out_has_se) return memo_bstore(false, 0, false, false);
                }
                if (p >= e) {
                    if (all_const) {
                        if (out_has_se && any_se) *out_has_se = true;
                        out_val = 0;
                        return memo_bstore(true, 0, any_se, !any_se);
                    }
                    return memo_bstore(false, 0, false, false);
                }
                seg_s = p + 1; p = seg_s;
                while (p < e) {
                    uint8_t k = __ldg(cur.kinds + p);
                    if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                        if (dm) { uint32_t m = __ldg(dm + p); if (m != UINT32_MAX && m < e) { p = m + 1; continue; } }
                        if (k == TK_LPAREN) pd++; else if (k == TK_LBRACE) bd++; else sd++;
                    } else if (k == TK_RPAREN) pd--;
                    else if (k == TK_RBRACE) bd--;
                    else if (k == TK_RBRACK) sd--;
                    else if (pd == 0 && bd == 0 && sd == 0 && k == TK_LOR) break;
                    p++;
                }
            }
        }
        // 3. Logical AND `&&` (ITERATIVE O(N) with O(1) d_match jumps!)
        if (first_land != UINT32_MAX) {
            uint32_t seg_s = s, p = first_land;
            bool all_const = true, any_se = false;
            bool is_kern = is_kernel_model();
            int pd = 0, bd = 0, sd = 0;
            while (true) {
                int64_t sv = 0; bool sse = false;
                bool try_seg = all_const || is_kern || (p - seg_s <= 4u);
                if (try_seg && is_range_const_bool(seg_s, p, sv, bdep + 1, out_has_se ? &sse : nullptr)) {
                    if (sse) any_se = true;
                    if (sv == 0) {
                        if (all_const || out_has_se || !any_se) {
                            if (out_has_se && any_se) *out_has_se = true;
                            out_val = 0;
                            return memo_bstore(true, 0, any_se, all_const && !any_se);
                        }
                        return memo_bstore(false, 0, false, false);
                    }
                } else {
                    all_const = false;
                    if (!any_se && range_may_have_se(seg_s, p)) any_se = true;
                    if (any_se && !out_has_se) return memo_bstore(false, 0, false, false);
                }
                if (p >= e) {
                    if (all_const) {
                        if (out_has_se && any_se) *out_has_se = true;
                        out_val = 1;
                        return memo_bstore(true, 1, any_se, !any_se);
                    }
                    return memo_bstore(false, 0, false, false);
                }
                seg_s = p + 1; p = seg_s;
                while (p < e) {
                    uint8_t k = __ldg(cur.kinds + p);
                    if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                        if (dm) { uint32_t m = __ldg(dm + p); if (m != UINT32_MAX && m < e) { p = m + 1; continue; } }
                        if (k == TK_LPAREN) pd++; else if (k == TK_LBRACE) bd++; else sd++;
                    } else if (k == TK_RPAREN) pd--;
                    else if (k == TK_RBRACE) bd--;
                    else if (k == TK_RBRACK) sd--;
                    else if (pd == 0 && bd == 0 && sd == 0 && k == TK_LAND) break;
                    p++;
                }
            }
        }
        // 4. Bitwise `& 0` (only when no lower-precedence `|` or `^`)
        if (first_amp != UINT32_MAX && !has_or_xor) {
            int pd = 0, bd = 0, sd = 0;
            for (uint32_t p = first_amp; p < e; p++) {
                uint8_t k = __ldg(cur.kinds + p);
                if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                    if (dm) { uint32_t m = __ldg(dm + p); if (m != UINT32_MAX && m < e) { p = m; continue; } }
                    if (k == TK_LPAREN) pd++; else if (k == TK_LBRACE) bd++; else sd++;
                } else if (k == TK_RPAREN) pd--;
                else if (k == TK_RBRACE) bd--;
                else if (k == TK_RBRACK) sd--;
                else if (pd == 0 && bd == 0 && sd == 0 && k == TK_AMP && p > s) {
                    uint8_t pk = __ldg(cur.kinds + p - 1);
                    if (pk != TK_IDENT && pk != TK_INT && pk != TK_CHAR && pk != TK_RPAREN &&
                        pk != TK_RBRACK && pk != TK_RBRACE && pk != TK_INC && pk != TK_DEC) continue;
                    if (pk == TK_RPAREN && amp_follows_cast(s, p)) continue;   // `(type) &x`: an address, not `... & x`
                    int64_t v = 0;
                    if (is_range_pure_const(p + 1, e, v) && v == 0) {
                        bool lhs_se = range_may_have_se(s, p);
                        if (!lhs_se || out_has_se) { if (out_has_se && lhs_se) *out_has_se = true; out_val = 0; return memo_bstore(true, 0, lhs_se, false); }
                    }
                    if (is_range_pure_const(s, p, v) && v == 0) {
                        bool rhs_se = range_may_have_se(p + 1, e);
                        if (!rhs_se || out_has_se) { if (out_has_se && rhs_se) *out_has_se = true; out_val = 0; return memo_bstore(true, 0, rhs_se, false); }
                    }
                }
            }
        }
        // 5. Unary `!expr` (only when NO top-level binary operator splits the expression)
        if (s + 1 < e && __ldg(cur.kinds + s) == TK_BANG && !has_bin_after_s) {
            int64_t iv = 0; bool ise = false;
            if (is_range_const_bool(s + 1, e, iv, bdep + 1, out_has_se ? &ise : nullptr)) {
                if (out_has_se && ise) *out_has_se = true;
                out_val = (iv == 0) ? 1 : 0;
                return memo_bstore(true, out_val, ise, false);
            }
        }
        // Fast reject: if an impure token (`->`, `.`, `[`, `{`, `=`, `++`, etc.) was seen at top level and no `sizeof`/`__builtin_*` wraps it!
        if (has_impure && !has_meta_kw) return memo_bstore(false, 0, false, false);
        if (!has_impure && !has_meta_kw) {
            int fr = try_eval_fast_const(s, e, out_val);
            if (fr == 1) return memo_bstore(true, out_val, false, true, false);
            if (fr == 0) return memo_bstore(false, 0, false, false);
        }
        bool ok = is_range_pure_const(s, e, out_val);
        if (!ok) return memo_bstore(false, 0, false, false);
        return true;
    }

    // Check if a dead-branch token range contains a C statement label (`ident:`) that a `goto` might target
    // (e.g. Linux 6.12 `scoped_guard`: `if (0) { __UNIQUE_ID_label: break; } else { ... }`)!
    __device__ __noinline__ bool inl5_arg_has_arith(uint32_t s, uint32_t e) const {
        for (uint32_t p = s; p < e; p++) {
            const uint8_t k = cur.kinds[p];
            if (k == TK_PLUS || k == TK_MINUS || k == TK_LBRACK) return true;
        }
        return false;
    }
    __device__ __noinline__ bool range_has_label(uint32_t s, uint32_t e) const {
        int pd = 0;
        for (uint32_t p = s; p + 1 < e; p++) {
            uint8_t k = cur.kinds[p];
            if (k == TK_LPAREN) pd++;
            else if (k == TK_RPAREN) { if (pd > 0) pd--; }
            else if (pd == 0 && k == TK_IDENT && cur.kinds[p + 1] == TK_COLON) {
                if (p == s) return true;
                uint8_t prev = cur.kinds[p - 1];
                if (prev == TK_LBRACE || prev == TK_SEMI || prev == TK_RBRACE ||
                    prev == TK_COLON || prev == TK_RPAREN || prev == TK_ELSE) {
                    return true;
                }
            }
        }
        return false;
    }

    // Skip one balanced C statement (for dead-branch elimination on constant `if (0)` / `if (1)`)!
    // Does [s, e) hold a case label of the switch around it (not one of a switch inside)? Then a jump may come in.
    __device__ __noinline__ bool range_has_own_case(uint32_t s, uint32_t e) const {
        for (uint32_t p = s; p < e; p++) {
            const uint8_t k = cur.kinds[p];
            if (k == TK_CASE || (k == TK_DEFAULT && p + 1u < e && cur.kinds[p + 1u] == TK_COLON && !(p > s && cur.kinds[p - 1u] == TK_COMMA))) return true;
            if (k != TK_SWITCH) continue;
            TokCursor sw = cur; sw.pos = p + 1u; sw.end = e;
            sw.skip_balanced(TK_LPAREN, TK_RPAREN);
            if (sw.pos < e && cur.kinds[sw.pos] == TK_LBRACE && cur.ts->d_match[sw.pos] != UINT32_MAX && cur.ts->d_match[sw.pos] < e) p = cur.ts->d_match[sw.pos];
            else return true;   // (a switch without braces: say yes)
        }
        return false;
    }
    __device__ __forceinline__ bool range_is_entered(uint32_t s, uint32_t e) const {
        return range_has_label(s, e) || (switch_depth > 0u && range_has_own_case(s, e));
    }
    // A case value, converted to the (promoted) type of the controlling expression, as the switch value is held in RAX
    __device__ __forceinline__ int64_t sw_case_conv(uint32_t tid, int64_t v) const {
        if (const uint32_t w = ty_bf_prec(env->types[tid])) { const uint32_t sh = 64u - w; return env->types[tid].is_unsigned ? (int64_t)(((uint64_t)v << sh) >> sh) : (int64_t)((uint64_t)v << sh) >> sh; }
        const TypeRec& t = env->types[tid];
        if (t.size == 4u) return t.is_unsigned ? (int64_t)(uint32_t)v : (int64_t)(int32_t)v;
        return v;
    }
    // -fprofile-use: the odds of a jump taken by some of the cases in front of it, from their weights (0: not known)
    __device__ __noinline__ float sw_sum(const SwitchCaseRec* cs, uint32_t lo, uint32_t hi) const {
        float s = 0.0f;
        for (uint32_t i = lo; i < hi; i++) if (cs[i].w > 1u && (i + 1u >= hi || cs[i + 1u].target_pos != cs[i].target_pos)) s += exp2f((float)cs[i].w * 0.25f - 0.5f);
        return s;
    }
    __device__ __noinline__ void sw_odds(uint32_t j, float yes, float no) {
        if (yes == 0.0f || no == 0.0f) { a.mark_odds(j, yes != 0.0f ? 255u : no != 0.0f ? 1u : 0u); return; }
        const float z = 128.5f + 10.0f * logf(yes / no);
        a.mark_odds(j, (uint32_t)(z < 2.0f ? 2.0f : z > 254.0f ? 254.0f : z));
    }
    // One comparison (or range check) and jump per recorded case, RAX = the switch value
    __device__ __noinline__ void sw_case_chain(uint32_t from, uint32_t cnt, uint32_t def_w = 0u) {
        const float def = def_w > 1u ? exp2f((float)def_w * 0.25f - 0.5f) : 0.0f;
        for (uint32_t i = from; i < from + cnt; i++) {
            const SwitchCaseRec& cr = sc->cases[i];
            uint8_t cc = CC_E;
            if (cr.span) {   // lo <= x <= lo + span  <=>  x - lo <= span, unsigned
                a.mov_ri64(RCX, (uint64_t)cr.val);
                a.mov_rr64(RDX, RAX);
                a.sub_rr64(RDX, RCX);
                a.mov_ri64(RCX, cr.span);
                a.cmp_rr64(RDX, RCX);
                cc = CC_BE;
            } else if (cr.val >= -2147483648LL && cr.val <= 2147483647LL) {
                a.cmp_ri64(RAX, (int32_t)cr.val);
            } else {
                a.mov_ri64(RCX, (uint64_t)cr.val);
                a.cmp_rr64(RAX, RCX);
            }
            const uint32_t jm = a.jcc_rel32(cc);
            a.patch_branch(jm, cr.target_pos);
            if (cr.w) sw_odds(jm, sw_sum(&cr, 0u, 1u), sw_sum(sc->cases, i + 1u, from + cnt) + def);
        }
    }
    // Records a case of the innermost switch. With the table full, the cases so far get their part of the dispatch here, in the
    // middle of the body, and what matches none of them goes on to the next part.
    __device__ __noinline__ void sw_note_case(const SwitchCaseRec& r) {
        SwitchFrame& sf = sc->switches[switch_depth - 1u];
        if (num_cases >= FC_MAX_CASES) {
            if (in_part() || sf.case_count < 64u) { table_full(); return; }
            const uint32_t over = a.jmp_rel32(), top = a.pos;
            a.patch_branch(sf.dispatch_jmp, top);
            a.mov_rm64(RAX, RBP, sf.expr_slot);
            sw_case_chain(sf.case_start, sf.case_count);
            sf.dispatch_jmp = a.jmp_rel32();
#ifdef GPUCC_ARCH_D_ONLY
            a.f_mark_switch(top);
#endif
            a.patch_branch(over, a.pos);
            num_cases = sf.case_start; sf.case_count = 0u;
            const uint32_t at = a.pos;
            sc->cases[num_cases++] = {r.val, at, r.span, r.w}; sf.case_count++;
            return;
        }
        sc->cases[num_cases++] = r;
        sf.case_count++;
    }
    // At a declaration that control does not reach: does a label or case follow in the rest of its block? Behind it the variable
    // (type, static object) is in scope: `goto out; int z; out: z = 1;`, `break; int z; case 2: z = a;`.
    __device__ __noinline__ bool label_follows_in_block() const {
        int br = 0, pd = 0;
        for (uint32_t p = cur.pos; p + 1 < cur.end; p++) {
            const uint8_t k = cur.kinds[p];
            if (k == TK_EOF) return false;
            if (k == TK_LBRACE) br++;
            else if (k == TK_RBRACE) { if (--br < 0) return false; }
            else if (k == TK_LPAREN) pd++;
            else if (k == TK_RPAREN) { if (pd > 0) pd--; }
            else if (pd) continue;
            else if (k == TK_CASE || k == TK_DEFAULT) return true;
            else if (k == TK_IDENT && cur.kinds[p + 1] == TK_COLON && p > cur.pos) {
                const uint8_t v = cur.kinds[p - 1];
                if (v == TK_LBRACE || v == TK_SEMI || v == TK_RBRACE || v == TK_COLON || v == TK_RPAREN || v == TK_ELSE) return true;
            }
        }
        return false;
    }
    __device__ __noinline__ void skip_dead_stmt(int depth = 0) {
        if (depth > 128) { table_full(); return; }
        if (cur.pos >= cur.end) return;
        uint8_t k = cur.kind();
        if (k == TK_SEMI) { cur.pos++; return; }
        if (k == TK_LBRACE) { cur.skip_balanced(TK_LBRACE, TK_RBRACE); return; }
        if (k == TK_IF) {
            cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            skip_dead_stmt(depth + 1);
            if (cur.match(TK_ELSE)) skip_dead_stmt(depth + 1);
            return;
        }
        if (k == TK_WHILE || k == TK_FOR || k == TK_SWITCH) {
            cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            skip_dead_stmt(depth + 1);
            return;
        }
        if (k == TK_DO) {
            cur.pos++; skip_dead_stmt(depth + 1);
            if (cur.match(TK_WHILE)) cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            cur.match(TK_SEMI);
            return;
        }
        if ((k == TK_IDENT && cur.kind(1) == TK_COLON) || k == TK_DEFAULT) {
            cur.pos += (k == TK_DEFAULT) ? 1 : 2;
            if (k == TK_DEFAULT) cur.match(TK_COLON);
            skip_dead_stmt(depth + 1);
            return;
        }
        if (k == TK_CASE) {
            cur.pos++;
            while (cur.pos < cur.end && cur.kind() != TK_COLON) {
                if (cur.kind() == TK_LPAREN) cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                else cur.pos++;
            }
            cur.match(TK_COLON);
            skip_dead_stmt(depth + 1);
            return;
        }
        // Simple statement: scan to matching ';' at paren/brace/bracket depth 0
        while (cur.pos < cur.end) {
            uint8_t tk = cur.kind();
            if (tk == TK_LPAREN) cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            else if (tk == TK_LBRACE) cur.skip_balanced(TK_LBRACE, TK_RBRACE);
            else if (tk == TK_LBRACK) cur.skip_balanced(TK_LBRACK, TK_RBRACK);
            else if (tk == TK_SEMI) { cur.pos++; break; }
            else if (tk == TK_RBRACE) break;
            else cur.pos++;
        }
    }

    // Skip one balanced expression up to stop token (`,` or `)` or `:`) at depth 0
    __device__ __noinline__ void skip_dead_expr(uint8_t stop1, uint8_t stop2 = TK_EOF) {
        while (cur.pos < cur.end) {
            uint8_t tk = cur.kind();
            if (tk == stop1 || tk == stop2) break;
            if (tk == TK_RPAREN || tk == TK_RBRACE || tk == TK_RBRACK || tk == TK_SEMI) break;
            if (tk == TK_LPAREN) cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            else if (tk == TK_LBRACE) cur.skip_balanced(TK_LBRACE, TK_RBRACE);
            else if (tk == TK_LBRACK) cur.skip_balanced(TK_LBRACK, TK_RBRACK);
            else if (tk == TK_QUEST && stop1 == TK_COLON) {
                // Skip nested ternary `? ... :`
                cur.pos++;
                skip_dead_expr(TK_COLON, TK_EOF);
                cur.match(TK_COLON);
            } else cur.pos++;
        }
    }

    // Find or synthesize an extern function symbol by C-string name (for __builtin_memcpy etc.)
    // Declarations in headers are parsed only if a function names them (k_arch_d_decl_deferred_funcs_lazy). One that is reached in another way
    // still has the type UINT32_MAX, which must never be an index: it is then a function without a prototype.
    __device__ __noinline__ void ensure_fn_type(uint32_t sid, uint32_t ret_t) {
        if (sid >= env->num_syms || env->syms[sid].kind != SYM_FUNC || env->syms[sid].type_id < env->max_types) return;
        TypeRec ft{};
        ft.kind = TY_FUNC; ft.is_complete = 1; ft.size = 8; ft.align = 8; ft.base = ret_t;
        env->syms[sid].type_id = tu_alloc_type(*env, ft);
    }
    __device__ __noinline__ int32_t find_or_add_extern_func(const char* cname, uint32_t clen, uint32_t ret_t) {
        uint64_t h = fnv1a_hash(cname, clen);
        int32_t sid = tu_find_sym(*env, cur.src, env->sym_hash, h, cname, clen);
        if (sid >= 0) { ensure_fn_type((uint32_t)sid, ret_t); return sid; }
        uint32_t soff = atomicAdd(&env->synth_used, clen + 1);
        if (soff + clen < env->synth_cap) {
            for (uint32_t i = 0; i < clen; i++) env->synth_names[soff + i] = cname[i];
            env->synth_names[soff + clen] = '\0';
        }
        TypeRec ft{};
        ft.kind = TY_FUNC; ft.is_complete = 1; ft.size = 8; ft.align = 8; ft.base = ret_t;
        uint32_t ftid = tu_alloc_type(*env, ft);
        SymRec sr{};
        sr.name_hash = h; sr.name_off = soff | 0x80000000u; sr.name_len = clen;
        sr.type_id = ftid; sr.kind = SYM_FUNC; sr.linkage = LINK_EXTERN; sr.section = SEC_UNDEF;
        return tu_add_sym(*env, env->sym_hash, sr);
    }

    // ---- Load / Store helpers ----
    // Where an argument of type t goes that is passed on the stack, from offset `off` of the arguments on (SysV: a multiple of 8, or of the
    // alignment of the structure itself if that is larger; the one a typedef gives it does not count). The caller aligns RSP to match.
    __device__ static __forceinline__ int stack_arg_align(const TypeRec& t) { const int al = (int)ty_abi_align(t); return al > 16 ? al : (al > 8 ? 16 : 8); }
    __device__ static __forceinline__ int stack_arg_at(int off, const TypeRec& t) { const int al = stack_arg_align(t); return (off + al - 1) & ~(al - 1); }
    // An integer constant expression inside a function: it may take the size of a local, or name a local enumerator
    __device__ __noinline__ uint32_t expr_align_here(uint32_t s, uint32_t e, uint32_t tid) {
        LocalTypedefTable lt = get_ltabs();
        return expr_align(TokCursor{cur.ts, s, e, cur.dscr}, *env, &lt, tid, 0);
    }
    __device__ __noinline__ int64_t const_expr_here(TokCursor& c) {
        LocalTypedefTable lt = get_ltabs();
        return eval_const_expr_lt(c, *env, &lt, 0);
    }
    // Load scalar of type `tid` from address in `base_reg + disp` into RAX (int/ptr) or XMM0 (float/double)
    __device__ __noinline__ void emit_load_slow(uint32_t tid, uint8_t base_reg, int32_t disp, uint8_t seg = 0) {
        const TypeRec& t = env->types[tid];
        switch (t.kind) {
            case TY_BOOL:
            case TY_U8:   if (seg) a.set_next_seg(seg); a.movzx_rm8(RAX, base_reg, disp); break;
            case TY_I8:   if (seg) a.set_next_seg(seg); a.movsx_rm8(RAX, base_reg, disp); break;
            case TY_U16:  if (seg) a.set_next_seg(seg); a.movzx_rm16(RAX, base_reg, disp); break;
            case TY_I16:  if (seg) a.set_next_seg(seg); a.movsx_rm16(RAX, base_reg, disp); break;
            case TY_ENUM:
                if (seg) a.set_next_seg(seg);
                if (t.size == 1) { if (t.is_unsigned) a.movzx_rm8(RAX, base_reg, disp); else a.movsx_rm8(RAX, base_reg, disp); }
                else if (t.size == 2) { if (t.is_unsigned) a.movzx_rm16(RAX, base_reg, disp); else a.movsx_rm16(RAX, base_reg, disp); }
                else if (t.size == 8) { a.mov_rm64(RAX, base_reg, disp); }
                else { if (t.is_unsigned) a.mov_rm32(RAX, base_reg, disp); else a.movsxd_rm(RAX, base_reg, disp); }
                break;
            case TY_F32:  a.movss_xm(XMM0, base_reg, disp); break;
            case TY_F16:  a.movzx_rm16(RAX, base_reg, disp); f16_from_half(); break;
            case TY_F128:  if (ty_is_unsup(t)) tu_unsupported(*env, 0u, 0u); else tu_diag(*env, TUW_LONG_DOUBLE);   // (falls through)
            case TY_F64:  a.movsd_xm(XMM0, base_reg, disp); break;
            default:
                // Aggregate / array: leave address in RAX!
                if (base_reg != RAX || disp != 0) a.lea(RAX, base_reg, disp, t.size ? t.size : 8);
                break;
        }
    }
    // (fx: the access part of the op's fact word, from fx_acc / fxl; it goes to the next op emitted,
    //  which is the load or store itself for every scalar type, and is dropped if none is emitted)
    __device__ __forceinline__ void emit_load(uint32_t tid, uint8_t base_reg, int32_t disp, uint8_t seg = 0, uint32_t fx = 0) {
        uint8_t tk = env->types[tid].kind;
        if (env->types[tid].is_packed & TYF_ATOMIC) { emit_load_atomic(tid, base_reg, disp, seg); return; }
        a.f_acc(fx);
        if (tk == TY_I64 || tk == TY_U64 || (tk == TY_PTR && env->types[tid].size != 4u)) { if (seg) a.set_next_seg(seg); a.mov_rm64(RAX, base_reg, disp); return; }
        if (tk == TY_I32) { if (seg) a.set_next_seg(seg); a.movsxd_rm(RAX, base_reg, disp); return; }
        if (tk == TY_U32 || tk == TY_PTR) { if (seg) a.set_next_seg(seg); a.mov_rm32(RAX, base_reg, disp); if (tk == TY_PTR && (env->fx & FXE_P32OVF)) { a.f_acc(0u); a.p32_dec(RAX, p32_shift()); } return; }   // TY_PTR: a 32-bit pointer
        emit_load_slow(tid, base_reg, disp, seg);
        a.f_acc(0u);
    }

    // (an _Atomic object: nothing that stands behind the load in the program is read before it)
    __device__ __noinline__ void emit_load_atomic(uint32_t tid, uint8_t base_reg, int32_t disp, uint8_t seg) {
        const uint32_t t = ty_decay(*env, tid);
        if (t != tid && !(env->types[t].is_packed & TYF_ATOMIC)) { emit_load(t, base_reg, disp, seg); if (ty_is_atomic(env->types[tid])) a.x87(ATOM_BARRIER); }
        else if (seg || ty_is_atomic(env->types[tid])) atom_refuse();
        else emit_load_slow(tid, base_reg, disp, seg);       // (a structure: its address)
    }

    // ---- F: front-end facts for loads and stores (docs/facts.md) ----
    // The access part of the fact word for a load or store of an lvalue of type `tid` with path `af`.
    __device__ __noinline__ uint32_t fx_acc_slow(uint32_t tid, uint32_t af) const {
        if (tid >= env->max_types) return 0u;
        const TypeRec& t = env->types[tid];
        uint32_t cls;
        switch (t.kind) {
            case TY_I16: case TY_U16: cls = IRF_C_I16; break;
            case TY_I32: case TY_U32: cls = IRF_C_I32; break;
            case TY_I64: case TY_U64: cls = IRF_C_I64; break;
            case TY_PTR: cls = IRF_C_PTR; break;
            case TY_F32: cls = IRF_C_F32; break;
            case TY_F64: cls = IRF_C_F64; break;
            case TY_ENUM: cls = (t.size == 2) ? IRF_C_I16 : (t.size == 4) ? IRF_C_I32 : (t.size == 8) ? IRF_C_I64 : IRF_C_ANY; break;
            case TY_BOOL: case TY_I8: case TY_U8: case TY_F128: cls = IRF_C_ANY; break;   // character types (and bool, _Float128: to be safe)
            default: return 0u;                                             // not one scalar load or store
        }
        if (!(env->fx & FXE_TBAA)) return IRF_C_ANY << IRF_CLS_SHIFT;        // no type-based facts: an ordinary access, no more
        if (af & FXA_UNION) cls = IRF_C_ANY;
        return (cls << IRF_CLS_SHIFT) | (af & FXA_LABEL);
    }
    // (fx_plain: nothing volatile has been named in this function so far, see fx_name)
    __device__ __forceinline__ uint32_t fx_acc(uint32_t tid, uint32_t af) const {
        if (!(af & FXA_TYPED) || !fx_plain) return 0u;
        return fx_acc_slow(tid, af);
    }
    __device__ __forceinline__ uint32_t fxl(const ExprVal& v) const {
        return (v.bit_width != 0 || v.addr_space != 0) ? 0u : fx_acc(v.type_id, v.af);
    }
    // The path of member `f` (as find_field_cached returned it) of an aggregate of type `agg_tid` whose
    // own path is `base`.
    __device__ __forceinline__ uint32_t fx_member(uint32_t agg_tid, const FieldRec& f, uint32_t base) const {
        if (!(base & FXA_TYPED) || f.bit_width != 0 || agg_tid >= env->max_types) return 0u;
        if (env->types[agg_tid].kind != TY_STRUCT || f.is_anon) return (base & (FXA_TYPED | FXA_LABEL)) | FXA_UNION;
        if (base & FXA_UNION) return base;
        return FXA_TYPED | irf_mk_field(agg_tid, f.offset);
    }
#include "gpu_cg_constcall.cuh"
#include "gpu_cg_tailloop_fn.cuh"
#include "gpu_cg_builtins.cuh"
#include "gpu_cg_atomic.cuh"
#include "gpu_cg_mm.cuh"
    __device__ __forceinline__ void fx_loop_in()  { fx_depth++; if (cc_on) cc_loop_in(); a.f_depth(fx_depth); }
    __device__ __forceinline__ void fx_loop_out() { if (cc_on) cc_loop_out(); if (fx_depth > 0) fx_depth--; a.f_depth(fx_depth); }
    // What is known about a directly called function from its name alone (the front end does not see
    // attributes): 1 = it writes no memory the program can read back, errno included (hosted code only);
    // 2 = it does not return; 3 = as 1, and it takes nothing and returns the same pointer every time.
    __device__ __noinline__ uint32_t fx_callee_kind(uint32_t sid) const {
        if (sid >= env->num_syms) return 0u;
        const SymRec& sr = env->syms[sid];
        if (sr.kind != SYM_FUNC || sr.name_len < 3u || sr.name_len > 19u) return 0u;
        const char* nm = tu_str_ptr(*env, cur.src, sr.name_off);
        const uint32_t nl = sr.name_len;
#define FX_N(x) dev_streq_cstr(nm, nl, x)
        if (FX_N("abort") || FX_N("exit") || FX_N("_exit") || FX_N("_Exit") || FX_N("__assert_fail") || FX_N("__assert") ||
            FX_N("longjmp") || FX_N("_longjmp") || FX_N("siglongjmp") || FX_N("__stack_chk_fail") || FX_N("panic") ||
            FX_N("quick_exit") || FX_N("__assert_rtn") || FX_N("pthread_exit")) return 2u;
        if (!cf_hosted(env->compile_flags)) return 0u;
        if (sr.is_defined || sr.linkage != LINK_EXTERN) return 0u;   // the file's own function of that name may do anything
        if (FX_N("strlen") || FX_N("strcmp") || FX_N("strncmp") || FX_N("memcmp") || FX_N("strchr") || FX_N("strrchr") ||
            FX_N("strstr") || FX_N("memchr") || FX_N("strcasecmp") || FX_N("strncasecmp") || FX_N("strspn") || FX_N("strcspn") ||
            FX_N("strpbrk") || FX_N("strnlen") || FX_N("abs") || FX_N("labs") || FX_N("llabs") || FX_N("toupper") ||
            FX_N("tolower") || FX_N("isdigit") || FX_N("isalpha") || FX_N("isalnum") || FX_N("isspace") || FX_N("isupper") ||
            FX_N("islower") || FX_N("isxdigit") || FX_N("ispunct") || FX_N("isprint") || FX_N("fabs") ||
            FX_N("fabsf") || FX_N("floor") || FX_N("floorf") || FX_N("ceil") || FX_N("ceilf") || FX_N("trunc") || FX_N("truncf")) return 1u;
        if (FX_N("__ctype_b_loc") || FX_N("__ctype_tolower_loc") || FX_N("__ctype_toupper_loc") || FX_N("__errno_location")) return 3u;
#undef FX_N
        return 0u;
    }
    // The arm of an `if` that began at IR position `from` is done: it is cold if the source said so, or
    // if it ends in a call to a function that does not return.
    // Returns whether it is. `jcc`: the conditional jump of the `if` (or UINT32_MAX): one way of it is
    // then known to be rare, so it stays a branch (if-conversion would run the rare arm's code every time).
    __device__ __forceinline__ bool fx_arm_done(uint32_t from, bool unlikely, uint32_t jcc) {
        const bool noret = fx_noret_at > from && a.pos >= fx_noret_at && a.pos - fx_noret_at <= 6u;
        if (!(unlikely || noret)) return false;
        a.f_mark_cold(from, a.pos);
        if (jcc != UINT32_MAX && (env->fx & FXE_RECORD)) a.mark_biased(jcc);
        return true;
    }

    // Store RAX (or XMM0) of type `tid` into [base_reg + disp]
    // For aggregates: RAX holds src address -> memcpy `t.size` bytes to [base_reg + disp]!
    __device__ __noinline__ void emit_store_slow(uint32_t tid, uint8_t base_reg, int32_t disp, uint8_t seg = 0) {
        const TypeRec& t = env->types[tid];
        switch (t.kind) {
            case TY_BOOL:
                a.test_rr64(RAX, RAX); a.setcc(CC_NE, RAX);
                if (seg) a.set_next_seg(seg);
                a.mov_mr8(base_reg, disp, RAX); break;
            case TY_I8: case TY_U8:   if (seg) a.set_next_seg(seg); a.mov_mr8(base_reg, disp, RAX); break;
            case TY_I16: case TY_U16: if (seg) a.set_next_seg(seg); a.mov_mr16(base_reg, disp, RAX); break;
            case TY_ENUM:
                if (seg) a.set_next_seg(seg);
                if (t.size == 1) a.mov_mr8(base_reg, disp, RAX);
                else if (t.size == 2) a.mov_mr16(base_reg, disp, RAX);
                else if (t.size == 8) a.mov_mr64(base_reg, disp, RAX);
                else a.mov_mr32(base_reg, disp, RAX);
                break;
            case TY_F32: a.movss_mx(base_reg, disp, XMM0); break;
            case TY_F16: {
                uint8_t b = base_reg;
                if (b == RAX || b == R11) { a.mov_rr64(R10, b); b = R10; }
                f16_to_half();
                a.mov_mr16(b, disp, RAX);
                if (cur.kind() != TK_SEMI) f16_from_half();      // (the value of an assignment is what was stored)
                break;
            }
            case TY_F128: if (ty_is_unsup(t)) tu_unsupported(*env, 0u, 0u); else tu_diag(*env, TUW_LONG_DOUBLE);   // (falls through)
            case TY_F64: a.movsd_mx(base_reg, disp, XMM0); break;
            case TY_F80:   // (in one piece: two halves could not be read from the store buffer behind the fstpt that wrote them)
                if (!(f80_end == a.pos ? a.x87_unstore(f80_end, false) : a.x87_unstore(f80_end, true))) a.x87(X87_LOAD);
                a.lea(RDX, base_reg, disp, 16);
                a.x87(X87_STORE);
                a.mov_rr64(RAX, RDX);
                break;
            case TY_VEC: mm_copy(base_reg, disp, t.size); break;
            case TY_STRUCT: case TY_UNION: case TY_I128: case TY_U128:
                if ((env->compile_flags & CF_INLINE_SMALL) &&
                    t.size > 0 && t.size <= 64u && base_reg != RSP && base_reg != R11 && base_reg != RAX &&
                    (int64_t)disp + (int64_t)t.size < 2147483647LL) {
                    // Small fixed-size copy from [RAX] to [base+disp]: plain moves through one scratch register.
                    a.push(R11);
                    uint32_t o = 0u;
                    while (t.size - o >= 8u) { a.mov_rm64(R11, RAX, (int32_t)o); a.mov_mr64(base_reg, disp + (int32_t)o, R11); o += 8u; }
                    if (t.size - o >= 4u)    { a.mov_rm32(R11, RAX, (int32_t)o); a.mov_mr32(base_reg, disp + (int32_t)o, R11); o += 4u; }
                    if (t.size - o >= 2u)    { a.movzx_rm16(R11, RAX, (int32_t)o); a.mov_mr16(base_reg, disp + (int32_t)o, R11); o += 2u; }
                    if (t.size - o >= 1u)    { a.movzx_rm8(R11, RAX, (int32_t)o); a.mov_mr8(base_reg, disp + (int32_t)o, R11); o += 1u; }
                    a.pop(R11);
                } else if (t.size > 0) {
                    a.push(RDI); a.push(RSI); a.push(RCX);
                    a.mov_rr64(RSI, RAX);
                    a.lea(RDI, base_reg, disp, t.size ? t.size : 8);
                    a.mov_ri64(RCX, t.size);
                    a.rep_movsb();
                    a.pop(RCX); a.pop(RSI); a.pop(RDI);
                }
                break;
            default: break;
        }
    }
    __device__ __forceinline__ void emit_store(uint32_t tid, uint8_t base_reg, int32_t disp, uint8_t seg = 0, uint32_t fx = 0) {
        uint8_t tk = env->types[tid].kind;
        a.f_acc(fx);
        if (tk == TY_I64 || tk == TY_U64 || (tk == TY_PTR && env->types[tid].size != 4u)) { if (seg) a.set_next_seg(seg); a.mov_mr64(base_reg, disp, RAX); return; }
        if (tk == TY_PTR) { emit_store_p32(base_reg, disp, seg, fx); return; }
        if (tk == TY_I32 || tk == TY_U32) { if (seg) a.set_next_seg(seg); a.mov_mr32(base_reg, disp, RAX); return; }
        emit_store_slow(tid, base_reg, disp, seg);
        a.f_acc(0u);
    }

    __device__ __forceinline__ uint8_t p32_shift() const { return (env->fx & FXE_P32UNIT4) ? 2u : 4u; }
    // try_pop_rax_load, for a load that may have a decoding behind it: both go, or nothing.
    __device__ __noinline__ bool pop_rax_load(uint32_t from) {
        const bool dec = a.pop_p32_dec(from);
        if (a.try_pop_rax_load(from)) return true;
        if (dec) a.pos++;
        return false;
    }
    // Store the pointer in RAX into a 32-bit pointer object (docs/ptr32.md). RAX keeps the full value: it is
    // the value of the assignment. A pointer that has no 32-bit form stops the program: `ud2` followed by
    // a marker that the run-time library (runtime/gpucc_ptr32.c) turns into a message.
    // Overwrites RDX and EFLAGS, like a bit-field store.
    __device__ __noinline__ void emit_store_p32(uint8_t base_reg, int32_t disp, uint8_t seg, uint32_t fx) {
        const uint8_t how = p32_safe;
        const bool ovf = (env->fx & FXE_P32OVF) != 0u;
        uint8_t reg = RAX;
        p32_safe = 0;
        a.f_acc(0u);
        if (how == 0u && ovf) { a.p32_enc(RDX, RAX, p32_shift()); reg = RDX; }
        else if (how == 0u && !(env->fx & FXE_P32NOCHECK)) {
            a.mov_rr32(RDX, RAX);
            a.cmp_rr64(RDX, RAX);
            const uint32_t j_ok = a.jcc_rel32(CC_E);
            const uint32_t cold = a.pos;
            a.ud2_p32(RAX);
            a.patch_branch(j_ok, a.pos);
            a.f_mark_cold(cold, a.pos);
            a.mark_biased(j_ok);
            a.mark_cold(j_ok);
        }
        a.f_acc(fx);
        if (seg) a.set_next_seg(seg);
        a.mov_mr32(base_reg, disp, reg);
        a.f_acc(0u);
        if (how == 2u) a.p32_dec(RAX, p32_shift());
    }
    // The right-hand side of an assignment to a 32-bit pointer has just been generated, from IR position
    // `from` on. Is it certain to fit (a 32-bit pointer read from memory, or a small constant such as NULL)?
    // With an overflow window the value read is stored as it was read, and decoded behind the store.
    __device__ __noinline__ void p32_rhs(uint32_t lv_tid, const ExprVal& rhs, uint32_t from) {
        if (!ty_is_p32(env->types[lv_tid])) return;
        const bool ovf = (env->fx & FXE_P32OVF) != 0u;
        int64_t c = 0;
        p32_safe = 0;
        if (a.try_get_single_imm(from, c) && ((uint64_t)c >> (ovf ? 31 : 32)) == 0ull) p32_safe = 1;
        else if (rhs.is_lval && rhs.bit_width == 0 && ty_is_p32(env->types[rhs.type_id])) p32_safe = !ovf ? 1 : a.pop_p32_dec(from) ? 2 : 0;
        else if (const uint32_t k = ovf ? 0u : a.p32_addr_kind(from)) tu_diag(*env, k == 1u ? TUW_P32_LOCAL : TUW_P32_STATIC);
    }

    // Extract bitfield after loading storage unit into RAX
    // The type a bit-field takes part in an expression with: `int` when that holds all its values (C11 6.3.1.1p2; for a
    // field declared `long` as well, as gcc has it).
    // (all of this out of line: the callers recurse, and their frames are what the stack of a lane is used up by)
    __device__ __noinline__ uint32_t bf_wide(uint32_t tid, uint32_t width) const {
        TypeRec t = env->types[env->types[tid].is_unsigned ? TID_U64 : TID_I64];
        t.array_len = width; t.ptr_tid = UINT32_MAX;
        return tu_alloc_type(*env, t);
    }
    __device__ __noinline__ uint32_t bf_type(uint32_t tid, uint32_t width) const {
        if (width == 0u || width >= 64u || !ty_is_int(env->types[tid])) return tid;
        if (width > 32u) return bf_wide(tid, width);
        return (width < 32u || !env->types[tid].is_unsigned) ? (uint32_t)TID_I32 : (uint32_t)TID_U32;
    }
    // Operations in such a type (ty_bf_prec): on 64 bits, with operands and result cut to its width
    __device__ __noinline__ void bf_fit(uint8_t reg, uint32_t tid) {
        const uint8_t sh = (uint8_t)(64u - ty_bf_prec(env->types[tid]));
        a.shl_i64(reg, sh);
        if (env->types[tid].is_unsigned) a.shr_i64(reg, sh); else a.sar_i64(reg, sh);
    }
    __device__ __forceinline__ uint32_t bf_base(uint32_t tid) const { return !ty_bf_prec(env->types[tid]) ? tid : env->types[tid].is_unsigned ? (uint32_t)TID_U64 : (uint32_t)TID_I64; }
    __device__ __noinline__ void emit_cast_bf(uint32_t from, uint32_t to) { emit_cast_slow(from, bf_base(to)); bf_fit(RAX, to); }
    __device__ __forceinline__ bool bf_op(uint32_t l, uint32_t r) const {
        return (ty_bf_prec(env->types[l]) | ty_bf_prec(env->types[r])) != 0u && ty_is_int(env->types[l]) && ty_is_int(env->types[r]);
    }
    __device__ __noinline__ uint32_t emit_bf_op(uint8_t op, uint32_t l, uint32_t r) {   // RCX op RAX
        const bool shift = op == TK_SHL || op == TK_SHR;
        const uint32_t c = shift ? ty_int_promote(*env, l) : ty_usual_arith(*env, l, r);
        const bool cut = ty_bf_prec(env->types[c]) != 0u;
        if (shift) emit_binary_op(op, bf_base(c), bf_base(r));
        else {
            if (!env->types[l].is_unsigned && env->types[l].size < 8u) a.movsxd_rr(RCX, RCX);
            if (!env->types[r].is_unsigned && env->types[r].size < 8u) a.movsxd_rr(RAX, RAX);
            if (cut) { bf_fit(RCX, c); bf_fit(RAX, c); }
            const uint32_t t = emit_binary_op(op, bf_base(c), bf_base(c));
            if (op >= TK_LT && op <= TK_NE) return t;
        }
        if (cut) bf_fit(RAX, c);
        return c;
    }
    __device__ __forceinline__ ExprVal bf_value(const ExprVal& lv) const {   // the value just stored in lv
        uint32_t t = lv.type_id;
        if (lv.bit_width) t = bf_type(t, lv.bit_width);
        return {t, false, 0, 0};
    }
    __device__ __forceinline__ void bf_promote(ExprVal& v) const {
        if (!v.bit_width) return;
        v.type_id = bf_type(v.type_id, v.bit_width);
        v.is_lval = false; v.bit_width = 0; v.bit_off = 0; v.addr_space = 0; v.af = 0;
    }
    __device__ __noinline__ void emit_bitfield_extract(uint32_t tid, uint8_t bit_off, uint8_t bit_width) {
        if (bit_width == 0 || bit_width >= 64) return;
        const TypeRec& t = env->types[tid];
        if (t.is_unsigned || t.kind == TY_BOOL) {
            if (bit_off > 0) a.shr_i64(RAX, bit_off);
            uint64_t mask = (1ULL << bit_width) - 1ULL;
            a.mov_ri64(RCX, mask);
            a.and_rr64(RAX, RCX);
        } else {
            uint8_t shl_amt = (uint8_t)(64 - (bit_off + bit_width));
            uint8_t shr_amt = (uint8_t)(64 - bit_width);
            if (shl_amt > 0) a.shl_i64(RAX, shl_amt);
            if (shr_amt > 0) a.sar_i64(RAX, shr_amt);
        }
    }

    // Store RAX into bitfield at [dst_reg] (uses R11 for dst addr; clobbers RCX, RDX, R10, R11)
    __device__ __noinline__ void emit_bitfield_store(uint32_t tid, uint8_t dst_reg, uint8_t bit_off, uint8_t bit_width, uint8_t seg = 0) {
        a.mov_rr64(R11, dst_reg);     // preserve dst address in R11!
        uint64_t mask = (bit_width >= 64) ? ~0ULL : ((1ULL << bit_width) - 1ULL);
        a.mov_ri64(RCX, mask);
        a.and_rr64(RAX, RCX);         // val & mask
        a.mov_rr64(R10, RAX);         // save masked value
        if (bit_off > 0) a.shl_i64(R10, bit_off);
        // Load existing storage unit into RDX
        a.push(RAX);
        emit_load(tid, R11, 0, seg);
        a.mov_rr64(RDX, RAX);
        a.pop(RAX);
        uint64_t clear_mask = ~(mask << bit_off);
        a.mov_ri64(RCX, clear_mask);
        a.and_rr64(RDX, RCX);
        a.or_rr64(RDX, R10);
        a.push(RAX);
        a.mov_rr64(RAX, RDX);
        uint32_t raw_tid = (env->types[tid].kind == TY_BOOL) ? TID_U8 : tid;
        emit_store(raw_tid, R11, 0, seg);
        a.pop(RAX);
        // Sign-extend return value if signed bitfield
        if (!env->types[tid].is_unsigned && env->types[tid].kind != TY_BOOL && bit_width < 64) {
            uint8_t sh = (uint8_t)(64 - bit_width);
            a.shl_i64(RAX, sh);
            a.sar_i64(RAX, sh);
        }
    }

    // Type conversion: convert value currently in RAX / XMM0 from `from_tid` to `to_tid`
    __device__ __forceinline__ void emit_cast(uint32_t from_tid, uint32_t to_tid) {
        if (from_tid == to_tid) return;
        uint8_t tk = env->types[to_tid].kind;
        if (tk == TY_VOID) return;
        if ((tk == TY_I64 || tk == TY_U64 || tk == TY_PTR) && !env->types[to_tid].array_len) {   // (array_len: ty_bf_prec)
            uint8_t fk = env->types[from_tid].kind;
            if (fk == TY_PTR && tk == TY_PTR && ty_p32_conflict(*env, from_tid, to_tid)) tu_diag(*env, TUD_P32_PTR);
            if ((fk >= TY_BOOL && fk <= TY_U64) || fk == TY_PTR || fk == TY_ENUM) return;
        }
        emit_cast_slow(from_tid, to_tid);
    }
    // ---- 128-bit integers: a value lives in memory, RAX holds its address. Scratch: RCX, RDX, R10, R11, as between any two operands. ----
    __device__ __noinline__ void i128_result() {   // RDX:RAX -> a slot, RAX = its address
        const int32_t s = alloc_stack(16, 16);
        a.mov_mr64(RBP, s, RAX);
        a.mov_mr64(RBP, s + 8, RDX);
        a.lea(RAX, RBP, s, 16);
    }
    // A function of the compiler's run-time library (libgcc). Its arguments come from frame slots: n 128-bit ones at s0 and s1, or
    // (n = 0) a floating-point one at s0. They are loaded in one run directly in front of the CALL, where o2_call_arg_regs looks.
    __device__ __noinline__ void i128_lib_call(const char* name, uint32_t nargs, int32_t s0, int32_t s1, bool f32) {
        uint32_t n = 0; while (name[n]) n++;
        const int32_t sym = find_or_add_extern_func(name, n, TID_I128);
        a.mov_rr64(R11, RSP);
        a.sub_ri64(RSP, 16);
        a.and_ri64(RSP, -16);
        a.mov_mr64(RSP, 0, R11);
        if (nargs >= 1u) { a.mov_rm64(RDI, RBP, s0); a.mov_rm64(RSI, RBP, s0 + 8); }
        if (nargs >= 2u) { a.mov_rm64(RDX, RBP, s1); a.mov_rm64(RCX, RBP, s1 + 8); }
        if (nargs == 0u) { if (f32) a.movss_xm(XMM0, RBP, s0); else a.movsd_xm(XMM0, RBP, s0); }
        a.call_sym((uint32_t)sym);
        a.mov_rm64(RSP, RSP, 0);
    }
    // The operand in register r (a value of type tid, or the address of a 128-bit one) into the slot at `to`, as 128 bits
    __device__ __noinline__ void i128_operand(uint8_t r, uint32_t tid, int32_t to) {
        const TypeRec& t = env->types[tid];
        if (ty_is_i128(t)) {
            a.mov_rm64(R11, r, 0); a.mov_mr64(RBP, to, R11);
            a.mov_rm64(R11, r, 8); a.mov_mr64(RBP, to + 8, R11);
            return;
        }
        a.mov_mr64(RBP, to, r);
        if (t.is_unsigned || t.kind == TY_PTR || t.kind == TY_BOOL) a.mov_ri64(R11, 0);
        else { a.mov_rr64(R11, r); a.sar_i64(R11, 63); }
        a.mov_mr64(RBP, to + 8, R11);
    }
    // LHS in RCX, RHS in RAX (integers; one of them, or for a shift the left one, has 128 bits)
    __device__ __noinline__ uint32_t emit_i128_op(uint8_t op, uint32_t ltid, uint32_t rtid) {
        const int32_t l = alloc_stack(16, 16), r = alloc_stack(16, 16);
        i128_operand(RCX, ltid, l);
        i128_operand(RAX, rtid, r);
        if (op == TK_SHL || op == TK_SHR) {
            const bool sgn = env->types[ltid].kind == TY_I128, left = op == TK_SHL;
            // n: the half that keeps its place in a shift by less than 64, m: the one that gives bits to it
            a.mov_rm64(RCX, RBP, r);
            a.mov_rm64(RAX, RBP, l);
            a.mov_rm64(RDX, RBP, l + 8);
            a.mov_rr64(R11, RCX); a.and_ri64(R11, 64); a.test_rr64(R11, R11);
            const uint32_t j_far = a.jcc_rel32(CC_NE);
            const uint8_t from = left ? RAX : RDX, to = left ? RDX : RAX;
            a.mov_rr64(R11, from);
            if (left) { a.shl_cl64(to); a.shl_cl64(from); a.shr_i64(R11, 1); }
            else { a.shr_cl64(to); if (sgn) a.sar_cl64(from); else a.shr_cl64(from); a.shl_i64(R11, 1); }
            a.xor_ri64(RCX, 63);                                  // 63 - c, for the bits that cross over
            if (left) a.shr_cl64(R11); else a.shl_cl64(R11);
            a.or_rr64(to, R11);
            const uint32_t j_end = a.jmp_rel32();
            a.patch_branch(j_far, a.pos);
            a.mov_rr64(to, from);                                 // (the hardware takes the count modulo 64)
            if (left) { a.shl_cl64(to); a.xor_rr32(from, from); }
            else if (sgn) { a.sar_cl64(to); a.sar_i64(from, 63); }
            else { a.shr_cl64(to); a.xor_rr32(from, from); }
            a.patch_branch(j_end, a.pos);
            i128_result();
            return ltid;
        }
        const uint32_t res = ty_usual_arith(*env, ltid, rtid);
        const bool uns = env->types[res].kind == TY_U128;
        if (op >= TK_LT && op <= TK_NE) {
            a.mov_rm64(RAX, RBP, l + 8);
            a.mov_rm64(RDX, RBP, r + 8);
            a.mov_rm64(RCX, RBP, l);
            a.mov_rm64(R11, RBP, r);
            if (op == TK_EQ || op == TK_NE) {
                a.xor_rr64(RAX, RDX);
                a.xor_rr64(RCX, R11);
                a.or_rr64(RAX, RCX);
                a.test_rr64(RAX, RAX);
                a.setcc(op == TK_EQ ? CC_E : CC_NE, RAX);
                a.movzx_rr8(RAX, RAX);
                return TID_I32;
            }
            const uint8_t cu = op == TK_LT ? CC_B : op == TK_LE ? CC_BE : op == TK_GT ? CC_A : CC_AE;
            const uint8_t cs = op == TK_LT ? CC_L : op == TK_LE ? CC_LE : op == TK_GT ? CC_G : CC_GE;
            a.cmp_rr64(RAX, RDX);
            const uint32_t j_hi = a.jcc_rel32(CC_NE);
            a.cmp_rr64(RCX, R11);                                 // equal upper halves: the lower ones, unsigned
            a.setcc(cu, RAX);
            const uint32_t j_end = a.jmp_rel32();
            a.patch_branch(j_hi, a.pos);
            a.cmp_rr64(RAX, RDX);
            a.setcc(uns ? cu : cs, RAX);
            a.patch_branch(j_end, a.pos);
            a.movzx_rr8(RAX, RAX);
            return TID_I32;
        }
        if (op == TK_SLASH || op == TK_PERCENT) {
            i128_lib_call(op == TK_SLASH ? (uns ? "__udivti3" : "__divti3") : (uns ? "__umodti3" : "__modti3"), 2u, l, r, false);
            i128_result();
            return res;
        }
        a.mov_rm64(RAX, RBP, l);
        a.mov_rm64(RCX, RBP, r);
        if (op == TK_STAR) {
            a.mul64(RCX);
            a.mov_rr64(R11, RCX);
            a.mov_rm64(RCX, RBP, l + 8); a.imul_rr64(R11, RCX);   // upper * lower
            a.add_rr64(RDX, R11);
            a.mov_rm64(R11, RBP, r + 8); a.mov_rm64(RCX, RBP, l); a.imul_rr64(R11, RCX);
            a.add_rr64(RDX, R11);
            i128_result();
            return res;
        }
        a.mov_rm64(RDX, RBP, l + 8);
        a.mov_rm64(R10, RBP, r + 8);
        switch (op) {
            case TK_PLUS:
                a.add_rr64(RAX, RCX);
                a.cmp_rr64(RAX, RCX); a.setcc(CC_B, R11); a.movzx_rr8(R11, R11);      // the carry
                a.add_rr64(RDX, R10); a.add_rr64(RDX, R11); break;
            case TK_MINUS:
                a.cmp_rr64(RAX, RCX); a.setcc(CC_B, R11); a.movzx_rr8(R11, R11);      // the borrow
                a.sub_rr64(RAX, RCX); a.sub_rr64(RDX, R10); a.sub_rr64(RDX, R11); break;
            case TK_AMP:   a.and_rr64(RAX, RCX); a.and_rr64(RDX, R10); break;
            case TK_PIPE:  a.or_rr64(RAX, RCX);  a.or_rr64(RDX, R10);  break;
            case TK_CARET: a.xor_rr64(RAX, RCX); a.xor_rr64(RDX, R10); break;
            default: tu_diag(*env, TUD_INT128); break;
        }
        i128_result();
        return res;
    }
    // - ~ ! of the 128-bit integer at [RAX]
    __device__ __noinline__ uint32_t i128_unary(uint8_t op, uint32_t tid) {
        a.mov_rm64(RDX, RAX, 8);
        a.mov_rm64(RAX, RAX, 0);
        if (op == TK_BANG) {
            a.or_rr64(RAX, RDX); a.test_rr64(RAX, RAX); a.setcc(CC_E, RAX); a.movzx_rr8(RAX, RAX);
            return TID_I32;
        }
        a.not64(RAX); a.not64(RDX);
        if (op == TK_MINUS) {   // ~x + 1
            a.add_ri64(RAX, 1);
            a.test_rr64(RAX, RAX); a.setcc(CC_E, R11); a.movzx_rr8(R11, R11);
            a.add_rr64(RDX, R11);
        }
        i128_result();
        return tid;
    }

    // ---- long double (docs/longdouble.md): a value lives in memory, RAX holds its address. Scratch: RCX, RDX. ----
    // f80_end: where the code of the last value ends that f80_result made. If that is here, and no branch leads to here, the value need not go through memory.
    __device__ __noinline__ void f80_result(uint8_t k) {   // st(0) of the operation k (an X87Op) into a new slot, RAX = its address
        const int32_t s = alloc_stack(16, 16);
        if (k != X87_TAKE) a.x87(k);
        a.lea(RDX, RBP, s, 16);
        a.x87(k == X87_TAKE ? X87_TAKE : X87_STORE);
        a.lea(RAX, RBP, s, 16);
        f80_end = a.pos;
    }
    __device__ __forceinline__ bool f80_in_st0() { return f80_end == a.pos && a.x87_unstore(f80_end, false); }   // the value at [RAX] is in st(0), and only there
    __device__ __forceinline__ void f80_load() { if (!f80_in_st0()) a.x87(X87_LOAD); }
    // A constant that is not negative: 0 and 1 have instructions, what is a double is loaded as one, the others lie in .rodata
    __device__ __noinline__ void f80_const(const F80& v) {
        const double d = f80_to_double(v); const F80 back = f80_from_double(d);
        if (v.m == 0 && v.se == 0) { f80_result(X87_ZERO); return; }
        if (v.m == 1ull << 63 && v.se == 16383) { f80_result(X87_ONE); return; }
        if (back.m == v.m && back.se == v.se) {
            const int32_t s = alloc_stack(8, 8);
            uint64_t b; memcpy(&b, &d, 8);
            a.mov_ri64(RAX, b); a.mov_mr64(RBP, s, RAX);
            a.lea(RAX, RBP, s, 8);
            f80_result(X87_FROM_F64);
            return;
        }
        const uint32_t ro = tu_alloc_rodata(*env, 16u, 16u);
        if (ro < env->rodata_cap && env->rodata_cap - ro >= 16u) { uint64_t w[2] = {v.m, v.se}; memcpy(env->rodata + ro, w, 16); }
        a.lea_rip_reloc(RAX, ro, 0, REL_RODATA);
    }
    __device__ __noinline__ void f80_token() { f80_const(f80_of_token(cur)); }      // the literal at cur
    // A function of a library with one long double, the one at [RAX], as its argument. The result stays where it is returned.
    __device__ __noinline__ void f80_call1(const char* name, uint32_t rtid) {
        uint32_t n = 0; while (name[n]) n++;
        const int32_t sym = find_or_add_extern_func(name, n, rtid);
        a.mov_rr64(R11, RSP);
        a.sub_ri64(RSP, 16);
        a.and_ri64(RSP, -16);
        a.mov_mr64(RSP, 0, R11);
        a.sub_ri64(RSP, 16);
        a.x87(X87_LOAD);
        a.lea(RDX, RSP, 0, 16);
        a.x87(X87_STORE);
        a.call_sym((uint32_t)sym);
        a.add_ri64(RSP, 16);
        a.mov_rm64(RSP, RSP, 0);
    }
    __device__ __noinline__ void cast_to_f80(uint32_t from_tid) {
        const TypeRec& f = env->types[from_tid];
        if (ty_is_i128(f)) {
            const int32_t k = alloc_stack(16, 16);
            i128_operand(RAX, from_tid, k);
            i128_lib_call(f.kind == TY_U128 ? "__floatuntixf" : "__floattixf", 1u, k, 0, false);
            f80_result(X87_TAKE);
            return;
        }
        const int32_t k = alloc_stack(8, 8);
        if (ty_is_float(f)) {
            if (ty_is_f32r(f)) a.movss_mx(RBP, k, XMM0); else a.movsd_mx(RBP, k, XMM0);
            a.lea(RAX, RBP, k, 8);
            f80_result(ty_is_f32r(f) ? X87_FROM_F32 : X87_FROM_F64);
            return;
        }
        a.mov_mr64(RBP, k, RAX);
        const bool u64 = f.size == 8u && f.is_unsigned;
        a.lea(RAX, RBP, k, 8);
        f80_result(X87_FROM_I64);
        if (u64) {          // read as negative: 2^64 too little
            a.mov_rm64(RCX, RBP, k);
            a.test_rr64(RCX, RCX);
            const uint32_t j = a.jcc_rel32(CC_NS);
            const int32_t v = alloc_stack(8, 8);
            a.mov_mr64(RBP, v, RAX);
            f80_const(f80_make(1ull << 63, 16383 + 64, false));
            a.mov_rm64(RCX, RBP, v);
            a.mov_rr64(RDX, RCX);
            a.x87(X87_ADD); a.x87(X87_STORE);
            a.mov_rm64(RAX, RBP, v);
            a.patch_branch(j, a.pos);
        }
    }
    __device__ __noinline__ void f80_cut() {   // RAX = the int64 of the long double at [RAX], towards zero
        f80_load();
        const int32_t s = alloc_stack(16, 16);
        a.lea(RDX, RBP, s, 16);
        a.x87(X87_CUT1); a.x87(X87_CUT2); a.x87(X87_CUT3);
        a.mov_rm64(RAX, RBP, s);
    }
    __device__ __noinline__ void cast_from_f80(uint32_t to_tid) {
        const TypeRec& t = env->types[to_tid];
        if (ty_is_i128(t)) { f80_call1(t.kind == TY_U128 ? "__fixunsxfti" : "__fixxfti", TID_I128); i128_result(); return; }
        if (t.kind == TY_F16) { f80_call1("__truncxfhf2", TID_F32); a.movd_rx(RAX, XMM0); a.movzx_rr16(RAX, RAX); f16_from_half(); return; }
        if (ty_is_float(t)) {
            const int32_t k = alloc_stack(8, 8);
            f80_load();
            a.lea(RDX, RBP, k, 8);
            a.x87(ty_is_f32r(t) ? X87_TO_F32 : X87_TO_F64);
            if (ty_is_f32r(t)) a.movss_xm(XMM0, RBP, k); else a.movsd_xm(XMM0, RBP, k);
            return;
        }
        if (t.kind == TY_BOOL) {
            a.x87(X87_CMP_Z);
            a.setcc(CC_NE, RAX); a.setcc(CC_P, RCX); a.or_rr64(RAX, RCX); a.movzx_rr8(RAX, RAX);
            return;
        }
        if (t.size == 8u && t.is_unsigned) {   // 2^63 and more: without the 2^63, which is put back as the top bit
            const int32_t v = alloc_stack(8, 8);
            a.mov_mr64(RBP, v, RAX);
            f80_const(f80_make(1ull << 63, 16383 + 63, false));
            a.mov_rm64(RCX, RBP, v);
            a.x87(X87_CMP_EQ);
            const uint32_t j_small = a.jcc_rel32(CC_B);             // (or a NaN)
            f80_result(X87_SUB);
            f80_cut();
            a.mov_ri64(RCX, 1ull << 63); a.xor_rr64(RAX, RCX);
            const uint32_t j_end = a.jmp_rel32();
            a.patch_branch(j_small, a.pos);
            a.mov_rm64(RAX, RBP, v);
            f80_cut();
            a.patch_branch(j_end, a.pos);
            return;
        }
        f80_cut();
        emit_cast(TID_I64, to_tid);
    }
    // LHS in RCX / XMM1, RHS in RAX / XMM0; at least one of them is a long double, both are numbers
    __device__ __noinline__ uint32_t emit_f80_op(uint8_t op, uint32_t ltid, uint32_t rtid) {
        const TypeRec& lt = env->types[ltid];
        const TypeRec& rt = env->types[rtid];
        if (lt.kind == TY_F128 || rt.kind == TY_F128) {        // computed as doubles
            const int32_t k = alloc_stack(8, 8);
            if (lt.kind == TY_F128) { a.movsd_mx(RBP, k, XMM1); emit_cast(rtid, TID_F128); a.movsd_xm(XMM1, RBP, k); }
            else { a.movsd_mx(RBP, k, XMM0); a.mov_rr64(RAX, RCX); emit_cast(ltid, TID_F128); a.movsd_rr(XMM1, XMM0); a.movsd_xm(XMM0, RBP, k); }
            return emit_binary_op(op, TID_F128, TID_F128);
        }
        const uint8_t sub = op == TK_PLUS ? 0 : op == TK_MINUS ? 1 : op == TK_STAR ? 2 : 3;
        const bool ar = op == TK_PLUS || op == TK_MINUS || op == TK_STAR || op == TK_SLASH;
        if (ar && lt.kind == TY_F80 && rt.kind == TY_F80) {
            if (a.x87_unstore(f80_end, true)) { f80_result((uint8_t)(X87_ADD_MS + sub)); return TID_F80; }
            if (a.x87_unstore_left(f80_end)) { f80_result((uint8_t)(X87_ADD_SM + sub)); return TID_F80; }
        }
        if (ar && lt.kind == TY_F80 && ty_is_int(rt) && a.x87_unstore_left(f80_end)) {
            emit_cast(rtid, TID_F80);
            f80_load();
            f80_result((uint8_t)(X87_ADD_SS + sub));
            return TID_F80;
        }
        if (lt.kind != TY_F80) {
            const int32_t k = alloc_stack(8, 8);
            a.mov_mr64(RBP, k, RAX);
            if (ty_is_float(lt)) a.movsd_rr(XMM0, XMM1); else a.mov_rr64(RAX, RCX);
            emit_cast(ltid, TID_F80);
            if (ar && f80_in_st0()) { a.mov_rm64(RAX, RBP, k); f80_result((uint8_t)(X87_ADD_SM + sub)); return TID_F80; }   // (the right one is a long double then)
            a.mov_rr64(RCX, RAX);
            a.mov_rm64(RAX, RBP, k);
        } else if (rt.kind != TY_F80) {
            const int32_t k = alloc_stack(8, 8);
            a.mov_mr64(RBP, k, RCX);
            emit_cast(rtid, TID_F80);
            if (ar && f80_in_st0()) { a.mov_rm64(RCX, RBP, k); f80_result((uint8_t)(X87_ADD_MS + sub)); return TID_F80; }
            a.mov_rm64(RCX, RBP, k);
        }
        switch (op) {
            case TK_PLUS: case TK_MINUS: case TK_STAR: case TK_SLASH: f80_result((uint8_t)(X87_ADD + sub)); return TID_F80;
            case TK_EQ: case TK_NE:
                a.x87(X87_CMP_EQ);
                a.setcc(op == TK_EQ ? CC_E : CC_NE, RAX); a.setcc(op == TK_EQ ? CC_NP : CC_P, RCX);
                if (op == TK_EQ) a.and_rr64(RAX, RCX); else a.or_rr64(RAX, RCX);
                break;
            default:       // (above and above-or-equal are false for a NaN)
                a.x87(op == TK_GT || op == TK_GE ? X87_CMP_GT : X87_CMP_LT);
                a.setcc(op == TK_GT || op == TK_LT ? CC_A : CC_AE, RAX);
                break;
        }
        a.movzx_rr8(RAX, RAX);
        return TID_I32;
    }
    // - ! of the long double at [RAX]
    __device__ __noinline__ uint32_t f80_unary(uint8_t op) {
        if (op == TK_MINUS) { f80_result(f80_in_st0() ? X87_CHS_S : X87_CHS); return TID_F80; }
        a.x87(X87_CMP_Z);
        a.setcc(CC_E, RAX); a.setcc(CC_NP, RCX); a.and_rr64(RAX, RCX); a.movzx_rr8(RAX, RAX);
        return TID_I32;
    }
    // `++` / `--` of the long double at [RAX]; RAX = address of the result (old: of a copy of the value before)
    __device__ __noinline__ void f80_step(bool inc, bool old) {
        int32_t o = 0;
        if (old) { o = alloc_stack(16, 16); a.x87(X87_LOAD); a.lea(RDX, RBP, o, 16); a.x87(X87_STORE); }
        a.mov_rr64(RCX, RAX);
        a.mov_rr64(RDX, RAX);
        a.x87(X87_ONE);
        a.x87(inc ? X87_ADD_MS : X87_SUB_MS); a.x87(X87_STORE);
        if (old) a.lea(RAX, RBP, o, 16);
    }
    // isnan and its like for the long double at [RAX]
    __device__ __noinline__ void f80_classify(int which) {
        if (which == MB_ISNAN) {
            a.mov_rr64(RCX, RAX);
            a.x87(X87_CMP_EQ); a.setcc(CC_P, RAX); a.movzx_rr8(RAX, RAX);
            return;
        }
        a.mov_rm64(RCX, RAX, 0);
        a.movzx_rm16(RAX, RAX, 8);
        if (which == MB_SIGNBIT) { a.shr_i64(RAX, 15); return; }
        a.mov_rr64(RDX, RAX); a.and_ri64(RDX, 0x7FFF); a.cmp_ri64(RDX, 0x7FFF);
        if (which == MB_ISFINITE) { a.setcc(CC_NE, RAX); a.movzx_rr8(RAX, RAX); return; }
        a.setcc(CC_E, RDX); a.movzx_rr8(RDX, RDX);
        a.shl_i64(RCX, 1); a.test_rr64(RCX, RCX);               // (without the leading one: 0 for an infinity)
        a.setcc(CC_E, RCX); a.movzx_rr8(RCX, RCX); a.and_rr64(RDX, RCX);
        if (which == MB_ISINF_SIGN) { a.shr_i64(RAX, 15); a.shl_i64(RAX, 1); a.neg64(RAX); a.add_ri64(RAX, 1); a.imul_rr64(RAX, RDX); }
        else a.mov_rr64(RAX, RDX);
    }

    // ---- _Float16: XMM0 holds a float; RAX the 16 bits. Changed: RAX, R11, XMM3. ----
    __device__ __noinline__ void f16_from_half() {
        if (env->tgt.isa & TGT_AVX2) { a.movd_xr(XMM0, RAX); a.vec_insn(VI_VCVTPH2PS, 0, XMM0, 0, XMM0, 0, false, 0, 0); return; }      // (every processor with AVX2 has F16C)
        a.mov_rr64(R11, RAX);
        a.and_ri64(R11, 0x8000); a.shl_i64(R11, 16);               // the sign
        a.and_ri64(RAX, 0x7FFF); a.shl_i64(RAX, 13);
        a.cmp_ri64(RAX, 0x7C00 << 13);
        const uint32_t j = a.jcc_rel32(CC_AE);
        a.movd_xr(XMM0, RAX);                                      // the exponent is 112 too small, which a multiplication puts right, for subnormal numbers too
        a.mov_ri64(RAX, 0x77800000); a.movd_xr(XMM3, RAX);
        a.mulss(XMM0, XMM3);
        a.movd_rx(RAX, XMM0);
        const uint32_t j2 = a.jmp_rel32();
        a.patch_branch(j, a.pos);
        a.add_ri64(RAX, 0x70000000);                               // infinite or a NaN
        a.patch_branch(j2, a.pos);
        a.or_rr64(RAX, R11);
        a.movd_xr(XMM0, RAX);
    }
    __device__ __noinline__ void f16_to_half() {                   // (XMM0 stays)
        if (env->tgt.isa & TGT_AVX2) { a.vec_insn(VI_VCVTPS2PH, 0, XMM3, XMM0, 0, 0, false, 0, 0); a.movd_rx(RAX, XMM3); a.movzx_rr16(RAX, RAX); return; }
        a.movd_rx(RAX, XMM0);
        a.mov_rr32(RAX, RAX);
        a.mov_rr64(R11, RAX);
        a.shr_i64(R11, 16); a.and_ri64(R11, 0x8000);
        a.push(R11);
        a.and_ri64(RAX, 0x7FFFFFFF);
        a.cmp_ri64(RAX, 0x38800000);
        const uint32_t j_small = a.jcc_rel32(CC_B);
        a.cmp_ri64(RAX, 0x477FF000);                               // 65520: half a step above the largest number
        const uint32_t j_big = a.jcc_rel32(CC_AE);
        a.mov_rr64(R11, RAX); a.shr_i64(R11, 13); a.and_ri64(R11, 1);
        a.add_rr64(RAX, R11); a.add_ri64(RAX, 0xFFF - 0x38000000);   // to nearest, halves to even; the exponent 112 lower
        a.shr_i64(RAX, 13);
        const uint32_t j1 = a.jmp_rel32();
        a.patch_branch(j_small, a.pos);                            // below 2^-14: 0.5 added, the last place of the sum is that of the result
        a.movd_xr(XMM3, RAX);
        a.mov_ri64(RAX, 0x3F000000); a.movd_xr(XMM4, RAX);
        a.addss(XMM3, XMM4);
        a.movd_rx(RAX, XMM3);
        a.sub_ri64(RAX, 0x3F000000);
        const uint32_t j2 = a.jmp_rel32();
        a.patch_branch(j_big, a.pos);
        a.cmp_ri64(RAX, 0x7F800000);
        const uint32_t j_nan = a.jcc_rel32(CC_A);
        a.mov_ri64(RAX, 0x7C00);
        const uint32_t j3 = a.jmp_rel32();
        a.patch_branch(j_nan, a.pos);
        a.shr_i64(RAX, 13); a.and_ri64(RAX, 0x3FF); a.or_ri64(RAX, 0x7E00);
        a.patch_branch(j1, a.pos); a.patch_branch(j2, a.pos); a.patch_branch(j3, a.pos);
        a.pop(R11);
        a.or_rr64(RAX, R11);
    }
    // To a _Float16 where the value has to be one: a cast, a result
    __device__ __forceinline__ void f16_round(uint32_t from_tid) {
        const uint8_t k = env->types[from_tid].kind;
        if (k != TY_F64 && k != TY_F128 && k != TY_F80) { f16_to_half(); f16_from_half(); }    // (those are rounded by the conversion)
    }

    __device__ __noinline__ void emit_cast_slow(uint32_t from_tid, uint32_t to_tid) {
        if (ty_bf_prec(env->types[to_tid])) { emit_cast_bf(from_tid, to_tid); return; }
        if (from_tid == to_tid) return;
        const TypeRec& f = env->types[from_tid];
        const TypeRec& t = env->types[to_tid];
        if (ty_is_unsup(f) || ty_is_unsup(t)) { tu_unsupported(*env, 0u, 0u); return; }
        if (t.kind == TY_VOID) return;
        if (ty_is_vec(f) || ty_is_vec(t)) { if (f.size != t.size || !ty_is_vec(f) || !ty_is_vec(t)) mm_refuse(); return; }
        if (t.kind == TY_F80 && ty_is_arith_w(f)) { cast_to_f80(from_tid); return; }
        if (f.kind == TY_F80 && (ty_is_arith_w(t) || t.kind == TY_PTR)) { cast_from_f80(to_tid); return; }
        if (t.kind == TY_F16 && (f.kind == TY_F64 || f.kind == TY_F128)) {     // rounded once, not by way of a float
            const int32_t k = alloc_stack(8, 8);
            a.movsd_mx(RBP, k, XMM0);
            i128_lib_call("__truncdfhf2", 0u, k, 0, false);
            a.movd_rx(RAX, XMM0); a.movzx_rr16(RAX, RAX); f16_from_half();
            return;
        }
        bool f128 = (f.kind == TY_I128 || f.kind == TY_U128);
        bool t128 = (t.kind == TY_I128 || t.kind == TY_U128);
        if (f128 && t128) return;
        if (t128 && !f128) {
            if (ty_is_float(f)) {
                const bool u = t.kind == TY_U128, f32 = ty_is_f32r(f);
                const int32_t k = alloc_stack(8, 8);
                if (f32) a.movss_mx(RBP, k, XMM0); else a.movsd_mx(RBP, k, XMM0);
                i128_lib_call(f32 ? (u ? "__fixunssfti" : "__fixsfti") : (u ? "__fixunsdfti" : "__fixdfti"), 0u, k, 0, f32);
                i128_result();
                return;
            }
            // the upper half: the sign of the source (zero for an unsigned one, whatever the target is)
            const bool zext = f.is_unsigned || f.kind == TY_PTR || f.kind == TY_BOOL;
            emit_cast(from_tid, zext ? TID_U64 : TID_I64);
            if (zext) a.xor_rr32(RDX, RDX); else a.cqo();
            i128_result();
            return;
        }
        if (f128 && !t128) {
            if (t.kind == TY_BOOL) {
                a.mov_rm64(RCX, RAX, 8);
                a.mov_rm64(RAX, RAX, 0);
                a.or_rr64(RAX, RCX);
                a.test_rr64(RAX, RAX);
                a.setcc(CC_NE, RAX);
                a.movzx_rr8(RAX, RAX);
                return;
            }
            if (ty_is_float(t)) {
                const bool u = f.kind == TY_U128, f32 = ty_is_f32r(t);
                const int32_t k = alloc_stack(16, 16);
                i128_operand(RAX, from_tid, k);
                i128_lib_call(f32 ? (u ? "__floatuntisf" : "__floattisf") : (u ? "__floatuntidf" : "__floattidf"), 1u, k, 0, false);
                return;
            }
            a.mov_rm64(RAX, RAX, 0);
            emit_cast(TID_U64, to_tid);
            return;
        }
        if (ty_is_agg(t) || t.kind == TY_ARRAY) return;

        bool ff = ty_is_float(f);
        bool tf = ty_is_float(t);

        if (t.kind == TY_BOOL) {
            if (ff) {
                a.pxor_xx(XMM1, XMM1);
                if (ty_is_f32r(f)) a.ucomiss(XMM0, XMM1);
                else a.ucomisd(XMM0, XMM1);
                a.setcc(CC_NE, RAX);
                // NaN is truthy (PF=1)
                a.setcc(CC_P, RCX);
                a.or_rr64(RAX, RCX);
            } else {
                a.test_rr64(RAX, RAX);
                a.setcc(CC_NE, RAX);
            }
            return;
        }

        if (!ff && !tf) {
            // Integer/Ptr -> Integer/Ptr
            switch (t.kind) {
                case TY_I8:  a.movsx_rr8(RAX, RAX); break;
                case TY_U8:  a.movzx_rr8(RAX, RAX); break;
                case TY_I16: a.movsx_rr16(RAX, RAX); break;
                case TY_U16: a.movzx_rr16(RAX, RAX); break;
                case TY_I32:
                    if (t.is_unsigned) a.mov_rr32(RAX, RAX);
                    else a.movsxd_rr(RAX, RAX);
                    break;
                case TY_ENUM:
                    if (t.size == 1) { if (t.is_unsigned) a.movzx_rr8(RAX, RAX); else a.movsx_rr8(RAX, RAX); }
                    else if (t.size == 2) { if (t.is_unsigned) a.movzx_rr16(RAX, RAX); else a.movsx_rr16(RAX, RAX); }
                    else if (t.size == 8) { /* already 64-bit */ }
                    else { if (t.is_unsigned) a.mov_rr32(RAX, RAX); else a.movsxd_rr(RAX, RAX); }
                    break;
                case TY_U32: a.mov_rr32(RAX, RAX); break;
                case TY_I64: case TY_U64: case TY_PTR:
                    // Values in RAX are already properly sign/zero extended when loaded/computed!
                    break;
                default: break;
            }
            return;
        }

        if (!ff && tf) {
            // Integer -> Float/Double
            if (f.kind == TY_U64 || (f.kind == TY_ENUM && f.size == 8u && f.is_unsigned)) {
                // Unsigned 64-bit -> double/float (handle high bit >= 2^63!)
                a.test_rr64(RAX, RAX);
                uint32_t j_neg = a.jcc_rel32(CC_S);
                if (ty_is_f32r(t)) a.cvtsi2ss64(XMM0, RAX);
                else a.cvtsi2sd64(XMM0, RAX);
                uint32_t j_done = a.jmp_rel32();
                a.patch_branch(j_neg, a.pos);
                a.mov_rr64(RCX, RAX);
                a.shr_i64(RAX, 1);
                a.and_ri64(RCX, 1);
                a.or_rr64(RAX, RCX);
                if (ty_is_f32r(t)) { a.cvtsi2ss64(XMM0, RAX); a.addss(XMM0, XMM0); }
                else { a.cvtsi2sd64(XMM0, RAX); a.addsd(XMM0, XMM0); }
                a.patch_branch(j_done, a.pos);
            } else {
                if (ty_is_f32r(t)) a.cvtsi2ss64(XMM0, RAX);
                else a.cvtsi2sd64(XMM0, RAX);
            }
            return;
        }

        if (ff && !tf) {
            // Float/Double -> Integer
            if (t.kind == TY_U64 || (t.kind == TY_ENUM && t.size == 8u && t.is_unsigned)) {
                // Handle values >= 2^63 cleanly
                if (ty_is_f32r(f)) { a.cvtss2sd(XMM0, XMM0); }
                // 2^63 as double = 0x43E0000000000000ULL
                a.mov_ri64(RCX, 0x43E0000000000000ULL);
                a.movq_xr(XMM1, RCX);
                a.ucomisd(XMM0, XMM1);
                uint32_t j_big = a.jcc_rel32(CC_AE);
                a.cvttsd2si64(RAX, XMM0);
                uint32_t j_end = a.jmp_rel32();
                a.patch_branch(j_big, a.pos);
                a.subsd(XMM0, XMM1);
                a.cvttsd2si64(RAX, XMM0);
                a.mov_ri64(RCX, 0x8000000000000000ULL);
                a.xor_rr64(RAX, RCX);
                a.patch_branch(j_end, a.pos);
            } else {
                if (ty_is_f32r(f)) a.cvttss2si64(RAX, XMM0);
                else a.cvttsd2si64(RAX, XMM0);
                emit_cast(TID_I64, to_tid);
            }
            return;
        }

        // Float <-> Double
        if (ty_is_f32r(f) && (t.kind == TY_F64 || t.kind == TY_F128)) a.cvtss2sd(XMM0, XMM0);
        else if ((f.kind == TY_F64 || f.kind == TY_F128) && ty_is_f32r(t)) a.cvtsd2ss(XMM0, XMM0);
    }

    // Emit test against 0 and jump if zero (or non-zero)
    __device__ __noinline__ uint32_t emit_branch_cond_slow(uint32_t tid, bool jump_if_zero) {
        if (ty_is_vec(env->types[tid])) mm_refuse();
        if (ty_is_float(env->types[tid])) {
            a.pxor_xx(XMM1, XMM1);
            if (ty_is_f32r(env->types[tid])) a.ucomiss(XMM0, XMM1);
            else a.ucomisd(XMM0, XMM1);
            // Note: NaN sets PF=1, ZF=1! For C99, NaN is truthy (non-zero).
            if (jump_if_zero) {
                uint32_t j_nan = a.jcc_rel32(CC_P); // NaN -> do NOT jump (fall through to true!)
                uint32_t j_z   = a.jcc_rel32(CC_E);
                a.patch_branch(j_nan, a.pos);
                return j_z;
            } else {
                // jump if non-zero (NE or P)
                a.setcc(CC_NE, RAX);
                a.setcc(CC_P, RCX);
                a.or_rr64(RAX, RCX);
                a.test_rr64(RAX, RAX);
                return a.jcc_rel32(CC_NE);
            }
        }
        if (env->types[tid].kind == TY_F80) {       // (RAX keeps the address)
            a.x87(X87_CMP_Z);
            a.setcc(CC_NE, RCX); a.setcc(CC_P, R11); a.or_rr64(R11, RCX); a.movzx_rr8(R11, R11); a.test_rr64(R11, R11);
            return a.jcc_rel32(jump_if_zero ? CC_E : CC_NE);
        }
        if (env->types[tid].kind == TY_I128 || env->types[tid].kind == TY_U128) {
            a.mov_rm64(RCX, RAX, 8);   // (RAX keeps the address: `a ?: b` uses it)
            a.mov_rm64(R11, RAX, 0);
            a.or_rr64(R11, RCX);
            a.test_rr64(R11, R11);
            return a.jcc_rel32(jump_if_zero ? CC_E : CC_NE);
        }
        a.test_rr64(RAX, RAX);
        return a.jcc_rel32(jump_if_zero ? CC_E : CC_NE);
    }
    // With -fprofile the condition is counted in front of its test and behind the jump where that is not taken; no flags are live at either place.
    // With -fprofile-use the jump gets its measured odds.
    // At a `case` or `default` (the cursor behind its colon). -fprofile: counted. -fprofile-use: its weight.
    __device__ __noinline__ uint32_t pgo_case() {
        if (env->prof.mode & 1u) return 0u;
        if (!(env->prof.mode & 2u) || !(env->prof.use & (PROF_USE_ORDER | PROF_USE_REGS | PROF_USE_REGS2))) return 0u;
        uint32_t tok0 = 0u; const uint32_t fs = pgo_fn(tok0);
        if (fs == UINT32_MAX) return 0u;
        const ProfEnt* fe = prof_fn_ent(*env, fs);
        if (!fe || fe->conf != 255u || fe->heat <= PROF_HEAT_NEVER) return 0u;
        const ProfEnt* pe = prof_find(env->prof, prof_site_key(env->syms[fs].name_hash, PROF_K_BR, cur.pos - tok0, PROF_T_CASE));
        return pe ? pe->bias : 1u;
    }
    __device__ __noinline__ uint32_t pgo_branch(uint32_t tid, bool jump_if_zero, uint32_t tag) {
        const uint32_t pos = cur.pos, c = (env->prof.mode & 1u) ? pgo_site(PROF_K_BR, pos, tag, jump_if_zero ? 0u : 1u) : UINT32_MAX;
        pgo_count(c);
        const uint32_t j = emit_branch_cond_slow(tid, jump_if_zero);
        pgo_jump(j, pos, jump_if_zero, tag, c);
        return j;
    }
    __device__ __noinline__ void pgo_jump(uint32_t j, uint32_t pos, bool jump_if_zero, uint32_t tag, uint32_t c) {
        if (c != UINT32_MAX) a.prof_inc(c + 8u);
        if (!(env->prof.mode & 2u) || !(env->prof.use & (PROF_USE_ORDER | PROF_USE_REGS | PROF_USE_REGS2))) return;
        uint32_t tok0 = 0u; const uint32_t fs = pgo_fn(tok0);
        if (fs == UINT32_MAX || fs >= env->max_syms || !env->prof.sums[fs]) return;
        const ProfEnt* pe = prof_find(env->prof, prof_site_key(env->syms[fs].name_hash, PROF_K_BR, pos - tok0, tag));
        if (!pe || !pe->bias) return;
        a.mark_odds(j, jump_if_zero ? 256u - pe->bias : pe->bias);
        // predicted well: it stays a branch (the same share as in pgo_if_biased, as odds)
        if (tag == PROF_T_LOOP || !(env->prof.use & PROF_USE_BRANCH) || (pe->bias > 256u - env->prof.bias_odds && pe->bias < env->prof.bias_odds)) return;
        a.mark_biased(j);
    }
    __device__ __forceinline__ uint32_t emit_branch_cond(uint32_t tid, bool jump_if_zero, uint32_t tag = PROF_T_OTHER) {
        if (env->prof.mode) return pgo_branch(tid, jump_if_zero, tag);
        const TypeRec& t = env->types[tid];
        if (!ty_is_float(t) && !ty_is_wide(t)) {
            a.test_rr64(RAX, RAX);
            return a.jcc_rel32(jump_if_zero ? CC_E : CC_NE);
        }
        return emit_branch_cond_slow(tid, jump_if_zero);
    }

    // Emit symbol address into `dst_reg` (PIE-safe GOTPCREL for userspace, direct PC32 under -mcmodel=kernel!)
    // `for_access`: the address is only the base of a load or store of the object (`x`, `x.f`, `x = v`), not a
    // value the program computes with (`&x`, an array name).
    __device__ __noinline__ void emit_sym_addr(uint8_t dst_reg, uint32_t sid, bool for_access = false) {
        const SymRec& s = env->syms[sid];
        if (s.tls) {
            // The variable's distance from the thread pointer (`initial-exec`: right in programs and libraries; the linker makes a constant of it
            // where it can), plus the thread pointer, which stands at fs:0.
            if (is_kernel_model()) tu_diag(*env, TUD_THREAD_LOCAL);
            const uint8_t t = dst_reg == R11 ? R10 : R11;
            a.mov_rip_got(dst_reg, sid, 1u);
            a.mov_ri64(t, 0ull); a.set_next_seg(2u); a.mov_rm64(t, t, 0);
            a.add_rr64(dst_reg, t);
            return;
        }
        if (is_kernel_model()) {
            if (for_access && s.kind == SYM_VAR && kernel_rip_access) {
                // Reads and writes of a global go through RIP like gcc's: the kernel's early boot code runs
                // at another address than it was linked for and reaches its variables only that way.
                a.lea_rip_reloc(dst_reg, sid, 0, REL_SYM); a.mark_shared();
                return;
            }
            // -mcmodel=kernel: sign-extended 32-bit absolute virtual address (`movq $sym, %dst`, R_X86_64_32S)!
            // Required by early boot (.head.text __startup_64) where RIP is physical while _text/_end are virtual:
            // an address the program asks for (`&x`, `_text`) must be the link-time one.
            a.mov_sym_32s(dst_reg, sid);
        } else if (!sym_via_got(*env, s)) {
            // Local/defined symbol in this TU -> direct RIP-relative LEA (R_X86_64_PC32)!
            a.lea_rip_reloc(dst_reg, sid, 0, REL_SYM);
        } else {
            // External symbol (e.g., stdout, errno, malloc, external globals) -> PIE-safe GOT load!
            a.mov_rip_got(dst_reg, sid);
        }
        if (is_kernel_model() || sym_shared(s)) a.mark_shared();
    }

    // Emit double/float constant into XMM0 via immediate register transfer (zero .rodata bloat!)
    __device__ __noinline__ void emit_float_imm(uint64_t dbl_bits, bool is_f32) {
        if (is_f32) {
            double dv; memcpy(&dv, &dbl_bits, 8);
            float fv = (float)dv;
            uint32_t fb; memcpy(&fb, &fv, 4);
            a.mov_ri32(RAX, fb);
            a.movd_xr(XMM0, RAX);
        } else {
            a.mov_ri64(RAX, dbl_bits);
            a.movq_xr(XMM0, RAX);
        }
    }

    // Helper: detect if [es, ee) is a direct global symbol reference (+ optional struct fields / array index / const offset!)
    __device__ __noinline__ bool try_extract_global_sym_expr(
        uint32_t es, uint32_t ee, bool allow_deref, uint32_t& out_sid, int64_t& out_add)
    {
        uint32_t p = es, e = ee;
        out_add = 0;
        if (p >= e) return false;

        // Peel trailing `[const_idx]` or `+ const` / `- const` BEFORE peeling outer parens/casts!
        // Handles `&((const char *)boot_cpu_data.x86_capability)[bit >> 3]` cleanly!
        bool had_outer_amp = false;
        while (p < e && cur.kinds[p] == TK_LPAREN && e > p + 1 && cur.kinds[e - 1] == TK_RPAREN) {
            int d = 0; bool encloses = true;
            for (uint32_t k = p; k < e - 1; k++) {
                if (cur.kinds[k] == TK_LPAREN) d++;
                else if (cur.kinds[k] == TK_RPAREN) { d--; if (d == 0) { encloses = false; break; } }
            }
            if (encloses) { p++; e--; } else break;
        }
        if (p < e && cur.kinds[p] == TK_AMP) { had_outer_amp = true; p++; }

        // Check trailing `[const_expr]` at end of [p, e)
        int64_t trail_brack_idx = 0;
        bool has_trail_brack = false;
        if (had_outer_amp && e > p + 2 && cur.kinds[e - 1] == TK_RBRACK) {
            int bd = 1;
            uint32_t lb = e - 2;
            while (lb > p && bd > 0) {
                if (cur.kinds[lb] == TK_RBRACK) bd++;
                else if (cur.kinds[lb] == TK_LBRACK) { bd--; if (bd == 0) break; }
                lb--;
            }
            if (bd == 0 && cur.kinds[lb] == TK_LBRACK && is_range_pure_const(lb + 1, e - 1, trail_brack_idx)) {
                has_trail_brack = true;
                e = lb;
            }
        }

        // Peel leading parens, `*`, `&`, and type casts `(const char *)`
        uint32_t cast_elem_sz = 0;
        uint32_t step = 0;              // what `+ 1` adds, by the last cast passed (0: none)
        uint32_t stars = 0;             // `*` that no `&` behind it undoes: each of them wants an array (or a pointer whose target is known)
        bool amp_in = false, cast_in = false;
        bool stripped = true;
        while (stripped && p < e) {
            stripped = false;
            while (p < e && cur.kinds[p] == TK_LPAREN && e > p + 1 && cur.kinds[e - 1] == TK_RPAREN) {
                int d = 0; bool encloses = true;
                for (uint32_t k = p; k < e - 1; k++) {
                    if (cur.kinds[k] == TK_LPAREN) d++;
                    else if (cur.kinds[k] == TK_RPAREN) { d--; if (d == 0) { encloses = false; break; } }
                }
                if (encloses) { p++; e--; stripped = true; } else break;
            }
            if ((allow_deref || had_outer_amp) && p < e && cur.kinds[p] == TK_STAR) { p++; stars++; stripped = true; continue; }
            if (p < e && cur.kinds[p] == TK_AMP) { had_outer_amp = true; amp_in = true; if (stars) stars--; p++; stripped = true; continue; }
            if (p < e && cur.kinds[p] == TK_LPAREN) {
                TokCursor pr{cur.ts, p + 1, e, cur.dscr};
                LocalTypedefTable lt = get_ltabs();
                if (is_type_start(pr, *env, &lt)) {
                    uint32_t ctid = parse_type_name(pr, *env, 0, &lt);
                    if (pr.match(TK_RPAREN) && pr.pos < e) {
                        cast_in = true;
                        step = env->types[ctid].kind == TY_PTR ? env->types[env->types[ctid].base].size : 1u;
                        if (step == 0u) step = 1u;
                        if (cast_elem_sz == 0 && env->types[ctid].kind == TY_PTR) {
                            cast_elem_sz = env->types[env->types[ctid].base].size;
                            if (cast_elem_sz == 0) cast_elem_sz = 1;
                        }
                        p = pr.pos;
                        stripped = true;
                        continue;
                    }
                }
            }
        }

        // `(&sym)->field...` and `(ptr)->field...` (the kernel's static_branch_likely(&key) passes
        // `&(&key)->key`): continue at the identifier; the `) ->` after it then reads as a `.`.
        uint32_t arrow_at = UINT32_MAX;     // position of that `->`
        uint32_t arrow_chain_end = UINT32_MAX;   // first `)` after `&sym.a[1]...`: the chain before it is followed first
        bool arrow_amp = false;             // the parenthesized operand was `&sym`
        if (p + 3 < e && cur.kinds[p] == TK_LPAREN) {
            uint32_t q = p + 1;
            while (q < e && cur.kinds[q] == TK_LPAREN) q++;
            uint32_t depth_p = q - p;
            bool amp = (q < e && cur.kinds[q] == TK_AMP);
            uint32_t id = amp ? q + 1 : q;
            if (id < e && cur.kinds[id] == TK_IDENT) {
                uint32_t r = id + 1, got = 0;
                // `(&sym.member[2].inner)->field`: members and constant indices between the name and the `)`
                if (amp) {
                    while (r < e) {
                        if (cur.kinds[r] == TK_DOT && r + 1 < e && cur.kinds[r + 1] == TK_IDENT) r += 2;
                        else if (cur.kinds[r] == TK_LBRACK) {
                            uint32_t rb = r + 1; int bd = 1;
                            while (rb < e && bd > 0) { if (cur.kinds[rb] == TK_LBRACK) bd++; else if (cur.kinds[rb] == TK_RBRACK) bd--; rb++; }
                            if (bd != 0) break;
                            r = rb;
                        } else break;
                    }
                }
                uint32_t ce = r;
                while (r < e && cur.kinds[r] == TK_RPAREN && got < depth_p) { r++; got++; }
                if (got == depth_p && r + 1 < e && cur.kinds[r] == TK_ARROW && cur.kinds[r + 1] == TK_IDENT) {
                    arrow_at = r; arrow_amp = amp; p = id; arrow_chain_end = ce;
                }
            }
        }
        if (arrow_at == UINT32_MAX && p + 2 < e && cur.kinds[p] == TK_IDENT && cur.kinds[p + 1] == TK_ARROW && cur.kinds[p + 2] == TK_IDENT) {
            arrow_at = p + 1;               // `ptr->field` with a local pointer whose target is known
        }

        if (p < e && cur.kinds[p] == TK_IDENT) {
            uint64_t h = cur.vals[p];
            const char* nm = cur.src + cur.offs[p];
            uint32_t nl = cur.lens[p];
            int32_t li = find_local(h, nm, nl);
            int32_t sid = -1;
            bool from_known_ptr = false;
            if (li >= 0) {
                if (sc->locals[li].kind == 0 && sc->locals[li].known_kind == 2) {
                    // Known compile-time global symbol + offset (e.g. inlined param or local ptr init)!
                    sid = sc->locals[li].known_sym_id;
                    out_add += sc->locals[li].enum_val;
                    from_known_ptr = true;
                } else if (sc->locals[li].kind == 1) {
                    sid = sc->locals[li].rbp_off;
                } else {
                    return false;
                }
            } else {
                sid = tu_find_sym(*env, cur.src, env->sym_hash, h, nm, nl);
            }
            // `(x)->f` needs x to be a pointer whose target is known: `&sym`, or a local known to hold one.
            if (arrow_at != UINT32_MAX && !arrow_amp && !from_known_ptr) return false;
            if (sid >= 0 && (env->syms[sid].kind == SYM_VAR || env->syms[sid].kind == SYM_FUNC)) {
                uint32_t ctid = env->syms[sid].type_id;
                p++;
                if (arrow_at != UINT32_MAX) {
                    if (arrow_chain_end == UINT32_MAX || arrow_chain_end == p) p = arrow_at;
                    // through a known pointer the field belongs to the pointed-to type
                    if (!arrow_amp && li >= 0) {
                        uint32_t ltid = sc->locals[li].type_id;
                        if (ltid < env->max_types && env->types[ltid].kind == TY_PTR) ctid = env->types[ltid].base;
                    }
                }
                // a local pointer whose target is known, and nothing has gone through it yet
                bool at_ptr = from_known_ptr && arrow_at == UINT32_MAX;
                const uint32_t ltid = at_ptr ? sc->locals[li].type_id : 0u;
                const uint32_t lstep = at_ptr && env->types[ltid].kind == TY_PTR ? env->types[env->types[ltid].base].size : 1u;
                // Follow `.field` and `[const_idx]`!
                while (p < e) {
                    if ((cur.kinds[p] == TK_DOT || p == arrow_at) && p + 1 < e && cur.kinds[p + 1] == TK_IDENT) {
                        FieldRec f{}; uint32_t ex = 0;
                        if (tu_find_field(*env, cur.src, ctid, cur.vals[p + 1], cur.src + cur.offs[p + 1], cur.lens[p + 1], f, ex)) {
                            out_add += (int64_t)(f.offset + ex);
                            ctid = f.type_id;
                        }
                        p += 2;
                    } else if (cur.kinds[p] == TK_LBRACK) {
                        uint32_t rb = p + 1; int bd = 1;
                        while (rb < e && bd > 0) { if (cur.kinds[rb] == TK_LBRACK) bd++; else if (cur.kinds[rb] == TK_RBRACK) bd--; rb++; }
                        int64_t bidx = 0;
                        if (at_ptr) { if (env->types[ltid].kind != TY_PTR) return false; ctid = ltid; }
                        else if (env->types[ctid].kind == TY_PTR) return false;      // (the element is where the pointer points, not behind the pointer)
                        if (bd == 0 && is_range_pure_const(p + 1, rb - 1, bidx)) {
                            uint32_t esz = (env->types[ctid].kind == TY_ARRAY || at_ptr) ? env->types[env->types[ctid].base].size : 1;
                            if (env->types[ctid].kind == TY_ARRAY || at_ptr) ctid = env->types[ctid].base;
                            at_ptr = false;
                            out_add += bidx * (int64_t)(esz ? esz : 1);
                            p = rb;
                        } else return false;
                    } else if (arrow_at != UINT32_MAX && p == arrow_chain_end && p < arrow_at) {
                        p = arrow_at;       // end of the chain inside the parentheses: on to `->field`
                    } else break;
                }
                // `*pi`, `&pi[1]`, `*s.p` with a pointer in memory: its value is not known here
                if (amp_in && cast_in && stars) return false;
                if (has_trail_brack && !amp_in && !at_ptr && env->types[ctid].kind != TY_ARRAY) return false;
                uint32_t unit = at_ptr ? lstep : env->types[ctid].kind == TY_ARRAY ? env->types[env->types[ctid].base].size : 1u;   // of `+ 1`
                for (uint32_t k = at_ptr ? 1u : 0u; k < stars; k++) {
                    if (env->types[ctid].kind == TY_FUNC) break;
                    if (env->types[ctid].kind != TY_ARRAY) return false;
                    ctid = env->types[ctid].base;
                }
                if (had_outer_amp && !at_ptr) unit = env->types[ctid].size;
                if (step) unit = step;
                if (has_trail_brack) {
                    uint32_t esz = cast_elem_sz ? cast_elem_sz : at_ptr ? lstep :
                                   ((env->types[ctid].kind == TY_ARRAY || env->types[ctid].kind == TY_PTR) ? env->types[env->types[ctid].base].size : 1);
                    out_add += trail_brack_idx * (int64_t)(esz ? esz : 1);
                }
                bool ok_addr = allow_deref || had_outer_amp || from_known_ptr ||
                               env->syms[sid].kind == SYM_FUNC ||
                               (ctid < env->max_types && env->types[ctid].kind == TY_ARRAY);
                if (!ok_addr) return false;
                if (p == e) { out_sid = (uint32_t)sid; return true; }
                if (p + 1 < e && (cur.kinds[p] == TK_PLUS || cur.kinds[p] == TK_MINUS)) {
                    int64_t delta = 0;
                    if (is_range_pure_const(p + 1, e, delta)) {
                        out_sid = (uint32_t)sid;
                        if (unit > 1u) delta *= (int64_t)unit;
                        out_add += (cur.kinds[p] == TK_MINUS) ? -delta : delta;
                        return true;
                    }
                }
            }
        }
        return false;
    }

    // Outlined cold inliner for `is_inline_asm == 1` & `is_inline_asm == 4` (keeps gen_call tiny & low-stack!)
    __device__ __noinline__ bool try_gen_call_inline(int32_t direct_sym, int depth, ExprVal& out_val) {
        if constexpr (ENABLE_INLINE_ASM) {
            uint32_t hbs_raw = env->syms[direct_sym].body_start & 0x7FFFFFFFu;
            const TokenStreamSoA* hts = (env->syms[direct_sym].body_start & 0x80000000u)
                                        ? pch_ts : (wave_ts ? wave_ts : cur.ts);
            if (env->syms[direct_sym].type_id < env->max_types &&
                hts && hbs_raw < env->syms[direct_sym].body_end &&
                env->syms[direct_sym].body_end < hts->total_tokens) {
                const SymRec& hs = env->syms[direct_sym];
                const TypeRec& hft = env->types[hs.type_id];
                uint32_t nparams = (hft.kind == TY_FUNC) ? hft.members_count : 0;
                uint32_t arg_s[16], arg_e[16];
                int nargs = 0;
                uint32_t save_call_pos = cur.pos;
                cur.match(TK_LPAREN);
                while (cur.pos < cur.end && cur.kind() != TK_RPAREN && cur.kind() != TK_EOF) {
                    uint32_t as = cur.pos;
                    int pd = 0, bd = 0;
                    while (cur.pos < cur.end) {
                        uint8_t tk = cur.kind();
                        if (tk == TK_LPAREN) pd++;
                        else if (tk == TK_RPAREN) { if (pd == 0) break; pd--; }
                        else if (tk == TK_LBRACE) bd++;
                        else if (tk == TK_RBRACE) { if (bd > 0) bd--; }
                        else if (tk == TK_COMMA && pd == 0 && bd == 0) break;
                        cur.pos++;
                    }
                    if (nargs < 16) { arg_s[nargs] = as; arg_e[nargs] = cur.pos; nargs++; }
                    if (!cur.match(TK_COMMA)) break;
                }
                cur.match(TK_RPAREN);

                // For `is_inline_asm == 4`, ONLY inline at depth 0 if an argument ACTUALLY tested in `if(...)`
                // (`if_param_mask` stored in `hs.val`) is a known compile-time constant!
                bool do_inline = (hs.is_inline_asm == 1);
                bool callee_in_pch = (hs.body_start & 0x80000000u) != 0;
                uint32_t bs_raw = hs.body_start & 0x7FFFFFFFu;
                uint32_t callee_toks = (hs.body_end > bs_raw) ? (hs.body_end - bs_raw) : 0u;
                uint32_t need_ir = callee_toks * 6u + 384u;
                if (!do_inline && hs.is_inline_asm == 4 && inline_depth == 0 && nargs <= 16 &&
                    a.pos + need_ir < a.cap) {
                    uint32_t pmask = (hs.val != 0) ? (uint32_t)hs.val : 0xFFu;
                    for (uint32_t i = 0; i < nparams && (int)i < nargs && i < 16; i++) {
                        if (i < 8u && !(pmask & (1u << i))) continue;
                        int64_t dummy_cv = 0;
                        if (arg_s[i] < arg_e[i] && is_range_const_bool(arg_s[i], arg_e[i], dummy_cv)) {
                            do_inline = true;
                            break;
                        }
                    }
                }
                // Plain helpers (class 5): matching arity, room in the IR buffer, and within this function's
                // budget of absorbed callee tokens. Small bodies get a little more of the budget than large ones
                // so that leaf accessors still inline after a large body was taken. A callee that is already
                // being inlined further up (mutual recursion) is called instead.
                if (!do_inline && hs.is_inline_asm == 5) {
                    const bool always = ((uint64_t)hs.val >> 63) != 0ull;
                    const uint32_t tab_n = (uint32_t)((uint64_t)hs.val >> 32) & 0x1FFFFFFFu;   // (tables are no code; need_ir above counts them)
                    callee_toks -= tab_n;
                    // Its only call; and that call stands in code of which there is one copy.
                    bool once = (((uint64_t)hs.val >> 62) & 1ull) != 0ull;
                    for (uint32_t i = 0; once && i < inline_depth && i < INL5_MAX_DEPTH; i++) once = (((uint64_t)env->syms[inl_active[i]].val >> 62) & 1ull) != 0ull;
                    const uint32_t budget = inl5_cap;
                    const uint32_t lim = (callee_toks <= INL5_SMALL_TOKS) ? (budget + (budget >> 1)) : budget;
                    int rej = -1;
                    const uint32_t pgo_rule = pgo_inline_rule(direct_sym, callee_toks);   // 0 without -fprofile-use
                    const uint32_t self_n = (uint32_t)((uint64_t)hs.val & 0xFFFFFFFFull);   // calls of itself in the callee's body
                    if (nargs != (int)nparams || nparams > 16u) rej = 2;      // (more than 8: always_inline only, see the classification)
                    else if (a.pos + need_ir + 256u >= a.cap) rej = 3;
                    else if (self_n != 0u || direct_sym == (int32_t)func_sym_id) {
                        // Copies of a recursive function inside itself, the same number of levels everywhere. Not
                        // into other functions, and not from within another inlined body (which would multiply them).
                        rej = 6;
                        if (self_n != 0u && direct_sym == (int32_t)func_sym_id && !inl5_chunk &&
                            inline_depth < inl5_self_levels(env->compile_flags, callee_toks + 1u, self_n)) {
                            rej = -1;
                            for (uint32_t i = 0; i < inline_depth; i++) if (inl_active[i] != direct_sym) rej = 6;
                        }
                    }
                    else if (inl5_toks + callee_toks > lim) rej = 4;
                    else if ((pgo_rule == 1u && !once && !always) || (!once && (((uint64_t)hs.val >> 61) & 1ull) != 0ull)) rej = 7;
                    else if (tab_n && !inl5_in_loop()) rej = 7;            // every copy brings its own table: only where it pays
                    else if (pgo_rule != 2u && !always && !once && callee_toks > ((hs.linkage == LINK_STATIC || inl5_cold_toks(env->compile_flags) < INL5_EXT_COLD_TOKS) ? inl5_cold_toks(env->compile_flags) : INL5_EXT_COLD_TOKS) && !inl5_in_loop()) rej = 7;
                    else if (inline_depth >= INL5_MAX_DEPTH) rej = 5;
                    else {
                        for (uint32_t i = 0; i < inline_depth && i < INL5_MAX_DEPTH; i++) {
                            if (inl_active[i] == direct_sym) { rej = 6; break; }
                        }
                    }
                    if (rej < 0) {
                        do_inline = true;
                        if (self_n == 0u) inl5_toks += callee_toks;
                        if (prof) { prof->inl5[0]++; prof->inl5[1] += callee_toks; }
                    } else if (prof) {
                        prof->inl5[rej]++;
                    }
                }
                if (!do_inline) {
                    cur.pos = save_call_pos;
                    return false;
                }
                uint64_t pt_inl0 = (prof && inline_depth == 0) ? clock64() : 0ULL;
                if (prof) {
                    if (hs.is_inline_asm == 1) prof->cnt_inl1++;
                    else if (hs.is_inline_asm == 4) prof->cnt_inl4++;
                    prof->toks_inl += callee_toks;
                }
                uint8_t  pknown[16];
                int32_t  pksym[16];
                int64_t  pcval[16];
                int32_t  pslot[16];
                uint32_t ptids[16];
                TokCursor saved_caller = cur;
                const TailLoop saved_tl = tl;
                const bool tl_on = hs.is_inline_asm == 5 && tl_wanted((uint32_t)direct_sym, hft, hts, bs_raw, hs.body_end);
                for (uint32_t i = 0; i < nparams && i < 16 && (hft.members_start + i) < env->max_params; i++) {
                    const FuncParamRec& pr = env->params[hft.members_start + i];
                    ptids[i] = pr.type_id;
                    const TypeRec& pt = env->types[pr.type_id];
                    pslot[i] = alloc_stack(pt.size ? pt.size : 8, pt.align ? pt.align : 8);
                    pknown[i] = 0; pksym[i] = -1; pcval[i] = 0;
                    if ((int)i < nargs && arg_s[i] < arg_e[i]) {
                        int64_t cv = 0;
                        uint32_t gsid = 0; int64_t gadd = 0;
                        if (!ty_is_agg(pt) && is_range_const_bool(arg_s[i], arg_e[i], cv) && known_fit(pr.type_id, cv)) {
                            a.mov_ri64(RAX, (uint64_t)cv);
                            emit_store(pr.type_id, RBP, pslot[i]);
                            pknown[i] = 1;
                            pcval[i] = cv;
                        } else if (!ty_is_agg(pt) &&
                                   // (a plain helper only takes this path for an argument without arithmetic, e.g. `&obj.member`)
                                   (hs.is_inline_asm != 5 || !inl5_arg_has_arith(arg_s[i], arg_e[i])) &&
                                   try_extract_global_sym_expr(arg_s[i], arg_e[i], false, gsid, gadd)) {
                            emit_sym_addr(RAX, gsid);
                            if (gadd != 0) a.add_ri64(RAX, (int32_t)gadd);
                            emit_store(pr.type_id, RBP, pslot[i]);
                            pknown[i] = 2;
                            pksym[i] = (int32_t)gsid;
                            pcval[i] = gadd;
                        } else {
                            cur.pos = arg_s[i]; cur.end = arg_e[i];
                            if (arg_e[i] == arg_s[i] + 1u && cur.kind() == TK_IDENT && pt.kind == TY_PTR) {      // a local array: see unr_local_array
                                const int32_t al = find_local(cur.tok_val(), cur.tok_str(), cur.tok_len());
                                if (al >= 0 && sc->locals[al].kind == 0 && (env->types[sc->locals[al].type_id].kind == TY_ARRAY ||
                                                                            (sc->locals[al].known_kind == 0 && sc->locals[al].enum_val == LV_TO_ARRAY))) pcval[i] = LV_TO_ARRAY;
                            }
                            ExprVal av = gen_assign(depth + 1);
                            uint32_t dt = ty_decay(*env, av.type_id);
                            if (!ty_is_agg(pt) || ty_is_wide(pt)) emit_cast(dt, pr.type_id);
                            emit_store(pr.type_id, RBP, pslot[i]);
                        }
                    }
                }

                // All arguments are evaluated: from here to the end of the body the caller's names are out of scope.
                const uint32_t saved_vis_l = vis_local_base, saved_vis_t = vis_ltd_base;
                vis_local_base = num_locals;
                vis_ltd_base   = num_ltypedefs;
                push_scope();
                for (uint32_t i = 0; i < nparams && i < 16 && (hft.members_start + i) < env->max_params; i++) {
                    const FuncParamRec& pr = env->params[hft.members_start + i];
                    bool over = false;
                    if (pr.name_len > 0 && env->types[ptids[i]].align > 16u) {        // (its scope is the body of the function that is called)
                        const TokCursor at = cur;
                        cur = TokCursor{hts, bs_raw, hs.body_end, cur.dscr};
                        over = over_local(pr.name_hash, pr.name_off, pr.name_len, ptids[i], pslot[i]);
                        cur = at;
                    }
                    if (pr.name_len > 0 && !over) {
                        const bool fixed = !tl_on && pknown[i] == 1 && !is_kernel_model() && fixed_type(ptids[i]) && never_changed(pr.name_hash, pr.name_len, hts, bs_raw, hs.body_end);
                        add_local(pr.name_hash, pr.name_off, pr.name_len, ptids[i], pslot[i], 0, tl_on ? 0 : pcval[i], (tl_on || fixed) ? (uint8_t)0 : pknown[i], tl_on ? -1 : pksym[i]);   // (a jump back brings other values)
                        if (fixed) fixed_local(num_locals - 1u, pcval[i]);
                    }
                }
                uint32_t saved_ret_tid = ret_tid;
                uint32_t saved_ret_base = num_rets;
                uint32_t saved_fn_lbase = fn_local_base;
                uint32_t saved_inline_id = cur_inline_id;
                int32_t  saved_sret = sret_rbp_off;
                bool     saved_term = stmt_terminated;
                ret_tid = hft.base;
                fn_local_base = num_locals;
                const uint32_t saved_body_tok = body_tok, saved_body_end = body_end;
                body_tok = bs_raw; body_end = hs.body_end + 1;
                cur_inline_id = ++inline_seq;
                // Struct tags declared in the inlined body are local to this inlined instance: without
                // its own salt, `struct T` from one inlined helper would be visible in the next one.
                DeclScratchHdr* inl_tag_d = (DeclScratchHdr*)cur.dscr;
                const uint32_t saved_tag_salt = inl_tag_d ? inl_tag_d->func_tag_salt : 0u;
                if (inl_tag_d && saved_tag_salt)
                    inl_tag_d->func_tag_salt = (saved_tag_salt ^ (cur_inline_id * 0x9E3779B1u)) | 0x80000000u;
                sret_rbp_off = 0;
                const TypeRec& inl_rt = env->types[hft.base];
                bool inl_is_agg = (ty_is_agg(inl_rt) && inl_rt.size > 0);
                int32_t inl_ret_slot = 0;
                bool inl_over = false;
                SysvClass inl_rc{};
                if (inl_is_agg) {
                    inl_rc = classify_sysv_agg(*env, hft.base);
                    inl_over = inl_rc.n_eightbytes == 0 && over_aligned(hft.base, inl_rt.align);
                    inl_ret_slot = inl_over ? over_slot(inl_rt.size, inl_rt.align) : alloc_stack(inl_rt.size, inl_rt.align);
                    if (inl_rc.n_eightbytes == 0) {
                        int32_t sret_ptr_slot = alloc_stack(8, 8);
                        if (inl_over) over_addr(inl_ret_slot, inl_rt.size, (int64_t)inl_rt.align << 32); else a.lea(RAX, RBP, inl_ret_slot, inl_rt.size);
                        a.mov_mr64(RBP, sret_ptr_slot, RAX);
                        sret_rbp_off = sret_ptr_slot;
                    }
                }
                if (inline_depth < INL5_MAX_DEPTH) inl_active[inline_depth] = direct_sym;
                inline_depth++;
                const uint32_t saved_fn_loops = fn_loops;
                fn_loops = loop_depth;

                if (callee_in_pch && pch_ts) {
                    cur = TokCursor{pch_ts, bs_raw, hs.body_end + 1, cur.dscr};
                } else if (!callee_in_pch && wave_ts) {
                    cur = TokCursor{wave_ts, bs_raw, hs.body_end + 1, cur.dscr};
                } else {
                    cur.pos = bs_raw;
                    cur.end = hs.body_end + 1;
                }
                // F: a body with something volatile in it gets no access facts; the caller's statement goes on as it was
                const bool fx_save_fn = fx_plain_fn, fx_save_st = fx_plain;
                fx_enter_toks(cur.ts, cur.pos, cur.end);
                const_memo_epoch++;
                const_local_gen++;
                if (env->prof.mode & 1u) pgo_count(pgo_site(PROF_K_FN, cur.pos));   // -fprofile: an entry of the callee
                tl.top = UINT32_MAX;
                if (tl_on) tl_open((uint32_t)direct_sym, pslot, ptids, nparams);
                gen_stmt(depth + 1);
                if (tl_on) fx_loop_out();
                tl = saved_tl;
                fx_plain_fn = fx_save_fn; fx_plain = fx_save_st; a.f_nonvol(fx_plain);   // F
                const_memo_epoch++;
                const_local_gen++;

                inline_depth--;
                fn_loops = saved_fn_loops;
                uint32_t inline_end = a.pos;
                for (uint32_t ri = saved_ret_base; ri < num_rets; ri++) {
                    a.patch_branch(sc->ret_patches[ri], inline_end);
                }
                if (inl_is_agg) {
                    if (inl_rc.n_eightbytes > 0) {
                        int gp_r = 0, fp_r = 0;
                        if (inl_rc.lo == SYSV_INT) { a.mov_mr64(RBP, inl_ret_slot, gp_r == 0 ? RAX : RDX); gp_r++; }
                        else if (inl_rc.lo == SYSV_SSE) { abi_st(RBP, inl_ret_slot, (uint8_t)fp_r++, inl_rc.hi, inl_rc.n_eightbytes); }
                        if (inl_rc.n_eightbytes == 2) {
                            if (inl_rc.hi == SYSV_INT) { a.mov_mr64(RBP, inl_ret_slot + 8, gp_r == 0 ? RAX : RDX); gp_r++; }
                            else if (inl_rc.hi == SYSV_SSE) { a.movsd_mx(RBP, inl_ret_slot + 8, (uint8_t)fp_r++); }
                        }
                    }
                    if (inl_over) over_addr(inl_ret_slot, inl_rt.size, (int64_t)inl_rt.align << 32); else a.lea(RAX, RBP, inl_ret_slot, inl_rt.size);
                }
                num_rets = saved_ret_base;
                ret_tid = saved_ret_tid;
                fn_local_base = saved_fn_lbase;
                body_tok = saved_body_tok; body_end = saved_body_end;
                cur_inline_id = saved_inline_id;
                if (inl_tag_d) inl_tag_d->func_tag_salt = saved_tag_salt;
                sret_rbp_off = saved_sret;
                stmt_terminated = saved_term;
                pop_scope(false, !inl_is_agg);
                vis_local_base = saved_vis_l;
                vis_ltd_base   = saved_vis_t;
                cur = saved_caller;
                if (prof && inline_depth == 0) prof->clk_inline += (clock64() - pt_inl0);
                out_val = {hft.base, false, 0, 0};
                return true;
            }
        }
        return false;
    }

    // memcpy / memmove / memset with a small constant size: plain moves instead of a library call.
    // `which`: 0 = memcpy, 1 = memmove, 2 = memset. `cur` is at the '('. Returns false (cursor untouched)
    // when the call does not qualify.
    // abs / labs / llabs of the C library as four register instructions instead of a call.
    // On entry cur is at the `(` of the call. wide: the argument and result are 64-bit.
    __device__ __noinline__ bool try_gen_abs_builtin(bool wide, int depth, ExprVal& out_val) {
        if (cur.kind() != TK_LPAREN) return false;
        uint32_t q = cur.pos + 1u, rp = 0u;
        const uint32_t as = q;
        {
            int pd = 0, bd = 0;
            while (q < cur.end) {
                const uint8_t tk = cur.kinds[q];
                if (tk == TK_LPAREN) pd++;
                else if (tk == TK_RPAREN) { if (pd == 0) { rp = q; break; } pd--; }
                else if (tk == TK_LBRACE) bd++;
                else if (tk == TK_RBRACE) { if (bd > 0) bd--; }
                else if (tk == TK_COMMA && pd == 0 && bd == 0) return false;   // not one argument
                q++;
            }
        }
        if (rp == 0u || as >= rp) return false;
        TokCursor saved = cur;
        cur.pos = as; cur.end = rp;
        ExprVal av = gen_assign(depth + 1);          // RAX = argument
        const uint32_t dt = ty_decay(*env, av.type_id);
        if (dt >= env->max_types || ty_is_agg(env->types[dt]) || ty_is_float(env->types[dt])) { cur = saved; return false; }
        emit_cast(dt, wide ? TID_I64 : TID_I32);
        if (!wide) emit_cast(TID_I32, TID_I64);     // sign-extend, then work in 64 bits
        a.mov_rr64(RCX, RAX);
        a.sar_i64(RCX, 63);
        a.xor_rr64(RAX, RCX);
        a.sub_rr64(RAX, RCX);
        if (!wide) emit_cast(TID_I64, TID_I32);     // abs(INT_MIN) wraps to INT_MIN like the library's
        cur = saved;
        cur.pos = rp + 1u;
        out_val = {wide ? (uint32_t)TID_I64 : (uint32_t)TID_I32, false, 0, 0};
        return true;
    }

    // fma(a, b, c): arguments s[i]..e[i], rp: the closing parenthesis.
    __device__ __noinline__ bool gen_fma(bool f32, const uint32_t* s, const uint32_t* e, uint32_t rp, int depth, ExprVal& out_val) {
        if (!(env->tgt.isa & TGT_FMA)) return false;
        for (int i = 0; i < 3; i++) if (s[i] >= e[i]) return false;
        const uint32_t ft = f32 ? (uint32_t)TID_F32 : (uint32_t)TID_F64;
        const int32_t k0 = alloc_stack(8, 8), k1 = alloc_stack(8, 8);
        const TokCursor saved = cur;
        for (int i = 0; i < 3; i++) {
            cur.pos = s[i]; cur.end = e[i];
            const ExprVal v = gen_assign(depth + 1);
            emit_cast(ty_decay(*env, v.type_id), ft);
            if (i < 2) { if (f32) a.movss_mx(RBP, i ? k1 : k0, XMM0); else a.movsd_mx(RBP, i ? k1 : k0, XMM0); }
        }
        cur = saved; cur.pos = rp + 1u;
        if (f32) { a.movss_xm(XMM1, RBP, k0); a.movss_xm(XMM2, RBP, k1); } else { a.movsd_xm(XMM1, RBP, k0); a.movsd_xm(XMM2, RBP, k1); }
        a.vec_insn(vec_fma(2u, false, false, true, !f32), 0, XMM0, XMM1, XMM2, 0, false, 0, 0);      // XMM0 += XMM1 * XMM2
        out_val = {ft, false, 0, 0};
        return true;
    }

    // Library math in line: fabs, sqrt, the classification builtins and __builtin_assume_aligned.
    // On entry cur is at the `(` of the call; false = not handled, nothing emitted, cursor untouched.
    //   MB_FABS / MB_FABSF    clear the sign bit
    //   MB_SQRT / MB_SQRTF    sqrtsd / sqrtss; the library is called only when the result is a NaN (a
    //                         negative argument, for which it sets errno, or a NaN argument), so the
    //                         program sees exactly what the library call would have given it
    //   MB_FABSL / MB_SQRTL   the same for long double
    //   MB_ISNAN .. MB_SIGNBIT  type-generic: tested on the bits of a float, a double or a long double
    //   MB_FMA / MB_FMAF      one vfmadd231sd / ss, when the target has FMA (the library's fma sets no errno, gcc does the same)
    //   MB_ALIGNED            __builtin_assume_aligned(p, n [, off]): its first argument
    enum { MB_FABS = 0, MB_FABSF, MB_SQRT, MB_SQRTF, MB_ISNAN, MB_ISFINITE, MB_ISINF, MB_ISINF_SIGN, MB_SIGNBIT, MB_ALIGNED, MB_FABSL, MB_SQRTL, MB_FMA, MB_FMAF };
    __device__ __noinline__ bool try_gen_math_builtin(int which, int depth, ExprVal& out_val) {
        if (cur.kind() != TK_LPAREN) return false;
        uint32_t arg_s[3], arg_e[3];
        int nargs = 0;
        uint32_t q = cur.pos + 1u, rp = 0u;
        {
            int pd = 0, bd = 0;
            uint32_t as = q;
            while (q < cur.end) {
                const uint8_t tk = cur.kinds[q];
                if (tk == TK_LPAREN) pd++;
                else if (tk == TK_RPAREN) { if (pd == 0) { if (nargs < 3) { arg_s[nargs] = as; arg_e[nargs] = q; } nargs++; rp = q; break; } pd--; }
                else if (tk == TK_LBRACE) bd++;
                else if (tk == TK_RBRACE) { if (bd > 0) bd--; }
                else if (tk == TK_COMMA && pd == 0 && bd == 0) { if (nargs < 3) { arg_s[nargs] = as; arg_e[nargs] = q; } nargs++; as = q + 1u; }
                q++;
            }
        }
        if (rp == 0u) return false;
        if (which == MB_ALIGNED) {
            if (nargs != 2 && nargs != 3) return false;
            for (int i = 1; i < nargs; i++) {       // the alignment arguments are constants: nothing to evaluate
                int64_t cv = 0;
                if (arg_s[i] >= arg_e[i] || !is_range_const_bool(arg_s[i], arg_e[i], cv)) return false;
            }
        } else if (which >= MB_FMA) return nargs == 3 && gen_fma(which == MB_FMAF, arg_s, arg_e, rp, depth, out_val);
        else if (nargs != 1) return false;
        if (arg_s[0] >= arg_e[0]) return false;
        // An aggregate argument is an error in the program; leave it to the ordinary call.
        TokCursor saved = cur;
        cur.pos = arg_s[0]; cur.end = arg_e[0];
        ExprVal av = gen_assign(depth + 1);          // RAX or XMM0 = argument
        cur = saved;
        cur.pos = rp + 1u;
        const uint32_t dt = ty_decay(*env, av.type_id);
        if (which == MB_ALIGNED) {
            emit_cast(dt, TID_VOIDPTR);
            out_val = {TID_VOIDPTR, false, 0, 0};
            return true;
        }
        if (which == MB_FABSL || which == MB_SQRTL) {
            emit_cast(dt, TID_F80);
            out_val = {TID_F80, false, 0, 0};
            if (which == MB_FABSL) { f80_result(f80_in_st0() ? X87_ABS_S : X87_ABS); return true; }
            const int32_t p = alloc_stack(8, 8), d = alloc_stack(16, 16);
            a.mov_mr64(RBP, p, RAX);
            a.lea(RDX, RBP, d, 16);
            a.x87(X87_SQRT); a.x87(X87_STORE);
            a.lea(RAX, RBP, d, 16); a.mov_rr64(RCX, RAX);
            a.x87(X87_CMP_EQ);
            const uint32_t j_ok = a.jcc_rel32(CC_NP);
            a.mov_rm64(RAX, RBP, p); f80_end = UINT32_MAX;
            f80_call1("sqrtl", TID_F80);
            a.lea(RDX, RBP, d, 16);
            a.x87(X87_TAKE);
            a.patch_branch(j_ok, a.pos);
            a.lea(RAX, RBP, d, 16);
            return true;
        }
        if (which >= MB_ISNAN && dt < env->max_types && env->types[dt].kind == TY_F80) { f80_classify(which); out_val = {TID_I32, false, 0, 0}; return true; }
        bool f32 = (which == MB_FABSF || which == MB_SQRTF);
        if (which >= MB_ISNAN) f32 = (dt < env->max_types && ty_is_f32r(env->types[dt]));
        emit_cast(dt, f32 ? TID_F32 : TID_F64);
        if (which == MB_FABS || which == MB_FABSF) {
            if (f32) { a.movd_rx(RAX, XMM0); a.and_ri32(RAX, 0x7FFFFFFF); a.movd_xr(XMM0, RAX); }
            else     { a.movq_rx(RAX, XMM0); a.shl_i64(RAX, 1); a.shr_i64(RAX, 1); a.movq_xr(XMM0, RAX); }
            out_val = {f32 ? (uint32_t)TID_F32 : (uint32_t)TID_F64, false, 0, 0};
            return true;
        }
        if (which == MB_SQRT || which == MB_SQRTF) {
            const int32_t sym = find_or_add_extern_func(f32 ? "sqrtf" : "sqrt", f32 ? 5u : 4u, f32 ? TID_F32 : TID_F64);
            const int32_t f0 = frame_used;
            const int32_t slot = alloc_stack(8, 8);
            if (f32) { a.movss_mx(RBP, slot, XMM0); a.sqrtss(XMM0, XMM0); a.ucomiss(XMM0, XMM0); }
            else     { a.movsd_mx(RBP, slot, XMM0); a.sqrtsd(XMM0, XMM0); a.ucomisd(XMM0, XMM0); }
            const uint32_t j_ok = a.jcc_rel32(CC_NP);
            // the rare path, laid out as gen_call lays out a call (stack re-aligned, argument register
            // loaded directly in front of the CALL)
            a.mov_rr64(R11, RSP);
            a.sub_ri64(RSP, 16);
            a.and_ri64(RSP, -16);
            a.mov_mr64(RSP, 0, R11);
            if (f32) a.movss_xm(XMM0, RBP, slot); else a.movsd_xm(XMM0, RBP, slot);
            a.call_sym((uint32_t)sym);
            a.mov_rm64(RSP, RSP, 0);
            a.patch_branch(j_ok, a.pos);
            frame_used = f0;
            out_val = {f32 ? (uint32_t)TID_F32 : (uint32_t)TID_F64, false, 0, 0};
            return true;
        }
        if (which == MB_ISNAN) {
            if (f32) a.ucomiss(XMM0, XMM0); else a.ucomisd(XMM0, XMM0);
            a.setcc(CC_P, RAX);
            a.movzx_rr8(RAX, RAX);
            out_val = {TID_I32, false, 0, 0};
            return true;
        }
        // RAX = the value's bits with the sign bit on top; RCX = the same without the sign bit, so that
        // every finite value is below K, an infinity equals K and a NaN is above it.
        if (f32) { a.movd_rx(RAX, XMM0); a.shl_i64(RAX, 32); }
        else     { a.movq_rx(RAX, XMM0); }
        if (which == MB_SIGNBIT) {
            a.shr_i64(RAX, 63);
            out_val = {TID_I32, false, 0, 0};
            return true;
        }
        a.mov_rr64(RCX, RAX);
        a.shl_i64(RCX, 1);
        a.mov_ri64(RDX, f32 ? 0xFF00000000000000ull : 0xFFE0000000000000ull);
        a.cmp_rr64(RCX, RDX);
        if (which == MB_ISINF_SIGN) {
            a.setcc(CC_E, RCX);
            a.movzx_rr8(RCX, RCX);
            a.sar_i64(RAX, 63);
            a.or_ri64(RAX, 1);                       // +1 or -1
            a.imul_rr64(RAX, RCX);
        } else {
            a.setcc(which == MB_ISFINITE ? CC_B : CC_E, RAX);
            a.movzx_rr8(RAX, RAX);
        }
        out_val = {TID_I32, false, 0, 0};
        return true;
    }

    // The __builtin_ spellings handled by try_gen_math_builtin (h = hash of the name, nl = its length).
    __device__ __noinline__ int math_builtin_by_name(uint64_t h, uint32_t nl) {
        if (nl == 14u && h == fc_cexpr_hash("__builtin_fabs")) return MB_FABS;
        if (nl == 15u && h == fc_cexpr_hash("__builtin_fabsf")) return MB_FABSF;
        if (nl == 14u && h == fc_cexpr_hash("__builtin_sqrt")) return MB_SQRT;
        if (nl == 15u && h == fc_cexpr_hash("__builtin_sqrtf")) return MB_SQRTF;
        if (nl == 15u && h == fc_cexpr_hash("__builtin_isnan")) return MB_ISNAN;
        if (nl == 18u && h == fc_cexpr_hash("__builtin_isfinite")) return MB_ISFINITE;
        if (nl == 15u && h == fc_cexpr_hash("__builtin_isinf")) return MB_ISINF;
        if (nl == 20u && h == fc_cexpr_hash("__builtin_isinf_sign")) return MB_ISINF_SIGN;
        if (nl == 17u && h == fc_cexpr_hash("__builtin_signbit")) return MB_SIGNBIT;
        if (nl == 18u && (h == fc_cexpr_hash("__builtin_signbitf") || h == fc_cexpr_hash("__builtin_signbitl"))) return MB_SIGNBIT;
        if (nl == 15u && h == fc_cexpr_hash("__builtin_fabsl")) return MB_FABSL;
        if (nl == 15u && h == fc_cexpr_hash("__builtin_sqrtl")) return MB_SQRTL;
        if (nl == 13u && h == fc_cexpr_hash("__builtin_fma")) return MB_FMA;
        if (nl == 14u && h == fc_cexpr_hash("__builtin_fmaf")) return MB_FMAF;
        if (nl == 24u && h == fc_cexpr_hash("__builtin_assume_aligned")) return MB_ALIGNED;
        return -1;
    }

    __device__ __noinline__ bool try_gen_mem_builtin(int which, int depth, ExprVal& out_val) {
        if (cur.kind() != TK_LPAREN) return false;
        uint32_t arg_s[4], arg_e[4];
        int nargs = 0;
        uint32_t q = cur.pos + 1u;
        uint32_t rp = 0u;
        {
            int pd = 0, bd = 0;
            uint32_t as = q;
            while (q < cur.end) {
                uint8_t tk = cur.kinds[q];
                if (tk == TK_LPAREN) pd++;
                else if (tk == TK_RPAREN) { if (pd == 0) { if (nargs < 4) { arg_s[nargs] = as; arg_e[nargs] = q; } nargs++; rp = q; break; } pd--; }
                else if (tk == TK_LBRACE) bd++;
                else if (tk == TK_RBRACE) { if (bd > 0) bd--; }
                else if (tk == TK_COMMA && pd == 0 && bd == 0) { if (nargs < 4) { arg_s[nargs] = as; arg_e[nargs] = q; } nargs++; as = q + 1u; }
                q++;
            }
        }
        if (rp == 0u || nargs != 3) return false;
        for (int i = 0; i < 3; i++) if (arg_s[i] >= arg_e[i]) return false;
        int64_t n = 0;
        if (!is_range_const_bool(arg_s[2], arg_e[2], n) || n < 1 || n > (int64_t)env->tgt.memcpy_inline_max) return false;
        int64_t fill = 0;
        if (which == 2 && !is_range_const_bool(arg_s[1], arg_e[1], fill)) return false;
        if (which == 1 && !(n == 1 || n == 2 || n == 4 || n == 8 || n == 16)) return false;

        TokCursor saved = cur;
        cur.pos = arg_s[0]; cur.end = arg_e[0];
        gen_assign(depth + 1);                      // RAX = dst
        const uint32_t sz = (uint32_t)n;
        if (which == 2) {
            a.push(R11);
            uint64_t pat = (uint64_t)(uint8_t)fill * 0x0101010101010101ull;
            a.mov_ri64(R11, pat);
            uint32_t o = 0u;
            while (sz - o >= 8u) { a.mov_mr64(RAX, (int32_t)o, R11); o += 8u; }
            if (sz - o >= 4u)    { a.mov_mr32(RAX, (int32_t)o, R11); o += 4u; }
            if (sz - o >= 2u)    { a.mov_mr16(RAX, (int32_t)o, R11); o += 2u; }
            if (sz - o >= 1u)    { a.mov_mr8(RAX, (int32_t)o, R11); o += 1u; }
            a.pop(R11);
        } else {
            a.push(RAX);
            cur = saved;
            cur.pos = arg_s[1]; cur.end = arg_e[1];
            gen_assign(depth + 1);                  // RAX = src
            a.pop(RCX);                             // RCX = dst
            if (which == 1 && sz == 16u) {
                // both halves are read before either is written: correct for any overlap
                a.push(R11); a.push(R10);
                a.mov_rm64(R11, RAX, 0); a.mov_rm64(R10, RAX, 8);
                a.mov_mr64(RCX, 0, R11); a.mov_mr64(RCX, 8, R10);
                a.pop(R10); a.pop(R11);
            } else {
                a.push(R11);
                uint32_t o = 0u;
                while (sz - o >= 8u) { a.mov_rm64(R11, RAX, (int32_t)o); a.mov_mr64(RCX, (int32_t)o, R11); o += 8u; }
                if (sz - o >= 4u)    { a.mov_rm32(R11, RAX, (int32_t)o); a.mov_mr32(RCX, (int32_t)o, R11); o += 4u; }
                if (sz - o >= 2u)    { a.movzx_rm16(R11, RAX, (int32_t)o); a.mov_mr16(RCX, (int32_t)o, R11); o += 2u; }
                if (sz - o >= 1u)    { a.movzx_rm8(R11, RAX, (int32_t)o); a.mov_mr8(RCX, (int32_t)o, R11); o += 1u; }
                a.pop(R11);
            }
            a.mov_rr64(RAX, RCX);                   // the call's value is dst
        }
        cur = saved;
        cur.pos = rp + 1u;
        out_val = {TID_VOIDPTR, false, 0, 0};
        return true;
    }

    // ---- Expression Parser & Codegen (Precedence Climbing!) ----
    // Emit function call! `fn_val` has either callee function type or fn-ptr type;
    // If `direct_sym >= 0`, emit direct `call sym@PLT`, else callee addr is pushed on stack!
    // _Float128 is computed in double precision and stored as a double in its 16-byte slot. That is
    // self-consistent inside one file but not what the C library expects: passing one through `...`
    // or to / from a function this file does not define (strtof128, sinf128, ...),
    // would silently give wrong values, so it is an error. (That also refuses calls between two
    // gpucc-compiled files, which would work.)
    __device__ __noinline__ void diag_long_double_call(int32_t direct_sym, bool variadic_part) {
        if (variadic_part) { tu_diag(*env, TUD_LONG_DOUBLE); return; }
        if (direct_sym < 0 || (uint32_t)direct_sym >= env->num_syms) return;
        if (!env->syms[direct_sym].is_defined) tu_diag(*env, TUD_LONG_DOUBLE);
    }

    // A call to a compiler builtin or intrinsic that gpucc has no implementation for would be left as
    // an undefined function: name the reason at compile time.
    __device__ __noinline__ bool diag_unknown_builtin(const char* nm, uint32_t nl) {
        if (nl >= 8 && dev_streq_cstr(nm, 7, "__sync_")) tu_diag(*env, TUD_SYNC_BUILTIN);
        else if (nl >= 10 && dev_streq_cstr(nm, 9, "__atomic_")) tu_diag(*env, TUD_SYNC_BUILTIN);
        else if (nl >= 5 && (dev_streq_cstr(nm, 4, "_mm_") || (nl >= 8 && (dev_streq_cstr(nm, 7, "_mm256_") || dev_streq_cstr(nm, 7, "_mm512_"))))) tu_diag(*env, TUD_INTRINSIC);
        else if (nl >= 11 && dev_streq_cstr(nm, 10, "__builtin_")) tu_diag(*env, TUD_BUILTIN);
        else return false;
        return true;
    }

    // The calling convention of Microsoft is not implemented: an error where such a function is called or defined, not
    // where it is only declared. In kernel code a warning.
    __device__ __forceinline__ void chk_ms_abi(uint32_t fn_tid) {
        if (fn_tid < env->max_types && env->types[fn_tid].kind == TY_FUNC && env->types[fn_tid].is_packed)
            tu_diag(*env, cf_hosted(env->compile_flags) ? TUD_MS_ABI : TUW_MS_ABI);
    }

    __device__ __noinline__ ExprVal gen_call(uint32_t fn_tid, int32_t direct_sym, int depth) {
        if (fn_tid >= env->max_types && direct_sym >= 0) { ensure_fn_type((uint32_t)direct_sym, TID_I32); fn_tid = env->syms[direct_sym].type_id; }
        chk_ms_abi(fn_tid);
        // Skip calls to empty `[static inline] void foo(...) {}` (`is_inline_asm == 3`) when args have no side effects!
        // Prevents references to undefined linker symbols like `__retpoline_sites` / `__cfi_sites` passed to disabled stubs!
        if (direct_sym >= 0 && (uint32_t)direct_sym < env->num_syms &&
            env->syms[direct_sym].is_inline_asm == 3 && cur.kind() == TK_LPAREN) {
            uint32_t lp = cur.pos;
            uint32_t rp = 0;
            {
                int pd = 1; uint32_t q = lp + 1;
                while (q < cur.end && pd > 0) {
                    if (cur.kinds[q] == TK_LPAREN) pd++;
                    else if (cur.kinds[q] == TK_RPAREN) { pd--; if (pd == 0) { rp = q; break; } }
                    q++;
                }
            }
            if (rp > lp) {
                bool pure_args = true;
                for (uint32_t ap = lp + 1; ap < rp; ap++) {
                    uint8_t ak = cur.kinds[ap];
                    if (ak == TK_INC || ak == TK_DEC || ak == TK_ASM || ak == TK_LBRACE ||
                        (ak >= TK_ASSIGN && ak <= TK_OR_ASSIGN)) { pure_args = false; break; }
                    if (ak == TK_IDENT && ap + 1 < rp && cur.kinds[ap + 1] == TK_LPAREN) {
                        int32_t asid = tu_find_sym(*env, cur.src, env->sym_hash, cur.vals[ap], cur.src + cur.offs[ap], cur.lens[ap]);
                        if (asid < 0 || (env->syms[asid].is_inline_asm != 2 && env->syms[asid].is_inline_asm != 3)) { pure_args = false; break; }
                    }
                }
                if (pure_args) {
                    cur.pos = rp + 1;
                    return {TID_VOID, false, 0, 0};
                }
            }
        }
        // alloca() under its plain name (<alloca.h> maps it to the builtin only when __GNUC__ is defined).
        if (direct_sym >= 0 && (uint32_t)direct_sym < env->num_syms && cur.kind() == TK_LPAREN &&
            !env->syms[direct_sym].is_defined && env->syms[direct_sym].name_len == 6u &&
            env->syms[direct_sym].name_hash == fc_cexpr_hash("alloca")) {
            cur.pos++;
            ExprVal szv = gen_assign(depth + 1);
            cur.match(TK_RPAREN);
            emit_cast(ty_decay(*env, szv.type_id), TID_U64);
            sc->seen_alloca = true;
            gen_stack_block();
            return {TID_VOIDPTR, false, 0, 0};
        }
        // Hosted builds: the library memcpy / memmove / memset with a small constant size become plain moves.
        if (direct_sym >= 0 && (uint32_t)direct_sym < env->num_syms && cf_hosted_opt(env->compile_flags) && cur.kind() == TK_LPAREN) {
            const uint64_t nh = env->syms[direct_sym].name_hash;
            const uint32_t nl = env->syms[direct_sym].name_len;
            int which = -1;
            if (nl == 6u && nh == fc_cexpr_hash("memcpy")) which = 0;
            else if (nl == 7u && nh == fc_cexpr_hash("memmove")) which = 1;
            else if (nl == 6u && nh == fc_cexpr_hash("memset")) which = 2;
            if (which >= 0) {
                ExprVal mr{};
                if (try_gen_mem_builtin(which, depth + 1, mr)) return mr;
            }
            if (!env->syms[direct_sym].is_defined) {   // the library's, not a function of this file
                int aw = -1;
                if (nl == 3u && nh == fc_cexpr_hash("abs")) aw = 0;
                else if (nl == 4u && nh == fc_cexpr_hash("labs")) aw = 1;
                else if (nl == 5u && nh == fc_cexpr_hash("llabs")) aw = 1;
                if (aw >= 0) {
                    ExprVal ar{};
                    if (try_gen_abs_builtin(aw == 1, depth + 1, ar)) return ar;
                }
                int mb = -1;
                if (nl == 4u && nh == fc_cexpr_hash("fabs")) mb = MB_FABS;
                else if (nl == 5u && nh == fc_cexpr_hash("fabsf")) mb = MB_FABSF;
                else if (nl == 4u && nh == fc_cexpr_hash("sqrt")) mb = MB_SQRT;
                else if (nl == 5u && nh == fc_cexpr_hash("sqrtf")) mb = MB_SQRTF;
                else if (nl == 5u && nh == fc_cexpr_hash("fabsl")) mb = MB_FABSL;
                else if (nl == 5u && nh == fc_cexpr_hash("sqrtl")) mb = MB_SQRTL;
                else if (nl == 3u && nh == fc_cexpr_hash("fma")) mb = MB_FMA;
                else if (nl == 4u && nh == fc_cexpr_hash("fmaf")) mb = MB_FMAF;
                if (mb >= 0 && cf_inline_math(env->compile_flags)) {
                    // only for the library's declaration: one parameter (or an old-style declaration), returning double (float for the f forms)
                    const TypeRec& mft = env->types[fn_tid];
                    const uint32_t mrt = (mft.kind == TY_FUNC) ? mft.base : (uint32_t)TID_I32;
                    const bool mf32 = (mb == MB_FABSF || mb == MB_SQRTF || mb == MB_FMAF);
                    ExprVal mr2{};
                    if (mft.kind == TY_FUNC && (mft.members_count == 0u || mft.members_count == (mb >= MB_FMA ? 3u : 1u)) && !mft.is_variadic && mrt < env->max_types &&
                        env->types[mrt].kind == (mb == MB_FABSL || mb == MB_SQRTL ? TY_F80 : mf32 ? TY_F32 : TY_F64) && try_gen_math_builtin(mb, depth + 1, mr2)) return mr2;
                }
            }
        }
        // Outlined GPU-side constant/symbol-propagating inlining for `is_inline_asm == 1` & `is_inline_asm == 4`!
        if constexpr (ENABLE_INLINE_ASM) {
            if (direct_sym >= 0 && (uint32_t)direct_sym < env->num_syms &&
                (direct_sym != (int32_t)func_sym_id || env->syms[direct_sym].is_inline_asm == 5) &&
                (env->syms[direct_sym].is_inline_asm == 1 || env->syms[direct_sym].is_inline_asm == 4 ||
                 (env->syms[direct_sym].is_inline_asm == 5 && depth < 72)) &&
                inline_depth < 8 && depth < 112) {
                ExprVal inl_res{};
                if (try_gen_call_inline(direct_sym, depth, inl_res)) return inl_res;
            }
        }
        const TypeRec& ft = env->types[fn_tid];
        uint32_t rtid = (ft.kind == TY_FUNC) ? ft.base : TID_I32;
        bool is_var = (ft.kind == TY_FUNC && ft.is_variadic != 0);
        uint32_t nparams = (ft.kind == TY_FUNC) ? ft.members_count : 0;

        const bool ret_st0 = ty_in_st0(*env, rtid);   // st(0) holds the result: every such call is followed by the op that takes it from there
        bool ret_mem = (!ret_st0 && ty_is_agg(env->types[rtid]) && classify_sysv_agg(*env, rtid).n_eightbytes == 0 && env->types[rtid].size > 0);
        if (ty_is_unsup(env->types[rtid])) tu_unsupported(*env, 0u, 0u);
        else if (env->types[rtid].kind == TY_F128) diag_long_double_call(direct_sym, false);
        int32_t ret_slot = 0;
        const bool ret_over = ret_mem && over_aligned(rtid, env->types[rtid].align);   // (the callee may rely on it)
        if (ty_is_agg(env->types[rtid]) && env->types[rtid].size > 0) {
            ret_slot = ret_over ? over_slot(env->types[rtid].size, env->types[rtid].align) : alloc_stack(env->types[rtid].size, env->types[rtid].align);
        }

        // Parse and evaluate arguments right-to-left? No, evaluate left-to-right into temp stack slots
        // so nested calls inside arguments NEVER collide!
        // The arguments live on a stack in the function's work memory (one entry each, any number per call):
        // [base, base + nargs) are this call's, calls inside its arguments take theirs behind them.
        const uint32_t arg_base = call_arg_sp;
        struct ArgGuard { uint32_t& sp; uint32_t v; __device__ ~ArgGuard() { sp = v; } } arg_guard{call_arg_sp, arg_base};
        CallArg* const args = sc->call_args + arg_base;
        const char* sig = nparams == 0 && !is_var ? bi_args : nullptr; const uint8_t sig_fp = bi_fp;
        bi_args = nullptr;
        int nargs = 0;
        int32_t f_before_args = frame_used;
        bool any_arg_expr_alloc = false;

        cur.match(TK_LPAREN);
        while (cur.pos < cur.end && cur.kind() != TK_RPAREN && cur.kind() != TK_EOF) {
            uint32_t arg_before = cur.pos;
            call_arg_sp = arg_base + (uint32_t)nargs;
            int32_t f_pre_arg = frame_used;
            ExprVal av;
            uint8_t ak0 = cur.kind();
            uint8_t ak1 = cur.kind(1);
            bool arg_fast = false;
            if (ak1 == TK_COMMA || ak1 == TK_RPAREN) {
                if (ak0 == TK_INT) {
                    uint64_t val = cur.tok_val();
                    a.mov_ri64(RAX, val);
                    av = {int_lit_type(val, cur.tok_flags()), false, 0, 0};
                    cur.pos++; arg_fast = true;
                } else if (ak0 == TK_CHAR) {
                    a.mov_ri64(RAX, cur.tok_val());
                    av = {char_lit_type(cur.tok_flags()), false, 0, 0};
                    cur.pos++; arg_fast = true;
                } else if (ak0 == TK_STR) {
                    uint32_t slen = 0, stid = 0;
                    uint32_t roff = emit_string_to_rodata(cur, *env, slen, &stid);
                    a.lea_rip_reloc(RAX, roff, 0, REL_RODATA);
                    av = {stid, true, 0, 0};
                    arg_fast = true;
                } else if (ak0 == TK_IDENT) {
                    int32_t li = find_local(cur.tok_val(), cur.tok_str(), cur.tok_len());
                    if (li >= 0) {
                        const LocalVar& lv = sc->locals[li];
                        if (lv.kind == 3) {
                            a.mov_ri64(RAX, (uint64_t)lv.enum_val);
                            av = {lv.type_id ? lv.type_id : TID_I32, false, 0, 0};
                            cur.pos++; arg_fast = true;
                        } else if (lv.kind == 0) {
                            const TypeRec& lt = env->types[lv.type_id];
                            if (!ty_is_agg(lt) && lt.kind != TY_ARRAY && lt.kind != TY_VA_LIST &&
                                !ty_is_wide(lt) && lt.kind != TY_VOID && lt.kind != TY_FUNC) {
                                emit_load(lv.type_id, RBP, lv.rbp_off);
                                av = {lv.type_id, true, 0, 0};
                                cur.pos++; arg_fast = true;
                            }
                        }
                    }
                }
            }
            if (!arg_fast) av = gen_assign(depth + 1);
            if (frame_used != f_pre_arg) any_arg_expr_alloc = true;
            uint32_t atid = ty_decay(*env, av.type_id);
            if (ty_is_unsup(env->types[atid])) tu_unsupported(*env, 0u, 0u);
            else if (env->types[atid].kind == TY_F128) diag_long_double_call(direct_sym, nargs >= (int)nparams);

            // Convert argument to parameter type (or default argument promotions for variadics!)
            if (nargs < (int)nparams) {
                uint32_t ptid = env->params[ft.members_start + nargs].type_id;
                if (!ty_is_agg(env->types[ptid]) || ty_is_wide(env->types[ptid])) {
                    emit_cast(atid, ptid);
                    atid = ptid;
                }
            } else if (sig && *sig && *sig != '.') {
                const uint32_t ptid = bi_tid(*sig++, sig_fp, 0);
                if (!ty_is_agg(env->types[atid]) || ty_is_wide(env->types[atid])) { emit_cast(atid, ptid); atid = ptid; }
            } else {
                // Default argument promotions (C99 §6.5.2.2): float -> double, small ints -> int
                if (env->types[atid].kind == TY_F32) { emit_cast(atid, TID_F64); atid = TID_F64; }
                else if (ty_is_int(env->types[atid]) && env->types[atid].size < 4) {
                    uint32_t p = ty_int_promote(*env, atid);
                    emit_cast(atid, p);
                    atid = p;
                }
            }

            if (arg_base + (uint32_t)nargs >= CALL_ARGS_MAX) tu_diag(*env, TUD_PARAMS);   // (never a call with arguments left out)
            else {
                CallArg& as = args[nargs++];
                as.tid = atid;
                as.cls_lo = as.cls_hi = as.n_eb = 0;
                as.is_agg_mem = false;
                as.half = nargs <= (int)nparams && cf_hosted_opt(env->compile_flags) && ty_is_int(env->types[atid]) && env->types[atid].size <= 4u;
                if (ty_is_agg(env->types[atid])) {
                    uint32_t sz = env->types[atid].size;
                    as.rbp_off = alloc_stack(sz ? sz : 8, 8);
                    emit_store(atid, RBP, as.rbp_off);
                    SysvClass sc_cls = classify_sysv_agg(*env, atid);
                    as.cls_lo = sc_cls.lo; as.cls_hi = sc_cls.hi; as.n_eb = sc_cls.n_eightbytes;
                    if (sc_cls.n_eightbytes == 4 && is_var && nargs > (int)nparams) { as.n_eb = 0; as.cls_lo = as.cls_hi = SYSV_MEM; }      // (unnamed: see va_arg)
                    as.is_agg_mem = (as.n_eb == 0 && sz > 0);
                } else {
                    as.rbp_off = alloc_stack(8, 8);
                    if (ty_is_float(env->types[atid])) {
                        if (env->types[atid].kind == TY_F16) { f16_to_half(); a.mov_mr64(RBP, as.rbp_off, RAX); }
                        else if (env->types[atid].kind == TY_F32) a.movss_mx(RBP, as.rbp_off, XMM0);
                        else a.movsd_mx(RBP, as.rbp_off, XMM0);
                    } else if (as.half) a.mov_mr32(RBP, as.rbp_off, RAX);
                    else a.mov_mr64(RBP, as.rbp_off, RAX);
                }
            }
            if (!cur.match(TK_COMMA)) break;
            if (cur.pos == arg_before) break;
        }
        cur.match(TK_RPAREN);

        // Save indirect callee function pointer if not direct call
        int32_t fn_ptr_slot = 0;
        if (direct_sym < 0) {
            fn_ptr_slot = alloc_stack(8, 8);
            a.pop(RAX);
            a.mov_mr64(RBP, fn_ptr_slot, RAX);
        }

        // SysV AMD64 register assignment pass
        static const uint8_t GP_REGS[6] = {RDI, RSI, RDX, RCX, R8, R9};
        int gp_idx = ret_mem ? 1 : 0;
        int fp_idx = 0;
        int stack_qwords = 0;

        for (int i = 0; i < nargs; i++) {
            args[i].on_stack = false;
            const TypeRec& at = env->types[args[i].tid];
            if (ty_is_agg(at)) {
                if (args[i].is_agg_mem) {
                    args[i].on_stack = true;
                    stack_qwords = stack_arg_at(stack_qwords * 8, at) / 8 + (int)((at.size + 7) / 8);
                } else {
                    int need_gp = (args[i].cls_lo == SYSV_INT ? 1 : 0) + (args[i].n_eb == 2 && args[i].cls_hi == SYSV_INT ? 1 : 0);
                    int need_fp = (args[i].cls_lo == SYSV_SSE ? 1 : 0) + (args[i].n_eb == 2 && args[i].cls_hi == SYSV_SSE ? 1 : 0);
                    if (gp_idx + need_gp <= 6 && fp_idx + need_fp <= 8) {
                        gp_idx += need_gp;
                        fp_idx += need_fp;
                    } else {
                        args[i].on_stack = true;
                        stack_qwords = stack_arg_at(stack_qwords * 8, at) / 8 + (int)((at.size + 7) / 8);
                    }
                }
            } else if (ty_is_float(at)) {
                if (fp_idx < 8) fp_idx++;
                else { args[i].on_stack = true; stack_qwords++; }
            } else {
                if (gp_idx < 6) gp_idx++;
                else { args[i].on_stack = true; stack_qwords++; }
            }
        }

        // Dynamic 16-byte stack alignment + stack arg space!
        int32_t call_al = 16;
        for (int i = 0; i < nargs; i++) if (args[i].on_stack && ty_is_agg(env->types[args[i].tid])) { const int al = stack_arg_align(env->types[args[i].tid]); if (al > call_al) call_al = al; }
        int32_t stack_bytes = ((stack_qwords * 8 + call_al - 1) & ~(call_al - 1));
        // A call that returns twice must find its way back without the word below: by the second return other calls and temporaries have used that place.
        // With nothing pushed rsp is where the frame ends, before and after. (These functions are assembly and need no alignment.)
        const bool in_line = stack_bytes == 0 && (call_aligned() || (direct_sym >= 0 && returns_twice((uint32_t)direct_sym) && no_pushes()));
        if (!in_line) {
            a.mov_rr64(R11, RSP);
            a.sub_ri64(RSP, 16);
            a.and_ri64(RSP, -call_al);
            a.mov_mr64(RSP, 0, R11); // saved original RSP at [rsp + stack_bytes]!
        }
        if (stack_bytes > 0) a.sub_ri64(RSP, stack_bytes);

        // Populate stack arguments at [rsp + off]
        int32_t stk_off = 0;
        for (int i = 0; i < nargs; i++) {
            if (!args[i].on_stack) continue;
            const TypeRec& at = env->types[args[i].tid];
            if (ty_is_agg(at)) {
                int nq = (int)((at.size + 7) / 8);
                stk_off = stack_arg_at(stk_off, at);
                if (at.kind == TY_F80) { a.lea(RAX, RBP, args[i].rbp_off, 16); a.x87(X87_LOAD); a.lea(RDX, RSP, stk_off, 16); a.x87(X87_STORE); stk_off += 16; continue; }
                for (int q = 0; q < nq; q++) {
                    a.mov_rm64(RAX, RBP, args[i].rbp_off + q * 8);
                    a.mov_mr64(RSP, stk_off + q * 8, RAX);
                }
                stk_off += nq * 8;
            } else {
                if (args[i].half) a.mov_rm32(RAX, RBP, args[i].rbp_off); else a.mov_rm64(RAX, RBP, args[i].rbp_off);
                a.mov_mr64(RSP, stk_off, RAX);
                stk_off += 8;
            }
        }

        // Populate register arguments
        bool ymm_args = false;
        gp_idx = 0;
        fp_idx = 0;
        if (ret_mem) {
            if (ret_over) { over_addr(ret_slot, env->types[rtid].size, (int64_t)env->types[rtid].align << 32); a.mov_rr64(GP_REGS[gp_idx++], RAX); }
            else a.lea(GP_REGS[gp_idx++], RBP, ret_slot, env->types[rtid].size ? env->types[rtid].size : 8);
        }
        for (int i = 0; i < nargs; i++) {
            if (args[i].on_stack) continue;
            const TypeRec& at = env->types[args[i].tid];
            if (ty_is_agg(at)) {
                if (args[i].cls_lo == SYSV_INT) a.mov_rm64(GP_REGS[gp_idx++], RBP, args[i].rbp_off);
                else if (args[i].cls_lo == SYSV_SSE) ymm_args |= args[i].n_eb == 4, abi_ld((uint8_t)fp_idx++, RBP, args[i].rbp_off, args[i].cls_hi, args[i].n_eb);
                if (args[i].n_eb == 2) {
                    if (args[i].cls_hi == SYSV_INT) a.mov_rm64(GP_REGS[gp_idx++], RBP, args[i].rbp_off + 8);
                    else if (args[i].cls_hi == SYSV_SSE) a.movsd_xm((uint8_t)fp_idx++, RBP, args[i].rbp_off + 8);
                }
            } else if (ty_is_float(at)) {
                if (ty_is_f32r(at)) a.movss_xm((uint8_t)fp_idx++, RBP, args[i].rbp_off);
                else a.movsd_xm((uint8_t)fp_idx++, RBP, args[i].rbp_off);
            }
            else if (args[i].half) a.mov_rm32(GP_REGS[gp_idx++], RBP, args[i].rbp_off);
            else a.mov_rm64(GP_REGS[gp_idx++], RBP, args[i].rbp_off);
        }

        // SysV AMD64 variadic rule: AL = number of XMM registers passed (0..8)
        if (is_var || nparams == 0) {
            a.mov_ri32(RAX, (uint32_t)fp_idx);
        }

        if (direct_sym >= 0) {
            const uint32_t fx_ck = (env->fx & FXE_RECORD) && !ret_st0 ? fx_callee_kind((uint32_t)direct_sym) : 0u;   // F
            if (fx_ck == 1u) a.f_acc(IRF_CALL_NOWRITE);
            if (fx_ck == 3u) { a.f_acc(nargs == 0 && !ret_mem ? (IRF_CALL_NOWRITE | IRF_CALL_CONST) : IRF_CALL_NOWRITE); cc_last = a.pos + 1u; }
            a.call_sym((uint32_t)direct_sym, direct_sym == (int32_t)func_sym_id);
            if (ymm_args) a.ymm_live();
            if (fx_ck == 2u) fx_noret_at = a.pos;
        } else {
            a.mov_rm64(R10, RBP, fn_ptr_slot);
            a.call_r64(R10);
            if (ymm_args) a.ymm_live();
        }

        // Restore original RSP!
        if (stack_bytes > 0) a.add_ri64(RSP, stack_bytes);
        if (!in_line) a.mov_rm64(RSP, RSP, 0);
        // Reclaim dead call-argument & fn-ptr temp slots (cuts kernel stack frame sizes ~2-3x!)
        if (!any_arg_expr_alloc && frame_used > f_before_args) frame_used = f_before_args;

        // Handle struct return values (copy from rax:rdx / xmm0:xmm1 into ret_slot and return addr in RAX!)
        if (ty_is_agg(env->types[rtid]) && env->types[rtid].size > 0) {
            if (ret_st0) { a.lea(RDX, RBP, ret_slot, 16); a.x87(X87_TAKE); if (rtid == TID_F80) { a.lea(RAX, RBP, ret_slot, 16); f80_end = a.pos; return {rtid, false, 0, 0}; } }
            else if (!ret_mem) {
                SysvClass rc = classify_sysv_agg(*env, rtid);
                int gp_r = 0, fp_r = 0;
                if (rc.lo == SYSV_INT) { a.mov_mr64(RBP, ret_slot, gp_r == 0 ? RAX : RDX); gp_r++; }
                else if (rc.lo == SYSV_SSE) { abi_st(RBP, ret_slot, (uint8_t)fp_r++, rc.hi, rc.n_eightbytes); }
                if (rc.n_eightbytes == 2) {
                    if (rc.hi == SYSV_INT) { a.mov_mr64(RBP, ret_slot + 8, gp_r == 0 ? RAX : RDX); gp_r++; }
                    else if (rc.hi == SYSV_SSE) { a.movsd_mx(RBP, ret_slot + 8, (uint8_t)fp_r++); }
                }
            }
            if (ret_over) over_addr(ret_slot, env->types[rtid].size, (int64_t)env->types[rtid].align << 32);
            else a.lea(RAX, RBP, ret_slot, env->types[rtid].size ? env->types[rtid].size : 8);
            if (ty_is_vec(env->types[rtid]) && !ret_mem && !ret_over) vec_end = a.pos;
        } else {
            // Normalize small return types (SysV allows upper bits of RAX to be garbage for <32b returns!)
            const TypeRec& rt = env->types[rtid];
            if (rt.kind == TY_I8) a.movsx_rr8(RAX, RAX);
            else if (rt.kind == TY_U8 || rt.kind == TY_BOOL) a.movzx_rr8(RAX, RAX);
            else if (rt.kind == TY_I16) a.movsx_rr16(RAX, RAX);
            else if (rt.kind == TY_U16) a.movzx_rr16(RAX, RAX);
            else if (rt.kind == TY_I32) a.movsxd_rr(RAX, RAX);
            else if (rt.kind == TY_ENUM) {
                if (rt.size == 1) { if (rt.is_unsigned) a.movzx_rr8(RAX, RAX); else a.movsx_rr8(RAX, RAX); }
                else if (rt.size == 2) { if (rt.is_unsigned) a.movzx_rr16(RAX, RAX); else a.movsx_rr16(RAX, RAX); }
                else if (rt.size == 4) { if (rt.is_unsigned) a.mov_rr32(RAX, RAX); else a.movsxd_rr(RAX, RAX); }
            }
            else if (rt.kind == TY_U32) a.mov_rr32(RAX, RAX);
            else if (rt.kind == TY_F16) { a.movd_rx(RAX, XMM0); a.movzx_rr16(RAX, RAX); f16_from_half(); }
        }

        return {rtid, false, 0, 0};
    }

    // Evaluate lvalue address into RAX (does NOT dereference final object!)
    __device__ __noinline__ ExprVal gen_addr(int depth) {
        if (depth > 128) { table_full(); return {TID_I32, true, 0, 0}; }
        while (cur.kind() == TK_EXTENSION) cur.pos++;      // (says nothing about the object)
        uint8_t k = cur.kind();
        if (k == TK_STAR) {
            cur.pos++;
            ExprVal v = gen_unary(depth + 1);
            uint32_t dt = ty_decay(*env, v.type_id);
            uint32_t elem = (env->types[dt].kind == TY_PTR) ? env->types[dt].base : TID_I8;
            return {elem, true, 0, 0, env->types[elem].addr_space, FXA_TYPED};
        }
        if (k == TK_LPAREN) {
            // GNU statement expression `({ ...; ptr; })->field` (e.g. `&PF_NO_TAIL(page, 1)->flags`!)
            if (cur.kind(1) == TK_LBRACE) {
                ExprVal v = gen_primary(depth + 1);
                v.is_lval = false; // RAX already holds the evaluated rvalue pointer, NOT ptr-to-ptr!
                return gen_postfix_addr(v, depth + 1);
            }
            // Check compound literal `(Type){ ... }` or cast `(Type)expr` vs grouped expr `(expr)`
            TokCursor probe{cur.ts, cur.pos + 1, cur.end};
            LocalTypedefTable lt = get_ltabs();
            bool probe_is_ty = is_type_start(probe, *env) ||
                (probe.kind() == TK_IDENT && lt.find(cur.ts->d_src, probe.tok_val(), probe.tok_str(), probe.tok_len()) >= 0);
            if (!probe_is_ty) {
                uint32_t save_p = cur.pos + 1;
                uint32_t save_c = a.pos;
                uint32_t save_r = a.num_relocs;
                cur.pos++;
                ExprVal v = gen_addr(depth + 1);
                if (cur.kind() != TK_RPAREN) {
                    // Inner expression was a non-lvalue like `(p + 4)` or `(c ? p : q)` -> evaluate as rvalue!
                    cur.pos = save_p;
                    a.pos = save_c;
                    a.num_relocs = save_r;
                    v = gen_expr(depth + 1);
                    v.is_lval = false;
                }
                cur.match(TK_RPAREN);
                return gen_postfix_addr(v, depth + 1);
            }
        }
        // Start with primary lvalue (ident / string / compound literal) then postfix `.`, `->`, `[]`
        ExprVal base = gen_primary_addr(depth + 1);
        return gen_postfix_addr(base, depth + 1);
    }

    // `__builtin_choose_expr(c, a, b)` is the chosen one, also as an object: `&__builtin_choose_expr(1, x, y)`, `... = 5`
    __device__ __noinline__ ExprVal gen_choose_addr(int depth) {
        cur.pos++; cur.match(TK_LPAREN);
        LocalTypedefTable lt = get_ltabs();
        const int64_t cond = eval_const_expr_lt(cur, *env, &lt, 0, true);
        cur.match(TK_COMMA);
        if (!cond) { skip_dead_expr(TK_COMMA, TK_RPAREN); cur.match(TK_COMMA); }
        const uint32_t from = cur.pos, save_c = a.pos, save_r = a.num_relocs;
        ExprVal v = gen_addr(depth + 1);
        if (cur.kind() != (cond ? TK_COMMA : TK_RPAREN)) {      // no object: a value
            cur.pos = from; a.pos = save_c; a.num_relocs = save_r;
            v = gen_assign(depth + 1); v.is_lval = false;
        }
        if (cond) { cur.match(TK_COMMA); skip_dead_expr(TK_RPAREN); }
        cur.match(TK_RPAREN);
        return v;
    }
    __device__ __noinline__ ExprVal gen_primary_addr(int depth) {
        if (cur.kind() == TK_IDENT) {
            uint64_t h = cur.tok_val();
            const char* nm = cur.tok_str();
            uint32_t nl = cur.tok_len();
            cur.pos++;
            int32_t li = find_local(h, nm, nl);
            if (li >= 0) {
                LocalVar& lv = sc->locals[li];
                if (lv.kind == 0 || (lv.kind == 3 && lv.rbp_off != 0)) {   // (3 with a slot: fixed_local)
                    if (lv.known_kind == 1) { lv.known_kind = 0; const_memo_epoch++; } // address taken / mutated via pointer!
                    uint32_t lsz = env->types[lv.type_id].size ? env->types[lv.type_id].size : 8;
                    a.lea(RAX, RBP, lv.rbp_off, lsz);
                    return {lv.type_id, true, 0, 0, 0, FXA_TYPED};
                } else if (lv.kind == 5) {
                    over_addr(lv.rbp_off, env->types[lv.type_id].size ? env->types[lv.type_id].size : 8, lv.enum_val);
                    return {lv.type_id, true, 0, 0, 0, FXA_TYPED};
                } else if (lv.kind == 4) {
                    // VLA: stack slot holds base pointer to VLA buffer (already a value, not ptr-to-ptr!)
                    a.mov_rm64(RAX, RBP, lv.rbp_off);
                    return {lv.type_id, false, 0, 0};
                } else if (lv.kind == 1) {
                    emit_sym_addr(RAX, (uint32_t)lv.rbp_off, !addr_of_ctx && env->types[lv.type_id].kind != TY_ARRAY);
                    return {lv.type_id, true, 0, 0, 0, FXA_TYPED};
                }
            }
            uint64_t pt_sym0 = prof ? clock64() : 0ULL;
            int32_t sid = find_global_sym_cached(h, nm, nl);
            if (prof) { prof->clk_sym += (clock64() - pt_sym0); prof->cnt_sym++; }
            if (sid >= 0) {
                if (env->syms[sid].kind == SYM_FUNC && cur.kind() == TK_LPAREN) {
                    ExprVal rv = gen_call(env->syms[sid].type_id, sid, depth + 1);
                    rv.is_lval = false;
                    return rv;
                }
                {
                    const uint32_t gtid = env->syms[sid].type_id;
                    emit_sym_addr(RAX, (uint32_t)sid, !addr_of_ctx && gtid < env->max_types && env->types[gtid].kind != TY_ARRAY);
                }
                return {env->syms[sid].type_id, true, 0, 0, 0, FXA_TYPED};
            }
            a.mov_ri64(RAX, 0);
            if (in_part()) table_full(); else tu_undeclared(*env, tag_cur_off((uint32_t)(nm - cur.ts->d_src)), nl, false);
            return {TID_I32, true, 0, 0};
        }
        if (cur.kind() == TK_STR) {
            uint32_t slen = 0, stid = 0;
            uint32_t roff = emit_string_to_rodata(cur, *env, slen, &stid);
            a.lea_rip_reloc(RAX, roff, 0, REL_RODATA);
            return {stid, true, 0, 0};
        }
        if (cur.kind() == TK_LPAREN) {
            TokCursor probe{cur.ts, cur.pos + 1, cur.end};
            LocalTypedefTable lt = get_ltabs();
            bool probe_is_ty = is_type_start(probe, *env) ||
                (probe.kind() == TK_IDENT && lt.find(cur.ts->d_src, probe.tok_val(), probe.tok_str(), probe.tok_len()) >= 0);
            if (probe_is_ty) {
                cur.pos++;
                uint32_t tid = parse_type_name(cur, *env, 0, &lt);
                cur.match(TK_RPAREN);
                if (cur.kind() == TK_LBRACE) {
                    if (env->types[tid].kind == TY_ARRAY && !env->types[tid].is_complete) {
                        uint32_t cnt = init_len(tid, true);
                        tid = tu_make_array(*env, env->types[tid].base, cnt, true);
                    }
                    if (over_aligned(tid, env->types[tid].align)) { gen_over_complit(tid, depth, true); return {tid, true, 0, 0}; }
                    int32_t slot = alloc_stack(env->types[tid].size, env->types[tid].align);
                    gen_local_init(tid, slot, false, depth + 1);
                    a.lea(RAX, RBP, slot, env->types[tid].size ? env->types[tid].size : 8);
                    return {tid, true, 0, 0};
                }
                // Cast expression `(Type*)expr` used as base of `((Type*)expr)[i]` or `((Type*)expr)->f`!
                // RAX holds the cast pointer VALUE (NOT an lvalue pointer-to-pointer!).
                ExprVal v = gen_unary(depth + 1);
                emit_cast(ty_decay(*env, v.type_id), tid);
                if (tid == TID_F16) f16_round(ty_decay(*env, v.type_id));
                return {tid, false, 0, 0};
            }
        }
        if (cur.kind() == TK_BUILTIN_CHOOSE_EXPR) return gen_choose_addr(depth);
        // Fallback: evaluate as value (RAX holds value, NOT address-of-pointer!)
        ExprVal fv = gen_primary(depth + 1);
        fv.is_lval = false;
        return fv;
    }


    // Is token p the counter of a loop that is being written out (try_unroll_for), or another local `int` constant?
    __device__ __noinline__ bool unr_const(uint32_t p, int64_t& v) const {
        const int32_t li = find_local(__ldg(cur.vals + p), cur.src + __ldg(cur.offs + p), __ldg(cur.lens + p));
        if (li < 0 || sc->locals[li].kind != 3 || (sc->locals[li].type_id != 0u && sc->locals[li].type_id != TID_I32)) return false;
        v = sc->locals[li].enum_val;
        return v >= 0 && v <= 0xFFFFF;
    }

    // ---- core1: subscripts of the form `base[local ± constants]` ----
    // The subscript whose `[` was just consumed is, apart from parentheses, one local integer variable
    // with plain `int` literals added or subtracted in front of or behind it: `[i + 1]`, `[(t) - 15]`
    // where t is `i+7` (macro arguments). Outputs the variable (frame slot and type), the sum of the
    // literals and the position of the closing `]`. Nothing is emitted.
    // Returns 1 for that form, 2 when the subscript is a single plain `int` literal (out_c), else 0.
    __device__ __noinline__ int c1_idx_split(uint32_t& out_rb, int32_t& out_slot, uint32_t& out_tid, int64_t& out_c) const {
        const uint32_t* dm = cur.ts->d_match;
        if (!dm || cur.pos == 0u) return 0;
        const uint32_t rb = __ldg(dm + cur.pos - 1u);
        if (rb == UINT32_MAX || rb >= cur.end || rb <= cur.pos) return 0;
        uint32_t s = cur.pos, e = rb;
        if (e - s > 24u) return 0;
        int64_t c = 0; bool peeled = false;
        auto plain_int = [&](uint32_t p, int64_t& v) -> bool {
            if (__ldg(cur.kinds + p) == TK_IDENT) return unr_const(p, v);
            if (__ldg(cur.kinds + p) != TK_INT) return false;
            const uint64_t val = __ldg(cur.vals + p);
            if (val > 0xFFFFFull || int_lit_type(val, __ldg(cur.ts->d_flags + p)) != TID_I32) return false;
            v = (int64_t)val; return true;
        };
        for (int guard = 0; guard < 12; guard++) {
            while (e > s + 2u && __ldg(cur.kinds + s) == TK_LPAREN && __ldg(dm + s) == e - 1u) { s++; e--; }
            if (e < s + 3u) break;
            int64_t v = 0;
            // `X + 2`, `X - 2`, `X + (2)`, `X - (2)`
            uint32_t ce = e, cs = e - 1u;
            if (__ldg(cur.kinds + cs) == TK_RPAREN && e >= s + 5u && __ldg(cur.kinds + e - 3u) == TK_LPAREN) cs = e - 2u;
            const uint32_t opp = (cs == e - 1u) ? (e - 2u) : (e - 4u);
            const uint8_t opk = __ldg(cur.kinds + opp);
            const uint8_t prv = __ldg(cur.kinds + opp - 1u);
            if (plain_int(cs, v) && (opk == TK_PLUS || opk == TK_MINUS) && opp > s &&
                (prv == TK_IDENT || prv == TK_INT || prv == TK_RPAREN)) {
                c += (opk == TK_PLUS) ? v : -v; e = opp; peeled = true; (void)ce;
                continue;
            }
            // `2 + X`
            if (plain_int(s, v) && __ldg(cur.kinds + s + 1u) == TK_PLUS) { c += v; s += 2u; peeled = true; continue; }
            break;
        }
        while (e > s + 2u && __ldg(cur.kinds + s) == TK_LPAREN && __ldg(dm + s) == e - 1u) { s++; e--; }
        if (e != s + 1u) return 0;
        if (!peeled) {
            int64_t v = 0;
            if (!plain_int(s, v)) return 0;
            out_rb = rb; out_c = v;
            return 2;
        }
        if (__ldg(cur.kinds + s) != TK_IDENT) return 0;
        if (c > 0x100000ll || c < -0x100000ll) return 0;
        const int32_t li = find_local(__ldg(cur.vals + s), cur.src + __ldg(cur.offs + s), __ldg(cur.lens + s));
        if (li < 0 || sc->locals[li].kind != 0 || (sc->locals[li].known_kind != 0 && sc->locals[li].known_kind != 5)) return 0;
        const uint32_t tid = sc->locals[li].type_id;
        const uint8_t tk = env->types[tid].kind;
        if (!(tk == TY_I8 || tk == TY_U8 || tk == TY_I16 || tk == TY_U16 || tk == TY_I32 || tk == TY_U32 ||
              tk == TY_I64 || tk == TY_U64)) return 0;
        out_rb = rb; out_slot = sc->locals[li].rbp_off; out_tid = tid; out_c = c;
        return 1;
    }
    // RAX = address of the indexed object (array or pointer value of type base_tid) on entry, the
    // address of element [local + c] on exit. Clobbers RCX. The constant goes into the address where
    // that cannot change the result of a valid program:
    //   - 64-bit index arithmetic: address arithmetic is the same arithmetic;
    //   - `int` arithmetic: the sum does not overflow (as in the `arr[i + 1]` fast path of gen_binop);
    //   - `unsigned` arithmetic wraps, so `a[i + 1]` with i == UINT_MAX is element 0 and the constant
    //     is added in 32 bits. A negative constant under an array of known length is different:
    //     if `i - 13` wraps, the index is at least 2^32 - 13, far outside the array.
    __device__ __noinline__ void c1_gen_index(uint32_t base_tid, uint32_t elem_tid, int32_t slot, uint32_t itid, int64_t c) {
        const uint32_t esz = env->types[elem_tid].size;
        const TypeRec& pt = env->types[ty_int_promote(*env, itid)];
        const TypeRec& bt = env->types[base_tid];
        a.mov_rr64(RCX, RAX);
        emit_load(itid, RBP, slot);
        int64_t addr_c = 0;
        if (c != 0) {
            if (pt.size == 8 || !pt.is_unsigned) addr_c = c;
            else if (c < 0 && bt.kind == TY_ARRAY && bt.is_complete && bt.array_len > 0u && bt.array_len < 0x40000000u) addr_c = c;
            else a.add_ri32(RAX, (int32_t)c);
        }
        if (esz > 1) a.imul_rri64(RAX, RAX, (int32_t)esz);
        a.add_rr64(RAX, RCX);
        if (addr_c != 0) {
            const int64_t d = addr_c * (int64_t)(esz ? esz : 1u);
            if (d >= -0x7FFFFFFFll && d <= 0x7FFFFFFFll) a.add_ri64(RAX, (int32_t)d);
            else { a.mov_ri64(RCX, (uint64_t)d); a.add_rr64(RAX, RCX); }
        }
    }

    // The expression between `[` and `]`
    __device__ __noinline__ ExprVal gen_subscript(int depth) {
#ifdef GPUCC_ARCH_D_ONLY
        const uint32_t from = a.pos;
        const ExprVal iv = gen_expr(depth);
        if (iv.type_id == TID_I32 && cf_hosted_opt(env->compile_flags) && !(env->tgt.fe_off & FE_NO_WIDE_INDEX)) a.widen_index(from);
        return iv;
#else
        return gen_expr(depth);
#endif
    }
    // `2[arr]`, `i[p]` with the cursor behind the `[` and the number in v: the address of the element
    __device__ __noinline__ ExprVal gen_index_first(const ExprVal& v, int depth) {
        if (v.is_lval) emit_load(v.type_id, RAX, 0, v.addr_space, fxl(v));
        if (v.is_lval && v.bit_width > 0) emit_bitfield_extract(v.type_id, v.bit_off, v.bit_width);
        emit_cast(v.type_id, TID_I64);
        a.push(RAX);
        const ExprVal p = gen_expr(depth + 1);
        cur.match(TK_RBRACK);
        const uint32_t pt = ty_decay(*env, p.type_id), et = env->types[pt].kind == TY_PTR ? env->types[pt].base : (uint32_t)TID_I8, esz = env->types[et].size;
        a.pop(RCX);
        if (esz > 1) a.imul_rri64(RCX, RCX, (int32_t)esz);
        a.add_rr64(RAX, RCX);
        return {et, true, 0, 0, env->types[et].addr_space, FXA_TYPED};
    }
    __device__ __noinline__ ExprVal gen_postfix_addr(ExprVal v, int depth) {
        while (cur.pos < cur.end) {
            uint8_t k = cur.kind();
            if (k == TK_LBRACK) {
                cur.pos++;
                bool was_ptr = (env->types[v.type_id].kind == TY_PTR);
                const uint32_t fx_naf = was_ptr ? FXA_TYPED : ty_is_vec(env->types[v.type_id]) ? 0u : v.af;   // F: `p[i]` starts a path, `a[i]` stays on the array's
                // If v is a pointer lvalue (not array), load pointer value first!
                if (was_ptr && v.is_lval) {
                    emit_load(v.type_id, RAX, 0, v.addr_space, fxl(v));
                }
                uint32_t ptid = ty_decay(*env, v.type_id);
                uint32_t elem_tid = (env->types[ptid].kind == TY_PTR || ty_is_vec(env->types[ptid])) ? env->types[ptid].base : TID_I8;
                uint8_t new_as = was_ptr ? env->types[elem_tid].addr_space : (v.addr_space ? v.addr_space : env->types[elem_tid].addr_space);
                {   // core1: `base[constant]` and `base[local ± constants]`
                    uint32_t c1_rb = 0, c1_tid = 0; int32_t c1_slot = 0; int64_t c1_c = 0;
                    const uint8_t c1_bk = env->types[v.type_id].kind;
                    if ((c1_bk == TY_PTR || c1_bk == TY_ARRAY) && env->types[elem_tid].size != 0u) {
                        const int c1_k = c1_idx_split(c1_rb, c1_slot, c1_tid, c1_c);
                        if (c1_k == 2) { if (c1_c != 0) a.add_ri64(RAX, (int32_t)(c1_c * (int64_t)env->types[elem_tid].size)); }
                        else if (c1_k == 1) c1_gen_index(v.type_id, elem_tid, c1_slot, c1_tid, c1_c);
                        if (c1_k != 0) {
                            cur.pos = c1_rb + 1u;
                            v = {elem_tid, true, 0, 0, new_as, fx_naf};
                            continue;
                        }
                    }
                }
                if (ty_is_int(env->types[ptid]) || env->types[ptid].kind == TY_ENUM) { v = gen_index_first(v, depth); continue; }
                a.push(RAX);
                ExprVal iv = gen_subscript(depth + 1);
                cur.match(TK_RBRACK);
                if (ty_is_float(env->types[iv.type_id])) emit_cast(iv.type_id, TID_I64);
                uint32_t esz = env->types[elem_tid].size;
                if (esz > 1) a.imul_rri64(RAX, RAX, (int32_t)esz);
                a.pop(RCX);
                a.add_rr64(RAX, RCX);
                v = {elem_tid, true, 0, 0, new_as, fx_naf};
            } else if (k == TK_DOT || k == TK_ARROW) {
                bool is_arrow = (k == TK_ARROW);
                cur.pos++;
                uint8_t new_as = v.addr_space;
                const uint32_t fx_base = is_arrow ? FXA_TYPED : v.af;   // F: `->` starts a path
                if (is_arrow) {
                    if (v.is_lval && env->types[v.type_id].kind == TY_PTR) {
                        emit_load(v.type_id, RAX, 0, v.addr_space, fxl(v));
                    }
                    uint32_t dt = ty_decay(*env, v.type_id);
                    if (env->types[dt].kind == TY_PTR) v.type_id = env->types[dt].base;
                    new_as = env->types[v.type_id].addr_space;
                }
                FieldRec f{}; uint32_t ex = 0;
                if (cur.kind() == TK_IDENT) {
                    find_field_cached(v.type_id, cur.tok_val(), cur.tok_str(), cur.tok_len(), f, ex);
                    cur.pos++;
                }
                uint32_t off = f.offset + ex;
                if (off > 0) a.add_ri64(RAX, (int32_t)off);
                if (!new_as) new_as = env->types[f.type_id].addr_space;
                v = {f.type_id, true, f.bit_offset, f.bit_width, new_as, fx_member(v.type_id, f, fx_base)};
            } else if (k == TK_LPAREN) {
                // Function call returning struct or pointer used as base of .field or [i]!
                uint32_t ftid = v.type_id;
                if (env->types[ftid].kind == TY_PTR) {
                    if (v.is_lval) emit_load(v.type_id, RAX, 0);
                    ftid = env->types[ftid].base;
                }
                a.push(RAX);
                v = gen_call(ftid, -1, depth + 1);
            } else {
                break;
            }
        }
        return v;
    }

    __device__ __noinline__ ExprVal gen_primary(int depth) {
        if (depth > 128) { table_full(); return {TID_I32, false, 0, 0}; }
        uint8_t k = cur.kind();

        if (k == TK_INT) {
            uint64_t val = cur.tok_val();
            uint16_t fl  = cur.tok_flags();
            cur.pos++;
            a.mov_ri64(RAX, val);
            uint32_t tid = TID_I32;
            bool is_u = (fl & TF_UNSIGNED) != 0;
            bool is_l = (fl & (TF_LONG | TF_LLONG)) != 0;
            if (is_l) tid = is_u ? TID_U64 : TID_I64;
            else if (is_u) tid = (val > 0xFFFFFFFFULL) ? TID_U64 : TID_U32;
            else if (val > 0x7FFFFFFFULL) tid = (val > 0xFFFFFFFFULL || !(fl & TF_HEX)) ? ((val > 0x7FFFFFFFFFFFFFFFULL) ? TID_U64 : TID_I64) : TID_U32;
            return {tid, false, 0, 0};
        }
        if (k == TK_CHAR) {
            uint64_t val = cur.tok_val();
            const uint32_t ctid = char_lit_type(cur.tok_flags());
            cur.pos++;
            a.mov_ri64(RAX, val);
            return {ctid, false, 0, 0};
        }
        if (k == TK_FLOAT) {
            uint64_t bits = cur.tok_val();
            uint16_t fl   = cur.tok_flags();
            if (fl & TF_LDOUBLE) { f80_token(); cur.pos++; return {TID_F80, false, 0, 0}; }
            cur.pos++;
            bool is_f32 = (fl & TF_FLOAT32) != 0;
            emit_float_imm(bits, is_f32);
            return {is_f32 ? ((fl & TF_CHAR16) ? TID_F16 : TID_F32) : TID_F64, false, 0, 0};
        }
        if (k == TK_STR) {
            uint32_t slen = 0, stid = 0;
            uint32_t roff = emit_string_to_rodata(cur, *env, slen, &stid);
            a.lea_rip_reloc(RAX, roff, 0, REL_RODATA);
            return {stid, true, 0, 0};
        }
        if (k == TK_IDENT) {
            uint64_t h = cur.tok_val();
            const char* nm = cur.tok_str();
            uint32_t nl = cur.tok_len();
            // C99 __func__ / __FUNCTION__ / __PRETTY_FUNCTION__ (hash-filtered: 0 d_src reads for 99.9% of idents!)
            constexpr uint64_t H_FUNC   = decl_fnv1a_cstr("__func__");
            constexpr uint64_t H_FN     = decl_fnv1a_cstr("__FUNCTION__");
            constexpr uint64_t H_PFN    = decl_fnv1a_cstr("__PRETTY_FUNCTION__");
            if ((h == H_FUNC && nl == 8 && dev_streq_cstr(nm, 8, "__func__")) ||
                (h == H_FN && nl == 12 && dev_streq_cstr(nm, 12, "__FUNCTION__")) ||
                (h == H_PFN && nl == 19 && dev_streq_cstr(nm, 19, "__PRETTY_FUNCTION__"))) {
                cur.pos++;
                const SymRec& fs = env->syms[func_sym_id];
                const char* fnm_p = tu_str_ptr(*env, cur.ts->d_src, fs.name_off);
                uint32_t roff = tu_alloc_rodata(*env, fs.name_len + 1, 1);
                for (uint32_t i = 0; i < fs.name_len && roff + i < env->rodata_cap; i++)
                    env->rodata[roff + i] = (uint8_t)fnm_p[i];
                if (roff + fs.name_len < env->rodata_cap) env->rodata[roff + fs.name_len] = 0;
                a.lea_rip_reloc(RAX, roff, 0, REL_RODATA);
                return {tu_make_array(*env, TID_I8, fs.name_len + 1, true), true, 0, 0};
            }
            cur.pos++;

            int32_t li = find_local(h, nm, nl);
            if (li >= 0) {
                const LocalVar& lv = sc->locals[li];
                if (lv.kind == 3) { // local enumval
                    a.mov_ri64(RAX, (uint64_t)lv.enum_val);
                    return {lv.type_id ? lv.type_id : TID_I32, false, 0, 0};
                }
                if (lv.kind == 4) { // VLA
                    a.mov_rm64(RAX, RBP, lv.rbp_off);
                    return {lv.type_id, true, 0, 0};
                }
                if (lv.kind == 1 || lv.kind == 5) { // static local; more alignment than the stack has
                    if (lv.kind == 5) over_addr(lv.rbp_off, env->types[lv.type_id].size ? env->types[lv.type_id].size : 8, lv.enum_val);
                    else emit_sym_addr(RAX, (uint32_t)lv.rbp_off, env->types[lv.type_id].kind != TY_ARRAY);
                    if (env->types[lv.type_id].kind != TY_ARRAY && !ty_is_agg(env->types[lv.type_id]) && env->types[lv.type_id].kind != TY_VA_LIST) {
                        emit_load(lv.type_id, RAX, 0, 0, fx_acc(lv.type_id, FXA_TYPED));
                    }
                    return {lv.type_id, true, 0, 0, 0, FXA_TYPED};
                }
                // Stack local
                if (env->types[lv.type_id].kind == TY_ARRAY || ty_is_agg(env->types[lv.type_id]) || env->types[lv.type_id].kind == TY_VA_LIST) {
                    uint32_t lsz = env->types[lv.type_id].size ? env->types[lv.type_id].size : 8;
                    a.lea(RAX, RBP, lv.rbp_off, lsz);
                } else {
                    emit_load(lv.type_id, RBP, lv.rbp_off);
                }
                return {lv.type_id, true, 0, 0, 0, FXA_TYPED};
            }

            uint64_t pt_sym0 = prof ? clock64() : 0ULL;
            int32_t sid = find_global_sym_cached(h, nm, nl);
            if (prof) { prof->clk_sym += (clock64() - pt_sym0); prof->cnt_sym++; }
            if (sid >= 0) {
                const SymRec& sr = env->syms[sid];
                if (sr.kind == SYM_ENUMVAL) {
                    a.mov_ri64(RAX, (uint64_t)sr.val);
                    return {sr.type_id, false, 0, 0};
                }
                if (sr.kind == SYM_FUNC) {
                    if (sr.type_id >= env->max_types) ensure_fn_type((uint32_t)sid, TID_I32);
                    // Direct call fast-path if followed immediately by '('!
                    if (cur.kind() == TK_LPAREN) {
                        return gen_call(sr.type_id, sid, depth + 1);
                    }
                    emit_sym_addr(RAX, (uint32_t)sid);
                    return {sr.type_id, false, 0, 0};
                }
                // Global register variable (e.g. `register unsigned long current_stack_pointer asm("rsp");`)
                if (sr.section == SEC_REGVAR) {
                    uint8_t rr = RSP;
                    if (sr.asm_name_len > 0) {
                        const char* rn = tu_str_ptr(*env, cur.src, sr.asm_name_off);
                        uint32_t rl = sr.asm_name_len;
                        if (rl > 0 && rn[0] == '%') { rn++; rl--; }
                        if (dev_streq_cstr(rn, rl, "rsp") || dev_streq_cstr(rn, rl, "esp")) rr = RSP;
                        else if (dev_streq_cstr(rn, rl, "rbp") || dev_streq_cstr(rn, rl, "ebp")) rr = RBP;
                        else if (dev_streq_cstr(rn, rl, "rbx") || dev_streq_cstr(rn, rl, "ebx")) rr = RBX;
                    }
                    a.mov_rr64(RAX, rr);
                    return {sr.type_id, false, 0, 0};
                }
                // cgfix: a `const` integer with a constant initialiser: its value, not a load
                {
                    int64_t cg_gv = 0;
                    const uint8_t cg_nk = cur.kind();
                    if (!(cg_nk >= TK_ASSIGN && cg_nk <= TK_OR_ASSIGN) && cg_nk != TK_INC && cg_nk != TK_DEC && cg_const_global(sid, cg_gv)) {
                        a.mov_ri64(RAX, (uint64_t)cg_gv);
                        return {sr.type_id, false, 0, 0};
                    }
                }
                // Global variable
                emit_sym_addr(RAX, (uint32_t)sid, env->types[sr.type_id].kind != TY_ARRAY);
                if (env->types[sr.type_id].kind != TY_ARRAY && !ty_is_agg(env->types[sr.type_id]) && env->types[sr.type_id].kind != TY_VA_LIST) {
                    emit_load(sr.type_id, RAX, 0, 0, fx_acc(sr.type_id, FXA_TYPED));
                }
                return {sr.type_id, true, 0, 0, 0, FXA_TYPED};
            }

            // Implicit external function call (C89/legacy compatibility)
            if (cur.kind() == TK_LPAREN) {
                if (nl >= 13u && nl <= 24u && nm[0] == '_' && nm[2] == 'b') {
                    const int mb = math_builtin_by_name(h, nl);
                    ExprVal mr{};
                    // the floating-point ones need SSE registers: not with -mno-sse (kernel code)
                    if (mb >= 0 && (mb == MB_ALIGNED || cf_inline_math(env->compile_flags)) && try_gen_math_builtin(mb, depth + 1, mr)) return mr;
                }
                if (nl > 10u && dev_streq_cstr(cur.ts->d_src + cur.ts->d_off[cur.pos - 1], 10, "__builtin_")) {
                    ExprVal br{};
                    if (gen_builtin(cur.ts->d_off[cur.pos - 1] + 10u, nl - 10u, depth, br)) return br;
                    tu_no_builtin(*env, tag_cur_off(cur.ts->d_off[cur.pos - 1]), nl);
                }
                if ((nl > 7u && dev_streq_cstr(cur.ts->d_src + cur.ts->d_off[cur.pos - 1], 7, "__sync_")) || (nl > 9u && dev_streq_cstr(cur.ts->d_src + cur.ts->d_off[cur.pos - 1], 9, "__atomic_"))) {
                    ExprVal av{};
                    if (gen_atomic(cur.ts->d_src + cur.ts->d_off[cur.pos - 1], nl, depth, av)) return av;
                }
                if (diag_unknown_builtin(cur.ts->d_src + cur.ts->d_off[cur.pos - 1], nl)) {}
                else if (in_part()) {   // (the other part may have it: the function is compiled again in one piece, which must not find a symbol made here)
                    table_full();
                    cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                    a.mov_ri64(RAX, 0);
                    return {TID_I32, false, 0, 0};
                }
                else tu_undeclared(*env, tag_cur_off(cur.ts->d_off[cur.pos - 1]), nl, true);
                SymRec sr{};
                sr.name_hash = h; sr.name_off = tag_cur_off(cur.ts->d_off[cur.pos - 1]); sr.name_len = nl;
                TypeRec ft{}; ft.kind = TY_FUNC; ft.base = TID_I32; ft.is_complete = 1; ft.size = 8; ft.align = 8;
                sr.type_id = tu_alloc_type(*env, ft);
                sr.kind = SYM_FUNC; sr.linkage = LINK_EXTERN; sr.section = SEC_UNDEF;
                sid = tu_add_sym(*env, env->sym_hash, sr);
                return gen_call(sr.type_id, sid, depth + 1);
            }
            if (in_part()) table_full(); else tu_undeclared(*env, tag_cur_off(cur.ts->d_off[cur.pos - 1]), nl, false);
            a.mov_ri64(RAX, 0);
            return {TID_I32, false, 0, 0};
        }
        if (k == TK_LPAREN && cur.kind(1) == TK_FLOAT && cur.kind(2) == TK_SLASH) { ExprVal nv{}; if (nan_literal(nv)) return nv; }
        if (k == TK_LPAREN) {
            // GNU statement expression `({ ... })` (cold -> __noinline__!)
            if (cur.kind(1) == TK_LBRACE) return gen_primary_stmt_expr(depth);
            // Compound literal `(Type){ ... }`: O(1) pre-filter via d_match so 99.99% of `(` skip is_type_start!
            uint32_t rp_m = cur.ts->d_match ? __ldg(cur.ts->d_match + cur.pos) : UINT32_MAX;
            if (rp_m == UINT32_MAX || (rp_m + 1 < cur.end && __ldg(cur.kinds + rp_m + 1) == TK_LBRACE)) {
                ExprVal clv{};
                if (try_gen_primary_complit(depth, clv)) return clv;
            }
            // O(1) Memo shortcut for pure compile-time boolean parenthesized expressions (e.g. Linux REQUIRED_MASK_BIT_SET!)
            if (rp_m != UINT32_MAX && rp_m < cur.end && rp_m > cur.pos + 16u) {
                const ConstMemoEntry& m1 = sc->const_memo[memo_idx(cur.pos, rp_m + 1u)];
                if (m1.epoch == const_memo_epoch && m1.s == cur.pos && m1.e == rp_m + 1u &&
                    m1.status == 1u && m1.is_bool_expr == 1u) {
                    a.mov_ri32(RAX, (uint32_t)m1.val);
                    cur.pos = rp_m + 1u;
                    return {TID_I32, false, 0, 0};
                }
                const ConstMemoEntry& m2 = sc->const_memo[memo_idx(cur.pos + 1u, rp_m)];
                if (m2.epoch == const_memo_epoch && m2.s == cur.pos + 1u && m2.e == rp_m &&
                    m2.status == 1u && m2.is_bool_expr == 1u) {
                    a.mov_ri32(RAX, (uint32_t)m2.val);
                    cur.pos = rp_m + 1u;
                    return {TID_I32, false, 0, 0};
                }
            }
            // Peel redundant nested parentheses `((((expr))))` in 0 recursive calls
            uint32_t peeled = 1;
            cur.pos++;
            if (cur.ts->d_match && rp_m != UINT32_MAX) {
                uint32_t cur_rp = rp_m;
                while (cur.kind() == TK_LPAREN && cur.kind(1) != TK_LBRACE) {
                    uint32_t inner_rp = __ldg(cur.ts->d_match + cur.pos);
                    if (inner_rp + 1 == cur_rp) {
                        cur.pos++;
                        cur_rp = inner_rp;
                        peeled++;
                    } else break;
                }
            }
            // Zero-recursion fast-path for parenthesized integer literal `(28)`!
            if (cur.kind() == TK_INT && cur.kind(1) == TK_RPAREN) {
                uint64_t val = cur.tok_val();
                uint16_t fl  = cur.tok_flags();
                uint32_t tid = TID_I32;
                bool is_u = (fl & TF_UNSIGNED) != 0;
                bool is_l = (fl & (TF_LONG | TF_LLONG)) != 0;
                if (is_l) tid = is_u ? TID_U64 : TID_I64;
                else if (is_u) tid = (val > 0xFFFFFFFFULL) ? TID_U64 : TID_U32;
                else if (val > 0x7FFFFFFFULL) tid = (val > 0xFFFFFFFFULL || !(fl & TF_HEX)) ? ((val > 0x7FFFFFFFFFFFFFFFULL) ? TID_U64 : TID_I64) : TID_U32;
                if ((tid == TID_I32 || tid == TID_U32) && val <= 0xFFFFFFFFULL) a.mov_ri32(RAX, (uint32_t)val);
                else a.mov_ri64(RAX, val);
                cur.pos += 1 + peeled;
                return {tid, false, 0, 0};
            }
            ExprVal v = gen_expr(depth + 1);
            for (uint32_t pi = 0; pi < peeled; pi++) cur.match(TK_RPAREN);
            return v;
        }

        // Cold compiler builtins -> separated into __noinline__ helper so gen_primary fits in L1 I-cache!
        return gen_primary_builtin(k, depth);
    }

    __device__ __noinline__ ExprVal gen_primary_stmt_expr(int depth) {
        cur.pos += 2;
        se_depth++;
        push_scope();
        bool saved_term = stmt_terminated;
        ExprVal last = {TID_VOID, false, 0, 0};
        while (cur.pos < cur.end && cur.kind() != TK_RBRACE && cur.kind() != TK_EOF) {
            uint32_t before = cur.pos;
            if (cur.kind() == TK_SEMI) { cur.pos++; continue; }
            if (cur.kind() == TK_IDENT && at_local_labels()) { gen_local_labels(); continue; }
            while (cur.kind() == TK_IDENT && cur.kind(1) == TK_COLON) {
                uint64_t lh = cur.tok_val();
                uint32_t lo_raw = cur.tok_off(), ll = cur.tok_len();
                uint32_t lo = tag_cur_off(lo_raw);
                const uint32_t lbl_id = label_id(lh, ll);
                bool dup_lbl = false;
                for (uint32_t li = 0; li < num_labels; li++) {
                    if (sc->labels[li].inline_id == lbl_id && sc->labels[li].hash == lh && sc->labels[li].len == ll &&
                        dev_streq(tu_str_ptr(*env, cur.src, sc->labels[li].off), sc->labels[li].len, cur.src + lo_raw, ll)) {
                        dup_lbl = true; break;
                    }
                }
                if (num_labels < FC_MAX_LABELS) { sc->labels[num_labels++] = {lh, lo, ll, a.pos, lbl_id}; label_note(sc->labels[num_labels - 1u]); }
                else table_full();
                if (!dup_lbl) a.clabel(lo, ll, lbl_id);
                cur.pos += 2;
            }
            if (cur.kind() == TK_RBRACE || cur.kind() == TK_EOF) break;
            if (cur.kind() == TK_SEMI) { cur.pos++; continue; }
            if (is_local_or_global_type_start()) {
                gen_local_decl(depth + 1);
            } else {
                bool is_ctrl = (cur.kind() == TK_IF || cur.kind() == TK_WHILE || cur.kind() == TK_FOR ||
                                cur.kind() == TK_DO || cur.kind() == TK_SWITCH || cur.kind() == TK_RETURN ||
                                cur.kind() == TK_GOTO || cur.kind() == TK_BREAK || cur.kind() == TK_CONTINUE ||
                                cur.kind() == TK_LBRACE || cur.kind() == TK_ASM || cur.kind() == TK_STATIC_ASSERT);
                if (is_ctrl) gen_stmt(depth + 1);
                else { last = gen_expr(depth + 1); cur.match(TK_SEMI); }
            }
            if (cur.pos == before) cur.pos++;
        }
        if (scope_depth > 0 && !stmt_terminated && has_cleanup_in(sc->scope_base[scope_depth - 1])) {
            uint32_t ldt = ty_decay(*env, last.type_id);
            bool lf = ty_is_float(env->types[ldt]);
            int32_t ctmp = alloc_stack(8, 8);
            if (lf) a.movsd_mx(RBP, ctmp, XMM0); else a.mov_mr64(RBP, ctmp, RAX);
            pop_scope(true, false);
            if (lf) a.movsd_xm(XMM0, RBP, ctmp); else a.mov_rm64(RAX, RBP, ctmp);
        } else {
            bool keep_agg = (last.type_id < env->max_types) &&
                            (ty_is_agg(env->types[last.type_id]) || env->types[last.type_id].kind == TY_ARRAY);
            pop_scope(false, !keep_agg);
        }
        se_depth--;
        stmt_terminated = saved_term;
        cur.match(TK_RBRACE);
        cur.match(TK_RPAREN);
        return last;
    }

    __device__ __noinline__ void gen_over_complit(uint32_t tid, int depth, bool addr = false) {   // `(T){ ... }` of a type with more alignment than the stack
        const uint32_t size = env->types[tid].size ? env->types[tid].size : 8u, al = env->types[tid].align;
        const int32_t slot = over_slot(size, al);
        over_init(tid, slot, al, depth + 1);
        over_addr(slot, size, (int64_t)al << 32);
        if (!addr && !ty_is_agg(env->types[tid]) && env->types[tid].kind != TY_ARRAY) emit_load(tid, RAX, 0);
    }
    __device__ __noinline__ bool try_gen_primary_complit(int depth, ExprVal& out) {
        TokCursor probe{cur.ts, cur.pos + 1, cur.end};
        LocalTypedefTable lt_p = get_ltabs();
        if (!is_type_start(probe, *env, &lt_p)) return false;
        uint32_t save_p = cur.pos;
        cur.pos++;
        uint32_t tid = parse_type_name(cur, *env, 0, &lt_p);
        if (cur.kind() == TK_RPAREN && cur.kind(1) == TK_LBRACE) {
            cur.pos++; // consume ')'
            if (env->types[tid].kind == TY_ARRAY && !env->types[tid].is_complete) {
                uint32_t cnt = init_len(tid, true);
                tid = tu_make_array(*env, env->types[tid].base, cnt, true);
            }
            if (over_aligned(tid, env->types[tid].align)) { gen_over_complit(tid, depth); out = {tid, true, 0, 0}; return true; }
            int32_t slot = alloc_stack(env->types[tid].size, env->types[tid].align);
            gen_local_init(tid, slot, false, depth + 1);
            if (ty_is_agg(env->types[tid]) || env->types[tid].kind == TY_ARRAY) a.lea(RAX, RBP, slot, env->types[tid].size ? env->types[tid].size : 8);
            else emit_load(tid, RBP, slot);
            out = {tid, true, 0, 0};
            return true;
        }
        cur.pos = save_p;
        return false;
    }

    __device__ __noinline__ ExprVal gen_primary_builtin(uint8_t k, int depth) {
        // ---- Compiler Builtins (va_start, va_arg, va_end, va_copy, offsetof, expect, bswap, clz, ctz, popcount) ----
        if (k == TK_BUILTIN_VA_START) {
            cur.pos++; cur.match(TK_LPAREN);
            ExprVal ap = gen_assign(depth + 1); // evaluates va_list address (decays to ptr!) in RAX
            (void)ap;
            cur.match(TK_COMMA);
            // Skip `last` parameter expression without clobbering RAX!
            int pd = 0;
            while (cur.pos < cur.end) {
                uint8_t tk = cur.kind();
                if (tk == TK_LPAREN) pd++;
                else if (tk == TK_RPAREN) { if (pd == 0) break; pd--; }
                cur.pos++;
            }
            cur.match(TK_RPAREN);
            // SysV va_list layout: { uint32 gp_offset; uint32 fp_offset; void* overflow_arg_area; void* reg_save_area; }
            a.mov_ri32(RCX, va_gp_start);
            a.mov_mr32(RAX, 0, RCX);
            a.mov_ri32(RCX, va_fp_start);
            a.mov_mr32(RAX, 4, RCX);
            a.lea(RCX, RBP, va_overflow_off);
            a.mov_mr64(RAX, 8, RCX);
            a.lea(RCX, RBP, rsa_rbp_off, 176u);
            a.mov_mr64(RAX, 16, RCX);
            return {TID_VOID, false, 0, 0};
        }
        if (k == TK_BUILTIN_VA_END) {
            cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            return {TID_VOID, false, 0, 0};
        }
        if (k == TK_BUILTIN_VA_COPY) {
            cur.pos++; cur.match(TK_LPAREN);
            gen_assign(depth + 1); // dst ptr in RAX
            a.push(RAX);
            cur.match(TK_COMMA);
            gen_assign(depth + 1); // src ptr in RAX
            a.pop(RCX);            // dst in RCX
            for (int off = 0; off < 24; off += 8) {
                a.mov_rm64(RDX, RAX, off);
                a.mov_mr64(RCX, off, RDX);
            }
            cur.match(TK_RPAREN);
            return {TID_VOID, false, 0, 0};
        }
        if (k == TK_BUILTIN_VA_ARG) {
            cur.pos++; cur.match(TK_LPAREN);
            gen_assign(depth + 1); // ap pointer in RAX
            a.push(RAX);
            cur.match(TK_COMMA);
            uint32_t vtid = ty_unmark(*env, parse_type_name(cur, *env, 0));
            cur.match(TK_RPAREN);
            a.pop(R10); // ap pointer in R10

            const TypeRec& vt = env->types[vtid];
            if (ty_is_float(vt)) {
                // Check fp_offset ([R10+4]) <= 160
                a.mov_rm32(RCX, R10, 4);
                a.cmp_ri32(RCX, 160);
                uint32_t j_ovf = a.jcc_rel32(CC_A);
                a.mov_rm64(RDX, R10, 16); // reg_save_area
                a.add_rr64(RDX, RCX);
                a.add_ri64(RCX, 16);
                a.mov_mr32(R10, 4, RCX);
                uint32_t j_load = a.jmp_rel32();
                a.patch_branch(j_ovf, a.pos);
                a.mov_rm64(RDX, R10, 8);  // overflow_arg_area
                a.lea(RCX, RDX, 8);
                a.mov_mr64(R10, 8, RCX);
                a.patch_branch(j_load, a.pos);
                emit_load(vtid, RDX, 0);
            } else if (!ty_is_agg(vt)) {
                // Integer/pointer: check gp_offset ([R10+0]) <= 40
                a.mov_rm32(RCX, R10, 0);
                a.cmp_ri32(RCX, 40);
                uint32_t j_ovf = a.jcc_rel32(CC_A);
                a.mov_rm64(RDX, R10, 16); // reg_save_area
                a.add_rr64(RDX, RCX);
                a.add_ri64(RCX, 8);
                a.mov_mr32(R10, 0, RCX);
                uint32_t j_load = a.jmp_rel32();
                a.patch_branch(j_ovf, a.pos);
                a.mov_rm64(RDX, R10, 8);
                a.lea(RCX, RDX, 8);
                a.mov_mr64(R10, 8, RCX);
                a.patch_branch(j_load, a.pos);
                emit_load(vtid, RDX, 0);
            } else {
                // Aggregate. One of up to 16 bytes whose eightbytes are INTEGER / SSE class was passed in
                // registers if enough of them were left for the whole object (SysV AMD64 3.5.7): fetch
                // each eightbyte from the register save area into a temporary. Otherwise, and for larger
                // or MEMORY class objects, it is in the overflow area. Result: its address in RAX.
                uint32_t step = (vt.size + 7u) & ~7u;
                SysvClass pc = classify_sysv_agg(*env, vtid);
                if (pc.n_eightbytes == 4) pc = {SYSV_MEM, SYSV_MEM, 0};       // (an unnamed argument of 32 bytes is always on the stack)
                int need_gp = 0, need_fp = 0;
                if (pc.n_eightbytes > 0) {
                    need_gp = (pc.lo == SYSV_INT ? 1 : 0) + (pc.n_eightbytes == 2 && pc.hi == SYSV_INT ? 1 : 0);
                    need_fp = (pc.lo == SYSV_SSE ? 1 : 0) + (pc.n_eightbytes == 2 && pc.hi == SYSV_SSE ? 1 : 0);
                }
                uint32_t j_ovf1 = UINT32_MAX, j_ovf2 = UINT32_MAX, j_done = UINT32_MAX;
                if (need_gp + need_fp > 0) {
                    int32_t tmp = alloc_stack(16, 16);
                    if (need_gp) { a.mov_rm32(RCX, R10, 0); a.cmp_ri32(RCX, 48 - 8 * need_gp); j_ovf1 = a.jcc_rel32(CC_A); }
                    if (need_fp) { a.mov_rm32(RCX, R10, 4); a.cmp_ri32(RCX, 176 - 16 * need_fp); j_ovf2 = a.jcc_rel32(CC_A); }
                    for (int eb = 0; eb < (pc.hi == SYSV_SSEUP ? 1 : (int)pc.n_eightbytes); eb++) {
                        bool sse = ((eb == 0 ? pc.lo : pc.hi) == SYSV_SSE);
                        int32_t fld = sse ? 4 : 0;               // fp_offset : gp_offset
                        a.mov_rm32(RCX, R10, fld);
                        a.mov_rm64(RDX, R10, 16);                // reg_save_area
                        a.add_rr64(RDX, RCX);
                        if (pc.hi == SYSV_SSEUP) { mm_ld(XMM0, RDX, 0, 16); mm_st(RBP, tmp, XMM0, 16); }
                        else { a.mov_rm64(RAX, RDX, 0); a.mov_mr64(RBP, tmp + eb * 8, RAX); }
                        a.add_ri64(RCX, sse ? 16 : 8);
                        a.mov_mr32(R10, fld, RCX);
                    }
                    a.lea(RAX, RBP, tmp);
                    j_done = a.jmp_rel32();
                    if (j_ovf1 != UINT32_MAX) a.patch_branch(j_ovf1, a.pos);
                    if (j_ovf2 != UINT32_MAX) a.patch_branch(j_ovf2, a.pos);
                }
                a.mov_rm64(RAX, R10, 8);
                const int va_al = stack_arg_align(vt);
                if (va_al > 8) { a.add_ri64(RAX, va_al - 1); a.and_ri64(RAX, -va_al); }
                a.lea(RCX, RAX, (int32_t)step);
                a.mov_mr64(R10, 8, RCX);
                if (j_done != UINT32_MAX) a.patch_branch(j_done, a.pos);
            }
            return {vtid, false, 0, 0};
        }
        if (k == TK_BUILTIN_OFFSETOF) {
            cur.pos++;
            cur.match(TK_LPAREN);
            LocalTypedefTable lt = get_ltabs();
            uint32_t cur_tid = parse_type_name(cur, *env, 0, &lt);
            cur.match(TK_COMMA);
            uint64_t const_off = 0;
            bool has_dyn = false;
            while (cur.pos < cur.end && cur.kind() != TK_RPAREN) {
                if (cur.kind() == TK_DOT) cur.pos++;
                if (cur.kind() == TK_IDENT) {
                    FieldRec f{}; uint32_t ex = 0;
                    if (tu_find_field(*env, cur.ts->d_src, cur_tid, cur.tok_val(), cur.tok_str(), cur.tok_len(), f, ex)) {
                        const_off += (uint64_t)(f.offset + ex);
                        cur_tid = f.type_id;
                    }
                    cur.pos++;
                } else if (cur.kind() == TK_LBRACK) {
                    cur.pos++;
                    uint32_t elem_sz = 1;
                    if (env->types[cur_tid].kind == TY_ARRAY) {
                        cur_tid = env->types[cur_tid].base;
                        elem_sz = env->types[cur_tid].size;
                    }
                    uint32_t idx_s = cur.pos, idx_e = idx_s;
                    {
                        int bd = 1;
                        while (idx_e < cur.end && bd > 0) {
                            uint8_t tk = cur.kinds[idx_e];
                            if (tk == TK_LBRACK) bd++;
                            else if (tk == TK_RBRACK) { bd--; if (bd == 0) break; }
                            idx_e++;
                        }
                    }
                    int64_t cidx = 0;
                    if (is_range_pure_const(idx_s, idx_e, cidx)) {
                        const_off += (uint64_t)(cidx * (int64_t)elem_sz);
                        cur.pos = (idx_e < cur.end) ? (idx_e + 1) : idx_e;
                    } else {
                        if (has_dyn) a.push(RAX);
                        ExprVal iv = gen_subscript(depth + 1);
                        cur.match(TK_RBRACK);
                        emit_cast(iv.type_id, TID_U64);
                        if (elem_sz == 0) a.mov_ri64(RAX, 0);
                        else if (elem_sz > 1) a.imul_rri64(RAX, RAX, (int32_t)elem_sz);
                        if (has_dyn) {
                            a.pop(RCX);
                            a.add_rr64(RAX, RCX);
                        }
                        has_dyn = true;
                    }
                } else break;
            }
            cur.match(TK_RPAREN);
            if (!has_dyn) {
                a.mov_ri64(RAX, const_off);
            } else if (const_off != 0) {
                if (const_off <= 0x7FFFFFFFULL) a.add_ri64(RAX, (int32_t)const_off);
                else { a.mov_ri64(RCX, const_off); a.add_rr64(RAX, RCX); }
            }
            return {TID_U64, false, 0, 0};
        }
        if (k == TK_BUILTIN_EXPECT) {
            cur.pos++; cur.match(TK_LPAREN);
            ExprVal v = gen_assign(depth + 1);
            {   // it takes and returns a long (an int needs no conversion to behave like one)
                const TypeRec& et = env->types[ty_decay(*env, v.type_id)];
                if (ty_is_float(et) || ty_is_wide(et) || et.kind == TY_U32 || et.kind == TY_U64 || et.kind == TY_ENUM) { emit_cast(ty_decay(*env, v.type_id), TID_I64); v = {TID_I64, false, 0, 0}; }
            }
            if (cur.match(TK_COMMA)) {
                a.push(RAX);
                gen_assign(depth + 1);
                a.pop(RAX);
            }
            cur.match(TK_RPAREN);
            return v;
        }
        if (k == TK_BUILTIN_CONSTANT_P) {
            cur.pos++;
            int64_t is_c = 0;
            if (cur.kind() == TK_LPAREN) {
                uint32_t arg_s = cur.pos + 1;
                cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                uint32_t arg_e = (cur.pos > arg_s) ? (cur.pos - 1) : arg_s;
                int64_t dummy = 0;
                if (is_range_pure_const(arg_s, arg_e, dummy)) is_c = 1;
            }
            a.mov_ri64(RAX, (uint64_t)is_c);
            return {TID_I32, false, 0, 0};
        }
        if (k == TK_BUILTIN_CHOOSE_EXPR) {
            cur.pos++; cur.match(TK_LPAREN);
            // the condition may name locals (types for sizeof, enumerators): evaluate it with them in view
            LocalTypedefTable lt_ce = get_ltabs();
            int64_t cond = eval_const_expr_lt(cur, *env, &lt_ce, 0, true);
            cur.match(TK_COMMA);
            ExprVal res{TID_I32, false, 0, 0};
            if (cond) {
                res = gen_assign(depth + 1);
                cur.match(TK_COMMA);
                skip_dead_expr(TK_RPAREN);
            } else {
                skip_dead_expr(TK_COMMA, TK_RPAREN);
                cur.match(TK_COMMA);
                res = gen_assign(depth + 1);
            }
            cur.match(TK_RPAREN);
            return res;
        }
        if (k == TK_BUILTIN_TYPES_COMPAT) {
            cur.pos++; cur.match(TK_LPAREN);
            LocalTypedefTable lt = get_ltabs();
            uint32_t t1 = parse_type_name(cur, *env, 0, &lt);
            cur.match(TK_COMMA);
            uint32_t t2 = parse_type_name(cur, *env, 0, &lt);
            cur.match(TK_RPAREN);
            a.mov_ri64(RAX, ty_are_compatible(*env, t1, t2) ? 1ULL : 0ULL);
            return {TID_I32, false, 0, 0};
        }
        if (k == TK_GENERIC) {
            cur.pos++; cur.match(TK_LPAREN);
            // Dry-run controlling expression to get its exact decayed type with zero emitted code!
            uint32_t save_a = a.pos, save_r = a.num_relocs;
            bool save_ov = a.overflow;
            ExprVal ctrl = gen_assign(depth + 1);
            a.pos = save_a; a.num_relocs = save_r; a.overflow = save_ov;
            uint32_t ctrl_tid = ty_decay(*env, ctrl.type_id);
            cur.match(TK_COMMA);

            uint32_t matched_pos = UINT32_MAX, default_pos = UINT32_MAX;
            LocalTypedefTable lt = get_ltabs();
            while (cur.pos < cur.end && cur.kind() != TK_RPAREN) {
                bool is_def = cur.match(TK_DEFAULT);
                uint32_t cand_tid = TID_VOID;
                if (!is_def) cand_tid = parse_type_name(cur, *env, 0, &lt);
                cur.match(TK_COLON);
                uint32_t expr_pos = cur.pos;
                if (is_def) { default_pos = expr_pos; }
                else if (matched_pos == UINT32_MAX && ty_are_compatible(*env, ctrl_tid, cand_tid)) {
                    matched_pos = expr_pos;
                }
                skip_dead_expr(TK_COMMA, TK_RPAREN);
                if (!cur.match(TK_COMMA)) break;
            }
            cur.match(TK_RPAREN);
            uint32_t after_generic = cur.pos;
            uint32_t pick = (matched_pos != UINT32_MAX) ? matched_pos : default_pos;
            ExprVal res{TID_I32, false, 0, 0};
            if (pick != UINT32_MAX) {
                cur.pos = pick;
                res = gen_assign(depth + 1);
            }
            cur.pos = after_generic;
            return res;
        }
        if (k == TK_BUILTIN_UNREACHABLE) {
            cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            return {TID_VOID, false, 0, 0};
        }
        if (k == TK_BUILTIN_TRAP) {
            cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            a.ud2();
            return {TID_VOID, false, 0, 0};
        }
        if (k == TK_BUILTIN_PREFETCH) {
            cur.pos++;
            const uint32_t lp = cur.pos;
            cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            if (!is_kernel_model() && cur.pos > lp + 2u) {
                const uint32_t end = cur.pos;
                cur.pos = lp + 1u;
                const ExprVal v = gen_assign(depth + 1);
                int64_t rw = 0, loc = 3;
                if (cur.match(TK_COMMA)) { rw = const_expr_here(cur); if (cur.match(TK_COMMA)) loc = const_expr_here(cur); }
                const TypeRec& vt = env->types[v.type_id];
                if (!ty_is_float(vt) && !ty_is_wide(vt))
                    a.vec_insn(loc == 0 ? VI_PREFETCHNTA : loc == 1 ? VI_PREFETCHT2 : loc == 2 ? VI_PREFETCHT1 : VI_PREFETCHT0, 0u, 0, 0, 0, 0, true, RAX, 0);
                (void)rw;
                cur.pos = end;
                return {TID_VOID, false, 0, 0};
            }
            if (cur.pos > lp + 2u && range_may_have_se(lp + 1u, cur.pos - 1u)) {   // kernel: no code for the prefetch itself, but `prefetch(p++)` steps p
                const uint32_t end = cur.pos;
                cur.pos = lp + 1u;
                gen_assign(depth + 1);
                cur.pos = end;
            }
            return {TID_VOID, false, 0, 0};
        }
        if (k == TK_BUILTIN_EXTRACT_RET) {
            cur.pos++; cur.match(TK_LPAREN);
            gen_assign(depth + 1);
            cur.match(TK_RPAREN);
            return {tu_make_ptr(*env, TID_VOID), false, 0, 0};
        }
        if (k == TK_BUILTIN_FFS || k == TK_BUILTIN_FFSLL) {
            cur.pos++; cur.match(TK_LPAREN); gen_assign(depth + 1); cur.match(TK_RPAREN);
            if (k == TK_BUILTIN_FFS) a.test_rr32(RAX, RAX); else a.test_rr64(RAX, RAX);
            uint32_t jz = a.jcc_rel32(CC_E);
            if (k == TK_BUILTIN_FFS) a.bsf32(RAX, RAX); else a.bsf64(RAX, RAX);
            a.add_ri32(RAX, 1);
            uint32_t je = a.jmp_rel32();
            a.patch_branch(jz, a.pos);
            a.mov_ri32(RAX, 0);
            a.patch_branch(je, a.pos);
            return {TID_I32, false, 0, 0};
        }
        if (k == TK_BUILTIN_OBJ_SIZE) {
            cur.pos++; cur.match(TK_LPAREN);
            skip_dead_expr(TK_COMMA, TK_RPAREN);
            int64_t os_type = 0;
            if (cur.match(TK_COMMA)) os_type = const_expr_here(cur);
            cur.match(TK_RPAREN);
            a.mov_ri64(RAX, (os_type & 2) ? 0ULL : ~0ULL);
            return {TID_U64, false, 0, 0};
        }
        if (k == TK_BUILTIN_RET_ADDR) {
            cur.pos++; cur.match(TK_LPAREN);
            int64_t up = const_expr_here(cur);       // through the frames of the callers, if they have any
            cur.match(TK_RPAREN);
            if (up <= 0 || up > 64) a.mov_rm64(RAX, RBP, 8);
            else { a.mov_rr64(RAX, RBP); while (up-- > 0) a.mov_rm64(RAX, RAX, 0); a.mov_rm64(RAX, RAX, 8); }
            return {TID_VOIDPTR, false, 0, 0};
        }
        if (k == TK_BUILTIN_FRAME_ADDR) {
            cur.pos++; cur.match(TK_LPAREN);
            int64_t up = const_expr_here(cur);       // through the frames of the callers, if they have any
            cur.match(TK_RPAREN);
            if (up <= 0 || up > 64) a.mov_rr64(RAX, RBP);
            else { a.mov_rr64(RAX, RBP); while (up-- > 0) a.mov_rm64(RAX, RAX, 0); }
            return {TID_VOIDPTR, false, 0, 0};
        }
        if (k == TK_BUILTIN_ALLOCA) {
            cur.pos++; cur.match(TK_LPAREN);
            ExprVal szv = gen_assign(depth + 1);
            cur.match(TK_RPAREN);
            emit_cast(ty_decay(*env, szv.type_id), TID_U64);
            sc->seen_alloca = true;
            gen_stack_block();
            return {TID_VOIDPTR, false, 0, 0};
        }
        if (k == TK_BUILTIN_MEMCPY || k == TK_BUILTIN_MEMSET || k == TK_BUILTIN_MEMMOVE ||
            k == TK_BUILTIN_MEMCMP || k == TK_BUILTIN_STRLEN) {
            cur.pos++;
            const char* fn = (k == TK_BUILTIN_MEMCPY) ? "memcpy" :
                             (k == TK_BUILTIN_MEMSET) ? "memset" :
                             (k == TK_BUILTIN_MEMMOVE) ? "memmove" :
                             (k == TK_BUILTIN_MEMCMP) ? "memcmp" : "strlen";
            uint32_t flen = (k == TK_BUILTIN_MEMMOVE) ? 7u : 6u;
            uint32_t rt = (k == TK_BUILTIN_MEMCMP) ? TID_I32 :
                          (k == TK_BUILTIN_STRLEN) ? TID_U64 : TID_VOIDPTR;
            if ((env->compile_flags & CF_INLINE_SMALL) &&
                (k == TK_BUILTIN_MEMCPY || k == TK_BUILTIN_MEMMOVE || k == TK_BUILTIN_MEMSET)) {
                ExprVal mr{};
                if (try_gen_mem_builtin((k == TK_BUILTIN_MEMCPY) ? 0 : (k == TK_BUILTIN_MEMMOVE) ? 1 : 2, depth + 1, mr)) return mr;
            }
            int32_t sid = find_or_add_extern_func(fn, flen, rt);
            if (sid >= 0) return gen_call(env->syms[sid].type_id, sid, depth + 1);
            cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            return {rt, false, 0, 0};
        }
        if (k == TK_BUILTIN_ADD_OVF || k == TK_BUILTIN_SUB_OVF || k == TK_BUILTIN_MUL_OVF) return gen_overflow(k, depth);
        if (k == TK_BUILTIN_BSWAP16 || k == TK_BUILTIN_BSWAP32 || k == TK_BUILTIN_BSWAP64) {
            cur.pos++; cur.match(TK_LPAREN);
            gen_assign_as(k == TK_BUILTIN_BSWAP64 ? TID_U64 : TID_U32, depth);
            cur.match(TK_RPAREN);
            if (k == TK_BUILTIN_BSWAP16) {
                a.mov_rr32(RCX, RAX); a.shr_i64(RAX, 8); a.and_ri64(RAX, 0xFF);
                a.shl_i64(RCX, 8); a.and_ri64(RCX, 0xFF00); a.or_rr64(RAX, RCX);
                return {TID_U16, false, 0, 0};
            } else if (k == TK_BUILTIN_BSWAP32) {
                a.bswap32(RAX); return {TID_U32, false, 0, 0};
            } else {
                a.bswap64(RAX); return {TID_U64, false, 0, 0};
            }
        }
        if (k == TK_BUILTIN_CLZ || k == TK_BUILTIN_CLZLL) {
            cur.pos++; cur.match(TK_LPAREN); gen_assign_as(k == TK_BUILTIN_CLZLL ? TID_U64 : TID_U32, depth); cur.match(TK_RPAREN);
            if (k == TK_BUILTIN_CLZ) { a.bsr32_nz(RAX, RAX); a.xor_ri64(RAX, 31); }   // lzcnt on a target that has it (ir_target_select)
            else { a.bsr64_nz(RAX, RAX); a.xor_ri64(RAX, 63); }
            return {TID_I32, false, 0, 0};
        }
        if (k == TK_BUILTIN_CTZ || k == TK_BUILTIN_CTZLL) {
            cur.pos++; cur.match(TK_LPAREN); gen_assign_as(k == TK_BUILTIN_CTZLL ? TID_U64 : TID_U32, depth); cur.match(TK_RPAREN);
            if (k == TK_BUILTIN_CTZ) a.bsf32_nz(RAX, RAX); else a.bsf64_nz(RAX, RAX);   // tzcnt on a target that has it
            return {TID_I32, false, 0, 0};
        }
        if (k == TK_BUILTIN_POPCOUNT || k == TK_BUILTIN_POPCOUNTLL) {
            cur.pos++; cur.match(TK_LPAREN); gen_assign_as(k == TK_BUILTIN_POPCOUNTLL ? TID_U64 : TID_U32, depth); cur.match(TK_RPAREN);
            if (env->tgt.isa & TGT_POPCNT) {
                if (k == TK_BUILTIN_POPCOUNT) a.popcnt32(RAX, RAX); else a.popcnt64(RAX, RAX);
            } else {
                // No POPCNT instruction on this target (baseline x86-64, kernel builds): count in parallel
                // within the word. x -= (x >> 1) & 0x55..; x = (x & 0x33..) + ((x >> 2) & 0x33..);
                // x = (x + (x >> 4)) & 0x0F..; x = (x * 0x01..) >> 56.
                if (k == TK_BUILTIN_POPCOUNT) a.mov_rr32(RAX, RAX);
                a.push(RDX);
                a.mov_rr64(RCX, RAX); a.shr_i64(RCX, 1); a.mov_ri64(RDX, 0x5555555555555555ull); a.and_rr64(RCX, RDX);
                a.sub_rr64(RAX, RCX);
                a.mov_ri64(RDX, 0x3333333333333333ull);
                a.mov_rr64(RCX, RAX); a.shr_i64(RCX, 2); a.and_rr64(RCX, RDX); a.and_rr64(RAX, RDX);
                a.add_rr64(RAX, RCX);
                a.mov_rr64(RCX, RAX); a.shr_i64(RCX, 4); a.add_rr64(RAX, RCX);
                a.mov_ri64(RDX, 0x0F0F0F0F0F0F0F0Full); a.and_rr64(RAX, RDX);
                a.mov_ri64(RDX, 0x0101010101010101ull); a.imul_rr64(RAX, RDX);
                a.shr_i64(RAX, 56);
                a.pop(RDX);
            }
            return {TID_I32, false, 0, 0};
        }
        if (k == TK_BUILTIN_INF) {
            const bool ld = cur.tok_len() != 18u && cur.tok_str()[cur.tok_len() - 1u] == 'l';   // __builtin_infl, __builtin_huge_vall (not ..._val)
            cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            if (ld) { f80_const(f80_inf(false)); return {TID_F80, false, 0, 0}; }
            emit_float_imm(0x7FF0000000000000ULL, false);
            return {TID_F64, false, 0, 0};
        }
        if (k == TK_BUILTIN_NAN) {
            const uint32_t nl = cur.tok_len(); const char e = cur.tok_str()[nl - 1u];
            const uint8_t fp = e == 'l' ? 3 : e == 'f' ? 1 : 2;
            cur.pos++; cur.match(TK_LPAREN);
            gen_nan(fp, false);
            return {bi_ftid(fp), false, 0, 0};
        }
        if (k == TK_BUILTIN_GPUCC_MM) return gen_gpucc_mm(depth);
        if (k == TK_BUILTIN_GPUCC_VEC) return gen_gpucc_vec(depth);   // loop vectoriser

        return {TID_I32, false, 0, 0};
    }

    // An argument expression, converted to an integer type
    __device__ __noinline__ void gen_assign_as(uint32_t tid, int depth) {
        const ExprVal v = gen_assign(depth + 1);
        emit_cast(ty_decay(*env, v.type_id), tid);
    }

    // __builtin_{add,sub,mul}_overflow(a, b, res): the exact result, cut to the type *res has; true if that changed it.
    // how (bi_find): 4 = the operands have the type of the name (8 unsigned, 16 long); 32 = the third argument only gives the type
    __device__ __noinline__ ExprVal gen_overflow(uint8_t k, int depth, uint32_t how = 0u) {
        const uint32_t name_at = how ? 0u : tag_cur_off(cur.ts->d_off[cur.pos]), name_len = how ? 0u : cur.tok_len();
        if (!how) cur.pos++;
        cur.match(TK_LPAREN);
        const uint32_t ot = (how & 16u) ? ((how & 8u) ? TID_U64 : TID_I64) : ((how & 8u) ? TID_U32 : TID_I32);
        uint32_t ta = ty_decay(*env, gen_assign(depth + 1).type_id);
        if (how & 4u) { emit_cast(ta, ot); ta = ot; }
        a.push(RAX);
        cur.match(TK_COMMA);
        uint32_t tb = ty_decay(*env, gen_assign(depth + 1).type_id);
        if (how & 4u) { emit_cast(tb, ot); tb = ot; }
        a.push(RAX);
        cur.match(TK_COMMA);
        const uint32_t dt = ty_decay(*env, gen_assign(depth + 1).type_id);
        cur.match(TK_RPAREN);
        const uint32_t res_tid = (how & 32u) ? dt : (env->types[dt].kind == TY_PTR) ? env->types[dt].base : (uint32_t)TID_U64;
        if (how & 32u) { const int32_t none = alloc_stack(8, 8); a.lea(RAX, RBP, none, 8); }
        const TypeRec& rt = env->types[res_tid];
        const int32_t ps = alloc_stack(8, 8);
        a.mov_mr64(RBP, ps, RAX);
        a.pop(RAX);           // b
        a.pop(RCX);           // a
        if (!ty_is_int(rt) || !ty_is_int(env->types[ta]) || !ty_is_int(env->types[tb])) { tu_no_builtin(*env, name_at, name_len); return {TID_BOOL, false, 0, 0}; }
        const bool mul = k == TK_BUILTIN_MUL_OVF, sub = k == TK_BUILTIN_SUB_OVF, is64 = rt.size == 8u, is_u = rt.is_unsigned != 0;
        // does every value of type t fit in the result's type?
        auto fits = [&](uint32_t t) { const TypeRec& x = env->types[t]; return x.is_unsigned ? (is_u ? x.size <= rt.size : x.size < rt.size) : (!is_u && x.size <= rt.size); };
        if (rt.size >= 4u && rt.kind != TY_BOOL && fits(ta) && fits(tb)) {
            const int32_t bs = alloc_stack(8, 8);
            emit_cast(tb, res_tid);          // (leaves the other registers alone)
            a.mov_mr64(RBP, bs, RAX);
            a.mov_rr64(RAX, RCX);
            emit_cast(ta, res_tid);
            a.mov_rm64(R11, RBP, bs);
            if (mul && is_u) {
                if (is64) { a.mul64(R11); }
                else { a.mov_rr32(RAX, RAX); a.mov_rr32(R11, R11); a.imul_rr64(RAX, R11); a.mov_rr64(RDX, RAX); a.shr_i64(RDX, 32); }
                a.test_rr64(RDX, RDX);
                a.setcc(CC_NE, RCX);
            } else {
                if (mul) { if (is64) a.imul_rr64(RAX, R11); else a.imul_rr32(RAX, R11); }
                else if (sub) { if (is64) a.sub_rr64(RAX, R11); else a.sub_rr32(RAX, R11); }
                else { if (is64) a.add_rr64(RAX, R11); else a.add_rr32(RAX, R11); }
                a.setcc(is_u ? CC_B : CC_O, RCX);
            }
            a.mov_rm64(R10, RBP, ps);
            emit_store(res_tid, R10, 0);
            a.movzx_rr8(RAX, RCX);
            return {TID_BOOL, false, 0, 0};
        }
        // In 128 bits nothing overflows (the product of two unsigned 64-bit numbers can look negative, but then its
        // upper half is not that of any number of 64 bits, which is what the comparison asks).
        auto upper = [&](uint8_t d, uint8_t r, uint32_t t) { if (env->types[t].is_unsigned || env->types[t].kind == TY_BOOL) a.mov_ri64(d, 0); else { a.mov_rr64(d, r); a.sar_i64(d, 63); } };
        const int32_t as = alloc_stack(16, 8), bs = alloc_stack(16, 8), rs = alloc_stack(16, 8);
        a.mov_mr64(RBP, bs, RAX); upper(R11, RAX, tb); a.mov_mr64(RBP, bs + 8, R11);
        a.mov_mr64(RBP, as, RCX); upper(R11, RCX, ta); a.mov_mr64(RBP, as + 8, R11);
        a.mov_rm64(RAX, RBP, as);
        a.mov_rm64(RCX, RBP, bs);
        if (mul) {
            a.mul64(RCX);                                            // RDX:RAX
            a.mov_rm64(R11, RBP, as + 8); a.mov_rm64(RCX, RBP, bs); a.imul_rr64(R11, RCX); a.add_rr64(RDX, R11);
            a.mov_rm64(R11, RBP, bs + 8); a.mov_rm64(RCX, RBP, as); a.imul_rr64(R11, RCX); a.add_rr64(RDX, R11);
        } else {
            a.mov_rm64(RDX, RBP, as + 8);
            a.mov_rm64(R10, RBP, bs + 8);
            if (sub) {
                a.cmp_rr64(RAX, RCX); a.setcc(CC_B, R11); a.movzx_rr8(R11, R11);   // the borrow
                a.sub_rr64(RAX, RCX); a.sub_rr64(RDX, R10); a.sub_rr64(RDX, R11);
            } else {
                a.add_rr64(RAX, RCX);
                a.cmp_rr64(RAX, RCX); a.setcc(CC_B, R11); a.movzx_rr8(R11, R11);   // the carry
                a.add_rr64(RDX, R10); a.add_rr64(RDX, R11);
            }
        }
        a.mov_mr64(RBP, rs, RAX);
        a.mov_mr64(RBP, rs + 8, RDX);
        emit_cast(TID_U64, res_tid);                                 // what *res can hold of it, and that in 128 bits again
        a.mov_rm64(R10, RBP, ps);
        emit_store(res_tid, R10, 0);
        a.mov_rm64(RAX, RBP, rs);
        emit_cast(TID_U64, res_tid);
        upper(RDX, RAX, res_tid);
        a.mov_rm64(RCX, RBP, rs);     a.xor_rr64(RAX, RCX);
        a.mov_rm64(RCX, RBP, rs + 8); a.xor_rr64(RDX, RCX);
        a.or_rr64(RAX, RDX);
        a.test_rr64(RAX, RAX);
        a.setcc(CC_NE, RAX);
        a.movzx_rr8(RAX, RAX);
        return {TID_BOOL, false, 0, 0};
    }

    // Quick no to vec_addr_named: one pass over the function collects the names behind a `&`, and every question after it is answered from
    // that. (With a pass per question the time grew with the square of the length: a function with 800 loops took minutes.)
    __device__ __noinline__ bool vec_may_be_named(uint64_t h) {
        if (cur.ts != fn_ts || cur.pos < fn_tok_start || cur.pos >= fn_tok_end) return true;      // (in the body of an inlined function)
        if (!amp_ready) {
            uint64_t m[2] = {0ull, 0ull};
            for (uint32_t p = fn_tok_start; p < fn_tok_end; p++) {
                const uint8_t k = __ldg(cur.kinds + p);
                if (k == TK_ASM) { m[0] = m[1] = ~0ull; break; }
                if (k != TK_AMP) continue;
                uint32_t q = p + 1u;
                while (q < fn_tok_end && __ldg(cur.kinds + q) == TK_LPAREN) q++;
                if (q < fn_tok_end && __ldg(cur.kinds + q) == TK_IDENT) { const uint32_t b = (uint32_t)(__ldg(cur.vals + q) >> 20) & 127u; m[b >> 6] |= 1ull << (b & 63u); }
            }
            amp_names[0] = m[0]; amp_names[1] = m[1]; amp_ready = true;
        }
        const uint32_t b = (uint32_t)(h >> 20) & 127u;
        return (amp_names[b >> 6] >> (b & 63u)) & 1ull;
    }
    // ---- loop vectoriser ----
    // Does the function being compiled take the address of the variable named (hash h, length nl) anywhere
    // in its body? A scan of the body's tokens for a unary `&` in front of the name; every doubt counts
    // as yes (`(T)&x` and `(a) & x` look alike: yes), and so does any `asm` in the body.
    __device__ __noinline__ bool vec_addr_named(uint64_t h, uint32_t nl) const {
        const uint8_t* K = cur.kinds;
        // the body's opening brace: the nearest unmatched `{` behind `name(...)`; if none is found,
        // everything from the start of the file is scanned (more than the body: still safe)
        uint32_t b = cur.pos; int dp = 0;
        while (b > 0u) {
            const uint8_t k = __ldg(K + b - 1u);
            if (k == TK_RBRACE) dp++;
            else if (k == TK_LBRACE) {
                if (dp > 0) dp--;
                else if (b >= 2u && __ldg(K + b - 2u) == TK_RPAREN) {
                    uint32_t m = b - 2u; int pd = 0;
                    while (m > 0u) {
                        const uint8_t mk = __ldg(K + m);
                        if (mk == TK_RPAREN) pd++;
                        else if (mk == TK_LPAREN) { if (--pd == 0) break; }
                        m--;
                    }
                    if (m > 0u && __ldg(K + m - 1u) == TK_IDENT) break;
                } else if (b >= 2u && __ldg(K + b - 2u) == TK_SEMI) {
                    // an old-style definition, `name(a, b) int a; float* b; {`: behind this brace and in
                    // front of any other there is `name ( identifiers )` followed by the start of a
                    // declaration (inside a function a call is followed by an operator or `;`)
                    bool kr = false;
                    uint32_t m = b - 2u;
                    for (uint32_t steps = 0; m > 2u && steps < 4096u && !kr; steps++, m--) {
                        const uint8_t mk = __ldg(K + m);
                        if (mk == TK_LBRACE || mk == TK_RBRACE) break;
                        if (mk != TK_RPAREN) continue;
                        const uint8_t nk = __ldg(K + m + 1u);
                        if (!(nk == TK_IDENT || (nk > TK_CHAR && nk < TK_ATTRIBUTE))) continue;
                        uint32_t l = m, cnt = 0; bool ids = true;
                        while (l > 0u) {
                            l--;
                            const uint8_t lk = __ldg(K + l);
                            if (lk == TK_LPAREN) break;
                            if (lk == ((cnt & 1u) ? TK_COMMA : TK_IDENT)) cnt++; else { ids = false; break; }
                        }
                        if (ids && (cnt & 1u) && l > 0u && __ldg(K + l) == TK_LPAREN && __ldg(K + l - 1u) == TK_IDENT) kr = true;
                    }
                    if (kr) break;
                }
            }
            b--;
        }
        // ... to the brace that closes the body. (Not to cur.end: while an argument of an inlined
        // call is compiled the cursor ends at the argument, and a loop can stand in a statement
        // expression there.)
        uint32_t fe = cur.ts ? cur.ts->total_tokens : cur.end;
        if (fe < cur.end) fe = cur.end;
        int bd = 1;
        for (uint32_t i = b; i < fe; i++) {
            const uint8_t k = __ldg(K + i);
            if (k == TK_EOF) break;
            if (k == TK_LBRACE) { bd++; continue; }
            if (k == TK_RBRACE) { if (b > 0u && --bd == 0) break; continue; }
            if (k == TK_ASM) return true;
            if (k != TK_AMP || i == 0u) continue;
            const uint8_t pk = __ldg(K + i - 1u);
            if (pk == TK_IDENT || pk == TK_INT || pk == TK_FLOAT || pk == TK_CHAR || pk == TK_STR || pk == TK_RBRACK) continue;   // binary &
            if (pk == TK_RPAREN) {
                // `(...) & x`: binary unless the parentheses can be a cast
                uint32_t m = i - 1u; int pd = 0;
                while (m > 0u) {
                    const uint8_t mk = __ldg(K + m);
                    if (mk == TK_RPAREN) pd++;
                    else if (mk == TK_LPAREN) { if (--pd == 0) break; }
                    m--;
                }
                bool expr = false;
                if (m > 0u) { const uint8_t bk = __ldg(K + m - 1u); if (bk == TK_IDENT || bk == TK_RPAREN || bk == TK_RBRACK || bk == TK_SIZEOF) expr = true; }   // a call
                uint32_t ids = 0;
                for (uint32_t j = m + 1u; j + 1u < i && !expr; j++) {
                    const uint8_t jk = __ldg(K + j);
                    if (jk == TK_IDENT) { if (++ids > 1u || __ldg(K + j - 1u) == TK_STAR) expr = true; }
                    else if (jk == TK_FLOAT || jk == TK_CHAR || jk == TK_STR) expr = true;
                    else if (jk == TK_INT || jk == TK_STAR || jk == TK_LPAREN || jk == TK_RPAREN || jk == TK_LBRACK || jk == TK_RBRACK) {}
                    else if (jk > TK_CHAR && jk < TK_LPAREN) {}          // keywords: part of a type name
                    else expr = true;                                    // any other operator
                }
                if (expr) continue;
            }
            uint32_t j = i + 1u; int par = 0;
            while (j < fe && __ldg(K + j) == TK_LPAREN) { j++; par++; }
            if (j >= fe || __ldg(K + j) != TK_IDENT || __ldg(cur.vals + j) != h || __ldg(cur.lens + j) != nl) continue;
            uint32_t e = j + 1u;
            while (par > 0 && e < fe && __ldg(K + e) == TK_RPAREN) { e++; par--; }
            const uint8_t ek = e < fe ? __ldg(K + e) : (uint8_t)TK_EOF;
            if (ek != TK_LBRACK && ek != TK_ARROW) return true;   // (`&p[..]`, `&p->..` use p's value only)
        }
        return false;
    }

    // `__builtin_gpucc_vec(insn, L, d, s1, s2, imm [, expr])`: one vector instruction of the table in
    // src/gpu_vec_ops.hpp. The first six arguments are integer literals. With `expr` (a pointer) the
    // instruction's memory operand is [expr]. Written by the host-side loop rewriter
    // (src/gpu_vec_rewrite.hpp), not meant for source code. Two pseudo instructions:
    //   VI_BCAST: d = the scalar `expr`, converted to element kind imm, in every lane
    //   VI_OUT:   the value of the builtin is lane 0 of register s1, as a scalar of element kind imm
    __device__ __noinline__ ExprVal gen_gpucc_vec(int depth) {
        cur.pos++; cur.match(TK_LPAREN);
        uint32_t insn = 0, l = 0, d = 0, s1 = 0, s2 = 0, imm = 0;
        bool bad = false;
        for (int i = 0; i < 6; i++) {
            uint32_t x = 0;
            if (cur.kind() == TK_INT) { x = (uint32_t)cur.tok_val(); cur.pos++; } else bad = true;
            if (i == 0) insn = x; else if (i == 1) l = x; else if (i == 2) d = x; else if (i == 3) s1 = x; else if (i == 4) s2 = x; else imm = x;
            if (i < 5 && !cur.match(TK_COMMA)) bad = true;
        }
        const bool has_expr = !bad && cur.match(TK_COMMA);
        if (!bad && insn == VI_ISREG) {
            // The loop rewriter decided from the text that these names are automatic scalars whose
            // address is never taken. Checked again here, with the compiler's own scopes and tokens;
            // the guard it is part of is then a constant, and a wrong guess costs the vector loop only.
            uint64_t okv = has_expr ? 1u : 0u;
            while (okv) {
                if (cur.kind() != TK_IDENT) { okv = 0; break; }
                const uint64_t h = cur.tok_val();
                const uint32_t nl = cur.tok_len();
                const int32_t li = find_local(h, cur.tok_str(), nl);
                if (li < 0) { okv = 0; break; }
                const LocalVar& lv = sc->locals[li];
                const TypeRec& lt = env->types[lv.type_id];
                // (known_kind 5 is no evidence either way: the generator sets it for `&p[i]` too. 3, 4: asm register, cleanup)
                if (lv.kind != 0 || lv.known_kind == 3 || lv.known_kind == 4 || ty_is_agg(lt) || lt.kind == TY_ARRAY || lt.kind == TY_VA_LIST ||
                    lt.kind == TY_FUNC || lt.kind == TY_VOID || (vec_may_be_named(h) && vec_addr_named(h, nl))) { okv = 0; break; }
                cur.pos++;
                if (!cur.match(TK_COMMA)) { if (cur.kind() != TK_RPAREN) okv = 0; break; }
            }
            int pd = 0;
            while (cur.pos < cur.end) {
                uint8_t tk = cur.kind();
                if (tk == TK_LPAREN) pd++;
                else if (tk == TK_RPAREN) { if (pd == 0) break; pd--; }
                cur.pos++;
            }
            cur.match(TK_RPAREN);
            a.mov_ri64(RAX, okv);
            return {TID_I32, false, 0, 0};
        }
        if (bad || d > 15u || s1 > 15u || s2 > 15u || l > 1u || imm > 255u ||
            (insn != VI_BCAST && insn != VI_OUT && insn != VI_COPY && vec_insn_info(insn) == 0u)) {
            int pd = 0;   // malformed: skip to the closing parenthesis and trap if ever executed
            while (cur.pos < cur.end) {
                uint8_t tk = cur.kind();
                if (tk == TK_LPAREN) pd++;
                else if (tk == TK_RPAREN) { if (pd == 0) break; pd--; }
                cur.pos++;
            }
            cur.match(TK_RPAREN);
            a.ud2();
            return {TID_VOID, false, 0, 0};
        }
        if (insn == VI_BCAST) {
            if (!has_expr) { cur.match(TK_RPAREN); a.ud2(); return {TID_VOID, false, 0, 0}; }
            ExprVal e = gen_assign(depth + 1);
            cur.match(TK_RPAREN);
            if (imm == VK_F32 || imm == VK_F64) {
                emit_cast(e.type_id, imm == VK_F32 ? TID_F32 : TID_F64);   // the scalar is in XMM0
                if (imm == VK_F32) a.vec_insn(VI_VBROADCASTSS, l, (uint8_t)d, 0, XMM0, 0, false, 0, 0);
                else if (l)        a.vec_insn(VI_VBROADCASTSD, 1, (uint8_t)d, 0, XMM0, 0, false, 0, 0);
                else               a.vec_insn(VI_VMOVDDUP, 0, (uint8_t)d, 0, XMM0, 0, false, 0, 0);
            } else {
                const bool q = (imm == VK_I64 || imm == VK_U64);
                emit_cast(e.type_id, q ? TID_I64 : TID_I32);               // the scalar is in RAX
                a.vec_insn(q ? VI_VMOVQ_GX : VI_VMOVD_GX, 0, (uint8_t)d, 0, RAX, 0, false, 0, 0);
                const uint32_t bi = q ? VI_VPBROADCASTQ : (imm == VK_I32 || imm == VK_U32) ? VI_VPBROADCASTD :
                                    (imm == VK_I16 || imm == VK_U16) ? VI_VPBROADCASTW : VI_VPBROADCASTB;
                a.vec_insn(bi, l, (uint8_t)d, 0, (uint8_t)d, 0, false, 0, 0);
            }
            return {TID_VOID, false, 0, 0};
        }
        if (insn == VI_COPY) {
            // a constant-size memcpy / memmove of 16..64 bytes: XMM0..3 hold the data in between
            if (!has_expr || (imm != 16u && imm != 32u && imm != 48u && imm != 64u)) {
                int pd = 0;
                while (cur.pos < cur.end) {
                    uint8_t tk = cur.kind();
                    if (tk == TK_LPAREN) pd++;
                    else if (tk == TK_RPAREN) { if (pd == 0) break; pd--; }
                    cur.pos++;
                }
                cur.match(TK_RPAREN);
                a.ud2();
                return {TID_VOID, false, 0, 0};
            }
            gen_assign(depth + 1);                  // RAX = dst
            a.push(RAX);
            cur.match(TK_COMMA);
            gen_assign(depth + 1);                  // RAX = src
            cur.match(TK_RPAREN);
            a.pop(RCX);
            const uint32_t nx = imm / 16u;
            for (uint32_t x = 0; x < nx; x++) a.vec_insn(VI_VMOVDQU_LD, 0, (uint8_t)x, 0, 0, 0, true, RAX, (int32_t)(x * 16u));
            for (uint32_t x = 0; x < nx; x++) a.vec_insn(VI_VMOVDQU_ST, 0, 0, (uint8_t)x, 0, 0, true, RCX, (int32_t)(x * 16u));
            a.mov_rr64(RAX, RCX);
            return {TID_VOIDPTR, false, 0, 0};
        }
        if (insn == VI_OUT) {
            if (has_expr) gen_assign(depth + 1);
            cur.match(TK_RPAREN);
            if (imm == VK_F32 || imm == VK_F64) {
                if (s1 != XMM0) a.vec_insn(VI_VMOVAPS, 0, XMM0, 0, (uint8_t)s1, 0, false, 0, 0);
                return {imm == VK_F32 ? TID_F32 : TID_F64, false, 0, 0};
            }
            const bool q = (imm == VK_I64 || imm == VK_U64);
            a.vec_insn(q ? VI_VMOVQ_XG : VI_VMOVD_XG, 0, RAX, (uint8_t)s1, 0, 0, false, 0, 0);
            const uint32_t rt = (imm == VK_I8) ? TID_I8 : (imm == VK_U8) ? TID_U8 : (imm == VK_I16) ? TID_I16 :
                                (imm == VK_U16) ? TID_U16 : (imm == VK_I32) ? TID_I32 : (imm == VK_U32) ? TID_U32 :
                                (imm == VK_I64) ? TID_I64 : TID_U64;
            if (!q) emit_cast(TID_U64, rt);   // the register holds the zero-extended low 32 bits
            return {rt, false, 0, 0};
        }
        if (has_expr) gen_assign(depth + 1);   // the address, in RAX
        cur.match(TK_RPAREN);
        a.vec_insn(insn, l, (uint8_t)d, (uint8_t)s1, (uint8_t)s2, (uint8_t)imm, has_expr, RAX, 0);
        return {insn == VI_VPMOVMSKB && d == RAX ? TID_U32 : TID_VOID, false, 0, 0};       // (one bit per byte is a value)
    }

    __device__ __noinline__ ExprVal gen_postfix(int depth) {
        // Arch E Fast-Path: direct stack-local scalar `i++` / `i--` (ZERO IR_LEA, ZERO PUSH/POP -> unblocks RegAlloc!)
        if (cur.kind() == TK_IDENT && (cur.kind(1) == TK_INC || cur.kind(1) == TK_DEC)) {
            int32_t li = find_local(cur.tok_val(), cur.tok_str(), cur.tok_len());
            if (li >= 0 && sc->locals[li].kind == 0) {
                uint32_t ltid = sc->locals[li].type_id;
                const TypeRec& lt = env->types[ltid];
                if (!ty_is_agg(lt) && !ty_is_atomic(lt) && lt.kind != TY_ARRAY && lt.kind != TY_VA_LIST &&
                    lt.kind != TY_FUNC && lt.kind != TY_VOID && !ty_is_float(lt)) {
                    if (sc->locals[li].known_kind == 1) { sc->locals[li].known_kind = 0; const_memo_epoch++; }
                    bool is_inc = (cur.kind(1) == TK_INC);
                    int32_t slot = sc->locals[li].rbp_off;
                    cur.pos += 2;
                    emit_load(ltid, RBP, slot);
                    a.mov_rr64(R11, RAX); // preserve old value in R11 (no stack push/pop!)
                    int64_t step = (lt.kind == TY_PTR) ? (int64_t)(env->types[lt.base].size ? env->types[lt.base].size : 1) : 1;
                    if (!is_inc) step = -step;
                    a.add_ri64(RAX, (int32_t)step);
                    emit_cast(TID_I64, ltid);
                    emit_store(ltid, RBP, slot);
                    a.mov_rr64(RAX, R11); // return old value!
                    ExprVal v = {ltid, false, 0, 0};
                    // Continue postfix loop if followed by `[i]` or `->f` (e.g. `*p++` or `p++[0]`)!
                    uint8_t nk = cur.kind();
                    if (nk != TK_LBRACK && nk != TK_DOT && nk != TK_ARROW && nk != TK_LPAREN) return v;
                    // Fall into postfix loop with v!
                    uint32_t save_pos = cur.pos, save_code = a.pos, save_rel = a.num_relocs;
                    (void)save_pos; (void)save_code; (void)save_rel;
                    while (cur.pos < cur.end) {
                        uint8_t k2 = cur.kind();
                        if (k2 == TK_LBRACK) {
                            cur.pos++;
                            bool was_ptr = (env->types[v.type_id].kind == TY_PTR);
                            uint32_t ptid = ty_decay(*env, v.type_id);
                            uint32_t elem_tid = (env->types[ptid].kind == TY_PTR || ty_is_vec(env->types[ptid])) ? env->types[ptid].base : TID_I8;
                            uint8_t new_as = was_ptr ? env->types[elem_tid].addr_space : (v.addr_space ? v.addr_space : env->types[elem_tid].addr_space);
                            a.push(RAX);
                            ExprVal iv = gen_subscript(depth + 1);
                            cur.match(TK_RBRACK);
                            if (ty_is_float(env->types[iv.type_id])) emit_cast(iv.type_id, TID_I64);
                            uint32_t esz = env->types[elem_tid].size;
                            if (esz > 1) a.imul_rri64(RAX, RAX, (int32_t)esz);
                            a.pop(RCX);
                            a.add_rr64(RAX, RCX);
                            const uint32_t fx_naf = was_ptr ? FXA_TYPED : ty_is_vec(env->types[v.type_id]) ? 0u : v.af;
                            if (env->types[elem_tid].kind != TY_ARRAY && !ty_is_agg(env->types[elem_tid])) emit_load(elem_tid, RAX, 0, new_as, new_as ? 0u : fx_acc(elem_tid, fx_naf));
                            v = {elem_tid, true, 0, 0, new_as, fx_naf};
                        } else if (k2 == TK_ARROW) {
                            cur.pos++;
                            uint32_t dt = ty_decay(*env, v.type_id);
                            if (env->types[dt].kind == TY_PTR) v.type_id = env->types[dt].base;
                            uint8_t new_as = env->types[v.type_id].addr_space;
                            FieldRec f{}; uint32_t ex = 0;
                            if (cur.kind() == TK_IDENT) {
                                find_field_cached(v.type_id, cur.tok_val(), cur.tok_str(), cur.tok_len(), f, ex);
                                cur.pos++;
                            }
                            uint32_t off = f.offset + ex;
                            if (off > 0) a.add_ri64(RAX, (int32_t)off);
                            if (!new_as) new_as = env->types[f.type_id].addr_space;
                            v = {f.type_id, true, f.bit_offset, f.bit_width, new_as, fx_member(v.type_id, f, FXA_TYPED)};
                            if (env->types[f.type_id].kind != TY_ARRAY && !ty_is_agg(env->types[f.type_id])) {
                                emit_load(f.type_id, RAX, 0, new_as, fxl(v));
                                if (f.bit_width > 0) emit_bitfield_extract(f.type_id, f.bit_offset, f.bit_width);
                            }
                        } else break;
                    }
                    return v;
                }
            }
        }

        uint32_t save_pos = cur.pos;
        uint32_t save_code = a.pos;
        uint32_t save_rel = a.num_relocs;

        ExprVal v = gen_primary(depth + 1);
        // core1: may an out-of-range subscript of the array member reached so far land in other storage of
        // the same variable by the usual leniency for arrays at the end of an object (a union on the
        // way, then only last members)? See the subscript case below.
        bool c1_flex = false;

        while (cur.pos < cur.end) {
            uint8_t k = cur.kind();
            if (k == TK_LBRACK) {
                cur.pos++;
                bool was_ptr = (env->types[v.type_id].kind == TY_PTR);
                uint32_t ptid = ty_decay(*env, v.type_id);
                uint32_t elem_tid = (env->types[ptid].kind == TY_PTR || ty_is_vec(env->types[ptid])) ? env->types[ptid].base : TID_I8;
                uint8_t new_as = was_ptr ? env->types[elem_tid].addr_space : (v.addr_space ? v.addr_space : env->types[elem_tid].addr_space);
                uint32_t fx_naf = was_ptr ? FXA_TYPED : ty_is_vec(env->types[v.type_id]) ? 0u : v.af;   // F: `p[i]` starts a path, `a[i]` stays on the array's
                {   // core1: `base[constant]` and `base[local ± constants]`
                    uint32_t c1_rb = 0, c1_tid = 0; int32_t c1_slot = 0; int64_t c1_c = 0;
                    const uint8_t c1_bk = env->types[v.type_id].kind;
                    const bool c1_ld = (env->types[elem_tid].kind != TY_ARRAY && !ty_is_agg(env->types[elem_tid]));
                    if ((c1_bk == TY_PTR || c1_bk == TY_ARRAY) && env->types[elem_tid].size != 0u) {
                        const int c1_k = c1_idx_split(c1_rb, c1_slot, c1_tid, c1_c);
                        if (c1_k == 2) {
                            if (c1_c != 0) a.add_ri64(RAX, (int32_t)(c1_c * (int64_t)env->types[elem_tid].size));
                        } else if (c1_ld && !c1_flex && c1_bk == TY_ARRAY && env->types[v.type_id].is_complete && env->types[v.type_id].size != 0u) {
                            // A variable index into a local array whose element is read or written right
                            // here: the access stays inside this array, so the address taken for it is that
                            // of the array alone, not of the variable the array is a member of. (Not for an
                            // array that ends a union member: c1_flex.)
                            int32_t c1_d = 0; uint32_t c1_cov = 0;
                            if (a.c1_frame_addr(save_code, c1_d, c1_cov) && c1_cov != 0u) {
                                a.pos = save_code;
                                a.lea(RAX, RBP, c1_d, env->types[v.type_id].size);
                            }
                        }
                        if (c1_k == 1) c1_gen_index(v.type_id, elem_tid, c1_slot, c1_tid, c1_c);
                        if (c1_k != 0) {
                            cur.pos = c1_rb + 1u;
                            int32_t c1_d = 0; uint32_t c1_cov = 0;
                            if (c1_ld && c1_k == 2 && !new_as && a.c1_frame_addr(save_code, c1_d, c1_cov)) {
                                a.pos = save_code;                      // a constant frame address: load in place
                                emit_load(elem_tid, RBP, c1_d);
                            } else if (c1_ld) emit_load(elem_tid, RAX, 0, new_as, new_as ? 0u : fx_acc(elem_tid, fx_naf));
                            v = {elem_tid, true, 0, 0, new_as, fx_naf};
                            continue;
                        }
                    }
                }
                a.push(RAX);
                ExprVal iv = gen_subscript(depth + 1);
                cur.match(TK_RBRACK);
                if (ty_is_float(env->types[iv.type_id]) || ty_is_i128(env->types[iv.type_id])) { emit_cast(iv.type_id, TID_I64); iv.type_id = TID_I64; }
                // Handle reversed `idx[ptr]` too!
                if (env->types[v.type_id].kind != TY_PTR && env->types[v.type_id].kind != TY_ARRAY &&
                    (env->types[iv.type_id].kind == TY_PTR || env->types[iv.type_id].kind == TY_ARRAY)) {
                    uint32_t dt = ty_decay(*env, iv.type_id);
                    elem_tid = env->types[dt].base;
                    new_as = env->types[elem_tid].addr_space;
                    fx_naf = (env->types[iv.type_id].kind == TY_PTR) ? FXA_TYPED : 0u;
                    uint32_t esz = env->types[elem_tid].size;
                    a.pop(RCX);
                    if (esz > 1) a.imul_rri64(RCX, RCX, (int32_t)esz);
                    a.add_rr64(RAX, RCX);
                } else {
                    uint32_t esz = env->types[elem_tid].size;
                    if (esz > 1) a.imul_rri64(RAX, RAX, (int32_t)esz);
                    a.pop(RCX);
                    a.add_rr64(RAX, RCX);
                }
                if (env->types[elem_tid].kind != TY_ARRAY && !ty_is_agg(env->types[elem_tid])) {
                    emit_load(elem_tid, RAX, 0, new_as, new_as ? 0u : fx_acc(elem_tid, fx_naf));
                }
                v = {elem_tid, true, 0, 0, new_as, fx_naf};
            } else if (k == TK_DOT || k == TK_ARROW) {
                bool is_arrow = (k == TK_ARROW);
                cur.pos++;
                uint8_t new_as = v.addr_space;
                const uint32_t fx_base = is_arrow ? FXA_TYPED : v.af;   // F: `->` starts a path
                if (is_arrow) {
                    uint32_t dt = ty_decay(*env, v.type_id);
                    if (env->types[dt].kind == TY_PTR) v.type_id = env->types[dt].base;
                    new_as = env->types[v.type_id].addr_space;
                }
                FieldRec f{}; uint32_t ex = 0;
                if (cur.kind() == TK_IDENT) {
                    find_field_cached(v.type_id, cur.tok_val(), cur.tok_str(), cur.tok_len(), f, ex);
                    cur.pos++;
                }
                uint32_t off = f.offset + ex;
                {   // core1: see c1_flex
                    const TypeRec& c1_st = env->types[v.type_id];
                    if (is_arrow || c1_st.kind != TY_STRUCT || f.type_id >= env->max_types) c1_flex = true;
                    else {
                        const uint32_t c1_al = c1_st.align ? c1_st.align : 1u;
                        const uint64_t c1_end = (((uint64_t)off + env->types[f.type_id].size + c1_al - 1u) / c1_al) * c1_al;
                        if (c1_end < c1_st.size) c1_flex = false;   // something of the struct lies behind this member
                    }
                }
                if (off > 0) a.add_ri64(RAX, (int32_t)off);
                if (!new_as) new_as = env->types[f.type_id].addr_space;
                const uint32_t fx_maf = fx_member(v.type_id, f, fx_base);
                v = {f.type_id, true, f.bit_offset, f.bit_width, new_as, fx_maf};
                if (env->types[f.type_id].kind != TY_ARRAY && !ty_is_agg(env->types[f.type_id])) {
                    int32_t c1_d = 0; uint32_t c1_cov = 0;
                    if (!new_as && a.c1_frame_addr(save_code, c1_d, c1_cov)) {   // core1: a field of a local, loaded in place
                        a.pos = save_code;
                        emit_load(f.type_id, RBP, c1_d);
                    } else
                    emit_load(f.type_id, RAX, 0, new_as, fxl(v));
                    if (f.bit_width > 0) emit_bitfield_extract(f.type_id, f.bit_offset, f.bit_width);
                }
            } else if (k == TK_LPAREN) {
                // Indirect call (function pointer or computed callee in RAX)
                uint32_t ftid = v.type_id;
                if (env->types[ftid].kind == TY_PTR) ftid = env->types[ftid].base;
                a.push(RAX);
                v = gen_call(ftid, -1, depth + 1);
            } else if (k == TK_INC || k == TK_DEC) {
                bool is_inc = (k == TK_INC);
                ExprVal lv = v;
                const TypeRec& vt_inc = env->types[v.type_id];
                bool popped_addr = (v.is_lval && v.bit_width == 0 &&
                                    !ty_is_agg(vt_inc) && vt_inc.kind != TY_ARRAY &&
                                    vt_inc.kind != TY_VA_LIST && vt_inc.kind != TY_FUNC &&
                                    pop_rax_load(save_code));
                {   // core1: `x.f++` / `a[2]--` at a constant frame address, in place (as for a plain local above).
                    // (Not `(x)++`: that goes through gen_addr below, which forgets a known value of x.)
                    int32_t c1_d = 0;
                    const uint8_t c1_pk = (cur.pos > save_pos) ? __ldg(cur.kinds + cur.pos - 1u) : (uint8_t)TK_EOF;
                    const bool c1_shape = c1_pk == TK_RBRACK ||
                                          (c1_pk == TK_IDENT && cur.pos >= save_pos + 3u && __ldg(cur.kinds + cur.pos - 2u) == TK_DOT);
                    if (c1_shape && !popped_addr && v.is_lval && v.bit_width == 0 && v.addr_space == 0 && a.num_relocs == save_rel &&
                        ((vt_inc.kind >= TY_BOOL && vt_inc.kind <= TY_U64) || vt_inc.kind == TY_PTR || vt_inc.kind == TY_ENUM) &&
                        a.c1_frame_load(save_code, c1_d)) {
                        cur.pos++;
                        a.mov_rr64(R11, RAX);
                        int64_t c1_step = (vt_inc.kind == TY_PTR) ? (int64_t)(env->types[vt_inc.base].size ? env->types[vt_inc.base].size : 1) : 1;
                        if (!is_inc) c1_step = -c1_step;
                        a.add_ri64(RAX, (int32_t)c1_step);
                        emit_store(v.type_id, RBP, c1_d);
                        a.mov_rr64(RAX, R11);
                        v = {v.type_id, false, 0, 0};
                        break;
                    }
                }
                if (!popped_addr) {
                    // Fallback: re-evaluate lvalue address cleanly by rewinding to save_pos!
                    cur.pos = save_pos;
                    a.pos = save_code;
                    a.num_relocs = save_rel;
                    lv = gen_addr(depth + 1);
                }
                cur.pos++; // consume ++/--
                if (ty_is_atomic(env->types[lv.type_id])) { if (lv.bit_width) atom_refuse(); v = atom_step(lv.type_id, is_inc, true); break; }
                if (ty_is_vec(env->types[lv.type_id])) mm_refuse();
                if (env->types[lv.type_id].kind == TY_F80) { f80_step(is_inc, true); v = {lv.type_id, false, 0, 0}; break; }
                if (is_i128(lv.type_id)) { i128_step(is_inc, true); v = {lv.type_id, false, 0, 0}; break; }
                a.push(RAX); // save lvalue address
                if (ty_is_float(env->types[lv.type_id])) {
                    emit_load(lv.type_id, RAX, 0, 0, fxl(lv));
                    a.movsd_rr(XMM2, XMM0); // old value
                    emit_float_imm(0x3FF0000000000000ULL, ty_is_f32r(env->types[lv.type_id])); // 1.0 in XMM0
                    if (ty_is_f32r(env->types[lv.type_id])) {
                        a.movss_rr(XMM1, XMM0); a.movss_rr(XMM0, XMM2);
                        if (is_inc) a.addss(XMM0, XMM1); else a.subss(XMM0, XMM1);
                    } else {
                        a.movsd_rr(XMM1, XMM0); a.movsd_rr(XMM0, XMM2);
                        if (is_inc) a.addsd(XMM0, XMM1); else a.subsd(XMM0, XMM1);
                    }
                    a.pop(RCX);
                    emit_store(lv.type_id, RCX, 0, 0, fxl(lv));
                    a.movsd_rr(XMM0, XMM2); // return OLD value!
                } else {
                    emit_load(lv.type_id, RAX, 0, lv.addr_space, fxl(lv));
                    if (lv.bit_width > 0) emit_bitfield_extract(lv.type_id, lv.bit_off, lv.bit_width);
                    a.mov_rr64(R11, RAX); // save OLD value
                    int64_t step = (env->types[lv.type_id].kind == TY_PTR) ? (int64_t)(env->types[env->types[lv.type_id].base].size ? env->types[env->types[lv.type_id].base].size : 1) : 1;
                    if (!is_inc) step = -step;
                    a.add_ri64(RAX, (int32_t)step);
                    a.pop(RCX); // lvalue addr
                    a.push(R11);
                    if (lv.bit_width > 0) emit_bitfield_store(lv.type_id, RCX, lv.bit_off, lv.bit_width, lv.addr_space);
                    else emit_store(lv.type_id, RCX, 0, lv.addr_space, fxl(lv));
                    a.pop(RAX); // return OLD value!
                }
                v = bf_value(lv);
                break;
            } else {
                break;
            }
        }
        return v;
    }

    __device__ __noinline__ ExprVal gen_unary(int depth) {
        if (depth > 128) { table_full(); return {TID_I32, false, 0, 0}; }
        uint8_t k = cur.kind();
        if (k == TK_EXTENSION) { cur.pos++; return gen_unary(depth + 1); }
        if (k == TK_LAND && cur.kind(1) == TK_IDENT) {   // `&&label` (GNU C): see gen_computed_goto
            const uint32_t li = dscr_label_index(cur, cur.tok_val(1), cur.tok_len(1));
            if (!li) tu_diag(*env, TUD_COMPUTED_GOTO);
            cur.pos += 2;
            a.mov_ri64(RAX, (uint64_t)li);
            return {TID_VOIDPTR, false, 0, 0};
        }

        // Cast `(Type)unary` vs compound literal `(Type){...}` vs grouped expr `(expr)`
        if (k == TK_LPAREN) {
            uint8_t k1 = cur.kind(1);
            bool maybe_type = false;
            if (k1 == TK_IDENT) {
                // Fast local check: if `k1` is a local variable/enum (not typedef), it's NEVER a cast -> skip global tu_find_sym!
                int32_t li = find_local(cur.tok_val(1), cur.tok_str(1), cur.tok_len(1));
                maybe_type = (li < 0 || sc->locals[li].kind == 2);
            } else if (k1 != TK_LPAREN && k1 != TK_LBRACE && k1 != TK_INT && k1 != TK_CHAR && k1 != TK_FLOAT &&
                       k1 != TK_STR && k1 != TK_MINUS && k1 != TK_PLUS && k1 != TK_TILDE && k1 != TK_BANG &&
                       k1 != TK_STAR && k1 != TK_AMP && k1 != TK_INC && k1 != TK_DEC && k1 != TK_SIZEOF) {
                maybe_type = true;
            }
            if (maybe_type) {
                TokCursor probe{cur.ts, cur.pos + 1, cur.end};
                LocalTypedefTable lt_u = get_ltabs();
                if (is_type_start(probe, *env, &lt_u)) {
                    uint32_t save = cur.pos;
                    cur.pos++;
                    uint32_t tid = parse_type_name(cur, *env, 0, &lt_u);
                    if (cur.kind() == TK_RPAREN) {
                        cur.pos++;
                        if (cur.kind() == TK_LBRACE) {
                            // Compound literal -> handle in gen_postfix!
                            cur.pos = save;
                            return gen_postfix(depth + 1);
                        }
                        ExprVal v = gen_unary(depth + 1);
                        uint32_t from = ty_decay(*env, v.type_id);
                        emit_cast(from, tid);
                        if (tid == TID_F16) f16_round(from);
                        return {tid, false, 0, 0};
                    }
                    cur.pos = save;
                }
            }
        }

        if (k == TK_SIZEOF || k == TK_ALIGNOF) {
            bool is_al = (k == TK_ALIGNOF);
            cur.pos++;
            uint32_t tid = TID_I32;
            // `sizeof(struct { int:(-!!(e)); })` (Linux BUILD_BUG_ON_ZERO): a lone unnamed bit-field whose width
            // can only be 0 in a valid program, so the size is 0. `e` may mention locals and members, which
            // the declaration parser cannot evaluate (it produced a nonsense size).
            if (!is_al && cur.kind() == TK_LPAREN && cur.kind(1) == TK_STRUCT && cur.kind(2) == TK_LBRACE &&
                cur.kind(3) == TK_INT_KW && cur.kind(4) == TK_COLON && cur.kind(5) == TK_LPAREN && cur.kind(6) == TK_MINUS) {
                TokCursor pb = cur;
                pb.pos += 5;
                pb.skip_balanced(TK_LPAREN, TK_RPAREN);
                if (pb.kind() == TK_SEMI && pb.kind(1) == TK_RBRACE && pb.kind(2) == TK_RPAREN) {
                    cur.pos = pb.pos + 3;
                    a.mov_ri64(RAX, 0);
                    return {TID_U64, false, 0, 0};
                }
            }
            // `sizeof(*(<integer literal> ? a : b))` (Linux __is_constexpr): the type is that of the whole
            // conditional (null-pointer-constant rule), not of the arm a constant condition selects, which is
            // what the dry run below would see.
            if (!is_al && cur.kind() == TK_LPAREN && cur.kind(1) == TK_STAR && cur.kind(2) == TK_LPAREN &&
                cur.kind(3) == TK_INT && cur.kind(4) == TK_QUEST) {
                TokCursor pb = cur;
                pb.skip_balanced(TK_LPAREN, TK_RPAREN);
                if (pb.pos > cur.pos + 6) {
                    LocalTypedefTable lt_q = get_ltabs();
                    TokCursor in{cur.ts, cur.pos + 3, pb.pos - 2, cur.dscr};
                    uint32_t qt = resolve_expr_type_id(in, *env, &lt_q, 0);
                    if (qt != UINT32_MAX && qt < env->max_types && env->types[qt].kind == TY_PTR) {
                        uint32_t bt = env->types[qt].base;
                        cur.pos = pb.pos;
                        a.mov_ri64(RAX, env->types[bt].kind == TY_VOID ? 1 : env->types[bt].size);
                        return {TID_U64, false, 0, 0};
                    }
                }
            }
            if (cur.kind() == TK_LPAREN) {
                TokCursor probe{cur.ts, cur.pos + 1, cur.end};
                LocalTypedefTable lt_s = get_ltabs();
                if (is_type_start(probe, *env, &lt_s)) {
                    uint32_t save = cur.pos;
                    cur.pos++;
                    tid = parse_type_name(cur, *env, 0, &lt_s);
                    if (cur.kind() == TK_RPAREN && cur.kind(1) == TK_LBRACE) {      // `sizeof (int[]){ 1, 2, 3 }`, `sizeof (struct s){ 0 }.c`: a compound literal
                        cur.pos = save;
                        ConstEval ce{cur, *env, 0}; ce.ltabs = &lt_s;
                        const int64_t sz = ce.sizeof_expr(is_al);
                        if (!ce.failed) { a.mov_ri64(RAX, (uint64_t)sz); return {TID_U64, false, 0, 0}; }
                        cur.pos = save + 1u;
                        tid = parse_type_name(cur, *env, 0, &lt_s);
                    }
                    if (cur.kind() == TK_RPAREN) {
                        cur.pos++;
                        a.mov_ri64(RAX, is_al ? env->types[tid].align : env->types[tid].size);
                        return {TID_U64, false, 0, 0};
                    }
                    cur.pos = save;
                }
            }
            // sizeof of a variable-length array `T a[n]` (`sizeof a`, `sizeof(a)`): its byte size is kept
            // in the slot after the array's pointer slot.
            if (!is_al) {
                uint32_t np = 0;
                while (cur.kind(np) == TK_LPAREN) np++;
                if (cur.kind(np) == TK_IDENT) {
                    bool closed = true;
                    for (uint32_t q = 0; q < np; q++) if (cur.kind(np + 1 + q) != TK_RPAREN) closed = false;
                    uint8_t ak = cur.kind(np + 1 + np);
                    if (closed && ak != TK_LBRACK && ak != TK_DOT && ak != TK_ARROW && ak != TK_LPAREN && ak != TK_INC && ak != TK_DEC) {
                        int32_t li = find_local(cur.tok_val(np), cur.tok_str(np), cur.tok_len(np));
                        if (li >= 0 && sc->locals[li].kind == 4) {
                            cur.pos += 2 * np + 1;
                            a.mov_rm64(RAX, RBP, sc->locals[li].rbp_off + 8);
                            return {TID_U64, false, 0, 0};
                        }
                    }
                }
            }
            // `sizeof(0, w)`: what comes out of a comma operator is a value, so an array counts as a pointer
            if (!is_al && cur.kind() == TK_LPAREN && cur.ts->d_match) {
                const uint32_t m = __ldg(cur.ts->d_match + cur.pos); bool comma = false;
                uint32_t im = m, iq = cur.pos + 1u;                       // (behind any more parentheses around all of it)
                while (im != UINT32_MAX && __ldg(cur.kinds + iq) == TK_LPAREN && __ldg(cur.ts->d_match + iq) == im - 1u) { iq++; im--; }
                for (uint32_t q = iq; im != UINT32_MAX && q < im && !comma; q++) {
                    const uint8_t qk = __ldg(cur.kinds + q);
                    if (qk == TK_LPAREN || qk == TK_LBRACK || qk == TK_LBRACE) { const uint32_t o = __ldg(cur.ts->d_match + q); if (o == UINT32_MAX || o >= im) break; q = o; }
                    else comma = qk == TK_COMMA;
                }
                if (comma && cur.kinds[m + 1u] != TK_DOT && cur.kinds[m + 1u] != TK_ARROW && cur.kinds[m + 1u] != TK_LBRACK) {
                    LocalTypedefTable lt_c = get_ltabs();
                    TokCursor in{cur.ts, cur.pos + 1u, m, cur.dscr};
                    const uint32_t ct = resolve_expr_type_id(in, *env, &lt_c, 0);
                    if (ct < env->max_types) { cur.pos = m + 1u; a.mov_ri64(RAX, env->types[ct].size); return {TID_U64, false, 0, 0}; }
                }
            }
            // sizeof(expr): parse expression for its type WITHOUT emitting code!
            uint32_t save_code = a.pos;
            uint32_t save_rel  = a.num_relocs;
            const uint32_t from = cur.pos;
            ExprVal v = gen_unary(depth + 1);
            a.pos = save_code;
            a.num_relocs = save_rel;
            tid = v.type_id;
            a.mov_ri64(RAX, is_al ? expr_align_here(from, cur.pos, tid) : env->types[tid].size);
            return {TID_U64, false, 0, 0};
        }

        if (k == TK_AMP) {
            cur.pos++;
            {   // `&local`: from here on the local can change through the pointer, so it never again counts as a
                // known constant (known_kind 5), whatever is assigned to it by name later.
                uint32_t q = cur.pos;
                while (q < cur.end && __ldg(cur.kinds + q) == TK_LPAREN) q++;
                if (q < cur.end && __ldg(cur.kinds + q) == TK_IDENT) {
                    int32_t ali = find_local(__ldg(cur.vals + q), cur.src + __ldg(cur.offs + q), __ldg(cur.lens + q));
                    if (ali >= 0 && sc->locals[ali].kind == 0 && sc->locals[ali].known_kind <= 1) {
                        if (sc->locals[ali].known_kind == 1) const_memo_epoch++;
                        sc->locals[ali].known_kind = 5;
                    }
                }
            }
            const bool save_aoc = addr_of_ctx;
            addr_of_ctx = true;                 // `&global`: the link-time address (emit_sym_addr)
            ExprVal lv = gen_addr(depth + 1);
            addr_of_ctx = save_aoc;
            uint32_t ptid = lv.addr_space ? tu_make_ptr(*env, tu_make_addr_space(*env, lv.type_id, lv.addr_space))
                                          : tu_make_ptr(*env, lv.type_id);
            return {ptid, false, 0, 0};
        }
        if (k == TK_STAR) {
            cur.pos++;
            ExprVal v = gen_unary(depth + 1);
            uint32_t pt = ty_decay(*env, v.type_id);
            uint32_t elem = (env->types[pt].kind == TY_PTR) ? env->types[pt].base : TID_I8;
            uint8_t as = env->types[elem].addr_space;
            if (env->types[elem].kind != TY_ARRAY && !ty_is_agg(env->types[elem]) && env->types[elem].kind != TY_FUNC) {
                emit_load(elem, RAX, 0, as, as ? 0u : fx_acc(elem, FXA_TYPED));
            }
            return {elem, true, 0, 0, as, FXA_TYPED};
        }
        if (k == TK_PLUS) {
            cur.pos++;
            ExprVal v = gen_unary(depth + 1);
            bf_promote(v);
            uint32_t dt = ty_decay(*env, v.type_id);
            if (ty_is_int(env->types[dt])) { uint32_t pt = ty_int_promote(*env, dt); emit_cast(dt, pt); dt = pt; }
            return {dt, false, 0, 0};
        }
        if (k == TK_MINUS) {
            cur.pos++;
            ExprVal v = gen_unary(depth + 1);
            if (env->types[v.type_id].kind == TY_F80) { const uint32_t t80 = f80_unary(TK_MINUS); return {t80, false, 0, 0}; }
            if (ty_is_vec(env->types[v.type_id])) { mm_refuse(); return v; }
            if (ty_is_i128(env->types[v.type_id])) { const uint32_t t128 = i128_unary(TK_MINUS, v.type_id); return {t128, false, 0, 0}; }
            bf_promote(v);
            uint32_t dt = ty_decay(*env, v.type_id);
            if (ty_is_float(env->types[dt])) {
                // Negation flips the sign bit (0 - x would turn -x into +0.0 for x == 0.0).
                if (ty_is_f32r(env->types[dt])) { a.mov_ri32(RAX, 0x80000000u); a.movd_xr(XMM1, RAX); }
                else { a.mov_ri64(RAX, 0x8000000000000000ULL); a.movq_xr(XMM1, RAX); }
                a.pxor_xx(XMM0, XMM1);
            } else {
                uint32_t pt = ty_int_promote(*env, dt);
                emit_cast(dt, pt);
                dt = pt;
                if (env->types[dt].size <= 4) { a.neg32(RAX); if (!env->types[dt].is_unsigned) a.movsxd_rr(RAX, RAX); }
                else { a.neg64(RAX); if (ty_bf_prec(env->types[dt])) bf_fit(RAX, dt); }
            }
            return {dt, false, 0, 0};
        }
        if (k == TK_TILDE) {
            cur.pos++;
            ExprVal v = gen_unary(depth + 1);
            if (ty_is_vec(env->types[v.type_id])) { mm_refuse(); return v; }
            if (ty_is_i128(env->types[v.type_id])) { const uint32_t t128 = i128_unary(TK_TILDE, v.type_id); return {t128, false, 0, 0}; }
            bf_promote(v);
            uint32_t dt = ty_int_promote(*env, ty_decay(*env, v.type_id));
            emit_cast(v.type_id, dt);
            if (env->types[dt].size <= 4) { a.not32(RAX); if (!env->types[dt].is_unsigned) a.movsxd_rr(RAX, RAX); }
            else { a.not64(RAX); if (ty_bf_prec(env->types[dt])) bf_fit(RAX, dt); }
            return {dt, false, 0, 0};
        }
        if (k == TK_BANG) {
            cur.pos++;
            ExprVal v = gen_unary(depth + 1);
            if (env->types[v.type_id].kind == TY_F80) { const uint32_t t80 = f80_unary(TK_BANG); return {t80, false, 0, 0}; }
            if (ty_is_vec(env->types[v.type_id])) { mm_refuse(); return v; }
            if (ty_is_i128(env->types[v.type_id])) { const uint32_t t128 = i128_unary(TK_BANG, v.type_id); return {t128, false, 0, 0}; }
            uint32_t dt = ty_decay(*env, v.type_id);
            if (ty_is_float(env->types[dt])) {
                a.pxor_xx(XMM1, XMM1);
                if (ty_is_f32r(env->types[dt])) a.ucomiss(XMM0, XMM1);
                else a.ucomisd(XMM0, XMM1);
                a.setcc(CC_E, RAX);
                a.setcc(CC_NP, RCX);
                a.and_rr64(RAX, RCX);
            } else {
                a.test_rr64(RAX, RAX);
                a.setcc(CC_E, RAX);
            }
            return {TID_I32, false, 0, 0};
        }
        if (k == TK_INC || k == TK_DEC) {
            bool is_inc = (k == TK_INC);
            // Arch E Fast-Path: direct stack-local scalar `++i` / `--i` (ZERO IR_LEA, ZERO PUSH/POP!)
            if (cur.kind(1) == TK_IDENT) {
                uint8_t nk = cur.kind(2);
                if (nk != TK_LBRACK && nk != TK_DOT && nk != TK_ARROW && nk != TK_LPAREN) {
                    uint32_t ip = cur.pos + 1;
                    int32_t li = find_local(cur.ts->d_val[ip], cur.ts->d_src + cur.ts->d_off[ip], cur.ts->d_len[ip]);
                    if (li >= 0 && sc->locals[li].kind == 0) {
                        uint32_t ltid = sc->locals[li].type_id;
                        const TypeRec& lt = env->types[ltid];
                        if (!ty_is_agg(lt) && !ty_is_atomic(lt) && lt.kind != TY_ARRAY && lt.kind != TY_VA_LIST &&
                            lt.kind != TY_FUNC && lt.kind != TY_VOID && !ty_is_float(lt)) {
                            if (sc->locals[li].known_kind == 1) { sc->locals[li].known_kind = 0; const_memo_epoch++; }
                            int32_t slot = sc->locals[li].rbp_off;
                            cur.pos += 2;
                            emit_load(ltid, RBP, slot);
                            int64_t step = (lt.kind == TY_PTR) ? (int64_t)(env->types[lt.base].size ? env->types[lt.base].size : 1) : 1;
                            if (!is_inc) step = -step;
                            a.add_ri64(RAX, (int32_t)step);
                            emit_cast(TID_I64, ltid);
                            emit_store(ltid, RBP, slot);
                            return {ltid, false, 0, 0};
                        }
                    }
                }
            }
            cur.pos++;
            const uint32_t c1_ir_s = a.pos, c1_rel_s = a.num_relocs;
            ExprVal lv = gen_addr(depth + 1);
            if (ty_is_atomic(env->types[lv.type_id])) { if (lv.bit_width) atom_refuse(); return atom_step(lv.type_id, is_inc, false); }
            if (ty_is_vec(env->types[lv.type_id])) mm_refuse();
            if (env->types[lv.type_id].kind == TY_F80) { f80_step(is_inc, false); return {lv.type_id, false, 0, 0}; }
            if (is_i128(lv.type_id)) { i128_step(is_inc, false); return {lv.type_id, false, 0, 0}; }
            {   // core1: `++x.f` / `--a[2]` at a constant frame address, in place
                int32_t c1_d = 0; uint32_t c1_cov = 0;
                const TypeRec& c1_t = env->types[lv.type_id];
                if (lv.is_lval && lv.bit_width == 0 && lv.addr_space == 0 && a.num_relocs == c1_rel_s &&
                    ((c1_t.kind >= TY_BOOL && c1_t.kind <= TY_U64) || c1_t.kind == TY_PTR || c1_t.kind == TY_ENUM) &&
                    a.c1_frame_addr(c1_ir_s, c1_d, c1_cov)) {
                    a.pos = c1_ir_s;
                    emit_load(lv.type_id, RBP, c1_d);
                    int64_t c1_step = (c1_t.kind == TY_PTR) ? (int64_t)(env->types[c1_t.base].size ? env->types[c1_t.base].size : 1) : 1;
                    if (!is_inc) c1_step = -c1_step;
                    a.add_ri64(RAX, (int32_t)c1_step);
                    emit_cast(TID_I64, lv.type_id);
                    emit_store(lv.type_id, RBP, c1_d);
                    return {lv.type_id, false, 0, 0};
                }
            }
            a.push(RAX);
            if (ty_is_float(env->types[lv.type_id])) {
                emit_load(lv.type_id, RAX, 0, 0, fxl(lv));
                a.movsd_rr(XMM2, XMM0);
                emit_float_imm(0x3FF0000000000000ULL, ty_is_f32r(env->types[lv.type_id]));
                if (ty_is_f32r(env->types[lv.type_id])) {
                    a.movss_rr(XMM1, XMM0); a.movss_rr(XMM0, XMM2);
                    if (is_inc) a.addss(XMM0, XMM1); else a.subss(XMM0, XMM1);
                } else {
                    a.movsd_rr(XMM1, XMM0); a.movsd_rr(XMM0, XMM2);
                    if (is_inc) a.addsd(XMM0, XMM1); else a.subsd(XMM0, XMM1);
                }
                a.pop(RCX);
                emit_store(lv.type_id, RCX, 0, 0, fxl(lv));
            } else {
                emit_load(lv.type_id, RAX, 0, lv.addr_space, fxl(lv));
                if (lv.bit_width > 0) emit_bitfield_extract(lv.type_id, lv.bit_off, lv.bit_width);
                int64_t step = (env->types[lv.type_id].kind == TY_PTR) ? (int64_t)(env->types[env->types[lv.type_id].base].size ? env->types[env->types[lv.type_id].base].size : 1) : 1;
                if (!is_inc) step = -step;
                a.add_ri64(RAX, (int32_t)step);
                emit_cast(TID_I64, lv.type_id);
                a.pop(RCX);
                if (lv.bit_width > 0) emit_bitfield_store(lv.type_id, RCX, lv.bit_off, lv.bit_width, lv.addr_space);
                else emit_store(lv.type_id, RCX, 0, lv.addr_space, fxl(lv));
            }
            return bf_value(lv);
        }
        return gen_postfix(depth + 1);
    }

    // `++` / `--` of the 128-bit integer at [RAX]; RAX = address of the result (old: of a copy of the value before)
    __device__ __noinline__ void i128_step(bool inc, bool old) {
        int32_t s = 0;
        a.mov_rm64(RCX, RAX, 0);
        a.mov_rm64(RDX, RAX, 8);
        if (old) { s = alloc_stack(16, 16); a.mov_mr64(RBP, s, RCX); a.mov_mr64(RBP, s + 8, RDX); }
        if (inc) a.add_ri64(RCX, 1);
        a.test_rr64(RCX, RCX);           // the carry: the low half has become 0; the borrow: it is 0
        a.setcc(CC_E, R11);
        a.movzx_rr8(R11, R11);
        if (inc) a.add_rr64(RDX, R11); else { a.sub_ri64(RCX, 1); a.sub_rr64(RDX, R11); }
        a.mov_mr64(RAX, 0, RCX);
        a.mov_mr64(RAX, 8, RDX);
        if (old) a.lea(RAX, RBP, s, 16);
    }
    __device__ __forceinline__ bool is_i128(uint32_t tid) const { return env->types[tid].kind == TY_I128 || env->types[tid].kind == TY_U128; }

    // Binary operator helper (LHS in RCX/XMM1, RHS in RAX/XMM0 -> result in RAX/XMM0)
    __device__ __noinline__ uint32_t emit_binary_op(uint8_t op, uint32_t ltid, uint32_t rtid) {
        if (bf_op(ltid, rtid)) return emit_bf_op(op, ltid, rtid);
        const TypeRec& lt = env->types[ltid];
        const TypeRec& rt = env->types[rtid];
        if (ty_is_vec(lt) || ty_is_vec(rt)) return emit_vec_op(op, ltid, rtid);

        if ((lt.kind == TY_F80 || rt.kind == TY_F80) && ty_is_arith_w(lt) && ty_is_arith_w(rt)) return emit_f80_op(op, ltid, rtid);
        // 128-bit integers
        if (ty_is_i128(lt) || ty_is_i128(rt)) {
            const bool l128 = ty_is_i128(lt);
            if (ty_is_float(lt)) {                       // XMM1 op RAX
                const int32_t k = alloc_stack(8, 8);
                a.movsd_mx(RBP, k, XMM1);
                emit_cast(rtid, ltid);
                a.movsd_xm(XMM1, RBP, k);
                return emit_binary_op(op, ltid, ltid);
            }
            if (ty_is_float(rt)) {                       // RCX op XMM0
                const int32_t k = alloc_stack(8, 8);
                a.movsd_mx(RBP, k, XMM0);
                a.mov_rr64(RAX, RCX);
                emit_cast(ltid, rtid);
                a.movsd_rr(XMM1, XMM0);
                a.movsd_xm(XMM0, RBP, k);
                return emit_binary_op(op, rtid, rtid);
            }
            if (!l128 && (lt.kind == TY_PTR || op == TK_SHL || op == TK_SHR)) {   // an index, a shift count: the lower half
                a.mov_rm64(RAX, RAX, 0);
                return emit_binary_op(op, ltid, TID_I64);
            }
            if (rt.kind == TY_PTR) { a.mov_rm64(RCX, RCX, 0); return emit_binary_op(op, TID_I64, rtid); }
            return emit_i128_op(op, ltid, rtid);
        }

        // Pointer arithmetic!
        if (op == TK_PLUS && (lt.kind == TY_PTR || rt.kind == TY_PTR)) {
            if (lt.kind == TY_PTR) {
                uint32_t esz = env->types[lt.base].size;
                if (esz > 1) a.imul_rri64(RAX, RAX, (int32_t)esz);
                a.add_rr64(RAX, RCX);
                return ltid;
            } else {
                uint32_t esz = env->types[rt.base].size;
                if (esz > 1) a.imul_rri64(RCX, RCX, (int32_t)esz);
                a.add_rr64(RAX, RCX);
                return rtid;
            }
        }
        if (op == TK_MINUS && lt.kind == TY_PTR) {
            if (rt.kind == TY_PTR) {
                // ptr - ptr -> ptrdiff_t (signed 64-bit) divided by sizeof(*ptr)
                a.sub_rr64(RCX, RAX);
                a.mov_rr64(RAX, RCX);
                uint32_t esz = env->types[lt.base].size;
                if (esz > 1) {
                    // The difference is a multiple of the element size, so the division is exact:
                    // an arithmetic shift for the power of two in the size, then a multiplication by
                    // the inverse (modulo 2^64) of the odd part that is left.
                    uint8_t tz = 0;
                    while (!((esz >> tz) & 1u)) tz++;
                    const uint64_t odd = (uint64_t)(esz >> tz);
                    if (tz) a.sar_i64(RAX, tz);
                    if (odd > 1) {
                        uint64_t inv = odd;                                  // correct to 3 bits
                        for (int it = 0; it < 5; it++) inv *= 2ull - odd * inv;   // 6, 12, 24, 48, 96 bits
                        a.mov_ri64(RCX, inv);
                        a.imul_rr64(RAX, RCX);
                    }
                }
                return TID_I64;
            } else {
                uint32_t esz = env->types[lt.base].size;
                if (esz > 1) a.imul_rri64(RAX, RAX, (int32_t)esz);
                a.sub_rr64(RCX, RAX);
                a.mov_rr64(RAX, RCX);
                return ltid;
            }
        }

        // Floating-point arithmetic & comparisons
        if (ty_is_float(lt) || ty_is_float(rt)) {
            uint32_t ctid = ty_usual_arith(*env, ltid, rtid);
            bool is_f32 = (ty_is_f32r(env->types[ctid]));
            // Convert LHS (currently in RCX/XMM1) and RHS (RAX/XMM0) into XMM1 (LHS) and XMM0 (RHS)
            if (!ty_is_float(rt)) {
                a.movsd_rr(XMM2, XMM1); // preserve LHS
                emit_cast(rtid, ctid);  // RHS -> XMM0
                a.movsd_rr(XMM1, XMM2);
            } else if (rtid != ctid) {
                emit_cast(rtid, ctid);
            }
            if (!ty_is_float(lt)) {
                a.movsd_rr(XMM2, XMM0); // preserve RHS
                a.mov_rr64(RAX, RCX);
                emit_cast(ltid, ctid);  // LHS -> XMM0
                a.movsd_rr(XMM1, XMM0);
                a.movsd_rr(XMM0, XMM2);
            } else if (ltid != ctid) {
                a.movsd_rr(XMM2, XMM0);
                a.movsd_rr(XMM0, XMM1);
                emit_cast(ltid, ctid);
                a.movsd_rr(XMM1, XMM0);
                a.movsd_rr(XMM0, XMM2);
            }
            // Now XMM1 = LHS, XMM0 = RHS!
            switch (op) {
                case TK_PLUS:  if (is_f32) { a.addss(XMM1, XMM0); a.movss_rr(XMM0, XMM1); } else { a.addsd(XMM1, XMM0); a.movsd_rr(XMM0, XMM1); } return ctid;
                case TK_MINUS: if (is_f32) { a.subss(XMM1, XMM0); a.movss_rr(XMM0, XMM1); } else { a.subsd(XMM1, XMM0); a.movsd_rr(XMM0, XMM1); } return ctid;
                case TK_STAR:  if (is_f32) { a.mulss(XMM1, XMM0); a.movss_rr(XMM0, XMM1); } else { a.mulsd(XMM1, XMM0); a.movsd_rr(XMM0, XMM1); } return ctid;
                case TK_SLASH: if (is_f32) { a.divss(XMM1, XMM0); a.movss_rr(XMM0, XMM1); } else { a.divsd(XMM1, XMM0); a.movsd_rr(XMM0, XMM1); } return ctid;
                case TK_EQ:
                    if (is_f32) a.ucomiss(XMM1, XMM0); else a.ucomisd(XMM1, XMM0);
                    a.setcc(CC_E, RAX); a.setcc(CC_NP, RCX); a.and_rr64(RAX, RCX); return TID_I32;
                case TK_NE:
                    if (is_f32) a.ucomiss(XMM1, XMM0); else a.ucomisd(XMM1, XMM0);
                    a.setcc(CC_NE, RAX); a.setcc(CC_P, RCX); a.or_rr64(RAX, RCX); return TID_I32;
                case TK_LT:
                    if (is_f32) a.ucomiss(XMM0, XMM1); else a.ucomisd(XMM0, XMM1); // RHS > LHS (false on NaN!)
                    a.setcc(CC_A, RAX); return TID_I32;
                case TK_LE:
                    if (is_f32) a.ucomiss(XMM0, XMM1); else a.ucomisd(XMM0, XMM1);
                    a.setcc(CC_AE, RAX); return TID_I32;
                case TK_GT:
                    if (is_f32) a.ucomiss(XMM1, XMM0); else a.ucomisd(XMM1, XMM0);
                    a.setcc(CC_A, RAX); return TID_I32;
                case TK_GE:
                    if (is_f32) a.ucomiss(XMM1, XMM0); else a.ucomisd(XMM1, XMM0);
                    a.setcc(CC_AE, RAX); return TID_I32;
                default: return ctid;
            }
        }

        // Shifts: result type is promoted LHS type (C99 §6.5.7)!
        if (op == TK_SHL || op == TK_SHR) {
            uint32_t pt = ty_int_promote(*env, ltid);
            a.mov_rr64(RDX, RAX); // shift count -> RDX
            a.mov_rr64(RAX, RCX); // LHS -> RAX
            emit_cast(ltid, pt);
            a.mov_rr64(RCX, RDX); // shift count -> CL
            bool is64 = (env->types[pt].size == 8);
            bool is_u = env->types[pt].is_unsigned != 0;
            if (op == TK_SHL) { if (is64) a.shl_cl64(RAX); else a.shl_cl32(RAX); }
            else {
                if (is64) { if (is_u) a.shr_cl64(RAX); else a.sar_cl64(RAX); }
                else { if (is_u) a.shr_cl32(RAX); else a.sar_cl32(RAX); }
            }
            if (!is64 && !is_u) a.movsxd_rr(RAX, RAX);
            return pt;
        }

        // Integer / Pointer binary ops: usual arithmetic conversions (or 64-bit unsigned if ptrs)
        uint32_t ctid = (lt.kind == TY_PTR || rt.kind == TY_PTR) ? TID_U64 : ty_usual_arith(*env, ltid, rtid);
        bool is64 = (env->types[ctid].size == 8);
        bool is_u = env->types[ctid].is_unsigned != 0;

        // cgfix: `lhs / C` and `lhs % C` that arrived as `push rax; mov rax, C; pop rcx` (a compound
        // assignment to memory, a constant the leaf peek does not see): no div instruction
        if (op == TK_SLASH || op == TK_PERCENT) {
            uint32_t cg_tid = 0;
            if (cg_try_divmod_tail(op, ltid, rtid, cg_tid)) return cg_tid;
        }

        // Ensure both operands properly extended to ctid
        if (is64) {
            if (!lt.is_unsigned && lt.size < 8) a.movsxd_rr(RCX, RCX);
            if (!rt.is_unsigned && rt.size < 8) a.movsxd_rr(RAX, RAX);
        }

        // LHS = RCX, RHS = RAX!
        switch (op) {
            case TK_PLUS:
                if (is64) a.add_rr64(RAX, RCX);
                else { a.add_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                return ctid;
            case TK_MINUS:
                if (is64) { a.sub_rr64(RCX, RAX); a.mov_rr64(RAX, RCX); }
                else { a.sub_rr32(RCX, RAX); a.mov_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                return ctid;
            case TK_STAR:
                if (is64) a.imul_rr64(RAX, RCX);
                else { a.imul_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                return ctid;
            case TK_SLASH:
            case TK_PERCENT:
                a.mov_rr64(R10, RAX); // divisor -> R10
                a.mov_rr64(RAX, RCX); // dividend -> RAX
                if (is64) {
                    if (is_u) { a.xor_rr32(RDX, RDX); a.div64(R10); }
                    else { a.cqo(); a.idiv64(R10); }
                    if (op == TK_PERCENT) a.mov_rr64(RAX, RDX);
                } else {
                    if (is_u) { a.xor_rr32(RDX, RDX); a.div32(R10); }
                    else { a.cdq(); a.idiv32(R10); }
                    if (op == TK_PERCENT) a.mov_rr32(RAX, RDX);
                    if (!is_u) a.movsxd_rr(RAX, RAX);
                }
                return ctid;
            case TK_AMP:
                if (is64) a.and_rr64(RAX, RCX); else { a.and_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                return ctid;
            case TK_CARET:
                if (is64) a.xor_rr64(RAX, RCX); else { a.xor_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                return ctid;
            case TK_PIPE:
                if (is64) a.or_rr64(RAX, RCX); else { a.or_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                return ctid;
            case TK_EQ: case TK_NE: case TK_LT: case TK_LE: case TK_GT: case TK_GE: {
                if (is64) a.cmp_rr64(RCX, RAX); else a.cmp_rr32(RCX, RAX);
                uint8_t cc = CC_E;
                if (op == TK_EQ) cc = CC_E;
                else if (op == TK_NE) cc = CC_NE;
                else if (op == TK_LT) cc = is_u ? CC_B  : CC_L;
                else if (op == TK_LE) cc = is_u ? CC_BE : CC_LE;
                else if (op == TK_GT) cc = is_u ? CC_A  : CC_G;
                else if (op == TK_GE) cc = is_u ? CC_AE : CC_GE;
                a.setcc(cc, RAX);
                return TID_I32;
            }
            default: return ctid;
        }
    }

    __device__ __forceinline__ int binop_prec_of(uint8_t op) const {
        switch (op) {
            case TK_STAR: case TK_SLASH: case TK_PERCENT: return 10;
            case TK_PLUS: case TK_MINUS:                  return 9;
            case TK_SHL:  case TK_SHR:                    return 8;
            case TK_LT: case TK_LE: case TK_GT: case TK_GE: return 7;
            case TK_EQ: case TK_NE:                       return 6;
            case TK_AMP:                                  return 5;
            case TK_CARET:                                return 4;
            case TK_PIPE:                                 return 3;
            case TK_LAND:                                 return 2;
            case TK_LOR:                                  return 1;
            default: return 0;
        }
    }

    __device__ __forceinline__ uint32_t int_lit_type(uint64_t val, uint16_t fl) const {
        bool is_u = (fl & TF_UNSIGNED) != 0;
        bool is_l = (fl & (TF_LONG | TF_LLONG)) != 0;
        if (is_l) return is_u ? TID_U64 : TID_I64;
        if (is_u) return (val > 0xFFFFFFFFULL) ? TID_U64 : TID_U32;
        if (val > 0x7FFFFFFFULL) return (val > 0xFFFFFFFFULL || !(fl & TF_HEX)) ? ((val > 0x7FFFFFFFFFFFFFFFULL) ? TID_U64 : TID_I64) : TID_U32;
        return TID_I32;
    }

    // cgfix: the value of a file-scope `const` integer with a constant initialiser (marked by the
    // declaration pass, cg_mark_const_scalar), read from the initialised data and extended as its type says.
    __device__ __noinline__ bool cg_const_global(int32_t sid, int64_t& v) const {
#ifdef GPUCC_CG_NO_CONST_GLOBAL
        return false;
#endif
        if (sid < 0) return false;
        const SymRec& sr = env->syms[sid];
        if (sr.kind != SYM_VAR || sr.is_inline_asm != 7 || sr.is_weak || sr.is_alias || !sr.is_defined || sr.section != SEC_DATA || sym_via_got(*env, sr)) return false;
        if (sr.type_id >= env->max_types || !env->data) return false;
        const TypeRec& t = env->types[sr.type_id];
        if (!((t.kind >= TY_BOOL && t.kind <= TY_U64) || t.kind == TY_ENUM) || t.size == 0u || t.size > 8u) return false;
        if (sr.val < 0 || (uint64_t)sr.val + t.size > (uint64_t)env->data_cap) return false;
        uint64_t u = 0ull;
        for (uint32_t b = 0; b < t.size; b++) u |= (uint64_t)env->data[(uint32_t)sr.val + b] << (8u * b);
        if (!t.is_unsigned && t.size < 8u && ((u >> (8u * t.size - 1u)) & 1ull)) u |= ~0ull << (8u * t.size);
        v = (int64_t)u;
        return true;
    }

    // Peek pure integer constant leaf (literal, char, local enum, or parenthesized `((14))`) WITHOUT emitting IR!
    __device__ __noinline__ bool try_peek_imm_leaf_slow(uint32_t& out_next, int64_t& out_val, uint32_t& out_tid) const {
        uint8_t k = cur.kind();
        if (k == TK_CHAR) {
            if (cur.kind(1) == TK_LBRACK) return false;
            out_val = (int64_t)cur.tok_val();
            out_tid = char_lit_type(cur.tok_flags());
            out_next = cur.pos + 1u;
            return true;
        }
        if (k == TK_LPAREN) {
            const uint32_t* dm = cur.ts->d_match;
            if (!dm) return false;
            uint32_t outer_rp = __ldg(dm + cur.pos);
            if (outer_rp == UINT32_MAX || outer_rp >= cur.end || outer_rp <= cur.pos + 1u) return false;
            uint8_t ka = (outer_rp + 1u < cur.end) ? __ldg(cur.kinds + outer_rp + 1u) : TK_EOF;
            if (ka == TK_LBRACK || ka == TK_DOT || ka == TK_ARROW || ka == TK_LPAREN || ka == TK_INC || ka == TK_DEC || ka == TK_LBRACE) return false;
            uint32_t in_s = cur.pos + 1u, in_e = outer_rp;
            while (in_s + 1u < in_e && __ldg(cur.kinds + in_s) == TK_LPAREN && __ldg(dm + in_s) == in_e - 1u) {
                in_s++; in_e--;
            }
            if (in_e != in_s + 1u) return false;
            uint8_t ik = __ldg(cur.kinds + in_s);
            if (ik == TK_INT) {
                uint64_t val = __ldg(cur.vals + in_s);
                out_val = (int64_t)val;
                out_tid = int_lit_type(val, __ldg(cur.ts->d_flags + in_s));
                out_next = outer_rp + 1u;
                return true;
            }
            if (ik == TK_CHAR) {
                out_val = (int64_t)__ldg(cur.vals + in_s);
                out_tid = char_lit_type(__ldg(cur.ts->d_flags + in_s));
                out_next = outer_rp + 1u;
                return true;
            }
            if (ik == TK_IDENT) {
                int32_t li = find_local(__ldg(cur.vals + in_s), cur.src + __ldg(cur.offs + in_s), __ldg(cur.lens + in_s));
                if (li >= 0 && sc->locals[li].kind == 3) {
                    out_val = sc->locals[li].enum_val;
                    out_tid = sc->locals[li].type_id ? sc->locals[li].type_id : TID_I32;
                    out_next = outer_rp + 1u;
                    return true;
                }
            }
            return false;
        }
        if (k == TK_IDENT) {
            uint8_t k1 = cur.kind(1);
            if (k1 != TK_LBRACK && k1 != TK_DOT && k1 != TK_ARROW && k1 != TK_LPAREN && k1 != TK_INC && k1 != TK_DEC) {
                int32_t li = find_local(cur.tok_val(), cur.tok_str(), cur.tok_len());
                if (li >= 0 && sc->locals[li].kind == 3) {
                    out_val = sc->locals[li].enum_val;
                    out_tid = sc->locals[li].type_id ? sc->locals[li].type_id : TID_I32;
                    out_next = cur.pos + 1u;
                    return true;
                }
                // cgfix: a file-scope `const` integer with a constant initialiser is its value (no local of that
                // name in sight, and not the left side of an assignment, which a const object cannot be anyway)
                if (li < 0 && !(k1 >= TK_ASSIGN && k1 <= TK_OR_ASSIGN)) {
                    const int32_t gsid = find_global_sym_cached(cur.tok_val(), cur.tok_str(), cur.tok_len());
                    int64_t gv = 0;
                    if (gsid >= 0 && cg_const_global(gsid, gv)) {
                        out_val = gv;
                        out_tid = env->syms[gsid].type_id;
                        out_next = cur.pos + 1u;
                        return true;
                    }
                }
            }
        }
        return false;
    }
    __device__ __forceinline__ bool try_peek_imm_leaf(uint32_t& out_next, int64_t& out_val, uint32_t& out_tid) const {
        uint8_t k = cur.kind();
        if (k == TK_INT) {
            if (cur.kind(1) == TK_LBRACK) return false;
            uint64_t val = cur.tok_val();
            out_val = (int64_t)val;
            out_tid = int_lit_type(val, cur.tok_flags());
            out_next = cur.pos + 1u;
            return true;
        }
        if (k == TK_LPAREN || k == TK_IDENT || k == TK_CHAR) return try_peek_imm_leaf_slow(out_next, out_val, out_tid);
        return false;
    }

    // Peek non-float local scalar variable leaf (`x` or `((x))`) WITHOUT emitting IR!
    __device__ __noinline__ bool try_peek_local_scalar_leaf_slow(uint32_t& out_next, int32_t& out_slot, uint32_t& out_tid) const {
        uint8_t k = cur.kind();
        uint32_t id_pos = UINT32_MAX, next_p = 0;
        if (k == TK_IDENT) {
            uint8_t k1 = cur.kind(1);
            if (k1 == TK_LBRACK || k1 == TK_DOT || k1 == TK_ARROW || k1 == TK_LPAREN || k1 == TK_INC || k1 == TK_DEC) return false;
            id_pos = cur.pos; next_p = cur.pos + 1u;
        } else if (k == TK_LPAREN) {
            const uint32_t* dm = cur.ts->d_match;
            if (!dm) return false;
            uint32_t outer_rp = __ldg(dm + cur.pos);
            if (outer_rp == UINT32_MAX || outer_rp >= cur.end || outer_rp <= cur.pos + 1u) return false;
            uint8_t ka = (outer_rp + 1u < cur.end) ? __ldg(cur.kinds + outer_rp + 1u) : TK_EOF;
            if (ka == TK_LBRACK || ka == TK_DOT || ka == TK_ARROW || ka == TK_LPAREN || ka == TK_INC || ka == TK_DEC || ka == TK_LBRACE) return false;
            uint32_t in_s = cur.pos + 1u, in_e = outer_rp;
            while (in_s + 1u < in_e && __ldg(cur.kinds + in_s) == TK_LPAREN && __ldg(dm + in_s) == in_e - 1u) {
                in_s++; in_e--;
            }
            if (in_e != in_s + 1u || __ldg(cur.kinds + in_s) != TK_IDENT) return false;
            id_pos = in_s; next_p = outer_rp + 1u;
        } else {
            return false;
        }
        int32_t li = find_local(__ldg(cur.vals + id_pos), cur.src + __ldg(cur.offs + id_pos), __ldg(cur.lens + id_pos));
        if (li < 0 || sc->locals[li].kind != 0) return false;
        uint32_t tid = sc->locals[li].type_id;
        const TypeRec& lt = env->types[tid];
        if (lt.kind == TY_ARRAY || ty_is_agg(lt) || lt.kind == TY_VA_LIST || ty_is_float(lt) ||
            ty_is_wide(lt) || lt.kind == TY_VOID || lt.kind == TY_FUNC) return false;
        out_slot = sc->locals[li].rbp_off;
        out_tid  = tid;
        out_next = next_p;
        return true;
    }
    __device__ __forceinline__ bool try_peek_local_scalar_leaf(uint32_t& out_next, int32_t& out_slot, uint32_t& out_tid) const {
        uint8_t k = cur.kind();
        if (k != TK_IDENT && k != TK_LPAREN) return false;
        return try_peek_local_scalar_leaf_slow(out_next, out_slot, out_tid);
    }

    // Compile-time pure integer binary constant folder (e.g., `64 - (14)` -> `50`!)
    __device__ __noinline__ bool try_fold_int_const(uint8_t op, uint32_t ltid, int64_t lv, uint32_t rtid, int64_t rv,
                                                    int64_t& out_v, uint32_t& out_tid) const {
        if (bf_op(ltid, rtid)) return false;
        const TypeRec& lt = env->types[ltid];
        const TypeRec& rt = env->types[rtid];
        if (!ty_is_int(lt) || !ty_is_int(rt) || lt.size < 4 || rt.size < 4) return false;
        if (op == TK_SHL || op == TK_SHR) {
            uint32_t pt = ty_int_promote(*env, ltid);
            bool is64 = (env->types[pt].size == 8);
            bool is_u = (env->types[pt].is_unsigned != 0);
            if (rv < 0 || rv >= (is64 ? 64 : 32)) return false;
            if (is64) {
                out_v = (op == TK_SHL) ? (int64_t)((uint64_t)lv << rv)
                                       : (is_u ? (int64_t)((uint64_t)lv >> rv) : (lv >> rv));
            } else {
                uint32_t lu = (uint32_t)lv;
                if (op == TK_SHL) { uint32_t r = lu << rv; out_v = is_u ? (int64_t)r : (int64_t)(int32_t)r; }
                else out_v = is_u ? (int64_t)(lu >> rv) : (int64_t)((int32_t)lv >> rv);
            }
            out_tid = pt;
            return true;
        }
        if (op != TK_PLUS && op != TK_MINUS && op != TK_STAR && op != TK_AMP && op != TK_PIPE && op != TK_CARET &&
            (op < TK_LT || op > TK_NE)) return false;
        uint32_t ctid = ty_usual_arith(*env, ltid, rtid);
        bool is64 = (env->types[ctid].size == 8);
        bool is_u = (env->types[ctid].is_unsigned != 0);
        uint64_t a64 = (lt.size < 8) ? (lt.is_unsigned ? (uint64_t)(uint32_t)lv : (uint64_t)(int64_t)(int32_t)lv) : (uint64_t)lv;
        uint64_t b64 = (rt.size < 8) ? (rt.is_unsigned ? (uint64_t)(uint32_t)rv : (uint64_t)(int64_t)(int32_t)rv) : (uint64_t)rv;
        if (op >= TK_LT && op <= TK_NE) {
            bool c = false;
            if (is64) {
                if (is_u) c = (op==TK_EQ)?(a64==b64):(op==TK_NE)?(a64!=b64):(op==TK_LT)?(a64<b64):(op==TK_LE)?(a64<=b64):(op==TK_GT)?(a64>b64):(a64>=b64);
                else { int64_t sa=(int64_t)a64, sb=(int64_t)b64; c = (op==TK_EQ)?(sa==sb):(op==TK_NE)?(sa!=sb):(op==TK_LT)?(sa<sb):(op==TK_LE)?(sa<=sb):(op==TK_GT)?(sa>sb):(sa>=sb); }
            } else {
                if (is_u) { uint32_t ua=(uint32_t)a64, ub=(uint32_t)b64; c = (op==TK_EQ)?(ua==ub):(op==TK_NE)?(ua!=ub):(op==TK_LT)?(ua<ub):(op==TK_LE)?(ua<=ub):(op==TK_GT)?(ua>ub):(ua>=ub); }
                else { int32_t sa=(int32_t)a64, sb=(int32_t)b64; c = (op==TK_EQ)?(sa==sb):(op==TK_NE)?(sa!=sb):(op==TK_LT)?(sa<sb):(op==TK_LE)?(sa<=sb):(op==TK_GT)?(sa>sb):(sa>=sb); }
            }
            out_v = c ? 1 : 0; out_tid = TID_I32; return true;
        }
        uint64_t res = 0;
        if (op == TK_PLUS) res = a64 + b64;
        else if (op == TK_MINUS) res = a64 - b64;
        else if (op == TK_STAR) res = a64 * b64;
        else if (op == TK_AMP) res = a64 & b64;
        else if (op == TK_PIPE) res = a64 | b64;
        else res = a64 ^ b64;
        if (!is64) res = is_u ? (uint64_t)(uint32_t)res : (uint64_t)(int64_t)(int32_t)res;
        out_v = (int64_t)res;
        out_tid = ctid;
        return true;
    }

    // ---- cgfix: division and remainder by a constant ------------------------------------------------
    // Granlund & Montgomery, "Division by Invariant Integers using Multiplication" (PLDI 1994), figures
    // 4.2, 5.2 and 6.2; Warren, "Hacker's Delight", chapter 10. A power of two becomes shifts / a mask
    // (signed: with the rounding bias for negative dividends), any other constant a multiplication by a
    // rounded-up reciprocal and shifts; the remainder is n - q * d. No table: the multiplier is derived
    // here with 128-bit arithmetic. Scratch registers: RCX, RDX, R10, R11 (free between operands).
    // GPUCC_CG_NO_DIVC (compile-time switch) keeps the div instruction.
    struct CgU128 { uint64_t hi, lo; };
    // (hi:lo) / d for d != 0, bit by bit. Compile-time only.
    __device__ __noinline__ CgU128 cg_div128(uint64_t hi, uint64_t lo, uint64_t d) const {
        CgU128 q{0ull, 0ull};
        uint64_t rem = 0ull;
        for (int i = 127; i >= 0; i--) {
            const uint64_t bit = (i >= 64) ? ((hi >> (i - 64)) & 1ull) : ((lo >> i) & 1ull);
            const uint64_t carry = rem >> 63;
            rem = (rem << 1) | bit;
            if (carry || rem >= d) {
                rem -= d;
                if (i >= 64) q.hi |= 1ull << (i - 64); else q.lo |= 1ull << i;
            }
        }
        return q;
    }
    // CHOOSE_MULTIPLIER (figure 6.2) for an N-bit word: l = ceil(log2 d), m = the multiplier (up to N + 1
    // bits), sh_post = the shift after the high product. Needs 1 <= d <= 2^(N-1) and 1 <= prec <= N.
    __device__ __noinline__ void cg_choose_mult(uint64_t d, uint32_t N, uint32_t prec, CgU128& m, uint32_t& sh_post) const {
        uint32_t l = 0;
        while (l < 63u && (1ull << l) < d) l++;
        sh_post = l;
        const uint32_t e1 = N + l, e2 = N + l - prec;                       // e1 <= 127, e2 <= e1
        CgU128 n1{(e1 >= 64u) ? (1ull << (e1 - 64u)) : 0ull, (e1 >= 64u) ? 0ull : (1ull << e1)};
        CgU128 n2 = n1;
        if (e2 >= 64u) n2.hi += 1ull << (e2 - 64u);
        else { const uint64_t lo0 = n2.lo; n2.lo += 1ull << e2; if (n2.lo < lo0) n2.hi++; }
        CgU128 ml = cg_div128(n1.hi, n1.lo, d), mh = cg_div128(n2.hi, n2.lo, d);
        while (sh_post > 0u) {
            const CgU128 l2{ml.hi >> 1, (ml.lo >> 1) | (ml.hi << 63)}, h2{mh.hi >> 1, (mh.lo >> 1) | (mh.hi << 63)};
            if (!(l2.hi < h2.hi || (l2.hi == h2.hi && l2.lo < h2.lo))) break;
            ml = l2; mh = h2; sh_post--;
        }
        m = mh;
    }
    // a non-zero constant into a register: the 5-byte form when it fits 32 bits (zero-extended)
    __device__ __forceinline__ void cg_mov_const(uint8_t r, uint64_t v) {
        if (v <= 0xFFFFFFFFull) a.mov_ri32(r, (uint32_t)v); else a.mov_ri64(r, v);
    }
    // RAX = q * dd, then RAX = R11 - RAX (R11 holds the dividend): the remainder
    __device__ __forceinline__ void cg_emit_rem_tail(uint64_t dd) {
        if (dd <= 0x7FFFFFFFull) a.imul_rri64(RAX, RAX, (int32_t)dd);
        else { cg_mov_const(RCX, dd); a.imul_rr64(RAX, RCX); }
        a.sub_rr64(R11, RAX);
        a.mov_rr64(RAX, R11);
    }
    // LHS in RAX (of type ltid), divisor the constant rval (of type rtid): quotient or remainder in RAX,
    // extended as every 32-bit result is. False (nothing emitted): not handled, emit the div instruction.
    __device__ __noinline__ bool cg_emit_divmod_const(uint8_t op, uint32_t ltid, int64_t rval, uint32_t rtid, uint32_t& out_tid) {
#ifdef GPUCC_CG_NO_DIVC
        return false;
#endif
        const TypeRec& lt = env->types[ltid];
        const TypeRec& rt = env->types[rtid];
        if (!ty_is_int(lt) || !ty_is_int(rt) || lt.size > 8u || rt.size > 8u || lt.size == 0u || rt.size == 0u) return false;
        if (lt.kind == TY_I128 || lt.kind == TY_U128 || rt.kind == TY_I128 || rt.kind == TY_U128) return false;
        const uint32_t ctid = ty_usual_arith(*env, ltid, rtid);
        const uint32_t csz = env->types[ctid].size;
        if (csz != 4u && csz != 8u) return false;
        const bool is64 = (csz == 8u);
        const bool is_u = (env->types[ctid].is_unsigned != 0);
        const bool rem = (op == TK_PERCENT);
        const uint32_t N = is64 ? 64u : 32u;
        const int64_t imm64 = (rt.size < 8u) ? (rt.is_unsigned ? (int64_t)(uint64_t)(uint32_t)rval : (int64_t)(int32_t)rval) : rval;
        // the divisor converted to the common type
        const uint64_t du = is64 ? (uint64_t)imm64 : (uint64_t)(uint32_t)imm64;
        const int64_t  ds = is64 ? imm64 : (int64_t)(int32_t)imm64;
        if (du == 0ull) return false;                         // let the div instruction trap
        const uint64_t ad = is_u ? du : ((ds < 0) ? (0ull - (uint64_t)ds) : (uint64_t)ds);   // |d|, at most 2^(N-1) when signed
        const bool pow2 = (ad & (ad - 1ull)) == 0ull;
        uint32_t k = 0;
        while (k < 63u && !((ad >> k) & 1ull)) k++;           // trailing zeros
        const bool huge = is_u && !pow2 && ad > (1ull << (N - 1u));   // quotient is 0 or 1
        CgU128 m{0ull, 0ull};
        uint32_t sh_post = 0u, sh_pre = 0u;
        bool big = false;                                      // the multiplier has N + 1 bits
        if (!pow2 && !huge) {
            cg_choose_mult(ad, N, is_u ? N : N - 1u, m, sh_post);
            big = is64 ? (m.hi != 0ull) : ((m.lo >> 32) != 0ull);
            if (!is64 && m.hi != 0ull) return false;
            if (is_u && big && k > 0u) {                       // even divisor: shift first, then an N-bit multiplier is enough
                CgU128 m2{0ull, 0ull}; uint32_t sp2 = 0u;
                cg_choose_mult(ad >> k, N, N - k, m2, sp2);
                const bool big2 = is64 ? (m2.hi != 0ull) : ((m2.lo >> 32) != 0ull);
                if (!big2 && m2.hi == 0ull) { m = m2; sh_post = sp2; sh_pre = k; big = false; }
            }
            if (big && (!is_u || sh_post == 0u)) return false; // cannot happen (signed multipliers fit N bits)
            if (is64 ? (m.hi > 1ull) : ((m.lo >> 33) != 0ull)) return false;
        }
        // The dividend converted to the common type, in all 64 bits of RAX.
        if (is64) { if (!lt.is_unsigned && lt.size < 8u) a.movsxd_rr(RAX, RAX); }
        else if (is_u) { if (!lt.is_unsigned || lt.size > 4u) a.mov_rr32(RAX, RAX); }
        else if (lt.size >= 4u) a.movsxd_rr(RAX, RAX);
        out_tid = ctid;
        if (ad == 1ull) {
            if (rem) a.mov_ri32(RAX, 0);
            else if (!is_u && ds < 0) { a.neg64(RAX); if (!is64) a.movsxd_rr(RAX, RAX); }
            return true;
        }
        if (is_u) {
            if (pow2) {
                if (!rem) { a.shr_i64(RAX, (uint8_t)k); return true; }
                const uint64_t mask = ad - 1ull;
                if (mask <= 0x7FFFFFFFull) { if (is64) a.and_ri64(RAX, (int32_t)mask); else a.and_ri32(RAX, (int32_t)mask); }
                else { cg_mov_const(RCX, mask); a.and_rr64(RAX, RCX); }
                return true;
            }
            if (rem) a.mov_rr64(R11, RAX);
            if (huge) {
                if (is64) { cg_mov_const(RCX, ad); a.cmp_rr64(RAX, RCX); }
                else a.cmp_ri32(RAX, (int32_t)(uint32_t)ad);
                a.setcc(CC_AE, RAX);
            } else if (!big) {
                if (sh_pre) a.shr_i64(RAX, (uint8_t)sh_pre);
                cg_mov_const(RCX, m.lo);
                if (!is64) { a.imul_rr64(RAX, RCX); a.shr_i64(RAX, (uint8_t)(32u + sh_post)); }
                else { a.mul64(RCX); a.mov_rr64(RAX, RDX); if (sh_post) a.shr_i64(RAX, (uint8_t)sh_post); }
            } else if (!is64) {                                // q = (t + ((n - t) >> 1)) >> (sh_post - 1), t = high(m' * n)
                a.mov_rr64(RCX, RAX);
                cg_mov_const(RDX, (uint64_t)(uint32_t)m.lo);
                a.imul_rr64(RAX, RDX);
                a.shr_i64(RAX, 32);
                a.sub_rr64(RCX, RAX);
                a.shr_i64(RCX, 1);
                a.add_rr64(RAX, RCX);
                if (sh_post > 1u) a.shr_i64(RAX, (uint8_t)(sh_post - 1u));
            } else {
                a.mov_rr64(R10, RAX);
                cg_mov_const(RCX, m.lo);
                a.mul64(RCX);
                a.sub_rr64(R10, RDX);
                a.shr_i64(R10, 1);
                a.mov_rr64(RAX, RDX);
                a.add_rr64(RAX, R10);
                if (sh_post > 1u) a.shr_i64(RAX, (uint8_t)(sh_post - 1u));
            }
            if (rem) cg_emit_rem_tail(ad);
            return true;
        }
        // signed
        if (rem) a.mov_rr64(R11, RAX);
        if (pow2) {                                            // q = (n + (n < 0 ? 2^k - 1 : 0)) >> k
            a.mov_rr64(RCX, RAX);
            if (k > 1u) a.sar_i64(RCX, (uint8_t)(k - 1u));
            a.shr_i64(RCX, (uint8_t)(64u - k));
            a.add_rr64(RAX, RCX);
            a.sar_i64(RAX, (uint8_t)k);
            if (rem) { a.shl_i64(RAX, (uint8_t)k); a.sub_rr64(R11, RAX); a.mov_rr64(RAX, R11); return true; }
        } else if (!is64) {                                    // the 64-bit product m * n is exact
            cg_mov_const(RCX, m.lo);
            a.imul_rr64(RAX, RCX);
            a.mov_rr64(RCX, RAX);
            a.sar_i64(RAX, (uint8_t)(32u + sh_post));
            a.sar_i64(RCX, 63);
            a.sub_rr64(RAX, RCX);
        } else {                                               // floor(m * n / 2^64) = mulhu(m, n) - (n < 0 ? m : 0)
            a.mov_rr64(R10, RAX);
            cg_mov_const(RCX, m.lo);
            a.mul64(RCX);
            a.sar_i64(R10, 63);
            a.and_rr64(RCX, R10);
            a.sub_rr64(RDX, RCX);
            a.mov_rr64(RAX, RDX);
            if (sh_post) a.sar_i64(RAX, (uint8_t)sh_post);
            a.sub_rr64(RAX, R10);
        }
        if (rem) { cg_emit_rem_tail(ad); return true; }        // n % d == n % |d|
        if (ds < 0) a.neg64(RAX);
        return true;
    }

    // The last ops are `push rax; mov rax, imm; pop rcx`, with arithmetic on the constant in between at most: the right operand of a
    // division is a constant. (The push directly in front of the mov makes the mov unreachable by any jump of
    // the expression, so the constant is the value on every path.) Rewinds over the three and emits
    // the multiplication form with the dividend back in RAX.
    __device__ __noinline__ bool cg_try_divmod_tail(uint8_t op, uint32_t ltid, uint32_t rtid, uint32_t& out_tid) {
        int64_t c = 0; uint32_t n = 0;
        if (!a.cg_tail_push_imm_pop(c, n)) return false;
        const uint32_t save_p = a.pos;
        a.pos -= n;
        if (cg_emit_divmod_const(op, ltid, c, rtid, out_tid)) return true;
        a.pos = save_p;
        return false;
    }

    // Direct immediate-RHS binary op emission (RAX = LHS, rval = imm RHS -> RAX; ZERO PUSH/POP/MOV!)
    __device__ __forceinline__ bool try_emit_binary_op_imm(uint8_t op, uint32_t ltid, int64_t rval, uint32_t rtid, uint32_t& out_tid) {
        const TypeRec& lt = env->types[ltid];
        const TypeRec& rt = env->types[rtid];
        if (!ty_is_int(rt)) return false;
        // Pointer +/- imm or ptr ==/!= 0
        if (lt.kind == TY_PTR) {
            if ((op == TK_PLUS || op == TK_MINUS) && rval >= -100000000LL && rval <= 100000000LL) {
                uint32_t esz = env->types[lt.base].size;
                int64_t scale = (esz > 1) ? (int64_t)esz : 1LL;
                if (scale <= 1048576LL) {
                    int64_t delta = rval * scale;
                    if (delta >= -2147483648LL && delta <= 2147483647LL) {
                        if (delta != 0) {
                            if (op == TK_PLUS) a.add_ri64(RAX, (int32_t)delta);
                            else a.sub_ri64(RAX, (int32_t)delta);
                        }
                        out_tid = ltid;
                        return true;
                    }
                }
            } else if ((op == TK_EQ || op == TK_NE) && rval == 0) {
                a.cmp_ri64(RAX, 0);
                a.setcc(op == TK_EQ ? CC_E : CC_NE, RAX);
                out_tid = TID_I32;
                return true;
            }
            return false;
        }
        if (!ty_is_int(lt)) return false;
        if (op == TK_SHL || op == TK_SHR) {
            uint32_t pt = ty_int_promote(*env, ltid);
            bool is64 = (env->types[pt].size == 8);
            bool is_u = (env->types[pt].is_unsigned != 0);
            if (rval < 0 || rval >= (is64 ? 64 : 32)) return false;
            emit_cast(ltid, pt);
            if (rval != 0) {
                if (is64) {
                    if (op == TK_SHL) a.shl_i64(RAX, (uint8_t)rval);
                    else if (is_u) a.shr_i64(RAX, (uint8_t)rval);
                    else a.sar_i64(RAX, (uint8_t)rval);
                } else {
                    if (op == TK_SHL) {
                        a.shl_i64(RAX, (uint8_t)rval);
                        if (is_u) a.mov_rr32(RAX, RAX); else a.movsxd_rr(RAX, RAX);
                    } else if (is_u) {
                        a.mov_rr32(RAX, RAX);
                        a.shr_i64(RAX, (uint8_t)rval);
                    } else {
                        a.movsxd_rr(RAX, RAX);
                        a.sar_i64(RAX, (uint8_t)rval);
                    }
                }
            }
            out_tid = pt;
            return true;
        }
        if (op == TK_SLASH || op == TK_PERCENT) return cg_emit_divmod_const(op, ltid, rval, rtid, out_tid);   // cgfix
        if (op != TK_PLUS && op != TK_MINUS && op != TK_STAR && op != TK_AMP && op != TK_PIPE && op != TK_CARET &&
            (op < TK_LT || op > TK_NE)) return false;
        uint32_t ctid = ty_usual_arith(*env, ltid, rtid);
        bool is64 = (env->types[ctid].size == 8);
        bool is_u = (env->types[ctid].is_unsigned != 0);
        int64_t imm64 = (rt.size < 8) ? (rt.is_unsigned ? (int64_t)(uint64_t)(uint32_t)rval : (int64_t)(int32_t)rval) : rval;
        if (is64 && (imm64 < -2147483648LL || imm64 > 2147483647LL)) return false;
        if (is64 && !lt.is_unsigned && lt.size < 8) a.movsxd_rr(RAX, RAX);
        int32_t imm32 = (int32_t)imm64;
        if (op == TK_PLUS) {
            if (is64) a.add_ri64(RAX, imm32); else { a.add_ri32(RAX, imm32); if (!is_u) a.movsxd_rr(RAX, RAX); }
            out_tid = ctid; return true;
        }
        if (op == TK_MINUS) {
            if (is64) a.sub_ri64(RAX, imm32); else { a.sub_ri32(RAX, imm32); if (!is_u) a.movsxd_rr(RAX, RAX); }
            out_tid = ctid; return true;
        }
        if (op == TK_STAR) {
            a.imul_rri64(RAX, RAX, imm32);
            if (!is64) { if (is_u) a.mov_rr32(RAX, RAX); else a.movsxd_rr(RAX, RAX); }
            out_tid = ctid; return true;
        }
        if (op == TK_AMP) {
            if (is64) a.and_ri64(RAX, imm32); else { a.and_ri32(RAX, imm32); if (!is_u) a.movsxd_rr(RAX, RAX); }
            out_tid = ctid; return true;
        }
        if (op == TK_PIPE) {
            if (is64) a.or_ri64(RAX, imm32); else { a.or_ri32(RAX, imm32); if (!is_u) a.movsxd_rr(RAX, RAX); }
            out_tid = ctid; return true;
        }
        if (op == TK_CARET) {
            if (is64) a.xor_ri64(RAX, imm32); else { a.xor_ri32(RAX, imm32); if (!is_u) a.movsxd_rr(RAX, RAX); }
            out_tid = ctid; return true;
        }
        if (is64) a.cmp_ri64(RAX, imm32); else a.cmp_ri32(RAX, imm32);
        uint8_t cc = CC_E;
        if (op == TK_EQ) cc = CC_E;
        else if (op == TK_NE) cc = CC_NE;
        else if (op == TK_LT) cc = is_u ? CC_B  : CC_L;
        else if (op == TK_LE) cc = is_u ? CC_BE : CC_LE;
        else if (op == TK_GT) cc = is_u ? CC_A  : CC_G;
        else if (op == TK_GE) cc = is_u ? CC_AE : CC_GE;
        a.setcc(cc, RAX);
        out_tid = TID_I32;
        return true;
    }

    // Shared compact integer binary op emitter (+, -, *, <<, >>, &, |, ^, ==, !=, <, <=, >, >=)
    __device__ __forceinline__ uint32_t emit_binary_op_fast(uint8_t op, uint32_t ltid, uint32_t rtid) {
        const TypeRec& lt = env->types[ltid];
        const TypeRec& rt = env->types[rtid];
        if (ty_is_int(lt) && ty_is_int(rt)) {
            if (op == TK_SHL || op == TK_SHR) {
                uint32_t pt = ty_int_promote(*env, ltid);
                a.mov_rr64(RDX, RAX);
                a.mov_rr64(RAX, RCX);
                emit_cast(ltid, pt);
                a.mov_rr64(RCX, RDX);
                bool is64 = (env->types[pt].size == 8);
                bool is_u = env->types[pt].is_unsigned != 0;
                if (op == TK_SHL) { if (is64) a.shl_cl64(RAX); else a.shl_cl32(RAX); }
                else {
                    if (is64) { if (is_u) a.shr_cl64(RAX); else a.sar_cl64(RAX); }
                    else { if (is_u) a.shr_cl32(RAX); else a.sar_cl32(RAX); }
                }
                if (!is64 && !is_u) a.movsxd_rr(RAX, RAX);
                return pt;
            }
            if (op == TK_PLUS || op == TK_MINUS || op == TK_STAR || op == TK_AMP || op == TK_CARET || op == TK_PIPE ||
                (op >= TK_LT && op <= TK_NE)) {
                uint32_t ctid = ty_usual_arith(*env, ltid, rtid);
                bool is64 = (env->types[ctid].size == 8);
                bool is_u = env->types[ctid].is_unsigned != 0;
                if (is64) {
                    if (!lt.is_unsigned && lt.size < 8) a.movsxd_rr(RCX, RCX);
                    if (!rt.is_unsigned && rt.size < 8) a.movsxd_rr(RAX, RAX);
                }
                if (op == TK_PLUS) {
                    if (is64) a.add_rr64(RAX, RCX); else { a.add_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                    return ctid;
                }
                if (op == TK_MINUS) {
                    if (is64) { a.sub_rr64(RCX, RAX); a.mov_rr64(RAX, RCX); }
                    else { a.sub_rr32(RCX, RAX); a.mov_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                    return ctid;
                }
                if (op == TK_STAR) {
                    if (is64) a.imul_rr64(RAX, RCX); else { a.imul_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                    return ctid;
                }
                if (op == TK_AMP) {
                    if (is64) a.and_rr64(RAX, RCX); else { a.and_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                    return ctid;
                }
                if (op == TK_CARET) {
                    if (is64) a.xor_rr64(RAX, RCX); else { a.xor_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                    return ctid;
                }
                if (op == TK_PIPE) {
                    if (is64) a.or_rr64(RAX, RCX); else { a.or_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                    return ctid;
                }
                if (is64) a.cmp_rr64(RCX, RAX); else a.cmp_rr32(RCX, RAX);
                uint8_t cc = CC_E;
                if (op == TK_EQ) cc = CC_E;
                else if (op == TK_NE) cc = CC_NE;
                else if (op == TK_LT) cc = is_u ? CC_B  : CC_L;
                else if (op == TK_LE) cc = is_u ? CC_BE : CC_LE;
                else if (op == TK_GT) cc = is_u ? CC_A  : CC_G;
                else if (op == TK_GE) cc = is_u ? CC_AE : CC_GE;
                a.setcc(cc, RAX);
                return TID_I32;
            }
        }
        return emit_binary_op(op, ltid, rtid);
    }

    __device__ __noinline__ bool try_emit_binary_op_imm_ni(uint8_t op, uint32_t ltid, int64_t rval, uint32_t rtid, uint32_t& out_tid) {
        if (bf_op(ltid, rtid)) return false;
        return try_emit_binary_op_imm(op, ltid, rval, rtid, out_tid);
    }
    __device__ __noinline__ uint32_t emit_binary_op_fast_ni(uint8_t op, uint32_t ltid, uint32_t rtid) {
        if (bf_op(ltid, rtid)) return emit_bf_op(op, ltid, rtid);
        return emit_binary_op_fast(op, ltid, rtid);
    }

    // Outlined Fast-Path C helper for `arr_or_ptr[imm | local | local +/- imm]` (keeps gen_binop compact in L1I!)
    __device__ __noinline__ bool try_gen_binop_arr_leaf(ExprVal& out_lhs) {
        uint32_t rb = __ldg(cur.ts->d_match + cur.pos + 1u);
        if (rb == UINT32_MAX || rb >= cur.end || (rb != cur.pos + 3u && rb != cur.pos + 5u)) return false;
        uint8_t ka = (rb + 1u < cur.end) ? __ldg(cur.kinds + rb + 1u) : TK_EOF;
        if (ka == TK_LBRACK || ka == TK_DOT || ka == TK_ARROW || ka == TK_LPAREN || ka == TK_INC || ka == TK_DEC) return false;
        uint8_t base_kind = 0; // 1=local_arr, 2=local_ptr, 3=global_arr
        int32_t base_slot = 0;
        uint32_t base_sid = 0, base_tid = 0;
        int32_t li = find_local(cur.tok_val(), cur.tok_str(), cur.tok_len());
        if (li >= 0) {
            if (sc->locals[li].kind == 0) {
                base_tid = sc->locals[li].type_id;
                uint8_t bk = env->types[base_tid].kind;
                if (bk == TY_ARRAY) { base_kind = 1; base_slot = sc->locals[li].rbp_off; }
                else if (bk == TY_PTR) { base_kind = 2; base_slot = sc->locals[li].rbp_off; }
            }
        } else {
            int32_t sid = find_global_sym_cached(cur.tok_val(), cur.tok_str(), cur.tok_len());
            if (sid >= 0 && env->syms[sid].kind == SYM_VAR && env->types[env->syms[sid].type_id].kind == TY_ARRAY) {
                base_kind = 3; base_sid = (uint32_t)sid; base_tid = env->syms[sid].type_id;
            }
        }
        if (base_kind == 0) return false;
        uint32_t elem_tid = env->types[base_tid].base;
        const TypeRec& et = env->types[elem_tid];
        if (ty_is_agg(et) || et.kind == TY_ARRAY || et.kind == TY_VA_LIST ||
            et.kind == TY_FUNC || et.kind == TY_VOID || et.size == 0) return false;
        uint32_t esz = et.size;
        uint8_t new_as = (base_kind == 2) ? et.addr_space : (env->types[base_tid].addr_space ? env->types[base_tid].addr_space : et.addr_space);
        uint32_t p_i = cur.pos + 2u;
        uint8_t k_i = __ldg(cur.kinds + p_i);
        bool handled_arr = false;
        // (the counter of a loop that is written out is a literal: `v[i]`, `v[i + 1]`, `v[i - 1]`)
        int64_t uc = 0;
        bool uc_ok = (k_i == TK_IDENT) && unr_const(p_i, uc);
        if (uc_ok && rb == cur.pos + 5u) {
            const uint8_t o1 = __ldg(cur.kinds + p_i + 1u);
            if ((o1 == TK_PLUS || o1 == TK_MINUS) && __ldg(cur.kinds + p_i + 2u) == TK_INT && __ldg(cur.vals + p_i + 2u) <= 0xFFFFFull)
                uc += (o1 == TK_PLUS) ? (int64_t)__ldg(cur.vals + p_i + 2u) : -(int64_t)__ldg(cur.vals + p_i + 2u);
            else uc_ok = false;
        }
        if (uc_ok && uc < 0) uc_ok = false;
        if ((rb == cur.pos + 3u && k_i == TK_INT) || uc_ok) {
            uint64_t ic = uc_ok ? (uint64_t)uc : __ldg(cur.vals + p_i);
            if (ic <= 0x100000ULL) {
                int64_t boff = (int64_t)ic * (int64_t)esz;
                if (boff <= 0x7FFFFFFFLL) {
                    if (base_kind == 1 && !new_as && (ka < TK_ASSIGN || ka > TK_OR_ASSIGN)) {
                        emit_load(elem_tid, RBP, base_slot + (int32_t)boff);
                    } else {
                        if (base_kind == 1) a.lea(RAX, RBP, base_slot, env->types[base_tid].size ? env->types[base_tid].size : 8u);
                        else if (base_kind == 2) a.mov_rm64(RAX, RBP, base_slot);
                        else emit_sym_addr(RAX, base_sid);
                        if (boff != 0) a.add_ri64(RAX, (int32_t)boff);
                        emit_load(elem_tid, RAX, 0, new_as, new_as ? 0u : fx_acc(elem_tid, FXA_TYPED));
                    }
                    handled_arr = true;
                }
            }
        } else if (k_i == TK_IDENT) {
            bool ok_idx = (rb == cur.pos + 3u);
            uint8_t op_i = 0; uint64_t dval = 0;
            if (!ok_idx && rb == cur.pos + 5u) {
                op_i = __ldg(cur.kinds + p_i + 1u);
                if ((op_i == TK_PLUS || op_i == TK_MINUS) && __ldg(cur.kinds + p_i + 2u) == TK_INT) {
                    dval = __ldg(cur.vals + p_i + 2u);
                    if (dval <= 0x7FFFFFFFULL) ok_idx = true;
                }
            }
            if (ok_idx) {
                int32_t ili = find_local(__ldg(cur.vals + p_i), cur.src + __ldg(cur.offs + p_i), __ldg(cur.lens + p_i));
                if (ili >= 0 && sc->locals[ili].kind == 0) {
                    uint32_t itid = sc->locals[ili].type_id;
                    const TypeRec& it = env->types[itid];
                    if (ty_is_int(it) && (op_i == 0 || !it.is_unsigned || it.size == 8)) {
                        emit_load(itid, RBP, sc->locals[ili].rbp_off);
                        if (op_i != 0 && dval != 0) {
                            if (op_i == TK_PLUS) a.add_ri64(RAX, (int32_t)dval);
                            else a.sub_ri64(RAX, (int32_t)dval);
                        }
                        if (esz == 8u) a.shl_i64(RAX, 3);
                        else if (esz == 4u) a.shl_i64(RAX, 2);
                        else if (esz == 2u) a.shl_i64(RAX, 1);
                        else if (esz > 1u) a.imul_rri64(RAX, RAX, (int32_t)esz);
                        if (base_kind == 1) a.lea(RCX, RBP, base_slot, env->types[base_tid].size ? env->types[base_tid].size : 8u);
                        else if (base_kind == 2) a.mov_rm64(RCX, RBP, base_slot);
                        else emit_sym_addr(RCX, base_sid);
                        a.add_rr64(RAX, RCX);
                        emit_load(elem_tid, RAX, 0, new_as, new_as ? 0u : fx_acc(elem_tid, FXA_TYPED));
                        handled_arr = true;
                    }
                }
            }
        }
        if (handled_arr) {
            cur.pos = rb + 1u;
            out_lhs = {elem_tid, true, 0, 0, new_as, FXA_TYPED};
            return true;
        }
        return false;
    }

    __device__ __noinline__ void skip_logical_rhs(uint8_t stop_op) {
        // Skip tokens of an unevaluated `0 && rhs` or `1 || rhs` operand using O(1) d_match jumps!
        const uint32_t* dm = cur.ts->d_match;
        int pd = 0, bd = 0, sd = 0;
        while (cur.pos < cur.end) {
            uint8_t k = cur.kind();
            if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                if (dm) { uint32_t m = __ldg(dm + cur.pos); if (m != UINT32_MAX && m < cur.end) { cur.pos = m + 1; continue; } }
                if (k == TK_LPAREN) pd++; else if (k == TK_LBRACE) bd++; else sd++;
                cur.pos++; continue;
            }
            if (k == TK_RPAREN) { if (pd == 0) break; pd--; cur.pos++; continue; }
            if (k == TK_RBRACE) { if (bd == 0) break; bd--; cur.pos++; continue; }
            if (k == TK_RBRACK) { if (sd == 0) break; sd--; cur.pos++; continue; }
            if (pd == 0 && bd == 0 && sd == 0) {
                if (k == TK_COMMA || k == TK_SEMI || k == TK_COLON || k == TK_QUEST ||
                    (k >= TK_ASSIGN && k <= TK_OR_ASSIGN) || k == TK_LOR ||
                    (stop_op == TK_LAND && k == TK_LAND)) {
                    break;
                }
            }
            cur.pos++;
        }
    }

    // ---- core1: a rotate written as two shifts of the same operand ----
    // `(X >> a) | (X << b)` with a + b == 32 (X unsigned int) or 64 (X unsigned long), in either order,
    // joined by | ^ or +, where X is the same side-effect-free token sequence twice: what a ROTR(x, n)
    // macro expands to. opt2 finds the pattern when both copies of X end up as the same register value;
    // when X is a memory operand (`W[t - 15]`, `ctx->h[2]`) they are two loads and it cannot. Here X is
    // evaluated once and rotated. The right-shift side may carry mbedTLS's `& 0xFFFFFFFF`.
    // The cursor is on the `(` of the first shift. On success the whole `( .. ) op ( .. )` is consumed.
    // min_prec / pend_prec / pend_op: what gen_binop is in the middle of (the idiom is only taken as one
    // operand where C's grouping of the surrounding operators allows that).
    __device__ __noinline__ bool c1_try_rotate(ExprVal& out, int depth, int min_prec, int pend_prec, uint8_t pend_op) {
        const uint32_t* dm = cur.ts->d_match;
        const uint32_t lp = cur.pos;
        const uint32_t rp = __ldg(dm + lp);
        if (rp == UINT32_MAX || rp + 3u >= cur.end || rp <= lp + 3u) return false;
        const uint8_t jop = __ldg(cur.kinds + rp + 1u);
        if ((jop != TK_PIPE && jop != TK_CARET && jop != TK_PLUS) || __ldg(cur.kinds + rp + 2u) != TK_LPAREN) return false;
        const uint32_t rp2 = __ldg(dm + rp + 2u);
        if (rp2 == UINT32_MAX || rp2 >= cur.end || rp2 <= rp + 5u || rp2 - lp > 160u) return false;
        const int jprec = binop_prec_of(jop);
        if (jprec < min_prec || !(pend_prec < jprec || (pend_prec == jprec && pend_op == jop))) return false;
        const uint8_t nk = (rp2 + 1u < cur.end) ? __ldg(cur.kinds + rp2 + 1u) : (uint8_t)TK_EOF;
        if (nk == TK_LBRACK || nk == TK_DOT || nk == TK_ARROW || nk == TK_LPAREN || nk == TK_INC || nk == TK_DEC ||
            binop_prec_of(nk) > jprec) return false;
        // one side: [gs, ge) = X shift constant. Finds the last top-level shift operator.
        auto split = [&](uint32_t gs, uint32_t ge, uint32_t& xs, uint32_t& xe, int64_t& cnt, bool& right) -> bool {
            while (ge > gs + 2u && __ldg(cur.kinds + gs) == TK_LPAREN && __ldg(dm + gs) == ge - 1u) { gs++; ge--; }
            uint32_t sh = UINT32_MAX;
            for (uint32_t p = gs; p < ge; p++) {
                const uint8_t k = __ldg(cur.kinds + p);
                if (k == TK_LPAREN || k == TK_LBRACK) { const uint32_t m = __ldg(dm + p); if (m == UINT32_MAX || m >= ge) return false; p = m; continue; }
                if (k == TK_SHL || k == TK_SHR) { sh = p; continue; }
                const int pr = binop_prec_of(k);
                if ((pr != 0 && pr < 8) || k == TK_QUEST || k == TK_COLON || k == TK_COMMA || (k >= TK_ASSIGN && k <= TK_OR_ASSIGN)) {
                    // (a lower operator at top level is fine only on the X side of a parenthesized X)
                    return false;
                }
            }
            if (sh == UINT32_MAX || sh == gs || sh + 1u >= ge) return false;
            if (try_eval_fast_const(sh + 1u, ge, cnt) != 1) return false;
            right = (__ldg(cur.kinds + sh) == TK_SHR);
            xs = gs; xe = sh;
            return true;
        };
        uint32_t as = 0, ae = 0, bs = 0, be = 0; int64_t ca = 0, cb = 0; bool ra = false, rb_ = false;
        if (!split(lp + 1u, rp, as, ae, ca, ra) || !split(rp + 3u, rp2, bs, be, cb, rb_)) return false;
        if (ra == rb_ || ca <= 0 || cb <= 0 || (ca + cb != 32 && ca + cb != 64)) return false;
        // r = the right-shift side, l = the left-shift side
        uint32_t rs = ra ? as : bs, re = ra ? ae : be, ls = ra ? bs : as, le = ra ? be : ae;
        const int64_t cl = ra ? cb : ca;
        auto peel = [&](uint32_t& a0, uint32_t& a1) {
            while (a1 > a0 + 2u && __ldg(cur.kinds + a0) == TK_LPAREN && __ldg(dm + a0) == a1 - 1u) { a0++; a1--; }
        };
        peel(rs, re); peel(ls, le);
        bool masked = false;
        if (re > rs + 2u && __ldg(cur.kinds + re - 1u) == TK_INT && __ldg(cur.vals + re - 1u) == 0xFFFFFFFFull &&
            __ldg(cur.kinds + re - 2u) == TK_AMP) {
            // `Y & 0xFFFFFFFF`: Y is one parenthesized operand or one identifier
            uint32_t ys = rs, ye = re - 2u;
            const bool one = (ye == ys + 1u && __ldg(cur.kinds + ys) == TK_IDENT) ||
                             (ye > ys + 2u && __ldg(cur.kinds + ys) == TK_LPAREN && __ldg(dm + ys) == ye - 1u);
            if (!one) return false;
            rs = ys; re = ye; masked = true;
            peel(rs, re);
        }
        if (re - rs != le - ls || le == ls || le - ls > 40u) return false;
        for (uint32_t q = 0; q < le - ls; q++) {
            const uint8_t k = __ldg(cur.kinds + ls + q);
            if (k != __ldg(cur.kinds + rs + q)) return false;
            switch (k) {
                case TK_IDENT:
                    if (__ldg(cur.vals + ls + q) != __ldg(cur.vals + rs + q) || __ldg(cur.lens + ls + q) != __ldg(cur.lens + rs + q)) return false;
                    // a call would have side effects
                    if (ls + q + 1u < le && __ldg(cur.kinds + ls + q + 1u) == TK_LPAREN) return false;
                    break;
                case TK_INT:
                    if (__ldg(cur.vals + ls + q) != __ldg(cur.vals + rs + q)) return false;
                    break;
                case TK_LPAREN:
                    // no call through a parenthesized or subscripted callee, no cast: `(` only groups, so what
                    // stands in front of it must not be an operand end and what follows must not be a type
                    if (q > 0u) { const uint8_t pk = __ldg(cur.kinds + ls + q - 1u); if (pk == TK_RPAREN || pk == TK_RBRACK || pk == TK_IDENT) return false; }
                    { const uint8_t fk = __ldg(cur.kinds + ls + q + 1u); if (fk != TK_IDENT && fk != TK_INT && fk != TK_LPAREN && fk != TK_STAR && fk != TK_MINUS) return false; }
                    break;
                case TK_RPAREN: case TK_LBRACK: case TK_RBRACK: case TK_DOT: case TK_ARROW:
                case TK_PLUS: case TK_MINUS: case TK_STAR:
                    break;
                default: return false;
            }
        }
        // a parenthesized identifier followed by `(` .. is excluded above; an identifier that names a type
        // (a cast `(T)x`) cannot be told apart cheaply: take only names that are locals or global variables
        for (uint32_t q = ls; q < le; q++) {
            if (__ldg(cur.kinds + q) != TK_IDENT) continue;
            if (q > ls && (__ldg(cur.kinds + q - 1u) == TK_DOT || __ldg(cur.kinds + q - 1u) == TK_ARROW)) continue;   // a member name
            const int32_t li = find_local(__ldg(cur.vals + q), cur.src + __ldg(cur.offs + q), __ldg(cur.lens + q));
            if (li >= 0) { if (sc->locals[li].kind == 2) return false; continue; }
            const int32_t sid = find_global_sym_cached(__ldg(cur.vals + q), cur.src + __ldg(cur.offs + q), __ldg(cur.lens + q));
            if (sid < 0 || env->syms[sid].kind != SYM_VAR) return false;
        }
        // evaluate X once; its type decides
        const uint32_t sv_ir = a.pos, sv_rel = a.num_relocs, sv_end = cur.end, sv_la = ((num_labels & 0xFFFFu) << 16) ^ (asm_seq & 0xFFFFu);
        const bool sv_ovf = a.overflow;
        cur.pos = ls; cur.end = le;
        ExprVal xv = gen_expr(depth + 1);
        const bool whole = (cur.pos == le);
        cur.end = sv_end;
        const uint32_t xt = ty_decay(*env, xv.type_id);
        const uint8_t xk = env->types[xt].kind;
        const bool ok32 = (xk == TY_U32 && ca + cb == 32), ok64 = (xk == TY_U64 && ca + cb == 64 && !masked);
        if (!whole || !(ok32 || ok64) || (((num_labels & 0xFFFFu) << 16) ^ (asm_seq & 0xFFFFu)) != sv_la) {
            a.pos = sv_ir; a.num_relocs = sv_rel; a.overflow = sv_ovf;
            cur.pos = lp;
            return false;
        }
        if (ok32) a.rol32_i(RAX, (uint8_t)cl); else a.rol64_i(RAX, (uint8_t)cl);
        cur.pos = rp2 + 1u;
        out = {xt, false, 0, 0};
        return true;
    }


    // ---- cgfix: a big-endian or little-endian load written byte by byte ----
    // `((uint32_t)p[i] << 24) | ((uint32_t)p[i + 1] << 16) | ((uint32_t)p[i + 2] << 8) | ((uint32_t)p[i + 3])`
    // and its little-endian and 8-byte relatives: four or eight parenthesized terms joined by | + or ^,
    // each `[(cast)] BASE[INDEX [+ k]] [<< s]`, with the same side-effect-free BASE and INDEX tokens in
    // every term (what a GET_UINT32_BE(data, offset) macro expands to), the offsets k consecutive and the
    // shifts the matching multiples of 8. Becomes one load of the lowest address and, for big-endian
    // order, a bswap. (With a target table: movbe where the CPU has it; the field is `movbe`.)
    // The elements must be `unsigned char` read by a plain zero-extending load, every term shifted by 24
    // or more must be cast to an unsigned type wide enough (otherwise the term is an int that may come
    // out negative, and the whole is not the 32-bit load), and at least one term must carry the cast
    // that gives the result its type.
    // Not with -mcmodel=kernel, and not when something volatile is named in the operand (fx_plain): four
    // byte reads of a device register are not one 32-bit read.
    // Cursor on the `(` of the first term; on success all terms are consumed. min_prec / pend_prec /
    // pend_op as for c1_try_rotate.
    // Are the tokens [a0, a1) free of side effects (names of variables, members, constants, + - *,
    // grouping parentheses, subscripts; no call, no cast, no assignment) and equal to [b0, b1)?
    __device__ __noinline__ bool cg_pure_tokens_eq(uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) const {
        if (a1 - a0 != b1 - b0 || a1 - a0 > 48u) return false;
        for (uint32_t q = 0; q < a1 - a0; q++) {
            const uint8_t k = __ldg(cur.kinds + a0 + q);
            if (k != __ldg(cur.kinds + b0 + q)) return false;
            switch (k) {
                case TK_IDENT: {
                    if (__ldg(cur.vals + a0 + q) != __ldg(cur.vals + b0 + q) || __ldg(cur.lens + a0 + q) != __ldg(cur.lens + b0 + q)) return false;
                    if (a0 + q + 1u < a1 && __ldg(cur.kinds + a0 + q + 1u) == TK_LPAREN) return false;     // a call
                    if (q > 0u && (__ldg(cur.kinds + a0 + q - 1u) == TK_DOT || __ldg(cur.kinds + a0 + q - 1u) == TK_ARROW)) break;   // a member name
                    const int32_t li = find_local(__ldg(cur.vals + a0 + q), cur.src + __ldg(cur.offs + a0 + q), __ldg(cur.lens + a0 + q));
                    if (li >= 0) { if (sc->locals[li].kind == 2) return false; break; }                   // a typedef name: a cast
                    const int32_t sid = find_global_sym_cached(__ldg(cur.vals + a0 + q), cur.src + __ldg(cur.offs + a0 + q), __ldg(cur.lens + a0 + q));
                    if (sid < 0 || env->syms[sid].kind != SYM_VAR) return false;
                    break;
                }
                case TK_INT:
                    if (__ldg(cur.vals + a0 + q) != __ldg(cur.vals + b0 + q)) return false;
                    break;
                case TK_LPAREN:
                    if (q > 0u) { const uint8_t pk = __ldg(cur.kinds + a0 + q - 1u); if (pk == TK_RPAREN || pk == TK_RBRACK || pk == TK_IDENT) return false; }
                    { const uint8_t fk = (a0 + q + 1u < a1) ? __ldg(cur.kinds + a0 + q + 1u) : (uint8_t)TK_EOF;
                      if (fk != TK_IDENT && fk != TK_INT && fk != TK_LPAREN && fk != TK_STAR && fk != TK_MINUS) return false; }
                    break;
                case TK_RPAREN: case TK_LBRACK: case TK_RBRACK: case TK_DOT: case TK_ARROW:
                case TK_PLUS: case TK_MINUS: case TK_STAR:
                    break;
                default: return false;
            }
        }
        return true;
    }
    struct CgByteTerm { uint32_t es, ee, bs, be, is, ie; int64_t k, sh; uint8_t cast; };   // cast: 0 none, 4 / 8 = unsigned of that size
    // One term, tokens [gs, ge): fills t. False when it is not `[(cast)] BASE[INDEX [+ k]] [<< s]`.
    __device__ __noinline__ bool cg_byte_term(uint32_t gs, uint32_t ge, CgByteTerm& t, int depth) {
        const uint32_t* dm = cur.ts->d_match;
        while (ge > gs + 2u && __ldg(cur.kinds + gs) == TK_LPAREN && __ldg(dm + gs) == ge - 1u) { gs++; ge--; }
        t.cast = 0;
        if (__ldg(cur.kinds + gs) == TK_LPAREN) {
            TokCursor tp{cur.ts, gs + 1u, ge, cur.dscr};
            LocalTypedefTable lt_c = get_ltabs();
            if (is_type_start(tp, *env, &lt_c)) {
                const uint32_t ctid = parse_type_name(tp, *env, 0, &lt_c);
                if (!tp.match(TK_RPAREN) || ctid >= env->max_types) return false;
                const TypeRec& ct = env->types[ctid];
                if (!ty_is_int(ct) || !ct.is_unsigned || (ct.size != 4u && ct.size != 8u) || ct.kind == TY_BOOL) return false;
                t.cast = (uint8_t)ct.size;
                gs = tp.pos;
            }
        }
        if (gs + 4u > ge) return false;
        // top level: one operand of names, members, groups and subscripts, then optionally `<< constant`
        uint32_t sh = UINT32_MAX;
        for (uint32_t p = gs; p < ge; p++) {
            const uint8_t k = __ldg(cur.kinds + p);
            if (k == TK_LPAREN || k == TK_LBRACK) { const uint32_t m = __ldg(dm + p); if (m == UINT32_MAX || m >= ge || m <= p) return false; p = m; continue; }
            if (k == TK_SHL) { sh = p; break; }
            if (k != TK_IDENT && k != TK_DOT && k != TK_ARROW) return false;
        }
        t.sh = 0;
        if (sh != UINT32_MAX) {
            if (sh + 1u >= ge || try_eval_fast_const(sh + 1u, ge, t.sh) != 1) return false;
            if (t.sh < 0 || t.sh > 56 || (t.sh & 7)) return false;
        }
        uint32_t xs = gs, xe = (sh != UINT32_MAX) ? sh : ge;
        while (xe > xs + 2u && __ldg(cur.kinds + xs) == TK_LPAREN && __ldg(dm + xs) == xe - 1u) { xs++; xe--; }
        if (xe < xs + 4u || __ldg(cur.kinds + xe - 1u) != TK_RBRACK) return false;
        uint32_t lb = UINT32_MAX;
        for (uint32_t p = xs; p < xe; p++) {
            const uint8_t k = __ldg(cur.kinds + p);
            if (k == TK_LPAREN || k == TK_LBRACK) {
                const uint32_t m = __ldg(dm + p);
                if (m == UINT32_MAX || m >= xe || m <= p) return false;
                if (k == TK_LBRACK && m == xe - 1u) lb = p;
                p = m;
            }
        }
        if (lb == UINT32_MAX || lb == xs || lb + 2u > xe - 1u) return false;
        t.es = xs; t.ee = xe; t.bs = xs; t.be = lb;
        uint32_t is = lb + 1u, ie = xe - 1u;
        // (the `+ k` is looked for before any parentheses are peeled: `(3 * i + 1)` and `(3 * i + 1) + 1`
        //  are INDEX and INDEX + 1 with INDEX = `3 * i + 1`)
        t.k = 0;
        if (ie == is + 1u && __ldg(cur.kinds + is) == TK_INT) { t.k = (int64_t)__ldg(cur.vals + is); ie = is; }
        else if (ie >= is + 3u && __ldg(cur.kinds + ie - 1u) == TK_INT && __ldg(cur.kinds + ie - 2u) == TK_PLUS) {
            // `INDEX + k`: the + must be at the top level of the subscript and the last operator there
            bool top = true;
            for (uint32_t p = is; p < ie - 2u; p++) {
                const uint8_t k = __ldg(cur.kinds + p);
                if (k == TK_LPAREN || k == TK_LBRACK) { const uint32_t m = __ldg(dm + p); if (m == UINT32_MAX || m >= ie - 2u || m <= p) { top = false; break; } p = m; }
            }
            if (!top) return false;
            // (`a * b + k` and `a + b + k` group as (..) + k; `a - b + k` too; anything looser than + cannot stand here unparenthesized
            //  except shifts and comparisons, which cg_pure_tokens_eq refuses)
            t.k = (int64_t)__ldg(cur.vals + ie - 1u);
            ie -= 2u;
        }
        if (t.k < 0 || t.k > 0x3FFFFFFF) return false;
        while (ie > is + 2u && __ldg(cur.kinds + is) == TK_LPAREN && __ldg(dm + is) == ie - 1u) { is++; ie--; }
        t.is = is; t.ie = ie;
        return true;
    }
    __device__ __noinline__ bool cg_try_bytes_load(ExprVal& out, int depth, int min_prec, int pend_prec, uint8_t pend_op) {
#ifdef GPUCC_CG_NO_BYTES_LOAD
        return false;
#endif
        if (!cf_byte_loads(env->compile_flags)) return false;
        const uint32_t* dm = cur.ts->d_match;
        const uint32_t lp = cur.pos;
        CgByteTerm T[8];
        uint32_t nt = 0u, p = lp, endp = 0u;
        uint8_t jop = 0;
        // cheap rejection first: `( ... ) op (`
        {
            const uint32_t rp0 = __ldg(dm + lp);
            if (rp0 == UINT32_MAX || rp0 + 3u >= cur.end || rp0 <= lp + 4u) return false;
            jop = __ldg(cur.kinds + rp0 + 1u);
            if ((jop != TK_PIPE && jop != TK_CARET && jop != TK_PLUS) || __ldg(cur.kinds + rp0 + 2u) != TK_LPAREN) return false;
        }
        const int jprec = binop_prec_of(jop);
        if (jprec < min_prec || !(pend_prec < jprec || (pend_prec == jprec && pend_op == jop))) return false;
        while (true) {
            if (p >= cur.end || __ldg(cur.kinds + p) != TK_LPAREN) return false;
            const uint32_t rp = __ldg(dm + p);
            if (rp == UINT32_MAX || rp >= cur.end || rp <= p + 4u || rp - lp > 600u) return false;
            if (!cg_byte_term(p + 1u, rp, T[nt], depth)) return false;
            nt++;
            endp = rp + 1u;
            const uint8_t nk = (endp < cur.end) ? __ldg(cur.kinds + endp) : (uint8_t)TK_EOF;
            if (nk == jop) { if (nt >= 8u) return false; p = endp + 1u; continue; }
            if (nk == TK_LBRACK || nk == TK_DOT || nk == TK_ARROW || nk == TK_LPAREN || nk == TK_INC || nk == TK_DEC ||
                binop_prec_of(nk) > jprec) return false;
            break;
        }
        if (nt != 4u && nt != 8u) return false;
        // offsets consecutive, shifts matching, one order for all
        uint32_t lo = 0u;
        for (uint32_t i = 1; i < nt; i++) if (T[i].k < T[lo].k) lo = i;
        bool be = true, le = true, any4 = false, any8 = false;
        uint32_t seen = 0u;
        for (uint32_t i = 0; i < nt; i++) {
            const int64_t d = T[i].k - T[lo].k;
            if (d < 0 || d >= (int64_t)nt || ((seen >> d) & 1u)) return false;
            seen |= 1u << d;
            if (T[i].sh != 8 * d) le = false;
            if (T[i].sh != 8 * ((int64_t)nt - 1 - d)) be = false;
            // the value of the term must be the byte at its place, as an unsigned number
            if (T[i].cast == 0 && T[i].sh > 16) return false;
            if (T[i].cast == 4 && T[i].sh > 24) return false;
            if (T[i].cast == 4) any4 = true;
            if (T[i].cast == 8) any8 = true;
            if (i != lo && (!cg_pure_tokens_eq(T[lo].bs, T[lo].be, T[i].bs, T[i].be) ||
                            !cg_pure_tokens_eq(T[lo].is, T[lo].ie, T[i].is, T[i].ie))) return false;
        }
        if (be == le) return false;
        if (nt == 8u ? !any8 : !(any4 || any8)) return false;
        if (!cg_pure_tokens_eq(T[lo].bs, T[lo].be, T[lo].bs, T[lo].be) || !cg_pure_tokens_eq(T[lo].is, T[lo].ie, T[lo].is, T[lo].ie)) return false;
        // the element with the lowest address, evaluated as written; its byte load becomes the wide load
        const uint32_t sv_ir = a.pos, sv_rel = a.num_relocs, sv_end = cur.end, sv_la = ((num_labels & 0xFFFFu) << 16) ^ (asm_seq & 0xFFFFu);
        const bool sv_ovf = a.overflow;
        cur.pos = T[lo].es; cur.end = T[lo].ee;
        ExprVal xv = gen_expr(depth + 1);
        const bool whole = (cur.pos == T[lo].ee);
        cur.end = sv_end;
        const bool okv = whole && xv.is_lval && xv.bit_width == 0 && xv.addr_space == 0 && xv.type_id < env->max_types &&
                         env->types[xv.type_id].kind == TY_U8 && !a.overflow &&
                         (fx_plain || !(env->fx & FXE_RECORD)) &&    // nothing volatile named in it: four accesses may become one
                         (((num_labels & 0xFFFFu) << 16) ^ (asm_seq & 0xFFFFu)) == sv_la;
        if (!okv || !a.cg_pop_byte_load()) {
            a.pos = sv_ir; a.num_relocs = sv_rel; a.overflow = sv_ovf;
            cur.pos = lp;
            return false;
        }
        if (fx_plain) a.f_acc(IRF_C_ANY << IRF_CLS_SHIFT);
        if (nt == 4u) { a.mov_rm32(RAX, RAX, 0); if (be) a.bswap32(RAX); }
        else { a.mov_rm64(RAX, RAX, 0); if (be) a.bswap64(RAX); }
        cur.pos = endp;
        out = {(nt == 8u || any8) ? (uint32_t)TID_U64 : (uint32_t)TID_U32, false, 0, 0};
        return true;
    }

    struct BinFrame {
        uint8_t  kind;   // 0 = pending binary op (prec >= 3), 1 = opened non-cast '('
        uint8_t  op;     // kind==0: binary op
        uint8_t  prec;   // kind==0: operator precedence
        uint8_t  flags;  // kind==0: bit0=lfloat, bit1=lhs_in_imm; kind==1: saved a.overflow
        uint32_t u0;     // kind==0: decayed ltid;     kind==1: saved cur.end
        uint32_t u1;     // kind==0: push_ir_pos;      kind==1: outer_rp
        uint32_t u2;     // kind==0: after_push_pos;   kind==1: in_s
        uint32_t u3;     // kind==0: push_rel_s;       kind==1: ir_s
        int64_t  imm;    // kind==0: constant LHS val; kind==1: (save_la << 32) | rel_s
    };

    // Iterative non-recursive binary + parenthesized expression parser with direct imm/leaf emission & const folding!
    __device__ __noinline__ ExprVal gen_binop(int min_prec, int depth) {
        BinFrame stk[16];
        int sp = 0;
        uint32_t lhs_tok_s = cur.pos;
        uint32_t clause_tok_s = cur.pos;
        uint32_t lhs_ir_s  = a.pos;
        uint32_t lhs_rel_s = a.num_relocs;
        bool     lhs_ovf_s = a.overflow;
        int8_t   lhs_known_bool = -1;
        bool     has_runtime_lhs = false;
        bool     need_bool_norm  = false;

        ExprVal  lhs{TID_I32, false, 0, 0};
        bool     cur_is_imm = false;
        int64_t  cur_imm    = 0;
        uint32_t cur_imm_ir = 0;

    fetch_operand:
        while (true) {
            uint32_t next_p = 0, tid_f = 0;
            int64_t  iv_f = 0;
            int32_t  slot_f = 0;
            // core1: `(X >> a) | (X << b)` as one rotate of X
            if (cur.kind() == TK_LPAREN && cur.ts->d_match) {
                const bool c1_pend = (sp > 0 && stk[sp - 1].kind == 0);
                if (c1_try_rotate(lhs, depth, (sp > 0) ? 0 : min_prec, c1_pend ? (int)stk[sp - 1].prec : 0, c1_pend ? stk[sp - 1].op : (uint8_t)0)) {
                    cur_is_imm = false;
                    has_runtime_lhs = true;
                    break;
                }
                // cgfix: a big- or little-endian load written as shifts and ors of byte loads
                if (cg_try_bytes_load(lhs, depth, (sp > 0) ? 0 : min_prec, c1_pend ? (int)stk[sp - 1].prec : 0, c1_pend ? stk[sp - 1].op : (uint8_t)0)) {
                    cur_is_imm = false;
                    has_runtime_lhs = true;
                    break;
                }
            }
            if (try_peek_imm_leaf(next_p, iv_f, tid_f)) {
                cur_imm_ir = a.pos;
                a.mov_ri64(RAX, (uint64_t)iv_f);
                cur.pos = next_p;
                lhs = {tid_f, false, 0, 0};
                cur_is_imm = true;
                cur_imm = iv_f;
                break;
            }
            if (try_peek_local_scalar_leaf(next_p, slot_f, tid_f)) {
                emit_load(tid_f, RBP, slot_f);
                cur.pos = next_p;
                lhs = {tid_f, true, 0, 0};
                cur_is_imm = false;
                has_runtime_lhs = true;
                break;
            }
            // Fast-Path A: Unary `~`, `!`, `-`, `+` on immediate or local scalar leaf (e.g. `~(e)`, `-1`, `!x`!)
            {
                uint8_t uk = cur.kind();
                if (uk == TK_TILDE || uk == TK_BANG || uk == TK_MINUS || uk == TK_PLUS) {
                    uint32_t save_up = cur.pos;
                    cur.pos++;
                    if (try_peek_imm_leaf(next_p, iv_f, tid_f) && ty_is_int(env->types[tid_f])) {
                        uint32_t pt = ty_int_promote(*env, tid_f);
                        bool is64 = (env->types[pt].size == 8);
                        bool is_u = (env->types[pt].is_unsigned != 0);
                        int64_t rv = iv_f;
                        uint32_t rt_u = pt;
                        if (uk == TK_MINUS) {
                            rv = is64 ? (int64_t)(0ULL - (uint64_t)iv_f)
                                      : (is_u ? (int64_t)(uint32_t)(0u - (uint32_t)iv_f) : (int64_t)(int32_t)(0u - (uint32_t)iv_f));
                        } else if (uk == TK_TILDE) {
                            rv = is64 ? ~iv_f
                                      : (is_u ? (int64_t)(uint32_t)(~(uint32_t)iv_f) : (int64_t)(int32_t)(~(uint32_t)iv_f));
                        } else if (uk == TK_BANG) {
                            rv = (iv_f == 0) ? 1 : 0; rt_u = TID_I32;
                        }
                        cur_imm_ir = a.pos;
                        a.mov_ri64(RAX, (uint64_t)rv);
                        cur.pos = next_p;
                        lhs = {rt_u, false, 0, 0};
                        cur_is_imm = true;
                        cur_imm = rv;
                        break;
                    }
                    if (try_peek_local_scalar_leaf(next_p, slot_f, tid_f) &&
                        (ty_is_int(env->types[tid_f]) || (uk == TK_BANG && env->types[tid_f].kind == TY_PTR))) {
                        emit_load(tid_f, RBP, slot_f);
                        cur.pos = next_p;
                        if (uk == TK_BANG) {
                            a.test_rr64(RAX, RAX); a.setcc(CC_E, RAX);
                            lhs = {TID_I32, false, 0, 0};
                        } else {
                            uint32_t pt = ty_int_promote(*env, tid_f);
                            emit_cast(tid_f, pt);
                            bool is64 = (env->types[pt].size == 8);
                            bool is_u = (env->types[pt].is_unsigned != 0);
                            if (uk == TK_MINUS) { if (is64) a.neg64(RAX); else { a.neg32(RAX); if (!is_u) a.movsxd_rr(RAX, RAX); } }
                            else if (uk == TK_TILDE) { if (is64) a.not64(RAX); else { a.not32(RAX); if (!is_u) a.movsxd_rr(RAX, RAX); } }
                            lhs = {pt, false, 0, 0};
                        }
                        cur_is_imm = false;
                        has_runtime_lhs = true;
                        break;
                    }
                    cur.pos = save_up;
                }
            }
            // Fast-Path B: `local_ptr->field` & `local_struct.field` (0 ABI calls, zero-rewind compatible on `->`!)
            if (cur.kind() == TK_IDENT && (cur.kind(1) == TK_ARROW || cur.kind(1) == TK_DOT) && cur.kind(2) == TK_IDENT) {
                bool is_arr = (cur.kind(1) == TK_ARROW);
                uint8_t k3 = cur.kind(3);
                if (k3 != TK_LBRACK && k3 != TK_DOT && k3 != TK_ARROW && k3 != TK_LPAREN && k3 != TK_INC && k3 != TK_DEC &&
                    (is_arr || k3 < TK_ASSIGN || k3 > TK_OR_ASSIGN)) {
                    int32_t li = find_local(cur.tok_val(), cur.tok_str(), cur.tok_len());
                    if (li >= 0 && sc->locals[li].kind == 0) {
                        uint32_t btid = sc->locals[li].type_id;
                        uint32_t stid = UINT32_MAX;
                        if (is_arr && env->types[btid].kind == TY_PTR) stid = env->types[btid].base;
                        else if (!is_arr && ty_is_agg(env->types[btid])) stid = btid;
                        if (stid != UINT32_MAX) {
                            FieldRec f{}; uint32_t ex = 0;
                            if (find_field_cached(stid, cur.tok_val(2), cur.tok_str(2), cur.tok_len(2), f, ex) &&
                                f.bit_width == 0 && f.type_id < env->max_types) {
                                const TypeRec& ft = env->types[f.type_id];
                                if (!ty_is_agg(ft) && ft.kind != TY_ARRAY && ft.kind != TY_VA_LIST &&
                                    ft.kind != TY_FUNC && ft.kind != TY_VOID) {
                                    uint32_t off = f.offset + ex;
                                    uint8_t new_as = is_arr ? env->types[stid].addr_space : 0;
                                    if (!new_as) new_as = ft.addr_space;
                                    const uint32_t fx_maf = fx_member(stid, f, FXA_TYPED);
                                    if (is_arr) {
                                        a.mov_rm64(RAX, RBP, sc->locals[li].rbp_off);
                                        if (off > 0) a.add_ri64(RAX, (int32_t)off);
                                        emit_load(f.type_id, RAX, 0, new_as, new_as ? 0u : fx_acc(f.type_id, fx_maf));
                                    } else {
                                        emit_load(f.type_id, RBP, sc->locals[li].rbp_off + (int32_t)off);
                                    }
                                    cur.pos += 3u;
                                    lhs = {f.type_id, true, 0, 0, new_as, fx_maf};
                                    cur_is_imm = false;
                                    has_runtime_lhs = true;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            // Fast-Path C (outlined): `arr_or_ptr[imm | local | local +/- imm]`
            if (cur.kind() == TK_IDENT && cur.kind(1) == TK_LBRACK && cur.ts->d_match) {
                if (try_gen_binop_arr_leaf(lhs)) {
                    cur_is_imm = false;
                    has_runtime_lhs = true;
                    break;
                }
            }
            // Fast-Path D: Direct global function call `foo(...)` from gen_binop (skips gen_unary + gen_postfix + gen_primary!)
            if (cur.kind() == TK_IDENT && cur.kind(1) == TK_LPAREN && cur.ts->d_match) {
                uint32_t rp = __ldg(cur.ts->d_match + cur.pos + 1u);
                if (rp != UINT32_MAX && rp < cur.end) {
                    uint8_t ka = (rp + 1u < cur.end) ? __ldg(cur.kinds + rp + 1u) : TK_EOF;
                    if (ka != TK_LBRACK && ka != TK_DOT && ka != TK_ARROW && ka != TK_LPAREN && ka != TK_INC && ka != TK_DEC) {
                        uint64_t fh = cur.tok_val();
                        const char* fnm = cur.tok_str();
                        uint32_t fnl = cur.tok_len();
                        if (find_local(fh, fnm, fnl) < 0) {
                            int32_t fsid = find_global_sym_cached(fh, fnm, fnl);
                            if (fsid >= 0 && env->syms[fsid].kind == SYM_FUNC) {
                                cur.pos++;
                                lhs = gen_call(env->syms[fsid].type_id, fsid, depth + 1);
                                cur_is_imm = false;
                                has_runtime_lhs = true;
                                break;
                            }
                        }
                    }
                }
            }
            if (cur.kind() == TK_LPAREN && cur.ts->d_match && sp < 15) {
                const uint32_t* dm = cur.ts->d_match;
                uint32_t outer_rp = __ldg(dm + cur.pos);
                if (outer_rp != UINT32_MAX && outer_rp < cur.end && outer_rp > cur.pos + 1u) {
                    uint8_t ka = (outer_rp + 1u < cur.end) ? __ldg(cur.kinds + outer_rp + 1u) : TK_EOF;
                    if (ka != TK_LBRACK && ka != TK_DOT && ka != TK_ARROW && ka != TK_LPAREN &&
                        ka != TK_INC && ka != TK_DEC && ka != TK_LBRACE) {
                        // O(1) Memo shortcut for pure compile-time boolean parenthesized expressions!
                        if (outer_rp > cur.pos + 16u) {
                            const ConstMemoEntry& m1 = sc->const_memo[memo_idx(cur.pos, outer_rp + 1u)];
                            if (m1.epoch == const_memo_epoch && m1.s == cur.pos && m1.e == outer_rp + 1u &&
                                m1.status == 1u && m1.is_bool_expr == 1u) {
                                cur_imm_ir = a.pos;
                                a.mov_ri32(RAX, (uint32_t)m1.val);
                                cur.pos = outer_rp + 1u;
                                lhs = {TID_I32, false, 0, 0};
                                cur_is_imm = true;
                                cur_imm = m1.val;
                                break;
                            }
                            const ConstMemoEntry& m2 = sc->const_memo[memo_idx(cur.pos + 1u, outer_rp)];
                            if (m2.epoch == const_memo_epoch && m2.s == cur.pos + 1u && m2.e == outer_rp &&
                                m2.status == 1u && m2.is_bool_expr == 1u) {
                                cur_imm_ir = a.pos;
                                a.mov_ri32(RAX, (uint32_t)m2.val);
                                cur.pos = outer_rp + 1u;
                                lhs = {TID_I32, false, 0, 0};
                                cur_is_imm = true;
                                cur_imm = m2.val;
                                break;
                            }
                        }
                        uint32_t in_s = cur.pos + 1u, in_e = outer_rp;
                        while (in_s + 1u < in_e && __ldg(cur.kinds + in_s) == TK_LPAREN && __ldg(dm + in_s) == in_e - 1u) {
                            in_s++; in_e--;
                        }
                        uint8_t ik = __ldg(cur.kinds + in_s);
                        bool def_expr = (ik == TK_LPAREN || ik == TK_INT || ik == TK_CHAR || ik == TK_MINUS ||
                                         ik == TK_PLUS || ik == TK_TILDE || ik == TK_BANG || ik == TK_STAR || ik == TK_AMP);
                        if (!def_expr && ik == TK_IDENT) {
                            int32_t li = find_local(__ldg(cur.vals + in_s), cur.src + __ldg(cur.offs + in_s), __ldg(cur.lens + in_s));
                            if (li >= 0 && sc->locals[li].kind != 2) def_expr = true;
                        }
                        if (def_expr) {
                            uint32_t save_la = ((num_labels & 0xFFFFu) << 16) ^ (asm_seq & 0xFFFFu);
                            int64_t packed = (int64_t)(((uint64_t)save_la << 32) | (uint64_t)a.num_relocs);
                            stk[sp++] = {1, 0, 0, a.overflow ? (uint8_t)1u : (uint8_t)0u,
                                         cur.end, outer_rp, in_s, a.pos, packed};
                            cur.pos = in_s;
                            cur.end = in_e;
                            continue;
                        }
                    }
                }
            }
            lhs = gen_unary(depth + 1);
            cur_is_imm = false;
            has_runtime_lhs = true;
            break;
        }

        while (true) {
            uint8_t op = (cur.pos < cur.end) ? cur.kind() : TK_EOF;
            int prec = binop_prec_of(op);
            if (lhs.bit_width && (prec > 0 || op == TK_QUEST || (sp > 0 && stk[sp - 1].kind == 0))) bf_promote(lhs);   // an operand (else it may be assigned to)

            // Step 2A: Reduce pending binary ops with precedence >= prec (or all if prec < 3)
            while (sp > 0 && stk[sp - 1].kind == 0 && (prec < 3 || stk[sp - 1].prec >= prec)) {
                const BinFrame& f = stk[--sp];
                uint32_t rtid = ty_decay(*env, lhs.type_id);
                bool lhs_in_imm = (f.flags & 2u) != 0;
                bool lfloat     = (f.flags & 1u) != 0;
                if (lhs_in_imm) {
                    int64_t fv = 0; uint32_t ftid = 0;
                    if (cur_is_imm && try_fold_int_const(f.op, f.u0, f.imm, rtid, cur_imm, fv, ftid)) {
                        a.pos = cur_imm_ir;
                        a.mov_ri64(RAX, (uint64_t)fv);
                        lhs = {ftid, false, 0, 0};
                        cur_imm = fv;
                        continue;
                    }
                    a.mov_ri64(RCX, (uint64_t)f.imm);
                } else {
                    uint32_t imm_res_tid = 0;
                    if (!lfloat && cur_is_imm && cur_imm_ir == f.u2 && a.num_relocs == f.u3 && !a.overflow) {
                        uint32_t save_p = a.pos;
                        a.pos = f.u1;
                        if (try_emit_binary_op_imm_ni(f.op, f.u0, cur_imm, rtid, imm_res_tid)) {
                            lhs = {imm_res_tid, false, 0, 0};
                            cur_is_imm = false;
                            has_runtime_lhs = true;
                            continue;
                        }
                        a.pos = save_p;
                    }
                    if (lfloat) { a.movsd_xm(XMM1, RSP, 0); a.add_ri64(RSP, 8); }
                    else a.pop(RCX);
                }
                uint32_t res_tid = emit_binary_op_fast_ni(f.op, f.u0, rtid);
                lhs = {res_tid, false, 0, 0};
                cur_is_imm = false;
                has_runtime_lhs = true;
            }

            // Step 2B: Close opened parenthesized frame `kind == 1`
            if (sp > 0 && stk[sp - 1].kind == 1) {
                if (cur.pos >= cur.end) {
                    const BinFrame& f = stk[--sp];
                    cur.end = f.u0;
                    cur.pos = f.u1 + 1u;
                    continue;
                }
                if (prec < 3) {
                    const BinFrame& f = stk[--sp];
                    uint32_t saved_end = f.u0;
                    uint32_t outer_rp  = f.u1;
                    uint32_t in_s      = f.u2;
                    uint32_t ir_s      = f.u3;
                    uint32_t rel_s     = (uint32_t)((uint64_t)f.imm & 0xFFFFFFFFULL);
                    uint32_t save_la   = (uint32_t)((uint64_t)f.imm >> 32);
                    uint32_t cur_la    = ((num_labels & 0xFFFFu) << 16) ^ (asm_seq & 0xFFFFu);
                    if (op == TK_QUEST) {
                        lhs = gen_cond_tail(lhs, in_s, ir_s, rel_s, f.flags != 0, depth);
                        while (cur.match(TK_COMMA)) lhs = gen_assign(depth + 1);
                    } else if (op == TK_COMMA) {
                        while (cur.match(TK_COMMA)) lhs = gen_assign(depth + 1);
                    } else if (cur_la == save_la) {
                        a.pos = ir_s; a.num_relocs = rel_s; a.overflow = (f.flags != 0);
                        cur.pos = in_s;
                        lhs = gen_expr(depth + 1);
                    } else {
                        while (cur.pos < cur.end && (cur.kind() == TK_LAND || cur.kind() == TK_LOR)) {
                            bool is_and = (cur.kind() == TK_LAND);
                            cur.pos++;
                            uint32_t j_sc = emit_branch_cond(ty_decay(*env, lhs.type_id), is_and, PROF_T_LHS);
                            branch_depth++;   // (may not run: nothing assigned in it becomes a known constant)
                            ExprVal rv = gen_binop(is_and ? 3 : 2, depth + 1);
                            branch_depth--;
                            uint32_t j_sc2 = emit_branch_cond(ty_decay(*env, rv.type_id), is_and, PROF_T_RHS);
                            a.mov_ri32(RAX, is_and ? 1 : 0);
                            uint32_t j_end = a.jmp_rel32();
                            a.patch_branch(j_sc, a.pos); a.patch_branch(j_sc2, a.pos);
                            a.mov_ri32(RAX, is_and ? 0 : 1);
                            a.patch_branch(j_end, a.pos);
                            lhs = {TID_I32, false, 0, 0};
                        }
                        if (cur.kind() == TK_QUEST) lhs = gen_cond_tail(lhs, in_s, ir_s, rel_s, f.flags != 0, depth);
                        while (cur.match(TK_COMMA)) lhs = gen_assign(depth + 1);
                    }
                    cur.end = saved_end;
                    cur.pos = outer_rp + 1u;
                    cur_is_imm = false;
                    has_runtime_lhs = true;
                    continue;
                }
            }

            // Step 2C: Top-level exit or `&&` / `||`
            if (sp == 0) {
                if (prec == 0 || prec < min_prec) break;
                if (op == TK_LAND) {
                    uint32_t lhs_tok_e = cur.pos;
                    cur.pos++;
                    uint32_t ltid = ty_decay(*env, lhs.type_id);
                    int64_t lcv = 0;
                    bool lknown = (lhs_known_bool >= 0);
                    if (lknown) lcv = lhs_known_bool;
                    else if (!has_runtime_lhs && cur_is_imm) { lcv = cur_imm; lknown = true; }
                    else if (!has_runtime_lhs && a.try_get_single_imm(lhs_ir_s, lcv)) lknown = true;
                    else if ((!has_runtime_lhs || is_kernel_model() || (lhs_tok_e - clause_tok_s <= 4u)) &&
                             if_cond_maybe_const(clause_tok_s, lhs_tok_e) &&
                             is_range_const_bool(clause_tok_s, lhs_tok_e, lcv)) lknown = true;
                    if (lknown && lcv == 0) {
                        if (!has_runtime_lhs) {
                            a.pos = lhs_ir_s; a.num_relocs = lhs_rel_s; a.overflow = lhs_ovf_s;
                            cur_imm_ir = a.pos;
                            a.mov_ri32(RAX, 0);
                            cur_is_imm = true; cur_imm = 0;
                        } else { a.mov_ri32(RAX, 0); cur_is_imm = false; }   // (RAX held the operand itself)
                        skip_logical_rhs(TK_LAND);
                        lhs = {TID_I32, false, 0, 0};
                        lhs_known_bool = 0;
                        need_bool_norm = false;
                        clause_tok_s = cur.pos;
                        continue;
                    }
                    if (lknown && lcv != 0 && !has_runtime_lhs) {
                        a.pos = lhs_ir_s; a.num_relocs = lhs_rel_s; a.overflow = lhs_ovf_s;
                        lhs_tok_s = cur.pos;
                        clause_tok_s = cur.pos;
                        lhs = gen_binop(prec + 1, depth + 1);
                        lhs_known_bool = -1;
                        cur_is_imm = false;
                        need_bool_norm = true;
                        continue;
                    }
                    lhs_known_bool = -1;
                    need_bool_norm = false;
                    uint32_t j_false = emit_branch_cond(ltid, true, PROF_T_LHS);
                    clause_tok_s = cur.pos;
                    branch_depth++;   // (may not run: nothing assigned in it becomes a known constant)
                    ExprVal rhs = gen_binop(prec + 1, depth + 1);
                    branch_depth--;
                    uint32_t j_false2 = emit_branch_cond(ty_decay(*env, rhs.type_id), true, PROF_T_RHS);
                    a.mov_ri32(RAX, 1);
                    uint32_t j_end = a.jmp_rel32();
                    a.patch_branch(j_false, a.pos);
                    a.patch_branch(j_false2, a.pos);
                    a.mov_ri32(RAX, 0);
                    a.patch_branch(j_end, a.pos);
                    lhs = {TID_I32, false, 0, 0};
                    cur_is_imm = false;
                    has_runtime_lhs = true;
                    continue;
                }
                if (op == TK_LOR) {
                    uint32_t lhs_tok_e = cur.pos;
                    cur.pos++;
                    uint32_t ltid = ty_decay(*env, lhs.type_id);
                    int64_t lcv = 0;
                    bool lknown = (lhs_known_bool >= 0);
                    if (lknown) lcv = lhs_known_bool;
                    else if (!has_runtime_lhs && cur_is_imm) { lcv = cur_imm; lknown = true; }
                    else if (!has_runtime_lhs && a.try_get_single_imm(lhs_ir_s, lcv)) lknown = true;
                    else if ((!has_runtime_lhs || is_kernel_model() || (lhs_tok_e - clause_tok_s <= 4u)) &&
                             if_cond_maybe_const(clause_tok_s, lhs_tok_e) &&
                             is_range_const_bool(clause_tok_s, lhs_tok_e, lcv)) lknown = true;
                    if (lknown && lcv != 0) {
                        if (!has_runtime_lhs) {
                            a.pos = lhs_ir_s; a.num_relocs = lhs_rel_s; a.overflow = lhs_ovf_s;
                            cur_imm_ir = a.pos;
                            a.mov_ri32(RAX, 1);
                            cur_is_imm = true; cur_imm = 1;
                        } else { a.mov_ri32(RAX, 1); cur_is_imm = false; }
                        skip_logical_rhs(TK_LOR);
                        lhs = {TID_I32, false, 0, 0};
                        lhs_known_bool = 1;
                        need_bool_norm = false;
                        clause_tok_s = cur.pos;
                        continue;
                    }
                    if (lknown && lcv == 0 && !has_runtime_lhs) {
                        a.pos = lhs_ir_s; a.num_relocs = lhs_rel_s; a.overflow = lhs_ovf_s;
                        lhs_tok_s = cur.pos;
                        clause_tok_s = cur.pos;
                        lhs = gen_binop(prec + 1, depth + 1);
                        lhs_known_bool = -1;
                        cur_is_imm = false;
                        need_bool_norm = true;
                        continue;
                    }
                    lhs_known_bool = -1;
                    need_bool_norm = false;
                    uint32_t j_true = emit_branch_cond(ltid, false, PROF_T_LHS);
                    clause_tok_s = cur.pos;
                    branch_depth++;   // (may not run: nothing assigned in it becomes a known constant)
                    ExprVal rhs = gen_binop(prec + 1, depth + 1);
                    branch_depth--;
                    uint32_t j_true2 = emit_branch_cond(ty_decay(*env, rhs.type_id), false, PROF_T_RHS);
                    a.mov_ri32(RAX, 0);
                    uint32_t j_end = a.jmp_rel32();
                    a.patch_branch(j_true, a.pos);
                    a.patch_branch(j_true2, a.pos);
                    a.mov_ri32(RAX, 1);
                    a.patch_branch(j_end, a.pos);
                    lhs = {TID_I32, false, 0, 0};
                    cur_is_imm = false;
                    has_runtime_lhs = true;
                    continue;
                }
                lhs_known_bool = -1;
                need_bool_norm = false;
            }

            // Binary operator with prec >= 3
            cur.pos++;
            uint32_t ltid = ty_decay(*env, lhs.type_id);

            // Fast-Path 1: Direct Immediate-RHS leaf with next_prec <= prec (ZERO PUSH/POP!)
            {
                uint32_t imm_next = 0, rtid = 0; int64_t rval = 0;
                if (try_peek_imm_leaf(imm_next, rval, rtid)) {
                    uint8_t nk = (imm_next < cur.end) ? __ldg(cur.kinds + imm_next) : TK_EOF;
                    if (binop_prec_of(nk) <= prec) {
                        int64_t fv = 0; uint32_t ftid = 0;
                        if (cur_is_imm && try_fold_int_const(op, ltid, cur_imm, rtid, rval, fv, ftid)) {
                            a.pos = cur_imm_ir;
                            a.mov_ri64(RAX, (uint64_t)fv);
                            cur.pos = imm_next;
                            lhs = {ftid, false, 0, 0};
                            cur_imm = fv;
                            continue;
                        }
                        if (try_emit_binary_op_imm_ni(op, ltid, rval, rtid, ftid)) {
                            cur.pos = imm_next;
                            lhs = {ftid, false, 0, 0};
                            cur_is_imm = false;
                            has_runtime_lhs = true;
                            continue;
                        }
                    }
                }
            }

            // Fast-Path 2: Direct Local-Scalar-RHS leaf with next_prec <= prec (ZERO PUSH/POP!)
            if (!ty_is_float(env->types[ltid]) && !ty_is_wide(env->types[ltid])) {
                uint32_t loc_next = 0, loc_tid = 0; int32_t loc_slot = 0;
                if (try_peek_local_scalar_leaf(loc_next, loc_slot, loc_tid)) {
                    uint8_t nk = (loc_next < cur.end) ? __ldg(cur.kinds + loc_next) : TK_EOF;
                    if (binop_prec_of(nk) <= prec) {
                        int64_t kv = 0; uint32_t ktid = 0;
                        if ((op == TK_SLASH || op == TK_PERCENT) && loc_next == cur.pos + 1u && is_range_const_bool(cur.pos, loc_next, kv) &&
                            try_emit_binary_op_imm_ni(op, ltid, kv, ty_decay(*env, loc_tid), ktid)) {      // (`const int k = 12; x / k`: no div instruction)
                            cur.pos = loc_next;
                            lhs = {ktid, false, 0, 0};
                            cur_is_imm = false; has_runtime_lhs = true;
                            continue;
                        }
                        a.mov_rr64(RCX, RAX);
                        emit_load(loc_tid, RBP, loc_slot);
                        cur.pos = loc_next;
                        uint32_t res_tid = emit_binary_op_fast_ni(op, ltid, ty_decay(*env, loc_tid));
                        lhs = {res_tid, false, 0, 0};
                        cur_is_imm = false;
                        has_runtime_lhs = true;
                        continue;
                    }
                }
            }

            // General Path: push pending binary op onto iterative stack (or recurse if stack full)
            bool lfloat = ty_is_float(env->types[ltid]);
            if (sp < 15) {
                if (!lfloat && cur_is_imm && ty_is_int(env->types[ltid]) && env->types[ltid].size >= 4 && !a.overflow) {
                    a.pos = cur_imm_ir;
                    stk[sp++] = {0, op, (uint8_t)prec, 2u, ltid, 0, 0, 0, cur_imm};
                } else {
                    uint32_t push_ir = a.pos;
                    uint32_t push_rel = a.num_relocs;
                    if (lfloat) { a.sub_ri64(RSP, 8); a.movsd_mx(RSP, 0, XMM0); }
                    else a.push(RAX);
                    uint32_t after_push = a.pos;
                    stk[sp++] = {0, op, (uint8_t)prec, lfloat ? (uint8_t)1u : (uint8_t)0u, ltid, push_ir, after_push, push_rel, 0};
                    has_runtime_lhs = true;
                }
                goto fetch_operand;
            }
            if (lfloat) { a.sub_ri64(RSP, 8); a.movsd_mx(RSP, 0, XMM0); }
            else a.push(RAX);
            ExprVal rhs = gen_binop(prec + 1, depth + 1);
            uint32_t rtid = ty_decay(*env, rhs.type_id);
            if (lfloat) { a.movsd_xm(XMM1, RSP, 0); a.add_ri64(RSP, 8); }
            else a.pop(RCX);
            lhs = {emit_binary_op_fast_ni(op, ltid, rtid), false, 0, 0};
            cur_is_imm = false;
            has_runtime_lhs = true;
        }

        if (need_bool_norm) {
            uint32_t j_zero = emit_branch_cond(ty_decay(*env, lhs.type_id), true, PROF_T_NORM);
            a.mov_ri32(RAX, 1);
            uint32_t j_end = a.jmp_rel32();
            a.patch_branch(j_zero, a.pos);
            a.mov_ri32(RAX, 0);
            a.patch_branch(j_end, a.pos);
            lhs = {TID_I32, false, 0, 0};
        }
        return lhs;
    }

    // Are the tokens [s, e) a null pointer constant: `0`, `(void *)0`, with parentheses?
    __device__ __noinline__ bool null_const(uint32_t s, uint32_t e) const {
        bool cast = false;
        for (uint32_t g = 0; g < 16u && s < e; g++) {
            if (cur.kinds[s] == TK_INT) return e == s + 1u && cur.vals[s] == 0ull;
            if (cur.kinds[s] != TK_LPAREN) return false;
            if (!cast && s + 4u < e && cur.kinds[s + 1u] == TK_VOID && cur.kinds[s + 2u] == TK_STAR && cur.kinds[s + 3u] == TK_RPAREN) { cast = true; s += 4u; continue; }
            if (cur.kinds[e - 1u] != TK_RPAREN) return false;
            s++; e--;
        }
        return false;
    }
    // Few tokens and no statements in them: finding out the type of an expression takes much stack, and this stands deep in the generator
    __device__ __noinline__ bool plain_short(uint32_t s, uint32_t e) const {
        if (e - s > 24u) return false;
        for (; s < e; s++) { const uint8_t k = cur.kinds[s]; if (k == TK_LBRACE || k == TK_TYPEOF) return false; }
        return true;
    }
    // The type of `c ? x : y` where x (type t, tokens [ts, te)) or y (type o, [os, oe)) is a pointer: a null pointer constant takes the
    // type of the other, any other void * gives its own
    __device__ __noinline__ uint32_t cond_ptr_type(uint32_t t, uint32_t ts, uint32_t te, uint32_t o, uint32_t os, uint32_t oe) const {
        if (o >= env->max_types) return t;
        const bool tp = env->types[t].kind == TY_PTR, op = env->types[o].kind == TY_PTR;
        if (!tp && !op) return t;
        if (!tp || null_const(ts, te)) return op ? o : t;
        if (!op || null_const(os, oe)) return t;
        return env->types[env->types[o].base].kind == TY_VOID ? o : t;
    }
    __device__ __noinline__ ExprVal gen_cond_tail(ExprVal c, uint32_t cond_s, uint32_t ir_s, uint32_t rel_s, bool ovf_s, int depth) {
        uint32_t qpos = cur.pos;
        cur.pos++; // consume '?'
        {
            int64_t cv = 0;
            bool is_const_c = a.try_get_single_imm(ir_s, cv) ||
                              ((is_kernel_model() || (qpos - cond_s <= 8u)) && is_range_pure_const(cond_s, qpos, cv));
            if (is_const_c) {
                a.pos = ir_s; a.num_relocs = rel_s; a.overflow = ovf_s;
                // The value is that of one arm, the type is the common type of both (`1 ? -1 : 0u` is 4294967295u).
                ExprVal tv;
                TokCursor other = cur;
                const uint32_t arm = cur.pos;
                uint32_t live_s = arm, live_e = arm;
                if (cv != 0) {
                    if (cur.kind() == TK_COLON) { a.mov_ri64(RAX, (uint64_t)cv); tv = c; }
                    else tv = gen_expr(depth + 1);
                    live_e = cur.pos;
                    cur.match(TK_COLON);
                    other.pos = cur.pos;
                    skip_dead_expr(TK_COMMA, TK_RPAREN);
                    other.end = cur.pos;
                } else {
                    other.pos = cur.pos;
                    skip_dead_expr(TK_COLON, TK_EOF);
                    other.end = cur.pos;
                    cur.match(TK_COLON);
                    live_s = cur.pos;
                    tv = gen_cond(depth + 1);
                    live_e = cur.pos;
                }
                bf_promote(tv);
                const uint32_t ttid = ty_decay(*env, tv.type_id);
                if (other.end > other.pos && (ty_is_arith_w(env->types[ttid]) || (env->types[ttid].kind == TY_PTR && plain_short(other.pos, other.end)))) {
                    LocalTypedefTable lt_o = get_ltabs();
                    uint32_t otid = resolve_expr_type_id(other, *env, &lt_o, 0);
                    if (otid != UINT32_MAX && otid < env->max_types) {
                        otid = ty_decay(*env, otid);
                        if (env->types[ttid].kind == TY_PTR || env->types[otid].kind == TY_PTR) return {cond_ptr_type(ttid, live_s, live_e, otid, other.pos, other.end), false, 0, 0};
                        const uint32_t r = ty_is_arith_w(env->types[otid]) ? ty_usual_arith(*env, ttid, otid) : ttid;
                        if (r != ttid) {
                            int64_t iv = 0;
                            const bool one = a.try_get_single_imm(ir_s, iv);   // still a constant for whoever looks at it
                            if (one && env->types[r].size == 4u && !ty_is_float(env->types[r])) {
                                a.pos = ir_s; a.mov_ri64(RAX, env->types[r].is_unsigned ? (uint64_t)(uint32_t)iv : (uint64_t)(int64_t)(int32_t)iv);
                            } else if (!(one && env->types[r].size == 8u && !ty_is_float(env->types[r]))) emit_cast(ttid, r);
                            tv = {r, false, 0, 0};
                        }
                    }
                }
                return tv;
            }
        }

        uint32_t j_false = emit_branch_cond(ty_decay(*env, c.type_id), true, PROF_T_COND);
        ExprVal tv;
        const uint32_t ts = cur.pos;
        if (cur.kind() == TK_COLON) {
            tv = c;
        } else {
            branch_depth++;   // (only one arm runs: nothing assigned in them becomes a known constant)
            tv = gen_expr(depth + 1);
            branch_depth--;
        }
        bf_promote(tv);
        uint32_t ttid = ty_decay(*env, tv.type_id);
        const uint32_t te = cur.pos;
        cur.match(TK_COLON);
        const uint32_t fs = cur.pos;

        uint32_t j_end = a.jmp_rel32();
        a.patch_branch(j_false, a.pos);
        branch_depth++;
        ExprVal fv = gen_cond(depth + 1);
        branch_depth--;
        bf_promote(fv);
        uint32_t ftid = ty_decay(*env, fv.type_id);

        uint32_t res_tid = ttid;
        if (env->types[ttid].kind == TY_VOID || env->types[ftid].kind == TY_VOID) {
            res_tid = TID_VOID;
        } else if (ty_is_arith_w(env->types[ttid]) && ty_is_arith_w(env->types[ftid]) && ttid != ftid) {
            res_tid = ty_usual_arith(*env, ttid, ftid);
            if (ftid != res_tid) emit_cast(ftid, res_tid);
            if (ttid != res_tid) {
                uint32_t j_skip_fix = a.jmp_rel32();
                a.patch_branch(j_end, a.pos);
                emit_cast(ttid, res_tid);
                a.patch_branch(j_skip_fix, a.pos);
                return {res_tid, false, 0, 0};
            }
        } else if (env->types[ttid].kind == TY_PTR || env->types[ftid].kind == TY_PTR) res_tid = cond_ptr_type(ttid, ts, te, ftid, fs, cur.pos);
        a.patch_branch(j_end, a.pos);
        return {res_tid, false, 0, 0};
    }

    __device__ __forceinline__ ExprVal gen_cond(int depth) {
        uint32_t cond_s = cur.pos;
        uint32_t ir_s = a.pos, rel_s = a.num_relocs; bool ovf_s = a.overflow;
        ExprVal c = gen_binop(1, depth + 1);
        if (cur.kind() != TK_QUEST) return c;
        return gen_cond_tail(c, cond_s, ir_s, rel_s, ovf_s, depth);
    }

    __device__ __noinline__ ExprVal gen_assign(int depth) {
        // Arch E Fast-Path: direct stack-local scalar assignment `x = rhs` / `(x) = rhs` / `x op= rhs` / `(x) op= rhs`!
        // Zero rewind, zero IR_LEA [RBP+slot], zero outer PUSH/POP -> unlocks RegAlloc for EVERY local!
        {
            uint32_t id_pos = UINT32_MAX, op_pos = UINT32_MAX;
            uint8_t k0 = cur.kind();
            if (k0 == TK_IDENT) {
                uint8_t k1 = cur.kind(1);
                if (k1 >= TK_ASSIGN && k1 <= TK_OR_ASSIGN) { id_pos = cur.pos; op_pos = cur.pos + 1u; }
            } else if (k0 == TK_LPAREN && cur.kind(1) == TK_IDENT && cur.kind(2) == TK_RPAREN) {
                uint8_t k3 = cur.kind(3);
                if (k3 >= TK_ASSIGN && k3 <= TK_OR_ASSIGN) { id_pos = cur.pos + 1u; op_pos = cur.pos + 3u; }
            }
            if (id_pos != UINT32_MAX) {
                uint8_t op = __ldg(cur.kinds + op_pos);
                int32_t li = find_local(__ldg(cur.vals + id_pos), cur.src + __ldg(cur.offs + id_pos), __ldg(cur.lens + id_pos));
                if (li >= 0 && sc->locals[li].kind == 0) {
                    uint32_t ltid = sc->locals[li].type_id;
                    const TypeRec& lt = env->types[ltid];
                    if (!ty_is_agg(lt) && !ty_is_atomic(lt) && lt.kind != TY_ARRAY && lt.kind != TY_VA_LIST &&
                        lt.kind != TY_FUNC && lt.kind != TY_VOID) {
                        if (sc->locals[li].known_kind == 1) const_memo_epoch++;
                        if (sc->locals[li].known_kind != 3 && sc->locals[li].known_kind != 4 && sc->locals[li].known_kind != 5) sc->locals[li].known_kind = 0;
                        int32_t slot = sc->locals[li].rbp_off;
                        cur.pos = op_pos + 1u; // consume ident (and optional parens) + assign op
                        if (op == TK_ASSIGN) {
                            uint32_t rs = cur.pos;
                            ExprVal rhs{TID_I32, false, 0, 0};
                            bool fast_imm = false, fast_loc = false;
                            int64_t r_iv = 0; uint32_t r_next = 0, r_tid = 0; int32_t r_slot = 0;
                            if (try_peek_imm_leaf(r_next, r_iv, r_tid)) {
                                uint8_t nk = (r_next < cur.end) ? __ldg(cur.kinds + r_next) : TK_EOF;
                                if (nk == TK_SEMI || nk == TK_COMMA || nk == TK_RPAREN) {
                                    a.mov_ri64(RAX, (uint64_t)r_iv);
                                    cur.pos = r_next;
                                    rhs = {r_tid, false, 0, 0};
                                    fast_imm = true;
                                }
                            }
                            if (!fast_imm && try_peek_local_scalar_leaf(r_next, r_slot, r_tid)) {
                                uint8_t nk = (r_next < cur.end) ? __ldg(cur.kinds + r_next) : TK_EOF;
                                if (nk == TK_SEMI || nk == TK_COMMA || nk == TK_RPAREN) {
                                    emit_load(r_tid, RBP, r_slot);
                                    cur.pos = r_next;
                                    rhs = {r_tid, true, 0, 0};
                                    fast_loc = true;
                                }
                            }
                            uint32_t rhs_ir_s = a.pos;
                            if (!fast_imm && !fast_loc) {
                                rhs = gen_assign(depth + 1);
                            }
                            uint32_t re = cur.pos;
                            if (branch_depth == 0 && !ty_is_float(lt) && sc->locals[li].known_kind != 5 && sc->locals[li].known_kind != 4) {   // (4: it has a cleanup function)
                                int64_t rcv = 0;
                                int64_t r_kv = r_iv;
                                if (fast_imm) {
                                    if (known_fit(ltid, r_kv)) {
                                    sc->locals[li].known_kind = 1;
                                    sc->locals[li].enum_val   = r_kv;
                                    register_const_local((uint32_t)li);
                                    }
                                } else if (!fast_loc && a.try_get_single_imm(rhs_ir_s, rcv)) {
                                    if (known_fit(ltid, rcv)) {
                                    sc->locals[li].known_kind = 1;
                                    sc->locals[li].enum_val   = rcv;
                                    register_const_local((uint32_t)li);
                                    }
                                } else if (!fast_loc && (re - rs <= 48u) && is_kernel_model() && is_range_const_bool(rs, re, rcv)) {
                                    if (known_fit(ltid, rcv)) {
                                    sc->locals[li].known_kind = 1;
                                    sc->locals[li].enum_val   = rcv;
                                    register_const_local((uint32_t)li);
                                    }
                                }
                            }
                            uint32_t rtid = ty_decay(*env, rhs.type_id);
                            emit_cast(rtid, ltid);
                            emit_store(ltid, RBP, slot);
                            return {ltid, false, 0, 0};
                        }
                        // Compound assignment `x op= rhs` directly on [RBP + slot]!
                        emit_load(ltid, RBP, slot);
                        bool lfloat = ty_is_float(lt);
                        uint8_t binop = TK_PLUS;
                        switch (op) {
                            case TK_MUL_ASSIGN: binop = TK_STAR; break;
                            case TK_DIV_ASSIGN: binop = TK_SLASH; break;
                            case TK_MOD_ASSIGN: binop = TK_PERCENT; break;
                            case TK_ADD_ASSIGN: binop = TK_PLUS; break;
                            case TK_SUB_ASSIGN: binop = TK_MINUS; break;
                            case TK_SHL_ASSIGN: binop = TK_SHL; break;
                            case TK_SHR_ASSIGN: binop = TK_SHR; break;
                            case TK_AND_ASSIGN: binop = TK_AMP; break;
                            case TK_XOR_ASSIGN: binop = TK_CARET; break;
                            case TK_OR_ASSIGN:  binop = TK_PIPE; break;
                        }
                        if (!lfloat && !ty_is_wide(lt)) {
                            uint32_t imm_next = 0, rtid_f = 0, res_tid_f = 0; int64_t rval_f = 0;
                            if (try_peek_imm_leaf(imm_next, rval_f, rtid_f)) {
                                uint8_t nk = (imm_next < cur.end) ? __ldg(cur.kinds + imm_next) : TK_EOF;
                                if ((nk == TK_SEMI || nk == TK_COMMA || nk == TK_RPAREN) &&
                                    try_emit_binary_op_imm_ni(binop, ltid, rval_f, rtid_f, res_tid_f)) {
                                    cur.pos = imm_next;
                                    if (op == TK_AND_ASSIGN && branch_depth == 0 && rval_f == 0 && sc->locals[li].known_kind != 5 && sc->locals[li].known_kind != 4) {
                                        sc->locals[li].known_kind = 1;
                                        sc->locals[li].enum_val   = 0;
                                        register_const_local((uint32_t)li);
                                    }
                                    emit_cast(res_tid_f, ltid);
                                    emit_store(ltid, RBP, slot);
                                    return {ltid, false, 0, 0};
                                }
                            }
                            uint32_t loc_next = 0, loc_tid = 0; int32_t loc_slot = 0;
                            if (try_peek_local_scalar_leaf(loc_next, loc_slot, loc_tid)) {
                                uint8_t nk = (loc_next < cur.end) ? __ldg(cur.kinds + loc_next) : TK_EOF;
                                if (nk == TK_SEMI || nk == TK_COMMA || nk == TK_RPAREN) {
                                    a.mov_rr64(RCX, RAX);
                                    emit_load(loc_tid, RBP, loc_slot);
                                    cur.pos = loc_next;
                                    uint32_t res_tid = emit_binary_op_fast_ni(binop, ltid, ty_decay(*env, loc_tid));
                                    emit_cast(res_tid, ltid);
                                    emit_store(ltid, RBP, slot);
                                    return {ltid, false, 0, 0};
                                }
                            }
                        }
                        if (lfloat) { a.sub_ri64(RSP, 8); a.movsd_mx(RSP, 0, XMM0); }
                        else a.push(RAX);

                        uint32_t rs = cur.pos;
                        ExprVal rhs = gen_assign(depth + 1);
                        uint32_t re = cur.pos;
                        if (op == TK_AND_ASSIGN && branch_depth == 0 && !lfloat && is_kernel_model() && sc->locals[li].known_kind != 5 && sc->locals[li].known_kind != 4) {
                            int64_t rcv = 0;
                            if (is_range_const_bool(rs, re, rcv) && rcv == 0) {
                                sc->locals[li].known_kind = 1;
                                sc->locals[li].enum_val   = 0;
                                register_const_local((uint32_t)li);
                            }
                        }
                        uint32_t rtid = ty_decay(*env, rhs.type_id);

                        if (lfloat) { a.movsd_xm(XMM1, RSP, 0); a.add_ri64(RSP, 8); }
                        else a.pop(RCX);

                        uint32_t res_tid = emit_binary_op_fast_ni(binop, ltid, rtid);
                        emit_cast(res_tid, ltid);
                        emit_store(ltid, RBP, slot);
                        return {ltid, false, 0, 0};
                    }
                }
            }
        }

        uint32_t save_pos  = cur.pos;
        uint32_t save_code = a.pos;
        uint32_t save_rel  = a.num_relocs;
        bool     save_ovf  = a.overflow;

        ExprVal lhs = gen_binop(1, depth + 1);
        if (cur.kind() == TK_QUEST) lhs = gen_cond_tail(lhs, save_pos, save_code, save_rel, save_ovf, depth);
        uint8_t op = cur.kind();
        if (op < TK_ASSIGN || op > TK_OR_ASSIGN) return lhs;

        // Zero-rewind Arch D fast-path: pop trailing load `[RAX+0]` (or keep agg addr in RAX) -> 0 double-parsing!
        ExprVal lv = lhs;
        const TypeRec& lht = env->types[lhs.type_id];
        bool zero_rw = false;
        if (lhs.is_lval && lhs.bit_width == 0 && !a.overflow) {
            if (ty_is_agg(lht)) {
                zero_rw = true; // aggregate lvalue already leaves address in RAX!
            } else if (lht.kind != TY_ARRAY && lht.kind != TY_VA_LIST && lht.kind != TY_FUNC &&
                       pop_rax_load(save_code)) {
                zero_rw = true;
            }
        }
        // core1: the left side was read with one plain frame load (gen_postfix: a field or constant-index
        // element of a local aggregate). Its address is that constant; nothing needs to be parsed again.
        // Only when the left side ends in `.field` or `]`: a parenthesized scalar local, `((x)) = y`, is one
        // frame load too, but it must go through gen_addr below, which is where a local whose value was
        // known at compile time stops being known.
        int32_t c1_d = 0;
        const uint8_t c1_pk = (cur.pos > save_pos) ? __ldg(cur.kinds + cur.pos - 1u) : (uint8_t)TK_EOF;
        const bool c1_shape = c1_pk == TK_RBRACK ||
                              (c1_pk == TK_IDENT && cur.pos >= save_pos + 3u && __ldg(cur.kinds + cur.pos - 2u) == TK_DOT);
        const bool c1_direct = c1_shape && !zero_rw && lhs.is_lval && lhs.bit_width == 0 && lhs.addr_space == 0 && !a.overflow &&
                               ((lht.kind >= TY_BOOL && lht.kind <= TY_U64) || lht.kind == TY_PTR || lht.kind == TY_ENUM ||
                                lht.kind == TY_F32 || lht.kind == TY_F64) &&
                               a.num_relocs == save_rel && a.c1_frame_load(save_code, c1_d);
        if (!zero_rw && !c1_direct) {
            // Fallback (bitfields, Arch C, or parenthesized local): rewind and compute lvalue address cleanly!
            uint64_t pt_rw0 = prof ? clock64() : 0ULL;
            cur.pos = save_pos;
            a.pos = save_code;
            a.num_relocs = save_rel;
            lv = gen_addr(depth + 1);
            if (prof) { prof->clk_assign_rw += (clock64() - pt_rw0); prof->cnt_assign_rw++; }
        }
        if (ty_is_atomic(env->types[lv.type_id])) {
            if (lv.bit_width || lv.addr_space || zero_rw || c1_direct) atom_refuse();
            return atom_assign(lv.type_id, op, depth);
        }
        // core1: an lvalue at a constant frame address (a field or constant-index element of a local
        // aggregate) is read and written in place: no address in a register, no push / pop around the
        // right-hand side. The frame-slot stage then sees a plain slot instead of an escaped address.
        {
            uint32_t c1_cov = 0;
            const uint8_t c1_tk = env->types[lv.type_id].kind;
            if (lv.is_lval && lv.bit_width == 0 && lv.addr_space == 0 && a.num_relocs == save_rel &&
                ((c1_tk >= TY_BOOL && c1_tk <= TY_U64) || c1_tk == TY_PTR || c1_tk == TY_ENUM || c1_tk == TY_F32 || c1_tk == TY_F64 || (c1_tk == TY_VEC && op == TK_ASSIGN)) &&
                (c1_direct || a.c1_frame_addr(save_code, c1_d, c1_cov))) {
                a.pos = save_code;
                cur.pos++;
                if (op == TK_ASSIGN) {
                    const uint32_t p32_s = a.pos;
                    ExprVal rhs = gen_assign(depth + 1);
                    p32_rhs(lv.type_id, rhs, p32_s);
                    emit_cast(ty_decay(*env, rhs.type_id), lv.type_id);
                    emit_store(lv.type_id, RBP, c1_d);
                    return {lv.type_id, false, 0, 0};
                }
                emit_load(lv.type_id, RBP, c1_d);
                const bool c1_lf = ty_is_float(env->types[lv.type_id]);
                if (c1_lf) { a.sub_ri64(RSP, 8); a.movsd_mx(RSP, 0, XMM0); }
                else a.push(RAX);
                ExprVal rhs = gen_assign(depth + 1);
                const uint32_t c1_rtid = ty_decay(*env, rhs.type_id);
                if (c1_lf) { a.movsd_xm(XMM1, RSP, 0); a.add_ri64(RSP, 8); }
                else a.pop(RCX);
                uint8_t c1_bop = TK_PLUS;
                switch (op) {
                    case TK_MUL_ASSIGN: c1_bop = TK_STAR; break;
                    case TK_DIV_ASSIGN: c1_bop = TK_SLASH; break;
                    case TK_MOD_ASSIGN: c1_bop = TK_PERCENT; break;
                    case TK_ADD_ASSIGN: c1_bop = TK_PLUS; break;
                    case TK_SUB_ASSIGN: c1_bop = TK_MINUS; break;
                    case TK_SHL_ASSIGN: c1_bop = TK_SHL; break;
                    case TK_SHR_ASSIGN: c1_bop = TK_SHR; break;
                    case TK_AND_ASSIGN: c1_bop = TK_AMP; break;
                    case TK_XOR_ASSIGN: c1_bop = TK_CARET; break;
                    case TK_OR_ASSIGN:  c1_bop = TK_PIPE; break;
                }
                const uint32_t c1_res = emit_binary_op(c1_bop, lv.type_id, c1_rtid);
                emit_cast(c1_res, lv.type_id);
                emit_store(lv.type_id, RBP, c1_d);
                return {lv.type_id, false, 0, 0};
            }
        }
        cur.pos++; // consume assignment operator
        a.push(RAX); // save lvalue address on stack

        if (op == TK_ASSIGN) {
            const uint32_t p32_s = a.pos;
            ExprVal rhs = gen_assign(depth + 1);
            p32_rhs(lv.type_id, rhs, p32_s);
            uint32_t rtid = ty_decay(*env, rhs.type_id);
            if (!ty_is_agg(env->types[lv.type_id]) || ty_is_wide(env->types[lv.type_id])) emit_cast(rtid, lv.type_id);
            a.pop(RCX); // lvalue addr
            if (lv.bit_width > 0) emit_bitfield_store(lv.type_id, RCX, lv.bit_off, lv.bit_width, lv.addr_space);
            else emit_store(lv.type_id, RCX, 0, lv.addr_space, fxl(lv));
            if (ty_is_agg(env->types[lv.type_id])) a.mov_rr64(RAX, RCX);
            return bf_value(lv);
        }

        // Compound assignment: += -= *= /= %= <<= >>= &= ^= |=
        // Load current LHS value from [rsp] (addr)
        a.mov_rm64(RAX, RSP, 0);
        emit_load(lv.type_id, RAX, 0, lv.addr_space, fxl(lv));
        if (lv.bit_width > 0) emit_bitfield_extract(lv.type_id, lv.bit_off, lv.bit_width);

        bool lfloat = ty_is_float(env->types[lv.type_id]);
        if (lfloat) { a.sub_ri64(RSP, 8); a.movsd_mx(RSP, 0, XMM0); }
        else a.push(RAX);

        ExprVal rhs = gen_assign(depth + 1);
        uint32_t rtid = ty_decay(*env, rhs.type_id);

        if (lfloat) { a.movsd_xm(XMM1, RSP, 0); a.add_ri64(RSP, 8); }
        else a.pop(RCX);

        uint8_t binop = TK_PLUS;
        switch (op) {
            case TK_MUL_ASSIGN: binop = TK_STAR; break;
            case TK_DIV_ASSIGN: binop = TK_SLASH; break;
            case TK_MOD_ASSIGN: binop = TK_PERCENT; break;
            case TK_ADD_ASSIGN: binop = TK_PLUS; break;
            case TK_SUB_ASSIGN: binop = TK_MINUS; break;
            case TK_SHL_ASSIGN: binop = TK_SHL; break;
            case TK_SHR_ASSIGN: binop = TK_SHR; break;
            case TK_AND_ASSIGN: binop = TK_AMP; break;
            case TK_XOR_ASSIGN: binop = TK_CARET; break;
            case TK_OR_ASSIGN:  binop = TK_PIPE; break;
        }
        bf_promote(rhs); rtid = ty_decay(*env, rhs.type_id);
        uint32_t res_tid = emit_binary_op(binop, bf_type(lv.type_id, lv.bit_width), rtid);
        emit_cast(res_tid, lv.type_id);
        a.pop(RCX); // lvalue addr
        if (lv.bit_width > 0) emit_bitfield_store(lv.type_id, RCX, lv.bit_off, lv.bit_width, lv.addr_space);
        else emit_store(lv.type_id, RCX, 0, lv.addr_space, fxl(lv));
        return bf_value(lv);
    }

    __device__ __forceinline__ ExprVal gen_expr(int depth) {
        ExprVal v = gen_assign(depth + 1);
        while (cur.match(TK_COMMA)) {
            v = gen_assign(depth + 1);
        }
        return v;
    }

    // ---- Local Aggregate / Scalar / Designated Initializer Codegen ----
    __device__ __noinline__ void emit_zero_stack(int32_t rbp_off, uint32_t sz) {
        if (sz == 0) return;
        if (sz <= 32) {
            a.xor_rr32(RAX, RAX);
            uint32_t off = 0;
            while (off + 8 <= sz) { a.mov_mr64(RBP, rbp_off + (int32_t)off, RAX); off += 8; }
            while (off + 4 <= sz) { a.mov_mr32(RBP, rbp_off + (int32_t)off, RAX); off += 4; }
            while (off < sz) { a.mov_mr8(RBP, rbp_off + (int32_t)off, RAX); off++; }
        } else {
            a.push(RDI); a.push(RCX);
            a.lea(RDI, RBP, rbp_off, sz);
            a.xor_rr32(RAX, RAX);
            a.mov_ri64(RCX, sz);
            a.rep_stosb();
            a.pop(RCX); a.pop(RDI);
        }
    }

    // The length the initialiser at cur gives the array type tid, which has none. (Out of line, like whole_auto and nan_literal: these are
    // needed in functions that stand on the stack once for every level of a macro's nested statement expressions, where every byte counts.)
    // `(0.0f / 0.0f)`, the NAN of <math.h>: the positive one, as gcc folds it (the processor's has the sign bit set)
    __device__ __noinline__ bool nan_literal(ExprVal& out) {
        if (cur.kind(3) != TK_FLOAT || cur.kind(4) != TK_RPAREN || (cur.tok_val(1) << 1) != 0ull || (cur.tok_val(3) << 1) != 0ull) return false;
        const bool f32 = (cur.tok_flags(1) & TF_FLOAT32) && (cur.tok_flags(3) & TF_FLOAT32);
        cur.pos += 5;
        a.mov_ri64(RAX, f32 ? 0x7FC00000ull : 0x7FF8000000000000ull);
        if (f32) a.movd_xr(XMM0, RAX); else a.movq_xr(XMM0, RAX);
        out = {f32 ? (uint32_t)TID_F32 : (uint32_t)TID_F64, false, 0, 0};
        return true;
    }
    // The value of a bit-field of type ft in an initialiser, `3`, `{ 3 }` or `{ }`, to RAX
    __device__ __noinline__ void gen_bf_value(uint32_t ft, int depth) {
        const bool br = cur.match(TK_LBRACE);
        if (br && cur.match(TK_RBRACE)) { a.mov_ri64(RAX, 0); return; }
        const ExprVal ev = gen_assign(depth + 1);
        emit_cast(ty_decay(*env, ev.type_id), ft);
        if (br) { cur.match(TK_COMMA); cur.match(TK_RBRACE); }
    }
    __device__ __noinline__ uint32_t init_len(uint32_t tid, bool automatic) { LocalTypedefTable lt = get_ltabs(); return count_init_array_len(cur, *env, env->types[tid].base, &lt, automatic); }
    __device__ __noinline__ bool whole_auto(uint32_t tid) { LocalTypedefTable lt = get_ltabs(); return ip_whole_auto(cur, *env, tid, &lt); }
    // `n` bytes at [rbp + from] go to [rbp + to], upwards (an overlap repeats them)
    __device__ void emit_init_copy(int32_t to, int32_t from, uint32_t n, uint32_t span_to, uint32_t span_from) {
        a.push(RDI); a.push(RSI); a.push(RCX);
        a.lea(RSI, RBP, from, span_from);
        a.lea(RDI, RBP, to, span_to);
        a.mov_ri64(RCX, n);
        a.rep_movsb();
        a.pop(RCX); a.pop(RSI); a.pop(RDI);
    }
    // Automatic objects: the designators at cur (or element / member `at`) and the values that belong to them; see emit_global_path. A
    // value is evaluated once, for the first target, and copied to the others.
    __device__ __noinline__ uint32_t gen_local_path(uint32_t tid, int32_t base, int depth, uint64_t* seen, uint32_t* hiw, uint32_t at) {
        InitPath p; p.start(env->types[tid], tid);
        if (at != UINT32_MAX) ip_push(*env, cur.ts, cur.dscr, p, at, at);
        else ip_parse(*env, cur, p, [&](TokCursor& c) { return const_expr_here(c); });
        if (p.bad || p.n == 0u) { tu_diag(*env, TUD_DESIG); ip_skip_value(cur); return 0u; }
        const uint32_t hi0 = p.l[0].hi;
        const bool again = p.l[0].arr ? p.l[0].lo < *hiw : (hi0 >= 64u || ((*seen >> hi0) & 1ull));
        if (p.l[0].arr) { if (hi0 + 1u > *hiw) *hiw = hi0 + 1u; } else if (hi0 < 64u) *seen |= 1ull << hi0;
        while (true) {
            while (!p.bw && !whole_auto(p.leaf)) if (!ip_down(*env, cur.ts, cur.dscr, p)) { tu_diag(*env, TUD_DESIG); ip_skip_value(cur); return hi0 + 1u; }
            const uint64_t n = ip_targets(p);
            const uint32_t size = env->types[p.leaf].size, before = cur.pos;
            const int32_t first = base + (int32_t)ip_target(*env, p, 0u);
            // the innermost range, whose targets stand one behind the other, is one overlapping copy; the others are copied one by one
            uint64_t run = 1;
            if (p.n && p.l[p.n - 1u].arr) run = (uint64_t)(p.l[p.n - 1u].hi - p.l[p.n - 1u].lo) + 1u;
            if (n / run > 256u || (p.bw && n > 256u)) { tu_diag(*env, TUD_DESIG); ip_skip_value(cur); return hi0 + 1u; }
            for (uint32_t k = 0, last = 0; k < p.n; k++) {   // another member of a union: what the one before had beyond this one goes
                last = ip_rel(*env, p.l[k], p.l[k].lo);
                if (p.l[k].arr || env->types[p.l[k].tid].kind != TY_UNION) continue;
                const uint32_t pn = p.n; p.n = k;   // (the path down to the union)
                const uint32_t un = env->types[p.l[k].tid].size, me = env->types[env->fields[env->types[p.l[k].tid].members_start + p.l[k].lo].type_id].size;
                const uint64_t c = ip_targets(p);
                if (me < un && c > 256u) tu_diag(*env, TUD_DESIG);
                else if (again) for (uint64_t m = 0; m < c && me < un; m++) emit_zero_stack(base + (int32_t)(ip_target(*env, p, m) + last + me), un - me);
                p.n = pn;
            }
            if (p.bw) {
                const uint32_t ft = p.leaf;
                gen_bf_value(ft, depth);
                for (uint64_t m = 0; m < n; m++) {
                    if (n > 1u) a.push(RAX);
                    a.lea(RCX, RBP, base + (int32_t)ip_target(*env, p, m), size ? size : 8);
                    emit_bitfield_store(ft, RCX, p.bo, p.bw);
                    if (n > 1u) a.pop(RAX);
                }
            } else {
                // (an aggregate in braces starts from zero; nothing has to be cleared for a scalar)
                if (again && ty_is_agg_or_array(p.leaf) && size) emit_zero_stack(first, size);
                gen_local_init(p.leaf, first, true, depth + 1);
                if (run > 1u && size) emit_init_copy(first + (int32_t)size, first, (uint32_t)((run - 1u) * size), (uint32_t)((run - 1u) * size), (uint32_t)(run * size));
                for (uint64_t m = run; m < n && size; m += run) emit_init_copy(base + (int32_t)ip_target(*env, p, m), first, (uint32_t)(run * size), (uint32_t)(run * size), (uint32_t)(run * size));
            }
            if (cur.pos == before || !ip_is_more(cur) || !ip_next(*env, p)) break;
            cur.pos++;
        }
        return hi0 + 1u;
    }
    __device__ __forceinline__ bool ty_is_agg_or_array(uint32_t t) const { const uint8_t k = env->types[t].kind; return k == TY_ARRAY || k == TY_STRUCT || k == TY_UNION; }

    __device__ __noinline__ void gen_local_init(uint32_t tid, int32_t base_rbp_off, bool zero_done, int depth) {
        if (depth > 128) { table_full(); return; }
        if (ty_is_vec(env->types[tid]) && cur.kind() == TK_LBRACE) tid = tu_make_array(*env, env->types[tid].base, env->types[tid].array_len, true);
        // Strip C99 compound literal prefix `(raw_spinlock_t){...}` and parenthesized `((kernel_cap_t){...})`!
        // ONLY when initializing an aggregate/array AND the compound literal is the ENTIRE initializer (no trailing `.field` or binary ops!).
        const TypeRec& t = env->types[tid];
        int clit_parens = 0;
        if (cur.kind() == TK_LPAREN && (ty_is_agg(t) || t.kind == TY_ARRAY)) {
            TokCursor probe{cur.ts, cur.pos, cur.end, cur.dscr};
            LocalTypedefTable lt_c = get_ltabs();
            int np = 0;
            while (probe.kind() == TK_LPAREN) {
                TokCursor tp{probe.ts, probe.pos + 1, probe.end, probe.dscr};
                if (is_type_start(tp, *env, &lt_c)) {
                    probe.pos++;
                    uint32_t ctid = parse_type_name(probe, *env, 0, &lt_c);
                    if (probe.match(TK_RPAREN) && probe.kind() == TK_LBRACE) {
                        uint32_t lb_pos = probe.pos;
                        probe.skip_balanced(TK_LBRACE, TK_RBRACE);
                        bool ok_p = true;
                        for (int pk = 0; pk < np; pk++) {
                            if (!probe.match(TK_RPAREN)) { ok_p = false; break; }
                        }
                        uint8_t ak = probe.kind();
                        if (ok_p && (ak == TK_COMMA || ak == TK_RBRACE || ak == TK_SEMI || ak == TK_EOF) &&
                            ctid < env->max_types && env->types[ctid].kind == t.kind &&
                            (t.kind == TY_ARRAY || env->types[ctid].size == t.size)) {
                            cur.pos = lb_pos;
                            clit_parens = np;
                        }
                    }
                    break;
                }
                probe.pos++;
                np++;
            }
        }

        // cgfix: `char a[N] = { "abc" }` - a string literal in braces is the string itself (C99 6.7.8p14)
        if (t.kind == TY_ARRAY && cur.kind() == TK_LBRACE && cur.kind(1) == TK_STR && str_fits_elem(*env, t.base, cur, 1)) {
            uint32_t cg_q = 1;
            while (cur.kind(cg_q) == TK_STR) cg_q++;
            const uint32_t cg_c = (cur.kind(cg_q) == TK_COMMA) ? 1u : 0u;
            if (cur.kind(cg_q + cg_c) == TK_RBRACE) {
                cur.pos++;
                gen_local_init(tid, base_rbp_off, zero_done, depth + 1);
                cur.match(TK_COMMA); cur.match(TK_RBRACE);
                return;
            }
        }

        // String literal initializing char[]
        if (t.kind == TY_ARRAY && cur.kind() == TK_STR && str_fits_elem(*env, t.base, cur)) {
            if (!zero_done) emit_zero_stack(base_rbp_off, t.size);
            uint32_t slen = 0;
            uint32_t roff = emit_string_to_rodata(cur, *env, slen);
            uint32_t copy_n = (slen < t.size) ? slen : t.size;
            a.push(RDI); a.push(RSI); a.push(RCX);
            a.lea_rip_reloc(RSI, roff, 0, REL_RODATA);
            a.lea(RDI, RBP, base_rbp_off, t.size ? t.size : 8);
            a.mov_ri64(RCX, copy_n);
            a.rep_movsb();
            a.pop(RCX); a.pop(RSI); a.pop(RDI);
            return;
        }

        if (cur.kind() == TK_LBRACE) {
            if (!zero_done && t.size > 0) emit_zero_stack(base_rbp_off, t.size);
            cur.pos++;
            if (t.kind == TY_ARRAY) {
                uint32_t esz = env->types[t.base].size;
                uint32_t idx = 0;
                uint32_t hiw = 0; uint64_t seen = 0;   // elements below hiw may have a value
                while (cur.pos < cur.end && cur.kind() != TK_RBRACE) {
                    bool path = false; uint32_t at = UINT32_MAX;
                    if (cur.kind() == TK_LBRACK) {
                        const uint32_t from = cur.pos;
                        cur.pos++;
                        idx = (uint32_t)const_expr_here(cur);
                        if (cur.kind() != TK_RBRACK || cur.kind(1) == TK_DOT || cur.kind(1) == TK_LBRACK) { path = true; cur.pos = from; }   // a range, or more designators
                        else { cur.pos++; cur.match(TK_ASSIGN); }
                    }
                    if (!path && idx < hiw && idx < t.array_len) {   // once more
                        if (!whole_auto(t.base)) { path = true; at = idx; }
                        else if (ty_is_agg_or_array(t.base)) emit_zero_stack(base_rbp_off + (int32_t)(idx * esz), esz);
                    }
                    if (path) {
                        idx = gen_local_path(tid, base_rbp_off, depth, &seen, &hiw, at);
                        if (!cur.match(TK_COMMA)) break;
                        continue;
                    }
                    if (idx >= hiw) hiw = idx + 1u;
                    if (idx < t.array_len) {
                        gen_local_init(t.base, base_rbp_off + (int32_t)(idx * esz), true, depth + 1);
                    } else {
                        if (cur.kind() == TK_LBRACE) cur.skip_balanced(TK_LBRACE, TK_RBRACE);
                        else gen_assign(depth + 1);
                    }
                    idx++;
                    if (!cur.match(TK_COMMA)) break;
                }
            } else if (t.kind == TY_STRUCT || t.kind == TY_UNION) {
                uint32_t fidx = 0, hiw = 0; uint64_t seen = 0;   // members that have a value
                while (cur.pos < cur.end && cur.kind() != TK_RBRACE) {
                    // `field: value` is the old GNU spelling of `.field = value`.
                    const bool old_desig = (cur.kind() == TK_IDENT && cur.kind(1) == TK_COLON);
                    if (cur.kind() == TK_DOT || old_desig) {
                        const uint32_t from = cur.pos;
                        if (!old_desig) cur.pos++;
                        bool direct_f = false;
                        if (cur.kind() == TK_IDENT) {
                            for (uint32_t k = 0; k < t.members_count; k++) {
                                const FieldRec& cf = env->fields[t.members_start + k];
                                if (!cf.is_anon && cf.name_hash == cur.tok_val() && cf.name_len == cur.tok_len() &&
                                    dev_streq(tu_str_ptr(*env, cur.ts->d_src, cf.name_off), cf.name_len, cur.tok_str(), cur.tok_len())) {
                                    fidx = k; direct_f = true; break;
                                }
                            }
                            cur.pos++;
                        }
                        if (cur.kind() == TK_DOT || cur.kind() == TK_LBRACK || !direct_f) {
                            cur.pos = from;
                            fidx = gen_local_path(tid, base_rbp_off, depth, &seen, &hiw, UINT32_MAX);
                            if (!cur.match(TK_COMMA)) break;
                            continue;
                        }
                        if (!cur.match(TK_ASSIGN) && old_desig) cur.match(TK_COLON);
                    }
                    // an unnamed bit-field (`int : 4;`) takes no initialiser
                    while (fidx < t.members_count && ip_unnamed(env->fields[t.members_start + fidx])) fidx++;
                    if (fidx < t.members_count) {
                        const FieldRec& f = env->fields[t.members_start + fidx];
                        if (t.kind == TY_UNION ? seen != 0ull : (!f.bit_width && (fidx >= 64u || ((seen >> fidx) & 1ull)))) {   // once more
                            if (!f.bit_width && !whole_auto(f.type_id)) {
                                fidx = gen_local_path(tid, base_rbp_off, depth, &seen, &hiw, fidx);
                                if (!cur.match(TK_COMMA)) break;
                                continue;
                            }
                            if (t.kind == TY_UNION || ty_is_agg_or_array(f.type_id)) emit_zero_stack(t.kind == TY_UNION ? base_rbp_off : base_rbp_off + (int32_t)f.offset, t.kind == TY_UNION ? t.size : env->types[f.type_id].size);
                        }
                        if (fidx < 64u) seen |= 1ull << fidx;
                        if (f.bit_width > 0) {
                            gen_bf_value(f.type_id, depth);
                            a.lea(RCX, RBP, base_rbp_off + (int32_t)f.offset, env->types[f.type_id].size ? env->types[f.type_id].size : 8);
                            emit_bitfield_store(f.type_id, RCX, f.bit_offset, f.bit_width);
                        } else {
                            gen_local_init(f.type_id, base_rbp_off + (int32_t)f.offset, true, depth + 1);
                        }
                        fidx++;
                    } else {
                        if (cur.kind() == TK_LBRACE) cur.skip_balanced(TK_LBRACE, TK_RBRACE);
                        else gen_assign(depth + 1);
                    }
                    if (!cur.match(TK_COMMA)) break;
                }
            } else {
                if (cur.kind() == TK_RBRACE) emit_zero_stack(base_rbp_off, t.size);   // (`{ }` over a value given before)
                else {
                    const uint32_t p32_s = a.pos;
                    ExprVal ev = gen_assign(depth + 1);
                    p32_rhs(tid, ev, p32_s);
                    emit_cast(ty_decay(*env, ev.type_id), tid);
                    emit_store(tid, RBP, base_rbp_off);
                    cur.match(TK_COMMA);   // `{ 3, }`
                }
            }
            cur.match(TK_RBRACE);
            while (clit_parens > 0 && cur.match(TK_RPAREN)) clit_parens--;
            return;
        }

        // Brace elision (see emit_global_init): inside a braced list (zero_done), an array without braces of
        // its own, or a struct whose initialiser is no expression of a struct type (that one initialises it
        // as a whole), takes the list's next initialisers one per element.
        if (zero_done && (t.kind == TY_ARRAY || t.kind == TY_STRUCT || t.kind == TY_UNION)) {
            if (!whole_auto(tid)) {
                auto next_elem = [&]() -> bool {
                    if (cur.kind() != TK_COMMA) return false;
                    const uint8_t nk = cur.kind(1);
                    if (nk == TK_RBRACE || nk == TK_DOT || nk == TK_LBRACK || nk == TK_EOF) return false;
                    cur.pos++;
                    return true;
                };
                if (t.kind == TY_ARRAY) {
                    const uint32_t esz = env->types[t.base].size;
                    for (uint32_t i = 0; i < t.array_len && esz != 0u; i++) {
                        if (i > 0u && !next_elem()) return;
                        const uint32_t before = cur.pos;
                        gen_local_init(t.base, base_rbp_off + (int32_t)(i * esz), true, depth + 1);
                        if (cur.pos == before) return;
                    }
                } else {
                    bool first = true;
                    for (uint32_t k = 0; k < t.members_count; k++) {
                        const FieldRec f = env->fields[t.members_start + k];
                        if (ip_unnamed(f)) continue;
                        if (!first && !next_elem()) return;
                        first = false;
                        const uint32_t before = cur.pos;
                        if (f.bit_width > 0) {
                            gen_bf_value(f.type_id, depth);
                            a.lea(RCX, RBP, base_rbp_off + (int32_t)f.offset, env->types[f.type_id].size ? env->types[f.type_id].size : 8);
                            emit_bitfield_store(f.type_id, RCX, f.bit_offset, f.bit_width);
                        } else {
                            gen_local_init(f.type_id, base_rbp_off + (int32_t)f.offset, true, depth + 1);
                        }
                        if (cur.pos == before || t.kind == TY_UNION) return;
                    }
                }
                return;
            }
        }

        // Scalar or struct copy initialization
        const uint32_t p32_s = a.pos;
        ExprVal ev = gen_assign(depth + 1);
        p32_rhs(tid, ev, p32_s);
        uint32_t etid = ty_decay(*env, ev.type_id);
        if (!ty_is_agg(t) || ty_is_wide(t)) emit_cast(etid, tid);
        emit_store(tid, RBP, base_rbp_off);
    }

    // ---- Local Declaration Parser inside Function Bodies ----
    // O(N) fast counter & emitter for large static local integer array initializers (e.g. FFmpeg xpmdec.c TIMES256(0) 75K toks!)
    __device__ __noinline__ bool try_count_static_int_array_fast(uint32_t& out_cnt) const {
        const uint32_t* dm = cur.ts->d_match;
        if (!dm || cur.kind() != TK_LBRACE) return false;
        uint32_t rb = __ldg(dm + cur.pos);
        if (rb == UINT32_MAX || rb >= cur.end || (rb - cur.pos) < 64u) return false;
        uint32_t p = cur.pos + 1u;
        uint32_t cur_idx = 0u, max_len = 0u;
        while (p < rb) {
            uint8_t k = __ldg(cur.kinds + p);
            if (k == TK_LBRACK) {
                uint32_t rbr = __ldg(dm + p);
                if (rbr == UINT32_MAX || rbr >= rb || rbr <= p + 1u) return false;
                int64_t iv = 0;
                if (try_eval_fast_const(p + 1u, rbr, iv) != 1 || iv < 0 || iv > 65536LL) return false;
                cur_idx = (uint32_t)iv;
                p = rbr + 1u;
                if (p < rb && __ldg(cur.kinds + p) == TK_ASSIGN) p++;
            } else if (k == TK_DOT || k == TK_LBRACE) {
                return false;
            }
            if (p >= rb) break;
            // Skip value expression to top-level `,` or `rb` using O(1) d_match jumps!
            int pd = 0, bd = 0, sd = 0;
            while (p < rb) {
                uint8_t vk = __ldg(cur.kinds + p);
                if (vk == TK_LPAREN || vk == TK_LBRACE || vk == TK_LBRACK) {
                    uint32_t m = __ldg(dm + p);
                    if (m != UINT32_MAX && m < rb) { p = m + 1u; continue; }
                    if (vk == TK_LPAREN) pd++; else if (vk == TK_LBRACE) bd++; else sd++;
                } else if (vk == TK_RPAREN) pd--;
                else if (vk == TK_RBRACE) bd--;
                else if (vk == TK_RBRACK) sd--;
                else if (vk == TK_COMMA && pd == 0 && bd == 0 && sd == 0) break;
                p++;
            }
            cur_idx++;
            if (cur_idx > max_len) max_len = cur_idx;
            if (p < rb && __ldg(cur.kinds + p) == TK_COMMA) p++;
        }
        out_cnt = max_len;
        return true;
    }

    __device__ __noinline__ bool try_emit_static_int_array_fast(uint32_t doff, uint32_t decl_tid) {
        const uint32_t* dm = cur.ts->d_match;
        if (!dm || cur.kind() != TK_LBRACE) return false;
        const TypeRec& at = env->types[decl_tid];
        if (at.kind != TY_ARRAY) return false;
        const TypeRec& et = env->types[at.base];
        bool is_fp = (et.kind == TY_F32 || et.kind == TY_F64);
        if (!is_fp && (!ty_is_int(et) || (et.size != 1 && et.size != 2 && et.size != 4 && et.size != 8))) return false;
        uint32_t rb = __ldg(dm + cur.pos);
        if (rb == UINT32_MAX || rb >= cur.end || (rb - cur.pos) < 64u) return false;
        uint32_t esz = et.size;
        uint32_t arr_len = at.array_len;
        bool is_bool = (et.kind == TY_BOOL);
        uint32_t p = cur.pos + 1u;
        uint32_t cur_idx = 0u;
        while (p < rb) {
            uint8_t k = __ldg(cur.kinds + p);
            if (k == TK_LBRACK) {
                uint32_t rbr = __ldg(dm + p);
                if (rbr == UINT32_MAX || rbr >= rb || rbr <= p + 1u) return false;
                int64_t iv = 0;
                if (try_eval_fast_const(p + 1u, rbr, iv) != 1 || iv < 0 || iv > 65536LL) return false;
                cur_idx = (uint32_t)iv;
                p = rbr + 1u;
                if (p < rb && __ldg(cur.kinds + p) == TK_ASSIGN) p++;
            } else if (k == TK_DOT || k == TK_LBRACE) {
                return false;
            }
            if (p >= rb) break;
            uint32_t val_s = p;
            int pd = 0, bd = 0, sd = 0;
            while (p < rb) {
                uint8_t vk = __ldg(cur.kinds + p);
                if (vk == TK_LPAREN || vk == TK_LBRACE || vk == TK_LBRACK) {
                    uint32_t m = __ldg(dm + p);
                    if (m != UINT32_MAX && m < rb) { p = m + 1u; continue; }
                    if (vk == TK_LPAREN) pd++; else if (vk == TK_LBRACE) bd++; else sd++;
                } else if (vk == TK_RPAREN) pd--;
                else if (vk == TK_RBRACE) bd--;
                else if (vk == TK_RBRACK) sd--;
                else if (vk == TK_COMMA && pd == 0 && bd == 0 && sd == 0) break;
                p++;
            }
            uint32_t val_e = p;
            uint64_t uv = 0;
            if (is_fp) {
                double dv = 0.0;
                if (!par_static_eval_fp(*cur.ts, val_s, val_e, dv)) return false;
                if (et.kind == TY_F32) { float fv = (float)dv; uint32_t fb; memcpy(&fb, &fv, 4); uv = fb; }
                else memcpy(&uv, &dv, 8);
            } else {
                int64_t ev = 0;
                // Iterative short-circuit ternary `cond ? a : b` evaluator using fast Shunting-Yard!
                uint32_t es = val_s, ee = val_e;
                bool fast_ok = false;
                for (int t_iter = 0; t_iter < 32 && es < ee; t_iter++) {
                    // Peel outer balanced parentheses
                    while (es + 1u < ee && __ldg(cur.kinds + es) == TK_LPAREN && __ldg(dm + es) == ee - 1u) {
                        es++; ee--;
                    }
                    // Scan for top-level '?' using O(1) d_match jumps!
                    uint32_t qpos = UINT32_MAX;
                    for (uint32_t q = es; q < ee; ) {
                        uint8_t qk = __ldg(cur.kinds + q);
                        if (qk == TK_LPAREN || qk == TK_LBRACE || qk == TK_LBRACK) {
                            uint32_t m = __ldg(dm + q);
                            if (m != UINT32_MAX && m < ee) { q = m + 1u; continue; }
                            qpos = UINT32_MAX; break;
                        }
                        if (qk == TK_QUEST) { qpos = q; break; }
                        q++;
                    }
                    if (qpos == UINT32_MAX) {
                        if (try_eval_fast_const(es, ee, ev) == 1) fast_ok = true;
                        break;
                    }
                    // Find matching ':' at ternary depth 0
                    uint32_t colpos = UINT32_MAX;
                    int qd = 0;
                    for (uint32_t q = qpos + 1u; q < ee; ) {
                        uint8_t qk = __ldg(cur.kinds + q);
                        if (qk == TK_LPAREN || qk == TK_LBRACE || qk == TK_LBRACK) {
                            uint32_t m = __ldg(dm + q);
                            if (m != UINT32_MAX && m < ee) { q = m + 1u; continue; }
                            break;
                        }
                        if (qk == TK_QUEST) qd++;
                        else if (qk == TK_COLON) {
                            if (qd == 0) { colpos = q; break; }
                            qd--;
                        }
                        q++;
                    }
                    if (colpos == UINT32_MAX) break;
                    int64_t cv = 0;
                    if (try_eval_fast_const(es, qpos, cv) != 1 || !static_arms_are_int(*cur.ts, qpos + 1u, ee)) break;
                    if (cv != 0) { es = qpos + 1u; ee = colpos; }
                    else         { es = colpos + 1u; }
                }
                if (!fast_ok && !is_range_pure_const(val_s, val_e, ev)) {
                    double dv = 0.0;
                    if (!par_static_eval_fp(*cur.ts, val_s, val_e, dv)) return false;
                    ev = const_fp_to_int(dv, is_bool);
                }
                if (is_bool) ev = (ev != 0) ? 1 : 0;
                uv = (uint64_t)ev;
            }
            if (cur_idx < arr_len && doff + (cur_idx + 1u) * esz <= env->data_cap) {
                uint8_t* dst = env->data + doff + cur_idx * esz;
                for (uint32_t b = 0; b < esz; b++) dst[b] = (uint8_t)((uv >> (b * 8u)) & 0xFFu);
            }
            cur_idx++;
            if (p < rb && __ldg(cur.kinds + p) == TK_COMMA) p++;
        }
        cur.pos = rb + 1u;
        return true;
    }

    __device__ __noinline__ void gen_local_decl(int depth) {
        if (se_depth == 0u) { fx_plain = fx_plain_fn; a.f_nonvol(fx_plain); }   // F: a declaration is a statement of its own
#ifdef GPUCC_ARCH_D_ONLY
        if (par_in_chunk && scope_depth <= par_root_scope_depth) {
            par_chunk_abort = true;
            return;
        }
#endif
        // GNU `__auto_type x = expr;` (used in Linux 6.12.6 min()/max()/clamp()/swap()!)
        if (cur.kind() == TK_AUTO_TYPE || (cur.kind() == TK_CONST && cur.kind(1) == TK_AUTO_TYPE)) {
            if (cur.kind() == TK_CONST) cur.pos++;
            cur.pos++; // consume __auto_type
            if (cur.kind() == TK_IDENT) {
                uint32_t nt = cur.pos++;
                cur.match(TK_ASSIGN);
                uint32_t is = cur.pos;
                ExprVal rhs = gen_assign(depth + 1);
                uint32_t ie = cur.pos;
                uint32_t decl_tid = ty_decay(*env, rhs.type_id);
                const TypeRec& vt = env->types[decl_tid];
                int32_t slot = alloc_stack(vt.size ? vt.size : 8, vt.align ? vt.align : 8);
                emit_store(decl_tid, RBP, slot);
                int64_t l_kval = 0; uint8_t l_kk = 0;
                if (is < ie && !ty_is_agg(vt) && !ty_is_float(vt) && is_range_pure_const(is, ie, l_kval)) {
                    l_kk = 1;
                }
                if (!over_local(cur.vals[nt], cur.offs[nt], cur.lens[nt], decl_tid, slot))
                    add_local(cur.vals[nt], cur.offs[nt], cur.lens[nt], decl_tid, slot, 0, l_kval, l_kk, -1);
            }
            cur.match(TK_SEMI);
            return;
        }
        // Fast-path: simple primitive scalar local decl `[const] (int|unsigned int|long|unsigned long|float|double|bool) name ( ; | = imm/local ; )`!
        // Skips parse_type_specifiers (75KB) + VLA scan + parse_declarator (98KB) + skip_gnu_attrs + gen_local_init (64KB)!
        {
            uint32_t fp = cur.pos;
            if (fp < cur.end && __ldg(cur.kinds + fp) == TK_CONST) fp++;
            uint32_t ftid = UINT32_MAX;
            if (fp < cur.end) {
                uint8_t fk0 = __ldg(cur.kinds + fp);
                if (fk0 == TK_INT_KW)        { ftid = TID_I32; fp++; }
                else if (fk0 == TK_LONG)     { ftid = TID_I64; fp++; }
                else if (fk0 == TK_FLOAT_KW) { ftid = TID_F32; fp++; }
                else if (fk0 == TK_DOUBLE)   { ftid = TID_F64; fp++; }
                else if (fk0 == TK_BOOL)     { ftid = TID_BOOL; fp++; }
                else if (fk0 == TK_UNSIGNED && fp + 1u < cur.end) {
                    uint8_t fk1 = __ldg(cur.kinds + fp + 1u);
                    if (fk1 == TK_INT_KW)   { ftid = TID_U32; fp += 2u; }
                    else if (fk1 == TK_LONG){ ftid = TID_U64; fp += 2u; }
                }
            }
            if (ftid != UINT32_MAX && fp + 1u < cur.end && __ldg(cur.kinds + fp) == TK_IDENT) {
                uint8_t fk_after = __ldg(cur.kinds + fp + 1u);
                if (fk_after == TK_SEMI) {
                    const TypeRec& vt = env->types[ftid];
                    int32_t slot = alloc_stack(vt.size ? vt.size : 8, vt.align ? vt.align : 8);
                    add_local(__ldg(cur.vals + fp), __ldg(cur.offs + fp), __ldg(cur.lens + fp), ftid, slot, 0, 0, 0, -1);
                    cur.pos = fp + 2u;
                    return;
                }
                if (fk_after == TK_ASSIGN) {
                    uint32_t save_p = cur.pos;
                    cur.pos = fp + 2u;
                    uint32_t r_next = 0, r_tid = 0; int64_t r_iv = 0; int32_t r_slot = 0;
                    if (try_peek_imm_leaf(r_next, r_iv, r_tid) &&
                        r_next < cur.end && __ldg(cur.kinds + r_next) == TK_SEMI &&
                        (ftid != TID_BOOL || r_iv == 0 || r_iv == 1)) {
                        const TypeRec& vt = env->types[ftid];
                        int32_t slot = alloc_stack(vt.size ? vt.size : 8, vt.align ? vt.align : 8);
                        uint8_t l_kk = (!ty_is_float(vt)) ? 1u : 0u;
                        add_local(__ldg(cur.vals + fp), __ldg(cur.offs + fp), __ldg(cur.lens + fp), ftid, slot, 0, r_iv, l_kk, -1);
                        a.mov_ri64(RAX, (uint64_t)r_iv);
                        emit_cast(r_tid, ftid);
                        emit_store(ftid, RBP, slot);
                        cur.pos = r_next + 1u;
                        return;
                    }
                    if (!is_kernel_model() && try_peek_local_scalar_leaf(r_next, r_slot, r_tid) &&
                        r_next < cur.end && __ldg(cur.kinds + r_next) == TK_SEMI) {
                        const TypeRec& vt = env->types[ftid];
                        int32_t slot = alloc_stack(vt.size ? vt.size : 8, vt.align ? vt.align : 8);
                        add_local(__ldg(cur.vals + fp), __ldg(cur.offs + fp), __ldg(cur.lens + fp), ftid, slot, 0, 0, 0, -1);
                        emit_load(r_tid, RBP, r_slot);
                        emit_cast(r_tid, ftid);
                        emit_store(ftid, RBP, slot);
                        cur.pos = r_next + 1u;
                        return;
                    }
                    cur.pos = save_p;
                }
            }
        }
        uint16_t flags = 0, align_ov = 0;
        DeclAttrInfo base_attr{};
        LocalTypedefTable lt = get_ltabs();
        const uint32_t spec_p = cur.pos;
        uint32_t base_tid = parse_type_specifiers(cur, *env, flags, align_ov, 0, &lt, &base_attr);
        // (a type name that was declared volatile at file scope says it as well)
        if (fx_vol != nullptr)
            for (uint32_t p = spec_p; p < cur.pos && p < spec_p + 8u; p++)
                if (cur.ts->d_kind[p] == TK_IDENT && fxv_has(fx_vol, cur.ts->d_val[p], FXV_TYPE)) flags |= SF_VOLATILE;
        if (cur.match(TK_SEMI)) return;

        while (cur.pos < cur.end && cur.kind() != TK_SEMI && cur.kind() != TK_EOF) {
            // Check for C99 VLA `Type name[runtime_expr]`!
            uint32_t name_tok = UINT32_MAX;
            // Quick check for simple VLA: `IDENT [ non_const_expr ]`
            bool is_vla = false;
            uint32_t decl_tid = base_tid;
            if (cur.kind() == TK_IDENT && cur.kind(1) == TK_LBRACK && cur.kind(2) != TK_RBRACK) {
                // Probe if bracket contains non-constant runtime expression (contains a local var)
                uint32_t p = cur.pos + 2;
                int bd = 1;
                while (p < cur.end && bd > 0) {
                    uint8_t pk = cur.ts->d_kind[p];
                    if (pk == TK_LBRACK) bd++;
                    else if (pk == TK_RBRACK) { bd--; if (bd == 0) break; }
                    else if (pk == TK_SIZEOF || pk == TK_ALIGNOF || pk == TK_BUILTIN_OFFSETOF || pk == TK_TYPEOF) {
                        // sizeof(local_var) / alignof / offsetof / typeof are compile-time constants, NOT VLAs!
                        p = unevaluated_end(cur, p);
                        continue;
                    }
                    else if (pk == TK_IDENT) {
                        int32_t li = find_local(cur.ts->d_val[p], cur.ts->d_src + cur.ts->d_off[p], cur.ts->d_len[p]);
                        if (li >= 0 && sc->locals[li].kind != 2 && sc->locals[li].kind != 3) is_vla = true;
                        else {
                            int32_t gs = tu_find_sym(*env, cur.ts->d_src, env->sym_hash, cur.ts->d_val[p], cur.ts->d_src + cur.ts->d_off[p], cur.ts->d_len[p]);
                            if (gs >= 0 && env->syms[gs].kind == SYM_VAR) is_vla = true;
                        }
                    }
                    p++;
                }
            }

            if (is_vla) {
                name_tok = cur.pos++;
                cur.match(TK_LBRACK);
                { const ExprVal nv = gen_expr(depth + 1); emit_cast(ty_decay(*env, nv.type_id), TID_I64); }   // count in RAX
                cur.match(TK_RBRACK);
                // Only `T a[n]` is implemented: a second dimension (`T a[n][m]`) is not.
                if (cur.kind() == TK_LBRACK) tu_diag(*env, TUD_VLA);
                DeclAttrInfo vattr = base_attr;
                uint16_t vflags = flags, val = align_ov;
                skip_gnu_attrs(cur, *env, vflags, val, &vattr.asm_off, &vattr.asm_len, &vattr);
                if (vattr.cleanup_len || vattr.mode) tu_diag(*env, TUD_VLA);
                if (env->types[base_tid].align > val) val = env->types[base_tid].align;
                uint32_t esz = env->types[base_tid].size ? env->types[base_tid].size : 1;
                if (esz > 1) a.imul_rri64(RAX, RAX, (int32_t)esz);
                int32_t ptr_slot = alloc_stack(16, 8);       // [slot] = address, [slot + 8] = size in bytes (for sizeof)
                a.mov_mr64(RBP, ptr_slot + 8, RAX);
                vla_in_loop();
                const bool over = val > (is_kernel_model() ? 8u : 16u);
                if (over) a.add_ri64(RAX, (int32_t)val);
                gen_stack_block();
                if (over) { a.add_ri64(RAX, (int32_t)val - 1); a.and_ri64(RAX, -(int32_t)val); }
                a.mov_mr64(RBP, ptr_slot, RAX);
                add_local(cur.ts->d_val[name_tok], cur.ts->d_off[name_tok], cur.ts->d_len[name_tok],
                          tu_make_ptr(*env, base_tid), ptr_slot, 4, 0, 0, -(int32_t)val);
                if (!cur.match(TK_COMMA)) break;
                continue;
            }

            decl_tid = parse_declarator(cur, *env, base_tid, name_tok, false, 0, &lt);
            if (env->types[decl_tid].kind == TY_FUNC && cur.kind() == TK_LBRACE) { tu_nested_function(*env); cur.skip_balanced(TK_LBRACE, TK_RBRACE); return; }
            // A variably modified type other than the plain `T a[n]` above (`T *a[n]`, `T (*p)[n]`, ...).
            if (ty_has_vla(*env, decl_tid) && !(flags & SF_EXTERN)) tu_diag(*env, TUD_VLA);
            DeclAttrInfo dattr = base_attr;
            uint16_t dflags = flags, dalign = align_ov;
            skip_gnu_attrs(cur, *env, dflags, dalign, &dattr.asm_off, &dattr.asm_len, &dattr);
            decl_tid = ty_apply_mode(*env, decl_tid, dattr.mode);

            if (dattr.tls && (!(flags & (SF_STATIC | SF_EXTERN)) || env->types[decl_tid].kind == TY_FUNC)) tu_diag(*env, TUD_THREAD_LOCAL);
            if (name_tok != UINT32_MAX) {
                uint64_t nh = cur.ts->d_val[name_tok];
                uint32_t no = cur.ts->d_off[name_tok];
                uint32_t nl = cur.ts->d_len[name_tok];

                if (flags & SF_TYPEDEF) {
                    decl_tid = tu_typedef_aligned(*env, decl_tid, dalign);
                    add_local(nh, no, nl, decl_tid, 0, 2);
                    if (num_ltypedefs < 128) {
                        sc->ltypedefs[num_ltypedefs++] = {nh, tag_cur_off(no), nl, decl_tid};
                    }
                } else if (flags & SF_EXTERN || env->types[decl_tid].kind == TY_FUNC) {
                    // Extern local declaration -> ensure global sym exists
                    int32_t sid = tu_find_sym(*env, cur.ts->d_src, env->sym_hash, nh, cur.ts->d_src + no, nl);
                    if (sid < 0) {
                        SymRec sr{};
                        sr.name_hash = nh; sr.name_off = tag_cur_off(no); sr.name_len = nl;
                        sr.type_id = decl_tid;
                        sr.kind = (env->types[decl_tid].kind == TY_FUNC) ? SYM_FUNC : SYM_VAR;
                        sr.linkage = LINK_EXTERN; sr.section = SEC_UNDEF;
                        sid = tu_add_sym(*env, env->sym_hash, sr);
                    }
                    if (sid >= 0 && dattr.tls) env->syms[sid].tls = 1;
                    // behind a local of the same name: in this block the name means the global
                    if (sid >= 0 && env->syms[sid].kind == SYM_VAR && find_local(nh, cur.ts->d_src + no, nl) >= 0)
                        add_local(nh, tag_cur_off(no), nl, env->types[env->syms[sid].type_id].is_complete ? env->syms[sid].type_id : decl_tid, sid, 1);
                } else if (flags & SF_STATIC) {
                    // Static local variable -> emit into TU .data / .bss with unique synthetic name!
                    bool has_init = cur.match(TK_ASSIGN);
                    if (dattr.tls) tls_decl(*env, dattr, dflags, has_init);
                    if (has_init && env->types[decl_tid].kind == TY_ARRAY && !env->types[decl_tid].is_complete) {
                        uint32_t cnt = 0;
                        const TypeRec& bt = env->types[env->types[decl_tid].base];
                        if ((!ty_is_int(bt) && !ty_is_float(bt)) || !try_count_static_int_array_fast(cnt)) {
                            cnt = init_len(decl_tid, false);
                        }
                        decl_tid = tu_make_array(*env, env->types[decl_tid].base, cnt, true);
                    }
                    const TypeRec& vt = env->types[decl_tid];
                    uint32_t al = (align_ov > vt.align) ? align_ov : (vt.align ? vt.align : 1);
                    uint32_t sz = vt.size ? vt.size : 8;
                    if (has_init && vt.kind == TY_STRUCT) sz += struct_flex_extra_bytes(cur, *env, decl_tid);

                    // Create unique synthetic name "L$<func_sym>$<seq>" in env->synth_names
                    uint32_t seq = static_seq++;
                    char nbuf[64];
                    int npos = 0;
                    nbuf[npos++] = '.'; nbuf[npos++] = 'L'; nbuf[npos++] = 's';
                    uint32_t v1 = func_sym_id, v2 = seq;
                    char tmp[16]; int k = 0;
                    do { tmp[k++] = '0' + (v1 % 10); v1 /= 10; } while (v1);
                    while (k--) nbuf[npos++] = tmp[k];
                    nbuf[npos++] = '_'; k = 0;
                    do { tmp[k++] = '0' + (v2 % 10); v2 /= 10; } while (v2);
                    while (k--) nbuf[npos++] = tmp[k];

                    uint32_t soff = atomicAdd(&env->synth_used, (uint32_t)npos + 1);
                    if (soff + npos < env->synth_cap) {
                        for (int c = 0; c < npos; c++) env->synth_names[soff + c] = nbuf[c];
                        env->synth_names[soff + npos] = '\0';
                    }

                    SymRec sr{};
                    sr.name_hash = fnv1a_hash(nbuf, (uint32_t)npos);
                    sr.name_off  = soff | 0x80000000u; // flag: lives in env->synth_names!
                    sr.name_len  = (uint32_t)npos;
                    sr.type_id   = decl_tid;
                    sr.kind      = SYM_VAR;
                    sr.linkage   = LINK_STATIC;
                    sr.is_defined = 1;
                    sr.tls = dattr.tls;

                    if (has_init) {
                        uint32_t sec_off_t = tag_cur_off(dattr.sec_off);
                        uint8_t ssec = (dattr.sec_len > 0)
                            ? tu_get_or_add_custom_sec(*env, cur.src, sec_off_t, dattr.sec_len, false, (dflags & SF_CONST) != 0, false, al)
                            : SEC_DATA;
                        uint32_t doff = tu_alloc_data(*env, sz, al);
                        for (uint32_t z = 0; z < sz && doff + z < env->data_cap; z++) env->data[doff + z] = 0;
                        // Register symbol & local BEFORE emit_global_init so self-referential initializers
                        // (e.g. `LIST_HEAD_INIT(fn##_na.list)` in `register_nmi_handler`) resolve to `sym_idx`!
                        sr.section = ssec;
                        sr.val = (int64_t)doff;
                        uint32_t sym_idx = atomicAdd(&env->num_syms, 1u);
                        if (sym_idx < env->max_syms) env->syms[sym_idx] = sr;
                        if (ssec >= SEC_FIRST_CUSTOM && env->cdata_items) {
                            uint32_t ci = atomicAdd(&env->num_cdata_items, 1u);
                            if (ci < env->max_cdata_items) env->cdata_items[ci] = {sym_idx, doff, sz, al, 0, (uint8_t)(ssec - SEC_FIRST_CUSTOM), {0,0,0}};
                        }
                        note_decl_align(*env, (int32_t)sym_idx, dalign);
                        add_local(nh, no, nl, decl_tid, (int32_t)sym_idx, 1);
                        bool deferred_init = false;
#ifdef GPUCC_ARCH_D_ONLY
                        if (d_def_static && d_def_static_cnt && num_ltypedefs == 0 && cur.ts->d_match &&
                            cur.kind() == TK_LBRACE && env->types[decl_tid].kind == TY_ARRAY) {
                            const TypeRec& dat = env->types[decl_tid];
                            const TypeRec& det = env->types[dat.base];
                            bool d_fp = (det.kind == TY_F32 || det.kind == TY_F64);
                            uint32_t drb = __ldg(cur.ts->d_match + cur.pos);
                            if ((d_fp || (ty_is_int(det) && (det.size == 1 || det.size == 2 || det.size == 4 || det.size == 8))) &&
                                drb != UINT32_MAX && drb < cur.end && (drb - cur.pos) >= 8192u) {
                                uint32_t di = atomicAdd(d_def_static_cnt, 1u);
                                if (di < DEF_STATIC_CAP) {
                                    uint8_t is_pch_ts = (pch_ts && cur.ts == pch_ts) ? 1u : 0u;
                                    d_def_static[di] = { tu_id, doff, decl_tid, cur.pos, drb, dat.array_len, is_pch_ts, ssec, 0u };
                                    cur.pos = drb + 1u;
                                    deferred_init = true;
                                }
                            }
                        }
#endif
                        if (!deferred_init) {
                            uint32_t save_init_p = cur.pos;
                            if (!try_emit_static_int_array_fast(doff, decl_tid)) {
                                cur.pos = save_init_p;
                                for (uint32_t z = 0; z < sz && doff + z < env->data_cap; z++) env->data[doff + z] = 0;
                                LocalTypedefTable lt_g = get_ltabs();
                                emit_global_init(cur, *env, doff, decl_tid, 0, ssec, &lt_g);
                            }
                        }
                    } else {
                        uint32_t sec_off_t = tag_cur_off(dattr.sec_off);
                        uint8_t ssec = (dattr.sec_len > 0)
                            ? tu_get_or_add_custom_sec(*env, cur.src, sec_off_t, dattr.sec_len, false, (dflags & SF_CONST) != 0, true, al)
                            : SEC_BSS;
                        sr.section = ssec;
                        if (ssec >= SEC_FIRST_CUSTOM) sr.val = 0LL;
                        else if (ssec == SEC_DATA) sr.val = (int64_t)tu_alloc_data(*env, sz, al);
                        else if (ssec == SEC_RODATA) sr.val = (int64_t)tu_alloc_rodata(*env, sz, al, true);
                        else sr.val = (int64_t)tu_alloc_bss(*env, sz, al);
                        uint32_t sym_idx = atomicAdd(&env->num_syms, 1u);
                        if (sym_idx < env->max_syms) env->syms[sym_idx] = sr;
                        if (ssec >= SEC_FIRST_CUSTOM && env->cdata_items) {
                            uint32_t ci = atomicAdd(&env->num_cdata_items, 1u);
                            if (ci < env->max_cdata_items) env->cdata_items[ci] = {sym_idx, UINT32_MAX, sz, al, 0, (uint8_t)(ssec - SEC_FIRST_CUSTOM), {0,0,0}};
                        }
                        note_decl_align(*env, (int32_t)sym_idx, dalign);
                        add_local(nh, no, nl, decl_tid, (int32_t)sym_idx, 1);
                    }
                } else {
                    // Normal stack local variable
                    decl_tid = ty_unmark(*env, decl_tid);
                    bool has_init = cur.match(TK_ASSIGN);
                    if (has_init && env->types[decl_tid].kind == TY_ARRAY && !env->types[decl_tid].is_complete) {
                        uint32_t cnt = init_len(decl_tid, true);
                        decl_tid = tu_make_array(*env, env->types[decl_tid].base, cnt, true);
                    }
                    const TypeRec& vt = env->types[decl_tid];
                    uint32_t al = (dalign > vt.align) ? dalign : (vt.align ? vt.align : 8);
                    const bool over = al > 8u && (dattr.cleanup_len > 0 || seen_address(nh, decl_tid)) && over_aligned(decl_tid, al) && !((dflags & SF_REGISTER) && dattr.asm_len > 0);
                    const uint32_t room = (vt.size ? vt.size : 8) + (over ? al : 0u);
                    int32_t slot = over ? over_slot(vt.size ? vt.size : 8, al) : alloc_stack(vt.size ? vt.size : 8, al);
                    if (dflags & SF_VOLATILE) {
                        // Mark volatile slot as address-taken so GPU RegAlloc NEVER promotes it!
                        a.lea(R11, RBP, slot, room);
                    }
                    {
                        // The optimizer takes that `lea` for dead: tell it as well. `volatile T* p` is no volatile
                        // object, `T* volatile p` is one.
                        uint32_t et = decl_tid;
                        while (env->types[et].kind == TY_ARRAY) et = env->types[et].base;
                        const bool ptr = env->types[et].kind == TY_PTR && et != base_tid;
                        const bool ptr_vol = name_tok != UINT32_MAX && name_tok > spec_p &&
                                             (cur.ts->d_kind[name_tok - 1u] == TK_VOLATILE || (cur.ts->d_kind[name_tok - 1u] == TK_CONST && cur.ts->d_kind[name_tok - 2u] == TK_VOLATILE));
                        if (ptr ? ptr_vol : (dflags & SF_VOLATILE) != 0) a.frame_volatile(slot, room);
                    }
                    uint8_t l_kk = 0;
                    int32_t l_ksym = -1;
                    int64_t l_kval = 0;
                    // Local explicit register variable: `register unsigned long __val_gu asm("%rdx");` (get_user/put_user!)
                    if ((dflags & SF_REGISTER) && dattr.asm_len > 0) {
                        const char* rn = tu_str_ptr(*env, cur.src, dattr.asm_off);
                        uint32_t rl = dattr.asm_len;
                        if (rl > 0 && rn[0] == '%') { rn++; rl--; }
                        int8_t rr = -1;
                        if (dev_streq_cstr(rn, rl, "rax") || dev_streq_cstr(rn, rl, "eax") || dev_streq_cstr(rn, rl, "ax") || dev_streq_cstr(rn, rl, "al")) rr = RAX;
                        else if (dev_streq_cstr(rn, rl, "rcx") || dev_streq_cstr(rn, rl, "ecx") || dev_streq_cstr(rn, rl, "cx") || dev_streq_cstr(rn, rl, "cl")) rr = RCX;
                        else if (dev_streq_cstr(rn, rl, "rdx") || dev_streq_cstr(rn, rl, "edx") || dev_streq_cstr(rn, rl, "dx") || dev_streq_cstr(rn, rl, "dl")) rr = RDX;
                        else if (dev_streq_cstr(rn, rl, "rbx") || dev_streq_cstr(rn, rl, "ebx") || dev_streq_cstr(rn, rl, "bx") || dev_streq_cstr(rn, rl, "bl")) rr = RBX;
                        else if (dev_streq_cstr(rn, rl, "rsi") || dev_streq_cstr(rn, rl, "esi") || dev_streq_cstr(rn, rl, "si")) rr = RSI;
                        else if (dev_streq_cstr(rn, rl, "rdi") || dev_streq_cstr(rn, rl, "edi") || dev_streq_cstr(rn, rl, "di")) rr = RDI;
                        else if (dev_streq_cstr(rn, rl, "rsp") || dev_streq_cstr(rn, rl, "esp")) rr = RSP;
                        else if (dev_streq_cstr(rn, rl, "rbp") || dev_streq_cstr(rn, rl, "ebp")) rr = RBP;
                        else if (dev_streq_cstr(rn, rl, "r8")  || dev_streq_cstr(rn, rl, "r8d"))  rr = R8;
                        else if (dev_streq_cstr(rn, rl, "r9")  || dev_streq_cstr(rn, rl, "r9d"))  rr = R9;
                        else if (dev_streq_cstr(rn, rl, "r10") || dev_streq_cstr(rn, rl, "r10d")) rr = R10;
                        else if (dev_streq_cstr(rn, rl, "r11") || dev_streq_cstr(rn, rl, "r11d")) rr = R11;
                        else if (dev_streq_cstr(rn, rl, "r12") || dev_streq_cstr(rn, rl, "r12d")) rr = R12;
                        else if (dev_streq_cstr(rn, rl, "r13") || dev_streq_cstr(rn, rl, "r13d")) rr = R13;
                        else if (dev_streq_cstr(rn, rl, "r14") || dev_streq_cstr(rn, rl, "r14d")) rr = R14;
                        else if (dev_streq_cstr(rn, rl, "r15") || dev_streq_cstr(rn, rl, "r15d")) rr = R15;
                        if (rr >= 0) { l_kk = 3; l_ksym = (int32_t)rr; }
                    }
                    // GNU `__attribute__((cleanup(fn)))` (Linux 6.12 `guard()` / `scoped_guard()` / `CLASS()`!)
                    if (l_kk == 0 && dattr.cleanup_len > 0) {
                        int32_t csid = tu_find_sym(*env, cur.src, env->sym_hash,
                                                   dattr.cleanup_hash, cur.src + dattr.cleanup_off, dattr.cleanup_len);
                        if (csid >= 0) {
                            l_kk = 4;
                            l_ksym = csid;
                            l_kval = (int64_t)cur.pos;   // where its region starts (cleanups_to_label)
                            env->syms[csid].is_referenced |= 1u;
                        }
                    }
                    if (over || l_kk == 4) l_kval = (int64_t)(((uint64_t)al << 32) | (l_kk == 4 ? (uint32_t)l_kval : 0u));
                    else if (l_kk == 0 && has_init && !ty_is_agg(vt) && vt.kind != TY_ARRAY && cur.kind() != TK_LBRACE) {
                        if (!is_kernel_model()) {
                            uint8_t ik0 = cur.kind();
                            uint8_t ik1 = cur.kind(1);
                            if ((ik0 == TK_INT || ik0 == TK_CHAR) && (ik1 == TK_SEMI || ik1 == TK_COMMA) &&
                                !ty_is_float(vt) && !(dflags & SF_VOLATILE)) {
                                l_kk = 1; l_kval = (int64_t)cur.tok_val();
                            }
                        } else {
                        uint32_t is = cur.pos, ie = cur.pos;
                        int pd = 0, bd = 0;
                        while (ie < cur.end) {
                            uint8_t tk = cur.kinds[ie];
                            if (tk == TK_LPAREN) pd++;
                            else if (tk == TK_RPAREN) { if (pd > 0) pd--; else break; }
                            else if (tk == TK_LBRACE) bd++;
                            else if (tk == TK_RBRACE) { if (bd > 0) bd--; else break; }
                            else if ((tk == TK_COMMA || tk == TK_SEMI) && pd == 0 && bd == 0) break;
                            ie++;
                        }
                        uint32_t gsid = 0; int64_t gadd = 0;
                        int64_t cval = 0;
                        if (!ty_is_float(vt) && !(dflags & SF_VOLATILE) && if_cond_maybe_const(is, ie) && is_range_const_bool(is, ie, cval)) {
                            l_kk = 1; l_kval = cval;
                        } else if ((vt.kind == TY_I8 || vt.kind == TY_I16 || vt.kind == TY_I32 || vt.kind == TY_I64) && !(dflags & SF_VOLATILE) &&
                                   is < ie && cur.kinds[is] == TK_BUILTIN_OBJ_SIZE && is + 1 < ie && cur.kinds[is + 1] == TK_LPAREN) {
                            // `int sz = __builtin_object_size(addr, type)`: fold unknown size to -1 (type 0/1) or 0 (type 2/3)
                            // for signed integer locals (e.g. Linux `check_copy_size` eliminating `__bad_copy_from`/`__bad_copy_to`).
                            TokCursor oc{cur.ts, is + 2, ie, cur.dscr};
                            int d = 0;
                            while (oc.pos < oc.end) {
                                uint8_t tk = oc.kind();
                                if (tk == TK_LPAREN) d++;
                                else if (tk == TK_RPAREN) { if (d == 0) break; d--; }
                                else if (tk == TK_COMMA && d == 0) break;
                                oc.pos++;
                            }
                            int64_t os_type = 0;
                            if (oc.match(TK_COMMA)) os_type = const_expr_here(oc);
                            l_kk = 1;
                            l_kval = (os_type & 2) ? 0LL : -1LL;
                        } else if (try_extract_global_sym_expr(is, ie, false, gsid, gadd)) {
                            l_kk = 2; l_ksym = (int32_t)gsid; l_kval = gadd;
                        }
                        }
                    }
                    if (!over && dalign > vt.align && l_ksym < 0) l_ksym = -(int32_t)al;      // (see var_align)
                    int64_t fixed_v = 0;
                    const bool fixed = has_init && !over && dalign <= vt.align && l_kk <= 1 && (dflags & (SF_CONST | SF_VOLATILE | SF_REGISTER)) == SF_CONST && fixed_type(decl_tid) && fixed_init(fixed_v) && known_fit(decl_tid, fixed_v);
                    if (fixed) { l_kk = 0; l_kval = 0; }
                    add_local(nh, no, nl, decl_tid, slot, over ? 5 : 0, l_kval, l_kk, l_ksym);
                    const uint32_t fixed_li = num_locals - 1u;
                    if (has_init && over) over_init(decl_tid, slot, al, depth + 1);
                    else if (has_init) {
                        bool fast_init_done = false;
                        if (!ty_is_agg(vt) && vt.kind != TY_ARRAY && cur.kind() != TK_LBRACE) {
                            uint32_t r_next = 0, r_tid = 0; int64_t r_iv = 0; int32_t r_slot = 0;
                            if (try_peek_imm_leaf(r_next, r_iv, r_tid)) {
                                uint8_t nk = (r_next < cur.end) ? __ldg(cur.kinds + r_next) : TK_EOF;
                                if (nk == TK_SEMI || nk == TK_COMMA) {
                                    a.mov_ri64(RAX, (uint64_t)r_iv);
                                    emit_cast(r_tid, decl_tid);
                                    emit_store(decl_tid, RBP, slot);
                                    cur.pos = r_next;
                                    fast_init_done = true;
                                }
                            } else if (try_peek_local_scalar_leaf(r_next, r_slot, r_tid)) {
                                uint8_t nk = (r_next < cur.end) ? __ldg(cur.kinds + r_next) : TK_EOF;
                                if (nk == TK_SEMI || nk == TK_COMMA) {
                                    emit_load(r_tid, RBP, r_slot);
                                    emit_cast(r_tid, decl_tid);
                                    emit_store(decl_tid, RBP, slot);
                                    cur.pos = r_next;
                                    fast_init_done = true;
                                }
                            }
                        }
                        if (!fast_init_done) gen_local_init(decl_tid, slot, false, depth + 1);
                    }
                    if (fixed) fixed_local(fixed_li, fixed_v);
                }
            }
            if (!cur.match(TK_COMMA)) break;
        }
        cur.match(TK_SEMI);
    }


    // ---- Computed goto (GNU C labels as values) ----
    // The value of `&&label` is not a code address but the label's 1-based number among the labels of
    // this function whose address is taken (0, a null pointer, is no label). `goto *e` evaluates e and
    // dispatches on that number through a jump table in the code (IR_JTAB, as a dense switch does), or
    // through a chain of compares in kernel builds, which have no jump tables. So label values need no
    // relocations, tables of them (`static void *t[] = { &&a, &&b }`) are plain data, differences of two
    // labels and sums of a label and such a difference work, and every pass that walks the control flow
    // sees each address-taken label as a successor of each `goto *`, because the table entries are
    // ordinary branches. What it does not give: a value that is meaningful outside the function
    // (printing it, comparing it with a code address) - nothing GNU C promises either.
    //
    // The list is built from the tokens of the whole body before any code is generated, so that every
    // thread compiling a part of the function numbers the labels alike.
    __device__ __noinline__ void scan_addr_labels(uint32_t s, uint32_t e) {
        sc->num_llab = 0u; sc->llab_addr = false;
        num_alabels = 0; cg_entries = 0; cg_shared_head = UINT32_MAX;
        cgt_h = 0ull; cgt_l = cgt_n = cgt_tok = 0u; cg_shared_tab = UINT32_MAX; cgt_shared_tok = 0u;
        sc->dscr.fn_alabels = sc->alabels; sc->dscr.fn_num_alabels = 0;
        // Names that stand in front of a `:` anywhere in the body, as a 256-bit filter, built when the
        // first `) && name` is met: almost every such name is a variable, and looking for its `name:`
        // through the whole body each time made this scan quadratic (SQLite: +30 ms of parse time).
        uint64_t colon_names[4] = {0ull, 0ull, 0ull, 0ull};
        bool colon_names_ready = false;
        for (uint32_t p = s; p + 1u < e; p++) {
            if (__ldg(cur.kinds + p) != TK_LAND || __ldg(cur.kinds + p + 1u) != TK_IDENT) continue;
            // `x && y` is the binary operator: the token before a unary `&&` cannot end an operand.
            const uint8_t pk = (p > s) ? __ldg(cur.kinds + p - 1u) : (uint8_t)TK_LBRACE;
            if (pk == TK_IDENT || pk == TK_INT || pk == TK_CHAR || pk == TK_STR || pk == TK_FLOAT || pk == TK_RBRACK) continue;
            const uint64_t h = __ldg(cur.vals + p + 1u); const uint32_t l = __ldg(cur.lens + p + 1u);
            if (pk == TK_RPAREN) {
                // `(void *)&&lab` or `(a) && lab`: a label only if the function defines `lab:` somewhere.
                if (!colon_names_ready) {
                    for (uint32_t q = s; q + 1u < e; q++)
                        if (__ldg(cur.kinds + q) == TK_IDENT && __ldg(cur.kinds + q + 1u) == TK_COLON) {
                            const uint64_t ch = __ldg(cur.vals + q);
                            colon_names[(ch >> 6) & 3u] |= 1ull << (ch & 63u);
                        }
                    colon_names_ready = true;
                }
                if (!((colon_names[(h >> 6) & 3u] >> (h & 63u)) & 1ull)) continue;
                bool def = false;
                for (uint32_t q = s; q + 1u < e && !def; q++)
                    def = (__ldg(cur.kinds + q) == TK_IDENT && __ldg(cur.kinds + q + 1u) == TK_COLON &&
                           __ldg(cur.vals + q) == h && __ldg(cur.lens + q) == l);
                if (!def) continue;
            }
            bool seen = false;
            for (uint32_t i = 0; i < num_alabels && !seen; i++) seen = (sc->alabels[i].hash == h && sc->alabels[i].len == l);
            if (seen) continue;
            if (num_alabels >= FC_MAX_ALABELS) { tu_diag(*env, TUD_COMPUTED_GOTO); break; }
            sc->alabels[num_alabels++] = {h, tag_cur_off(__ldg(cur.offs + p + 1u)), l};
        }
        sc->dscr.fn_num_alabels = num_alabels;
    }

    // The dispatch itself: label number in RAX. Entry k of the table is patched to label k when the
    // function's gotos are resolved (until then it is an unresolved goto like any other, which is what
    // the parallel compilation of a split function looks for); a number that is no label (0, or
    // anything out of range) traps.
    __device__ __noinline__ void emit_label_dispatch() {
        const uint32_t n = num_alabels;
        if (sc->llab_addr) { tu_diag(*env, TUD_COMPUTED_GOTO); return; }   // (the address of a label of one block)
        if (num_gotos + n > FC_MAX_GOTOS) { tu_diag(*env, TUD_COMPUTED_GOTO); return; }
        cg_entries += n + 6u;
#ifdef GPUCC_ARCH_D_ONLY
        if (cf_jump_tables(env->compile_flags)) {
            a.cmp_ri64(RAX, (int32_t)n);
            const uint32_t ja = a.jcc_rel32(CC_A);
            a.jtab(RAX, RCX);
            const uint32_t trap = a.pos + n + 2u;      // behind the n + 1 entries and the closing jump
            a.patch_branch(a.jtab_ent(0u), trap);
            for (uint32_t k = 0; k < n; k++) {
                const uint32_t e = a.jtab_ent(k + 1u);
                sc->gotos[num_gotos++] = {sc->alabels[k].hash, sc->alabels[k].off, sc->alabels[k].len, e, cur_inline_id};
            }
            a.patch_branch(a.jmp_rel32(), trap);        // never taken; ends the table for the control-flow passes
            a.patch_branch(ja, trap);
            a.ud2();
            return;
        }
#endif
        for (uint32_t k = 0; k < n; k++) {
            a.cmp_ri64(RAX, (int32_t)(k + 1u));
            const uint32_t je = a.jcc_rel32(CC_E);
            sc->gotos[num_gotos++] = {sc->alabels[k].hash, sc->alabels[k].off, sc->alabels[k].len, je, cur_inline_id};
        }
        a.ud2();
    }

    // `goto *tab[i];` where tab is an array of this function that is nothing but `{ &&a, &&b, [7] = &&c, [8 ... 15] = &&d }` and is
    // named nowhere else than in such jumps: nothing can change it, and its contents are known here. The dispatch then goes by i itself,
    // with the jump table in the order of tab. That saves the load of the label's number, and the check of it (an i outside of tab is
    // undefined). Interpreters are written like this (Lua, CPython, QuickJS, Ruby).
    // tok: the name. Leaves the table in sc->cg_map and returns its number of entries, 0: another kind of table.
    __device__ __noinline__ uint32_t cg_table(uint32_t tok) {
        const uint64_t h = __ldg(cur.vals + tok); const uint32_t l = __ldg(cur.lens + tok);
        if (cgt_l == l && cgt_h == h) return cgt_n;
        cgt_h = h; cgt_l = l; cgt_n = 0u; cgt_tok = 0u;
        const uint32_t* dm = cur.ts->d_match;
        if (!dm || cur.ts != fn_ts || tok < fn_tok_start || tok >= fn_tok_end || !cf_hosted_opt(env->compile_flags) || (env->tgt.fe_off & FE_NO_LABEL_TABLE)) return 0u;
        uint32_t decl = 0u;
        for (uint32_t p = fn_tok_start + 1u; p < fn_tok_end; p++) {
            if (__ldg(cur.kinds + p) != TK_IDENT || __ldg(cur.vals + p) != h || __ldg(cur.lens + p) != l) continue;
            const uint32_t m = __ldg(cur.kinds + p + 1u) == TK_LBRACK ? __ldg(dm + p + 1u) : UINT32_MAX;
            if (m >= fn_tok_end) return 0u;
            uint32_t q = p - 1u, e = m + 1u;
            while (q > fn_tok_start && __ldg(cur.kinds + q) == TK_LPAREN && __ldg(cur.kinds + e) == TK_RPAREN) { q--; e++; }
            if (__ldg(cur.kinds + q) == TK_STAR && __ldg(cur.kinds + q - 1u) == TK_GOTO && __ldg(cur.kinds + e) == TK_SEMI) continue;
            if (decl || __ldg(cur.kinds + m + 1u) != TK_ASSIGN || __ldg(cur.kinds + m + 2u) != TK_LBRACE) return 0u;
            decl = m + 2u;
        }
        if (!decl) return 0u;
        const uint32_t end = __ldg(dm + decl);
        if (end >= fn_tok_end) return 0u;
        for (uint32_t i = 0; i < FC_MAX_CGTAB; i++) sc->cg_map[i] = 0u;
        const uint32_t keep = cur.pos, keep_end = cur.end;
        uint32_t n = 0u; int64_t at = 0; bool ok = true;
        cur.pos = decl + 1u;
        while (ok && cur.pos < end) {
            int64_t last = at;
            if (cur.kind() == TK_LBRACK) {
                const uint32_t close = __ldg(dm + cur.pos);
                LocalTypedefTable lt = get_ltabs();
                cur.pos++;
                at = last = eval_const_expr_lt(cur, *env, &lt, 0);
                if (cur.kind() == TK_ELLIPSIS) { cur.pos++; last = eval_const_expr_lt(cur, *env, &lt, 0); }
                if (cur.pos != close || __ldg(cur.kinds + close + 1u) != TK_ASSIGN) { ok = false; break; }
                cur.pos = close + 2u;
            }
            if (cur.kind() != TK_LAND || cur.kind(1) != TK_IDENT || at < 0 || last < at || last >= (int64_t)FC_MAX_CGTAB) { ok = false; break; }
            const uint64_t lh = __ldg(cur.vals + cur.pos + 1u); const uint32_t ll = __ldg(cur.lens + cur.pos + 1u);
            uint32_t k = 0u;
            if (at > 0 && sc->cg_map[at - 1]) { const uint32_t g = sc->cg_map[at - 1]; if (g < num_alabels && sc->alabels[g].hash == lh && sc->alabels[g].len == ll) k = g; }   // (mostly the next one)
            while (k < num_alabels && !(sc->alabels[k].hash == lh && sc->alabels[k].len == ll)) k++;
            if (k >= num_alabels) { ok = false; break; }
            for (; at <= last; at++) sc->cg_map[at] = (uint16_t)(k + 1u);
            if ((uint32_t)at > n) n = (uint32_t)at;
            cur.pos += 2u;
            if (cur.pos < end && !cur.match(TK_COMMA)) ok = false;
        }
        cur.pos = keep; cur.end = keep_end;
        cgt_tok = decl; cgt_n = ok ? n : 0u;
        return cgt_n;
    }
    // The dispatch by the index of the table in sc->cg_map, in RAX
    __device__ __noinline__ void emit_table_dispatch() {
        const uint32_t n = cgt_n;
        if (sc->llab_addr || num_gotos + n > FC_MAX_GOTOS) { tu_diag(*env, TUD_COMPUTED_GOTO); return; }
        cg_entries += n + 3u;
        a.jtab(RAX, RCX);
        const uint32_t trap = a.pos + n + 1u;          // behind the entries and the closing jump
        for (uint32_t i = 0; i < n; i++) {
            const uint32_t e = a.jtab_ent(i), k = sc->cg_map[i];
            if (k) sc->gotos[num_gotos++] = {sc->alabels[k - 1u].hash, sc->alabels[k - 1u].off, sc->alabels[k - 1u].len, e, cur_inline_id};
            else a.patch_branch(e, trap);
        }
        a.patch_branch(a.jmp_rel32(), trap);
        a.ud2();
    }

    // `goto *expr;` with the cursor behind the `*`.
    __device__ __noinline__ void gen_computed_goto(int depth) {
#ifdef GPUCC_ARCH_D_ONLY
        uint32_t nm = cur.pos;
        while (nm + 1u < cur.end && __ldg(cur.kinds + nm) == TK_LPAREN) nm++;
        if (nm + 1u < cur.end && __ldg(cur.kinds + nm) == TK_IDENT && __ldg(cur.kinds + nm + 1u) == TK_LBRACK && cf_jump_tables(env->compile_flags) &&
            find_local(__ldg(cur.vals + nm), nullptr, __ldg(cur.lens + nm)) >= 0 && cg_table(nm) != 0u && !sc->llab_addr) {
            const uint32_t m = __ldg(cur.ts->d_match + nm + 1u);
            const bool own = num_gotos + 2u * (cgt_n + num_alabels) + 32u <= FC_MAX_GOTOS && cg_entries + cgt_n + 6u <= fn_tok_end - fn_tok_start + 64u;
            if (own || (!par_in_chunk && (cg_shared_tab == UINT32_MAX ? num_gotos + cgt_n + 2u * num_alabels + 32u <= FC_MAX_GOTOS : cgt_shared_tok == cgt_tok))) {
                cur.pos = nm + 2u;
                const ExprVal iv = gen_subscript(depth + 1);
                emit_cast(iv.type_id, TID_I64);
                cur.pos = m + 1u;
                while (cur.kind() == TK_RPAREN) cur.pos++;
                a.frame_kill(0, 1);
                if (own) { emit_table_dispatch(); return; }
                const uint32_t j = a.jmp_rel32();
                a.patch_branch(j, cg_shared_tab);
                cg_shared_tab = j; cgt_shared_tok = cgt_tok; cgt_shared_nm = nm; cgt_shared_n = cgt_n;
                return;
            }
        }
#endif
        gen_expr(depth + 1);
        // Any address-taken label may be the target, also one behind us whose block has ended: the frame
        // markers (see label_back_unsafe) are off for this function.
        a.frame_kill(0, 1);
        const uint32_t n = num_alabels;
        const uint32_t body = fn_tok_end - fn_tok_start;
        // A table at the jump itself (one indirect branch per `goto *`, as interpreters want) while the
        // function's goto list and IR budget have room; after that the jumps share one dispatcher at the
        // end of the function. A part compiled on its own (par_in_chunk) cannot reach that one.
        const bool room = num_gotos + 2u * (n + (cg_shared_tab != UINT32_MAX ? cgt_shared_n : 0u)) + 16u <= FC_MAX_GOTOS && cg_entries + n + 6u <= body + 64u;
#ifdef GPUCC_ARCH_D_ONLY
        if (par_in_chunk && !room) { par_chunk_abort = true; return; }
#endif
        if (room) { emit_label_dispatch(); return; }
#ifdef GPUCC_ARCH_D_ONLY
        const uint32_t j = a.jmp_rel32();
        a.patch_branch(j, cg_shared_head);
        cg_shared_head = j;
#else
        tu_diag(*env, TUD_COMPUTED_GOTO);   // (the other back ends have no shared dispatcher)
#endif
    }

    // ---- Full GNU Extended Inline Assembly (`asm` / `asm volatile` / `asm goto`) ----
    // `asm goto` whose labels stand outside of blocks with cleanup functions: its jumps go to places of their own behind the statement,
    // which run the cleanups and go on to the label. false: not such a statement, nothing was done.
    __device__ __noinline__ bool gen_asm_goto_leaving(int depth) {
        uint32_t p = cur.pos + 1u, n = 0, lab[16]; uint16_t keep[16]; bool go = false, leaves = false;
        while (p < cur.end && (cur.kinds[p] == TK_VOLATILE || cur.kinds[p] == TK_CONST || cur.kinds[p] == TK_INLINE || cur.kinds[p] == TK_GOTO)) go |= cur.kinds[p++] == TK_GOTO;
        if (go && has_cleanup_in(fn_local_base)) {
            int d = 0, colons = 0;
            for (; p < cur.end; p++) {
                const uint8_t k = cur.kinds[p];
                if (k == TK_LPAREN || k == TK_LBRACK || k == TK_LBRACE) d++;
                else if (k == TK_RPAREN || k == TK_RBRACK || k == TK_RBRACE) { if (--d == 0) break; }
                else if (d == 1 && k == TK_COLON) colons++;
                else if (d == 1 && k == TK_IDENT && colons == 4) {
                    if (n >= 16u) { table_full(); break; }
                    lab[n] = p; keep[n] = (uint16_t)cleanups_to_label(cur.vals[p], cur.lens[p]);
                    leaves |= has_cleanup_in(keep[n]); n++;
                }
            }
        }
        if (!leaves) return false;
        const uint32_t base = sc->num_llab; uint32_t id[16];
        for (uint32_t i = 0; i < n; i++) id[i] = label_id(cur.vals[lab[i]], cur.lens[lab[i]]);
        for (uint32_t i = 0; i < n; i++) { if (sc->num_llab < 32u) sc->llab[sc->num_llab++] = {cur.vals[lab[i]], cur.lens[lab[i]], ++inline_seq, cur_inline_id, scope_depth}; else table_full(); }
        gen_inline_asm_stmt(depth);
        const uint32_t over = a.jmp_rel32();
        for (uint32_t i = 0; i < n && base + i < sc->num_llab; i++) {
            a.clabel(tag_cur_off(cur.offs[lab[i]]), cur.lens[lab[i]], sc->llab[base + i].id);
            emit_cleanups_down_to(keep[i]);
            emit_goto(lab[i], id[i]);
        }
        sc->num_llab = base;
        a.patch_branch(over, a.pos);
        return true;
    }
    // Is there nothing in the text of an asm statement (operands filled in) that reaches further than its operands and clobbers say: no stack, no frame, no
    // named label, no directive that leaves the place?
    __device__ __noinline__ static bool asm_text_plain(const char* s, uint32_t n) {
        bool first = true;                                             // in front of the first word of an instruction
        for (uint32_t i = 0; i < n; ) {
            const char c = s[i];
            if (c == '\n' || c == ';') { first = true; i++; continue; }
            if (c == '#') { while (i < n && s[i] != '\n') i++; continue; }
            if (c == '/' && i + 1 < n && s[i + 1] == '*') { i += 2; while (i + 1 < n && !(s[i] == '*' && s[i + 1] == '/')) i++; i += 2; continue; }
            auto wc = [](char k) { return (k >= 'a' && k <= 'z') || (k >= 'A' && k <= 'Z') || (k >= '0' && k <= '9') || k == '_' || k == '.' || k == '$' || k == '%'; };
            if (!wc(c)) { i++; continue; }
            uint32_t e = i; while (e < n && wc(s[e])) e++;
            const char* w = s + i; const uint32_t l = e - i; i = e;
            if (w[0] == '%') {
                const char* r = w + 1; const uint32_t rl = l - 1u;
                if ((rl == 3u && (r[0] == 'r' || r[0] == 'e') && (r[1] == 's' || r[1] == 'b') && r[2] == 'p') || (rl == 2u && (r[0] == 's' || r[0] == 'b') && r[1] == 'p')) return false;
                continue;
            }
            if (!first) continue;
            if (e < n && s[e] == ':') { for (uint32_t k = 0; k < l; k++) if (w[k] < '0' || w[k] > '9') return false; i++; continue; }   // `1:` is a place of its own every time
            if (w[0] == '.') { if (!(dev_streq_cstr(w, l, ".byte") || dev_streq_cstr(w, l, ".long") || dev_streq_cstr(w, l, ".p2align") || dev_streq_cstr(w, l, ".align") || dev_streq_cstr(w, l, ".balign"))) return false; }
            else if (l >= 3u && ((w[0] == 'p' && w[1] == 'o' && w[2] == 'p' && !(l >= 6u && w[3] == 'c')) || (l >= 4u && w[0] == 'p' && w[1] == 'u' && w[2] == 's' && w[3] == 'h') ||
                                 (w[0] == 'r' && w[1] == 'e' && w[2] == 't') || (l >= 4u && w[0] == 'c' && w[1] == 'a' && w[2] == 'l' && w[3] == 'l') ||
                                 (l >= 5u && w[0] == 'l' && w[1] == 'e' && w[2] == 'a' && w[3] == 'v') || (l >= 5u && w[0] == 'e' && w[1] == 'n' && w[2] == 't'))) return false;
            first = false;
        }
        return true;
    }
    __device__ __forceinline__ void gen_inline_asm(int depth) { if (!has_any_cleanup || !gen_asm_goto_leaving(depth)) gen_inline_asm_stmt(depth); }
    __device__ __noinline__ void gen_inline_asm_stmt(int depth) {
        if constexpr (!ENABLE_INLINE_ASM) {
            cur.pos++;
            while (cur.kind() == TK_VOLATILE || cur.kind() == TK_CONST || cur.kind() == TK_INLINE || cur.kind() == TK_GOTO) cur.pos++;
            cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            cur.match(TK_SEMI);
            return;
        }
        cur.pos++; // consume TK_ASM
        bool is_goto = false, is_vol = false;
        while (cur.kind() == TK_VOLATILE || cur.kind() == TK_CONST || cur.kind() == TK_INLINE || cur.kind() == TK_GOTO) {
            if (cur.kind() == TK_GOTO) is_goto = true;
            if (cur.kind() == TK_VOLATILE) is_vol = true;
            cur.pos++;
        }
        if (cur.kind() != TK_LPAREN) { cur.match(TK_SEMI); return; }
        uint32_t lp_save = cur.pos;
        cur.skip_balanced(TK_LPAREN, TK_RPAREN);
        uint32_t asm_end = (cur.pos > lp_save) ? (cur.pos - 1) : lp_save;
        cur.match(TK_SEMI);
        uint32_t after_semi = cur.pos;

        // Work inside [lp_save + 1, asm_end)
        TokCursor saved_cur = cur;
        cur.pos = lp_save + 1;
        cur.end = asm_end;

        // Helper: decode concatenated TK_STR tokens into dst[cap]
        auto decode_strs = [&](char* dst, uint32_t cap) -> uint32_t {
            uint32_t w = 0;
            while (cur.pos < cur.end && cur.kind() == TK_STR) {
                const char* s = cur.tok_str();
                uint32_t l = cur.tok_len();
                uint32_t i = (cur.tok_flags() & TF_WIDE) ? 2 : 1;
                uint32_t e = (l > 0) ? (l - 1) : 0;
                while (i < e) {
                    int ch = (s[i] == '\\') ? (i++, decode_escape_char(s, i, e)) : (unsigned char)s[i++];
                    if (w + 1 < cap) dst[w++] = (char)ch;
                    else if (cap >= FC_ASM_TPL_CAP - 1u) tu_diag(*env, TUD_ASM_LONG);   // never assemble a cut template
                }
                cur.pos++;
            }
            if (cap > 0) dst[w] = '\0';
            return w;
        };

        // 1. Decode template string (also record token span so Pass 7 re-decodes after nested-asm operands!)
        char* tpl = sc->asm_tpl;
        uint32_t tpl_tok_s = cur.pos;
        uint32_t tpl_len = decode_strs(tpl, FC_ASM_TPL_CAP - 1u);
        uint32_t tpl_tok_e = cur.pos;

        // Fast path: empty barrier `asm volatile("" ::: "memory")` or `OPTIMIZER_HIDE_VAR`
        bool all_ws = true;
        for (uint32_t i = 0; i < tpl_len; i++) {
            char c = tpl[i];
            if (c != ' ' && c != '\t' && c != '\n' && c != '\r') { all_ws = false; break; }
        }
        // The optimizer may be told what the statement does (IR_ASM_KNOWN). An empty one with operands goes the normal way then: its inputs are computed, its
        // outputs are new values, and nobody can look through it.
        const bool describe = !is_goto && cf_hosted_opt(env->compile_flags) && !(env->tgt.fe_off & FE_NO_ASM_OPT);
        bool has_opds = false;
        if (describe && all_ws) {
            bool tied = false; int d = 0;
            for (uint32_t p = cur.pos; p < cur.end; p++) {
                if (cur.kinds[p] == TK_LPAREN) { has_opds = true; d++; } else if (cur.kinds[p] == TK_RPAREN) d--;
                else if (d == 0 && cur.kinds[p] == TK_STR) for (uint32_t k = 1; k + 1u < cur.lens[p]; k++) { const char c = (cur.src + cur.offs[p])[k]; tied |= (c >= '0' && c <= '9') || c == '[' || c == 't' || c == 'u' || c == 'f'; }
                else if (d == 0 && cur.kinds[p] == TK_COLON && tied) break;
            }
            if (tied) has_opds = false;           // (`asm("" : "=r"(a) : "0"(b))` is an assignment: below)
        }
        if (all_ws && !is_goto && !has_opds) {
            // Handle tied input->output empty-template asm such as Linux `RELOC_HIDE` / `SHIFT_PERCPU_PTR`:
            //   `asm("" : "=r"(__ptr) : "0"(__p))` -> pure GPU IR `__ptr = __p;` (ZERO GAS!)
            if (cur.match(TK_COLON)) {
                uint32_t out_s[8], out_e[8], out_nl[8];
                uint64_t out_nh[8];
                int n_out = 0;
                while (cur.pos < cur.end && cur.kind() != TK_COLON) {
                    uint64_t nh = 0; uint32_t nl = 0;
                    if (cur.match(TK_LBRACK)) {
                        if (cur.kind() == TK_IDENT) { nh = cur.tok_val(); nl = cur.tok_len(); cur.pos++; }
                        cur.match(TK_RBRACK);
                    }
                    char cstr[32];
                    decode_strs(cstr, 31);
                    if (cur.kind() == TK_LPAREN) {
                        uint32_t es = cur.pos + 1;
                        cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                        uint32_t ee = (cur.pos > es) ? (cur.pos - 1) : es;
                        if (n_out < 8) { out_s[n_out] = es; out_e[n_out] = ee; out_nh[n_out] = nh; out_nl[n_out] = nl; n_out++; }
                    }
                    if (!cur.match(TK_COMMA)) break;
                }
                if (n_out > 0 && cur.match(TK_COLON)) {
                    uint32_t in_s[8] = {}, in_e[8] = {};
                    bool has_tied[8] = {};
                    while (cur.pos < cur.end && cur.kind() != TK_COLON) {
                        if (cur.match(TK_LBRACK)) {
                            if (cur.kind() == TK_IDENT) cur.pos++;
                            cur.match(TK_RBRACK);
                        }
                        char cstr[32];
                        uint32_t clen = decode_strs(cstr, 31);
                        int tied = -1;
                        for (uint32_t ci = 0; ci < clen; ci++) {
                            if (cstr[ci] >= '0' && cstr[ci] <= '7') { tied = cstr[ci] - '0'; break; }
                            if (cstr[ci] == '[') {
                                uint32_t ns = ci + 1;
                                while (ci < clen && cstr[ci] != ']') ci++;
                                uint32_t nlen = ci - ns;
                                uint64_t th = fnv1a_hash(cstr + ns, nlen);
                                for (int oi = 0; oi < n_out; oi++) {
                                    if (out_nl[oi] == nlen && out_nh[oi] == th) { tied = oi; break; }
                                }
                                break;
                            }
                        }
                        if (cur.kind() == TK_LPAREN) {
                            uint32_t is = cur.pos + 1;
                            cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                            uint32_t ie = (cur.pos > is) ? (cur.pos - 1) : is;
                            if (tied >= 0 && tied < n_out && out_s[tied] < out_e[tied] && is < ie) {
                                in_s[tied] = is; in_e[tied] = ie; has_tied[tied] = true;
                            }
                        }
                        if (!cur.match(TK_COMMA)) break;
                    }
                    // Evaluate all tied inputs first into temp slots, then store to outputs (safe for swaps!)
                    int32_t val_slot[8] = {};
                    uint32_t in_tid[8] = {};
                    for (int oi = 0; oi < n_out; oi++) {
                        if (!has_tied[oi]) continue;
                        cur.pos = in_s[oi]; cur.end = in_e[oi];
                        ExprVal iv = gen_assign(depth + 1);
                        in_tid[oi] = ty_decay(*env, iv.type_id);
                        val_slot[oi] = alloc_stack(8, 8);
                        a.mov_mr64(RBP, val_slot[oi], RAX);
                    }
                    for (int oi = 0; oi < n_out; oi++) {
                        if (!has_tied[oi]) continue;
                        cur.pos = out_s[oi]; cur.end = out_e[oi];
                        ExprVal lv = gen_addr(depth + 1);
                        a.push(RAX);
                        a.mov_rm64(RAX, RBP, val_slot[oi]);
                        emit_cast(in_tid[oi], lv.type_id);
                        a.pop(RCX);
                        emit_store(lv.type_id, RCX, 0, lv.addr_space);
                    }
                }
            }
            a.asm_barrier(describe ? IR_ASM_KNOWN : 0u);
            cur = saved_cur;
            cur.pos = after_semi;
            return;
        }

        // Alignment directives and plain `nop`s without operands change nothing a program can observe.
        // Hosted builds drop them: any inline asm keeps the optimizer away from the whole function,
        // and zstd pads its hot decode loop this way (`__asm__(".p2align 6"); __asm__("nop");`).
        if (!is_goto && cur.pos >= cur.end && cf_hosted_opt(env->compile_flags)) {
            bool only_pad = true, any_pad = false;
            uint32_t i = 0;
            while (only_pad) {
                while (i < tpl_len && (tpl[i] == ' ' || tpl[i] == '\t' || tpl[i] == '\n' || tpl[i] == '\r' || tpl[i] == ';')) i++;
                if (i >= tpl_len) break;
                auto word = [&](const char* w, uint32_t wl) -> bool {
                    if (i + wl > tpl_len) return false;
                    for (uint32_t k = 0; k < wl; k++) if (tpl[i + k] != w[k]) return false;
                    const char nc = (i + wl < tpl_len) ? tpl[i + wl] : '\n';
                    return nc == ' ' || nc == '\t' || nc == '\n' || nc == '\r' || nc == ';';
                };
                if (word("nop", 3)) { i += 3; any_pad = true; }
                else if (word(".p2align", 8) || word(".balign", 7) || word(".align", 6)) {
                    while (i < tpl_len && tpl[i] != '\n' && tpl[i] != ';') i++;
                    any_pad = true;
                } else only_pad = false;
            }
            if (only_pad && any_pad) {
                cur = saved_cur;
                cur.pos = after_semi;
                return;
            }
        }

        // Real inline assembly -> mark TU for hybrid GAS `.s` + `/usr/bin/as`!
        if (!all_ws || is_goto) atomicOr(&env->has_real_asm, 1u);

        struct AsmOp {
            uint64_t name_hash;
            uint32_t name_off, name_len;
            uint32_t expr_s, expr_e;
            uint32_t expr_tid;
            uint32_t sym_id;
            int64_t  imm_val;
            int32_t  addr_slot;
            int32_t  val_slot;
            uint32_t lbl_off, lbl_len;
            uint8_t  kind;          // 0=reg, 1=mem_reg, 2=mem_sym, 3=imm_const, 4=imm_sym, 5=cc_flag, 6=goto_lbl, 8=XMM register
            uint8_t  reg;           // 0..15
            uint8_t  size_bytes;    // 1,2,4,8
            uint8_t  is_output;
            uint8_t  addr_space;    // 0=normal, 1=__seg_gs, 2=__seg_fs
            uint8_t  is_rw;
            uint8_t  is_early;
            uint8_t  cc_code;
            uint8_t  allow_reg;
            uint8_t  allow_mem;
            uint8_t  allow_imm;
            uint8_t  want_xmm;      // 'x', 'v', 'Y': an XMM register (a float or a double in it)
            uint8_t  want_qreg;     // 'q'/'Q' -> prefer RAX/RCX/RDX/RBX
            uint8_t  is_reg_var;    // global register var (`current_stack_pointer` -> %rsp directly!)
            int8_t   fixed_reg;     // -1 if none, else 0..15
            int8_t   tied_to;       // -1 if none, else output idx
        };

        static constexpr int MAX_ASM_OPS = 24;
        AsmOp ops[MAX_ASM_OPS];
        int n_ops = 0;
        int n_outputs = 0;
        uint32_t clobber_mask = 0, used_x = 0;      // used_x: XMM registers clobbered or given out
        bool clob_mem = false, clob_other = false, clob_vec = false;

        auto parse_cc_str = [](const char* s, uint32_t l) -> uint8_t {
            if (dev_streq_cstr(s, l, "e") || dev_streq_cstr(s, l, "z")) return CC_E;
            if (dev_streq_cstr(s, l, "ne") || dev_streq_cstr(s, l, "nz")) return CC_NE;
            if (dev_streq_cstr(s, l, "c") || dev_streq_cstr(s, l, "b") || dev_streq_cstr(s, l, "nae")) return CC_B;
            if (dev_streq_cstr(s, l, "nc") || dev_streq_cstr(s, l, "nb") || dev_streq_cstr(s, l, "ae")) return CC_AE;
            if (dev_streq_cstr(s, l, "a") || dev_streq_cstr(s, l, "nbe")) return CC_A;
            if (dev_streq_cstr(s, l, "be") || dev_streq_cstr(s, l, "na")) return CC_BE;
            if (dev_streq_cstr(s, l, "s")) return CC_S;
            if (dev_streq_cstr(s, l, "ns")) return CC_NS;
            if (dev_streq_cstr(s, l, "o")) return CC_O;
            if (dev_streq_cstr(s, l, "no")) return CC_NO;
            if (dev_streq_cstr(s, l, "p") || dev_streq_cstr(s, l, "pe")) return CC_P;
            if (dev_streq_cstr(s, l, "np") || dev_streq_cstr(s, l, "po")) return CC_NP;
            if (dev_streq_cstr(s, l, "l") || dev_streq_cstr(s, l, "nge")) return CC_L;
            if (dev_streq_cstr(s, l, "ge") || dev_streq_cstr(s, l, "nl")) return CC_GE;
            if (dev_streq_cstr(s, l, "le") || dev_streq_cstr(s, l, "ng")) return CC_LE;
            if (dev_streq_cstr(s, l, "g") || dev_streq_cstr(s, l, "nle")) return CC_G;
            return CC_E;
        };

        auto parse_operand_list = [&](bool is_out) {
            while (cur.pos < cur.end && cur.kind() != TK_COLON) {
                if (n_ops >= MAX_ASM_OPS) {
                    while (cur.pos < cur.end && cur.kind() != TK_COLON) cur.pos++;
                    break;
                }
                AsmOp& op = ops[n_ops];
                memset(&op, 0, sizeof(op));
                op.fixed_reg = -1;
                op.tied_to = -1;
                op.is_output = is_out ? 1 : 0;
                op.size_bytes = 8;

                // Optional `[name]`
                if (cur.match(TK_LBRACK)) {
                    if (cur.kind() == TK_IDENT) {
                        op.name_hash = cur.tok_val();
                        op.name_off  = cur.tok_off();
                        op.name_len  = cur.tok_len();
                        cur.pos++;
                    }
                    cur.match(TK_RBRACK);
                }

                // Constraint string
                char cstr[64];
                uint32_t clen = decode_strs(cstr, 63);
                uint32_t ci = 0;
                while (ci < clen && cstr[ci] != ',') {
                    char ch = cstr[ci++];
                    if (ch == '=') { op.is_output = 1; }
                    else if (ch == '+') { op.is_output = 1; op.is_rw = 1; }
                    else if (ch == '&') { op.is_early = 1; }
                    else if (ch == '@' && ci + 2 <= clen && cstr[ci] == 'c' && cstr[ci+1] == 'c') {
                        ci += 2;
                        op.kind = 5; // cc_flag
                        op.cc_code = parse_cc_str(cstr + ci, clen - ci);
                        break;
                    }
                    else if (ch == 'a') { op.fixed_reg = RAX; op.allow_reg = 1; }
                    else if (ch == 'b') { op.fixed_reg = RBX; op.allow_reg = 1; }
                    else if (ch == 'c') { op.fixed_reg = RCX; op.allow_reg = 1; }
                    else if (ch == 'd') { op.fixed_reg = RDX; op.allow_reg = 1; }
                    else if (ch == 'S') { op.fixed_reg = RSI; op.allow_reg = 1; }
                    else if (ch == 'D') { op.fixed_reg = RDI; op.allow_reg = 1; }
                    else if (ch == 'A') { op.fixed_reg = RAX; op.allow_reg = 1; clobber_mask |= (1u << RDX); }
                    else if (ch == 'q' || ch == 'Q') { op.allow_reg = 1; op.want_qreg = 1; }
                    else if (ch == 'r' || ch == 'R' || ch == 'l' || ch == 'U') { op.allow_reg = 1; }
                    else if (ch == 'g') { op.allow_reg = 1; op.allow_mem = 1; op.allow_imm = 1; }
                    else if (ch == 'm' || ch == 'o' || ch == 'V') { op.allow_mem = 1; }
                    else if (ch == 'p') { op.allow_imm = 1; op.allow_reg = 1; }
                    else if (ch == 'i' || ch == 'n' || ch == 'N' || ch == 'I' || ch == 'J' ||
                             ch == 'K' || ch == 'L' || ch == 'M' || ch == 'e' || ch == 'Z' || ch == 's') {
                        op.allow_imm = 1;
                    }
                    else if (ch == 'x' || ch == 'v') { op.want_xmm = 1; }
                    else if (ch == 'Y') { op.want_xmm = 1; if (ci < clen && cstr[ci] >= 'a' && cstr[ci] <= 'z') ci++; }
                    else if (ch == 't' || ch == 'u' || ch == 'f') { tu_diag(*env, TUD_LONG_DOUBLE); }
                    else if (ch >= '0' && ch <= '9') {
                        int tidx = ch - '0';
                        while (ci < clen && cstr[ci] >= '0' && cstr[ci] <= '9') tidx = tidx * 10 + (cstr[ci++] - '0');
                        if (tidx < n_outputs) op.tied_to = (int8_t)tidx;
                    } else if (ch == '[') {
                        uint32_t ns = ci;
                        while (ci < clen && cstr[ci] != ']') ci++;
                        uint32_t nl = ci - ns;
                        if (ci < clen) ci++;
                        uint64_t nh = fnv1a_hash(cstr + ns, nl);
                        for (int k = 0; k < n_outputs; k++) {
                            if (ops[k].name_len == nl && ops[k].name_hash == nh &&
                                dev_streq(cur.src + ops[k].name_off, ops[k].name_len, cstr + ns, nl)) {
                                op.tied_to = (int8_t)k; break;
                            }
                        }
                    }
                }

                // Operand expression `( expr )`
                if (cur.kind() == TK_LPAREN) {
                    op.expr_s = cur.pos + 1;
                    cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                    op.expr_e = (cur.pos > op.expr_s) ? (cur.pos - 1) : op.expr_s;
                }
                n_ops++;
                if (is_out) n_outputs++;
                if (!cur.match(TK_COMMA)) break;
            }
        };

        // 2. Parse : outputs : inputs : clobbers : goto_labels
        if (cur.match(TK_COLON)) {
            parse_operand_list(true);
            if (cur.match(TK_COLON)) {
                parse_operand_list(false);
                if (cur.match(TK_COLON)) {
                    // Clobbers
                    while (cur.pos < cur.end && cur.kind() != TK_COLON) {
                        char cl[32];
                        uint32_t cll = decode_strs(cl, 31);
                        const char* r = (cll > 0 && cl[0] == '%') ? (cl + 1) : cl;
                        uint32_t rl = (cll > 0 && cl[0] == '%') ? (cll - 1) : cll;
                        if (dev_streq_cstr(r, rl, "rax") || dev_streq_cstr(r, rl, "eax") || dev_streq_cstr(r, rl, "ax") || dev_streq_cstr(r, rl, "al")) clobber_mask |= (1u << RAX);
                        else if (dev_streq_cstr(r, rl, "rcx") || dev_streq_cstr(r, rl, "ecx") || dev_streq_cstr(r, rl, "cx") || dev_streq_cstr(r, rl, "cl")) clobber_mask |= (1u << RCX);
                        else if (dev_streq_cstr(r, rl, "rdx") || dev_streq_cstr(r, rl, "edx") || dev_streq_cstr(r, rl, "dx") || dev_streq_cstr(r, rl, "dl")) clobber_mask |= (1u << RDX);
                        else if (dev_streq_cstr(r, rl, "rbx") || dev_streq_cstr(r, rl, "ebx") || dev_streq_cstr(r, rl, "bx") || dev_streq_cstr(r, rl, "bl")) clobber_mask |= (1u << RBX);
                        else if (dev_streq_cstr(r, rl, "rsi") || dev_streq_cstr(r, rl, "esi") || dev_streq_cstr(r, rl, "si")) clobber_mask |= (1u << RSI);
                        else if (dev_streq_cstr(r, rl, "rdi") || dev_streq_cstr(r, rl, "edi") || dev_streq_cstr(r, rl, "di")) clobber_mask |= (1u << RDI);
                        else if (dev_streq_cstr(r, rl, "r8") || dev_streq_cstr(r, rl, "r8d")) clobber_mask |= (1u << R8);
                        else if (dev_streq_cstr(r, rl, "r9") || dev_streq_cstr(r, rl, "r9d")) clobber_mask |= (1u << R9);
                        else if (dev_streq_cstr(r, rl, "r10") || dev_streq_cstr(r, rl, "r10d")) clobber_mask |= (1u << R10);
                        else if (dev_streq_cstr(r, rl, "r11") || dev_streq_cstr(r, rl, "r11d")) clobber_mask |= (1u << R11);
                        else if (dev_streq_cstr(r, rl, "r12") || dev_streq_cstr(r, rl, "r12d")) clobber_mask |= (1u << R12);
                        else if (dev_streq_cstr(r, rl, "r13") || dev_streq_cstr(r, rl, "r13d")) clobber_mask |= (1u << R13);
                        else if (dev_streq_cstr(r, rl, "r14") || dev_streq_cstr(r, rl, "r14d")) clobber_mask |= (1u << R14);
                        else if (dev_streq_cstr(r, rl, "r15") || dev_streq_cstr(r, rl, "r15d")) clobber_mask |= (1u << R15);
                        else if (rl >= 4u && rl <= 5u && r[0] == 'x' && r[1] == 'm' && r[2] == 'm') used_x |= 1u << ((rl == 5u ? (uint32_t)(r[3] - '0') * 10u + (uint32_t)(r[4] - '0') : (uint32_t)(r[3] - '0')) & 31u);
                        else if (dev_streq_cstr(r, rl, "memory")) clob_mem = true;
                        else if (rl >= 4u && (r[0] == 'y' || r[0] == 'z') && r[1] == 'm' && r[2] == 'm') clob_vec = true;
                        else if (!dev_streq_cstr(r, rl, "cc") && !dev_streq_cstr(r, rl, "flags") && !dev_streq_cstr(r, rl, "fpsr") && !dev_streq_cstr(r, rl, "dirflag")) clob_other = true;
                        if (!cur.match(TK_COMMA)) break;
                    }
                    if (cur.match(TK_COLON)) {
                        // Goto labels (`asm goto (... : : : : lbl1, lbl2)`)
                        while (cur.pos < cur.end && n_ops < MAX_ASM_OPS) {
                            if (cur.kind() == TK_IDENT) {
                                AsmOp& op = ops[n_ops++];
                                memset(&op, 0, sizeof(op));
                                op.kind = 6; // goto_lbl
                                op.name_hash = cur.tok_val();
                                op.name_off  = cur.tok_off();
                                op.name_len  = cur.tok_len();
                                op.lbl_off   = cur.tok_off();
                                op.lbl_len   = cur.tok_len();
                                op.fixed_reg = -1; op.tied_to = -1;
                                cur.pos++;
                            }
                            if (!cur.match(TK_COMMA)) break;
                        }
                    }
                }
            }
        }

        // 3. Classify operands & allocate registers cleanly (avoiding conflicts + clobbers!)
        uint32_t used_regs = 0;
        // Pass 3a: reserve global register variables (e.g. ASM_CALL_CONSTRAINT `"+r"(current_stack_pointer)`) & fixed regs first!
        for (int i = 0; i < n_ops; i++) {
            if (ops[i].kind == 5 || ops[i].kind == 6) continue;
            if (ops[i].expr_s + 1 == ops[i].expr_e && cur.kinds[ops[i].expr_s] == TK_IDENT) {
                uint32_t ep = ops[i].expr_s;
                int32_t li = find_local(cur.vals[ep], cur.src + cur.offs[ep], cur.lens[ep]);
                if (li >= 0 && sc->locals[li].kind == 0 && sc->locals[li].known_kind == 3 &&
                    ops[i].fixed_reg < 0 && ops[i].tied_to < 0 && ops[i].allow_reg) {
                    // Local explicit register variable (`register unsigned long __val_gu asm("%rdx");`)!
                    ops[i].fixed_reg = (int8_t)sc->locals[li].known_sym_id;
                }
                if (li < 0) {
                    int32_t sid = tu_find_sym(*env, cur.src, env->sym_hash, cur.vals[ep], cur.src + cur.offs[ep], cur.lens[ep]);
                    if (sid >= 0 && env->syms[sid].section == SEC_REGVAR) {
                        uint8_t rr = RSP;
                        if (env->syms[sid].asm_name_len > 0) {
                            const char* rn = tu_str_ptr(*env, cur.src, env->syms[sid].asm_name_off);
                            uint32_t rl = env->syms[sid].asm_name_len;
                            if (rl > 0 && rn[0] == '%') { rn++; rl--; }
                            if (dev_streq_cstr(rn, rl, "rsp") || dev_streq_cstr(rn, rl, "esp")) rr = RSP;
                            else if (dev_streq_cstr(rn, rl, "rbp") || dev_streq_cstr(rn, rl, "ebp")) rr = RBP;
                            else if (dev_streq_cstr(rn, rl, "rbx") || dev_streq_cstr(rn, rl, "ebx")) rr = RBX;
                        }
                        ops[i].kind = 0;
                        ops[i].fixed_reg = (int8_t)rr;
                        ops[i].reg = rr;
                        ops[i].size_bytes = 8;
                        ops[i].is_reg_var = 1;
                        used_regs |= (1u << rr);
                        continue;
                    }
                }
            }
            if (ops[i].fixed_reg >= 0 && ops[i].tied_to < 0) {
                ops[i].kind = 0;
                ops[i].reg = (uint8_t)ops[i].fixed_reg;
                used_regs |= (1u << ops[i].reg);
            }
        }
        // Pass 3b: classify immediates & direct memory symbols
        for (int i = 0; i < n_ops; i++) {
            AsmOp& op = ops[i];
            if (op.kind == 5 || op.kind == 6 || op.fixed_reg >= 0 || op.tied_to >= 0) continue;
            if (!op.is_output && op.allow_imm) {
                int64_t iv = 0;
                if (is_range_pure_const(op.expr_s, op.expr_e, iv)) {
                    op.kind = 3; op.imm_val = iv; continue;
                }
                uint32_t gsid = 0; int64_t gadd = 0;
                if (try_extract_global_sym_expr(op.expr_s, op.expr_e, false, gsid, gadd) && !env->syms[gsid].tls) {
                    op.kind = 4; op.sym_id = gsid; op.imm_val = gadd; continue;
                }
                // String-literal immediate `"i"(__FILE__)` (e.g. Linux CONFIG_DEBUG_BUGVERBOSE `__bug_table`)!
                uint32_t ss = op.expr_s, se = op.expr_e;
                while (ss + 1 < se && cur.kinds[ss] == TK_LPAREN && cur.kinds[se - 1] == TK_RPAREN) { ss++; se--; }
                if (ss < se && cur.kinds[ss] == TK_STR) {
                    bool all_str = true;
                    for (uint32_t sp = ss; sp < se; sp++) if (cur.kinds[sp] != TK_STR) { all_str = false; break; }
                    if (all_str) {
                        TokCursor sc_str{cur.ts, ss, se, cur.dscr};
                        uint32_t slen = 0;
                        uint32_t roff = emit_string_to_rodata(sc_str, *env, slen);
                        op.kind = 7; op.imm_val = (int64_t)roff; continue;
                    }
                }
                if (!op.allow_reg && !op.allow_mem) {
                    TokCursor ec{cur.ts, op.expr_s, op.expr_e, cur.dscr};
                    LocalTypedefTable lt = get_ltabs();
                    ConstEval ev{ec, *env, 0, &lt};
                    int64_t cv = ev.eval_cond();
                    if (ec.pos == op.expr_e && !ev.failed) {
                        op.kind = 3; op.imm_val = cv; continue;
                    }
                }
            }
            if (op.want_xmm && !op.allow_reg) {
                uint32_t x = 0u;
                while (x < 15u && (used_x >> x & 1u)) x++;
                op.kind = 8; op.reg = (uint8_t)x; used_x |= 1u << x;
                continue;
            }
            if (op.allow_mem && !op.allow_reg) {
                uint32_t gsid = 0; int64_t gadd = 0;
                if (try_extract_global_sym_expr(op.expr_s, op.expr_e, true, gsid, gadd) &&
                    !env->syms[gsid].tls && !((env->tgt.fe_off & FE_PIC) && sym_via_got(*env, env->syms[gsid]))) {      // (those have no address of their own in the code)
                    op.kind = 2; op.sym_id = gsid; op.imm_val = gadd; continue;
                }
                op.kind = 1; // mem_reg: will allocate addr reg below!
            } else {
                op.kind = 0; // general reg
            }
        }
        // Pass 3c: allocate GP registers for remaining reg and mem_reg operands
        static const uint8_t Q_POOL[14] = {RAX, RCX, RDX, RBX, RSI, RDI, R8, R9, R10, R11, R12, R13, R14, R15};
        static const uint8_t R_POOL[14] = {RAX, RCX, RDX, RSI, RDI, R8, R9, R10, R11, RBX, R12, R13, R14, R15};
        for (int i = 0; i < n_ops; i++) {
            AsmOp& op = ops[i];
            if (op.tied_to >= 0 || op.fixed_reg >= 0) continue;
            if (op.kind != 0 && op.kind != 1) continue;
            const uint8_t* pool = op.want_qreg ? Q_POOL : R_POOL;
            uint32_t avoid = used_regs | clobber_mask;
            int chosen = -1;
            for (int k = 0; k < 14; k++) {
                if (!(avoid & (1u << pool[k]))) { chosen = pool[k]; break; }
            }
            if (chosen < 0) {
                for (int k = 0; k < 14; k++) {
                    if (!(used_regs & (1u << pool[k]))) { chosen = pool[k]; break; }
                }
            }
            if (chosen < 0) chosen = RAX;
            op.reg = (uint8_t)chosen;
            used_regs |= (1u << op.reg);
        }
        // Pass 3d: resolve tied inputs ("0" / "[name]")
        for (int i = 0; i < n_ops; i++) {
            if (ops[i].tied_to >= 0) {
                int t = ops[i].tied_to;
                ops[i].kind = ops[t].kind;
                ops[i].reg  = ops[t].reg;
                ops[i].sym_id = ops[t].sym_id;
                ops[i].imm_val = ops[t].imm_val;
            }
        }

        // (a float or a double is computed in XMM0, everything else in RAX)
        auto fp_opd = [&](uint32_t tid) { return ty_is_float(env->types[tid]); };
        // (has_opds: the statement is empty, and a type that fits no register of its constraint is no reason to refuse it)
        auto empty_mem = [&](uint32_t tid) { const auto& t = env->types[tid]; return t.size > 8u || t.size == 0u || ty_is_agg(t) || ty_is_vec(t) || ty_is_i128(t) || t.kind == TY_F80; };
        // 4. Evaluate all C operand expressions into dedicated stack temp slots (ZERO reg collisions!)
        for (int i = 0; i < n_ops; i++) {
            AsmOp& op = ops[i];
            if (op.kind == 6 || op.is_reg_var || op.expr_s >= op.expr_e) continue;
            cur.pos = op.expr_s;
            cur.end = op.expr_e;
            if (op.is_output) {
                if (op.kind == 2) {
                    // Direct global mem symbol — just infer type size + addr_space
                    uint32_t sa = a.pos, sr = a.num_relocs; bool sov = a.overflow;
                    ExprVal v = gen_addr(depth + 1);
                    a.pos = sa; a.num_relocs = sr; a.overflow = sov;
                    op.expr_tid = v.type_id;
                    op.addr_space = v.addr_space;
                    uint32_t sz = env->types[v.type_id].size;
                    op.size_bytes = (sz == 1 || sz == 2 || sz == 4 || sz == 8) ? (uint8_t)sz : 8;
                } else {
                    ExprVal lv = gen_addr(depth + 1);
                    op.expr_tid = lv.type_id;
                    op.addr_space = lv.addr_space;
                    uint32_t sz = env->types[lv.type_id].size;
                    op.size_bytes = (sz == 1 || sz == 2 || sz == 4 || sz == 8) ? (uint8_t)sz : 8;
                    if (has_opds && (op.kind == 0 || op.kind == 8) && empty_mem(lv.type_id)) { op.kind = 1; op.reg = RAX; }
                    if (op.kind == 0 && ty_is_i128(env->types[lv.type_id])) tu_diag(*env, TUD_INT128);   // (a register pair)
                    if (op.kind == 0 && env->types[lv.type_id].kind == TY_F80) tu_diag(*env, TUD_LONG_DOUBLE);   // (an x87 register)
                    if (op.kind == 8 && (sz > 8u || ty_is_agg(env->types[lv.type_id]) || ty_is_vec(env->types[lv.type_id]))) mm_refuse();
                    op.addr_slot = alloc_stack(8, 8);
                    a.mov_mr64(RBP, op.addr_slot, RAX);
                    op.val_slot = alloc_stack(8, 8);
                    if (op.kind == 1) {
                        // mem_reg: val_slot holds the lvalue ADDRESS to load into (%reg)!
                        a.mov_mr64(RBP, op.val_slot, RAX);
                    } else if (op.is_rw && (op.kind == 0 || op.kind == 8)) {
                        // "+r": load current value into val_slot!
                        emit_load(lv.type_id, RAX, 0, lv.addr_space);
                        if (fp_opd(lv.type_id)) emit_store(lv.type_id, RBP, op.val_slot); else
                        a.mov_mr64(RBP, op.val_slot, RAX);
                    }
                }
            } else {
                if (op.kind == 0 || op.kind == 8) {
                    ExprVal iv = gen_assign(depth + 1);
                    uint32_t dt = ty_decay(*env, iv.type_id);
                    op.expr_tid = dt;
                    if (has_opds && empty_mem(dt)) { op.kind = 6; clob_mem = true; continue; }      // (computed, and nothing more)
                    if (ty_is_i128(env->types[dt])) tu_diag(*env, TUD_INT128);
                    if (env->types[dt].kind == TY_F80) tu_diag(*env, TUD_LONG_DOUBLE);
                    uint32_t sz = env->types[dt].size;
                    if (op.kind == 8 && (sz > 8u || ty_is_agg(env->types[dt]) || ty_is_vec(env->types[dt]))) mm_refuse();
                    op.size_bytes = (sz == 1 || sz == 2 || sz == 4 || sz == 8) ? (uint8_t)sz : 8;
                    if (op.tied_to >= 0) {
                        // Tied input overwrites output's input val_slot!
                        if (fp_opd(dt)) emit_store(dt, RBP, ops[op.tied_to].val_slot); else
                        a.mov_mr64(RBP, ops[op.tied_to].val_slot, RAX);
                        op.val_slot = ops[op.tied_to].val_slot;
                    } else {
                        op.val_slot = alloc_stack(8, 8);
                        if (fp_opd(dt)) emit_store(dt, RBP, op.val_slot); else
                        a.mov_mr64(RBP, op.val_slot, RAX);
                    }
                } else if (op.kind == 1) {
                    ExprVal lv = gen_addr(depth + 1);
                    op.expr_tid = lv.type_id;
                    op.addr_space = lv.addr_space;
                    uint32_t sz = env->types[lv.type_id].size;
                    op.size_bytes = (sz == 1 || sz == 2 || sz == 4 || sz == 8) ? (uint8_t)sz : 8;
                    op.val_slot = alloc_stack(8, 8);
                    a.mov_mr64(RBP, op.val_slot, RAX);
                } else if (op.kind == 2) {
                    uint32_t sa = a.pos, sr = a.num_relocs; bool sov = a.overflow;
                    ExprVal v = gen_addr(depth + 1);
                    a.pos = sa; a.num_relocs = sr; a.overflow = sov;
                    if (env->syms[op.sym_id].type_id >= env->max_types) ensure_fn_type(op.sym_id, TID_I32);
                    op.expr_tid = env->syms[op.sym_id].type_id;
                    op.addr_space = v.addr_space;
                    uint32_t sz = env->types[op.expr_tid].size;
                    op.size_bytes = (sz == 1 || sz == 2 || sz == 4 || sz == 8) ? (uint8_t)sz : 8;
                }
            }
        }

        // 5. Save any callee-saved registers used or clobbered by this asm block into [rbp - slot] (RSP untouched!)
        static const uint8_t CALLEE_R[5] = {RBX, R12, R13, R14, R15};
        uint32_t touch_mask = used_regs | clobber_mask;
        int32_t csave_slot[5] = {0, 0, 0, 0, 0};
        for (int r = 0; r < 5; r++) {
            if (touch_mask & (1u << CALLEE_R[r])) {
                csave_slot[r] = alloc_stack(8, 8);
                a.mov_mr64(RBP, csave_slot[r], CALLEE_R[r]);
            }
        }

        // 6. Load input / read-write / mem_reg registers right before IR_INLINE_ASM!
        for (int i = 0; i < n_ops; i++) {
            const AsmOp& op = ops[i];
            if (op.is_reg_var) continue;
            if (op.kind == 0) {
                if (!op.is_output || op.is_rw) {
                    a.mov_rm64(op.reg, RBP, op.val_slot);
                }
            } else if (op.kind == 8) {
                if (!op.is_output || op.is_rw) a.movsd_xm(op.reg, RBP, op.val_slot);
            } else if (op.kind == 1) {
                a.mov_rm64(op.reg, RBP, op.val_slot);
            }
        }

        // 7. Re-decode template (Pass 4 nested `asm` operands may have reused sc->asm_tpl!) and instantiate -> env.asm_text!
        cur.pos = tpl_tok_s;
        cur.end = tpl_tok_e;
        tpl_len = decode_strs(tpl, FC_ASM_TPL_CAP - 1u);
        for (int i = 0; i < n_ops; i++) {
            if ((ops[i].kind == 2 || ops[i].kind == 4) && ops[i].sym_id < env->num_syms) {
                env->syms[ops[i].sym_id].is_referenced = 2;
            }
        }
        char* inst = sc->asm_inst;
        uint32_t ipos = 0;
        const uint32_t icap = FC_ASM_INST_CAP - 2u;
        auto putc_i = [&](char c) { if (ipos < icap) inst[ipos++] = c; };
        auto puts_i = [&](const char* s, uint32_t l) { for (uint32_t k = 0; k < l && ipos < icap; k++) inst[ipos++] = s[k]; };
        auto put_cstr = [&](const char* s) { while (*s && ipos < icap) inst[ipos++] = *s++; };
        auto put_i64 = [&](int64_t v) {
            if (v < 0) { putc_i('-'); v = -v; }
            char tmp[24]; int k = 0;
            uint64_t u = (uint64_t)v;
            do { tmp[k++] = '0' + (char)(u % 10); u /= 10; } while (u);
            while (k--) putc_i(tmp[k]);
        };
        auto put_reg = [&](uint8_t r, char mod, uint8_t sz, bool no_pct) {
            static const char* R64[16] = {"rax","rcx","rdx","rbx","rsp","rbp","rsi","rdi","r8","r9","r10","r11","r12","r13","r14","r15"};
            static const char* R32[16] = {"eax","ecx","edx","ebx","esp","ebp","esi","edi","r8d","r9d","r10d","r11d","r12d","r13d","r14d","r15d"};
            static const char* R16[16] = {"ax","cx","dx","bx","sp","bp","si","di","r8w","r9w","r10w","r11w","r12w","r13w","r14w","r15w"};
            static const char* R8L[16] = {"al","cl","dl","bl","spl","bpl","sil","dil","r8b","r9b","r10b","r11b","r12b","r13b","r14b","r15b"};
            static const char* R8H[4]  = {"ah","ch","dh","bh"};
            if (!no_pct) putc_i('%');
            if (mod == 'h' && r < 4) put_cstr(R8H[r]);
            else if (mod == 'b' || (mod == 0 && sz == 1)) put_cstr(R8L[r & 15]);
            else if (mod == 'w' || (mod == 0 && sz == 2)) put_cstr(R16[r & 15]);
            else if (mod == 'k' || (mod == 0 && sz == 4)) put_cstr(R32[r & 15]);
            else put_cstr(R64[r & 15]);
        };
        auto put_sym_name = [&](uint32_t sid) {
            const SymRec& s = env->syms[sid];
            if (s.asm_name_len > 0) puts_i(tu_str_ptr(*env, cur.src, s.asm_name_off), s.asm_name_len);
            else puts_i(tu_str_ptr(*env, cur.src, s.name_off), s.name_len);
        };

        uint32_t uniq_id = func_sym_id * 1024u + (asm_seq++);
        uint32_t ti = 0;
        bool in_dialect = false;
        while (ti < tpl_len) {
            char c = tpl[ti++];
            if (c == '{') {
                // Only enter AT&T/Intel dialect mode `{att|intel}` if matching `|` precedes `}`!
                bool has_bar = false;
                for (uint32_t k = ti; k < tpl_len && tpl[k] != '}' && tpl[k] != '\n'; k++) {
                    if (tpl[k] == '|') { has_bar = true; break; }
                }
                if (has_bar) { in_dialect = true; continue; }
                putc_i(c); continue;
            }
            if (c == '|' && in_dialect) {
                while (ti < tpl_len && tpl[ti] != '}') ti++;
                if (ti < tpl_len) ti++;
                in_dialect = false;
                continue;
            }
            if (c == '}' && in_dialect) { in_dialect = false; continue; }
            if (c != '%') { putc_i(c); continue; }
            if (ti >= tpl_len) { putc_i('%'); break; }
            char nc = tpl[ti];
            if (nc == '%') { putc_i('%'); ti++; continue; }
            if (nc == '=') { put_i64((int64_t)uniq_id); ti++; continue; }
            if (nc == '{' || nc == '}' || nc == '|') { putc_i(nc); ti++; continue; }

            char mod = 0;
            if (nc == 'b' || nc == 'h' || nc == 'w' || nc == 'k' || nc == 'q' ||
                nc == 'c' || nc == 'n' || nc == 'P' || nc == 'a' || nc == 'l' ||
                nc == 'z' || nc == 'V' || nc == 'p' || nc == 'x') {
                mod = nc; ti++;
            }
            int op_idx = -1;
            if (ti < tpl_len && tpl[ti] == '[') {
                ti++;
                uint32_t ns = ti;
                while (ti < tpl_len && tpl[ti] != ']') ti++;
                uint32_t nl = ti - ns;
                if (ti < tpl_len) ti++;
                uint64_t nh = fnv1a_hash(tpl + ns, nl);
                for (int k = 0; k < n_ops; k++) {
                    if (ops[k].name_len == nl && ops[k].name_hash == nh &&
                        dev_streq(cur.src + ops[k].name_off, ops[k].name_len, tpl + ns, nl)) {
                        op_idx = k; break;
                    }
                }
            } else if (ti < tpl_len && tpl[ti] >= '0' && tpl[ti] <= '9') {
                int idx = tpl[ti++] - '0';
                if (ti < tpl_len && tpl[ti] >= '0' && tpl[ti] <= '9' && (idx * 10 + (tpl[ti] - '0')) < n_ops) {
                    idx = idx * 10 + (tpl[ti++] - '0');
                }
                if (idx < n_ops) op_idx = idx;
            }

            if (op_idx < 0) {
                putc_i('%'); if (mod) putc_i(mod);
                continue;
            }

            const AsmOp& op = ops[op_idx];
            if (mod == 'z') {
                putc_i(op.size_bytes == 1 ? 'b' : (op.size_bytes == 2 ? 'w' : (op.size_bytes == 4 ? 'l' : 'q')));
                continue;
            }
            if (op.kind == 6 || mod == 'l') {
                // C goto label: .Lclbl_<func_sym_id>[_i<inline_id>]_<name>
                put_cstr(".Lclbl_"); put_i64((int64_t)func_sym_id);
                const uint32_t lbl_id = label_id(fnv1a_hash(cur.src + op.lbl_off, op.lbl_len), op.lbl_len);
                if (lbl_id > 0) { put_cstr("_i"); put_i64((int64_t)lbl_id); }
                putc_i('_');
                puts_i(cur.src + op.lbl_off, op.lbl_len);
            } else if (op.kind == 8) {
                put_cstr("%xmm"); put_i64((int64_t)op.reg);
            } else if (op.kind == 0) {
                put_reg(op.reg, (mod == 'V') ? 'q' : mod, op.size_bytes, mod == 'V');
            } else if (op.kind == 1) {
                if (mod == 'a' || mod == 'P' || mod == 'c') {
                    put_reg(op.reg, 'q', 8, false);
                } else {
                    if (op.addr_space == 1) put_cstr("%gs:");
                    else if (op.addr_space == 2) put_cstr("%fs:");
                    putc_i('('); put_reg(op.reg, 'q', 8, false); putc_i(')');
                }
            } else if (op.kind == 2) {
                if (mod != 'c' && mod != 'P' && mod != 'a') {
                    if (op.addr_space == 1) put_cstr("%gs:");
                    else if (op.addr_space == 2) put_cstr("%fs:");
                }
                put_sym_name(op.sym_id);
                if (op.imm_val > 0) { putc_i('+'); put_i64(op.imm_val); }
                else if (op.imm_val < 0) { put_i64(op.imm_val); }
                if (mod != 'c' && mod != 'P' && mod != 'a') put_cstr("(%rip)");
            } else if (op.kind == 3) {
                int64_t v = (mod == 'n') ? -op.imm_val : op.imm_val;
                if (mod != 'c' && mod != 'n' && mod != 'P' && mod != 'a') putc_i('$');
                put_i64(v);
            } else if (op.kind == 4) {
                if (mod != 'c' && mod != 'P' && mod != 'a') putc_i('$');
                put_sym_name(op.sym_id);
                if (op.imm_val > 0) { putc_i('+'); put_i64(op.imm_val); }
                else if (op.imm_val < 0) { put_i64(op.imm_val); }
            } else if (op.kind == 7) {
                if (mod != 'c' && mod != 'P' && mod != 'a') putc_i('$');
                put_cstr("__gpucc_rodata+0x");   // (LAY_MARK: the place may change, so the digits are always eight)
                for (int sh = 28; sh >= 0; sh -= 4) { const uint32_t h = (uint32_t)op.imm_val >> sh & 15u; putc_i((char)(h < 10u ? '0' + h : 'a' + h - 10u)); }
            }
        }
        putc_i('\n');

        // Tier-1 On-GPU Inline-ASM Encoder: encodes common 1-instruction kernel inline asm
        // directly into IR_RAW_BYTES with ZERO GAS! Complex/directive/label asm falls through cleanly to Mini-GAS!
        auto try_encode_simple_asm = [&](const char* s, uint32_t len, uint8_t out[16], uint8_t& olen) -> bool {
            olen = 0;
            uint32_t p = 0;
            auto skip_ws_cmt = [&]() {
                while (p < len) {
                    if (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r' || s[p] == ';') { p++; continue; }
                    if (p + 1 < len && s[p] == '/' && s[p + 1] == '*') {
                        p += 2;
                        while (p + 1 < len && !(s[p] == '*' && s[p + 1] == '/')) p++;
                        if (p + 1 < len) p += 2; else p = len;
                        continue;
                    }
                    break;
                }
            };
            auto parse_reg = [&](uint8_t& reg, uint8_t& sz) -> bool {
                while (p < len && (s[p] == ' ' || s[p] == '\t')) p++;
                if (p >= len || s[p] != '%') return false;
                p++;
                uint32_t rs = p;
                while (p < len && ((s[p] >= 'a' && s[p] <= 'z') || (s[p] >= '0' && s[p] <= '9'))) p++;
                uint32_t rl = p - rs;
                const char* r = s + rs;
                // 64-bit
                if (rl == 3 && r[0] == 'r') {
                    if (r[1]=='a'&&r[2]=='x') { reg=0; sz=8; return true; }
                    if (r[1]=='c'&&r[2]=='x') { reg=1; sz=8; return true; }
                    if (r[1]=='d'&&r[2]=='x') { reg=2; sz=8; return true; }
                    if (r[1]=='b'&&r[2]=='x') { reg=3; sz=8; return true; }
                    if (r[1]=='s'&&r[2]=='p') { reg=4; sz=8; return true; }
                    if (r[1]=='b'&&r[2]=='p') { reg=5; sz=8; return true; }
                    if (r[1]=='s'&&r[2]=='i') { reg=6; sz=8; return true; }
                    if (r[1]=='d'&&r[2]=='i') { reg=7; sz=8; return true; }
                    if (r[1]=='1'&&r[2]>='0'&&r[2]<='5') { reg=10+(r[2]-'0'); sz=8; return true; }
                }
                if (rl == 2 && r[0] == 'r' && r[1] >= '8' && r[1] <= '9') { reg = (uint8_t)(r[1]-'0'); sz=8; return true; }
                // 32-bit
                if (rl == 3 && r[0] == 'e') {
                    if (r[1]=='a'&&r[2]=='x') { reg=0; sz=4; return true; }
                    if (r[1]=='c'&&r[2]=='x') { reg=1; sz=4; return true; }
                    if (r[1]=='d'&&r[2]=='x') { reg=2; sz=4; return true; }
                    if (r[1]=='b'&&r[2]=='x') { reg=3; sz=4; return true; }
                    if (r[1]=='s'&&r[2]=='p') { reg=4; sz=4; return true; }
                    if (r[1]=='b'&&r[2]=='p') { reg=5; sz=4; return true; }
                    if (r[1]=='s'&&r[2]=='i') { reg=6; sz=4; return true; }
                    if (r[1]=='d'&&r[2]=='i') { reg=7; sz=4; return true; }
                }
                if (rl == 3 && r[0] == 'r' && r[1] >= '8' && r[1] <= '9' && r[2] == 'd') { reg=(uint8_t)(r[1]-'0'); sz=4; return true; }
                if (rl == 4 && r[0] == 'r' && r[1] == '1' && r[2] >= '0' && r[2] <= '5' && r[3] == 'd') { reg=10+(r[2]-'0'); sz=4; return true; }
                // 16-bit & 8-bit (for in/out)
                if (rl == 2) {
                    if (r[0]=='a'&&r[1]=='l') { reg=0; sz=1; return true; }
                    if (r[0]=='a'&&r[1]=='x') { reg=0; sz=2; return true; }
                    if (r[0]=='d'&&r[1]=='x') { reg=2; sz=2; return true; }
                }
                return false;
            };
            auto parse_mem_ind = [&](uint8_t& base) -> bool {
                while (p < len && (s[p] == ' ' || s[p] == '\t')) p++;
                if (p >= len || s[p] != '(') return false;
                p++;
                uint8_t sz = 0;
                if (!parse_reg(base, sz) || sz != 8) return false;
                while (p < len && (s[p] == ' ' || s[p] == '\t')) p++;
                if (p >= len || s[p] != ')') return false;
                p++;
                return true;
            };
            auto emit_rex = [&](bool w, uint8_t reg, uint8_t rm) {
                uint8_t v = 0x40 | (w ? 8 : 0) | ((reg >> 3) ? 4 : 0) | ((rm >> 3) ? 1 : 0);
                if (v != 0x40) out[olen++] = v;
            };
            auto emit_modrm_ind = [&](uint8_t reg_f, uint8_t base) {
                uint8_t b3 = base & 7;
                if (b3 == 5) { // %rbp/%r13 needs disp8=0
                    out[olen++] = (uint8_t)((1 << 6) | ((reg_f & 7) << 3) | 5);
                    out[olen++] = 0;
                } else if (b3 == 4) { // %rsp/%r12 needs SIB
                    out[olen++] = (uint8_t)(((reg_f & 7) << 3) | 4);
                    out[olen++] = 0x24;
                } else {
                    out[olen++] = (uint8_t)(((reg_f & 7) << 3) | b3);
                }
            };
            auto check_end = [&]() -> bool { skip_ws_cmt(); return p == len; };
            auto eat_comma = [&]() -> bool {
                while (p < len && (s[p] == ' ' || s[p] == '\t')) p++;
                if (p >= len || s[p] != ',') return false;
                p++; return true;
            };

            skip_ws_cmt();
            if (p == len) return true; // empty / comment-only -> 0 bytes!

            // `.byte 0x0f, 0x0b` (BUG() / ud2)
            if (p + 5 < len && dev_streq_cstr(s + p, 5, ".byte") && (s[p + 5] == ' ' || s[p + 5] == '\t')) {
                uint32_t sp = p + 5;
                while (sp < len && (s[sp] == ' ' || s[sp] == '\t')) sp++;
                if (sp + 10 <= len && dev_streq_cstr(s + sp, 4, "0x0f")) {
                    sp += 4;
                    while (sp < len && (s[sp] == ' ' || s[sp] == '\t' || s[sp] == ',')) sp++;
                    if (sp + 4 <= len && dev_streq_cstr(s + sp, 4, "0x0b")) {
                        p = sp + 4;
                        if (check_end()) { out[0] = 0x0F; out[1] = 0x0B; olen = 2; return true; }
                    }
                }
                return false;
            }

            // Optional `lock` prefix
            bool has_lock = false;
            if (p + 4 < len && dev_streq_cstr(s + p, 4, "lock") &&
                (s[p + 4] == ' ' || s[p + 4] == '\t' || s[p + 4] == ';' || s[p + 4] == '\n')) {
                has_lock = true; p += 4;
                skip_ws_cmt();
            }

            uint32_t ms = p;
            while (p < len && ((s[p] >= 'a' && s[p] <= 'z') || (s[p] >= '0' && s[p] <= '9'))) p++;
            uint32_t ml = p - ms;
            const char* m = s + ms;
            if (ml == 0) return false;

            // Zero-operand instructions
            if (!has_lock) {
                if (ml == 3 && dev_streq_cstr(m, 3, "ud2") && check_end())    { out[0]=0x0F; out[1]=0x0B; olen=2; return true; }
                if (ml == 3 && dev_streq_cstr(m, 3, "cli") && check_end())    { out[0]=0xFA; olen=1; return true; }
                if (ml == 3 && dev_streq_cstr(m, 3, "sti") && check_end())    { out[0]=0xFB; olen=1; return true; }
                if (ml == 3 && dev_streq_cstr(m, 3, "nop") && check_end())    { out[0]=0x90; olen=1; return true; }
                if (ml == 3 && dev_streq_cstr(m, 3, "cld") && check_end())    { out[0]=0xFC; olen=1; return true; }
                if (ml == 3 && dev_streq_cstr(m, 3, "std") && check_end())    { out[0]=0xFD; olen=1; return true; }
                if (ml == 5 && dev_streq_cstr(m, 5, "pause") && check_end())  { out[0]=0xF3; out[1]=0x90; olen=2; return true; }
                if (ml == 5 && dev_streq_cstr(m, 5, "cpuid") && check_end())  { out[0]=0x0F; out[1]=0xA2; olen=2; return true; }
                if (ml == 5 && dev_streq_cstr(m, 5, "rdtsc") && check_end())  { out[0]=0x0F; out[1]=0x31; olen=2; return true; }
                if (ml == 6 && dev_streq_cstr(m, 6, "lfence") && check_end()) { out[0]=0x0F; out[1]=0xAE; out[2]=0xE8; olen=3; return true; }
                if (ml == 6 && dev_streq_cstr(m, 6, "mfence") && check_end()) { out[0]=0x0F; out[1]=0xAE; out[2]=0xF0; olen=3; return true; }
                if (ml == 6 && dev_streq_cstr(m, 6, "sfence") && check_end()) { out[0]=0x0F; out[1]=0xAE; out[2]=0xF8; olen=3; return true; }
                if (ml == 3 && dev_streq_cstr(m, 3, "rep")) {
                    skip_ws_cmt();
                    if (p + 3 <= len && dev_streq_cstr(s + p, 3, "nop")) {
                        p += 3;
                        if (check_end()) { out[0]=0xF3; out[1]=0x90; olen=2; return true; }
                    }
                    return false;
                }
                // `pushf; pop %r64` / `pushfq; pop %r64`
                if ((ml == 5 && dev_streq_cstr(m, 5, "pushf")) || (ml == 6 && dev_streq_cstr(m, 6, "pushfq"))) {
                    skip_ws_cmt();
                    if (p + 3 < len && dev_streq_cstr(s + p, 3, "pop") && (s[p + 3] == ' ' || s[p + 3] == '\t' || s[p + 3] == 'q')) {
                        p += (s[p + 3] == 'q') ? 4 : 3;
                        uint8_t r = 0, sz = 0;
                        if (parse_reg(r, sz) && sz == 8 && check_end()) {
                            out[olen++] = 0x9C;
                            if (r >= 8) out[olen++] = 0x41;
                            out[olen++] = (uint8_t)(0x58 + (r & 7));
                            return true;
                        }
                    }
                    return false;
                }
                // `push %r64; popf` / `pushq %r64; popfq`
                if ((ml == 4 && dev_streq_cstr(m, 4, "push")) || (ml == 5 && dev_streq_cstr(m, 5, "pushq"))) {
                    uint8_t r = 0, sz = 0;
                    if (parse_reg(r, sz) && sz == 8) {
                        skip_ws_cmt();
                        if (p + 4 <= len && dev_streq_cstr(s + p, 4, "popf")) {
                            p += 4;
                            if (p < len && s[p] == 'q') p++;
                            if (check_end()) {
                                if (r >= 8) out[olen++] = 0x41;
                                out[olen++] = (uint8_t)(0x50 + (r & 7));
                                out[olen++] = 0x9D;
                                return true;
                            }
                        }
                    }
                    return false;
                }
                // Port I/O: inb/inw/inl %dx, %al/%ax/%eax and outb/outw/outl %al/%ax/%eax, %dx
                if (ml == 3 && m[0] == 'i' && m[1] == 'n' && (m[2]=='b'||m[2]=='w'||m[2]=='l')) {
                    uint8_t r1=0, sz1=0, r2=0, sz2=0;
                    if (parse_reg(r1, sz1) && r1==2 && sz1==2 && eat_comma() && parse_reg(r2, sz2) && r2==0 && check_end()) {
                        if (m[2]=='b' && sz2==1) { out[0]=0xEC; olen=1; return true; }
                        if (m[2]=='w' && sz2==2) { out[0]=0x66; out[1]=0xED; olen=2; return true; }
                        if (m[2]=='l' && sz2==4) { out[0]=0xED; olen=1; return true; }
                    }
                    return false;
                }
                if (ml == 4 && m[0] == 'o' && m[1] == 'u' && m[2] == 't' && (m[3]=='b'||m[3]=='w'||m[3]=='l')) {
                    uint8_t r1=0, sz1=0, r2=0, sz2=0;
                    if (parse_reg(r1, sz1) && r1==0 && eat_comma() && parse_reg(r2, sz2) && r2==2 && sz2==2 && check_end()) {
                        if (m[3]=='b' && sz1==1) { out[0]=0xEE; olen=1; return true; }
                        if (m[3]=='w' && sz1==2) { out[0]=0x66; out[1]=0xEF; olen=2; return true; }
                        if (m[3]=='l' && sz1==4) { out[0]=0xEF; olen=1; return true; }
                    }
                    return false;
                }
                // bsf/bsr/popcnt %r, %r
                if ((ml == 3 || ml == 4) && (dev_streq_cstr(m, 3, "bsf") || dev_streq_cstr(m, 3, "bsr"))) {
                    uint8_t rs=0, szs=0, rd=0, szd=0;
                    if (parse_reg(rs, szs) && eat_comma() && parse_reg(rd, szd) && szs==szd && (szs==4||szs==8) && check_end()) {
                        emit_rex(szs==8, rd, rs);
                        out[olen++] = 0x0F;
                        out[olen++] = (m[2] == 'f') ? 0xBC : 0xBD;
                        out[olen++] = (uint8_t)(0xC0 | ((rd & 7) << 3) | (rs & 7));
                        return true;
                    }
                    return false;
                }
                if ((ml == 7) && (dev_streq_cstr(m, 7, "popcntl") || dev_streq_cstr(m, 7, "popcntq"))) {
                    uint8_t rs=0, szs=0, rd=0, szd=0;
                    uint8_t want = (m[6] == 'q') ? 8 : 4;
                    if (parse_reg(rs, szs) && eat_comma() && parse_reg(rd, szd) && szs==want && szd==want && check_end()) {
                        out[olen++] = 0xF3;
                        emit_rex(want==8, rd, rs);
                        out[olen++] = 0x0F; out[olen++] = 0xB8;
                        out[olen++] = (uint8_t)(0xC0 | ((rd & 7) << 3) | (rs & 7));
                        return true;
                    }
                    return false;
                }
            }

            // [lock] btq/btsq/btrq/btcq %r64, (%r64)
            if ((ml == 3 && dev_streq_cstr(m, 3, "btq")) ||
                (ml == 4 && (dev_streq_cstr(m, 4, "btsq") || dev_streq_cstr(m, 4, "btrq") || dev_streq_cstr(m, 4, "btcq")))) {
                uint8_t rs=0, sz=0, base=0;
                if (parse_reg(rs, sz) && sz == 8 && eat_comma() && parse_mem_ind(base) && check_end()) {
                    if (has_lock) out[olen++] = 0xF0;
                    emit_rex(true, rs, base);
                    out[olen++] = 0x0F;
                    out[olen++] = (ml == 3) ? 0xA3 : ((m[2]=='s') ? 0xAB : ((m[2]=='r') ? 0xB3 : 0xBB));
                    emit_modrm_ind(rs, base);
                    return true;
                }
                return false;
            }
            // [lock] xadd{l,q} / cmpxchg{l,q} / xchg{l,q} %r, (%r)
            if ((ml == 5 && (dev_streq_cstr(m, 5, "xaddl") || dev_streq_cstr(m, 5, "xaddq") ||
                             dev_streq_cstr(m, 5, "xchgl") || dev_streq_cstr(m, 5, "xchgq"))) ||
                (ml == 8 && (dev_streq_cstr(m, 8, "cmpxchgl") || dev_streq_cstr(m, 8, "cmpxchgq")))) {
                uint8_t want = (m[ml - 1] == 'q') ? 8 : 4;
                uint8_t rs=0, sz=0, base=0;
                if (parse_reg(rs, sz) && sz == want && eat_comma() && parse_mem_ind(base) && check_end()) {
                    if (has_lock) out[olen++] = 0xF0;
                    emit_rex(want == 8, rs, base);
                    if (ml == 8) { out[olen++] = 0x0F; out[olen++] = 0xB1; }
                    else if (m[1] == 'a') { out[olen++] = 0x0F; out[olen++] = 0xC1; }
                    else { out[olen++] = 0x87; }
                    emit_modrm_ind(rs, base);
                    return true;
                }
                return false;
            }
            // [lock] inc{l,q} / dec{l,q} (%r)
            if (ml == 4 && (dev_streq_cstr(m, 4, "incl") || dev_streq_cstr(m, 4, "incq") ||
                            dev_streq_cstr(m, 4, "decl") || dev_streq_cstr(m, 4, "decq"))) {
                uint8_t base=0;
                if (parse_mem_ind(base) && check_end()) {
                    if (has_lock) out[olen++] = 0xF0;
                    emit_rex(m[3] == 'q', 0, base);
                    out[olen++] = 0xFF;
                    emit_modrm_ind((m[0] == 'i') ? 0 : 1, base);
                    return true;
                }
                return false;
            }
            // [lock] add/sub/and/or/xor{l,q} %r, (%r)
            if ((ml == 4 && (dev_streq_cstr(m, 4, "addl") || dev_streq_cstr(m, 4, "addq") ||
                             dev_streq_cstr(m, 4, "subl") || dev_streq_cstr(m, 4, "subq") ||
                             dev_streq_cstr(m, 4, "andl") || dev_streq_cstr(m, 4, "andq") ||
                             dev_streq_cstr(m, 4, "xorl") || dev_streq_cstr(m, 4, "xorq"))) ||
                (ml == 3 && (dev_streq_cstr(m, 3, "orl") || dev_streq_cstr(m, 3, "orq")))) {
                uint8_t want = (m[ml - 1] == 'q') ? 8 : 4;
                uint8_t rs=0, sz=0, base=0;
                if (parse_reg(rs, sz) && sz == want && eat_comma() && parse_mem_ind(base) && check_end()) {
                    if (has_lock) out[olen++] = 0xF0;
                    emit_rex(want == 8, rs, base);
                    uint8_t opc = (m[0]=='a' && m[1]=='d') ? 0x01 :
                                  (m[0]=='s') ? 0x29 :
                                  (m[0]=='a') ? 0x21 :
                                  (m[0]=='o') ? 0x09 : 0x31;
                    out[olen++] = opc;
                    emit_modrm_ind(rs, base);
                    return true;
                }
                return false;
            }
            return false;
        };

        if (ipos >= icap) tu_diag(*env, TUD_ASM_LONG);
        uint8_t raw_b[16]; uint8_t raw_len = 0;
        uint8_t what = 0u; uint32_t regs = 0u;
        if (describe && !clob_other && asm_text_plain(inst, ipos)) {
            uint32_t rd = 0u, wr = clobber_mask; bool xmm = used_x != 0u || clob_vec, mem = is_vol || clob_mem || n_outputs == 0;
            for (int i = 0; i < n_ops; i++) {
                const AsmOp& op = ops[i];
                if (op.kind == 1) { rd |= 1u << op.reg; mem = true; }
                else if (op.kind == 0) { if (!op.is_output || op.is_rw) rd |= 1u << op.reg; if (op.is_output) wr |= 1u << op.reg; }
                else if (op.kind == 8) xmm = true;
                else if (op.kind != 3 && op.kind != 5) mem = true;
                if (op.is_reg_var) wr |= 1u << RSP;
            }
            if (!((rd | wr) & (1u << RSP | 1u << RBP | 1u << RBX | 0xF000u))) { what = (uint8_t)(IR_ASM_KNOWN | (xmm ? IR_ASM_XMM : 0u) | (mem ? 0u : IR_ASM_REGS)); regs = rd | (wr & 0xFFFFu) << 16; }
        }
        if (!is_goto && try_encode_simple_asm(inst, ipos, raw_b, raw_len) && !(what && raw_len > 8u)) {
            if (raw_len > 0) a.raw_bytes(raw_b, raw_len, what, regs);
            else if (what || all_ws) a.asm_barrier(what, regs);
        } else {
            uint32_t aoff = tu_alloc_asm_text(*env, ipos + 1);
            if (aoff != UINT32_MAX) {
                for (uint32_t k = 0; k < ipos; k++) env->asm_text[aoff + k] = inst[k];
                env->asm_text[aoff + ipos] = '\0';
                a.inline_asm(aoff, ipos, what, regs);
            }
        }

        // 8. Capture `=@cc*` flag outputs IMMEDIATELY (before any instruction can modify EFLAGS!)
        for (int i = 0; i < n_ops; i++) {
            const AsmOp& op = ops[i];
            if (op.is_output && op.kind == 5) {
                a.setcc(op.cc_code, R11);
                a.mov_mr64(RBP, op.val_slot, R11);
            }
        }

        // 9. Spill all register outputs to their val_slots
        for (int i = 0; i < n_ops; i++) {
            const AsmOp& op = ops[i];
            if (op.is_output && op.kind == 0 && !op.is_reg_var) {
                a.mov_mr64(RBP, op.val_slot, op.reg);
            }
            if (op.is_output && op.kind == 8) a.movsd_mx(RBP, op.val_slot, op.reg);
        }

        // 10. Restore callee-saved registers!
        for (int r = 0; r < 5; r++) {
            if (touch_mask & (1u << CALLEE_R[r])) {
                a.mov_rm64(CALLEE_R[r], RBP, csave_slot[r]);
            }
        }

        // 11. Write all register / cc_flag outputs back to their C lvalues!
        for (int i = 0; i < n_ops; i++) {
            const AsmOp& op = ops[i];
            if (op.is_reg_var) continue;
            if (op.is_output && (op.kind == 0 || op.kind == 5 || op.kind == 8) && op.addr_slot != 0) {
                if (fp_opd(op.expr_tid)) emit_load(op.expr_tid, RBP, op.val_slot); else
                a.mov_rm64(RAX, RBP, op.val_slot);
                a.mov_rm64(RCX, RBP, op.addr_slot);
                emit_store(op.expr_tid, RCX, 0, op.addr_space);
            }
        }

        cur = saved_cur;
        cur.pos = after_semi;
    }

    // O(1) inline fast-reject for obviously-runtime `if (cond)` expressions (avoids ABI call to is_range_const_bool!)
    __device__ __forceinline__ bool if_cond_maybe_const(uint32_t cs, uint32_t ce) const {
        peel_outer_parens(cs, ce);
        uint32_t n = ce - cs;
        if (n == 0) return false;
        if (n == 1) {
            uint8_t k0 = __ldg(cur.kinds + cs);
            if (k0 == TK_INT || k0 == TK_CHAR) return true;
            if (k0 == TK_IDENT) {
                int32_t li = find_local(__ldg(cur.vals + cs), cur.src + __ldg(cur.offs + cs), __ldg(cur.lens + cs));
                if (li >= 0) return (sc->locals[li].kind == 3) || (sc->locals[li].kind == 0 && sc->locals[li].known_kind == 1);
                return true;
            }
            return false;
        }
        if (n == 2) {
            uint8_t k0 = __ldg(cur.kinds + cs);
            if (k0 == TK_STAR) return false;
            if (k0 == TK_BANG) {
                uint8_t k1 = __ldg(cur.kinds + cs + 1u);
                if (k1 == TK_IDENT) {
                    int32_t li = find_local(__ldg(cur.vals + cs + 1u), cur.src + __ldg(cur.offs + cs + 1u), __ldg(cur.lens + cs + 1u));
                    if (li >= 0) return (sc->locals[li].kind == 3) || (sc->locals[li].kind == 0 && sc->locals[li].known_kind == 1);
                }
                return true;
            }
        }
        if (n == 3 && __ldg(cur.kinds + cs) == TK_IDENT) {
            uint8_t k1 = __ldg(cur.kinds + cs + 1u);
            if (k1 == TK_ARROW || k1 == TK_DOT) return false;
            if (k1 >= TK_LT && k1 <= TK_NE) {
                int32_t li = find_local(__ldg(cur.vals + cs), cur.src + __ldg(cur.offs + cs), __ldg(cur.lens + cs));
                if (li >= 0 && sc->locals[li].kind == 0 && sc->locals[li].known_kind == 0) return false;
            }
        }
        // Fast-reject `!p->field`, `p->field == x`, `a[i] == x` (100% runtime in both C99 and kernel!)
        if (n == 4 && __ldg(cur.kinds + cs) == TK_BANG && __ldg(cur.kinds + cs + 1u) == TK_IDENT) {
            uint8_t k2 = __ldg(cur.kinds + cs + 2u);
            if (k2 == TK_ARROW || k2 == TK_DOT) return false;
        }
        if (n == 5 && __ldg(cur.kinds + cs) == TK_IDENT) {
            uint8_t k1 = __ldg(cur.kinds + cs + 1u);
            uint8_t k3 = __ldg(cur.kinds + cs + 3u);
            if ((k1 == TK_ARROW || k1 == TK_DOT) && k3 >= TK_LT && k3 <= TK_NE) return false;
        }
        // In pure-C99 non-kernel builds, skip full recursive is_range_const_bool on multi-clause runtime expressions
        // unless they contain a standalone boolean literal (`0`/`1`), `sizeof`/`__builtin_constant_p`, `int cmp int`,
        // or a known-const local (checked in O(1) via 64-bit const_local_bloom)!
        if (!is_kernel_model() && (!has_any_const_local || num_const_locals <= 64u) && n >= 4u) {
            uint64_t bloom = has_any_const_local ? const_local_bloom : 0ULL;
            for (uint32_t p = cs; p < ce; p++) {
                uint8_t k = __ldg(cur.kinds + p);
                if (k == TK_IDENT && bloom != 0ULL) {
                    if (bloom & (1ULL << (__ldg(cur.vals + p) & 63u))) return true;
                }
                if (k == TK_SIZEOF || k == TK_ALIGNOF || k == TK_BUILTIN_CONSTANT_P ||
                    k == TK_BUILTIN_CHOOSE_EXPR || k == TK_GENERIC || k == TK_BUILTIN_OFFSETOF) {
                    return true;
                }
                if (k == TK_INT || k == TK_CHAR) {
                    uint8_t pk = (p > cs) ? __ldg(cur.kinds + p - 1u) : TK_LPAREN;
                    uint8_t nk = (p + 1u < ce) ? __ldg(cur.kinds + p + 1u) : TK_RPAREN;
                    if ((pk == TK_LPAREN || pk == TK_BANG || pk == TK_LAND || pk == TK_LOR) &&
                        (nk == TK_RPAREN || nk == TK_LAND || nk == TK_LOR)) {
                        return true;
                    }
                    if (p + 2u < ce && nk >= TK_LT && nk <= TK_NE) {
                        uint8_t k2 = __ldg(cur.kinds + p + 2u);
                        if (k2 == TK_INT || k2 == TK_CHAR) return true;
                    }
                }
            }
            return false;
        }
        return true;
    }

    // Outlined `switch (expr) stmt` handler (keeps gen_stmt compact in L1I!)
    // ---- cgfix: `while (n--)`, `while (n-- > 0)`, `do .. while (n--)` on a local integer ----
    // The general path computes the old value, keeps a copy of it, decrements, stores, and then tests
    // the copy: seven instructions of loop control. The decrement itself says what the old value was:
    // after `sub n, 1` the borrow is set exactly when n was 0, and "less" (SF != OF) exactly when n was
    // <= 0 as a signed number. So: load, sub 1, store (moves leave EFLAGS alone), one conditional jump.
    // With n in a register that is `sub reg, 1; jb / jl`.
    // The cursor is behind the `(` of the condition; the whole condition must be `n--`, `n-- != 0` or
    // `n-- > 0`. Returns the index of the jump (taken when the condition is false if jump_if_false, else
    // when it is true) with the cursor behind the `)`, or UINT32_MAX with nothing emitted or consumed.
    // A `while` loop gets the test twice, as a guard in front and at the bottom (`sub; jb exit; top: body;
    // sub; jae top`): no jump back to a test at the top, and still a loop that is entered at its first op.
    __device__ __noinline__ uint32_t cg_cond_postdec(bool jump_if_false, int32_t* out_li = nullptr, uint32_t* out_form = nullptr) {
#ifdef GPUCC_CG_NO_COND_POSTDEC
        return UINT32_MAX;
#endif
        if (cur.kind() != TK_IDENT || cur.kind(1) != TK_DEC) return UINT32_MAX;
        uint32_t form = 0u, adv = 0u;
        if (cur.kind(2) == TK_RPAREN) adv = 3u;
        else if ((cur.kind(2) == TK_NE || cur.kind(2) == TK_GT) && cur.kind(3) == TK_INT && cur.tok_val(3) == 0ULL && cur.kind(4) == TK_RPAREN) {
            form = (cur.kind(2) == TK_GT) ? 1u : 0u; adv = 5u;
        } else return UINT32_MAX;
        const int32_t li = find_local(cur.tok_val(), cur.tok_str(), cur.tok_len());
        if (li < 0 || sc->locals[li].kind != 0 || sc->locals[li].known_kind == 3 || sc->locals[li].known_kind == 4) return UINT32_MAX;
        const TypeRec& lt = env->types[sc->locals[li].type_id];
        if (!(lt.kind >= TY_I8 && lt.kind <= TY_U64) || (lt.size != 1u && lt.size != 2u && lt.size != 4u && lt.size != 8u)) return UINT32_MAX;
        cur.pos += adv;
        if (out_li) *out_li = li;
        if (out_form) *out_form = form;
        return cg_postdec_jcc(li, form, jump_if_false);
    }
    // The code of it: local `li` counted down by one, and the jump (form 1: the condition is `n-- > 0`).
    __device__ __noinline__ uint32_t cg_postdec_jcc(int32_t li, uint32_t form, bool jump_if_false) {
        const uint32_t ltid = sc->locals[li].type_id;
        const TypeRec& lt = env->types[ltid];
        if (sc->locals[li].known_kind == 1) { sc->locals[li].known_kind = 0; const_memo_epoch++; }
        const int32_t slot = sc->locals[li].rbp_off;
        const uint32_t pgo_c = (env->prof.mode & 1u) ? pgo_site(PROF_K_BR, cur.pos, PROF_T_LOOP, jump_if_false ? 0u : 1u) : UINT32_MAX;
        pgo_count(pgo_c);
        emit_load(ltid, RBP, slot);
        if (lt.size == 8u) a.sub_ri64(RAX, 1); else a.sub_ri32(RAX, 1);
        emit_store(ltid, RBP, slot);
        // false: the old value was 0 (borrow), or for a signed `> 0` it was <= 0 (less)
        const bool sgn = (form == 1u) && !lt.is_unsigned;
        const uint8_t cc_false = sgn ? CC_L : CC_B, cc_true = sgn ? CC_GE : CC_AE;
        const uint32_t j = a.jcc_rel32(jump_if_false ? cc_false : cc_true);
        if (env->prof.mode) pgo_jump(j, cur.pos, jump_if_false, PROF_T_LOOP, pgo_c);
        return j;
    }

    // ---- cgfix: __builtin_expect on the condition of an `if` ----
    // The cursor is on the `(` of `if (...)`. 1: the whole condition is `__builtin_expect(X, c)` with a
    // constant c != 0 (what likely(X) expands to), 2: with c == 0 (unlikely(X)); a leading `!` swaps
    // them; 0: no hint. Parentheses around the whole are looked through.
    __device__ __noinline__ uint32_t cg_if_expect() const {
#ifdef GPUCC_CG_NO_EXPECT
        return 0u;
#endif
        const uint32_t* dm = cur.ts->d_match;
        if (!dm || cur.kind() != TK_LPAREN) return 0u;
        uint32_t s = cur.pos + 1u, e = __ldg(dm + cur.pos);
        if (e == UINT32_MAX || e >= cur.end || e <= s + 4u) return 0u;
        bool neg = false;
        while (true) {
            if (e > s + 2u && __ldg(cur.kinds + s) == TK_LPAREN && __ldg(dm + s) == e - 1u) { s++; e--; continue; }
            if (__ldg(cur.kinds + s) == TK_BANG && e > s + 5u) { neg = !neg; s++; continue; }
            break;
        }
        if (e <= s + 5u || __ldg(cur.kinds + s) != TK_BUILTIN_EXPECT || __ldg(cur.kinds + s + 1u) != TK_LPAREN ||
            __ldg(dm + s + 1u) != e - 1u) return 0u;
        uint32_t comma = UINT32_MAX;
        for (uint32_t p = s + 2u; p < e - 1u; p++) {
            const uint8_t k = __ldg(cur.kinds + p);
            if (k == TK_LPAREN || k == TK_LBRACK || k == TK_LBRACE) { const uint32_t m = __ldg(dm + p); if (m == UINT32_MAX || m >= e - 1u || m <= p) return 0u; p = m; continue; }
            if (k == TK_COMMA) comma = p;
        }
        int64_t c = 0;
        if (comma == UINT32_MAX || comma + 1u >= e - 1u || try_eval_fast_const(comma + 1u, e - 1u, c) != 1) return 0u;
        return ((c != 0) != neg) ? 1u : 2u;
    }

    __device__ __noinline__ void gen_stmt_switch(int depth) {
        cur.pos++;
        if (cur.kind() == TK_LPAREN) {
            uint32_t cond_s = cur.pos + 1;
            uint32_t save_lp = cur.pos;
            cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            uint32_t cond_e = (cur.pos > cond_s) ? (cur.pos - 1) : cond_s;
            int64_t sw_val = 0;
            if (cur.kind() == TK_LBRACE && if_cond_maybe_const(cond_s, cond_e) && is_range_pure_const(cond_s, cond_e, sw_val)) {
                uint32_t body_lbrace = cur.pos;
                uint32_t body_rbrace = (cur.ts->d_match[body_lbrace] != UINT32_MAX && cur.ts->d_match[body_lbrace] < cur.end)
                                       ? cur.ts->d_match[body_lbrace] : cur.end;
                uint32_t match_pos = UINT32_MAX, def_pos = UINT32_MAX;
                // Only the chosen case is compiled, up to where control certainly leaves it. That takes a body whose
                // other parts nobody needs: `whole` = compile all of it the ordinary way. (A label some goto may use;
                // a case label inside a block or behind an `if`; a declaration at the top of the body.)
                // Nor does a value count that depends on the type of the controlling expression: negative ones and large ones.
                bool whole = sw_val < 0 || sw_val > 2147483647LL || range_has_label(body_lbrace + 1u, body_rbrace);
                uint32_t p = body_lbrace + 1;
                int bdep = 0;
                while (p < body_rbrace && !whole) {
                    uint8_t tk = cur.kinds[p];
                    const uint8_t pk = cur.kinds[p - 1u];
                    if (tk == TK_LBRACE) { bdep++; p++; continue; }
                    if (tk == TK_RBRACE) { if (bdep > 0) bdep--; p++; continue; }
                    if (tk == TK_SWITCH) {   // its cases are its own
                        TokCursor sw = cur; sw.pos = p + 1u; sw.end = body_rbrace;
                        sw.skip_balanced(TK_LPAREN, TK_RPAREN);
                        if (sw.pos >= body_rbrace || cur.kinds[sw.pos] != TK_LBRACE || cur.ts->d_match[sw.pos] == UINT32_MAX || cur.ts->d_match[sw.pos] >= body_rbrace) { whole = true; break; }
                        p = cur.ts->d_match[sw.pos] + 1u;
                        continue;
                    }
                    if (tk == TK_CASE || tk == TK_DEFAULT) {
                        if (tk == TK_DEFAULT && pk == TK_COMMA) { p++; continue; }   // _Generic
                        if (bdep != 0 || (pk != TK_LBRACE && pk != TK_RBRACE && pk != TK_SEMI && pk != TK_COLON)) { whole = true; break; }
                    } else if (bdep == 0 && (pk == TK_LBRACE || pk == TK_RBRACE || pk == TK_SEMI || pk == TK_COLON)) {
                        const uint32_t save_p = cur.pos;
                        cur.pos = p;
                        const bool dcl = is_local_or_global_type_start();
                        cur.pos = save_p;
                        if (dcl) { whole = true; break; }
                    }
                    if (tk == TK_CASE) {
                        TokCursor cc{cur.ts, p + 1, body_rbrace, cur.dscr};
                        int64_t cv = const_expr_here(cc);
                        int64_t cv_hi = cv;
                        if (cc.match(TK_ELLIPSIS)) cv_hi = const_expr_here(cc);
                        cc.match(TK_COLON);
                        if (cv < -2147483648LL || cv > 4294967295LL || cv_hi < cv || cv_hi > 4294967295LL || (cv < 0 && cv_hi >= 0)) { whole = true; break; }
                        if (sw_val >= cv && sw_val <= cv_hi && match_pos == UINT32_MAX) match_pos = cc.pos;
                        p = cc.pos;
                        continue;
                    }
                    if (tk == TK_DEFAULT) {
                        p++;
                        if (p < body_rbrace && cur.kinds[p] == TK_COLON) p++;
                        if (def_pos == UINT32_MAX) def_pos = p;
                        continue;
                    }
                    p++;
                }
                if (!whole) {
                uint32_t pick = (match_pos != UINT32_MAX) ? match_pos : def_pos;
                uint32_t b_start = num_breaks;
                if (loop_depth < FC_MAX_LOOPS) sc->loops[loop_depth++] = {b_start, num_conts, true, num_locals}; else table_full();
                if (pick != UINT32_MAX) {
                    TokCursor saved = cur;
                    cur.pos = pick;
                    cur.end = body_rbrace;
                    push_scope();
                    bool broke = false;
                    while (cur.pos < cur.end && !broke) {
                        uint8_t nk = cur.kind();
                        if (nk == TK_CASE || nk == TK_DEFAULT) {
                            if (nk == TK_CASE) {
                                cur.pos++; const_expr_here(cur);
                                if (cur.match(TK_ELLIPSIS)) const_expr_here(cur);
                                cur.match(TK_COLON);
                            } else { cur.pos++; cur.match(TK_COLON); }
                            continue;
                        }
                        if (nk == TK_BREAK) { cur.pos++; cur.match(TK_SEMI); broke = true; break; }
                        uint32_t bf = cur.pos;
                        gen_stmt(depth + 1);
                        // (a `break` or `return` that control may pass by is no end: what follows, the next cases included, still runs)
                        if (stmt_terminated) { broke = true; break; }
                        if (cur.pos == bf) cur.pos++;
                    }
                    pop_scope();
                    cur = saved;
                }
                if (loop_depth > 0) loop_depth--;
                uint32_t exit_pos = a.pos;
                // a jump to the exit from the middle: locals the body changes are not constant behind it
                if (num_breaks > b_start) invalidate_mutated_locals(body_lbrace, body_rbrace);
                for (uint32_t bi = b_start; bi < num_breaks; bi++) a.patch_branch(sc->break_patches[bi], exit_pos);
                num_breaks = b_start;
                cur.pos = (body_rbrace < cur.end) ? (body_rbrace + 1) : cur.end;
                stmt_terminated = false;
                return;
                }
            }
            cur.pos = save_lp;
        }
        cur.match(TK_LPAREN);
        ExprVal ev = gen_expr(depth + 1);
        cur.match(TK_RPAREN);
        bf_promote(ev);
        uint32_t etid = ty_int_promote(*env, ty_decay(*env, ev.type_id));
        if (ty_is_i128(env->types[etid])) tu_diag(*env, TUD_INT128);   // (its cases are compared in 64 bits)
        emit_cast(ev.type_id, etid);
        int32_t slot = alloc_stack(8, 8);
        a.mov_mr64(RBP, slot, RAX);

        uint32_t j_disp = a.jmp_rel32();
        uint32_t b_start = num_breaks;
        uint32_t c_start = num_cases;

        if (switch_depth < FC_MAX_SWITCHES) {
            sc->switches[switch_depth++] = {j_disp, c_start, 0, -1, b_start, etid, slot};
        } else table_full();
        if (loop_depth < FC_MAX_LOOPS) sc->loops[loop_depth++] = {b_start, num_conts, true, num_locals}; else table_full();

        invalidate_mutated_locals(cur.pos, cur.end);
#ifdef GPUCC_ARCH_D_ONLY
        if (par_desc && par_desc->mode == PAR_SWITCH && !par_desc->skel_ok &&
            !inline_depth && cur.pos == par_desc->split_lbrace &&
            !has_any_cleanup && num_locals < FC_MAX_LOCALS && switch_depth > 0 && loop_depth > 0) {
            push_scope();
            if (par_desc->seq_start_tok > par_desc->split_lbrace + 1u) {
                TokCursor saved_sw = cur;
                cur.pos = par_desc->split_lbrace + 1u;
                cur.end = par_desc->seq_start_tok;
                while (cur.pos < cur.end && cur.kind() != TK_EOF) {
                    uint32_t bf = cur.pos;
                    if (is_local_or_global_type_start()) gen_local_decl(depth + 1);
                    else gen_stmt(depth + 1);
                    if (cur.pos == bf) cur.pos++;
                }
                cur = saved_sw;
                invalidate_mutated_locals(par_desc->seq_start_tok, par_desc->split_rbrace);
            }
            branch_depth++;
            snapshot_par_state(*par_desc);
            branch_depth--;
            par_desc->hole_ir_pos = a.pos;
            par_desc->sw_j_disp = j_disp;
            par_desc->sw_expr_slot = slot;
            par_desc->sw_expr_tid = etid;
            bool has_ol = false;
            for (int32_t li = (int32_t)loop_depth - 2; li >= 0; li--) {
                if (!sc->loops[li].is_switch) { has_ol = true; break; }
            }
            par_desc->has_outer_loop = has_ol ? 1u : 0u;
            uint32_t d_brk = a.jmp_rel32();
            if (num_breaks < FC_MAX_BREAKS) sc->break_patches[num_breaks++] = d_brk;
            uint32_t d_cnt = a.jmp_rel32();
            if (has_ol && num_conts < FC_MAX_CONTS) sc->cont_patches[num_conts++] = d_cnt;
            uint32_t d_ret = a.jmp_rel32();
            if (num_rets < FC_MAX_RETS) sc->ret_patches[num_rets++] = d_ret;
            par_desc->suffix_skel_pos = a.pos;
            par_desc->skel_ok = (!has_any_cleanup && num_locals < FC_MAX_LOCALS) ? 1u : 0u;
            pop_scope(false);
            cur.pos = (par_desc->split_rbrace < cur.end) ? (par_desc->split_rbrace + 1u) : cur.end;
            if (loop_depth > 0) loop_depth--;
            if (switch_depth > 0) {
                SwitchFrame sf = sc->switches[--switch_depth];
                num_cases = sf.case_start;
            }
            uint32_t exit_pos = a.pos;
            par_desc->skel_brk_pos = exit_pos;
            for (uint32_t i = b_start; i < num_breaks; i++) a.patch_branch(sc->break_patches[i], exit_pos);
            num_breaks = b_start;
            stmt_terminated = false;
            return;
        }
#endif
        branch_depth++;
        gen_stmt(depth + 1);
        branch_depth--;

        if (loop_depth > 0) loop_depth--;
        uint32_t j_after_body = a.jmp_rel32();

        a.patch_branch(switch_depth > 0 ? sc->switches[switch_depth - 1u].dispatch_jmp : j_disp, a.pos);   // (sw_note_case may have moved it on)
        if (switch_depth > 0) {
            SwitchFrame sf = sc->switches[--switch_depth];
            [[maybe_unused]] const uint32_t sw_disp = a.pos;
            a.mov_rm64(RAX, RBP, sf.expr_slot);
            // Larger switches: binary search over the sorted case values instead of a linear chain.
            const uint32_t sw_nc = sf.case_count;
            SwitchCaseRec* sw_cs = &sc->cases[sf.case_start];
            bool sw_sorted = (sw_nc >= 5u) && (env->compile_flags & CF_INLINE_SMALL);
            for (uint32_t i = 0; sw_sorted && i < sw_nc; i++) {
                if (sw_cs[i].span != 0u || sw_cs[i].val < -2147483648LL || sw_cs[i].val > 2147483647LL) sw_sorted = false;
            }
            if (sw_sorted) {
                for (uint32_t gap = sw_nc >> 1; gap > 0u; gap >>= 1) {       // shell sort by value
                    for (uint32_t i = gap; i < sw_nc; i++) {
                        SwitchCaseRec t = sw_cs[i];
                        uint32_t j = i;
                        while (j >= gap && sw_cs[j - gap].val > t.val) { sw_cs[j] = sw_cs[j - gap]; j -= gap; }
                        sw_cs[j] = t;
                    }
                }
            }
            // Dense case values: a jump table (bounds check, then an indirect jump through a table of
            // 32-bit offsets that sits in the code right behind it; see IR_JTAB). Not in kernel builds,
            // which must not contain bare indirect jumps.
            bool sw_table = false;
            uint64_t sw_range = 0ull;
#ifdef GPUCC_ARCH_D_ONLY
            if (sw_sorted && cf_jump_tables(env->compile_flags)) {
                sw_range = (uint64_t)(sw_cs[sw_nc - 1u].val - sw_cs[0].val) + 1ull;
                sw_table = sw_jtab_dense(env->tgt, sw_nc, sw_range) && (sf.default_pos >= 0 || num_breaks < FC_MAX_BREAKS);
            }
            if (sw_table) {
                const int64_t mn = sw_cs[0].val;
                if (mn != 0) a.sub_ri64(RAX, (int32_t)mn);
                a.cmp_ri64(RAX, (int32_t)(sw_range - 1ull));
                const uint32_t ja = a.jcc_rel32(CC_A);
                a.jtab(RAX, RCX);
                const uint32_t miss_ir = a.pos + (uint32_t)sw_range;   // the jump behind the table
                const uint32_t miss = (sf.default_pos >= 0) ? (uint32_t)sf.default_pos : miss_ir;
                uint32_t ci = 0u;
                for (uint64_t k = 0; k < sw_range; k++) {
                    const int64_t v = mn + (int64_t)k;
                    while (ci < sw_nc && sw_cs[ci].val < v) ci++;
                    const uint32_t e = a.jtab_ent((uint32_t)k);
                    a.patch_branch(e, (ci < sw_nc && sw_cs[ci].val == v) ? sw_cs[ci].target_pos : miss);
                    if (env->prof.mode & 2u) a.mark_weight(e, (ci < sw_nc && sw_cs[ci].val == v) ? sw_cs[ci].w : sf.default_w);
                }
                a.patch_branch(ja, miss);
                const uint32_t jd = a.jmp_rel32();    // never taken; ends the table for the control-flow passes
                if (sf.default_pos >= 0) a.patch_branch(jd, (uint32_t)sf.default_pos);
                else note_break_of(sf.break_start, jd);
            }
#endif
            const bool sw_bsearch = sw_sorted && !sw_table && (sw_nc >= 8u) &&
                              (sf.default_pos >= 0 || num_breaks + (sw_nc >> 1) + 2u < FC_MAX_BREAKS);
            if (sw_table) {
            } else if (sw_bsearch) {
                uint32_t st_lo[16], st_hi[16], st_patch[16];
                int sp = 0;
                st_lo[0] = 0u; st_hi[0] = sw_nc; st_patch[0] = UINT32_MAX; sp = 1;
                while (sp > 0) {
                    sp--;
                    uint32_t lo = st_lo[sp], hi = st_hi[sp];
                    if (st_patch[sp] != UINT32_MAX) a.patch_branch(st_patch[sp], a.pos);
                    while (hi - lo > 4u && sp < 15) {
                        uint32_t mid = (lo + hi) >> 1;
                        a.cmp_ri64(RAX, (int32_t)sw_cs[mid].val);
                        uint32_t je = a.jcc_rel32(CC_E);
                        a.patch_branch(je, sw_cs[mid].target_pos);
                        uint32_t jl = a.jcc_rel32(CC_L);
                        if (sw_cs[mid].w) {
                            const float l = sw_sum(sw_cs, lo, mid), m = sw_sum(sw_cs, mid, mid + 1u), h = sw_sum(sw_cs, mid + 1u, hi);
                            sw_odds(je, m, l + h); sw_odds(jl, l, h);
                        }
                        st_lo[sp] = lo; st_hi[sp] = mid; st_patch[sp] = jl; sp++;   // smaller half: emitted later
                        lo = mid + 1u;
                    }
                    for (uint32_t i = lo; i < hi; i++) {
                        a.cmp_ri64(RAX, (int32_t)sw_cs[i].val);
                        uint32_t jm = a.jcc_rel32(CC_E);
                        a.patch_branch(jm, sw_cs[i].target_pos);
                        if (sw_cs[i].w) sw_odds(jm, sw_sum(sw_cs, i, i + 1u), sw_sum(sw_cs, i + 1u, hi) + (sf.default_w > 1u ? exp2f((float)sf.default_w * 0.25f - 0.5f) : 0.0f));
                    }
                    uint32_t jd = a.jmp_rel32();   // no case in this leaf matched
                    if (sf.default_pos >= 0) a.patch_branch(jd, (uint32_t)sf.default_pos);
                    else note_break_of(sf.break_start, jd);
                }
            } else {
            sw_case_chain(sf.case_start, sf.case_count, sf.default_w);
            if (sf.default_pos >= 0) {
                uint32_t jd = a.jmp_rel32();
                a.patch_branch(jd, (uint32_t)sf.default_pos);
            }
            }
#ifdef GPUCC_ARCH_D_ONLY
            a.f_mark_switch(sw_disp);
#endif
            num_cases = sf.case_start;
        }

        uint32_t exit_pos = a.pos;
        a.patch_branch(j_after_body, exit_pos);
        for (uint32_t i = b_start; i < num_breaks; i++) a.patch_branch(sc->break_patches[i], exit_pos);
        num_breaks = b_start;
        stmt_terminated = false;
    }

    // ---- Short loops with a constant trip count, written out (docs/inlining.md) ----
    // `for (i = C; i < D; i++) body` with at most UNR_MAX_TRIP iterations becomes that many copies of the body, in
    // each of which i is a known constant: `v[i]` is then a fixed place, which for a local array is a
    // frame slot that can live in a register. Only when the body cannot change i, jumps in from nowhere, and stays
    // within UNR_MAX_TOKS tokens over all copies (UNR_ARR_TOKS when it subscripts a local array by i). The third clause may go on
    // behind the step of i (`i++, p += stride`): that part runs behind each copy.
    struct UnrPlan {
        uint32_t id;            // token of i in the first clause
        uint32_t body_s, body_e;
        uint32_t cost;          // body tokens over all iterations
        int64_t  start, step, last;   // last: the value of i behind the loop
        uint32_t trip;
        uint32_t more_s, more_e;   // the rest of the third clause, `p += n, q += m` of `i++, p += n, q += m`
        bool     arr;              // the body subscripts a local array by i
        bool     call;             // something in the body looks like a call: written out, an `unsigned` loop or one of more than UNR_MAX_TRIP iterations gains nothing then
    };
    // Can the tokens [s, e) change the variable named like token `id`?
    __device__ __noinline__ bool unr_mutates(uint32_t s, uint32_t e, uint32_t id) const {
        const uint64_t h = __ldg(cur.vals + id);
        for (uint32_t p = s; p < e; p++) {
            if (__ldg(cur.kinds + p) != TK_IDENT || __ldg(cur.vals + p) != h) continue;
            uint32_t l = p, r = p + 1u;
            while (l > s && __ldg(cur.kinds + l - 1u) == TK_LPAREN) l--;
            while (r < e && __ldg(cur.kinds + r) == TK_RPAREN) r++;
            const uint8_t pk = (l > s) ? __ldg(cur.kinds + l - 1u) : 0, nk = (r < e) ? __ldg(cur.kinds + r) : 0;
            if (pk == TK_AMP || pk == TK_INC || pk == TK_DEC || nk == TK_INC || nk == TK_DEC ||
                (nk >= TK_ASSIGN && nk <= TK_OR_ASSIGN)) return true;
        }
        return false;
    }
    // Reads the `for` at token p. False: not such a loop.
    __device__ __noinline__ bool unr_plan(uint32_t p, uint32_t lim, UnrPlan& u, int nest) {
        if (nest > 3 || p + 10u >= lim || __ldg(cur.kinds + p + 1u) != TK_LPAREN) return false;
        uint32_t c[3], n = 0, cm = 0u; int pd = 0;     // c: `;` `;` `)`, cm: the first `,` of the third clause
        uint32_t q = p + 2u;
        for (; q < lim && q < p + 64u; q++) {
            const uint8_t k = __ldg(cur.kinds + q);
            if (k == TK_LPAREN) pd++;
            else if (k == TK_RPAREN) { if (pd == 0) break; pd--; }
            else if (k == TK_COMMA) { if (n != 2u) return false; if (pd == 0 && cm == 0u) cm = q; }
            else if (k == TK_LBRACE) return false;
            else if (k == TK_SEMI) { if (pd != 0 || n >= 2u) return false; c[n++] = q; }
        }
        if (n != 2u || q >= lim || __ldg(cur.kinds + q) != TK_RPAREN) return false;
        c[2] = q;
        // `[int] i = C`
        uint32_t as = p + 2u; bool uns = false;
        while (as < c[0] && __ldg(cur.kinds + as) != TK_ASSIGN) {
            const uint8_t k = __ldg(cur.kinds + as);
            if (as + 1u < c[0] && __ldg(cur.kinds + as + 1u) == TK_ASSIGN ? k != TK_IDENT : (k != TK_INT_KW && k != TK_REGISTER && k != TK_UNSIGNED)) return false;
            uns = uns || k == TK_UNSIGNED;
            as++;
        }
        if (as >= c[0] || as < p + 3u || __ldg(cur.kinds + as - 1u) != TK_IDENT) return false;
        u.id = as - 1u;
        const uint64_t h = __ldg(cur.vals + u.id);
        if (!is_range_pure_const(as + 1u, c[0], u.start)) return false;
        // `i < D`
        if (__ldg(cur.kinds + c[0] + 1u) != TK_IDENT || __ldg(cur.vals + c[0] + 1u) != h) return false;
        const uint8_t rel = __ldg(cur.kinds + c[0] + 2u);
        if (rel != TK_LT && rel != TK_LE && rel != TK_GT && rel != TK_GE && rel != TK_NE) return false;
        int64_t bound = 0;
        for (uint32_t t = c[0] + 3u; t < c[1]; t++) {   // (nothing that binds weaker than the comparison)
            const uint8_t k = __ldg(cur.kinds + t);
            if (k != TK_INT && k != TK_IDENT && k != TK_PLUS && k != TK_MINUS && k != TK_STAR && k != TK_SLASH && k != TK_LPAREN && k != TK_RPAREN) return false;
        }
        if (c[0] + 3u >= c[1] || !is_range_pure_const(c[0] + 3u, c[1], bound)) return false;
        // `i++`, `++i`, `i--`, `--i`, `i += C`, `i -= C`
        const uint32_t s3 = c[1] + 1u, l3 = (cm ? cm : c[2]) - s3;
        u.more_s = cm ? cm + 1u : 0u; u.more_e = c[2]; u.arr = false;
        for (uint32_t t = u.more_s; cm && t < u.more_e; t++) if (__ldg(cur.kinds + t) == TK_IDENT && __ldg(cur.vals + t) == h) return false;
        u.step = 0;
        if (l3 == 2u) {
            const uint8_t k0 = __ldg(cur.kinds + s3), k1 = __ldg(cur.kinds + s3 + 1u);
            const uint32_t idp = (k0 == TK_IDENT) ? s3 : s3 + 1u;
            const uint8_t op = (k0 == TK_IDENT) ? k1 : k0;
            if (__ldg(cur.kinds + idp) != TK_IDENT || __ldg(cur.vals + idp) != h) return false;
            u.step = (op == TK_INC) ? 1 : (op == TK_DEC) ? -1 : 0;
        } else if (l3 == 3u && __ldg(cur.kinds + s3) == TK_IDENT && __ldg(cur.vals + s3) == h && __ldg(cur.kinds + s3 + 2u) == TK_INT) {
            const int64_t v = (int64_t)__ldg(cur.vals + s3 + 2u);
            if (v > 0 && v < 4096) u.step = (__ldg(cur.kinds + s3 + 1u) == TK_ADD_ASSIGN) ? v : (__ldg(cur.kinds + s3 + 1u) == TK_SUB_ASSIGN) ? -v : 0;
        }
        if (u.step == 0) return false;
        // (small non-negative values: the comparison means the same in every integer type; -1 only as the end of a
        // downward loop, compared with a plain literal)
        if (u.start < 0 || u.start > 4096 || bound < 0 || bound > 4096) return false;
        int64_t v = u.start; u.trip = 0u;
        while ((rel == TK_LT) ? v < bound : (rel == TK_LE) ? v <= bound : (rel == TK_GT) ? v > bound : (rel == TK_GE) ? v >= bound : v != bound) {
            if (++u.trip > (UNR_ARR_TRIP > UNR_VEC_TRIP ? UNR_ARR_TRIP : UNR_VEC_TRIP) || v < 0 || v > 8192) return false;
            v += u.step;
        }
        u.last = v;
        if (v < 0) {
            if (uns) return false;
            const uint32_t t = c[0] + 3u;
            if (t + 1u != c[1] || __ldg(cur.kinds + t) != TK_INT) return false;
            const char ch = cur.src[__ldg(cur.offs + t) + __ldg(cur.lens + t) - 1u];
            if (ch < '0' || ch > '9') return false;
        }
        // the body
        TokCursor sv = cur;
        cur.pos = c[2] + 1u; cur.end = lim;
        skip_dead_stmt(0);
        u.body_s = c[2] + 1u; u.body_e = cur.pos;
        cur = sv;
        if (u.body_e <= u.body_s || u.body_e - u.body_s > UNR_ARR_TOKS || u.body_e > lim) return false;
        for (uint32_t t = c[0] + 3u; t < c[1]; t++)      // a bound that is a local known to be constant must stay it
            if (__ldg(cur.kinds + t) == TK_IDENT && (__ldg(cur.vals + t) == h || unr_mutates(u.body_s, u.body_e, t) || (cm && unr_mutates(u.more_s, u.more_e, t)))) return false;
        if (unr_mutates(u.body_s, u.body_e, u.id) || range_is_entered(u.body_s, u.body_e)) return false;
        uint32_t toks = 0u;
        for (uint32_t t = u.body_s; t < u.body_e; t++) {
            const uint8_t k = __ldg(cur.kinds + t);
            // `do { ... } while (0)` from a statement macro is no loop
            if (k == TK_WHILE && __ldg(cur.kinds + t + 1u) == TK_LPAREN && __ldg(cur.kinds + t + 2u) == TK_INT && __ldg(cur.vals + t + 2u) == 0ull &&
                __ldg(cur.kinds + t + 3u) == TK_RPAREN) { t += 3u; continue; }
            if (k == TK_WHILE || k == TK_SWITCH || k == TK_CASE || k == TK_DEFAULT || k == TK_GOTO || k == TK_ASM || k == TK_STATIC ||
                k == TK_EXTERN || k == TK_TYPEDEF || k == TK_THREAD || k == TK_VOLATILE || k == TK_LAND && __ldg(cur.kinds + t - 1u) == TK_LPAREN) return false;
            if ((k == TK_STRUCT || k == TK_UNION || k == TK_ENUM) &&
                (__ldg(cur.kinds + t + 1u) == TK_LBRACE || __ldg(cur.kinds + t + 2u) == TK_LBRACE)) return false;
            if (k == TK_FOR) {                           // an inner loop: written out too, or the outer one stays
                UnrPlan in;
                if (!unr_plan(t, u.body_e, in, nest + 1)) return false;
                toks += (in.body_s - t) + in.cost;
                u.arr = u.arr || in.arr || unr_local_array(in.body_s, in.body_e, h);
                t = in.body_e - 1u;
                continue;
            }
            toks++;
        }
        u.call = false;
        for (uint32_t t = u.body_s; t + 1u < u.body_e && !u.call; t++) u.call = __ldg(cur.kinds + t) == TK_IDENT && __ldg(cur.kinds + t + 1u) == TK_LPAREN;
        if (uns && u.call) return false;
        bool vec = false;
        for (uint32_t t = u.body_s; t < u.body_e && !vec; t++) vec = __ldg(cur.kinds + t) == TK_BUILTIN_GPUCC_MM;
        vec = vec && u.trip <= UNR_VEC_TRIP;
        u.cost = (toks + (cm ? u.more_e - u.more_s : 0u)) * u.trip;
        // (the elements of a local array become frame slots, which can live in registers: that is worth more code)
        if ((u.cost > UNR_MAX_TOKS || (u.trip > UNR_MAX_TRIP && !vec)) && !u.arr) u.arr = unr_local_array(u.body_s, u.body_e, h);
        return u.cost <= (vec ? UNR_VEC_TOKS : u.arr ? UNR_ARR_TOKS : UNR_MAX_TOKS) && (vec || u.trip <= UNR_MAX_TRIP || (u.arr && !u.call && u.trip <= UNR_ARR_TRIP));
    }
    // Do the tokens [s, e) subscript a local array by the variable with name hash h: `v[i]`, `v[k][i]`, `v[i * 4 + 1]`, `v[x + i * 4]`?
    __device__ __noinline__ bool unr_local_array(uint32_t s, uint32_t e, uint64_t h) const {
        for (uint32_t p = s + 1u; p + 2u < e; p++) {
            if (__ldg(cur.kinds + p) != TK_LBRACK) continue;
            // a short subscript of names, numbers, `+`, `-` and `*`, the variable among them
            uint32_t q = p + 1u; bool has = false;
            while (q < e && q < p + 12u) {
                const uint8_t k = __ldg(cur.kinds + q);
                if (k == TK_IDENT) has = has || __ldg(cur.vals + q) == h;
                else if (k != TK_INT && k != TK_PLUS && k != TK_MINUS && k != TK_STAR && k != TK_LPAREN && k != TK_RPAREN) break;
                q++;
            }
            if (!has || q >= e || __ldg(cur.kinds + q) != TK_RBRACK) continue;
            uint32_t b = p - 1u;
            for (int k = 0; k < 2 && b > s + 3u && __ldg(cur.kinds + b) == TK_RBRACK && __ldg(cur.kinds + b - 2u) == TK_LBRACK; k++) b -= 3u;
            if (__ldg(cur.kinds + b) != TK_IDENT || __ldg(cur.kinds + b - 1u) == TK_DOT || __ldg(cur.kinds + b - 1u) == TK_ARROW) continue;
            const int32_t l = find_local(__ldg(cur.vals + b), nullptr, __ldg(cur.lens + b));
            if (l >= 0 && sc->locals[l].kind == 0 && (env->types[sc->locals[l].type_id].kind == TY_ARRAY ||
                                                      (sc->locals[l].known_kind == 0 && sc->locals[l].enum_val == LV_TO_ARRAY))) return true;
        }
        return false;
    }
    // The loop at `cur` (TK_FOR), written out. False: nothing emitted, cur unchanged.
    __device__ __noinline__ bool try_unroll_for(int depth) {
        if (!cf_hosted_opt(env->compile_flags) || (env->tgt.fe_off & FE_NO_UNROLL) || (env->prof.mode & 1u)) return false;
        UnrPlan u;
        if (!unr_plan(cur.pos, cur.end, u, 0)) return false;
        const uint32_t own = u.body_e - u.body_s, extra = (u.cost > own) ? (u.cost - own) : 0u;
        if (inl5_toks + extra > inl5_cap || a.pos + u.cost * 6u + 384u >= a.cap || loop_depth >= FC_MAX_LOOPS) return false;
#ifdef GPUCC_ARCH_D_ONLY
        if (par_desc && par_desc->mode != 0 && !inline_depth && par_desc->split_lbrace >= cur.pos && par_desc->split_lbrace < u.body_e) return false;
#endif
        const uint64_t h = __ldg(cur.vals + u.id);
        const uint32_t hl = __ldg(cur.lens + u.id);
        const bool decl = (u.id != cur.pos + 2u);
        if (!decl) {     // (a counter declared in the first clause is an `int` or `unsigned`)
            if (fx_vol != nullptr && fxv_has(fx_vol, h, FXV_VAR)) return false;      // (the name is declared volatile somewhere)
            if (!fx_plain_fn) return false;      // something volatile in this body: it may be the counter
            const int32_t l0 = find_local(h, nullptr, hl);
            if (l0 < 0 || sc->locals[l0].kind != 0 || sc->locals[l0].known_kind > 1) return false;   // (5: its address was taken)
            if (sc->locals[l0].type_id != TID_I32 && !(sc->locals[l0].type_id == TID_U32 && u.last >= 0 && !u.call)) return false;   // (other types would need their own arithmetic on the constant)
        }
        inl5_toks += extra;
        const TokCursor at = cur;
        cur.pos += 2u;
        push_scope();
        if (decl) gen_local_decl(depth + 1);
        const int32_t li = find_local(h, nullptr, hl);
        const uint32_t ltid = sc->locals[li].type_id;
        const int32_t slot = sc->locals[li].rbp_off;
        const uint32_t b_start = num_breaks;
        sc->loops[loop_depth++] = {b_start, num_conts, false, num_locals};
        branch_depth++;                                  // (nothing assigned in the copies becomes a known constant)
        // While a copy is compiled the counter is a named constant (like a local enumerator, kind 3): nothing in the body can
        // change it. Its slot is written where the program could see it: in front of a `break`, and behind the loop.
        bool has_break = false;
        for (uint32_t t = u.body_s; t < u.body_e && !decl; t++) if (__ldg(cur.kinds + t) == TK_BREAK) has_break = true;
        LocalVar& lv = sc->locals[li];
        int64_t v = u.start;
        for (uint32_t it = 0; it < u.trip; it++, v += u.step) {
            if (has_break) { a.mov_ri64(RAX, (uint64_t)v); emit_store(ltid, RBP, slot); }
            lv.enum_val = v; lv.kind = 3; lv.known_kind = 0;
            const_memo_epoch++;
            const uint32_t c_start = num_conts;
            sc->loops[loop_depth - 1u].cont_start = c_start;
            cur.pos = u.body_s; cur.end = u.body_e;
            gen_stmt(depth + 1);
            for (uint32_t i = c_start; i < num_conts; i++) a.patch_branch(sc->cont_patches[i], a.pos);
            num_conts = c_start;
            if (u.more_s) { cur.pos = u.more_s; cur.end = u.more_e; gen_expr(depth + 1); }
        }
        lv.kind = 0; lv.known_kind = 0;
        if (!decl) { a.mov_ri64(RAX, (uint64_t)v); emit_store(ltid, RBP, slot); }
        const_memo_epoch++;
        branch_depth--;
        loop_depth--;
        for (uint32_t i = b_start; i < num_breaks; i++) a.patch_branch(sc->break_patches[i], a.pos);
        num_breaks = b_start;
        cur = at; cur.pos = u.body_e;
        stmt_terminated = false;
        pop_scope(true);
        return true;
    }

    // ---- Statement Codegen ----
    __device__ __noinline__ void gen_stmt(int depth) {
        stmt_terminated = false;
        if (se_depth == 0u) { fx_plain = fx_plain_fn; a.f_nonvol(fx_plain); }   // F: a new statement (not one inside an expression)
        if (depth > 128) { table_full(); return; }
        if (cur.pos >= cur.end) return;
        uint8_t k = cur.kind();

        if (k == TK_SEMI) { cur.pos++; return; }
        if (tl.top != UINT32_MAX && (k == TK_RETURN || k == TK_IDENT) && try_tail_loop(depth)) return;
        if (k == TK_IDENT && at_local_labels()) { gen_local_labels(); return; }
        if (k == TK_STATIC_ASSERT) {
            cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN); cur.match(TK_SEMI); return;
        }
        if (k == TK_ASM) {
            if constexpr (ENABLE_INLINE_ASM) {
                uint64_t pt_asm0 = prof ? clock64() : 0ULL;
                gen_inline_asm(depth + 1);
                if (prof) { prof->clk_asm += (clock64() - pt_asm0); prof->cnt_asm++; }
            } else {
                cur.pos++;
                while (cur.pos < cur.end && (cur.kind() == TK_VOLATILE || cur.kind() == TK_INLINE || cur.kind() == TK_GOTO)) cur.pos++;
                if (cur.kind() == TK_LPAREN) cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                cur.match(TK_SEMI);
            }
            return;
        }

        // Compound block { ... } with unreachable-after-return dead-code elimination!
        if (k == TK_LBRACE) {
#ifdef GPUCC_ARCH_D_ONLY
            uint32_t lbrace_pos = cur.pos;
#endif
            cur.pos++;
            push_scope(true);
            bool block_dead = false;
            while (cur.pos < cur.end && cur.kind() != TK_RBRACE && cur.kind() != TK_EOF) {
#ifdef GPUCC_ARCH_D_ONLY
                if (par_desc && par_desc->mode == PAR_SEQ && !par_desc->skel_ok &&
                    !inline_depth && lbrace_pos == par_desc->split_lbrace && cur.pos == par_desc->seq_start_tok) {
                    bool skip_kern_bool = false;
                    if (is_kernel_model() && has_any_const_local &&
                        (par_desc->seq_end_tok - par_desc->seq_start_tok) < 3000u) {
                        uint32_t nchk = (num_const_locals <= 64u) ? num_const_locals : num_locals;
                        for (uint32_t ci = 0; ci < nchk; ci++) {
                            uint32_t li = (num_const_locals <= 64u) ? sc->const_local_list[ci] : ci;
                            if (li < num_locals && sc->locals[li].known_kind == 1 &&
                                env->types[sc->locals[li].type_id].kind == TY_BOOL) {
                                skip_kern_bool = true;
                                break;
                            }
                        }
                    }
                    if (!skip_kern_bool && !block_dead && !has_any_cleanup && num_locals < FC_MAX_LOCALS && switch_depth == 0) {
                        invalidate_mutated_locals(par_desc->seq_start_tok, par_desc->seq_end_tok);
                        snapshot_par_state(*par_desc);
                        par_desc->hole_ir_pos = a.pos;
                        par_desc->sw_j_disp = UINT32_MAX;
                        bool has_ol = (loop_depth > 0);
                        par_desc->has_outer_loop = has_ol ? 1u : 0u;
                        uint32_t d_brk = a.jmp_rel32();
                        if (has_ol && num_breaks < FC_MAX_BREAKS) sc->break_patches[num_breaks++] = d_brk;
                        uint32_t d_cnt = a.jmp_rel32();
                        if (has_ol && num_conts < FC_MAX_CONTS) sc->cont_patches[num_conts++] = d_cnt;
                        uint32_t d_ret = a.jmp_rel32();
                        if (num_rets < FC_MAX_RETS) sc->ret_patches[num_rets++] = d_ret;
                        par_desc->suffix_skel_pos = a.pos;
                        par_desc->skel_brk_pos = a.pos;
                        par_desc->skel_ok = 1;
                        cur.pos = par_desc->seq_end_tok;
                        stmt_terminated = false;
                        block_dead = false;
                        continue;
                    }
                }
#endif
                uint32_t before = cur.pos;
                if (block_dead) {
                    uint8_t dk = cur.kind();
                    if ((dk == TK_IDENT && cur.kind(1) == TK_COLON) || dk == TK_CASE || dk == TK_DEFAULT) {
                        block_dead = false;
                    } else if (is_local_or_global_type_start() && label_follows_in_block()) {
                        gen_local_decl(depth + 1);       // (its scope goes on behind the label; what it computes is never run)
                        stmt_terminated = false;
                        if (cur.pos == before) cur.pos++;
                        continue;
                    } else {
                        // Check if this skipped statement (including do/while/for/if/switch/block!) contains ANY internal C label!
                        // Critical for `goto inside; do { ... inside: ... } while (...);` (Linux fs/namei.c `hashlen_string`)!
                        uint32_t save_p = cur.pos;
                        skip_dead_stmt(0);
                        uint32_t probe_end = cur.pos;
                        cur.pos = save_p;
                        bool has_inner_lbl = range_has_label(save_p, probe_end);
                        if (!has_inner_lbl && switch_depth > 0) {
                            for (uint32_t p = save_p; p < probe_end; p++) {
                                if (cur.kinds[p] == TK_CASE || cur.kinds[p] == TK_DEFAULT) { has_inner_lbl = true; break; }
                            }
                        }
                        if (!has_inner_lbl) {
                            cur.pos = probe_end;
                            if (cur.pos == before) cur.pos++;
                            continue;
                        }
                        block_dead = false;
                    }
                }
                if (is_local_or_global_type_start()) {
                    gen_local_decl(depth + 1);
                    stmt_terminated = false;
                } else {
                    gen_stmt(depth + 1);
                    if (stmt_terminated) block_dead = true;
                }
                if (cur.pos == before) cur.pos++; // progress guarantee
            }
            pop_scope(!block_dead);
            cur.match(TK_RBRACE);
            stmt_terminated = block_dead;
            return;
        }

        // Labels (`ident:`), `case expr [ ... expr2 ]:`, and `default:`
        // Handled iteratively so 200 stacked `case` labels in FFmpeg/Linux use ZERO recursion stack!
        if ((k == TK_IDENT && cur.kind(1) == TK_COLON) || k == TK_CASE || k == TK_DEFAULT) {
            invalidate_mutated_locals(cur.pos, cur.end);
            while (cur.pos < cur.end) {
                uint8_t lk = cur.kind();
                if (lk == TK_IDENT && cur.kind(1) == TK_COLON) {
                    uint64_t lh = cur.tok_val();
                    uint32_t lo_raw = cur.tok_off(), ll = cur.tok_len();
                    uint32_t lo = tag_cur_off(lo_raw);
                    const uint32_t lbl_id = label_id(lh, ll);
                    bool dup_lbl = false;
                    for (uint32_t li = 0; li < num_labels; li++) {
                        if (sc->labels[li].inline_id == lbl_id && sc->labels[li].hash == lh && sc->labels[li].len == ll &&
                            dev_streq(tu_str_ptr(*env, cur.src, sc->labels[li].off), sc->labels[li].len, cur.src + lo_raw, ll)) {
                            dup_lbl = true; break;
                        }
                    }
                    if (num_labels < FC_MAX_LABELS) {
                        sc->labels[num_labels++] = {lh, lo, ll, a.pos, lbl_id};
                        label_note(sc->labels[num_labels - 1u]);
                    } else table_full();
                    if (!dup_lbl) a.clabel(lo, ll, lbl_id);
                    // A label may be a backward goto target: invalidate ONLY locals mutated after this label!
                    invalidate_mutated_locals(cur.pos, cur.end);
                    cur.pos += 2;
                    continue;
                }
                if (lk == TK_CASE) {
                    cur.pos++;
                    int64_t val = const_expr_here(cur);
                    int64_t val_hi = val;
                    if (cur.match(TK_ELLIPSIS)) {
                        // GNU C case range: `case lo ... hi:` (used in Linux kernel & FFmpeg!)
                        val_hi = const_expr_here(cur);
                    }
                    cur.match(TK_COLON);
                    if (switch_depth > 0) {
                        const uint32_t etid = sc->switches[switch_depth - 1].expr_tid, pgo_w = env->prof.mode ? pgo_case() : 0u;
                        // Both ends in the type of the switch; empty when they come out the wrong way round (`-1 ... 1`, unsigned)
                        const int64_t clo = sw_case_conv(etid, val), chi = sw_case_conv(etid, val_hi);
                        if (env->types[etid].is_unsigned ? (uint64_t)clo > (uint64_t)chi : clo > chi) continue;
                        const uint64_t span = (uint64_t)chi - (uint64_t)clo;
                        if (span < 256ull || (in_part() && span < 4096ull)) for (uint64_t c = 0; c <= span; c++) sw_note_case({clo + (int64_t)c, a.pos, 0ull, pgo_w});
                        else if (in_part()) table_full();
                        else sw_note_case({clo, a.pos, span, pgo_w});
                        if (env->prof.mode & 1u) pgo_count(pgo_site(PROF_K_BR, cur.pos, PROF_T_CASE));
                    }
                    continue;
                }
                if (lk == TK_DEFAULT) {
                    cur.pos++;
                    cur.match(TK_COLON);
                    if (switch_depth > 0) {
                        sc->switches[switch_depth - 1].default_pos = (int32_t)a.pos;
                        if (env->prof.mode) sc->switches[switch_depth - 1].default_w = pgo_case();
                        if (env->prof.mode & 1u) pgo_count(pgo_site(PROF_K_BR, cur.pos, PROF_T_CASE));
                    }
                    continue;
                }
                break;
            }
            if (cur.pos < cur.end && cur.kind() != TK_RBRACE && cur.kind() != TK_EOF) {
                if (is_local_or_global_type_start()) gen_local_decl(depth + 1);
                else gen_stmt(depth + 1);
            }
            return;
        }

        // `if (cond) stmt [else if (cond) stmt]* [else stmt]`
        // Includes compile-time constant dead-branch elimination (prevents undefined __compiletime_assert_* refs!)
        if (k == TK_IF) {
#ifdef GPUCC_ARCH_D_ONLY
            if (par_desc && par_desc->mode == PAR_IFCHAIN && !par_desc->skel_ok &&
                !inline_depth && cur.pos == par_desc->seq_start_tok) {
                if (!has_any_cleanup && num_locals < FC_MAX_LOCALS && switch_depth == 0) {
                    invalidate_mutated_locals(par_desc->seq_start_tok, par_desc->seq_end_tok);
                    snapshot_par_state(*par_desc);
                    par_desc->hole_ir_pos = a.pos;
                    par_desc->sw_j_disp = UINT32_MAX;
                    bool has_ol = (loop_depth > 0);
                    par_desc->has_outer_loop = has_ol ? 1u : 0u;
                    uint32_t d_brk = a.jmp_rel32();
                    if (has_ol && num_breaks < FC_MAX_BREAKS) sc->break_patches[num_breaks++] = d_brk;
                    uint32_t d_cnt = a.jmp_rel32();
                    if (has_ol && num_conts < FC_MAX_CONTS) sc->cont_patches[num_conts++] = d_cnt;
                    uint32_t d_ret = a.jmp_rel32();
                    if (num_rets < FC_MAX_RETS) sc->ret_patches[num_rets++] = d_ret;
                    par_desc->suffix_skel_pos = a.pos;
                    par_desc->skel_brk_pos = a.pos;
                    par_desc->skel_ok = 1;
                    cur.pos = par_desc->seq_end_tok;
                    stmt_terminated = false;
                    return;
                }
            }
            bool is_par_if = par_in_chunk && par_ifchain_top;
            if (is_par_if) par_ifchain_top = false;
#endif
            uint32_t jmp_base = sc->if_jmp_sp;
            int n_end_jmps = 0;
            bool chain_prior = false;   // an earlier `if` of this else-if chain was emitted: its branch reaches the end of the chain
            uint32_t cg_cold_jmp = UINT32_MAX;   // cgfix: the jump over an unlikely else arm (see cg_if_expect)
            while (cur.pos < cur.end) {
                cur.pos++; // consume 'if'
                if (cur.kind() == TK_LPAREN) {
                    uint32_t cond_s = cur.pos + 1;
                    uint32_t save_lp = cur.pos;
                    uint32_t m_rp = cur.ts->d_match ? __ldg(cur.ts->d_match + save_lp) : UINT32_MAX;
                    if (m_rp != UINT32_MAX && m_rp < cur.end) cur.pos = m_rp + 1u;
                    else cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                    uint32_t cond_e = (cur.pos > cond_s) ? (cur.pos - 1) : cond_s;
                    int64_t cval = 0;
                    bool cond_has_se = false;
                    if (if_cond_maybe_const(cond_s, cond_e) && is_range_const_bool(cond_s, cond_e, cval, 0, &cond_has_se)) {
                        // Do NOT dead-branch-skip if the skipped branch contains a C label (`goto _label;` in Linux `scoped_guard`)!
                        bool dead_has_label = false;
                        {
                            uint32_t save_after = cur.pos;
                            if (cval == 0) {
                                uint32_t ds = cur.pos;
                                skip_dead_stmt(0);
                                dead_has_label = range_is_entered(ds, cur.pos);
                            } else {
                                skip_dead_stmt(0);
                                if (cur.match(TK_ELSE)) {
                                    uint32_t ds = cur.pos;
                                    skip_dead_stmt(0);
                                    dead_has_label = range_is_entered(ds, cur.pos);
                                }
                            }
                            cur.pos = save_after;
                        }
                        if (!dead_has_label) {
                            if (cond_has_se) {
                                uint32_t after_cond = cur.pos;
                                cur.pos = save_lp;
                                cur.match(TK_LPAREN);
                                gen_expr(depth + 1);
                                cur.match(TK_RPAREN);
                                cur.pos = after_cond;
                            }
                            if (cval != 0) {
                                gen_stmt(depth + 1);
                                if (cur.match(TK_ELSE)) skip_dead_stmt(0);
#ifdef GPUCC_ARCH_D_ONLY
                                if (is_par_if && par_ifchain_has_more) {
                                    uint32_t j_end = a.jmp_rel32();
                                    if (par_chunk_res->num_exits < 128u) par_chunk_res->exit_patches[par_chunk_res->num_exits++] = j_end;
                                    else par_chunk_abort = true;
                                }
#endif
                            } else {
                                skip_dead_stmt(0);
                                if (cur.match(TK_ELSE)) {
                                    if (cur.kind() == TK_IF) continue;
                                    gen_stmt(depth + 1);
                                } else {
                                    stmt_terminated = false;
                                }
                            }
                            // `if (a) x; else if (1) return;`: the code after the chain is reachable through `x`
                            if (chain_prior) stmt_terminated = false;
                            break;
                        }
                    }
                    cur.pos = save_lp;
                }
                const uint32_t pgo_if = pgo_reach(PROF_K_IF, cur.pos ? cur.pos - 1u : 0u);   // -fprofile
                const bool pgo_biased = pgo_if_biased(cur.pos ? cur.pos - 1u : 0u);          // -fprofile-use
                // cgfix: likely() / unlikely(). The branch stays a branch (no conditional move), and the
                // unlikely arm is marked for the lowering to place behind the function (not in a chunk of a
                // function compiled in parallel, whose IR is renumbered, and not for the kernel for now).
                const uint32_t cg_hint = cg_if_expect();
                bool cg_mark = (cg_hint != 0u) && !chain_prior && cf_cold_layout(env->compile_flags);
#ifdef GPUCC_ARCH_D_ONLY
                if (par_in_chunk) cg_mark = false;
#endif
                const uint32_t fx_cold_arm = (cg_hint == 2u) ? 1u : (cg_hint == 1u) ? 2u : 0u;   // F: 1 = the first arm is the unlikely one, 2 = the else arm
                cur.match(TK_LPAREN);
                uint32_t j_else = 0u;
                bool fast_if = false;
                {
                    uint8_t ik0 = cur.kind();
                    // Fast-path: `if (local)` / `if (!local)` / `if (local == 0)` / `if (local != 0)` for scalar int/ptr stack locals!
                    uint32_t loc_p = UINT32_MAX, end_p = UINT32_MAX;
                    bool neg_cond = false;
                    if (ik0 == TK_IDENT) {
                        uint8_t ik1 = cur.kind(1);
                        if (ik1 == TK_RPAREN) {
                            loc_p = cur.pos; end_p = cur.pos + 2u; neg_cond = false;
                        } else if ((ik1 == TK_EQ || ik1 == TK_NE) && cur.kind(2) == TK_INT &&
                                   cur.tok_val(2) == 0ULL && cur.kind(3) == TK_RPAREN) {
                            loc_p = cur.pos; end_p = cur.pos + 4u; neg_cond = (ik1 == TK_EQ);
                        }
                    } else if (ik0 == TK_BANG && cur.kind(1) == TK_IDENT && cur.kind(2) == TK_RPAREN) {
                        loc_p = cur.pos + 1u; end_p = cur.pos + 3u; neg_cond = true;
                    }
                    if (loc_p != UINT32_MAX) {
                        int32_t li = find_local(__ldg(cur.vals + loc_p), nullptr, __ldg(cur.lens + loc_p));
                        if (li >= 0 && sc->locals[li].kind == 0 && sc->locals[li].known_kind != 3 && sc->locals[li].known_kind != 4) {
                            uint32_t ltid = sc->locals[li].type_id;
                            uint8_t ltk = env->types[ltid].kind;
                            if ((ltk >= TY_BOOL && ltk <= TY_U64) || ltk == TY_PTR || ltk == TY_ENUM) {
                                emit_load(ltid, RBP, sc->locals[li].rbp_off);
                                const uint32_t pgo_c = (env->prof.mode & 1u) ? pgo_site(PROF_K_BR, end_p, PROF_T_IF, neg_cond ? 1u : 0u) : UINT32_MAX;
                                pgo_count(pgo_c);
                                a.test_rr64(RAX, RAX);
                                j_else = a.jcc_rel32(neg_cond ? CC_NE : CC_E);
                                cur.pos = end_p;
                                if (env->prof.mode) pgo_jump(j_else, end_p, !neg_cond, PROF_T_IF, pgo_c);      // (the value tested: true is not 0)
                                fast_if = true;
                            }
                        }
                    }
                }
                if (!fast_if) {
                    ExprVal cv = gen_expr(depth + 1);
                    cur.match(TK_RPAREN);
                    j_else = emit_branch_cond(ty_decay(*env, cv.type_id), true, PROF_T_IF);
                }
                branch_depth++;
                if (pgo_biased) a.mark_biased(j_else);
                if (cg_hint) a.mark_biased(j_else);   // cgfix
                pgo_count(pgo_if);
                const uint32_t fx_arm_s = a.pos;
                gen_stmt(depth + 1);
                const bool ret_arm = stmt_terminated && ret_end == a.pos;
                fx_arm_done(fx_arm_s, fx_cold_arm == 1u, j_else);
                if (cur.match(TK_ELSE)) {
                    uint32_t j_end = a.jmp_rel32();
                    if (cg_mark && cg_hint == 1u && cur.kind() != TK_IF) cg_cold_jmp = j_end;   // cgfix: the else arm is the unlikely one
#ifdef GPUCC_ARCH_D_ONLY
                    if (is_par_if && par_ifchain_has_more) {
                        if (par_chunk_res->num_exits < 128u) par_chunk_res->exit_patches[par_chunk_res->num_exits++] = j_end;
                        else par_chunk_abort = true;
                    } else
#endif
                    if (sc->if_jmp_sp < 512) {
                        sc->if_end_jmps[sc->if_jmp_sp++] = j_end;
                        n_end_jmps++;
                    } else table_full();
                    a.patch_branch(j_else, a.pos);
                    if (cg_mark && cg_hint == 2u) a.mark_cold(j_else);   // cgfix: the first arm (with its jump to the end) is the unlikely one
                    if (cur.kind() == TK_IF && (sc->if_jmp_sp < 511
#ifdef GPUCC_ARCH_D_ONLY
                        || (is_par_if && par_ifchain_has_more)
#endif
                    )) {
                        branch_depth--;
                        chain_prior = true;
                        continue; // iterate instead of recursing!
                    }
                    const uint32_t fx_else_s = a.pos;
                    gen_stmt(depth + 1);
                    fx_arm_done(fx_else_s, fx_cold_arm == 2u, j_else);
                    branch_depth--;
                    stmt_terminated = false;
                    break;
                } else {
#ifdef GPUCC_ARCH_D_ONLY
                    if (is_par_if && par_ifchain_has_more) {
                        uint32_t j_end = a.jmp_rel32();
                        if (par_chunk_res->num_exits < 128u) par_chunk_res->exit_patches[par_chunk_res->num_exits++] = j_end;
                        else par_chunk_abort = true;
                    }
#endif
                    branch_depth--;
                    a.patch_branch(j_else, a.pos);
                    if (cg_mark && cg_hint == 2u) a.mark_cold(j_else);   // cgfix: `if (unlikely(c)) arm;`
                    else if (ret_arm && ret_leaves_loop(j_else)) a.mark_cold(j_else);
                    stmt_terminated = false;
                    break;
                }
            }
            for (int i = 0; i < n_end_jmps; i++) a.patch_branch(sc->if_end_jmps[jmp_base + (uint32_t)i], a.pos);
            if (cg_cold_jmp != UINT32_MAX) a.mark_cold(cg_cold_jmp);   // cgfix: `if (likely(c)) arm; else unlikely_arm;` (its jump is patched now)
            sc->if_jmp_sp = jmp_base;
            return;
        }

        // `while (cond) stmt`
        if (k == TK_WHILE) {
            invalidate_mutated_locals(cur.pos, cur.end);
            const uint32_t pgo_lp = pgo_reach(PROF_K_LOOP, cur.pos);   // -fprofile
            const uint8_t pgo_al = pgo_loop_align(cur.pos);            // -fprofile-use
            cur.pos++; cur.match(TK_LPAREN);
            fx_loop_in();
            const uint32_t vl_pre = loop_mark();
            uint32_t loop_top = loop_mark();
            // cgfix: `while (n--)` reads the flags of the decrement; the loop proper then starts behind this guard
            int32_t cg_li = -1; uint32_t cg_form = 0u;
            uint32_t j_exit = cg_cond_postdec(true, &cg_li, &cg_form);
            const bool cg_rot = (j_exit != UINT32_MAX);
            if (cg_rot) loop_top = loop_mark();
            else {
            ExprVal cv = gen_expr(depth + 1);
            cur.match(TK_RPAREN);
            j_exit = emit_branch_cond(ty_decay(*env, cv.type_id), true, PROF_T_LOOP);
            }

            uint32_t b_start = num_breaks, c_start = num_conts;
            if (loop_depth < FC_MAX_LOOPS) sc->loops[loop_depth++] = {b_start, c_start, false, num_locals, vl_pre, loop_top, 0u}; else table_full();
            branch_depth++;
            pgo_count(pgo_lp);
            gen_stmt(depth + 1);
            branch_depth--;
            if (loop_depth > 0) loop_depth--;

            const uint32_t cg_cont = cg_rot ? a.pos : loop_top;   // cgfix: `continue` goes to the test at the bottom
            uint32_t j_back = cg_rot ? cg_postdec_jcc(cg_li, cg_form, false) : a.jmp_rel32();
            a.patch_branch(j_back, loop_top);
            if (pgo_al) a.mark_align(j_back, pgo_al);
            fx_loop_out();
            uint32_t exit_pos = a.pos;
            if (loop_depth < FC_MAX_LOOPS) vla_loop_out(sc->loops[loop_depth]);
            a.patch_branch(j_exit, exit_pos);
            for (uint32_t i = c_start; i < num_conts; i++) a.patch_branch(sc->cont_patches[i], cg_cont);
            for (uint32_t i = b_start; i < num_breaks; i++) a.patch_branch(sc->break_patches[i], exit_pos);
            num_conts = c_start; num_breaks = b_start;
            stmt_terminated = false;
            return;
        }

        // `do stmt while (cond);`
        if (k == TK_DO) {
            invalidate_mutated_locals(cur.pos, cur.end);
            const uint32_t pgo_lp = pgo_reach(PROF_K_LOOP, cur.pos);   // -fprofile
            const uint8_t pgo_al = pgo_loop_align(cur.pos);            // -fprofile-use
            cur.pos++;
            fx_loop_in();
            const uint32_t vl_pre = loop_mark();
            uint32_t loop_top = loop_mark();
            uint32_t b_start = num_breaks, c_start = num_conts;
            if (loop_depth < FC_MAX_LOOPS) sc->loops[loop_depth++] = {b_start, c_start, false, num_locals, vl_pre, loop_top, 0u}; else table_full();
            branch_depth++;
            pgo_count(pgo_lp);
            gen_stmt(depth + 1);
            branch_depth--;
            if (loop_depth > 0) loop_depth--;

            uint32_t cont_pos = a.pos;
            for (uint32_t i = c_start; i < num_conts; i++) a.patch_branch(sc->cont_patches[i], cont_pos);
            num_conts = c_start;

            cur.match(TK_WHILE); cur.match(TK_LPAREN);
            uint32_t j_back = cg_cond_postdec(false);   // cgfix: `do .. while (n--)`
            if (j_back != UINT32_MAX) cur.match(TK_SEMI);
            else {
            ExprVal cv = gen_expr(depth + 1);
            cur.match(TK_RPAREN); cur.match(TK_SEMI);
            j_back = emit_branch_cond(ty_decay(*env, cv.type_id), false, PROF_T_LOOP);
            }
            a.patch_branch(j_back, loop_top);
            if (pgo_al && j_back != UINT32_MAX) a.mark_align(j_back, pgo_al);
            fx_loop_out();

            uint32_t exit_pos = a.pos;
            if (loop_depth < FC_MAX_LOOPS) vla_loop_out(sc->loops[loop_depth]);
            for (uint32_t i = b_start; i < num_breaks; i++) a.patch_branch(sc->break_patches[i], exit_pos);
            num_breaks = b_start;
            stmt_terminated = false;
            return;
        }

        // `for (init; cond; inc) stmt` (including C99 `for (int i = 0; ...)`)
        if (k == TK_FOR) {
            if (try_unroll_for(depth)) return;
            invalidate_mutated_locals(cur.pos, cur.end);
            const uint32_t pgo_for_tok = cur.pos;
            cur.pos++; cur.match(TK_LPAREN);
            push_scope();
            if (cur.kind() != TK_SEMI) {
                if (is_local_or_global_type_start()) gen_local_decl(depth + 1);
                else { gen_expr(depth + 1); cur.match(TK_SEMI); }
            } else cur.pos++;
            invalidate_mutated_locals(cur.pos, cur.end);

            const uint32_t pgo_lp = pgo_reach(PROF_K_LOOP, pgo_for_tok);   // -fprofile
            const uint8_t pgo_al = pgo_loop_align(pgo_for_tok);            // -fprofile-use
            fx_loop_in();
            const uint32_t vl_pre = loop_mark();
            uint32_t cond_pos = loop_mark();
            uint32_t j_exit = UINT32_MAX;
            if (cur.kind() != TK_SEMI) {
                ExprVal cv = gen_expr(depth + 1);
                j_exit = emit_branch_cond(ty_decay(*env, cv.type_id), true, PROF_T_LOOP);
            }
            cur.match(TK_SEMI);

            // Jump over inc to body, emit inc after body!
            uint32_t inc_tok_start = cur.pos;
            // Skip inc tokens cleanly until matching ')'
            int pd = 0;
            while (cur.pos < cur.end) {
                uint8_t tk = cur.kind();
                if (tk == TK_LPAREN) pd++;
                else if (tk == TK_RPAREN) { if (pd == 0) break; pd--; }
                cur.pos++;
            }
            uint32_t inc_tok_end = cur.pos;
            cur.match(TK_RPAREN);

            uint32_t b_start = num_breaks, c_start = num_conts;
            if (loop_depth < FC_MAX_LOOPS) sc->loops[loop_depth++] = {b_start, c_start, false, num_locals, vl_pre, cond_pos, 0u}; else table_full();
            branch_depth++;
            pgo_count(pgo_lp);
            gen_stmt(depth + 1);
            if (loop_depth > 0) loop_depth--;

            uint32_t cont_pos = a.pos;
            for (uint32_t i = c_start; i < num_conts; i++) a.patch_branch(sc->cont_patches[i], cont_pos);
            num_conts = c_start;

            if (inc_tok_start < inc_tok_end) {
                TokCursor saved = cur;
                cur.pos = inc_tok_start;
                cur.end = inc_tok_end;
                gen_expr(depth + 1);
                cur = saved;
            }
            branch_depth--;
            uint32_t j_back = a.jmp_rel32();
            a.patch_branch(j_back, cond_pos);
            if (pgo_al) a.mark_align(j_back, pgo_al);
            fx_loop_out();

            uint32_t exit_pos = a.pos;
            if (loop_depth < FC_MAX_LOOPS) vla_loop_out(sc->loops[loop_depth]);
            if (j_exit != UINT32_MAX) a.patch_branch(j_exit, exit_pos);
            for (uint32_t i = b_start; i < num_breaks; i++) a.patch_branch(sc->break_patches[i], exit_pos);
            num_breaks = b_start;
            stmt_terminated = false;
            pop_scope(true);
            return;
        }

        // `switch (expr) stmt` (outlined!)
        if (k == TK_SWITCH) {
            gen_stmt_switch(depth);
            return;
        }

        if (k == TK_BREAK) {
            cur.pos++; cur.match(TK_SEMI);
            if (loop_depth > 0 && has_cleanup_in(sc->loops[loop_depth - 1].local_base)) {
                emit_cleanups_down_to(sc->loops[loop_depth - 1].local_base);
            }
            note_break(a.jmp_rel32());
            stmt_terminated = true;
            return;
        }
        if (k == TK_CONTINUE) {
            cur.pos++; cur.match(TK_SEMI);
            for (int32_t li = (int32_t)loop_depth - 1; li >= 0; li--) {
                if (!sc->loops[li].is_switch) {
                    if (has_cleanup_in(sc->loops[li].local_base)) emit_cleanups_down_to(sc->loops[li].local_base);
                    break;
                }
            }
            {
                uint32_t from = 0u;   // the jumps of the loop around us (not of a switch in between)
                for (int32_t li = (int32_t)loop_depth - 1; li >= 0; li--) if (!sc->loops[li].is_switch) { from = sc->loops[li].cont_start; break; }
                note_jump(sc->cont_patches, num_conts, FC_MAX_CONTS, from, a.jmp_rel32());
            }
            stmt_terminated = true;
            return;
        }
        if (k == TK_GOTO) {
            cur.pos++;
            if (cur.kind() == TK_STAR) {
                cur.pos++;
                gen_computed_goto(depth);
                cur.match(TK_SEMI);
                stmt_terminated = true;
                return;
            }
            if (cur.kind() == TK_IDENT) {
                {
                    // a backward goto that keeps a later-declared local alive: IR_FRAME_KILL is off for this function
                    const uint64_t gh = cur.tok_val(); const uint32_t gl = cur.tok_len();
                    bool found = false, unsafe = false; uint32_t back = 0u;
                    for (uint32_t li = 0; li < num_labels; li++) {
                        const LabelRec& lr = sc->labels[li];
                        if (lr.inline_id == label_id(gh, gl) && lr.hash == gh && lr.len == gl) { found = true; back = li; if (label_back_unsafe(lr)) unsafe = true; }
                    }
                    // (a label the skeleton pass cannot see may lie in the part compiled elsewhere, behind us)
                    if ((!found && par_hole_emitted) || num_labels >= FC_MAX_LABELS) unsafe = true;
                    if (unsafe) a.frame_kill(0, 1);
                    if (found) vla_goto_back(sc->labels[back]);
                }
                if (has_cleanup_in(fn_local_base)) emit_cleanups_down_to(cleanups_to_label(cur.tok_val(), cur.tok_len()));
                emit_goto(cur.pos, label_id(cur.tok_val(), cur.tok_len()));
                cur.pos++;
            }
            cur.match(TK_SEMI);
            stmt_terminated = true;
            return;
        }
        if (k == TK_RETURN) {
            cur.pos++;
            bool has_rv = (cur.kind() != TK_SEMI);
            if (has_rv) {
                bool fast_ret = false;
                if (!ty_is_agg(env->types[ret_tid])) {
                    uint32_t r_next = 0, r_tid = 0; int64_t r_iv = 0; int32_t r_slot = 0;
                    if (try_peek_imm_leaf(r_next, r_iv, r_tid) &&
                        r_next < cur.end && __ldg(cur.kinds + r_next) == TK_SEMI) {
                        a.mov_ri64(RAX, (uint64_t)r_iv);
                        emit_cast(r_tid, ret_tid);
                        cur.pos = r_next;
                        fast_ret = true;
                    } else if (try_peek_local_scalar_leaf(r_next, r_slot, r_tid) &&
                               r_next < cur.end && __ldg(cur.kinds + r_next) == TK_SEMI) {
                        emit_load(r_tid, RBP, r_slot);
                        emit_cast(r_tid, ret_tid);
                        cur.pos = r_next;
                        fast_ret = true;
                    }
                }
                if (!fast_ret) {
                    ExprVal rv = gen_expr(depth + 1);
                    uint32_t rvt = ty_decay(*env, rv.type_id);
                    if (ty_is_wide(env->types[ret_tid])) { emit_cast(rvt, ret_tid); rvt = ret_tid; }
                    if (ty_is_agg(env->types[ret_tid]) && env->types[ret_tid].size > 0) {
                        if (!ty_is_agg(env->types[rvt])) {
                            // Already scalar value in RAX (e.g. cast/bit-pattern return of <=8B struct) — do NOT deref!
                        } else if (sret_rbp_off == 0 && ty_in_st0(*env, ret_tid)) {
                            if (has_cleanup_in(fn_local_base)) f80_result(X87_LOAD);   // (the clean-ups may change the object, and use st(0): given behind them)
                            else f80_load();
                        } else if (sret_rbp_off != 0) {
                            // Copy struct at [RAX] to hidden sret ptr at [rbp + sret_rbp_off] and return sret ptr in RAX!
                            if (ret_tid == TID_F80) { f80_load(); a.mov_rm64(RDX, RBP, sret_rbp_off); a.x87(X87_STORE); }
                            else {
                            a.mov_rm64(RDI, RBP, sret_rbp_off);
                            const uint32_t rsz = env->types[ret_tid].size;
                            if ((env->compile_flags & CF_INLINE_SMALL) && rsz <= 64u) {
                                // Small fixed-size copy from [RAX] to [RDI]: plain moves through RCX (a short
                                // `rep movsb` costs a microcode start-up on every call).
                                uint32_t o = 0u;
                                while (rsz - o >= 8u) { a.mov_rm64(RCX, RAX, (int32_t)o); a.mov_mr64(RDI, (int32_t)o, RCX); o += 8u; }
                                if (rsz - o >= 4u)    { a.mov_rm32(RCX, RAX, (int32_t)o); a.mov_mr32(RDI, (int32_t)o, RCX); o += 4u; }
                                if (rsz - o >= 2u)    { a.movzx_rm16(RCX, RAX, (int32_t)o); a.mov_mr16(RDI, (int32_t)o, RCX); o += 2u; }
                                if (rsz - o >= 1u)    { a.movzx_rm8(RCX, RAX, (int32_t)o); a.mov_mr8(RDI, (int32_t)o, RCX); o += 1u; }
                            } else {
                                a.mov_rr64(RSI, RAX);
                                a.mov_ri64(RCX, rsz);
                                a.rep_movsb();
                            }
                            }
                            a.mov_rm64(RAX, RBP, sret_rbp_off);
                        } else {
                            SysvClass rc = classify_sysv_agg(*env, ret_tid);
                            if (ty_is_vec(env->types[ret_tid])) { mm_load(XMM0, env->types[ret_tid].size); rc.n_eightbytes = 0; rc.lo = SYSV_NO_CLASS; }
                            else a.mov_rr64(R10, RAX);
                            int gp_r = 0, fp_r = 0;
                            if (rc.lo == SYSV_INT) { a.mov_rm64(gp_r == 0 ? RAX : RDX, R10, 0); gp_r++; }
                            else if (rc.lo == SYSV_SSE) { abi_ld((uint8_t)fp_r++, R10, 0, rc.hi, rc.n_eightbytes); }
                            if (rc.n_eightbytes == 2) {
                                if (rc.hi == SYSV_INT) { a.mov_rm64(gp_r == 0 ? RAX : RDX, R10, 8); gp_r++; }
                                else if (rc.hi == SYSV_SSE) { a.movsd_xm((uint8_t)fp_r++, R10, 8); }
                            }
                        }
                    } else {
                        emit_cast(rvt, ret_tid);
                    }
                }
            }
            if (has_rv && env->types[ret_tid].kind == TY_F16) { f16_to_half(); if (inline_depth) f16_from_half(); else a.movd_xr(XMM0, RAX); }
            cur.match(TK_SEMI);
            if (has_cleanup_in(fn_local_base)) {
                if (has_rv && env->types[ret_tid].kind != TY_VOID) {
                    bool rf = ty_is_float(env->types[ret_tid]);
                    int32_t s1 = alloc_stack(8, 8);
                    int32_t s2 = alloc_stack(8, 8);
                    if (rf) { a.movsd_mx(RBP, s1, XMM0); a.movsd_mx(RBP, s2, XMM1); }
                    else { a.mov_mr64(RBP, s1, RAX); a.mov_mr64(RBP, s2, RDX); }
                    emit_cleanups_down_to(fn_local_base);
                    if (rf) { a.movsd_xm(XMM0, RBP, s1); a.movsd_xm(XMM1, RBP, s2); }
                    else { a.mov_rm64(RAX, RBP, s1); a.mov_rm64(RDX, RBP, s2); }
                    if (sret_rbp_off == 0 && ty_in_st0(*env, ret_tid)) a.x87(X87_LOAD);
                } else {
                    emit_cleanups_down_to(fn_local_base);
                }
            }
            note_jump(sc->ret_patches, num_rets, FC_MAX_RETS, 0u, a.jmp_rel32());
            ret_end = a.pos;
            stmt_terminated = true;
            return;
        }

        // Fast-path: `local++;` / `local--;` / `++local;` / `--local;` for 32/64-bit integer stack locals!
        if ((k == TK_IDENT && (cur.kind(1) == TK_INC || cur.kind(1) == TK_DEC) && cur.kind(2) == TK_SEMI) ||
            ((k == TK_INC || k == TK_DEC) && cur.kind(1) == TK_IDENT && cur.kind(2) == TK_SEMI)) {
            uint32_t idp = (k == TK_IDENT) ? cur.pos : (cur.pos + 1u);
            uint8_t  opk = (k == TK_IDENT) ? cur.kind(1) : k;
            int32_t li = find_local(__ldg(cur.vals + idp), nullptr, __ldg(cur.lens + idp));
            if (li >= 0 && sc->locals[li].kind == 0 && sc->locals[li].known_kind != 3 && sc->locals[li].known_kind != 4) {
                uint32_t ltid = sc->locals[li].type_id;
                uint8_t ltk = env->types[ltid].kind;
                if ((ltk == TY_I32 || ltk == TY_U32 || ltk == TY_I64 || ltk == TY_U64) && !ty_is_atomic(env->types[ltid])) {
                    if (sc->locals[li].known_kind == 1) { const_memo_epoch++; sc->locals[li].known_kind = 0; }
                    int32_t slot = sc->locals[li].rbp_off;
                    emit_load(ltid, RBP, slot);
                    if (opk == TK_INC) a.add_ri64(RAX, 1); else a.sub_ri64(RAX, 1);
                    emit_store(ltid, RBP, slot);
                    cur.pos += 3u;
                    stmt_terminated = false;
                    return;
                }
            }
        }

        // Expression statement
        gen_expr(depth + 1);
        cur.match(TK_SEMI);
        stmt_terminated = false;
    }

    // ---- Top-Level Function Compilation Entry ----
    __device__ __noinline__ void compile_function() {
        const TypeRec& ft = env->types[func_type_id];
        chk_ms_abi(func_type_id);
        ret_tid = ft.base;
        tu_need_type(*env, ret_tid, 0u, 0u);
        frame_used = 0; frame_top = 0;
        max_frame_used = 0;
        se_depth = 0;
        par_hole_emitted = false;
        sc->num_vla_loops = 0u; sc->fn_mark = 0u; sc->seen_vla = sc->seen_alloca = false;
        num_locals = num_ltypedefs = scope_depth = num_breaks = num_conts = num_cases = 0;
        switch_depth = loop_depth = num_labels = num_gotos = num_rets = 0;
        fx_depth = 0; fx_noret_at = 0u; p32_safe = 0; a.f_depth(0);   // F
        cc_setup();
        fx_plain_fn = fx_plain = (env->fx & FXE_RECORD) != 0u && fx_vmap_ok;
        a.f_nonvol(fx_plain);
        fx_enter_toks(cur.ts, cur.pos, cur.end);
        sret_rbp_off = rsa_rbp_off = 0;
        va_gp_start = va_fp_start = 0;
        va_overflow_off = 16;
        static_seq = 0;
        asm_seq = 0;
        inline_depth = 0;
        inl5_toks = 0;
        inl5_cap = inl5_fn_budget(env->compile_flags, (cur.end > cur.pos) ? (cur.end - cur.pos) : 0u);
        pgo_fn_setup();
        inl5_chunk = false;
        vis_local_base = vis_ltd_base = 0;
        inline_seq = 0;
        cur_inline_id = 0;
        fn_local_base = 0;
        body_tok = cur.pos; body_end = cur.end;
        branch_depth = 0;
        has_any_const_local = false;
        has_any_cleanup = false;
        num_const_locals = 0;
        const_local_bloom = 0ULL;
        const_local_gen = 1;
        last_inval_gen = 0;
        addr_of_ctx = false; kernel_rip_access = true;
        last_inval_end = 0;
        err_code = 0;
        if (!local_hash_ptr)  local_hash_ptr = sc->local_hash;
        sc->dscr.fn_locals = sc->locals; sc->dscr.fn_local_hash = local_hash_ptr; sc->dscr.fn_num_locals = &num_locals; sc->dscr.fn_vis_base = &vis_local_base; sc->dscr.fn_scope_base = sc->scope_base; sc->dscr.fn_scope_depth = &scope_depth;
        sc->dscr.fn_ltypedefs = sc->ltypedefs; sc->dscr.fn_num_ltypedefs = &num_ltypedefs; sc->dscr.fn_vis_ltd = &vis_ltd_base;
        sc->dscr.fn_pch_ts = pch_ts; sc->dscr.fn_max_locals = FC_MAX_LOCALS;   // local enumerators: see enum_add_local
        fn_tok_start = cur.pos; fn_tok_end = cur.end; amp_ready = false;
        scan_addr_labels(fn_tok_start, fn_tok_end);
        if (!sym_cache_ptr)   { sym_cache_ptr = sc->sym_cache; sym_cache_mask = 63u; }
        if (!field_cache_ptr) { field_cache_ptr = sc->field_cache; field_cache_mask = 63u; }
#ifdef GPUCC_ARCH_D_ONLY
        // Epoch-based O(1) cache invalidation (eliminates 640 strided global stores = 10.7KB per function!)
        const_memo_epoch = ++sc->memo_epoch;
        if (const_memo_epoch == 0u) {
            for (int m = 0; m < 256; m++) sc->const_memo[m].epoch = 0;
            const_memo_epoch = sc->memo_epoch = 1u;
        }
        cache_epoch = ++sc->cache_epoch;
        if (cache_epoch == 0u) {
            for (uint32_t c = 0; c <= field_cache_mask; c++) field_cache_ptr[c].pad = 0;
            for (uint32_t c = 0; c <= sym_cache_mask; c++) sym_cache_ptr[c].epoch = 0;
            cache_epoch = sc->cache_epoch = 1u;
        }
#else
        const_memo_epoch = 1;
        cache_epoch = 1;
        for (int b = 0; b < 256; b++) local_hash_ptr[b] = -1;
        for (int m = 0; m < 256; m++) sc->const_memo[m].epoch = 0;
        for (uint32_t c = 0; c <= field_cache_mask; c++) field_cache_ptr[c].pad = 0;
        for (uint32_t c = 0; c <= sym_cache_mask; c++) sym_cache_ptr[c].epoch = 0;
#endif

        // Prologue: push rbp; mov rbp, rsp; sub rsp, <imm32 patched at end>
        a.push(RBP);
        a.mov_rr64(RBP, RSP);
        a.rex(true, 0, 0, RSP); a.emit8(0x81); a.modrm(3, 5, RSP); // sub rsp, imm32
        uint32_t frame_imm_at = a.pos;
        a.emit32(0);
        realign_at = 0u; realign_al = 0u; va_overflow_off = 0; rsa_rbp_off = 0; fn_ts = cur.ts;
#ifdef GPUCC_ARCH_D_ONLY
        if (is_kernel_model() && par_desc == nullptr && !par_in_chunk && body_has_asm()) { realign_at = a.pos; for (uint32_t i = 0; i < REALIGN_OPS; i++) a.nop(); }   // (see finish_realign)
#endif
        sc->fn_mark = loop_mark();

        // Save Register Save Area (176 bytes) for variadic functions
        a.vec_mark = mm32_unit() ? VX_LEGACY : 0u;
        if (ft.is_variadic) {
            rsa_rbp_off = alloc_stack(176, 16);
            a.mov_mr64(RBP, rsa_rbp_off + 0,  RDI);
            a.mov_mr64(RBP, rsa_rbp_off + 8,  RSI);
            a.mov_mr64(RBP, rsa_rbp_off + 16, RDX);
            a.mov_mr64(RBP, rsa_rbp_off + 24, RCX);
            a.mov_mr64(RBP, rsa_rbp_off + 32, R8);
            a.mov_mr64(RBP, rsa_rbp_off + 40, R9);
            if (cf_sse(env->compile_flags)) {
                for (int x = 0; x < 8; x++) { if (va_vec()) mm_st(RBP, rsa_rbp_off + 48 + x * 16, (uint8_t)x, 16); else a.movsd_mx(RBP, rsa_rbp_off + 48 + x * 16, (uint8_t)x); }
            }
        }

        static const uint8_t GP_REGS[6] = {RDI, RSI, RDX, RCX, R8, R9};
        int gp_idx = 0, fp_idx = 0;
        int32_t caller_stk_off = 16; // first stack arg is at [rbp + 16]

        // Hidden sret pointer in RDI if returning >16B struct
        if (ty_is_agg(env->types[ret_tid]) && env->types[ret_tid].size > 0 && !ty_in_st0(*env, ret_tid) &&
            classify_sysv_agg(*env, ret_tid).n_eightbytes == 0) {
            sret_rbp_off = alloc_stack(8, 8);
            a.mov_mr64(RBP, sret_rbp_off, GP_REGS[gp_idx++]);
        }

        int32_t tl_slot[8]; uint32_t tl_tid[8];
        const bool tl_on = tl_wanted(func_sym_id, ft, cur.ts, cur.pos, cur.end - 1u);
        // Bind named function parameters to local stack slots!
        for (uint32_t i = 0; i < ft.members_count; i++) {
            const FuncParamRec& pr = env->params[ft.members_start + i];
            const TypeRec& pt = env->types[pr.type_id];
            // A parameter of variably modified type (`double a[n][m]`): element sizes would be wrong.
            if (ty_has_vla(*env, pr.type_id)) tu_diag(*env, TUD_VLA);
            int32_t slot = alloc_stack(pt.size ? pt.size : 8, pt.align ? pt.align : 8);
            if (tl_on) { tl_slot[i] = slot; tl_tid[i] = pr.type_id; }

            if (ty_is_agg(pt)) {
                SysvClass pc = classify_sysv_agg(*env, pr.type_id);
                int need_gp = (pc.lo == SYSV_INT ? 1 : 0) + (pc.n_eightbytes == 2 && pc.hi == SYSV_INT ? 1 : 0);
                int need_fp = (pc.lo == SYSV_SSE ? 1 : 0) + (pc.n_eightbytes == 2 && pc.hi == SYSV_SSE ? 1 : 0);
                if (pc.n_eightbytes > 0 && gp_idx + need_gp <= 6 && fp_idx + need_fp <= 8) {
                    if (pc.lo == SYSV_INT) a.mov_mr64(RBP, slot, GP_REGS[gp_idx++]);
                    else if (pc.lo == SYSV_SSE) abi_st(RBP, slot, (uint8_t)fp_idx++, pc.hi, pc.n_eightbytes);
                    if (pc.n_eightbytes == 2) {
                        if (pc.hi == SYSV_INT) a.mov_mr64(RBP, slot + 8, GP_REGS[gp_idx++]);
                        else if (pc.hi == SYSV_SSE) a.movsd_mx(RBP, slot + 8, (uint8_t)fp_idx++);
                    }
                } else {
                    int nq = (int)((pt.size + 7) / 8);
                    caller_stk_off = 16 + stack_arg_at(caller_stk_off - 16, pt);
                    for (int q = 0; q < nq; q++) {
                        a.mov_rm64(R10, RBP, caller_stk_off + q * 8);
                        a.mov_mr64(RBP, slot + q * 8, R10);
                    }
                    caller_stk_off += nq * 8;
                }
            } else if (ty_is_float(pt)) {
                if (pt.kind == TY_F16) {
                    if (fp_idx < 8) a.movd_rx(R10, (uint8_t)fp_idx++); else { a.mov_rm64(R10, RBP, caller_stk_off); caller_stk_off += 8; }
                    a.mov_mr16(RBP, slot, R10);
                } else if (fp_idx < 8) {
                    if (pt.kind == TY_F32) a.movss_mx(RBP, slot, (uint8_t)fp_idx++);
                    else a.movsd_mx(RBP, slot, (uint8_t)fp_idx++);
                } else {
                    a.mov_rm64(R10, RBP, caller_stk_off);
                    a.mov_mr64(RBP, slot, R10);
                    caller_stk_off += 8;
                }
            } else {
                bool is32 = (pt.kind == TY_I32 || pt.kind == TY_U32 || (pt.kind == TY_ENUM && pt.size <= 4u));
                if (gp_idx < 6) {
                    if (is32) a.mov_mr32(RBP, slot, GP_REGS[gp_idx++]);
                    else a.mov_mr64(RBP, slot, GP_REGS[gp_idx++]);
                } else {
                    a.mov_rm64(R10, RBP, caller_stk_off);
                    if (is32) a.mov_mr32(RBP, slot, R10);
                    else a.mov_mr64(RBP, slot, R10);
                    caller_stk_off += 8;
                }
            }

            if (pr.name_len > 0 && !over_local(pr.name_hash, pr.name_off, pr.name_len, pr.type_id, slot)) {
                add_local(pr.name_hash, pr.name_off, pr.name_len, pr.type_id, slot, 0);
            }
        }

        va_gp_start = (uint32_t)(gp_idx * 8);
        va_fp_start = (uint32_t)(48 + fp_idx * 16);
        va_overflow_off = caller_stk_off;

        if (env->prof.mode & 1u) pgo_fn_top();   // -fprofile
        // Parse and compile function body `{ ... }`!
        tl.top = UINT32_MAX;
        if (tl_on) tl_open(func_sym_id, tl_slot, tl_tid, ft.members_count);
        gen_stmt(0);
        if (tl_on) fx_loop_out();
        tl.top = UINT32_MAX;

        // The shared dispatcher of the function's `goto *` statements that have no table of their own.
#ifdef GPUCC_ARCH_D_ONLY
        if (cg_shared_head != UINT32_MAX) {
            const uint32_t skip = a.jmp_rel32();
            for (uint32_t j = cg_shared_head; j != UINT32_MAX && j < a.cap; ) {
                const uint32_t prev = (uint32_t)a.ops[j].imm;
                a.patch_branch(j, a.pos);
                j = prev;
            }
            emit_label_dispatch();
            a.patch_branch(skip, a.pos);
        }
#endif

#ifdef GPUCC_ARCH_D_ONLY
        if (cg_shared_tab != UINT32_MAX) {
            const uint32_t skip = a.jmp_rel32();
            for (uint32_t j = cg_shared_tab; j != UINT32_MAX && j < a.cap; ) {
                const uint32_t prev = (uint32_t)a.ops[j].imm;
                a.patch_branch(j, a.pos);
                j = prev;
            }
            if (cg_table(cgt_shared_nm) == 0u || cgt_tok != cgt_shared_tok) tu_diag(*env, TUD_COMPUTED_GOTO); else emit_table_dispatch();
            a.patch_branch(skip, a.pos);
        }
#endif
        // Patch all goto statements to their target labels (scoped by inline_id so multiple inlined helpers don't collide!)
        for (uint32_t g = 0; g < num_gotos; g++) {
            const GotoPatch& gp = sc->gotos[g];
            bool found = false;
            for (uint32_t l = 0; l < num_labels; l++) {
                const LabelRec& lr = sc->labels[l];
                if (lr.inline_id == gp.inline_id && lr.hash == gp.hash && lr.len == gp.len &&
                    dev_streq(tu_str_ptr(*env, cur.ts->d_src, lr.off), lr.len, tu_str_ptr(*env, cur.ts->d_src, gp.off), gp.len)) {
                    a.patch_branch(gp.jmp_disp_at, lr.code_pos);
                    found = true;
                    break;
                }
            }
            if (!found) {   // (the entries of a computed goto are left to it)
                bool addr = false;
                for (uint32_t k = 0; k < num_alabels; k++) addr |= sc->alabels[k].hash == gp.hash && sc->alabels[k].len == gp.len;
                if (!addr && goto_final()) tu_undeclared(*env, gp.off, gp.len, false);
            }
        }

        // C99 5.1.2.2.3: reaching the closing brace of main returns 0 (return statements jump past this).
        {
            const SymRec& ms = env->syms[func_sym_id];
            if (ms.name_len == 4u && ty_is_int(env->types[ret_tid])) {
                const char* mn = tu_str_ptr(*env, cur.ts->d_src, ms.name_off);
                if (mn[0] == 'm' && mn[1] == 'a' && mn[2] == 'i' && mn[3] == 'n') a.mov_ri32(RAX, 0);
            }
        }

        // Epilogue (all return statements jump here!)
        uint32_t epi_pos = a.pos;
        for (uint32_t r = 0; r < num_rets; r++) a.patch_branch(sc->ret_patches[r], epi_pos);
        finish_realign();
        a.leave();
        a.ret(cf_hosted_opt(env->compile_flags) && ty_is_int(env->types[ret_tid]) && env->types[ret_tid].size <= 4u);
        if (ty_is_agg(env->types[ret_tid]) && classify_sysv_agg(*env, ret_tid).n_eightbytes == 4) a.ymm_live();

        // Patch stack frame allocation (16-byte aligned!)
        if (par_vla_conflict()) err_code = -96;
        vla_patch();
        uint32_t aligned_frame = ((uint32_t)max_frame_used + 15u) & ~15u;
        a.patch32(realign_al ? realign_sub : frame_imm_at, aligned_frame);

#ifdef GPUCC_ARCH_D_ONLY
        // Persist const_memo_epoch back to scratch (may have incremented during function!)
        sc->memo_epoch = const_memo_epoch;
        // Restore local_hash[] to all -1 in O(num_locals) (~2-4 writes instead of 256!)
        for (uint32_t i = 0; i < num_locals; i++) {
            local_hash_ptr[(uint32_t)(sc->locals[i].name_hash & 255u)] = -1;
        }
        if (par_desc && par_desc->skel_ok) {
            uint32_t hpos = par_desc->hole_ir_pos;
            if (a.overflow || err_code != 0 || num_labels > FC_MAX_LABELS || num_gotos > FC_MAX_GOTOS ||
                hpos + 3u > a.cap) {
                par_desc->skel_ok = 0;
            } else {
                uint32_t epi_from_d  = (uint32_t)a.ops[hpos + 2u].imm;
                uint32_t cont_from_d = par_desc->has_outer_loop ? (uint32_t)a.ops[hpos + 1u].imm : UINT32_MAX;
                uint32_t brk_from_d  = (par_desc->mode != PAR_SWITCH && par_desc->has_outer_loop)
                                       ? (uint32_t)a.ops[hpos + 0u].imm : par_desc->skel_brk_pos;
                if (epi_from_d == UINT32_MAX ||
                    (par_desc->has_outer_loop && cont_from_d == UINT32_MAX) ||
                    (par_desc->mode != PAR_SWITCH && par_desc->has_outer_loop && brk_from_d == UINT32_MAX)) {
                    par_desc->skel_ok = 0;
                } else {
                    par_desc->skel_ir_len     = a.pos;
                    par_desc->skel_frame_used = max_frame_used;
                    par_desc->frame_imm_at    = frame_imm_at;
                    par_desc->skel_epi_pos    = epi_from_d;
                    par_desc->skel_cont_pos   = cont_from_d;
                    par_desc->skel_brk_pos    = brk_from_d;
                    par_desc->skel_num_labels = num_labels;
                    for (uint32_t l = 0; l < num_labels; l++) par_desc->skel_labels[l] = sc->labels[l];
                    uint32_t ug = 0;
                    for (uint32_t g = 0; g < num_gotos; g++) {
                        uint32_t jp = sc->gotos[g].jmp_disp_at;
                        if (jp < a.cap && a.ops[jp].imm == UINT32_MAX) {
                            par_desc->skel_gotos[ug++] = sc->gotos[g];
                        }
                    }
                    par_desc->skel_num_gotos = ug;
                }
            }
        }
#endif
    }

#ifdef GPUCC_ARCH_D_ONLY
    __device__ __noinline__ void snapshot_par_state(ParFuncDesc& pd) {
        // The part compiled elsewhere may jump back to any label seen so far (see label_back_unsafe).
        {
            bool unsafe = false;
            for (uint32_t li = 0; li < num_labels; li++) if (label_back_unsafe(sc->labels[li])) unsafe = true;
            if (unsafe) a.frame_kill(0, 1);
            par_hole_emitted = true;
        }
        pd.ret_tid               = ret_tid;
        pd.sret_rbp_off          = sret_rbp_off;
        pd.rsa_rbp_off           = rsa_rbp_off;
        pd.va_gp_start           = va_gp_start;
        pd.va_fp_start           = va_fp_start;
        pd.va_overflow_off       = va_overflow_off;
        pd.snap_num_locals       = num_locals;
        pd.fn_tok_start = fn_tok_start; pd.fn_tok_end = fn_tok_end;
        pd.snap_num_ltypedefs    = num_ltypedefs;
        pd.snap_local_tags       = sc->dscr.func_local_tags;
        pd.snap_scope_depth      = scope_depth;
        pd.snap_num_const_locals = num_const_locals;
        pd.has_const_local       = has_any_const_local ? 1u : 0u;
        pd.snap_branch_depth     = branch_depth;
        pd.snap_fx_depth         = fx_depth;
        pd.snap_fx_plain         = fx_plain_fn ? 1u : 0u;
        for (uint32_t i = 0; i < num_locals; i++) pd.snap_locals[i] = sc->locals[i];
        for (uint32_t b = 0; b < 256u; b++) pd.snap_local_hash[b] = local_hash_ptr[b];
        for (uint32_t i = 0; i < num_ltypedefs; i++) pd.snap_ltypedefs[i] = sc->ltypedefs[i];
        for (uint32_t i = 0; i < scope_depth; i++) {
            pd.snap_scope_base[i]    = sc->scope_base[i];
            pd.snap_ltypedef_base[i] = sc->ltypedef_base[i];
        }
        uint32_t ncl = (num_const_locals < 64u) ? num_const_locals : 64u;
        for (uint32_t i = 0; i < ncl; i++) pd.snap_const_local_list[i] = sc->const_local_list[i];
    }

    __device__ __noinline__ void compile_par_chunk(const ParFuncDesc& pd, ParChunkResult& res) {
        ret_tid               = pd.ret_tid;
        sret_rbp_off          = pd.sret_rbp_off;
        rsa_rbp_off           = pd.rsa_rbp_off;
        va_gp_start           = pd.va_gp_start;
        va_fp_start           = pd.va_fp_start;
        va_overflow_off       = pd.va_overflow_off;
        frame_used            = pd.skel_frame_used;
        max_frame_used        = pd.skel_frame_used;
        num_locals            = pd.snap_num_locals;
        num_ltypedefs         = pd.snap_num_ltypedefs;
        scope_depth           = pd.snap_scope_depth;
        sc->num_vla_loops = 0u; sc->fn_mark = 0u; sc->seen_vla = sc->seen_alloca = false;
        num_breaks = num_conts = num_cases = num_labels = num_gotos = num_rets = 0;
        switch_depth = loop_depth = 0;
        static_seq            = (res.chunk_idx + 1u) * 10000u;
        asm_seq               = (res.chunk_idx + 1u) * 10000u;
        inline_seq            = (res.chunk_idx + 1u) * 10000u;
        inline_depth          = 0;
        inl5_toks             = 0;
        inl5_cap              = inl5_fn_budget(env->compile_flags, (cur.end > cur.pos) ? (cur.end - cur.pos) : 0u);
        pgo_fn_setup();
        inl5_chunk            = true;
        tl.top                = UINT32_MAX;
        vis_local_base = vis_ltd_base = 0;
        cur_inline_id         = 0;
        fn_local_base         = 0;
        body_tok = cur.pos; body_end = cur.end;
        branch_depth          = pd.snap_branch_depth;
        fx_depth = pd.snap_fx_depth; fx_noret_at = 0u; p32_safe = 0; a.f_depth(fx_depth);   // F
        cc_setup();
        fx_plain_fn = fx_plain = (env->fx & FXE_RECORD) != 0u && fx_vmap_ok && pd.snap_fx_plain != 0u;
        a.f_nonvol(fx_plain);
        fx_enter_toks(cur.ts, cur.pos, cur.end);
        stmt_terminated       = false;
        has_any_const_local   = (pd.has_const_local != 0u);
        has_any_cleanup       = false;
        num_const_locals      = pd.snap_num_const_locals;
        const_local_gen       = 1;
        last_inval_gen        = 0;
        addr_of_ctx = false; kernel_rip_access = true;
        last_inval_end        = 0;
        const_memo_epoch      = ++sc->memo_epoch;
        if (const_memo_epoch == 0u) {
            for (int m = 0; m < 256; m++) sc->const_memo[m].epoch = 0;
            const_memo_epoch = sc->memo_epoch = 1u;
        }
        if (!local_hash_ptr)  local_hash_ptr = sc->local_hash;
        sc->dscr.fn_locals = sc->locals; sc->dscr.fn_local_hash = local_hash_ptr; sc->dscr.fn_num_locals = &num_locals; sc->dscr.fn_vis_base = &vis_local_base; sc->dscr.fn_scope_base = sc->scope_base; sc->dscr.fn_scope_depth = &scope_depth;
        sc->dscr.fn_ltypedefs = sc->ltypedefs; sc->dscr.fn_num_ltypedefs = &num_ltypedefs; sc->dscr.fn_vis_ltd = &vis_ltd_base;
        sc->dscr.fn_pch_ts = pch_ts; sc->dscr.fn_max_locals = FC_MAX_LOCALS;   // local enumerators: see enum_add_local
        fn_tok_start = pd.fn_tok_start; fn_tok_end = pd.fn_tok_end; amp_ready = false;
        realign_at = 0u; realign_al = 0u; fn_ts = cur.ts;
        scan_addr_labels(fn_tok_start, fn_tok_end);
        if (!sym_cache_ptr)   { sym_cache_ptr = sc->sym_cache; sym_cache_mask = 63u; }
        if (!field_cache_ptr) { field_cache_ptr = sc->field_cache; field_cache_mask = 63u; }
        cache_epoch           = ++sc->cache_epoch;
        if (cache_epoch == 0u) {
            for (uint32_t c = 0; c <= field_cache_mask; c++) field_cache_ptr[c].pad = 0;
            for (uint32_t c = 0; c <= sym_cache_mask; c++) sym_cache_ptr[c].epoch = 0;
            cache_epoch = sc->cache_epoch = 1u;
        }
        err_code              = 0;
        par_desc              = nullptr;
        par_chunk_res         = &res;
        par_root_scope_depth  = scope_depth;
        par_in_chunk          = true;
        par_hole_emitted      = false;
        se_depth              = 0;
        par_chunk_abort       = false;
        par_ifchain_top       = (pd.mode == PAR_IFCHAIN) && (cur.kind() == TK_IF);
        par_ifchain_has_more  = (pd.mode == PAR_IFCHAIN) && (res.chunk_idx + 1u < pd.num_chunks);

        for (uint32_t i = 0; i < num_locals; i++) sc->locals[i] = pd.snap_locals[i];
        for (uint32_t b = 0; b < 256u; b++) local_hash_ptr[b] = pd.snap_local_hash[b];
        for (uint32_t i = 0; i < num_ltypedefs; i++) sc->ltypedefs[i] = pd.snap_ltypedefs[i];
        for (uint32_t i = 0; i < scope_depth; i++) {
            sc->scope_base[i]       = pd.snap_scope_base[i];
            sc->ltypedef_base[i]    = pd.snap_ltypedef_base[i];
            sc->scope_frame_base[i] = pd.skel_frame_used;
            sc->scope_label_base[i] = 0u;
            sc->scope_mark[i]       = 0;
        }
        const_local_bloom = 0ULL;
        uint32_t ncl = (num_const_locals < 64u) ? num_const_locals : 64u;
        for (uint32_t i = 0; i < ncl; i++) {
            uint16_t li = pd.snap_const_local_list[i];
            sc->const_local_list[i] = li;
            if (li < num_locals) const_local_bloom |= (1ULL << (sc->locals[li].name_hash & 63u));
        }

        res.num_exits   = 0;
        res.default_pos = -1;
        res.abort_flag  = 0;

        if (pd.mode == PAR_SWITCH) {
            switch_depth = 1;
            sc->switches[0] = {UINT32_MAX, 0, 0, -1, 0, pd.sw_expr_tid, pd.sw_expr_slot};
            loop_depth = 1;
            sc->loops[0] = {0, 0, true, num_locals};
        } else if (pd.has_outer_loop) {
            loop_depth = 1;
            sc->loops[0] = {0, 0, false, num_locals};
        }

        bool ended_dead = false;
        if (pd.mode == PAR_IFCHAIN) {
            gen_stmt(1);
            if (cur.pos < cur.end) par_chunk_abort = true;
            ended_dead = stmt_terminated;
        } else {
            bool block_dead = false;
            while (cur.pos < cur.end && cur.kind() != TK_EOF && !par_chunk_abort) {
                uint32_t before = cur.pos;
                if (block_dead) {
                    uint8_t dk = cur.kind();
                    if ((dk == TK_IDENT && cur.kind(1) == TK_COLON) || dk == TK_CASE || dk == TK_DEFAULT) {
                        block_dead = false;
                    } else if (is_local_or_global_type_start()) {      // may be used behind a label, perhaps in another part: not in parts
                        par_chunk_abort = true;
                        break;
                    } else {
                        uint32_t save_p = cur.pos;
                        skip_dead_stmt(0);
                        uint32_t probe_end = cur.pos;
                        cur.pos = save_p;
                        bool has_inner_lbl = range_has_label(save_p, probe_end);
                        if (!has_inner_lbl && switch_depth > 0) {
                            for (uint32_t p = save_p; p < probe_end; p++) {
                                if (cur.kinds[p] == TK_CASE || cur.kinds[p] == TK_DEFAULT) { has_inner_lbl = true; break; }
                            }
                        }
                        if (!has_inner_lbl) {
                            cur.pos = probe_end;
                            if (cur.pos == before) cur.pos++;
                            continue;
                        }
                        block_dead = false;
                    }
                }
                if (is_local_or_global_type_start()) {
                    par_chunk_abort = true;
                    break;
                }
                gen_stmt(1);
                if (stmt_terminated) block_dead = true;
                if (cur.pos == before) cur.pos++;
            }
            ended_dead = block_dead;
        }

        // Resolve intra-chunk gotos immediately!
        for (uint32_t g = 0; g < num_gotos; g++) {
            const GotoPatch& gp = sc->gotos[g];
            for (uint32_t l = 0; l < num_labels; l++) {
                const LabelRec& lr = sc->labels[l];
                if (lr.inline_id == gp.inline_id && lr.hash == gp.hash && lr.len == gp.len &&
                    dev_streq(tu_str_ptr(*env, cur.ts->d_src, lr.off), lr.len, tu_str_ptr(*env, cur.ts->d_src, gp.off), gp.len)) {
                    a.patch_branch(gp.jmp_disp_at, lr.code_pos);
                    break;
                }
            }
        }

        // Count unresolved gotos
        uint32_t ug = 0;
        for (uint32_t g = 0; g < num_gotos; g++) {
            uint32_t jp = sc->gotos[g].jmp_disp_at;
            if (jp < a.cap && a.ops[jp].imm == UINT32_MAX) {
                if (ug < 256u) res.gotos[ug++] = sc->gotos[g];
                else { par_chunk_abort = true; break; }
            }
        }

        uint32_t nc = (pd.mode == PAR_SWITCH) ? num_cases : 0u;
        sc->memo_epoch = const_memo_epoch;
        // Restore local_hash[] to all -1 so subsequent compile_function() calls on this worker see a clean table!
        for (uint32_t b = 0; b < 256u; b++) local_hash_ptr[b] = -1;
        if (par_chunk_abort || has_any_cleanup || a.overflow || err_code != 0 ||
            nc > 256u || num_breaks > 256u || num_conts > 128u || num_rets > 128u || num_labels > 128u) {
            res.abort_flag = 1u;
            res.ir_len     = 0;
            res.err_code   = a.overflow ? -98 : err_code;
            return;
        }

        vla_patch();
        res.ir_len      = a.pos;
        res.frame_used  = max_frame_used;
        res.default_pos = (pd.mode == PAR_SWITCH) ? sc->switches[0].default_pos : -1;
        res.default_w   = (pd.mode == PAR_SWITCH) ? sc->switches[0].default_w : 0u;
        res.num_cases   = nc;
        res.num_breaks  = num_breaks;
        res.num_conts   = num_conts;
        res.num_rets    = num_rets;
        res.num_labels  = num_labels;
        res.num_gotos   = ug;
        res.err_code    = 0;
        res.ended_dead  = ended_dead ? 1u : 0u;
        for (uint32_t i = 0; i < nc; i++) res.cases[i] = sc->cases[i];
        for (uint32_t i = 0; i < num_breaks; i++) res.break_patches[i] = sc->break_patches[i];
        for (uint32_t i = 0; i < num_conts; i++) res.cont_patches[i] = sc->cont_patches[i];
        for (uint32_t i = 0; i < num_rets; i++) res.ret_patches[i] = sc->ret_patches[i];
        for (uint32_t i = 0; i < num_labels; i++) res.labels[i] = sc->labels[i];
    }
#endif
};

#ifndef GPUCC_ARCH_D_ONLY
using FuncCompiler = FuncCompilerT<X64Asm>;

// ============================================================
// Arch C Persistent Work-Stealing Function Codegen Kernel
// (Processes Length-Sorted Function Jobs across ALL SMs simultaneously!)
// ============================================================
static __global__ void k_arch_c_func_codegen(
    TokenStreamSoA ts,
    TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_sorted_job_idx, // sorted descending by tok_len!
    uint32_t num_jobs,
    uint32_t* __restrict__ d_next_job,             // atomic work-stealing counter
    FuncScratch* __restrict__ d_scratches,         // [total_workers]
    uint8_t* __restrict__ d_code_arena,
    uint32_t* __restrict__ d_code_bump,
    uint32_t code_arena_cap,
    RelocRec* __restrict__ d_reloc_arena,
    uint32_t* __restrict__ d_reloc_bump,
    uint32_t reloc_arena_cap)
{
    uint32_t wid = blockIdx.x * blockDim.x + threadIdx.x;
    FuncScratch* my_sc = &d_scratches[wid];

    while (true) {
        uint32_t slot = atomicAdd(d_next_job, 1u);
        if (slot >= num_jobs) break;

        uint32_t jid = d_sorted_job_idx ? d_sorted_job_idx[slot] : slot;
        FuncJob& fj = d_jobs[jid];

        // Estimate generous code & reloc slice from function token count (typically ~12 bytes/token!)
        uint32_t est_code = fj.tok_len * 28u + 4096u;
        if (est_code > 4 * 1024 * 1024u) est_code = 4 * 1024 * 1024u;
        uint32_t est_rel  = fj.tok_len / 2u + 256u;

        uint32_t code_off = atomicAdd(d_code_bump, (est_code + 15u) & ~15u);
        uint32_t rel_off  = atomicAdd(d_reloc_bump, est_rel);
        if (code_off + est_code > code_arena_cap || rel_off + est_rel > reloc_arena_cap) {
            fj.error_code = -99;
            continue;
        }

        FuncCompiler fc{};
        fc.cur = {&ts, fj.body_start, fj.body_end + 1, &my_sc->dscr};
        fc.env = &d_envs[fj.tu_id];
        fc.a   = {d_code_arena + code_off, 0, est_code, d_reloc_arena + rel_off, 0, est_rel, false};
        fc.sc  = my_sc;
        my_sc->dscr.field_sp = 0; my_sc->dscr.param_sp = 0; my_sc->if_jmp_sp = 0;
        my_sc->dscr.func_tag_salt = fj.sym_id + 1u; my_sc->dscr.func_local_tags = 0; my_sc->dscr.fn_num_locals = nullptr;
        fc.func_sym_id  = fj.sym_id;
        fc.func_type_id = fj.type_id;

        fc.compile_function();

        fj.code_off    = code_off;
        fj.code_len    = fc.a.pos;
        fj.reloc_off   = rel_off;
        fj.reloc_count = (fc.a.num_relocs <= est_rel) ? fc.a.num_relocs : est_rel;
        fj.error_code  = fc.a.overflow ? -98 : fc.err_code;
    }
}
#endif // !GPUCC_ARCH_D_ONLY
