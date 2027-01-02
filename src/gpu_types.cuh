#pragma once
#include "common.cuh"
#include "gpu_prof.cuh"
#include "fp80.hpp"
#include "x87_ops.hpp"
#include "gpu_builtins.cuh"

// ============================================================
// C99 Type System, Struct/Union/Bitfield & SysV AMD64 ABI Layout
// ============================================================

enum TypeKind : uint8_t {
    TY_VOID = 0,
    TY_BOOL,
    TY_I8,
    TY_U8,
    TY_I16,
    TY_U16,
    TY_I32,
    TY_U32,
    TY_I64,
    TY_U64,
    TY_F32,
    TY_F64,
    TY_F128,    // _Float128 (16 bytes of storage, computed as a double)
    TY_PTR,
    TY_ARRAY,
    TY_FUNC,
    TY_STRUCT,
    TY_UNION,
    TY_ENUM,
    TY_VA_LIST, // __builtin_va_list (24-byte SysV struct[1] array!)
    TY_I128,    // __int128 (16-byte SysV SYSV_INT+SYSV_INT)
    TY_U128,    // unsigned __int128 / __uint128_t (16-byte SysV SYSV_INT+SYSV_INT)
    TY_F16,     // _Float16: in registers a value is a float (as gcc's with excess precision), 16 bits where it is stored, passed or returned
    TY_VEC,     // __attribute__((vector_size(16 or 32))): `array_len` elements of type `base`; a value is the address of its bytes
    TY_F80      // long double, _Float64x: the 80-bit format of the x87 in 16 bytes; values are kept in memory (docs/longdouble.md)
};

// Builtin fixed type IDs (always present at indices 0..19 of every TU's type pool!)
enum BuiltinTypeId : uint32_t {
    TID_VOID    = 0,
    TID_BOOL    = 1,
    TID_I8      = 2,
    TID_U8      = 3,
    TID_I16     = 4,
    TID_U16     = 5,
    TID_I32     = 6,
    TID_U32     = 7,
    TID_I64     = 8,
    TID_U64     = 9,
    TID_F32     = 10,
    TID_F64     = 11,
    TID_F128    = 12,
    TID_VOIDPTR = 13,
    TID_CHARPTR = 14,
    TID_VA_LIST = 15,
    TID_I128    = 16,
    TID_U128    = 17,
    TID_F80     = 18,
    TID_F16     = 19,
    TID_M128    = 20,   // the vectors of the intrinsics: float, double, long long in 16 and in 32 bytes
    TID_M128D   = 21,
    TID_M128I   = 22,
    TID_M256    = 23,
    TID_M256D   = 24,
    TID_M256I   = 25,
    TID_FIRST_CUSTOM = 26
};

struct TypeRec {
    uint8_t  kind;
    uint8_t  is_unsigned;
    uint8_t  is_variadic;    // for TY_FUNC
    uint8_t  is_complete;    // for TY_STRUCT / TY_UNION / TY_ARRAY
    uint8_t  is_packed;      // __attribute__((packed)); for TY_FUNC: __attribute__((ms_abi))
    uint8_t  is_vla : 4;     // C99 VLA
    uint8_t  addr_space : 4; // 0=normal, 1=__seg_gs, 2=__seg_fs
    uint16_t align;
    uint32_t size;
    uint32_t base;           // pointee / element / return type
    uint32_t array_len;      // for TY_ARRAY
    uint32_t members_start;  // start in FieldRec[] (structs/unions) or ParamRec[] (funcs)
    uint32_t members_count;
    uint32_t ptr_tid;        // cached pointer-to-this type ID (UINT32_MAX if none) for O(1) tu_make_ptr dedup!
};

struct FieldRec {
    uint64_t name_hash;
    uint32_t name_off;
    uint32_t name_len;
    uint32_t type_id;
    uint32_t offset;         // byte offset in struct/union
    uint8_t  bit_offset;     // bit offset within storage unit (0..63)
    uint8_t  bit_width;      // 0 = normal field, >0 = bitfield width in bits
    uint8_t  is_anon;
    uint8_t  pad;
};

struct FuncParamRec {
    uint64_t name_hash;
    uint32_t name_off;
    uint32_t name_len;
    uint32_t type_id;
};

// Symbol kinds in TU's top-level symbol table
enum SymKind : uint8_t {
    SYM_VAR     = 0,
    SYM_FUNC    = 1,
    SYM_TYPEDEF = 2,
    SYM_ENUMVAL = 3,
    SYM_TAG     = 4   // struct/union/enum tag
};

enum SymLinkage : uint8_t {
    LINK_EXTERN = 0, // external declaration (not yet defined in this TU)
    LINK_GLOBAL = 1, // defined with global linkage
    LINK_STATIC = 2, // defined with internal (static) linkage
    LINK_LOCAL  = 3  // function-local variable
};

enum SymSection : uint8_t {
    SEC_UNDEF  = 0,
    SEC_TEXT   = 1,
    SEC_RODATA = 2,
    SEC_DATA   = 3,
    SEC_BSS    = 4,
    SEC_FIRST_CUSTOM = 5, // 5..68 map to env.custom_secs[sec - 5]
    SEC_REGVAR = 255      // global register variable (`register T x asm("rsp")`), no storage!
};

static constexpr uint32_t MAX_CUSTOM_SECS_TU = 64;
static constexpr uint32_t MAX_CDATA_ITEMS_TU = 512;

struct CustomSecRec {
    uint64_t name_hash;
    uint32_t name_off;   // byte offset in d_src (unquoted)
    uint32_t name_len;
    uint8_t  is_exec;    // SHF_ALLOC | SHF_EXECINSTR
    uint8_t  is_write;   // SHF_WRITE (0 => read-only SHF_ALLOC)
    uint8_t  has_bytes;  // 0: SHT_NOBITS (.bss*)
    uint8_t  late;       // first named inside a function body: the index depends on timing until the layout stage has sorted these
    uint32_t align;      // max alignment of items in this section
    uint32_t size;       // computed in k_elf_layout_tus
    uint32_t reloc_cnt;  // computed in k_elf_layout_tus
};

struct CustomDataItem {
    uint32_t sym_id;     // symbol index in env.syms
    uint32_t data_off;   // source offset in env.data (UINT32_MAX if nobits/zero)
    uint32_t size;
    uint32_t align;
    uint32_t sec_off;    // packed offset inside custom section (computed in k_elf_layout_tus)
    uint8_t  sec_idx;    // custom section index (0..MAX_CUSTOM_SECS_TU-1)
    uint8_t  pad[3];     // pad[0] = 1: constructors and destructors, which stay in the order they were made in (k_emit_ctors)
};

enum SymVis : uint8_t { VIS_DEFAULT = 1, VIS_HIDDEN = 2, VIS_PROTECTED = 3, VIS_INTERNAL = 4 };
#define VIS_MAX_EVENTS 128u
struct SymRec {
    uint64_t name_hash;
    uint32_t name_off;      // byte offset in d_src (or sym_name_buf if synthetic)
    uint32_t name_len;
    uint32_t type_id;
    uint8_t  kind;          // SymKind
    uint8_t  linkage;       // SymLinkage
    uint8_t  section;       // SymSection (0..4 standard, >=5 custom)
    uint8_t  is_defined;
    uint8_t  is_referenced; // set if referenced in global initializer (keeps static inline alive!)
    uint8_t  is_weak;       // __attribute__((weak)) -> STB_WEAK
    uint8_t  is_alias;      // __attribute__((alias("..."))): 1; ifunc("resolver"): 2
    uint8_t  is_inline_asm; // small `static inline` function containing `asm` (inlined at call sites!)
    uint8_t  no_inline : 1; // some declaration has an attribute that keeps it out of line (k_mark_noinline)
    uint8_t  tls : 1;       // thread-local: an offset from fs:0 (emit_sym_addr), in .tdata or .tbss
    uint8_t  vis : 3;       // visibility (k_mark_vis, k_apply_vis): 0 not said, or VIS_*
    uint8_t  inl_def : 1;   // a function: its definition says `inline` ...
    uint8_t  ext_decl : 1;  // ... and some declaration does not, or says `extern`: see sym_binds_weak
    uint8_t  ctor : 4;      // __attribute__((constructor)) 1, destructor 2 (k_mark_ctor)
    uint8_t  decl_align : 4; // a variable: log2 of the largest alignment a declaration asked for
    uint16_t ctor_prio;     // its priority, 0: none
    int64_t  val;           // enum value, or byte offset in section, or stack offset
    int32_t  next_hash;     // hash chain link (-1 if end)
    uint32_t asm_name_off;  // optional __asm__("...") override in d_src (0 if none)
    uint32_t asm_name_len;
    uint32_t alias_off;     // optional __attribute__((alias("..."))) target in d_src
    uint32_t alias_len;
    uint32_t body_start;    // token range for small `static inline` asm helpers
    uint32_t body_end;
};

// ============================================================
// Per-TU Environment (Types, Fields, Params, Top-Level Symbols, Data/Rodata/BSS)
// ============================================================
static constexpr uint32_t TU_SYM_HASH_CAP = 16384; // power of 2 (2x fewer collisions on Linux!)

// Compact ~8.6 KB SMEM hot-cache for Decl pass typedef/tag/sym lookups + ConstEval stack (7 blocks/SM + 64KB L1D!)
static constexpr uint32_t DHC_SYM_CAP = 256; // power of 2
static constexpr uint32_t DHC_TAG_CAP = 128; // power of 2

struct DeclHotCache {
    uint64_t sym_h[DHC_SYM_CAP];
    uint32_t sym_meta[DHC_SYM_CAP]; // (len << 8) | kind (0 if empty; kind=0xFF if negative/not-found)
    int32_t  sym_id[DHC_SYM_CAP];
    uint32_t sym_tid[DHC_SYM_CAP];  // cached type_id (for SYM_TYPEDEF / SYM_VAR / SYM_FUNC)

    uint64_t tag_h[DHC_TAG_CAP];
    uint32_t tag_len[DHC_TAG_CAP];  // 0 if empty
    int32_t  tag_id[DHC_TAG_CAP];
    uint32_t tag_tid[DHC_TAG_CAP];  // cached type_id of struct/union/enum tag

    int64_t  ce_vals[64];
    uint8_t  ce_ops[64];
    uint8_t  ce_vct[64];
};

// One place in .rodata, .data or .bss as handed out (gpu_seclayout.cuh). tag: unit << 3 | (section - SEC_RODATA) << 1 | from a serial phase
struct SecPiece { uint32_t tag, off, full, align; };

struct TuEnv {
    TypeRec*      types;
    uint32_t      num_types;
    uint32_t      max_types;

    FieldRec*     fields;
    uint32_t      num_fields;
    uint32_t      max_fields;

    FuncParamRec* params;
    uint32_t      num_params;
    uint32_t      max_params;

    SymRec*       syms;
    uint32_t      num_syms;
    uint32_t      max_syms;
    int32_t*      sym_hash;     // [TU_SYM_HASH_CAP] for identifiers (vars/funcs/typedefs/enums)
    int32_t*      tag_hash;     // [TU_SYM_HASH_CAP] for struct/union/enum tags

    // TU static data sections (populated in decl pass AND atomically by function threads for strings/static locals!)
    uint8_t*      rodata;
    uint32_t      rodata_size;
    uint32_t      rodata_cap;

    uint8_t*      data;
    uint32_t      data_size;
    uint32_t      data_cap;

    uint32_t      bss_size;
    SecPiece*     pieces;         // log of the places handed out, one for the whole wave; null: none kept
    uint32_t*     piece_cnt;
    uint32_t      piece_cap, tu_index;
    uint32_t      base[3];        // .rodata, .data, .bss up to here came with a precompiled header
    uint32_t      base_syms;      // symbols from here on were added by parallel phases
    const uint32_t *sym_order, *drel_order, *cdata_order;   // the order in which the ELF stage writes them; null: as they are
    uint32_t      sec_align[3];   // largest alignment of an object in .rodata, .data, .bss (sections have 16 at least)

    RelocRec*     data_relocs;
    uint32_t      num_data_relocs;
    uint32_t      max_data_relocs;

    // Synthetic name buffer (for static locals inside functions: "fn$L$N")
    char*         synth_names;
    uint32_t      synth_used;
    uint32_t      synth_cap;

    // 1 during single-threaded per-TU Decl pass (zero atomics/threadfence/volatile!), 0 during parallel codegen
    uint32_t      single_threaded;
    uint32_t      sym_hash_ro;    // 1 during parallel Phase 3B (sym_hash is immutable -> L1D-cached non-volatile reads!)
    uint32_t      compile_flags;
    TargetCfg     tgt;            // target table fields for device code (common.cuh; filled by target_cfg())
    ProfEnv       prof;           // -fprofile / -fprofile-use (gpu_prof.cuh); all zero without them

    // Arbitrary ELF custom sections (__attribute__((section("..."))))
    CustomSecRec*   custom_secs;
    uint32_t        num_custom_secs;
    uint32_t        max_custom_secs;
    CustomDataItem* cdata_items;
    uint32_t        num_cdata_items;
    uint32_t        max_cdata_items;

    // GPU-instantiated inline & file-scope GAS assembly pool (used only when has_real_asm != 0)
    char*           asm_text;
    uint32_t        asm_text_used;
    uint32_t        asm_text_cap;
    uint32_t        top_asm_offs[64];
    uint32_t        top_asm_lens[64];
    uint32_t        num_top_asms;
    uint32_t        has_real_asm;
    DeclHotCache*   hot_cache;      // optional SMEM hot-cache active only during k_arch_d_decl_pass!
    const char*     wave_src;       // always points to current wave's ts.d_src!
    const char*     pch_src;        // points to shared Multi-PCH pch_ts.d_src (for 0x40000000u offsets!)
    uint8_t         pack_align;     // active #pragma pack(N) alignment cap (0 = natural)
    uint8_t         pack_sp;        // #pragma pack(push/pop) stack depth
    uint8_t         pack_stk[8];
    uint32_t        num_ctors;
    uint32_t        ctors[2 * 32];  // functions with such an attribute, and where it stands (k_mark_ctor)
    uint32_t        num_vis;        // #pragma GCC visibility: where (offset, tagged like SymRec::name_off), and what (VIS_* for push, 0 for pop)
    uint32_t        vis_ev[2u * VIS_MAX_EVENTS];
    uint32_t        undecl[4];      // the first undeclared name used as a function (offset, length) and as anything else
    uint32_t        nobi[2];        // the name that goes with TUD_BUILTIN, the same way
    uint32_t        deep;           // what goes with TUD_PARAMS when it is not about parameters: DEEP_* bits
    uint32_t        unsup[2];       // the name that goes with TUD_VECTOR: offset (tagged like SymRec::name_off) and length
    uint32_t        diag;           // TuDiag bits: reasons this TU's object would be wrong (host reports them)
    uint32_t        fx;             // F: what the code generator records per IR op (FXE_*, gpucc_fx_knobs())
};

// -fprofile-use: the profile's entry for function symbol `sid`, and the extra IR room a hot or warm
// function gets for the larger inlining budget (0 without a profile).
__host__ __device__ inline const ProfEnt* prof_fn_ent(const TuEnv& env, uint32_t sid) {
    if (!(env.prof.mode & 2u) || sid >= env.num_syms || sid >= env.max_syms || !env.prof.sums[sid]) return nullptr;
    return prof_find(env.prof, prof_site_key(env.syms[sid].name_hash, PROF_K_FN, 0u, 0u));
}
// Callee tokens a hot or warm function (or chunk) of `toks` body tokens may absorb with PROF_USE_INLINE:
// the knob, but never more than the steepest growth the IR arena is sized for (7 x its own tokens, see
// exact_ir_need in gpu_run_backend_arch_d). 0: no profile, or the function is not hot.
__host__ __device__ inline uint32_t prof_fn_budget(const TuEnv& env, uint32_t sid, uint32_t toks) {
    if (!(env.prof.mode & 2u) || !(env.prof.use & PROF_USE_INLINE)) return 0u;
    const ProfEnt* pe = prof_fn_ent(env, sid);
    if (!pe || pe->heat < PROF_HEAT_WARM) return 0u;
    const uint32_t b = (uint32_t)env.prof.inl_hot_budget * 256u, g = INL5_REL_BASE + 7u * toks;
    return (g < b) ? g : b;
}
// The IR room that budget needs beyond inl5_ir_allow() (which the caller has added already).
__host__ __device__ inline uint32_t prof_ir_allow(const TuEnv& env, uint32_t sid, uint32_t toks) {
    const uint32_t t = prof_fn_budget(env, sid, toks);
    if (t == 0u) return 0u;
    const uint32_t need = (t + (t >> 1) + 64u) * 6u, have = inl5_ir_allow(env.compile_flags, toks);
    return (need > have) ? (need - have) : 0u;
}

// Conditions under which gpucc cannot produce a correct object for a translation unit. The device
// code only sets a bit (tu_diag); the back-end driver turns the bits into error messages and a
// non-zero exit status (tu_diag_text in arch_d.cu). Table overflows are found from the counters.
enum TuDiag : uint32_t {
    TUD_FUNC_FAILED   = 1u << 0,   // a function was too large for its IR buffer or the IR arena
    TUD_FLOAT_INIT    = 1u << 1,   // static initializer: floating expression that could not be evaluated
    TUD_VECTOR        = 1u << 2,   // __attribute__((vector_size)) types, machine modes without a type here
    TUD_COMPLEX       = 1u << 3,   // _Complex
    TUD_LONG_DOUBLE   = 1u << 4,   // a _Float128 that another file or the library would see, a long double in an asm statement
    TUD_THREAD_LOCAL  = 1u << 5,   // __thread / _Thread_local
    TUD_COMPUTED_GOTO = 1u << 6,   // &&label, goto *expr
    TUD_SYNC_BUILTIN  = 1u << 7,   // __sync_* / __atomic_* builtins
    TUD_MS_STRUCT     = 1u << 8,   // __attribute__((ms_struct))
    TUD_VA_ARG_AGG    = 1u << 9,   // va_arg of a struct or union type that is not supported
    TUD_VLA           = 1u << 10,  // variable-length array use that is not supported
    TUD_PACKED_BITFIELD = 1u << 11,
    TUD_INTRINSIC     = 1u << 12,  // SSE/AVX intrinsic (_mm_*) or other compiler builtin without an implementation
    TUW_LONG_DOUBLE   = 1u << 13,  // warning: a _Float128 value is used: computed as a double
    TUD_BUILTIN       = 1u << 15,  // __builtin_* function without an implementation
    TUD_PARAMS        = 1u << 20,  // a parameter list longer than the declaration parser's buffer
    TUD_ASM_LONG      = 1u << 16,  // an inline asm statement longer than the code generator's buffers
    TUD_P32_PLACE     = 1u << 17,  // __attribute__((gpucc_ptr32)) not directly after the `*` it marks
    TUD_P32_INIT      = 1u << 18,  // static initializer of a 32-bit pointer that is not a small constant
    TUD_P32_PTR       = 1u << 19,  // pointer to a 32-bit pointer converted to a pointer to an ordinary one, or back
    TUW_P32_LOCAL     = 1u << 24,  // warning: a 32-bit pointer is given the address of an automatic object
    TUW_P32_STATIC    = 1u << 25,  // warning: ... of a static object, string or function
    TUD_INT128        = 1u << 21,  // a use of __int128 that is not supported
    TUD_MS_ABI        = 1u << 28,  // a call or a definition of a function with __attribute__((ms_abi))
    TUD_DESIG         = 1u << 31,  // a designator that names nothing in the object, or too many levels or separate places
    TUD_ALIGN         = 1u << 30,  // an alignment of more than 32768 bytes
    TUW_MS_ABI        = 1u << 29,  // ... in kernel code: a warning
    TUD_UNDECLARED    = 1u << 22,  // a name that is not declared (TuEnv::undecl)
    TUD_UNDECL_FUNC   = 1u << 23,  // ... used as a function: an error since C99, int f() before
    TUD_CTORS         = 1u << 26,  // constructors and destructors: more than the table holds
    TUD_CONST_INIT    = 1u << 27,  // a static initialiser that could not be evaluated
    TUD_TOP_ASM       = 1u << 14,  // more file-scope asm statements than can be recorded
};

__device__ __forceinline__ void tu_diag(TuEnv& env, uint32_t bit) {
    if (env.single_threaded) env.diag |= bit;
    else if (!(env.diag & bit)) atomicOr(&env.diag, bit);
}

// Something is nested more deeply than the declaration parser goes (TuEnv::deep; TUD_PARAMS makes it an error)
enum : uint32_t { DEEP_TYPE = 1u, DEEP_DIMS = 2u, DEEP_INIT = 4u, DEEP_ANON = 8u };
__device__ __noinline__ void tu_deep(const TuEnv& env, uint32_t what) {
    TuEnv& e = const_cast<TuEnv&>(env);
    atomicOr(&e.deep, what); atomicOr(&e.diag, (uint32_t)TUD_PARAMS);
}

// A type gpucc does not have (vector_size, a mode like TF or V4SI) is a record of its own, of kind TY_F128 with is_packed = 2: declaring a name
// for it is no error, for glibc's headers do that and nobody uses the name. What needs the type is one: an object, a member, a function
// that is compiled, a cast, sizeof. Whatever gets past those checks ends in the slow paths for TY_F128, which look for the mark.
__device__ __forceinline__ bool ty_is_unsup(const TypeRec& t) { return t.kind == TY_F128 && t.is_packed == 2u; }
__device__ __noinline__ void tu_no_builtin(TuEnv& env, uint32_t off, uint32_t len) {
    if (len && atomicCAS(env.nobi + 1, 0u, len) == 0u) env.nobi[0] = off;
    tu_diag(env, TUD_BUILTIN);
}
__device__ __noinline__ void tu_unsupported(TuEnv& env, uint32_t off, uint32_t len) {
    if (len && atomicCAS(env.unsup + 1, 0u, len) == 0u) env.unsup[0] = off;
    tu_diag(env, TUD_VECTOR);
}
// An object of type tid: does it need one of those?
__device__ __forceinline__ void tu_need_type(TuEnv& env, uint32_t tid, uint32_t off, uint32_t len) {
    while (tid < env.max_types && env.types[tid].kind == TY_ARRAY) tid = env.types[tid].base;
    if (tid < env.max_types && ty_is_unsup(env.types[tid])) tu_unsupported(env, off, len);
}
// Is the address of this symbol loaded from the global offset table? What other files define always. With -fPIC also what this file defines and other
// parts of the program can see: the definition that counts may be another one, and so may the place of a variable (copy relocations). Hidden and static
// names are reached directly.
__device__ __forceinline__ bool sym_via_got(const TuEnv& env, const SymRec& s) {
    if (s.linkage == LINK_STATIC || s.vis == VIS_HIDDEN || s.vis == VIS_INTERNAL) return false;
    if ((env.tgt.fe_off & FE_NONPIE) && s.kind == SYM_VAR && !s.is_weak) return false;      // (the linker gives the object a place in the program; a weak name may have
                                                                                            //  none, and a function of a library must have one address everywhere)
    return !(s.is_defined && s.section != SEC_UNDEF) || (env.tgt.fe_off & FE_PIC);
}
// C99 6.7.4: the definition of a function whose declarations all say `inline` and none `extern` is for this file only; the one that other files
// use stands elsewhere. Code for it is kept (something here may call it), under a weak name: a header with such functions may be in any
// number of files.
__device__ __forceinline__ bool sym_binds_weak(const SymRec& s) { return s.is_weak != 0 || (s.kind == SYM_FUNC && s.inl_def && !s.ext_decl && s.linkage == LINK_GLOBAL); }
// May another symbol name the same storage? (An alias does, and a name given in assembler or a weak one may; of a pair one is marked.)
__device__ __forceinline__ bool sym_shared(const SymRec& s) { return s.is_alias != 0 || s.asm_name_len != 0u || s.is_weak != 0; }
// A use of the undeclared name at `off` (tagged like SymRec::name_off)
__device__ __forceinline__ void tu_undeclared(TuEnv& env, uint32_t off, uint32_t len, bool func) {
    uint32_t* const u = env.undecl + (func ? 0 : 2);
    if (atomicCAS(u + 1, 0u, len) == 0u) u[0] = off;
    tu_diag(env, func ? TUD_UNDECL_FUNC : TUD_UNDECLARED);
}
// An unsupported construct that is reported in the place of the undeclared names it would lead to
static constexpr uint32_t UNDECL_NESTED_FN = 0xFFFFFF01u;   // TuEnv::undecl[3]: a nested function
static constexpr uint32_t UNDECL_MEMBER = 0x40000000u;      // flag of undecl[3]: a variable of the function in the length of a structure's member
__device__ __forceinline__ void tu_nested_function(TuEnv& env) { atomicCAS(env.undecl + 3, 0u, UNDECL_NESTED_FN); tu_diag(env, TUD_UNDECLARED); }

// ============================================================
// Type Pool & C99 Type Rule Helpers (__device__)
// ============================================================
__device__ inline void tu_init_builtin_types(TuEnv& env) {
    auto set = [&](uint32_t id, uint8_t k, uint8_t u, uint32_t sz, uint16_t al, uint32_t base = 0) {
        TypeRec& t = env.types[id];
        t.kind = k; t.is_unsigned = u; t.is_variadic = 0; t.is_complete = (k != TY_VOID);
        t.is_packed = 0; t.is_vla = 0; t.addr_space = 0; t.align = al; t.size = sz; t.base = base;
        t.array_len = 0; t.members_start = 0; t.members_count = 0; t.ptr_tid = UINT32_MAX;
    };
    set(TID_VOID,    TY_VOID,  0, 0,  1);
    set(TID_BOOL,    TY_BOOL,  1, 1,  1);
    set(TID_I8,      TY_I8,    0, 1,  1);
    set(TID_U8,      TY_U8,    1, 1,  1);
    set(TID_I16,     TY_I16,   0, 2,  2);
    set(TID_U16,     TY_U16,   1, 2,  2);
    set(TID_I32,     TY_I32,   0, 4,  4);
    set(TID_U32,     TY_U32,   1, 4,  4);
    set(TID_I64,     TY_I64,   0, 8,  8);
    set(TID_U64,     TY_U64,   1, 8,  8);
    set(TID_F32,     TY_F32,   0, 4,  4);
    set(TID_F64,     TY_F64,   0, 8,  8);
    set(TID_F128,    TY_F128,  0, 16, 16);
    set(TID_VOIDPTR, TY_PTR,   1, 8,  8, TID_VOID);
    set(TID_CHARPTR, TY_PTR,   1, 8,  8, TID_I8);
    set(TID_VA_LIST, TY_VA_LIST, 0, 24, 8); // SysV __va_list_tag[1] = 24 bytes!
    set(TID_I128,    TY_I128,    0, 16, 16);
    set(TID_U128,    TY_U128,    1, 16, 16);
    set(TID_F80,     TY_F80,     0, 16, 16);
    set(TID_F16,     TY_F16,     0, 2, 2);
    for (uint32_t i = 0; i < 6u; i++) {
        const uint32_t el = i % 3u == 0u ? TID_F32 : i % 3u == 1u ? TID_F64 : TID_I64, sz = i < 3u ? 16u : 32u;
        set(TID_M128 + i, TY_VEC, 0, sz, (uint16_t)sz, el); env.types[TID_M128 + i].array_len = sz / (i % 3u ? 8u : 4u);
    }
    env.types[TID_VOID].ptr_tid = TID_VOIDPTR;
    env.types[TID_I8].ptr_tid   = TID_CHARPTR;
    env.num_types = TID_FIRST_CUSTOM;
}

__device__ __forceinline__ uint32_t tu_alloc_type(TuEnv& env, TypeRec tr) {
    tr.ptr_tid = UINT32_MAX;
    uint32_t id = env.single_threaded ? (env.num_types++) : atomicAdd(&env.num_types, 1u);
    if (id < env.max_types) {
        env.types[id] = tr;
        return id;
    }
    return TID_I32;
}
__device__ __forceinline__ uint32_t ty_make_unsup(TuEnv& env) {
    TypeRec t{}; t.kind = TY_F128; t.is_complete = 1; t.size = 16; t.align = 16; t.is_packed = 2; t.ptr_tid = UINT32_MAX;
    return tu_alloc_type(env, t);
}

__device__ __forceinline__ uint32_t tu_make_ptr(TuEnv& env, uint32_t base) {
    if (base == TID_VOID) return TID_VOIDPTR;
    if (base == TID_I8)   return TID_CHARPTR;
    if (base < env.max_types) {
        // The acquire also makes the pointer type's own record, written by the thread that
        // published its id here, visible to the plain loads the caller does next.
        uint32_t cached = env.single_threaded ? env.types[base].ptr_tid
                                              : GPUCC_VLOAD_ACQ(&env.types[base].ptr_tid);
        if (cached != UINT32_MAX && cached < env.max_types) return cached;
    }
    TypeRec t{};
    t.kind = TY_PTR; t.is_unsigned = 1; t.is_complete = 1; t.size = 8; t.align = 8; t.base = base;
    uint32_t id = tu_alloc_type(env, t);
    if (base < env.max_types && id != TID_I32) {
        if (env.single_threaded) {
            env.types[base].ptr_tid = id;
        } else {
            __threadfence();
            uint32_t prev = atomicCAS(&env.types[base].ptr_tid, UINT32_MAX, id);
            if (prev != UINT32_MAX && prev < env.max_types) { GPUCC_ACQUIRE(); return prev; }
        }
    }
    return id;
}

// ---- 32-bit pointers (docs/ptr32.md) ----
// `T * __attribute__((gpucc_ptr32))` is a type record of its own: TY_PTR with size and alignment 4. Only
// objects in memory have it (members, array elements, static objects); the value of such an object is an
// ordinary pointer: ty_decay() gives its type, emit_load() / emit_store() convert.
#define FXE_P32NOCHECK 4u  // TuEnv::fx, -fno-ptr32-check: a pointer stored in a 32-bit pointer is not tested
#define FXE_P32OVF     8u  // TuEnv::fx: the stored value has an overflow window (GpuccP32Form), units of 16 bytes
#define FXE_P32UNIT4  16u  // TuEnv::fx: units of 4 bytes in the window (-fptr32=10g)
#define FXE_P32OFF    32u  // TuEnv::fx, -fno-ptr32: the mark means nothing
#define FXE_SHORT_ENUM 64u // TuEnv::fx, -fshort-enums: every enumeration is as if packed
__device__ __forceinline__ bool ty_is_p32(const TypeRec& t) { return t.kind == TY_PTR && t.size == 4u; }
__device__ __noinline__ uint32_t tu_make_p32(TuEnv& env, uint32_t ptr_tid) {
    if (ptr_tid >= env.max_types || env.types[ptr_tid].kind != TY_PTR || (env.fx & FXE_P32OFF)) return ptr_tid;
    TypeRec t = env.types[ptr_tid];
    t.size = 4; t.align = 4;
    return tu_alloc_type(env, t);
}
// The type without the mark: automatic variables, parameters and return values are always 64 bits.
__device__ __forceinline__ uint32_t ty_unmark(TuEnv& env, uint32_t tid) {
    if (tid >= env.max_types || !ty_is_p32(env.types[tid])) return tid;
    return tu_make_ptr(env, env.types[tid].base);
}
// Do two pointer types disagree on the width of a pointer they lead to? (`T *P32 *` against `T **`)
__device__ __noinline__ bool ty_p32_conflict(const TuEnv& env, uint32_t t1, uint32_t t2) {
    for (int d = 0; d < 12; d++) {
        t1 = env.types[t1].base; t2 = env.types[t2].base;
        if (t1 == t2 || t1 >= env.max_types || t2 >= env.max_types) return false;
        const TypeRec& a = env.types[t1]; const TypeRec& b = env.types[t2];
        if (a.kind != b.kind || (a.kind != TY_PTR && a.kind != TY_ARRAY)) return false;
        if (a.kind == TY_PTR && a.size != b.size) return true;
    }
    return false;
}

__device__ __forceinline__ uint32_t tu_make_addr_space(TuEnv& env, uint32_t tid, uint8_t as) {
    if (as == 0 || tid >= env.max_types) return tid;
    if (env.types[tid].addr_space == as) return tid;
    TypeRec tr = env.types[tid];
    tr.addr_space = as;
    tr.ptr_tid = UINT32_MAX;
    return tu_alloc_type(env, tr);
}

// `typedef T X __attribute__((aligned(n)))`: the type with this alignment, smaller or larger than T's own, and T's size.
static constexpr uint8_t TYF_ALIGNED = 0x80;   // TypeRec::is_packed of such a type: the alignment is not that of the elements (arrays)
__device__ __noinline__ uint32_t tu_typedef_aligned(TuEnv& env, uint32_t tid, uint32_t align) {
    if (align == 0u || tid >= env.max_types || env.types[tid].kind == TY_FUNC || env.types[tid].kind == TY_VOID) return tid;
    TypeRec t = env.types[tid];
    if (t.align == align) return tid;
    if ((t.kind == TY_STRUCT || t.kind == TY_UNION) && !(t.is_packed & TYF_ALIGNED)) t.array_len = t.align;   // (see ty_abi_align)
    t.align = (uint16_t)align; t.is_packed |= TYF_ALIGNED; t.ptr_tid = UINT32_MAX;
    return tu_alloc_type(env, t);
}
// `_Atomic T`: a type of its own, like T but for the mark. Objects of it are read and written whole and in order, `=`, `op=`, `++` and `--`
// are one atomic operation each (gpu_cg_atomic.cuh). Only for what the processor does in one: 1, 2, 4 or 8 bytes, no structure.
static constexpr uint8_t TYF_ATOMIC = 0x40;    // TypeRec::is_packed
__device__ __forceinline__ bool ty_is_atomic(const TypeRec& t) { return (t.is_packed & TYF_ATOMIC) != 0u && t.kind != TY_FUNC && t.kind != TY_STRUCT && t.kind != TY_UNION; }
__device__ __noinline__ uint32_t tu_make_atomic(TuEnv& env, uint32_t tid) {
    if (tid >= env.max_types || ty_is_atomic(env.types[tid])) return tid;
    TypeRec t = env.types[tid];
    const bool scalar = (t.kind >= TY_BOOL && t.kind <= TY_F64) || t.kind == TY_PTR || t.kind == TY_ENUM || t.kind == TY_F16;
    if (!scalar || t.size > 8u || t.size == 0u) { tu_diag(env, TUD_SYNC_BUILTIN); return tid; }
    t.is_packed |= TYF_ATOMIC; t.ptr_tid = UINT32_MAX;
    return tu_alloc_type(env, t);
}
// The alignment for passing an object of the type: that of the structure, whatever a typedef of it says
__device__ __forceinline__ uint32_t ty_abi_align(const TypeRec& t) {
    return ((t.kind == TY_STRUCT || t.kind == TY_UNION) && (t.is_packed & TYF_ALIGNED)) ? t.array_len : t.align;
}

__device__ __forceinline__ uint32_t tu_make_array(TuEnv& env, uint32_t elem, uint32_t len, bool complete) {
    const TypeRec& et = env.types[elem];
    TypeRec t{};
    t.kind = TY_ARRAY; t.is_complete = complete ? 1 : 0;
    t.align = et.align ? et.align : 1;
    t.size  = complete ? (et.size * len) : 0;
    t.base  = elem;
    t.array_len = len;
    return tu_alloc_type(env, t);
}

__device__ __forceinline__ bool ty_is_int(const TypeRec& t) {
    return (t.kind >= TY_BOOL && t.kind <= TY_U64) || t.kind == TY_ENUM;
}
__device__ __forceinline__ bool ty_is_float(const TypeRec& t) {
    return t.kind == TY_F32 || t.kind == TY_F64 || t.kind == TY_F128 || t.kind == TY_F16;
}
__device__ __forceinline__ bool ty_is_f32r(const TypeRec& t) { return t.kind == TY_F32 || t.kind == TY_F16; }   // a float in an XMM register
__device__ __forceinline__ bool ty_is_arith(const TypeRec& t) {
    return ty_is_int(t) || ty_is_float(t);
}
__device__ __forceinline__ bool ty_is_ptr(const TypeRec& t) {
    return t.kind == TY_PTR;
}
__device__ __forceinline__ bool ty_is_scalar(const TypeRec& t) {
    return ty_is_arith(t) || t.kind == TY_PTR;
}
__device__ __forceinline__ bool ty_is_agg(const TypeRec& t) {
    return t.kind == TY_STRUCT || t.kind == TY_UNION || t.kind == TY_I128 || t.kind == TY_U128 || t.kind == TY_F80 || t.kind == TY_VEC;
}
__device__ __forceinline__ bool ty_is_vec(const TypeRec& t) { return t.kind == TY_VEC; }

__device__ __forceinline__ bool ty_is_i128(const TypeRec& t) { return t.kind == TY_I128 || t.kind == TY_U128; }
// Arithmetic types with the 128-bit integers and long double (ty_is_arith leaves them out: their values are kept in memory)
__device__ __forceinline__ bool ty_is_arith_w(const TypeRec& t) { return ty_is_arith(t) || ty_is_i128(t) || t.kind == TY_F80; }
__device__ __forceinline__ bool ty_is_wide(const TypeRec& t) { return ty_is_i128(t) || t.kind == TY_F80 || t.kind == TY_VEC; }   // a value of a basic type that is the address of its bytes
// The type of `double` with n times `long`, or with one of the marks of the other names
#define TY_LC_F128 64   // _Float128, __float128
#define TY_LC_F16 96    // _Float16
__device__ __forceinline__ uint32_t ty_double_of(int n) { return n >= TY_LC_F16 ? TID_F16 : n >= TY_LC_F128 ? TID_F128 : n > 0 ? TID_F80 : TID_F64; }

// Values of an enumeration: the type they are promoted to, its number in constant expressions (0 int, 1 unsigned, 2 long, 3 unsigned long), and v
// as an object of the type holds it
__device__ __forceinline__ uint32_t ty_enum_ct(const TypeRec& t) { return (t.size >= 8u ? 2u : 0u) + (t.is_unsigned && t.size >= 4u ? 1u : 0u); }
__device__ __forceinline__ uint32_t ty_enum_int(const TypeRec& t) { return t.size >= 8u ? (t.is_unsigned ? TID_U64 : TID_I64) : (t.is_unsigned && t.size >= 4u) ? TID_U32 : TID_I32; }
// The same number for the enumerator with value v whose symbol has type tid: `int`, or the type of its enumeration (see enum_retype)
__device__ __forceinline__ uint8_t enumval_ct(const TuEnv& env, uint32_t tid, int64_t v) {
    if (tid == TID_I32 || tid >= env.max_types) return v >= -2147483648LL && v <= 2147483647LL ? 0 : v > 0 && v <= 0xFFFFFFFFLL ? 1 : 2;
    const TypeRec& t = env.types[tid];
    return t.kind == TY_ENUM ? (uint8_t)ty_enum_ct(t) : (uint8_t)((t.size >= 8u ? 2u : 0u) + (t.is_unsigned && t.size >= 4u ? 1u : 0u));
}
__device__ __forceinline__ int64_t ty_enum_fit(const TypeRec& t, int64_t v) {
    if (t.size >= 8u) return v;
    const uint32_t sh = 64u - 8u * t.size;
    return t.is_unsigned ? (int64_t)(((uint64_t)v << sh) >> sh) : (int64_t)((uint64_t)v << sh) >> sh;
}
// An operand that is a bit-field of 33 to 63 bits has in GNU C a type of this width: a TY_I64 or TY_U64 whose array_len is the width (else 0)
__device__ __forceinline__ uint32_t ty_bf_prec(const TypeRec& t) { return t.kind == TY_I64 || t.kind == TY_U64 ? t.array_len : 0u; }
// C99 Integer Promotion
__device__ __forceinline__ uint32_t ty_int_promote(const TuEnv& env, uint32_t tid) {
    uint8_t k = env.types[tid].kind;
    if (k == TY_BOOL || k == TY_I8 || k == TY_U8 || k == TY_I16 || k == TY_U16) return TID_I32;
    if (k == TY_ENUM) return ty_enum_int(env.types[tid]);
    return tid;
}

// C99 Usual Arithmetic Conversions
__device__ __forceinline__ uint32_t ty_usual_arith(const TuEnv& env, uint32_t t1, uint32_t t2) {
    uint8_t k1 = env.types[t1].kind, k2 = env.types[t2].kind;
    if (k1 == TY_VEC) return t1;
    if (k2 == TY_VEC) return t2;
    if (k1 == TY_F128 || k2 == TY_F128) return TID_F128;
    if (k1 == TY_F80 || k2 == TY_F80) return TID_F80;
    if (k1 == TY_F64 || k2 == TY_F64) return TID_F64;
    if (k1 == TY_F32 || k2 == TY_F32) return TID_F32;
    if (k1 == TY_F16 || k2 == TY_F16) return TID_F16;
    if (k1 == TY_U128 || k2 == TY_U128) return TID_U128;
    if (k1 == TY_I128 || k2 == TY_I128) return TID_I128;
    t1 = ty_int_promote(env, t1);
    t2 = ty_int_promote(env, t2);
    k1 = env.types[t1].kind; k2 = env.types[t2].kind;
    if (ty_bf_prec(env.types[t1]) | ty_bf_prec(env.types[t2])) {      // the wider one; of the same width the one without a sign
        const TypeRec &a = env.types[t1], &b = env.types[t2];
        const uint32_t wa = ty_bf_prec(a) ? ty_bf_prec(a) : 8u * a.size, wb = ty_bf_prec(b) ? ty_bf_prec(b) : 8u * b.size;
        return wa != wb ? (wa > wb ? t1 : t2) : a.is_unsigned ? t1 : t2;
    }
    if (k1 == TY_U64 || k2 == TY_U64) return TID_U64;
    if (k1 == TY_I64 || k2 == TY_I64) return TID_I64;
    if (k1 == TY_U32 || k2 == TY_U32) return TID_U32;
    return TID_I32;
}

// The type of the value of an _Atomic object
__device__ __noinline__ uint32_t ty_without_atomic(TuEnv& env, uint32_t tid) {
    const TypeRec& t = env.types[tid];
    if (!ty_is_atomic(t)) return tid;
    if (t.kind <= TY_F64) return (uint32_t)t.kind - (uint32_t)TY_BOOL + TID_BOOL;      // (kinds and numbers of these run in step)
    if (t.kind == TY_F16) return TID_F16;
    if (t.kind == TY_PTR) return t.size == 4u ? tid : tu_make_ptr(env, t.base);
    TypeRec p = t; p.is_packed &= (uint8_t)~TYF_ATOMIC; p.ptr_tid = UINT32_MAX;          // an enumeration
    return tu_alloc_type(env, p);
}
// Array/Function decay to pointer
__device__ __forceinline__ uint32_t ty_decay(TuEnv& env, uint32_t tid) {
    uint8_t k = env.types[tid].kind;
    if (k == TY_ARRAY) return tu_make_ptr(env, env.types[tid].base);
    if (k == TY_FUNC)  return tu_make_ptr(env, tid);
    if (k == TY_VA_LIST) return TID_VOIDPTR;
    if (env.types[tid].is_packed & TYF_ATOMIC) return ty_without_atomic(env, tid);
    if (k == TY_PTR)   return ty_unmark(env, tid);
    return tid;
}

// What __builtin_classify_type gives for a type (gcc's numbers)
__device__ inline int bi_type_class(const TypeRec& t) {
    switch (t.kind) {
        case TY_VOID: return 0;
        case TY_PTR: case TY_VA_LIST: return 5;
        case TY_ARRAY: return 14;
        case TY_FUNC: return 10;
        case TY_F16: case TY_F32: case TY_F64: case TY_F128: case TY_F80: return 8;
        case TY_STRUCT: return 12;
        case TY_UNION: return 13;
        default: return 1;
    }
}

// ============================================================
// SysV AMD64 ABI Struct Passing/Return Classifier
// ============================================================
enum SysvEightbyte : uint8_t {
    SYSV_NO_CLASS = 0,
    SYSV_INT      = 1,
    SYSV_SSE      = 2,
    SYSV_MEM      = 3,
    SYSV_SSEUP    = 4      // the rest of the vector register the eightbyte in front of it is in
};

// Returned in st(0): a long double, and a structure or union of 16 bytes with nothing else in it
__device__ inline bool ty_in_st0(const TuEnv& env, uint32_t tid, int depth = 0) {
    if (depth > 32 || tid >= env.max_types) return false;
    const TypeRec& t = env.types[tid];
    if (t.size != 16u) return false;
    if (t.kind == TY_F80) return true;
    if (t.kind == TY_ARRAY) return t.array_len == 1u && ty_in_st0(env, t.base, depth + 1);
    if (t.kind != TY_STRUCT && t.kind != TY_UNION) return false;
    bool any = false;
    for (uint32_t i = 0; i < t.members_count && t.members_start + i < env.max_fields; i++) {
        const FieldRec& f = env.fields[t.members_start + i];
        if (env.types[f.type_id].size == 0u) continue;
        if (!ty_in_st0(env, f.type_id, depth + 1)) return false;
        any = true;
    }
    return any;
}

struct SysvClass {
    uint8_t lo; // bytes [0..7]
    uint8_t hi; // bytes [8..15]
    uint8_t n_eightbytes; // 0 if MEM, 1 if <=8B, 2 if 9..16B, 4 for a YMM register. hi == SYSV_SSEUP: all of it is in one vector register
};

__device__ inline void sysv_merge_field(const TuEnv& env, uint32_t tid, uint32_t base_off, uint8_t cls[2], int depth = 0) {
    if (depth > 32 || tid >= env.max_types) return;
    const TypeRec& t = env.types[tid];
    if (t.kind == TY_STRUCT || t.kind == TY_UNION) {
        for (uint32_t i = 0; i < t.members_count && t.members_start + i < env.max_fields; i++) {
            const FieldRec& f = env.fields[t.members_start + i];
            sysv_merge_field(env, f.type_id, base_off + f.offset, cls, depth + 1);
        }
        return;
    }
    if (t.kind == TY_ARRAY) {
        const TypeRec& et = env.types[t.base];
        for (uint32_t i = 0; i < t.array_len && i < 16; i++) {
            sysv_merge_field(env, t.base, base_off + i * et.size, cls, depth + 1);
        }
        return;
    }
    if (t.kind == TY_VEC) {                     // (one of 32 bytes: see sysv_ymm)
        if (base_off >= 16u) return;
        for (uint32_t eb = base_off / 8u, k = 0; eb < 2u && k < 2u; eb++, k++) {
            const uint8_t c = k ? SYSV_SSEUP : SYSV_SSE;
            if (cls[eb] == SYSV_NO_CLASS) cls[eb] = c;
            else if (cls[eb] != c) cls[eb] = (cls[eb] == SYSV_MEM || cls[eb] == SYSV_INT) ? cls[eb] : SYSV_SSE;
        }
        return;
    }
    uint8_t c = (t.kind == TY_F32 || t.kind == TY_F64 || t.kind == TY_F16) ? SYSV_SSE : SYSV_INT;
    if (t.kind == TY_F128 || t.kind == TY_F80) c = SYSV_MEM;
    uint32_t eb = base_off / 8;
    if (eb < 2) {
        if (cls[eb] == SYSV_NO_CLASS) cls[eb] = c;
        else if (cls[eb] != c) {
            if (cls[eb] == SYSV_MEM || c == SYSV_MEM) cls[eb] = SYSV_MEM;
            else if (cls[eb] == SYSV_SSEUP && c == SYSV_SSE) cls[eb] = SYSV_SSE;
            else cls[eb] = SYSV_INT;
        }
    }
}

// A vector of 32 bytes, or a structure or union with nothing else in the eightbytes behind the first and nothing of class INTEGER in that one
// (SSE, SSEUP, SSEUP, SSEUP): a YMM register. vec: one was found.
__device__ inline bool sysv_ymm(const TuEnv& env, uint32_t tid, uint32_t off, bool& vec, int depth = 0) {
    if (depth > 8 || tid >= env.max_types) return false;
    const TypeRec& t = env.types[tid];
    if (t.size == 0u) return true;
    if (t.kind == TY_VEC) { if (t.size == 32u) vec = true; return off == 0u; }
    if (t.kind == TY_STRUCT || t.kind == TY_UNION) {
        for (uint32_t i = 0; i < t.members_count && t.members_start + i < env.max_fields; i++) {
            const FieldRec& f = env.fields[t.members_start + i];
            if (!sysv_ymm(env, f.type_id, off + f.offset, vec, depth + 1)) return false;
        }
        return true;
    }
    if (t.kind == TY_ARRAY) {
        const uint32_t es = env.types[t.base].size;
        for (uint32_t i = 0; i < t.array_len; i++) if (!sysv_ymm(env, t.base, off + i * es, vec, depth + 1)) return false;
        return true;
    }
    return (t.kind == TY_F32 || t.kind == TY_F64 || t.kind == TY_F16) && off < 8u;
}

__device__ inline SysvClass classify_sysv_agg(const TuEnv& env, uint32_t tid) {
    const TypeRec& t = env.types[tid];
    if (t.size == 0) return {SYSV_NO_CLASS, SYSV_NO_CLASS, 0};
    if (t.size == 32u && (env.tgt.isa & TGT_AVX2)) { bool vec = false; if (sysv_ymm(env, tid, 0u, vec) && vec) return {SYSV_SSE, SYSV_SSEUP, 4}; }
    if (t.size > 16) return {SYSV_MEM, SYSV_MEM, 0};
    uint8_t cls[2] = {SYSV_NO_CLASS, SYSV_NO_CLASS};
    sysv_merge_field(env, tid, 0, cls);
    if (cls[0] == SYSV_MEM || cls[1] == SYSV_MEM) return {SYSV_MEM, SYSV_MEM, 0};
    if (cls[0] == SYSV_NO_CLASS) cls[0] = SYSV_INT;
    uint8_t n = (t.size > 8) ? 2 : 1;
    if (cls[1] == SYSV_SSEUP && cls[0] != SYSV_SSE) cls[1] = SYSV_SSE;
    if (n == 2 && cls[1] == SYSV_NO_CLASS) cls[1] = SYSV_INT;
    return {cls[0], cls[1], n};
}

// ============================================================
// Struct / Union Field Lookup (including recursive anonymous structs/unions!)
// ============================================================
__device__ __forceinline__ const char* tu_str_ptr(const TuEnv& env, const char* d_src, uint32_t off) {
    if (off & 0x80000000u) return env.synth_names + (off & 0x3FFFFFFFu);
    if (off & 0x40000000u) return env.pch_src + (off & 0x3FFFFFFFu);
    return (env.wave_src ? env.wave_src : d_src) + off;
}

// The member `name` of the structure or union agg_tid, also through anonymous members (up to 32 in each other), in the order of the text.
__device__ inline bool tu_find_field(
    const TuEnv& env, const char* src, uint32_t agg_tid,
    uint64_t name_hash, const char* name, uint32_t name_len,
    FieldRec& out_field, uint32_t& out_extra_offset)
{
    constexpr uint32_t LEVELS = 32u;
    uint32_t at[LEVELS], left[LEVELS], off[LEVELS];     // per level: the next member, how many are left, the offset of the structure
    uint32_t n = 0u, tid = agg_tid, base = 0u;
    while (true) {
        if (tid < env.max_types && (env.types[tid].kind == TY_STRUCT || env.types[tid].kind == TY_UNION)) {
            if (n == LEVELS) { tu_deep(env, DEEP_ANON); return false; }
            at[n] = env.types[tid].members_start; left[n] = env.types[tid].members_count; off[n] = base; n++;
        }
        tid = UINT32_MAX;
        while (n > 0u && tid == UINT32_MAX) {
            uint32_t i = at[n - 1u], e = i + left[n - 1u];
            const uint32_t here = off[n - 1u];
            if (e > env.max_fields) e = env.max_fields;
            for (; i < e; i++) {
                const FieldRec& f = env.fields[i];
                if (f.is_anon) { tid = f.type_id; base = here + f.offset; i++; break; }
                if (f.name_hash == name_hash && f.name_len == name_len &&
                    dev_streq(tu_str_ptr(env, src, f.name_off), f.name_len, name, name_len)) {
                    out_field = f;
                    out_extra_offset = here;
                    return true;
                }
            }
            if (tid == UINT32_MAX) { n--; continue; }
            at[n - 1u] = i; left[n - 1u] = e > i ? e - i : 0u;
        }
        if (n == 0u) return false;
    }
}

// ============================================================
// Top-Level Symbol Table Lookup & Insert
// ============================================================
// Read-only / single-threaded fast lookup (full L1D caching, zero volatile!)
__device__ __forceinline__ int32_t tu_find_sym_ro(
    const TuEnv& env, const char* src, const int32_t* htab,
    uint64_t h, const char* name, uint32_t len)
{
    int32_t idx = htab[(uint32_t)(h & (TU_SYM_HASH_CAP - 1))];
    int steps = 0;
    while (idx >= 0 && (uint32_t)idx < env.max_syms && steps++ < 4096) {
        const SymRec& s = env.syms[idx];
        if (s.name_hash == h && s.name_len == len &&
            dev_streq(tu_str_ptr(env, src, s.name_off), s.name_len, name, len)) {
            return idx;
        }
        idx = s.next_hash;
    }
    return -1;
}

__device__ __forceinline__ void tu_hot_update_sym(
    TuEnv& env, uint64_t h, uint32_t len, int32_t sid, uint8_t kind, uint32_t tid)
{
    DeclHotCache* hc = env.hot_cache;
    if (env.single_threaded && hc && len > 0) {
        uint32_t cs = (uint32_t)(h & (DHC_SYM_CAP - 1u));
        hc->sym_h[cs]    = h;
        hc->sym_meta[cs] = (len << 8) | (uint32_t)kind;
        hc->sym_id[cs]   = sid;
        hc->sym_tid[cs]  = tid;
    }
}

__device__ inline int32_t tu_find_sym(
    const TuEnv& env, const char* src, const int32_t* htab,
    uint64_t h, const char* name, uint32_t len)
{
    if (env.single_threaded) {
        DeclHotCache* hc = env.hot_cache;
        if (hc && len > 0) {
            if (htab == env.sym_hash) {
                uint32_t cs = (uint32_t)(h & (DHC_SYM_CAP - 1u));
                uint32_t meta = hc->sym_meta[cs];
                if (hc->sym_h[cs] == h && (meta >> 8) == len) return hc->sym_id[cs];
                int32_t res = tu_find_sym_ro(env, src, htab, h, name, len);
                hc->sym_h[cs]    = h;
                hc->sym_meta[cs] = (len << 8) | (res >= 0 ? (uint32_t)env.syms[res].kind : 0xFFu);
                hc->sym_id[cs]   = res;
                hc->sym_tid[cs]  = (res >= 0) ? env.syms[res].type_id : 0u;
                return res;
            } else if (htab == env.tag_hash) {
                uint32_t cs = (uint32_t)(h & (DHC_TAG_CAP - 1u));
                if (hc->tag_h[cs] == h && hc->tag_len[cs] == len) return hc->tag_id[cs];
                int32_t res = tu_find_sym_ro(env, src, htab, h, name, len);
                hc->tag_h[cs]   = h;
                hc->tag_len[cs] = len;
                hc->tag_id[cs]  = res;
                hc->tag_tid[cs] = (res >= 0) ? env.syms[res].type_id : 0u;
                return res;
            }
        }
        return tu_find_sym_ro(env, src, htab, h, name, len);
    }
    if (env.sym_hash_ro && htab == env.sym_hash) {
        return tu_find_sym_ro(env, src, htab, h, name, len);
    }
    // Fast L1-cached lookup first: symbols inserted in Decl pass are immutable and never deleted!
    // Only fall back to volatile (L1-bypass) if not found (rare implicit extern added concurrently during ParseIR).
    int32_t ro_hit = tu_find_sym_ro(env, src, htab, h, name, len);
    if (ro_hit >= 0) return ro_hit;
    int32_t idx = GPUCC_VLOAD_ACQ(&htab[(uint32_t)(h & (TU_SYM_HASH_CAP - 1))]);
    int steps = 0;
    while (idx >= 0 && (uint32_t)idx < env.max_syms && steps++ < 4096) {
        const SymRec& s = env.syms[idx];
        if (s.name_hash == h && s.name_len == len &&
            dev_streq(tu_str_ptr(env, src, s.name_off), s.name_len, name, len)) {
            return idx;
        }
        idx = GPUCC_VLOAD_ACQ(&s.next_hash);
    }
    return -1;
}

// Zero-GDDR6-load typedef lookup on SMEM hot-cache hit!
__device__ __forceinline__ bool tu_lookup_typedef_tid(
    const TuEnv& env, const char* src, uint64_t h, const char* name, uint32_t len, uint32_t& out_tid)
{
    if (env.single_threaded) {
        DeclHotCache* hc = env.hot_cache;
        if (hc && len > 0) {
            uint32_t cs = (uint32_t)(h & (DHC_SYM_CAP - 1u));
            uint32_t meta = hc->sym_meta[cs];
            if (hc->sym_h[cs] == h && (meta >> 8) == len) {
                if ((meta & 0xFFu) == SYM_TYPEDEF) {
                    out_tid = hc->sym_tid[cs];
                    return true;
                }
                return false;
            }
            int32_t res = tu_find_sym_ro(env, src, env.sym_hash, h, name, len);
            uint32_t kd = (res >= 0) ? (uint32_t)env.syms[res].kind : 0xFFu;
            uint32_t td = (res >= 0) ? env.syms[res].type_id : 0u;
            hc->sym_h[cs]    = h;
            hc->sym_meta[cs] = (len << 8) | kd;
            hc->sym_id[cs]   = res;
            hc->sym_tid[cs]  = td;
            if (kd == SYM_TYPEDEF) { out_tid = td; return true; }
            return false;
        }
    }
    int32_t sid = tu_find_sym(env, src, env.sym_hash, h, name, len);
    if (sid >= 0 && env.syms[sid].kind == SYM_TYPEDEF) {
        out_tid = env.syms[sid].type_id;
        return true;
    }
    return false;
}

// Zero-GDDR6-load struct/union/enum tag lookup on SMEM hot-cache hit!
__device__ __forceinline__ bool tu_lookup_tag_tid(
    const TuEnv& env, const char* src, uint64_t h, const char* name, uint32_t len, uint32_t& out_tid)
{
    if (env.single_threaded) {
        DeclHotCache* hc = env.hot_cache;
        if (hc && len > 0) {
            uint32_t cs = (uint32_t)(h & (DHC_TAG_CAP - 1u));
            if (hc->tag_h[cs] == h && hc->tag_len[cs] == len) {
                if (hc->tag_id[cs] >= 0) {
                    out_tid = hc->tag_tid[cs];
                    return true;
                }
                return false;
            }
            int32_t res = tu_find_sym_ro(env, src, env.tag_hash, h, name, len);
            uint32_t td = (res >= 0) ? env.syms[res].type_id : 0u;
            hc->tag_h[cs]   = h;
            hc->tag_len[cs] = len;
            hc->tag_id[cs]  = res;
            hc->tag_tid[cs] = td;
            if (res >= 0) { out_tid = td; return true; }
            return false;
        }
    }
    int32_t sid = tu_find_sym(env, src, env.tag_hash, h, name, len);
    if (sid >= 0) {
        out_tid = env.syms[sid].type_id;
        return true;
    }
    return false;
}

__device__ inline int32_t tu_add_sym(
    TuEnv& env, int32_t* htab, const SymRec& rec)
{
    if (env.single_threaded) {
        uint32_t idx = env.num_syms++;
        if (idx >= env.max_syms) return -1;
        uint32_t slot = (uint32_t)(rec.name_hash & (TU_SYM_HASH_CAP - 1));
        env.syms[idx] = rec;
        env.syms[idx].next_hash = htab[slot];
        htab[slot] = (int32_t)idx;
        DeclHotCache* hc = env.hot_cache;
        if (hc && rec.name_len > 0) {
            if (htab == env.sym_hash) {
                uint32_t cs = (uint32_t)(rec.name_hash & (DHC_SYM_CAP - 1u));
                hc->sym_h[cs]    = rec.name_hash;
                hc->sym_meta[cs] = (rec.name_len << 8) | (uint32_t)rec.kind;
                hc->sym_id[cs]   = (int32_t)idx;
                hc->sym_tid[cs]  = rec.type_id;
            } else if (htab == env.tag_hash) {
                uint32_t cs = (uint32_t)(rec.name_hash & (DHC_TAG_CAP - 1u));
                hc->tag_h[cs]   = rec.name_hash;
                hc->tag_len[cs] = rec.name_len;
                hc->tag_id[cs]  = (int32_t)idx;
                hc->tag_tid[cs] = rec.type_id;
            }
        }
        return (int32_t)idx;
    }
    uint32_t idx = atomicAdd(&env.num_syms, 1u);
    if (idx >= env.max_syms) return -1;
    env.syms[idx] = rec;
    env.syms[idx].next_hash = -1;
    uint32_t slot = (uint32_t)(rec.name_hash & (TU_SYM_HASH_CAP - 1));
    // Proper lock-free CAS prepend with threadfence so readers NEVER see uninitialized next_hash!
    int32_t old = GPUCC_VLOAD(&htab[slot]);
    for (int tries = 0; tries < 64; tries++) {
        env.syms[idx].next_hash = old;
        __threadfence();
        int32_t prev = atomicCAS(&htab[slot], old, (int32_t)idx);
        if (prev == old) break;
        old = prev;
    }
    return (int32_t)idx;
}

// Register a struct/union/enum tag that a lookup has just missed, and return the type id to use.
// While one thread owns the TU this is a plain insert. In the parallel phases two threads can miss
// the same tag at the same time; each would add its own incomplete type, and a later definition
// completes only one of them, leaving every pointer and member made from the other with an
// incomplete type (field offsets 0, size 0). So the insert is made atomic with the lookup: before
// linking, and again after every lost CAS, the part of the chain not yet seen is searched for the
// same tag, and if another thread got there first its type is returned (ours stays unlinked).
__device__ inline uint32_t tu_add_tag(TuEnv& env, const SymRec& rec)
{
    int32_t* htab = env.tag_hash;
    if (env.single_threaded) { tu_add_sym(env, htab, rec); return rec.type_id; }
    uint32_t idx = atomicAdd(&env.num_syms, 1u);
    if (idx >= env.max_syms) return rec.type_id;
    env.syms[idx] = rec;
    env.syms[idx].next_hash = -1;
    uint32_t slot = (uint32_t)(rec.name_hash & (TU_SYM_HASH_CAP - 1));
    int32_t old = GPUCC_VLOAD(&htab[slot]);
    int32_t seen = -1;   // chain entries from here on have been compared already
    for (int tries = 0; tries < 1024; tries++) {
        GPUCC_ACQUIRE();
        int32_t c = old;
        int steps = 0;
        while (c >= 0 && c != seen && (uint32_t)c < env.max_syms && steps++ < 4096) {
            const SymRec& s = env.syms[c];
            if (s.name_hash == rec.name_hash && s.name_len == rec.name_len) {
                env.syms[idx].name_len = 0;   // ours was never linked: leave an empty, nameless record
                env.syms[idx].name_hash = 0;
                return s.type_id;
            }
            c = s.next_hash;
        }
        seen = old;
        env.syms[idx].next_hash = old;
        __threadfence();
        int32_t prev = atomicCAS(&htab[slot], old, (int32_t)idx);
        if (prev == old) break;
        old = prev;
    }
    return rec.type_id;
}

static constexpr uint32_t TU_ARENA_SAT = 0xFFFFFF00u;   // arena sizes saturate here instead of wrapping
// True if the type is an array with a run-time dimension, or points to / is an array of one.
__device__ inline bool ty_has_vla(const TuEnv& env, uint32_t tid) {
    for (int d = 0; d < 12 && tid < env.max_types; d++) {
        const TypeRec& t = env.types[tid];
        if (t.kind != TY_PTR && t.kind != TY_ARRAY) return false;
        if (t.kind == TY_ARRAY && t.is_vla) return true;
        tid = t.base;
    }
    return false;
}

// Allocate aligned bytes in TU's .rodata / .data / .bss (aligns BOTH start offset AND size!)
__device__ inline uint32_t tu_alloc_aligned(uint32_t* size_ptr, uint32_t cap, uint32_t bytes, uint32_t align, bool single_threaded) {
    if (align == 0) align = 1u;
    uint32_t padded = (bytes + align - 1u) & ~(align - 1u);
    if (padded == 0) padded = align;
    // A request that does not fit still advances the size (saturating), so that afterwards
    // size > cap says "overflowed" and the size is what the TU needs: the back-end driver then
    // reruns the wave with a larger arena for this TU instead of emitting overlapping objects.
    if (single_threaded) {
        uint64_t off = ((uint64_t)*size_ptr + align - 1u) & ~(uint64_t)(align - 1u);
        uint64_t nxt = off + padded;
        *size_ptr = (nxt > TU_ARENA_SAT) ? TU_ARENA_SAT : (uint32_t)nxt;
        return (nxt > cap) ? 0u : (uint32_t)off;
    }
    if (align <= 1u) {
        uint32_t off = atomicAdd(size_ptr, padded);
        return ((uint64_t)off + padded <= cap) ? off : 0;
    }
    uint32_t old = *size_ptr;
    while (true) {
        uint64_t off = ((uint64_t)old + align - 1u) & ~(uint64_t)(align - 1u);
        uint64_t nxt = off + padded;
        uint32_t nxt32 = (nxt > TU_ARENA_SAT) ? TU_ARENA_SAT : (uint32_t)nxt;
        uint32_t prev = atomicCAS(size_ptr, old, nxt32);
        if (prev == old) return (nxt > cap) ? 0u : (uint32_t)off;
        old = prev;
    }
}

__device__ __forceinline__ void tu_log_piece(TuEnv& env, uint32_t sec, uint32_t off, uint32_t bytes, uint32_t align) {
    if (!env.pieces) return;
    const uint32_t al = align ? align : 1u, pad = (bytes + al - 1u) & ~(al - 1u);
    const uint32_t i = atomicAdd(env.piece_cnt, 1u);
    if (i < env.piece_cap) env.pieces[i] = {env.tu_index << 3 | sec << 1 | (env.single_threaded ? 1u : 0u), off, pad ? pad : al, al};
}

__device__ __forceinline__ void tu_sec_align(TuEnv& env, uint32_t sec, uint32_t align) {
    if (align <= 16u || env.sec_align[sec] >= align) return;
    if (env.single_threaded) env.sec_align[sec] = align; else atomicMax(&env.sec_align[sec], align);
}

// The .rodata buffer is not cleared beforehand. zero: the caller writes nothing (an object without initialiser). Otherwise the caller writes `bytes`
// bytes, and only what the alignment adds in front and behind is cleared here (at most 2 * (align - 1) bytes; the place in front is at most that far).
__device__ inline uint32_t tu_alloc_rodata(TuEnv& env, uint32_t bytes, uint32_t align, bool zero = false) {
    tu_sec_align(env, 0u, align);
    const uint32_t al = align ? align : 1u, pad = (bytes + al - 1u) & ~(al - 1u), full = pad ? pad : al;
    if (al == 1u && !zero) { const uint32_t o = tu_alloc_aligned(&env.rodata_size, env.rodata_cap, bytes, 1u, env.single_threaded != 0); tu_log_piece(env, 0u, o, bytes, 1u); return o; }
    // (the gap [old, off) belongs to this request: the exchange takes it together with the place)
    uint32_t old = env.rodata_size, off = 0u;
    while (true) {
        const uint64_t o = ((uint64_t)old + al - 1u) & ~(uint64_t)(al - 1u), e = o + full;
        const uint32_t nxt = e > TU_ARENA_SAT ? TU_ARENA_SAT : (uint32_t)e;
        uint32_t prev = old;
        if (env.single_threaded) env.rodata_size = nxt; else prev = atomicCAS(&env.rodata_size, old, nxt);
        if (prev == old) { if (e > env.rodata_cap) return 0u; off = (uint32_t)o; break; }
        old = prev;
    }
    for (uint32_t i = old; i < off; i++) env.rodata[i] = 0;
    for (uint32_t i = zero ? off : off + bytes; i < off + full; i++) env.rodata[i] = 0;
    tu_log_piece(env, 0u, off, bytes, al);
    return off;
}

__device__ inline uint32_t tu_alloc_data(TuEnv& env, uint32_t bytes, uint32_t align) {
    tu_sec_align(env, 1u, align);
    const uint32_t off = tu_alloc_aligned(&env.data_size, env.data_cap, bytes, align, env.single_threaded != 0);
    tu_log_piece(env, 1u, off, bytes, align);
    return off;
}

__device__ inline uint32_t tu_alloc_bss(TuEnv& env, uint32_t bytes, uint32_t align) {
    tu_sec_align(env, 2u, align);
    const uint32_t off = tu_alloc_aligned(&env.bss_size, 0x7FFFFFFFu, bytes, align, env.single_threaded != 0);
    tu_log_piece(env, 2u, off, bytes, align);
    return off;
}

__device__ inline uint32_t tu_alloc_asm_text(TuEnv& env, uint32_t bytes) {
    if (!env.asm_text || bytes == 0) return UINT32_MAX;
    uint32_t off = env.single_threaded ? (env.asm_text_used += bytes, env.asm_text_used - bytes)
                                       : atomicAdd(&env.asm_text_used, bytes);
    if (off + bytes > env.asm_text_cap) return UINT32_MAX;
    return off;
}

// Record one file-scope asm statement whose decoded text is asm_text[aoff .. aoff+w) (ends in '\n',
// followed by a NUL). TuEnv has 64 slots; further statements are appended to the last slot's text,
// which works because consecutive statements are adjacent in asm_text. If they are not, the TU gets
// an error instead of losing the statement (the kernel's drivers/pci/quirks.c has 700 of them).
__device__ inline void tu_add_top_asm(TuEnv& env, uint32_t aoff, uint32_t w) {
    if (env.num_top_asms < 64u) {
        uint32_t ti = env.num_top_asms++;
        env.top_asm_offs[ti] = aoff;
        env.top_asm_lens[ti] = w;
    } else {
        uint32_t lo = env.top_asm_offs[63], ll = env.top_asm_lens[63];
        if (lo + ll + 1u == aoff) {
            env.asm_text[lo + ll] = '\n';            // the NUL between the two texts
            env.top_asm_lens[63] = (aoff + w) - lo;
        } else {
            tu_diag(env, TUD_TOP_ASM);
        }
    }
    env.has_real_asm = 1;
}

__device__ inline uint32_t tu_alloc_synth(TuEnv& env, uint32_t bytes) {
    if (!env.synth_names || bytes == 0) return UINT32_MAX;
    uint32_t off = env.single_threaded ? (env.synth_used += bytes, env.synth_used - bytes)
                                       : atomicAdd(&env.synth_used, bytes);
    if (off + bytes > env.synth_cap) return UINT32_MAX;
    return off;
}

// Register or find custom ELF section (__attribute__((section("...")))) -> returns SymSection (1..4 or >=5)
__device__ inline uint8_t tu_get_or_add_custom_sec(
    TuEnv& env, const char* src, uint32_t name_off, uint32_t name_len,
    bool is_exec, bool is_const, bool is_nobits, uint32_t align)
{
    if (name_len == 0) return is_exec ? SEC_TEXT : (is_nobits ? SEC_BSS : SEC_DATA);
    const char* nm = tu_str_ptr(env, src, name_off);
    if (name_len == 5 && dev_streq_cstr(nm, 5, ".text")) return SEC_TEXT;
    if (name_len == 7 && dev_streq_cstr(nm, 7, ".rodata")) return SEC_RODATA;
    if (name_len == 5 && dev_streq_cstr(nm, 5, ".data")) return SEC_DATA;
    if (name_len == 4 && dev_streq_cstr(nm, 4, ".bss")) return SEC_BSS;
    if (!env.custom_secs || env.max_custom_secs == 0) return is_exec ? SEC_TEXT : SEC_DATA;

    uint64_t h = fnv1a_hash(nm, name_len);
    // Determine write flag: writable unless exec or const-without-.data-prefix
    bool force_write = (name_len >= 5 && dev_streq_cstr(nm, 5, ".data")) ||
                       (name_len >= 4 && dev_streq_cstr(nm, 4, ".bss")) ||
                       (name_len >= 10 && dev_streq_cstr(nm, 10, ".init.data")) ||
                       (name_len >= 11 && dev_streq_cstr(nm, 11, ".init.setup")) ||
                       (name_len >= 8 && dev_streq_cstr(nm, 8, ".discard"));
    bool force_nobits = is_nobits && (name_len >= 4 && dev_streq_cstr(nm, 4, ".bss"));
    bool want_write = !is_exec && (force_write || !is_const);

    // Several threads may name a section for the first time at once, and nobody may wait for another thread here. So the name's hash alone claims an
    // entry, and every caller contributes to all the other fields, in any order, with the same result. Entries start as zeros (custom_secs is cleared).
    if (h == 0u) h = 1u;
    for (uint32_t i = 0; i < env.max_custom_secs; i++) {
        CustomSecRec& cs = env.custom_secs[i];
        uint64_t was = GPUCC_VLOAD(&cs.name_hash);
        if (was == 0u) {
            was = atomicCAS((unsigned long long*)&cs.name_hash, 0ull, (unsigned long long)h);
            if (was == 0u) { if (!env.single_threaded) cs.late = 1; was = h; }
        }
        if (was != h) continue;
        cs.name_len = name_len;
        for (uint32_t at = GPUCC_VLOAD(&cs.name_off); at == 0u || name_off < at; ) {       // the first place in the source
            const uint32_t seen = atomicCAS(&cs.name_off, at, name_off);
            if (seen == at) break;
            at = seen;
        }
        if (is_exec) cs.is_exec = 1;
        if (want_write) cs.is_write = 1;
        if (!force_nobits) cs.has_bytes = 1;
        const uint32_t al = align ? align : 1u;
        if (GPUCC_VLOAD(&cs.align) < al) atomicMax(&cs.align, al);
        if (GPUCC_VLOAD(&env.num_custom_secs) < i + 1u) atomicMax(&env.num_custom_secs, i + 1u);
        return (uint8_t)(SEC_FIRST_CUSTOM + i);
    }
    atomicMax(&env.num_custom_secs, env.max_custom_secs + 1u);      // (reported as a limit)
    return is_exec ? SEC_TEXT : SEC_DATA;
}

// Structural type compatibility check (for C11 _Generic and __builtin_types_compatible_p)
__device__ inline bool ty_are_compatible(const TuEnv& env, uint32_t t1, uint32_t t2, int depth = 0) {
    if (t1 == t2) return true;
    if (depth > 32 || t1 >= env.max_types || t2 >= env.max_types) return false;
    const TypeRec& a = env.types[t1];
    const TypeRec& b = env.types[t2];
    if ((a.kind == TY_ENUM) != (b.kind == TY_ENUM)) {      // with the integer type of its size
        const TypeRec& e = a.kind == TY_ENUM ? a : b; const uint8_t k = a.kind == TY_ENUM ? b.kind : a.kind;
        if (k == (e.size == 1u ? (e.is_unsigned ? TY_U8 : TY_I8) : e.size == 2u ? (e.is_unsigned ? TY_U16 : TY_I16) : e.size == 4u ? (e.is_unsigned ? TY_U32 : TY_I32) : (e.is_unsigned ? TY_U64 : TY_I64))) return true;
    }
    if (a.kind != b.kind || ty_bf_prec(a) != ty_bf_prec(b)) return false;
    if (a.kind == TY_PTR && a.size != b.size && depth > 0) return false;   // (at the top the mark is like a qualifier)
    if (a.kind == TY_PTR) return ty_are_compatible(env, a.base, b.base, depth + 1);
    if (a.kind == TY_ARRAY) {
        if (a.is_complete && b.is_complete && a.array_len != b.array_len) return false;
        return ty_are_compatible(env, a.base, b.base, depth + 1);
    }
    if (a.kind == TY_STRUCT || a.kind == TY_UNION) return t1 == t2;
    if (a.kind == TY_FUNC) return ty_are_compatible(env, a.base, b.base, depth + 1) && a.members_count == b.members_count;
    return a.size == b.size && a.is_unsigned == b.is_unsigned;
}
