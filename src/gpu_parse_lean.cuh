#pragma once
#include "common.cuh"
#include "gpu_types.cuh"
#include "gpu_ir.cuh"

// ============================================================
// Ultra-Lean L1I-Resident Bulk Function Parser (32+ warps/SM!)
// ============================================================
// 32-lane warp-cooperative pre-filter instantly skips unsupported tokens in ~8 cycles,
// then compiles simple/medium C99 & Linux functions (<= 768 tokens, <= 12 params/args)
// at 32+ warps/SM with ZERO ABI call-spill overhead in the hot loop.
// On ANY unsupported construct it sets `bail = true` with ZERO side effects!

static constexpr uint32_t LEAN_MAX_IR_OPS  = 3072u;
static constexpr uint32_t LEAN_MAX_LOCALS  = 96u;
static constexpr uint32_t LEAN_MAX_SCOPES  = 24u;
static constexpr uint32_t LEAN_MAX_PATCHES = 64u;
static constexpr uint32_t LEAN_MAX_LOOPS   = 12u;
static constexpr uint32_t LEAN_MAX_LABELS  = 24u;
static constexpr uint32_t LEAN_MAX_GOTOS   = 48u;
static constexpr uint32_t LEAN_MAX_TOKS    = 2048u;
static constexpr uint32_t LEAN_MAX_ARGS    = 12u;
static constexpr uint32_t LEAN_MAX_CASES   = 96u;

struct LeanType {
    uint32_t tid;
    uint8_t  ptr;
};

struct LeanVal {
    LeanType ty;
    bool     is_lval;
    int32_t  local_slot;
};

struct LeanLocal {
    uint64_t nh;
    LeanType ty;
    int32_t  rbp_off;
    uint32_t alloc_sz;
    uint8_t  is_arr;
};

struct LeanLoop {
    uint32_t brk_s;
    uint32_t cnt_s;
    uint8_t  is_sw;
};

struct LeanCase {
    int64_t  val;
    uint32_t pos;
};

struct LeanSymCache {
    uint64_t nh;
    uint32_t epoch;
    int32_t  sid;
};

struct LeanFieldCache {
    uint64_t key;
    uint32_t epoch;
    uint32_t type_id;
    uint32_t off;
    uint32_t pad;
};

// Flat VRAM per-worker buffer: ZERO local-memory stack arrays -> 32x less L1D/L2 traffic!
struct LeanWarpBuf {
    IrOp           ops[LEAN_MAX_IR_OPS];
    LeanLocal      locs[LEAN_MAX_LOCALS];
    int8_t         local_hash[64];
    int8_t         loc_next[LEAN_MAX_LOCALS];
    LeanSymCache   sym_cache[32];
    LeanFieldCache field_cache[32];
    uint32_t       cache_epoch;
    uint32_t       sbase[LEAN_MAX_SCOPES];
    uint32_t       ret_p[LEAN_MAX_PATCHES];
    uint32_t       brk_p[LEAN_MAX_PATCHES];
    uint32_t       cnt_p[LEAN_MAX_PATCHES];
    LeanLoop       loops[LEAN_MAX_LOOPS];
    uint64_t       lbl_nh[LEAN_MAX_LABELS];
    uint32_t       lbl_pos[LEAN_MAX_LABELS];
    uint64_t       goto_nh[LEAN_MAX_GOTOS];
    uint32_t       goto_ir[LEAN_MAX_GOTOS];
    LeanCase       sw_cases[LEAN_MAX_CASES];
};

struct LeanCompiler {
    const uint8_t*  kinds;
    const uint32_t* offs;
    const uint32_t* lens;
    const uint64_t* vals;
    const uint16_t* flags;
    const uint32_t* match;
    const char*     src;
    const char*     wave_src;
    uint32_t        pos;
    uint32_t        end;

    TuEnv*          env;
    LeanWarpBuf*    wb;
    uint32_t        func_sym_id;
    X64IrRec        a;
    LeanType        ret_ty;
    int32_t         frame_used;
    uint32_t        rt_ops;
    bool            is_kern;
    bool            in_switch;
    bool            bail;
    uint8_t         bail_reason;

    uint32_t        nloc;
    uint32_t        sdep;
    uint32_t        nret;
    uint32_t        nbrk;
    uint32_t        ncnt;
    uint32_t        ldep;
    uint32_t        nlbl;
    uint32_t        ngoto;
    uint32_t        nsw_cases;
    int32_t         sw_def_pos;

    __device__ __forceinline__ void fail(uint8_t r = 1u) {
        if (!bail) bail_reason = r;
        bail = true;
    }

    __device__ __forceinline__ uint8_t kind(uint32_t off = 0u) const {
        uint32_t p = pos + off;
        return (p < end) ? __ldg(kinds + p) : TK_EOF;
    }

    __device__ __forceinline__ bool match_tk(uint8_t k) {
        if (kind() == k) { pos++; return true; }
        return false;
    }

    __device__ __forceinline__ void expect(uint8_t k) {
        if (kind() == k) pos++;
        else fail(2u);
    }

    __device__ __forceinline__ int32_t alloc_stack(uint32_t sz, uint32_t al = 8u) {
        if (al < 8u) al = 8u;
        if (sz == 0u) sz = 8u;
        frame_used = (int32_t)(((uint32_t)frame_used + sz + al - 1u) & ~(al - 1u));
        return -frame_used;
    }

    __device__ __forceinline__ LeanType norm_tid(uint32_t tid) {
        uint8_t p = 0u;
        while (tid < env->max_types && env->types[tid].kind == TY_PTR && p < 4u) {
            if (env->types[tid].addr_space != 0 || ty_is_atomic(env->types[tid])) { fail(3u); return {TID_I32, 0}; }
            tid = env->types[tid].base;
            p++;
        }
        if (tid >= env->max_types || env->types[tid].addr_space != 0 || ty_is_atomic(env->types[tid])) { fail(3u); return {TID_I32, 0}; }
        return {tid, p};
    }

    __device__ __forceinline__ bool is_scalar(LeanType t) const {
        if (t.ptr > 0u) return true;
        uint8_t k = env->types[t.tid].kind;
        return (k >= TY_BOOL && k <= TY_U64) || k == TY_ENUM;
    }

    __device__ __forceinline__ bool is_int(LeanType t) const {
        if (t.ptr > 0u) return false;
        uint8_t k = env->types[t.tid].kind;
        return (k >= TY_BOOL && k <= TY_U64) || k == TY_ENUM;
    }

    __device__ __forceinline__ uint32_t type_size(LeanType t) const {
        return (t.ptr > 0u) ? 8u : env->types[t.tid].size;
    }

    __device__ __forceinline__ bool is_unsigned(LeanType t) const {
        return (t.ptr > 0u) ? true : (env->types[t.tid].is_unsigned != 0);
    }

    __device__ __forceinline__ uint32_t elem_size(LeanType t) {
        if (t.ptr > 1u) return 8u;
        if (t.ptr == 1u) {
            uint32_t sz = env->types[t.tid].size;
            if (sz == 0u) { fail(4u); return 1u; }
            return sz;
        }
        fail(4u);
        return 1u;
    }

    __device__ __forceinline__ LeanType int_promote(LeanType t) const {
        if (t.ptr > 0u) return t;
        const TypeRec& tr = env->types[t.tid];
        return tr.kind == TY_ENUM ? LeanType{ty_enum_int(tr), 0} : tr.size < 4u ? LeanType{TID_I32, 0} : t;
    }

    __device__ __forceinline__ LeanType usual_arith(LeanType a_t, LeanType b_t) const {
        a_t = int_promote(a_t);
        b_t = int_promote(b_t);
        uint32_t sa = env->types[a_t.tid].size;
        uint32_t sb = env->types[b_t.tid].size;
        bool ua = env->types[a_t.tid].is_unsigned != 0;
        bool ub = env->types[b_t.tid].is_unsigned != 0;
        if (sa == 8u || sb == 8u) return ((sa == 8u && ua) || (sb == 8u && ub)) ? LeanType{TID_U64, 0} : LeanType{TID_I64, 0};
        return (ua || ub) ? LeanType{TID_U32, 0} : LeanType{TID_I32, 0};
    }

    __device__ __forceinline__ int32_t find_local_nh(uint64_t nh) const {
        int32_t idx = (int32_t)wb->local_hash[nh & 63u];
        while (idx >= 0) {
            if (wb->locs[idx].nh == nh) return idx;
            idx = (int32_t)wb->loc_next[idx];
        }
        return -1;
    }

    __device__ __forceinline__ void add_local_lean(uint64_t nh, LeanType ty, int32_t slot, uint32_t alloc_sz, uint8_t is_arr) {
        uint32_t idx = nloc++;
        wb->locs[idx] = {nh, ty, slot, alloc_sz, is_arr};
        uint32_t b = (uint32_t)(nh & 63u);
        wb->loc_next[idx] = wb->local_hash[b];
        wb->local_hash[b] = (int8_t)idx;
    }

    __device__ __forceinline__ void pop_locals_lean(uint32_t target_nloc) {
        for (int32_t i = (int32_t)nloc - 1; i >= (int32_t)target_nloc; i--) {
            wb->local_hash[wb->locs[i].nh & 63u] = wb->loc_next[i];
        }
        nloc = target_nloc;
    }

    __device__ __forceinline__ int32_t find_sym_cached(uint64_t nh, const char* nm, uint32_t nl) const {
        uint32_t ep = wb->cache_epoch;
        LeanSymCache& sc = wb->sym_cache[nh & 31u];
        if (sc.epoch == ep && sc.nh == nh) return sc.sid;
        int32_t sid = tu_find_sym_ro(*env, wave_src, env->sym_hash, nh, nm, nl);
        sc.nh = nh; sc.epoch = ep; sc.sid = sid;
        return sid;
    }

    __device__ __forceinline__ bool find_field_cached(
        uint32_t stid, uint64_t nh, const char* nm, uint32_t nl, uint32_t& out_tid, uint32_t& out_off) const
    {
        uint32_t ep = wb->cache_epoch;
        uint64_t key = nh ^ ((uint64_t)stid * 0x9E3779B97F4A7C15ULL);
        LeanFieldCache& fc = wb->field_cache[key & 31u];
        if (fc.epoch == ep && fc.key == key) {
            out_tid = fc.type_id;
            out_off = fc.off;
            return true;
        }
        FieldRec f{}; uint32_t ex = 0u;
        if (!tu_find_field(*env, wave_src, stid, nh, nm, nl, f, ex) ||
            f.bit_width != 0 || f.type_id >= env->max_types || ty_is_atomic(env->types[f.type_id])) return false;
        out_tid = f.type_id;
        out_off = f.offset + ex;
        fc.key = key; fc.epoch = ep; fc.type_id = out_tid; fc.off = out_off;
        return true;
    }

    __device__ __forceinline__ void skip_attrs() {
        while (kind() == TK_ATTRIBUTE) {
            pos++;
            if (kind() == TK_LPAREN) {
                int pd = 1; pos++;
                while (pos < end && pd > 0) {
                    uint8_t tk = kind();
                    if (tk == TK_LPAREN) pd++;
                    else if (tk == TK_RPAREN) pd--;
                    else if (tk == TK_IDENT && (__ldg(vals + pos) == decl_fnv1a_cstr("aligned") || __ldg(vals + pos) == decl_fnv1a_cstr("__aligned__"))) fail(6u);   // (see over_aligned in the full code generator)
                    pos++;
                }
            }
        }
    }

    __device__ __forceinline__ void emit_sym_addr(uint8_t reg, uint32_t sid) {
        const SymRec& s = env->syms[sid];
        if (is_kern) {
            a.mov_sym_32s(reg, sid);
        } else if (!sym_via_got(*env, s)) {
            a.lea_rip_reloc(reg, sid, 0, REL_SYM);
        } else {
            a.mov_rip_got(reg, sid);
        }
        if (is_kern || sym_shared(s)) a.mark_shared();
    }

    __device__ __forceinline__ void emit_load(LeanType t, uint8_t base, int32_t disp) {
        if (t.ptr > 0u) { a.mov_rm64(RAX, base, disp); return; }
        const TypeRec& tr = env->types[t.tid];
        if (tr.size == 8u) a.mov_rm64(RAX, base, disp);
        else if (tr.size == 4u) { if (tr.is_unsigned) a.mov_rm32(RAX, base, disp); else a.movsxd_rm(RAX, base, disp); }
        else if (tr.size == 2u) { if (tr.is_unsigned) a.movzx_rm16(RAX, base, disp); else a.movsx_rm16(RAX, base, disp); }
        else if (tr.size == 1u) { if (tr.is_unsigned || tr.kind == TY_BOOL) a.movzx_rm8(RAX, base, disp); else a.movsx_rm8(RAX, base, disp); }
        else fail(5u);
    }

    __device__ __forceinline__ void emit_store(LeanType t, uint8_t base, int32_t disp) {
        if (t.ptr > 0u) { a.mov_mr64(base, disp, RAX); return; }
        const TypeRec& tr = env->types[t.tid];
        if (tr.size == 8u) a.mov_mr64(base, disp, RAX);
        else if (tr.size == 4u) a.mov_mr32(base, disp, RAX);
        else if (tr.size == 2u) a.mov_mr16(base, disp, RAX);
        else if (tr.size == 1u) a.mov_mr8(base, disp, RAX);
        else fail(5u);
    }

    __device__ __forceinline__ void emit_cast(LeanType from, LeanType to) {
        if (from.ptr == to.ptr && from.tid == to.tid) return;
        if (to.ptr > 0u) {
            if (from.ptr == 0u && !env->types[from.tid].is_unsigned && env->types[from.tid].size == 4u) a.movsxd_rr(RAX, RAX);
            return;
        }
        const TypeRec& dt = env->types[to.tid];
        if (dt.kind == TY_VOID) return;
        if (dt.kind == TY_BOOL) { a.test_rr64(RAX, RAX); a.setcc(CC_NE, RAX); return; }
        if (dt.size == 1u) { if (dt.is_unsigned) a.movzx_rr8(RAX, RAX); else a.movsx_rr8(RAX, RAX); }
        else if (dt.size == 2u) { if (dt.is_unsigned) a.movzx_rr16(RAX, RAX); else a.movsx_rr16(RAX, RAX); }
        else if (dt.size == 4u) { if (dt.is_unsigned) a.mov_rr32(RAX, RAX); else a.movsxd_rr(RAX, RAX); }
        else if (dt.size == 8u && from.ptr == 0u && !env->types[from.tid].is_unsigned && env->types[from.tid].size == 4u) a.movsxd_rr(RAX, RAX);
    }

    __device__ __forceinline__ uint32_t emit_branch_cond(LeanType t, bool jump_if_zero) {
        if (t.ptr == 0u && env->types[t.tid].size <= 4u) a.test_rr32(RAX, RAX);
        else a.test_rr64(RAX, RAX);
        return a.jcc_rel32(jump_if_zero ? CC_E : CC_NE);
    }

    __device__ __forceinline__ bool is_type_start() const {
        uint8_t k = kind();
        if (k == TK_CONST || k == TK_VOLATILE || k == TK_RESTRICT || k == TK_REGISTER ||
            k == TK_VOID || k == TK_BOOL || k == TK_CHAR_KW || k == TK_SHORT ||
            k == TK_INT_KW || k == TK_LONG || k == TK_SIGNED || k == TK_UNSIGNED ||
            k == TK_STRUCT || k == TK_UNION || k == TK_ENUM || k == TK_ATTRIBUTE) return true;
        if (k == TK_IDENT) {
            uint64_t h = __ldg(vals + pos);
            if (find_local_nh(h) >= 0) return false;
            int32_t sid = find_sym_cached(h, src + __ldg(offs + pos), __ldg(lens + pos));
            return (sid >= 0 && env->syms[sid].kind == SYM_TYPEDEF);
        }
        return false;
    }

    // Parse base type specifiers (WITHOUT consuming trailing `*` when consume_stars == false!)
    __device__ __noinline__ LeanType parse_base_type(bool consume_stars) {
        bool has_s = false, has_u = false, has_c = false, has_sh = false, has_i = false, has_v = false, has_b = false;
        int nlong = 0;
        LeanType ty{TID_I32, 0};
        bool got_explicit = false;
        while (pos < end) {
            uint8_t k = kind();
            if (k == TK_CONST || k == TK_VOLATILE || k == TK_RESTRICT || k == TK_REGISTER || k == TK_INLINE) { pos++; continue; }
            if (k == TK_ATTRIBUTE) { skip_attrs(); continue; }
            if (k == TK_ENUM && !got_explicit) {
                pos++;
                if (kind() != TK_IDENT) { fail(6u); return ty; }
                uint64_t th = __ldg(vals + pos);
                int32_t tsid = tu_find_sym_ro(*env, wave_src, env->tag_hash, th, src + __ldg(offs + pos), __ldg(lens + pos));
                pos++;
                if (kind() == TK_LBRACE) { fail(6u); return ty; }
                ty = (tsid >= 0 && env->syms[tsid].type_id < env->max_types) ? norm_tid(env->syms[tsid].type_id) : LeanType{TID_I32, 0};
                got_explicit = true;
                continue;
            }
            if (k == TK_SIGNED)   { has_s = true; pos++; continue; }
            if (k == TK_UNSIGNED) { has_u = true; pos++; continue; }
            if (k == TK_CHAR_KW)  { has_c = true; pos++; continue; }
            if (k == TK_SHORT)    { has_sh = true; pos++; continue; }
            if (k == TK_INT_KW)   { has_i = true; pos++; continue; }
            if (k == TK_LONG)     { nlong++; pos++; continue; }
            if (k == TK_VOID)     { has_v = true; pos++; continue; }
            if (k == TK_BOOL)     { has_b = true; pos++; continue; }
            if ((k == TK_STRUCT || k == TK_UNION) && !got_explicit) {
                pos++;
                if (kind() != TK_IDENT) { fail(6u); return ty; }
                uint64_t th = __ldg(vals + pos);
                int32_t tsid = tu_find_sym_ro(*env, wave_src, env->tag_hash, th, src + __ldg(offs + pos), __ldg(lens + pos));
                if (tsid < 0 || env->syms[tsid].type_id >= env->max_types) { fail(6u); return ty; }
                uint32_t tid = env->syms[tsid].type_id;
                pos++;
                if (kind() == TK_LBRACE) { fail(6u); return ty; }
                ty = {tid, 0};
                got_explicit = true;
                continue;
            }
            if (k == TK_IDENT && !got_explicit && !has_s && !has_u && !has_c && !has_sh && !has_i && !has_v && !has_b && nlong == 0) {
                uint64_t h = __ldg(vals + pos);
                if (find_local_nh(h) >= 0) break;
                int32_t sid = find_sym_cached(h, src + __ldg(offs + pos), __ldg(lens + pos));
                if (sid >= 0 && env->syms[sid].kind == SYM_TYPEDEF) {
                    ty = norm_tid(env->syms[sid].type_id);
                    got_explicit = true;
                    pos++;
                    continue;
                }
            }
            break;
        }
        if (!got_explicit) {
            if (has_v) ty = {TID_VOID, 0};
            else if (has_b) ty = {TID_BOOL, 0};
            else if (has_c) {
                bool uc = has_u || (!has_s && (env->compile_flags & CF_UNSIGNED_CHAR));
                ty = {uc ? TID_U8 : TID_I8, 0};
            } else if (has_sh) ty = {has_u ? TID_U16 : TID_I16, 0};
            else if (nlong >= 1) ty = {has_u ? TID_U64 : TID_I64, 0};
            else if (has_u || has_s || has_i) ty = {has_u ? TID_U32 : TID_I32, 0};
            else { fail(6u); return ty; }
        }
        if (consume_stars) {
            while (pos < end && kind() == TK_STAR) {
                pos++;
                ty.ptr++;
                while (kind() == TK_CONST || kind() == TK_VOLATILE || kind() == TK_RESTRICT) pos++;
            }
            if (ty.ptr > 4u) fail(6u);
        }
        return ty;
    }

    __device__ __forceinline__ int binop_prec(uint8_t op) const {
        switch (op) {
            case TK_LOR:  return 1;
            case TK_LAND: return 2;
            case TK_PIPE: return 3;
            case TK_CARET: return 4;
            case TK_AMP:  return 5;
            case TK_EQ: case TK_NE: return 6;
            case TK_LT: case TK_LE: case TK_GT: case TK_GE: return 7;
            case TK_SHL: case TK_SHR: return 8;
            case TK_PLUS: case TK_MINUS: return 9;
            case TK_STAR: case TK_SLASH: case TK_PERCENT: return 10;
            default: return 0;
        }
    }

    __device__ __forceinline__ uint32_t lit_tid(uint64_t val, uint16_t fl) const {
        bool is_u = (fl & 1u) != 0;
        bool is_l = (fl & 6u) != 0;
        if (is_l) return is_u ? TID_U64 : TID_I64;
        if (is_u) return (val > 0xFFFFFFFFULL) ? TID_U64 : TID_U32;
        if (val <= 0x7FFFFFFFULL) return TID_I32;
        if (val <= 0xFFFFFFFFULL && (fl & 8u)) return TID_U32;
        return (val > 0x7FFFFFFFFFFFFFFFULL) ? TID_U64 : TID_I64;
    }

    __device__ __forceinline__ void lval_to_addr(const LeanVal& v, uint32_t ir_before) {
        if (!is_scalar(v.ty)) return;
        if (v.local_slot != 0) {
            a.pos = ir_before;
            a.lea(RAX, RBP, v.local_slot, type_size(v.ty));
        } else {
            if (!a.try_pop_rax_load(ir_before)) fail(7u);
        }
    }

    __device__ LeanVal gen_addr(int depth) {
        if (bail || depth > 24 || a.pos + 64u >= a.cap) { fail(8u); return {{TID_I32, 0}, false, 0}; }
        uint32_t ir0 = a.pos;
        LeanVal v = gen_unary(depth + 1);
        if (bail || !v.is_lval) { fail(7u); return v; }
        lval_to_addr(v, ir0);
        return v;
    }

    __device__ __noinline__ LeanVal gen_call_common(uint32_t fn_tid, uint32_t direct_sid, int depth) {
        if (fn_tid >= env->max_types) { fail(11u); return {{TID_I32, 0}, false, 0}; }
        const TypeRec& ft = env->types[fn_tid];
        if (ft.kind != TY_FUNC || ft.members_count > LEAN_MAX_ARGS) { fail(11u); return {{TID_I32, 0}, false, 0}; }
        LeanType rty = norm_tid(ft.base);
        if (rty.ptr == 0u && env->types[rty.tid].kind != TY_VOID && !is_scalar(rty)) { fail(11u); return {{TID_I32, 0}, false, 0}; }

        int32_t fn_slot = 0;
        if (direct_sid == UINT32_MAX) {
            fn_slot = alloc_stack(8u, 8u);
            a.mov_mr64(RBP, fn_slot, RAX);
        }

        expect(TK_LPAREN);
        int32_t arg_slots[LEAN_MAX_ARGS];
        int nargs = 0;
        while (pos < end && kind() != TK_RPAREN && !bail) {
            if (nargs >= (int)LEAN_MAX_ARGS) { fail(11u); return {{TID_I32, 0}, false, 0}; }
            LeanVal av = gen_assign(depth + 1);
            if (bail || !is_scalar(av.ty)) { fail(11u); return {{TID_I32, 0}, false, 0}; }
            if ((uint32_t)nargs < ft.members_count && ft.members_start + (uint32_t)nargs < env->max_params) {
                LeanType pty = norm_tid(env->params[ft.members_start + (uint32_t)nargs].type_id);
                if (!is_scalar(pty)) { fail(11u); return {{TID_I32, 0}, false, 0}; }
                emit_cast(av.ty, pty);
            } else if (ft.is_variadic && av.ty.ptr == 0u && env->types[av.ty.tid].size < 4u) {
                emit_cast(av.ty, {TID_I32, 0});
            }
            arg_slots[nargs] = alloc_stack(8u, 8u);
            a.mov_mr64(RBP, arg_slots[nargs], RAX);
            nargs++;
            if (!match_tk(TK_COMMA)) break;
        }
        expect(TK_RPAREN);
        if (bail || (!ft.is_variadic && (uint32_t)nargs != ft.members_count) ||
            (ft.is_variadic && (uint32_t)nargs < ft.members_count)) {
            fail(11u);
            return {rty, false, 0};
        }

        static const uint8_t GP_REGS[6] = {RDI, RSI, RDX, RCX, R8, R9};
        int nstk = (nargs > 6) ? (nargs - 6) : 0;
        int stk_bytes = ((nstk * 8) + 15) & ~15;
        a.mov_rr64(R11, RSP);
        a.sub_ri64(RSP, 16);
        a.and_ri64(RSP, -16);
        a.mov_mr64(RSP, 0, R11);
        if (stk_bytes > 0) {
            a.sub_ri64(RSP, stk_bytes);
            for (int i = 0; i < nstk; i++) {
                a.mov_rm64(RAX, RBP, arg_slots[6 + i]);
                a.mov_mr64(RSP, i * 8, RAX);
            }
        }
        int ngp = (nargs < 6) ? nargs : 6;
        for (int i = 0; i < ngp; i++) a.mov_rm64(GP_REGS[i], RBP, arg_slots[i]);
        if (ft.is_variadic) a.xor_rr32(RAX, RAX);
        if (direct_sid != UINT32_MAX) {
            a.call_sym(direct_sid);
        } else {
            a.mov_rm64(R11, RBP, fn_slot);
            a.call_r64(R11);
        }
        if (stk_bytes > 0) a.add_ri64(RSP, stk_bytes);
        a.mov_rm64(RSP, RSP, 0);
        if (rty.ptr == 0u && env->types[rty.tid].kind != TY_VOID) {
            const TypeRec& rt = env->types[rty.tid];
            if (rt.size == 1u) { if (rt.is_unsigned || rt.kind == TY_BOOL) a.movzx_rr8(RAX, RAX); else a.movsx_rr8(RAX, RAX); }
            else if (rt.size == 2u) { if (rt.is_unsigned) a.movzx_rr16(RAX, RAX); else a.movsx_rr16(RAX, RAX); }
            else if (rt.size == 4u) { if (rt.is_unsigned) a.mov_rr32(RAX, RAX); else a.movsxd_rr(RAX, RAX); }
        }
        return {rty, false, 0};
    }

    __device__ __noinline__ uint32_t emit_str_rodata() {
        uint32_t p0 = pos;
        uint32_t total = 0u;
        while (pos < end && kind() == TK_STR) {
            if (__ldg(flags + pos) & TF_WIDE) { fail(9u); return 0u; }
            const char* s = src + __ldg(offs + pos);
            uint32_t l = __ldg(lens + pos);
            uint32_t i = 1u, e = (l > 0u) ? (l - 1u) : 0u;
            while (i < e) {
                if (s[i] == '\\') { i++; (void)decode_escape_char(s, i, e); }
                else i++;
                total++;
            }
            pos++;
        }
        uint32_t roff = tu_alloc_rodata(*env, total + 1u, 1u);
        if (roff + total + 1u > env->rodata_cap) { fail(8u); return 0u; }
        uint32_t w = 0u;
        uint32_t p = p0;
        while (p < pos) {
            const char* s = src + __ldg(offs + p);
            uint32_t l = __ldg(lens + p);
            uint32_t i = 1u, e = (l > 0u) ? (l - 1u) : 0u;
            while (i < e) {
                int ch = (s[i] == '\\') ? (i++, decode_escape_char(s, i, e)) : (unsigned char)s[i++];
                env->rodata[roff + w++] = (uint8_t)ch;
            }
            p++;
        }
        env->rodata[roff + w] = 0u;
        return roff;
    }

    __device__ __forceinline__ bool try_skip_pure_call_args() {
        if (kind() != TK_LPAREN) return false;
        uint32_t q = pos + 1u;
        int pd = 1;
        while (q < end && pd > 0) {
            uint8_t tk = __ldg(kinds + q);
            if (tk == TK_LPAREN) pd++;
            else if (tk == TK_RPAREN) { pd--; if (pd == 0) { pos = q + 1u; return true; } }
            else if (tk == TK_INC || tk == TK_DEC || tk == TK_LBRACE ||
                     (tk >= TK_ASSIGN && tk <= TK_OR_ASSIGN)) return false;
            else if (tk == TK_IDENT && q + 1u < end && __ldg(kinds + q + 1u) == TK_LPAREN) return false;
            q++;
        }
        return false;
    }

    __device__ LeanVal gen_primary(int depth) {
        if (bail || depth > 24 || a.pos + 64u >= a.cap) { fail(8u); return {{TID_I32, 0}, false, 0}; }
        while (kind() == TK_EXTENSION) pos++;
        uint8_t k = kind();
        if (k == TK_INT) {
            uint64_t v = __ldg(vals + pos);
            uint32_t tid = lit_tid(v, __ldg(flags + pos));
            pos++;
            a.mov_ri64(RAX, v);
            return {{tid, 0}, false, 0};
        }
        if (k == TK_CHAR) {
            if (__ldg(flags + pos) & TF_WIDE) { fail(9u); return {{TID_I32, 0}, false, 0}; }      // (L'a', u'a' and U'a' differ in type)
            uint64_t v = __ldg(vals + pos);
            pos++;
            a.mov_ri64(RAX, v);
            return {{TID_I32, 0}, false, 0};
        }
        if (k == TK_STR) {
            uint32_t roff = emit_str_rodata();
            if (bail) return {{TID_I8, 1}, false, 0};
            rt_ops++;
            a.lea_rip_reloc(RAX, roff, 0, REL_RODATA);
            return {{TID_I8, 1}, false, 0};
        }
        if (k == TK_SIZEOF) {
            pos++;
            if (kind() == TK_LPAREN) {
                uint32_t sp = pos;
                pos++;
                if (is_type_start()) {
                    LeanType st = parse_base_type(true);
                    if (!bail && kind() == TK_RPAREN && kind(1) == TK_LBRACE) { fail(9u); return {{TID_U64, 0}, false, 0}; }      // (a compound literal)
                    if (!bail && kind() == TK_RPAREN) {
                        pos++;
                        uint32_t sz = type_size(st);
                        if (sz == 0u) { fail(9u); return {{TID_U64, 0}, false, 0}; }
                        a.mov_ri64(RAX, sz);
                        return {{TID_U64, 0}, false, 0};
                    }
                    bail = false; bail_reason = 0u;
                }
                pos = sp + 1u;
                bool is_deref = match_tk(TK_STAR);
                if (kind() == TK_IDENT && kind(1) == TK_RPAREN) {
                    uint64_t nh = __ldg(vals + pos);
                    uint32_t sz = 0u;
                    int32_t li = find_local_nh(nh);
                    if (li >= 0) {
                        if (is_deref) {
                            if (wb->locs[li].is_arr) sz = type_size(wb->locs[li].ty);
                            else if (wb->locs[li].ty.ptr > 0u) sz = elem_size(wb->locs[li].ty);
                        } else {
                            sz = wb->locs[li].is_arr ? wb->locs[li].alloc_sz : type_size(wb->locs[li].ty);
                        }
                    } else {
                        int32_t sid = tu_find_sym_ro(*env, wave_src, env->sym_hash, nh, src + __ldg(offs + pos), __ldg(lens + pos));
                        if (sid >= 0 && env->syms[sid].kind == SYM_VAR && env->syms[sid].type_id < env->max_types) {
                            const TypeRec& vt = env->types[env->syms[sid].type_id];
                            if (!is_deref) sz = vt.size;
                            else if (vt.kind == TY_PTR && vt.base < env->max_types) sz = env->types[vt.base].size;
                        }
                    }
                    if (!bail && sz > 0u) {
                        pos += 2u;
                        a.mov_ri64(RAX, sz);
                        return {{TID_U64, 0}, false, 0};
                    }
                }
            }
            fail(9u);
            return {{TID_U64, 0}, false, 0};
        }
        if (k == TK_BUILTIN_EXPECT) {
            pos++;
            expect(TK_LPAREN);
            if (bail) return {{TID_I64, 0}, false, 0};
            LeanVal v = gen_assign(depth + 1);
            if (bail) return v;
            expect(TK_COMMA);
            int pd = 0;
            while (pos < end) {
                uint8_t tk = kind();
                if (tk == TK_LPAREN) pd++;
                else if (tk == TK_RPAREN) { if (pd == 0) break; pd--; }
                pos++;
            }
            expect(TK_RPAREN);
            if (v.ty.ptr == 0u && !is_scalar(v.ty)) { fail(9u); return v; }
            emit_cast(v.ty, {TID_I64, 0});
            return {{TID_I64, 0}, false, 0};
        }
        if (k == TK_BUILTIN_UNREACHABLE || k == TK_BUILTIN_TRAP) {
            pos++;
            expect(TK_LPAREN);
            expect(TK_RPAREN);
            a.ud2();
            return {{TID_VOID, 0}, false, 0};
        }
        if (k == TK_LPAREN) {
            pos++;
            if (kind() == TK_LBRACE) { fail(9u); return {{TID_I32, 0}, false, 0}; }
            LeanVal v = gen_expr(depth + 1);
            expect(TK_RPAREN);
            return v;
        }
        if (k == TK_IDENT) {
            uint64_t nh = __ldg(vals + pos);
            uint32_t no = __ldg(offs + pos);
            uint32_t nl = __ldg(lens + pos);
            pos++;
            constexpr uint64_t H_FUNC = decl_fnv1a_cstr("__func__");
            constexpr uint64_t H_FN   = decl_fnv1a_cstr("__FUNCTION__");
            constexpr uint64_t H_PFN  = decl_fnv1a_cstr("__PRETTY_FUNCTION__");
            if ((nh == H_FUNC && nl == 8u) || (nh == H_FN && nl == 12u) || (nh == H_PFN && nl == 19u)) {
                const SymRec& fs = env->syms[func_sym_id];
                const char* fnm_p = tu_str_ptr(*env, wave_src, fs.name_off);
                uint32_t roff = tu_alloc_rodata(*env, fs.name_len + 1u, 1u);
                if (roff + fs.name_len + 1u > env->rodata_cap) { fail(8u); return {{TID_I8, 1}, false, 0}; }
                for (uint32_t i = 0; i < fs.name_len; i++) env->rodata[roff + i] = (uint8_t)fnm_p[i];
                env->rodata[roff + fs.name_len] = 0u;
                rt_ops++;
                a.lea_rip_reloc(RAX, roff, 0, REL_RODATA);
                return {{TID_I8, 1}, false, 0};
            }
            int32_t li = find_local_nh(nh);
            if (li >= 0) {
                rt_ops++;
                const LeanLocal& lv = wb->locs[li];
                if (lv.is_arr) {
                    a.lea(RAX, RBP, lv.rbp_off, lv.alloc_sz);
                    LeanType dt = lv.ty;
                    dt.ptr++;
                    return {dt, false, 0};
                }
                if (!is_scalar(lv.ty)) {
                    a.lea(RAX, RBP, lv.rbp_off, lv.alloc_sz);
                    return {lv.ty, true, 0};
                }
                emit_load(lv.ty, RBP, lv.rbp_off);
                return {lv.ty, true, lv.rbp_off};
            }
            int32_t sid = find_sym_cached(nh, src + no, nl);
            if (sid < 0) { fail(10u); return {{TID_I32, 0}, false, 0}; }
            const SymRec& sr = env->syms[sid];
            if (sr.kind == SYM_ENUMVAL) {
                a.mov_ri64(RAX, (uint64_t)sr.val);
                return {{sr.type_id, 0}, false, 0};
            }
            if (sr.kind == SYM_VAR) {
                rt_ops++;
                if (sr.type_id >= env->max_types) { fail(10u); return {{TID_I32, 0}, false, 0}; }
                const TypeRec& vt = env->types[sr.type_id];
                if (vt.addr_space != 0) { fail(10u); return {{TID_I32, 0}, false, 0}; }
                emit_sym_addr(RAX, (uint32_t)sid);
                if (vt.kind == TY_ARRAY) {
                    LeanType et = norm_tid(vt.base);
                    et.ptr++;
                    return {et, false, 0};
                }
                LeanType lt = norm_tid(sr.type_id);
                if (!is_scalar(lt)) return {lt, true, 0};
                emit_load(lt, RAX, 0);
                return {lt, true, 0};
            }
            if (sr.kind == SYM_FUNC) {
                if (sr.is_inline_asm == 3 && kind() == TK_LPAREN) {
                    if (try_skip_pure_call_args()) return {{TID_VOID, 0}, false, 0};
                    fail(10u); return {{TID_VOID, 0}, false, 0};
                }
                if (sr.is_inline_asm == 2 && kind() == TK_LPAREN) {
                    if (try_skip_pure_call_args()) {
                        uint64_t cv = ((uint64_t)sr.body_end << 32) | (uint64_t)sr.body_start;
                        a.mov_ri64(RAX, cv);
                        uint32_t rtid = (sr.type_id < env->max_types) ? env->types[sr.type_id].base : TID_I32;
                        return {norm_tid(rtid), false, 0};
                    }
                    fail(10u); return {{TID_I32, 0}, false, 0};
                }
                if (sr.is_inline_asm != 0) { fail(10u); return {{TID_I32, 0}, false, 0}; }
                if (kind() == TK_LPAREN) {
                    rt_ops++;
                    return gen_call_common(sr.type_id, (uint32_t)sid, depth + 1);
                }
                rt_ops++;
                emit_sym_addr(RAX, (uint32_t)sid);
                return {{sr.type_id < env->max_types ? sr.type_id : TID_VOID, 1}, false, 0};
            }
            fail(10u);
            return {{TID_I32, 0}, false, 0};
        }
        fail(9u);
        return {{TID_I32, 0}, false, 0};
    }

    __device__ LeanVal gen_postfix(int depth) {
        uint32_t ir0 = a.pos;
        LeanVal v = gen_primary(depth);
        while (!bail && pos < end) {
            uint8_t k = kind();
            if (k == TK_LBRACK) {
                if (v.ty.ptr == 0u) { fail(12u); return v; }
                uint32_t esz = elem_size(v.ty);
                if (bail) return v;
                pos++;
                a.push(RAX);
                LeanVal iv = gen_expr(depth + 1);
                expect(TK_RBRACK);
                if (bail || !is_int(iv.ty)) { fail(12u); return v; }
                if (!is_unsigned(iv.ty) && type_size(iv.ty) < 8u) a.movsxd_rr(RAX, RAX);
                if (esz == 8u) a.shl_i64(RAX, 3);
                else if (esz == 4u) a.shl_i64(RAX, 2);
                else if (esz == 2u) a.shl_i64(RAX, 1);
                else if (esz > 1u) a.imul_rri64(RAX, RAX, (int32_t)esz);
                a.pop(RCX);
                a.add_rr64(RAX, RCX);
                LeanType et = {v.ty.tid, (uint8_t)(v.ty.ptr - 1u)};
                if (et.ptr == 0u && env->types[et.tid].kind == TY_ARRAY) {
                    et = norm_tid(env->types[et.tid].base);
                    et.ptr++;
                    v = {et, false, 0};
                } else if (is_scalar(et)) {
                    ir0 = a.pos;
                    emit_load(et, RAX, 0);
                    v = {et, true, 0};
                } else {
                    v = {et, true, 0};
                }
                continue;
            }
            if (k == TK_ARROW || k == TK_DOT) {
                bool is_arr = (k == TK_ARROW);
                pos++;
                if (kind() != TK_IDENT) { fail(12u); return v; }
                uint32_t stid = UINT32_MAX;
                if (is_arr) {
                    if (v.ty.ptr != 1u) { fail(12u); return v; }
                    stid = v.ty.tid;
                } else {
                    if (v.ty.ptr != 0u || !v.is_lval) { fail(12u); return v; }
                    stid = v.ty.tid;
                }
                if (stid >= env->max_types || !ty_is_agg(env->types[stid])) { fail(12u); return v; }
                uint32_t ftid = 0u, off = 0u;
                if (!find_field_cached(stid, __ldg(vals + pos), src + __ldg(offs + pos), __ldg(lens + pos), ftid, off)) {
                    fail(12u); return v;
                }
                pos++;
                if (off != 0u) a.add_ri64(RAX, (int32_t)off);
                const TypeRec& ft = env->types[ftid];
                if (ft.addr_space != 0) { fail(12u); return v; }
                if (ft.kind == TY_ARRAY) {
                    LeanType et = norm_tid(ft.base);
                    et.ptr++;
                    v = {et, false, 0};
                } else {
                    LeanType flt = norm_tid(ftid);
                    if (is_scalar(flt)) {
                        ir0 = a.pos;
                        emit_load(flt, RAX, 0);
                        v = {flt, true, 0};
                    } else {
                        v = {flt, true, 0};
                    }
                }
                continue;
            }
            if (k == TK_INC || k == TK_DEC) {
                if (!v.is_lval || !is_scalar(v.ty)) { fail(12u); return v; }
                pos++;
                int32_t step = (v.ty.ptr > 0u) ? (int32_t)elem_size(v.ty) : 1;
                if (v.local_slot != 0) {
                    a.mov_rr64(RDX, RAX);
                    if (k == TK_INC) a.add_ri64(RAX, step); else a.sub_ri64(RAX, step);
                    emit_store(v.ty, RBP, v.local_slot);
                    a.mov_rr64(RAX, RDX);
                } else {
                    lval_to_addr(v, ir0);
                    if (bail) return v;
                    a.mov_rr64(RCX, RAX);
                    emit_load(v.ty, RCX, 0);
                    a.mov_rr64(RDX, RAX);
                    if (k == TK_INC) a.add_ri64(RAX, step); else a.sub_ri64(RAX, step);
                    emit_store(v.ty, RCX, 0);
                    a.mov_rr64(RAX, RDX);
                }
                v = {v.ty, false, 0};
                continue;
            }
            if (k == TK_LPAREN) {
                if (v.ty.ptr == 1u && v.ty.tid < env->max_types && env->types[v.ty.tid].kind == TY_FUNC) {
                    rt_ops++;
                    v = gen_call_common(v.ty.tid, UINT32_MAX, depth + 1);
                    ir0 = a.pos;
                    continue;
                }
                fail(11u);
                return v;
            }
            break;
        }
        return v;
    }

    __device__ LeanVal gen_unary(int depth) {
        if (bail || depth > 24 || a.pos + 64u >= a.cap) { fail(8u); return {{TID_I32, 0}, false, 0}; }
        while (kind() == TK_EXTENSION) pos++;
        uint8_t k = kind();
        if (k == TK_LPAREN) {
            uint32_t save_p = pos;
            pos++;
            if (is_type_start()) {
                LeanType ct = parse_base_type(true);
                if (!bail && kind() == TK_RPAREN && (is_scalar(ct) || (ct.ptr == 0u && env->types[ct.tid].kind == TY_VOID))) {
                    pos++;
                    if (kind() == TK_LBRACE) { fail(9u); return {{TID_I32, 0}, false, 0}; }
                    LeanVal v = gen_unary(depth + 1);
                    if (bail) return v;
                    if (!is_scalar(v.ty) && !(ct.ptr == 0u && env->types[ct.tid].kind == TY_VOID)) { fail(9u); return v; }
                    emit_cast(v.ty, ct);
                    return {ct, false, 0};
                }
                bail = false;
                bail_reason = 0u;
            }
            pos = save_p;
        }
        if (k == TK_MINUS || k == TK_PLUS || k == TK_TILDE || k == TK_BANG) {
            pos++;
            LeanVal v = gen_unary(depth + 1);
            if (bail || !is_scalar(v.ty)) { fail(13u); return v; }
            if (k == TK_BANG) {
                if (v.ty.ptr == 0u && type_size(v.ty) <= 4u) a.test_rr32(RAX, RAX);
                else a.test_rr64(RAX, RAX);
                a.setcc(CC_E, RAX);
                return {{TID_I32, 0}, false, 0};
            }
            if (v.ty.ptr > 0u) { fail(13u); return v; }
            LeanType pt = int_promote(v.ty);
            emit_cast(v.ty, pt);
            bool is64 = (type_size(pt) == 8u);
            bool isu  = is_unsigned(pt);
            if (k == TK_MINUS) {
                if (is64) a.neg64(RAX);
                else { a.neg32(RAX); if (!isu) a.movsxd_rr(RAX, RAX); }
            } else if (k == TK_TILDE) {
                if (is64) a.not64(RAX);
                else { a.not32(RAX); if (!isu) a.movsxd_rr(RAX, RAX); }
            }
            return {pt, false, 0};
        }
        if (k == TK_STAR) {
            pos++;
            LeanVal v = gen_unary(depth + 1);
            if (bail || v.ty.ptr == 0u) { fail(13u); return v; }
            LeanType dt = {v.ty.tid, (uint8_t)(v.ty.ptr - 1u)};
            if (dt.ptr == 0u && env->types[dt.tid].kind == TY_ARRAY) {
                dt = norm_tid(env->types[dt.tid].base);
                dt.ptr++;
                return {dt, false, 0};
            }
            if (is_scalar(dt)) emit_load(dt, RAX, 0);
            return {dt, true, 0};
        }
        if (k == TK_AMP) {
            pos++;
            LeanVal v = gen_addr(depth + 1);
            if (bail) return v;
            LeanType pt = {v.ty.tid, (uint8_t)(v.ty.ptr + 1u)};
            return {pt, false, 0};
        }
        if (k == TK_INC || k == TK_DEC) {
            pos++;
            LeanVal v = gen_addr(depth + 1);
            if (bail || !is_scalar(v.ty)) { fail(13u); return v; }
            a.mov_rr64(RCX, RAX);
            emit_load(v.ty, RCX, 0);
            int32_t step = (v.ty.ptr > 0u) ? (int32_t)elem_size(v.ty) : 1;
            if (k == TK_INC) a.add_ri64(RAX, step); else a.sub_ri64(RAX, step);
            emit_store(v.ty, RCX, 0);
            emit_cast(v.ty, v.ty);
            return {v.ty, false, 0};
        }
        return gen_postfix(depth);
    }

    __device__ __noinline__ LeanType emit_binop(uint8_t op, LeanType lt, LeanType rt) {
        if (lt.ptr > 0u || rt.ptr > 0u) {
            if (op >= TK_LT && op <= TK_NE) {
                a.cmp_rr64(RCX, RAX);
                uint8_t cc = (op == TK_EQ) ? CC_E : (op == TK_NE) ? CC_NE :
                             (op == TK_LT) ? CC_B : (op == TK_LE) ? CC_BE :
                             (op == TK_GT) ? CC_A : CC_AE;
                a.setcc(cc, RAX);
                return {TID_I32, 0};
            }
            if (lt.ptr > 0u && rt.ptr == 0u && (op == TK_PLUS || op == TK_MINUS)) {
                uint32_t esz = elem_size(lt);
                if (!is_unsigned(rt) && type_size(rt) < 8u) a.movsxd_rr(RAX, RAX);
                if (esz == 8u) a.shl_i64(RAX, 3);
                else if (esz == 4u) a.shl_i64(RAX, 2);
                else if (esz == 2u) a.shl_i64(RAX, 1);
                else if (esz > 1u) a.imul_rri64(RAX, RAX, (int32_t)esz);
                if (op == TK_PLUS) a.add_rr64(RAX, RCX);
                else { a.sub_rr64(RCX, RAX); a.mov_rr64(RAX, RCX); }
                return lt;
            }
            if (lt.ptr == 0u && rt.ptr > 0u && op == TK_PLUS) {
                uint32_t esz = elem_size(rt);
                if (!is_unsigned(lt) && type_size(lt) < 8u) a.movsxd_rr(RCX, RCX);
                if (esz == 8u) a.shl_i64(RCX, 3);
                else if (esz == 4u) a.shl_i64(RCX, 2);
                else if (esz == 2u) a.shl_i64(RCX, 1);
                else if (esz > 1u) a.imul_rri64(RCX, RCX, (int32_t)esz);
                a.add_rr64(RAX, RCX);
                return rt;
            }
            if (lt.ptr > 0u && rt.ptr > 0u && op == TK_MINUS) {
                uint32_t esz = elem_size(lt);
                a.sub_rr64(RCX, RAX);
                a.mov_rr64(RAX, RCX);
                if (esz > 1u) { a.mov_ri64(RCX, esz); a.cqo(); a.idiv64(RCX); }
                return {TID_I64, 0};
            }
            fail(14u);
            return {TID_I32, 0};
        }
        if (!is_int(lt) || !is_int(rt)) { fail(14u); return {TID_I32, 0}; }
        if (op == TK_SHL || op == TK_SHR) {
            LeanType pt = int_promote(lt);
            a.mov_rr64(RDX, RAX);
            a.mov_rr64(RAX, RCX);
            emit_cast(lt, pt);
            a.mov_rr64(RCX, RDX);
            bool is64 = (type_size(pt) == 8u);
            bool isu  = is_unsigned(pt);
            if (op == TK_SHL) { if (is64) a.shl_cl64(RAX); else a.shl_cl32(RAX); }
            else {
                if (is64) { if (isu) a.shr_cl64(RAX); else a.sar_cl64(RAX); }
                else { if (isu) a.shr_cl32(RAX); else a.sar_cl32(RAX); }
            }
            if (!is64 && !isu) a.movsxd_rr(RAX, RAX);
            return pt;
        }
        LeanType ct = usual_arith(lt, rt);
        bool is64 = (type_size(ct) == 8u);
        bool isu  = is_unsigned(ct);
        if (is64) {
            if (!is_unsigned(lt) && type_size(lt) < 8u) a.movsxd_rr(RCX, RCX);
            if (!is_unsigned(rt) && type_size(rt) < 8u) a.movsxd_rr(RAX, RAX);
        }
        if (op == TK_PLUS) {
            if (is64) a.add_rr64(RAX, RCX); else { a.add_rr32(RAX, RCX); if (!isu) a.movsxd_rr(RAX, RAX); }
            return ct;
        }
        if (op == TK_MINUS) {
            if (is64) { a.sub_rr64(RCX, RAX); a.mov_rr64(RAX, RCX); }
            else { a.sub_rr32(RCX, RAX); a.mov_rr32(RAX, RCX); if (!isu) a.movsxd_rr(RAX, RAX); }
            return ct;
        }
        if (op == TK_STAR) {
            if (is64) a.imul_rr64(RAX, RCX); else { a.imul_rr32(RAX, RCX); if (!isu) a.movsxd_rr(RAX, RAX); }
            return ct;
        }
        if (op == TK_SLASH || op == TK_PERCENT) {
            a.mov_rr64(R8, RAX);
            a.mov_rr64(RAX, RCX);
            if (is64) {
                if (isu) { a.xor_rr32(RDX, RDX); a.div64(R8); }
                else { a.cqo(); a.idiv64(R8); }
            } else {
                if (isu) { a.xor_rr32(RDX, RDX); a.div32(R8); }
                else { a.cdq(); a.idiv32(R8); }
            }
            if (op == TK_PERCENT) a.mov_rr64(RAX, RDX);
            if (!is64 && !isu) a.movsxd_rr(RAX, RAX);
            return ct;
        }
        if (op == TK_AMP) {
            if (is64) a.and_rr64(RAX, RCX); else { a.and_rr32(RAX, RCX); if (!isu) a.movsxd_rr(RAX, RAX); }
            return ct;
        }
        if (op == TK_CARET) {
            if (is64) a.xor_rr64(RAX, RCX); else { a.xor_rr32(RAX, RCX); if (!isu) a.movsxd_rr(RAX, RAX); }
            return ct;
        }
        if (op == TK_PIPE) {
            if (is64) a.or_rr64(RAX, RCX); else { a.or_rr32(RAX, RCX); if (!isu) a.movsxd_rr(RAX, RAX); }
            return ct;
        }
        if (is64) a.cmp_rr64(RCX, RAX); else a.cmp_rr32(RCX, RAX);
        uint8_t cc = (op == TK_EQ) ? CC_E : (op == TK_NE) ? CC_NE :
                     (op == TK_LT) ? (isu ? CC_B : CC_L) :
                     (op == TK_LE) ? (isu ? CC_BE : CC_LE) :
                     (op == TK_GT) ? (isu ? CC_A : CC_G) : (isu ? CC_AE : CC_GE);
        a.setcc(cc, RAX);
        return {TID_I32, 0};
    }

    __device__ LeanVal gen_binop(int min_prec, int depth) {
        if (bail || depth > 24 || a.pos + 64u >= a.cap) { fail(8u); return {{TID_I32, 0}, false, 0}; }
        uint32_t rt0 = rt_ops;
        LeanVal lhs = gen_unary(depth);
        while (!bail && pos < end) {
            uint8_t op = kind();
            int prec = binop_prec(op);
            if (prec == 0 || prec < min_prec) break;
            if (op == TK_LAND || op == TK_LOR) {
                if (rt_ops == rt0) { fail(15u); return lhs; }
                pos++;
                bool is_and = (op == TK_LAND);
                uint32_t j_sc = emit_branch_cond(lhs.ty, is_and);
                LeanVal rhs = gen_binop(prec + 1, depth + 1);
                if (bail) return lhs;
                uint32_t j_sc2 = emit_branch_cond(rhs.ty, is_and);
                a.mov_ri32(RAX, is_and ? 1u : 0u);
                uint32_t j_end = a.jmp_rel32();
                a.patch_branch(j_sc, a.pos);
                a.patch_branch(j_sc2, a.pos);
                a.mov_ri32(RAX, is_and ? 0u : 1u);
                a.patch_branch(j_end, a.pos);
                lhs = {{TID_I32, 0}, false, 0};
                continue;
            }
            pos++;
            a.push(RAX);
            LeanVal rhs = gen_binop(prec + 1, depth + 1);
            if (bail) return lhs;
            a.pop(RCX);
            LeanType rty = emit_binop(op, lhs.ty, rhs.ty);
            lhs = {rty, false, 0};
        }
        return lhs;
    }

    __device__ LeanVal gen_cond(int depth) {
        uint32_t rt0 = rt_ops;
        LeanVal c = gen_binop(1, depth);
        if (bail || kind() != TK_QUEST) return c;
        if (rt_ops == rt0) { fail(15u); return c; }
        pos++;
        if (kind() == TK_COLON) { fail(15u); return c; }
        uint32_t jf = emit_branch_cond(c.ty, true);
        LeanVal tv = gen_expr(depth + 1);
        expect(TK_COLON);
        uint32_t je = a.jmp_rel32();
        a.patch_branch(jf, a.pos);
        LeanVal fv = gen_cond(depth + 1);
        if (bail) return tv;
        LeanType rty = (tv.ty.ptr > 0u) ? tv.ty : (fv.ty.ptr > 0u) ? fv.ty :
                       (env->types[tv.ty.tid].kind == TY_VOID || env->types[fv.ty.tid].kind == TY_VOID) ? LeanType{TID_VOID, 0} :
                       usual_arith(tv.ty, fv.ty);
        if (rty.ptr == 0u && env->types[rty.tid].kind != TY_VOID) emit_cast(fv.ty, rty);
        if (tv.ty.ptr != rty.ptr || tv.ty.tid != rty.tid) {
            uint32_t jskip = a.jmp_rel32();
            a.patch_branch(je, a.pos);
            if (rty.ptr == 0u && env->types[rty.tid].kind != TY_VOID) emit_cast(tv.ty, rty);
            a.patch_branch(jskip, a.pos);
        } else {
            a.patch_branch(je, a.pos);
        }
        return {rty, false, 0};
    }

    __device__ LeanVal gen_assign(int depth) {
        if (bail || depth > 24 || a.pos + 64u >= a.cap) { fail(8u); return {{TID_I32, 0}, false, 0}; }
        uint32_t ir0 = a.pos;
        LeanVal lhs = gen_cond(depth);
        if (bail) return lhs;
        uint8_t op = kind();
        if (op < TK_ASSIGN || op > TK_OR_ASSIGN) return lhs;
        if (!lhs.is_lval || !is_scalar(lhs.ty)) { fail(7u); return lhs; }
        pos++;
        if (lhs.local_slot != 0 && op == TK_ASSIGN) {
            a.pos = ir0;
            LeanVal rhs = gen_assign(depth + 1);
            if (bail || !is_scalar(rhs.ty)) { fail(7u); return lhs; }
            emit_cast(rhs.ty, lhs.ty);
            emit_store(lhs.ty, RBP, lhs.local_slot);
            return {lhs.ty, false, 0};
        }
        lval_to_addr(lhs, ir0);
        if (bail) return lhs;
        a.push(RAX);
        LeanVal rhs = gen_assign(depth + 1);
        if (bail || !is_scalar(rhs.ty)) { fail(7u); return lhs; }
        if (op == TK_ASSIGN) {
            emit_cast(rhs.ty, lhs.ty);
            a.pop(RCX);
            emit_store(lhs.ty, RCX, 0);
        } else {
            uint8_t bop = (op == TK_ADD_ASSIGN) ? TK_PLUS : (op == TK_SUB_ASSIGN) ? TK_MINUS :
                          (op == TK_MUL_ASSIGN) ? TK_STAR : (op == TK_DIV_ASSIGN) ? TK_SLASH :
                          (op == TK_MOD_ASSIGN) ? TK_PERCENT : (op == TK_SHL_ASSIGN) ? TK_SHL :
                          (op == TK_SHR_ASSIGN) ? TK_SHR : (op == TK_AND_ASSIGN) ? TK_AMP :
                          (op == TK_XOR_ASSIGN) ? TK_CARET : TK_PIPE;
            a.mov_rr64(R9, RAX);
            a.mov_rm64(R10, RSP, 0);
            emit_load(lhs.ty, R10, 0);
            a.mov_rr64(RCX, RAX);
            a.mov_rr64(RAX, R9);
            LeanType rt = emit_binop(bop, lhs.ty, rhs.ty);
            emit_cast(rt, lhs.ty);
            a.pop(RCX);
            emit_store(lhs.ty, RCX, 0);
        }
        return {lhs.ty, false, 0};
    }

    __device__ __forceinline__ LeanVal gen_expr(int depth) {
        LeanVal v = gen_assign(depth);
        while (!bail && match_tk(TK_COMMA)) v = gen_assign(depth);
        return v;
    }

    __device__ __noinline__ void gen_local_decl(int depth) {
        if (bail || depth > 24) { fail(8u); return; }
        LeanType base_ty = parse_base_type(false);
        if (bail) return;
        while (!bail && pos < end) {
            LeanType dty = base_ty;
            while (kind() == TK_STAR) {
                pos++; dty.ptr++;
                while (kind() == TK_CONST || kind() == TK_VOLATILE || kind() == TK_RESTRICT) pos++;
            }
            if (dty.ptr > 4u || kind() != TK_IDENT) { fail(6u); return; }
            uint64_t nh = __ldg(vals + pos);
            pos++;
            skip_attrs();
            uint8_t is_arr = 0u;
            uint32_t alloc_sz = 8u, alloc_al = 8u;
            if (kind() == TK_LBRACK) {
                pos++;
                if (kind() != TK_INT || kind(1) != TK_RBRACK) { fail(6u); return; }
                uint64_t arr_n = __ldg(vals + pos);
                pos += 2u;
                if (arr_n == 0ULL || arr_n > 256ULL || kind() == TK_LBRACK) { fail(6u); return; }
                uint32_t esz = type_size(dty);
                if (esz == 0u || esz > 64u) { fail(6u); return; }
                alloc_sz = (uint32_t)arr_n * esz;
                alloc_al = (alloc_sz >= 16u) ? 16u : 8u;
                is_arr = 1u;
            } else if (!is_scalar(dty)) {
                const TypeRec& st = env->types[dty.tid];
                if (st.size == 0u || st.size > 512u) { fail(6u); return; }
                alloc_sz = st.size;
                alloc_al = st.align ? st.align : 8u;
                if (alloc_al > 8u) { fail(6u); return; }   // (more than the stack has in kernel code)
            } else {
                alloc_sz = type_size(dty);
            }
            skip_attrs();
            if (nloc >= LEAN_MAX_LOCALS) { fail(6u); return; }
            int32_t slot = alloc_stack(alloc_sz, alloc_al);
            add_local_lean(nh, dty, slot, alloc_sz, is_arr);
            if (match_tk(TK_ASSIGN)) {
                if (kind() == TK_LBRACE) {
                    // Support `{ 0 }` or `{}` zero-initialization up to 256 bytes!
                    if (alloc_sz <= 256u &&
                        ((kind(1) == TK_RBRACE) ||
                         (kind(1) == TK_INT && __ldg(vals + pos + 1u) == 0ULL &&
                          (kind(2) == TK_RBRACE || (kind(2) == TK_COMMA && kind(3) == TK_RBRACE))))) {
                        pos++;
                        if (kind() == TK_INT) pos++;
                        match_tk(TK_COMMA);
                        expect(TK_RBRACE);
                        uint32_t zsz = (alloc_sz + 7u) & ~7u;
                        a.xor_rr32(RAX, RAX);
                        for (uint32_t zo = 0u; zo < zsz; zo += 8u) a.mov_mr64(RBP, slot + (int32_t)zo, RAX);
                    } else {
                        fail(6u); return;
                    }
                } else {
                    if (is_arr || !is_scalar(dty)) { fail(6u); return; }
                    LeanVal iv = gen_assign(depth + 1);
                    if (bail || !is_scalar(iv.ty)) { fail(6u); return; }
                    emit_cast(iv.ty, dty);
                    emit_store(dty, RBP, slot);
                }
            }
            if (!match_tk(TK_COMMA)) break;
        }
        expect(TK_SEMI);
    }

    __device__ void gen_stmt(int depth) {
        if (bail || depth > 24 || a.pos + 64u >= a.cap) { fail(8u); return; }
        while (kind() == TK_EXTENSION) pos++;
        uint8_t k = kind();
        if (k == TK_SEMI) { pos++; return; }
        if (k == TK_LBRACE) {
            pos++;
            if (sdep >= LEAN_MAX_SCOPES) { fail(8u); return; }
            wb->sbase[sdep++] = nloc;
            while (!bail && pos < end && kind() != TK_RBRACE) {
                while (kind() == TK_EXTENSION) pos++;
                if (kind() == TK_RBRACE) break;
                if (is_type_start()) gen_local_decl(depth + 1);
                else gen_stmt(depth + 1);
            }
            expect(TK_RBRACE);
            pop_locals_lean(wb->sbase[--sdep]);
            return;
        }
        if (k == TK_IDENT && kind(1) == TK_COLON) {
            if (nlbl >= LEAN_MAX_LABELS) { fail(8u); return; }
            wb->lbl_nh[nlbl]  = __ldg(vals + pos);
            wb->lbl_pos[nlbl] = a.pos;
            nlbl++;
            pos += 2u;
            if (kind() != TK_RBRACE) gen_stmt(depth + 1);
            return;
        }
        if (k == TK_GOTO) {
            pos++;
            if (kind() != TK_IDENT) { fail(9u); return; }
            if (ngoto >= LEAN_MAX_GOTOS) { fail(8u); return; }
            wb->goto_nh[ngoto] = __ldg(vals + pos);
            pos++;
            expect(TK_SEMI);
            wb->goto_ir[ngoto++] = a.jmp_rel32();
            return;
        }
        if (k == TK_RETURN) {
            pos++;
            if (kind() != TK_SEMI) {
                LeanVal v = gen_expr(depth + 1);
                if (bail) return;
                if (ret_ty.ptr > 0u || env->types[ret_ty.tid].kind != TY_VOID) {
                    if (!is_scalar(v.ty)) { fail(5u); return; }
                    emit_cast(v.ty, ret_ty);
                }
            }
            expect(TK_SEMI);
            if (nret >= LEAN_MAX_PATCHES) { fail(8u); return; }
            wb->ret_p[nret++] = a.jmp_rel32();
            return;
        }
        if (k == TK_IF) {
            pos++;
            expect(TK_LPAREN);
            if (bail) return;
            uint32_t rt0 = rt_ops;
            LeanVal cv = gen_expr(depth + 1);
            expect(TK_RPAREN);
            if (bail) return;
            if (rt_ops == rt0) { fail(15u); return; }
            uint32_t jf = emit_branch_cond(cv.ty, true);
            gen_stmt(depth + 1);
            if (match_tk(TK_ELSE)) {
                uint32_t je = a.jmp_rel32();
                a.patch_branch(jf, a.pos);
                gen_stmt(depth + 1);
                a.patch_branch(je, a.pos);
            } else {
                a.patch_branch(jf, a.pos);
            }
            return;
        }
        if (k == TK_DO) {
            pos++;
            if (bail || ldep >= LEAN_MAX_LOOPS) { fail(8u); return; }
            uint32_t top = a.pos;
            uint32_t bs = nbrk, cs = ncnt;
            wb->loops[ldep++] = {bs, cs, 0u};
            gen_stmt(depth + 1);
            ldep--;
            uint32_t cpos = a.pos;
            for (uint32_t i = cs; i < ncnt; i++) a.patch_branch(wb->cnt_p[i], cpos);
            ncnt = cs;
            expect(TK_WHILE);
            expect(TK_LPAREN);
            uint32_t c_ir = a.pos;
            LeanVal cv = gen_expr(depth + 1);
            expect(TK_RPAREN);
            expect(TK_SEMI);
            if (bail) return;
            int64_t imm_c = 0;
            if (a.try_get_single_imm(c_ir, imm_c) && imm_c == 0) {
                a.pos = c_ir;
            } else {
                uint32_t jt = emit_branch_cond(cv.ty, false);
                a.patch_branch(jt, top);
            }
            uint32_t ex = a.pos;
            for (uint32_t i = bs; i < nbrk; i++) a.patch_branch(wb->brk_p[i], ex);
            nbrk = bs;
            return;
        }
        if (k == TK_WHILE) {
            pos++;
            expect(TK_LPAREN);
            uint32_t top = a.pos;
            LeanVal cv = gen_expr(depth + 1);
            expect(TK_RPAREN);
            if (bail || ldep >= LEAN_MAX_LOOPS) { fail(8u); return; }
            uint32_t jf = emit_branch_cond(cv.ty, true);
            uint32_t bs = nbrk, cs = ncnt;
            wb->loops[ldep++] = {bs, cs, 0u};
            gen_stmt(depth + 1);
            ldep--;
            for (uint32_t i = cs; i < ncnt; i++) a.patch_branch(wb->cnt_p[i], top);
            ncnt = cs;
            uint32_t jb = a.jmp_rel32();
            a.patch_branch(jb, top);
            uint32_t ex = a.pos;
            a.patch_branch(jf, ex);
            for (uint32_t i = bs; i < nbrk; i++) a.patch_branch(wb->brk_p[i], ex);
            nbrk = bs;
            return;
        }
        if (k == TK_FOR) {
            pos++;
            expect(TK_LPAREN);
            if (bail || sdep >= LEAN_MAX_SCOPES || ldep >= LEAN_MAX_LOOPS) { fail(8u); return; }
            wb->sbase[sdep++] = nloc;
            if (kind() != TK_SEMI) {
                if (is_type_start()) gen_local_decl(depth + 1);
                else { gen_expr(depth + 1); expect(TK_SEMI); }
            } else pos++;
            uint32_t cond_pos = a.pos;
            uint32_t jf = UINT32_MAX;
            if (kind() != TK_SEMI) {
                LeanVal cv = gen_expr(depth + 1);
                jf = emit_branch_cond(cv.ty, true);
            }
            expect(TK_SEMI);
            uint32_t inc_tok = pos;
            if (kind() != TK_RPAREN) {
                int pd = 0;
                while (pos < end) {
                    uint8_t tk = kind();
                    if (tk == TK_LPAREN) pd++;
                    else if (tk == TK_RPAREN) { if (pd == 0) break; pd--; }
                    pos++;
                }
            }
            uint32_t inc_end = pos;
            expect(TK_RPAREN);
            uint32_t bs = nbrk, cs = ncnt;
            wb->loops[ldep++] = {bs, cs, 0u};
            gen_stmt(depth + 1);
            ldep--;
            uint32_t cont_pos = a.pos;
            for (uint32_t i = cs; i < ncnt; i++) a.patch_branch(wb->cnt_p[i], cont_pos);
            ncnt = cs;
            if (!bail && inc_tok < inc_end) {
                uint32_t save_p = pos, save_e = end;
                pos = inc_tok; end = inc_end;
                gen_expr(depth + 1);
                pos = save_p; end = save_e;
            }
            uint32_t jb = a.jmp_rel32();
            a.patch_branch(jb, cond_pos);
            uint32_t ex = a.pos;
            if (jf != UINT32_MAX) a.patch_branch(jf, ex);
            for (uint32_t i = bs; i < nbrk; i++) a.patch_branch(wb->brk_p[i], ex);
            nbrk = bs;
            pop_locals_lean(wb->sbase[--sdep]);
            return;
        }
        if (k == TK_SWITCH) {
            if (in_switch || ldep >= LEAN_MAX_LOOPS) { fail(9u); return; }
            pos++;
            expect(TK_LPAREN);
            uint32_t rt0 = rt_ops;
            LeanVal sv = gen_expr(depth + 1);
            expect(TK_RPAREN);
            if (bail || !is_int(sv.ty) || rt_ops == rt0) { fail(9u); return; }
            int32_t sw_slot = alloc_stack(8u, 8u);
            emit_cast(sv.ty, {TID_I64, 0});
            a.mov_mr64(RBP, sw_slot, RAX);
            uint32_t j_disp = a.jmp_rel32();
            uint32_t bs = nbrk;
            wb->loops[ldep++] = {bs, ncnt, 1u};
            in_switch = true;
            nsw_cases = 0u;
            sw_def_pos = -1;
            gen_stmt(depth + 1);
            in_switch = false;
            ldep--;
            if (bail) return;
            uint32_t j_end = a.jmp_rel32();
            a.patch_branch(j_disp, a.pos);
            a.mov_rm64(RAX, RBP, sw_slot);
            for (uint32_t c = 0u; c < nsw_cases; c++) {
                int64_t cv = wb->sw_cases[c].val;
                if (cv >= -2147483648LL && cv <= 2147483647LL) {
                    a.cmp_ri64(RAX, (int32_t)cv);
                } else {
                    a.mov_ri64(RCX, (uint64_t)cv);
                    a.cmp_rr64(RAX, RCX);
                }
                uint32_t jm = a.jcc_rel32(CC_E);
                a.patch_branch(jm, wb->sw_cases[c].pos);
            }
            if (sw_def_pos >= 0) {
                uint32_t jd = a.jmp_rel32();
                a.patch_branch(jd, (uint32_t)sw_def_pos);
            }
            uint32_t ex = a.pos;
            a.patch_branch(j_end, ex);
            for (uint32_t i = bs; i < nbrk; i++) a.patch_branch(wb->brk_p[i], ex);
            nbrk = bs;
            return;
        }
        if (k == TK_CASE) {
            if (!in_switch || nsw_cases >= LEAN_MAX_CASES) { fail(9u); return; }
            pos++;
            int64_t cv = 0;
            bool neg = match_tk(TK_MINUS);
            if (kind() == TK_INT || kind() == TK_CHAR) {
                cv = (int64_t)__ldg(vals + pos);
                pos++;
            } else if (kind() == TK_IDENT) {
                int32_t sid = tu_find_sym_ro(*env, wave_src, env->sym_hash, __ldg(vals + pos), src + __ldg(offs + pos), __ldg(lens + pos));
                if (sid < 0 || env->syms[sid].kind != SYM_ENUMVAL) { fail(9u); return; }
                cv = env->syms[sid].val;
                pos++;
            } else {
                fail(9u); return;
            }
            if (neg) cv = -cv;
            if (kind() != TK_COLON) { fail(9u); return; } // bail on GNU case range `a ... b:` or complex expr!
            pos++;
            wb->sw_cases[nsw_cases++] = {cv, a.pos};
            if (kind() != TK_RBRACE) gen_stmt(depth + 1);
            return;
        }
        if (k == TK_DEFAULT) {
            if (!in_switch) { fail(9u); return; }
            pos++;
            expect(TK_COLON);
            sw_def_pos = (int32_t)a.pos;
            if (kind() != TK_RBRACE) gen_stmt(depth + 1);
            return;
        }
        if (k == TK_BREAK) {
            pos++; expect(TK_SEMI);
            if (ldep == 0 || nbrk >= LEAN_MAX_PATCHES) { fail(8u); return; }
            wb->brk_p[nbrk++] = a.jmp_rel32();
            return;
        }
        if (k == TK_CONTINUE) {
            pos++; expect(TK_SEMI);
            bool found_loop = false;
            for (int32_t li = (int32_t)ldep - 1; li >= 0; li--) {
                if (!wb->loops[li].is_sw) { found_loop = true; break; }
            }
            if (!found_loop || ncnt >= LEAN_MAX_PATCHES) { fail(8u); return; }
            wb->cnt_p[ncnt++] = a.jmp_rel32();
            return;
        }
        if (k == TK_ASM) {
            fail(9u); return;
        }
        gen_expr(depth + 1);
        expect(TK_SEMI);
    }

    __device__ bool compile(const FuncJob& fj) {
        const TypeRec& ft = env->types[fj.type_id];
        if (ft.kind != TY_FUNC || ft.is_variadic || ft.members_count > LEAN_MAX_ARGS) { fail(1u); return false; }
        if (ft.members_start + ft.members_count > env->max_params) { fail(1u); return false; }

        ret_ty = norm_tid(ft.base);
        if (bail) return false;
        if (ret_ty.ptr == 0u && env->types[ret_ty.tid].kind != TY_VOID && !is_scalar(ret_ty)) { fail(1u); return false; }

        func_sym_id = fj.sym_id;
        a = {wb->ops, 0u, LEAN_MAX_IR_OPS, 0u, false};
        frame_used = 0;
        rt_ops = 0;
        in_switch = false;
        nloc = 0; sdep = 0; nret = 0; nbrk = 0; ncnt = 0; ldep = 0;
        nlbl = 0; ngoto = 0; nsw_cases = 0; sw_def_pos = -1;
        {
            uint32_t* lh32 = reinterpret_cast<uint32_t*>(wb->local_hash);
            for (int b = 0; b < 16; b++) lh32[b] = 0xFFFFFFFFu;
        }
        wb->cache_epoch++;
        if (wb->cache_epoch == 0u) {
            for (int c = 0; c < 32; c++) { wb->sym_cache[c].epoch = 0u; wb->field_cache[c].epoch = 0u; }
            wb->cache_epoch = 1u;
        }

        a.push(RBP);
        a.mov_rr64(RBP, RSP);
        uint32_t sub_idx = a.pos;
        a.sub_ri64(RSP, 0);

        static const uint8_t GP_REGS[6] = {RDI, RSI, RDX, RCX, R8, R9};
        for (uint32_t i = 0; i < ft.members_count; i++) {
            const FuncParamRec& pr = env->params[ft.members_start + i];
            LeanType pty = norm_tid(pr.type_id);
            if (bail || !is_scalar(pty)) { fail(1u); return false; }
            int32_t slot = alloc_stack(8u, 8u);
            if (i < 6u) {
                a.mov_mr64(RBP, slot, GP_REGS[i]);
            } else {
                a.mov_rm64(RAX, RBP, 16 + (int32_t)(i - 6u) * 8);
                a.mov_mr64(RBP, slot, RAX);
            }
            if (pr.name_len > 0u) {
                add_local_lean(pr.name_hash, pty, slot, type_size(pty), 0u);
            }
        }

        if (kind() != TK_LBRACE) { fail(2u); return false; }
        gen_stmt(0);
        if (bail || a.overflow || pos != end) return false;

        for (uint32_t g = 0; g < ngoto; g++) {
            uint32_t tgt = UINT32_MAX;
            for (uint32_t l = 0; l < nlbl; l++) {
                if (wb->lbl_nh[l] == wb->goto_nh[g]) { tgt = wb->lbl_pos[l]; break; }
            }
            if (tgt == UINT32_MAX) { fail(9u); return false; }
            a.patch_branch(wb->goto_ir[g], tgt);
        }

        {   // main returns 0 when it reaches its closing brace (C99 5.1.2.2.3)
            const SymRec& ms = env->syms[func_sym_id];
            if (ms.name_len == 4u) {
                const char* mn = tu_str_ptr(*env, wave_src, ms.name_off);
                if (mn[0] == 'm' && mn[1] == 'a' && mn[2] == 'i' && mn[3] == 'n') a.mov_ri32(RAX, 0);
            }
        }
        uint32_t epil = a.pos;
        for (uint32_t i = 0; i < nret; i++) a.patch_branch(wb->ret_p[i], epil);
        a.leave();
        a.ret();

        int32_t fsz = (frame_used + 15) & ~15;
        if (fsz > 0) a.patch32(sub_idx, (uint32_t)fsz);
        else a.ops[sub_idx].op = IR_NOP;
        return !a.overflow && a.pos > 0u && a.pos <= LEAN_MAX_IR_OPS;
    }
};

__device__ __forceinline__ bool lean_tok_unsupported(uint8_t k) {
    return (k == TK_ASM || k == TK_FLOAT || k == TK_STATIC ||
            k == TK_GENERIC || k == TK_TYPEOF || k == TK_AUTO_TYPE ||
            k == TK_TYPEDEF || k == TK_EXTERN || k == TK_INT128 ||
            k == TK_FLOAT_KW || k == TK_DOUBLE || k == TK_BUILTIN_CONSTANT_P ||
            k == TK_BUILTIN_CHOOSE_EXPR || k == TK_BUILTIN_OFFSETOF || k == TK_BUILTIN_VA_START ||
            k == TK_BUILTIN_VA_ARG || k == TK_BUILTIN_VA_LIST || k == TK_BUILTIN_TYPES_COMPAT ||
            k == TK_BUILTIN_MEMCPY || k == TK_BUILTIN_MEMSET || k == TK_BUILTIN_ALLOCA);
}

// 32+ warps/SM Zero-Stack Ultra-Lean L1I-Resident Bulk ParseIR Kernel!
// Supports BOTH serial pre-pass (`dual_mode == 0`) AND concurrent dual-stream bottom-up work-stealing
// (`dual_mode == 1`, lock-free atomicCAS on `d_job_par_id` + bail queue `d_lean_bail`)!
__global__ __launch_bounds__(64, 16) void k_arch_d_parse_lean(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_sorted_job_idx,
    uint32_t num_jobs,
    uint32_t* __restrict__ d_next_lean,
    uint32_t* __restrict__ d_job_par_id,
    LeanWarpBuf* __restrict__ d_lean_bufs,
    IrOp* __restrict__ d_ir_arena,
    uint32_t* __restrict__ d_ir_bump,
    uint32_t ir_arena_cap,
    IrFuncMeta* __restrict__ d_meta,
    uint32_t lpw,
    uint32_t* __restrict__ d_lean_stats,
    uint32_t max_toks = LEAN_MAX_TOKS,
    uint32_t dual_mode = 0u,
    const uint32_t* __restrict__ d_front_cursor = nullptr,
    uint32_t* __restrict__ d_lean_bail = nullptr,
    uint32_t* __restrict__ d_lean_bail_cnt = nullptr)
{
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid  = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    uint32_t eff_lpw = (lpw > 1u) ? lpw : 1u;

    // Warp-parallel ONCE-per-worker cache init (~2 cycles!)
    for (uint32_t ln = 0u; ln < eff_lpw; ln++) {
        LeanWarpBuf* wb_i = &d_lean_bufs[wid * eff_lpw + ln];
        wb_i->sym_cache[lane].epoch = 0u;
        wb_i->field_cache[lane].epoch = 0u;
        if (lane == 0u) wb_i->cache_epoch = 1u;
        GPUCC_REJOIN();
    }
    __syncwarp();

    if (lpw <= 1u) {
        LeanWarpBuf* my_wb = &d_lean_bufs[wid];
        while (true) {
            uint32_t slot = UINT32_MAX;
            if (lane == 0u) {
                uint32_t r = atomicAdd(d_next_lean, 1u);
                if (dual_mode) {
                    uint32_t fnow = d_front_cursor ? GPUCC_VLOAD(d_front_cursor) : 0u;
                    if (r < num_jobs && fnow + r < num_jobs + 64u) slot = num_jobs - 1u - r;
                } else {
                    if (r < num_jobs) slot = r;
                }
            }
            slot = __shfl_sync(0xFFFFFFFFu, slot, 0);
            if (slot >= num_jobs) break;

            uint32_t jid = d_sorted_job_idx ? d_sorted_job_idx[slot] : slot;
            uint32_t par_st = __shfl_sync(0xFFFFFFFFu, (lane == 0u) ? GPUCC_VLOAD(&d_job_par_id[jid]) : 0u, 0);
            if (par_st != UINT32_MAX) continue;

            const FuncJob fj_ro = d_jobs[jid];
            if (fj_ro.tok_len > max_toks) {
                if (dual_mode) break; // sorted descending: all earlier slots are even larger!
                continue;
            }
            if (fj_ro.tok_len < 4u) continue;
            // O(1) signature pre-filter before touching LeanCompiler or claiming CAS!
            {
                uint32_t sig_ok = 1u;
                if (lane == 0u) {
                    const TuEnv& e = d_envs[fj_ro.tu_id];
                    if (fj_ro.type_id >= e.max_types) sig_ok = 0u;
                    else {
                        const TypeRec& ft = e.types[fj_ro.type_id];
                        if (ft.kind != TY_FUNC || ft.is_variadic || ft.members_count > LEAN_MAX_ARGS) sig_ok = 0u;
                    }
                }
                if (!__shfl_sync(0xFFFFFFFFu, sig_ok, 0)) continue;
            }

            bool in_pch = ((fj_ro.func_flags & 256u) != 0) && (pch_ts.d_src != nullptr);
            const TokenStreamSoA& cts = in_pch ? pch_ts : ts;
            uint32_t bs = fj_ro.body_start;
            uint32_t be = fj_ro.body_end;
            uint32_t my_bad = 0u;
            for (uint32_t p = bs + lane; p <= be; p += 32u) {
                if (lean_tok_unsupported(__ldg(cts.d_kind + p))) { my_bad = 1u; break; }
            }
            if (__any_sync(0xFFFFFFFFu, my_bad != 0u)) continue;

            if (dual_mode) {
                uint32_t won = 0u;
                if (lane == 0u) won = (atomicCAS(&d_job_par_id[jid], UINT32_MAX, 0xFFFFFFFCu) == UINT32_MAX) ? 1u : 0u;
                if (!__shfl_sync(0xFFFFFFFFu, won, 0)) continue;
            }

            uint32_t ok_len = 0u;
            uint32_t ir_off = 0u;

            if (lane == 0u) {
                if (d_lean_stats) atomicAdd(&d_lean_stats[1], 1u);
                LeanCompiler lc;
                lc.kinds    = cts.d_kind;
                lc.offs     = cts.d_off;
                lc.lens     = cts.d_len;
                lc.vals     = cts.d_val;
                lc.flags    = cts.d_flags;
                lc.match    = cts.d_match;
                lc.src      = cts.d_src;
                lc.wave_src = ts.d_src;
                lc.pos      = bs;
                lc.end      = be + 1u;
                lc.env      = &d_envs[fj_ro.tu_id];
                lc.wb       = my_wb;
                lc.is_kern  = (lc.env->compile_flags & CF_KERNEL_MODEL) != 0;
                lc.bail     = false;
                lc.bail_reason = 0u;

                if (lc.compile(fj_ro)) {
                    uint32_t n = lc.a.pos;
                    uint32_t off = atomicAdd(d_ir_bump, n);
                    if (off + n <= ir_arena_cap) {
                        ok_len = n;
                        ir_off = off;
                        d_meta[jid] = {off, n, 0, 0};
                        d_jobs[jid].error_code = 0;
                        if (!dual_mode) d_job_par_id[jid] = 0xFFFFFFFCu;
                        if (d_lean_stats) atomicAdd(&d_lean_stats[0], 1u);
                    } else if (dual_mode && d_lean_bail && d_lean_bail_cnt) {
                        uint32_t bi = atomicAdd(d_lean_bail_cnt, 1u);
                        d_lean_bail[bi] = jid;
                    }
                } else {
                    if (dual_mode && d_lean_bail && d_lean_bail_cnt) {
                        uint32_t bi = atomicAdd(d_lean_bail_cnt, 1u);
                        d_lean_bail[bi] = jid;
                    }
                    if (d_lean_stats) atomicAdd(&d_lean_stats[2u + (lc.bail_reason & 15u)], 1u);
                }
            }
            ok_len = __shfl_sync(0xFFFFFFFFu, ok_len, 0);
            if (ok_len > 0u) {
                ir_off = __shfl_sync(0xFFFFFFFFu, ir_off, 0);
                IrOp* dst = d_ir_arena + ir_off;
                IrOp* src_ops = my_wb->ops;
                for (uint32_t i = lane; i < ok_len; i += 32u) dst[i] = src_ops[i];
            }
        }
        return;
    }

    // Multi-lane-per-warp (Ampere ITS): `lpw` independent active threads per warp!
    if (lane >= lpw) return;
    LeanWarpBuf* my_wb = &d_lean_bufs[wid * lpw + lane];
    while (true) {
        uint32_t r = atomicAdd(d_next_lean, 1u);
        uint32_t slot = r;
        if (dual_mode) {
            uint32_t fnow = d_front_cursor ? GPUCC_VLOAD(d_front_cursor) : 0u;
            if (r >= num_jobs || fnow + r >= num_jobs + 64u) break;
            slot = num_jobs - 1u - r;
        } else {
            if (r >= num_jobs) break;
        }
        uint32_t jid = d_sorted_job_idx ? d_sorted_job_idx[slot] : slot;
        if (GPUCC_VLOAD(&d_job_par_id[jid]) != UINT32_MAX) continue;
        const FuncJob fj_ro = d_jobs[jid];
        if (fj_ro.tok_len > max_toks) {
            if (dual_mode) break;
            continue;
        }
        if (fj_ro.tok_len < 4u) continue;
        {
            const TuEnv& e = d_envs[fj_ro.tu_id];
            if (fj_ro.type_id >= e.max_types) continue;
            const TypeRec& ft = e.types[fj_ro.type_id];
            if (ft.kind != TY_FUNC || ft.is_variadic || ft.members_count > LEAN_MAX_ARGS) continue;
        }

        bool in_pch = ((fj_ro.func_flags & 256u) != 0) && (pch_ts.d_src != nullptr);
        const TokenStreamSoA& cts = in_pch ? pch_ts : ts;
        uint32_t bs = fj_ro.body_start;
        uint32_t be = fj_ro.body_end;
        bool bad = false;
        for (uint32_t p = bs; p <= be; p++) {
            if (lean_tok_unsupported(__ldg(cts.d_kind + p))) { bad = true; break; }
        }
        if (bad) continue;

        if (dual_mode) {
            if (atomicCAS(&d_job_par_id[jid], UINT32_MAX, 0xFFFFFFFCu) != UINT32_MAX) continue;
        }

        if (d_lean_stats) atomicAdd(&d_lean_stats[1], 1u);
        LeanCompiler lc;
        lc.kinds    = cts.d_kind;
        lc.offs     = cts.d_off;
        lc.lens     = cts.d_len;
        lc.vals     = cts.d_val;
        lc.flags    = cts.d_flags;
        lc.match    = cts.d_match;
        lc.src      = cts.d_src;
        lc.wave_src = ts.d_src;
        lc.pos      = bs;
        lc.end      = be + 1u;
        lc.env      = &d_envs[fj_ro.tu_id];
        lc.wb       = my_wb;
        lc.is_kern  = (lc.env->compile_flags & CF_KERNEL_MODEL) != 0;
        lc.bail     = false;
        lc.bail_reason = 0u;

        if (lc.compile(fj_ro)) {
            uint32_t n = lc.a.pos;
            uint32_t off = atomicAdd(d_ir_bump, n);
            if (off + n <= ir_arena_cap) {
                IrOp* dst = d_ir_arena + off;
                IrOp* src_ops = my_wb->ops;
                for (uint32_t i = 0; i < n; i++) dst[i] = src_ops[i];
                d_meta[jid] = {off, n, 0, 0};
                d_jobs[jid].error_code = 0;
                if (!dual_mode) d_job_par_id[jid] = 0xFFFFFFFCu;
                if (d_lean_stats) atomicAdd(&d_lean_stats[0], 1u);
            } else if (dual_mode && d_lean_bail && d_lean_bail_cnt) {
                uint32_t bi = atomicAdd(d_lean_bail_cnt, 1u);
                d_lean_bail[bi] = jid;
            }
        } else {
            if (dual_mode && d_lean_bail && d_lean_bail_cnt) {
                uint32_t bi = atomicAdd(d_lean_bail_cnt, 1u);
                d_lean_bail[bi] = jid;
            }
            if (d_lean_stats) atomicAdd(&d_lean_stats[2u + (lc.bail_reason & 15u)], 1u);
        }
    }
}
