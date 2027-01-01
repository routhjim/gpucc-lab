// ============================================================
// `__builtin_...` by the table of gpu_builtins.cuh. A part of struct FuncCodegen (included by gpu_func_codegen.cuh inside it).
// ============================================================
    const char* bi_args = nullptr;      // gen_call: the types of the arguments of the builtin it calls, where the function has no prototype
    uint8_t     bi_fp = 0;

    __device__ __forceinline__ uint32_t bi_ftid(uint8_t fp) const { return fp == 1 ? TID_F32 : fp == 3 ? TID_F80 : TID_F64; }
    __device__ __noinline__ uint32_t bi_tid(char c, uint8_t fp, uint8_t w) const {
        switch (c) {
            case 'v': return TID_VOID;
            case 'i': return TID_I32;
            case 'l': return TID_I64;
            case 'u': return TID_U64;
            case 'p': return TID_VOIDPTR;
            case 'b': return TID_BOOL;
            case 'T': return bi_ftid(fp);
            case 'E': return TID_F80;
            case 'w': return w == 8 ? TID_U8 : w == 16 ? TID_U16 : w == 32 ? TID_U32 : TID_U64;
            default: return UINT32_MAX;
        }
    }
    // One argument into a slot; its type
    __device__ __noinline__ uint32_t bi_arg(int32_t slot, int depth) {
        const ExprVal v = gen_assign(depth + 1);
        uint32_t t = ty_decay(*env, v.type_id);
        if (ty_is_int(env->types[t])) { const uint32_t p = ty_int_promote(*env, t); emit_cast(t, p); t = p; }
        emit_store(t, RBP, slot);
        return t;
    }
    // EFLAGS = a ? b (swap: b ? a) as ucomisd sets them, for the values of type ct at the slots
    __device__ __noinline__ void bi_compare(uint32_t ct, int32_t sa, int32_t sb, bool swap) {
        if (swap) { const int32_t x = sa; sa = sb; sb = x; }
        if (env->types[ct].kind == TY_F80) { a.lea(RCX, RBP, sa, 16); a.lea(RAX, RBP, sb, 16); a.x87(X87_CMP_EQ); return; }
        if (ty_is_f32r(env->types[ct])) { a.movss_xm(XMM0, RBP, sa); a.movss_xm(XMM1, RBP, sb); a.ucomiss(XMM0, XMM1); }
        else { a.movsd_xm(XMM0, RBP, sa); a.movsd_xm(XMM1, RBP, sb); a.ucomisd(XMM0, XMM1); }
    }
    // RAX = 1 if the value of type ct in the slot is what op (BI_NORMAL ...) asks for, by its bits
    __device__ __noinline__ void bi_fp_test(uint8_t op, uint32_t ct, int32_t slot) {
        if (env->types[ct].kind == TY_F80) {
            a.mov_rm64(RCX, RBP, slot);
            a.movzx_rm16(RAX, RBP, slot + 8);
            if (op == BI_SIGN) { a.shr_i64(RAX, 15); return; }
            a.and_ri64(RAX, 0x7FFF);
            if (op == BI_FINITE) { a.cmp_ri64(RAX, 0x7FFF); a.setcc(CC_NE, RAX); a.movzx_rr8(RAX, RAX); return; }
            if (op == BI_NORMAL) { a.sub_ri64(RAX, 1); a.cmp_ri64(RAX, 0x7FFE); a.setcc(CC_B, RAX); a.movzx_rr8(RAX, RAX); return; }
            a.cmp_ri64(RAX, op == BI_ZERO || op == BI_SUBNORMAL ? 0 : 0x7FFF);
            a.setcc(CC_E, RAX); a.movzx_rr8(RAX, RAX);
            if (op != BI_ZERO && op != BI_SUBNORMAL) a.shl_i64(RCX, 1);                      // (without the leading one: 0 for an infinity)
            if (op == BI_SIGNALING) { a.sub_ri64(RCX, 1); a.mov_ri64(RDX, 0x7FFFFFFFFFFFFFFFull); a.cmp_rr64(RCX, RDX); a.setcc(CC_B, RCX); }      // and without the quiet bit
            else { a.test_rr64(RCX, RCX); a.setcc(op == BI_ZERO || op == BI_ISINF ? CC_E : CC_NE, RCX); }
            a.movzx_rr8(RCX, RCX);
            a.and_rr64(RAX, RCX);
            return;
        }
        const bool f32 = ty_is_f32r(env->types[ct]);
        if (f32) { a.mov_rm32(RAX, RBP, slot); a.shl_i64(RAX, 32); } else a.mov_rm64(RAX, RBP, slot);
        if (op == BI_SIGN) { a.shr_i64(RAX, 63); return; }
        a.shl_i64(RAX, 1);                         // without the sign: finite values are below K, an infinity is K, a NaN is above
        const uint64_t K = f32 ? 0xFF00000000000000ull : 0xFFE0000000000000ull, one = f32 ? 1ull << 56 : 1ull << 53, quiet = one >> 1;
        uint64_t k = K; uint8_t cc = CC_E;
        switch (op) {
            case BI_NORMAL:    a.mov_ri64(RCX, one); a.sub_rr64(RAX, RCX); k = K - one; cc = CC_B; break;
            case BI_SUBNORMAL: a.sub_ri64(RAX, 1); k = one - 1u; cc = CC_B; break;
            case BI_ZERO:      a.test_rr64(RAX, RAX); a.setcc(CC_E, RAX); a.movzx_rr8(RAX, RAX); return;
            case BI_SIGNALING: a.mov_ri64(RCX, quiet); a.xor_rr64(RAX, RCX); k = K | quiet; cc = CC_A; break;
            case BI_NAN:       cc = CC_A; break;
            case BI_FINITE:    cc = CC_B; break;
            default: break;                                                                  // BI_ISINF
        }
        a.mov_ri64(RCX, k);
        a.cmp_rr64(RAX, RCX);
        a.setcc(cc, RAX); a.movzx_rr8(RAX, RAX);
    }
    __device__ __forceinline__ void bi_skip_rest() { while (cur.match(TK_COMMA)) skip_dead_expr(TK_COMMA, TK_RPAREN); cur.match(TK_RPAREN); }

    // The value of __builtin_nan / __builtin_nans of the type fp, cur behind the `(`. What is no number in the string counts as none.
    __device__ __noinline__ void gen_nan(uint8_t fp, bool signaling) {
        uint64_t p = 0;
        if (!nan_payload(cur, p)) { p = 0; if (cur.kind() != TK_RPAREN) skip_dead_expr(TK_RPAREN, TK_RPAREN); }
        cur.match(TK_RPAREN);
        const uint64_t b = nan_bits(p, fp, signaling);
        if (fp == 3) {
            const int32_t s = alloc_stack(16, 16);
            a.mov_ri64(RAX, b); a.mov_mr64(RBP, s, RAX);
            a.mov_ri64(RAX, 0x7FFF); a.mov_mr64(RBP, s + 8, RAX);
            a.lea(RAX, RBP, s, 16);
        } else if (fp == 1) { a.mov_ri32(RAX, (uint32_t)b); a.movd_xr(XMM0, RAX); }
        else { a.mov_ri64(RAX, b); a.movq_xr(XMM0, RAX); }
    }

    // The call of `__builtin_NAME`, cur at its `(`; off, len: NAME in the source. false: not in the table, nothing done.
    __device__ __noinline__ bool gen_builtin(uint32_t off, uint32_t len, int depth, ExprVal& out) {
        const char* const nm = cur.ts->d_src + off;
        const BiUse u = bi_find(nm, len);
        const uint32_t T = bi_ftid(u.fp);
        if (u.op == BI_NONE || (u.op >= BI_GT && u.op <= BI_FPCLASSIFY && !cf_inline_math(env->compile_flags))) return false;
        if (u.op == BI_LIB || u.op == BI_POWI) {
            const uint32_t rt = bi_tid(u.ret, u.fp, 0);
            int32_t lsid;
            if (u.op == BI_POWI) lsid = find_or_add_extern_func(u.fp == 1 ? "__powisf2" : u.fp == 3 ? "__powixf2" : "__powidf2", 9u, rt);
            else {
                const uint64_t lh = fnv1a_hash(nm, len);
                lsid = tu_find_sym(*env, cur.ts->d_src, env->sym_hash, lh, nm, len);
                if (lsid < 0 || env->syms[lsid].kind != SYM_FUNC) {
                    SymRec lr{};
                    lr.name_hash = lh; lr.name_off = tag_cur_off(off); lr.name_len = len;
                    TypeRec lt{}; lt.kind = TY_FUNC; lt.base = rt; lt.is_complete = 1; lt.size = 8; lt.align = 8;
                    lr.type_id = tu_alloc_type(*env, lt);
                    lr.kind = SYM_FUNC; lr.linkage = LINK_EXTERN; lr.section = SEC_UNDEF;
                    lsid = tu_add_sym(*env, env->sym_hash, lr);
                } else ensure_fn_type((uint32_t)lsid, rt);
            }
            bi_args = u.args; bi_fp = u.fp;
            out = gen_call(env->syms[lsid].type_id, lsid, depth + 1);
            bi_args = nullptr;
            return true;
        }
        if (u.op == BI_OVF) { out = gen_overflow((u.w & 3u) == 0u ? TK_BUILTIN_ADD_OVF : (u.w & 3u) == 1u ? TK_BUILTIN_SUB_OVF : TK_BUILTIN_MUL_OVF, depth, u.w); return true; }
        cur.match(TK_LPAREN);
        out = {bi_tid(u.ret, u.fp, u.w), false, 0, 0};
        switch (u.op) {
            case BI_GT: case BI_GE: case BI_LT: case BI_LE: case BI_LG: case BI_UNORD: {
                const int32_t sa = alloc_stack(16, 16), sb = alloc_stack(16, 16);
                const uint32_t ta = bi_arg(sa, depth);
                cur.match(TK_COMMA);
                const uint32_t tb = bi_arg(sb, depth);
                cur.match(TK_RPAREN);
                uint32_t ct = ty_usual_arith(*env, ta, tb);
                if (!ty_is_float(env->types[ct]) && env->types[ct].kind != TY_F80) ct = TID_F64;
                if (ta != ct) { emit_load(ta, RBP, sa); emit_cast(ta, ct); emit_store(ct, RBP, sa); }
                if (tb != ct) { emit_load(tb, RBP, sb); emit_cast(tb, ct); emit_store(ct, RBP, sb); }
                bi_compare(ct, sa, sb, u.op == BI_LT || u.op == BI_LE);
                // (unordered: CF = ZF = PF = 1, so above, above-or-equal and not-equal are false)
                a.setcc(u.op == BI_UNORD ? CC_P : u.op == BI_LG ? CC_NE : u.op == BI_GE || u.op == BI_LE ? CC_AE : CC_A, RAX);
                a.movzx_rr8(RAX, RAX);
                return true;
            }
            case BI_COPYSIGN: {
                const int32_t sa = alloc_stack(16, 16), sb = alloc_stack(16, 16);
                for (int i = 0; i < 2; i++) {
                    const ExprVal v = gen_assign(depth + 1);
                    emit_cast(ty_decay(*env, v.type_id), T);
                    emit_store(T, RBP, i ? sb : sa);
                    if (!i) cur.match(TK_COMMA);
                }
                cur.match(TK_RPAREN);
                if (u.fp == 3) {
                    a.movzx_rm16(RAX, RBP, sa + 8); a.movzx_rm16(RCX, RBP, sb + 8);
                    a.and_ri64(RAX, 0x7FFF); a.and_ri64(RCX, 0x8000); a.or_rr64(RAX, RCX);
                    a.mov_mr16(RBP, sa + 8, RAX);
                    a.lea(RAX, RBP, sa, 16);
                } else if (u.fp == 1) {
                    a.mov_rm32(RAX, RBP, sa); a.mov_rm32(RCX, RBP, sb);
                    a.and_ri64(RAX, 0x7FFFFFFF); a.shr_i64(RCX, 31); a.shl_i64(RCX, 31); a.or_rr64(RAX, RCX);
                    a.movd_xr(XMM0, RAX);
                } else {
                    a.mov_rm64(RAX, RBP, sa); a.mov_rm64(RCX, RBP, sb);
                    a.shl_i64(RAX, 1); a.shr_i64(RAX, 1); a.shr_i64(RCX, 63); a.shl_i64(RCX, 63); a.or_rr64(RAX, RCX);
                    a.movq_xr(XMM0, RAX);
                }
                return true;
            }
            case BI_NANS: gen_nan(u.fp, true); return true;
            case BI_INF:
                cur.match(TK_RPAREN);
                if (u.fp == 3) f80_const(f80_inf(false));
                else if (u.fp == 1) { a.mov_ri32(RAX, 0x7F800000u); a.movd_xr(XMM0, RAX); }
                else { a.mov_ri64(RAX, 0x7FF0000000000000ull); a.movq_xr(XMM0, RAX); }
                return true;
            case BI_FABS: {
                const ExprVal v = gen_assign(depth + 1);
                cur.match(TK_RPAREN);
                emit_cast(ty_decay(*env, v.type_id), T);
                if (u.fp == 3) f80_result(X87_ABS);
                else if (u.fp == 1) { a.movd_rx(RAX, XMM0); a.and_ri32(RAX, 0x7FFFFFFF); a.movd_xr(XMM0, RAX); }
                else { a.movq_rx(RAX, XMM0); a.shl_i64(RAX, 1); a.shr_i64(RAX, 1); a.movq_xr(XMM0, RAX); }
                return true;
            }
            case BI_NORMAL: case BI_SUBNORMAL: case BI_ZERO: case BI_SIGNALING: case BI_NAN: case BI_ISINF: case BI_FINITE: case BI_SIGN: case BI_FPCLASSIFY: {
                int32_t c[5] = {0, 0, 0, 0, 0};              // nan, infinite, normal, subnormal, zero
                if (u.op == BI_FPCLASSIFY) for (int i = 0; i < 5; i++) {
                    c[i] = alloc_stack(8, 8);
                    const ExprVal v = gen_assign(depth + 1);
                    emit_cast(ty_decay(*env, v.type_id), TID_I32);
                    a.mov_mr64(RBP, c[i], RAX);
                    cur.match(TK_COMMA);
                }
                const int32_t s = alloc_stack(16, 16);
                const ExprVal v = gen_assign(depth + 1);
                cur.match(TK_RPAREN);
                const uint32_t vt = ty_decay(*env, v.type_id);
                uint32_t ct = u.named ? T : ty_is_float(env->types[vt]) || env->types[vt].kind == TY_F80 ? vt : (uint32_t)TID_F64;
                emit_cast(vt, ct);
                emit_store(ct, RBP, s);
                if (u.op != BI_FPCLASSIFY) { bi_fp_test(u.op, ct, s); return true; }
                static constexpr uint8_t Q[4] = {BI_NORMAL, BI_ZERO, BI_SUBNORMAL, BI_ISINF}, W[4] = {2, 4, 3, 1};
                uint32_t j_end[4];
                for (int i = 0; i < 4; i++) {
                    bi_fp_test(Q[i], ct, s);
                    a.test_rr64(RAX, RAX);
                    const uint32_t j = a.jcc_rel32(CC_E);
                    a.mov_rm64(RAX, RBP, c[W[i]]);
                    j_end[i] = a.jmp_rel32();
                    a.patch_branch(j, a.pos);
                }
                a.mov_rm64(RAX, RBP, c[0]);
                for (int i = 0; i < 4; i++) a.patch_branch(j_end[i], a.pos);
                return true;
            }
            case BI_PARITY: case BI_CLRSB: {
                const ExprVal v = gen_assign(depth + 1);
                cur.match(TK_RPAREN);
                emit_cast(ty_decay(*env, v.type_id), u.w ? TID_I64 : TID_I32);
                a.mov_rr64(RCX, RAX);
                if (u.op == BI_PARITY) {
                    if (u.w) { a.shr_i64(RCX, 32); a.xor_rr64(RAX, RCX); } else a.mov_rr32(RAX, RAX);
                    for (uint8_t s = 16; s >= 8; s >>= 1) { a.mov_rr64(RCX, RAX); a.shr_i64(RCX, s); a.xor_rr64(RAX, RCX); }
                    a.movzx_rr8(RAX, RAX);
                    for (uint8_t s = 4; s; s >>= 1) { a.mov_rr64(RCX, RAX); a.shr_i64(RCX, s); a.xor_rr64(RAX, RCX); }
                    a.and_ri64(RAX, 1);
                } else {       // the zeros in front of x ^ (x >> 63), less one
                    a.sar_i64(RCX, 63);
                    a.xor_rr64(RAX, RCX);
                    a.shl_i64(RAX, 1);
                    a.or_ri64(RAX, 1);
                    a.bsr64(RAX, RAX);
                    a.xor_ri64(RAX, 63);
                    if (!u.w) a.sub_ri64(RAX, 32);
                }
                return true;
            }
            case BI_BITREV: {
                const ExprVal v = gen_assign(depth + 1);
                cur.match(TK_RPAREN);
                emit_cast(ty_decay(*env, v.type_id), out.type_id);
                static constexpr uint64_t M[3] = {0x5555555555555555ull, 0x3333333333333333ull, 0x0F0F0F0F0F0F0F0Full};
                for (int i = 0; i < 3; i++) {
                    a.mov_rr64(RCX, RAX); a.shr_i64(RCX, (uint8_t)(1 << i));
                    a.mov_ri64(R11, M[i]);
                    a.and_rr64(RCX, R11); a.and_rr64(RAX, R11);
                    a.shl_i64(RAX, (uint8_t)(1 << i));
                    a.or_rr64(RAX, RCX);
                }
                a.bswap64(RAX);
                if (u.w < 64) a.shr_i64(RAX, (uint8_t)(64 - u.w));
                return true;
            }
            case BI_ROTL: case BI_ROTR: {
                const int32_t s = alloc_stack(8, 8);
                const ExprVal v = gen_assign(depth + 1);
                uint32_t t = ty_decay(*env, v.type_id);
                if (u.w) { emit_cast(t, out.type_id); t = out.type_id; }
                const uint32_t w = env->types[t].size * 8u;
                if (!ty_is_int(env->types[t]) || !env->types[t].is_unsigned) tu_no_builtin(*env, tag_cur_off(off - 10u), len + 10u);
                out.type_id = t;
                a.mov_mr64(RBP, s, RAX);
                cur.match(TK_COMMA);
                const ExprVal n = gen_assign(depth + 1);
                cur.match(TK_RPAREN);
                emit_cast(ty_decay(*env, n.type_id), TID_I32);
                a.mov_rr64(RCX, RAX);
                if (u.op == BI_ROTR) a.neg64(RCX);
                a.and_ri64(RCX, (int32_t)(w - 1u));
                a.mov_rm64(RAX, RBP, s);
                a.mov_rr64(R11, RAX);
                a.shl_cl64(RAX);
                a.neg64(RCX); a.and_ri64(RCX, (int32_t)(w - 1u));
                a.shr_cl64(R11);
                a.or_rr64(RAX, R11);
                emit_cast(TID_U64, t);
                if (w == 32u) a.mov_rr32(RAX, RAX);
                return true;
            }
            case BI_ASSUME: skip_dead_expr(TK_RPAREN, TK_RPAREN); cur.match(TK_RPAREN); return true;
            case BI_EXPECT_P: { const ExprVal v = gen_assign(depth + 1); emit_cast(ty_decay(*env, v.type_id), TID_I64); bi_skip_rest(); return true; }
            case BI_PASS: { const ExprVal v = gen_assign(depth + 1); out.type_id = ty_decay(*env, v.type_id); bi_skip_rest(); return true; }
            case BI_CLASSIFY: {
                const uint32_t p0 = a.pos, r0 = a.num_relocs;
                uint32_t t;
                LocalTypedefTable lt = get_ltabs();
                if (is_type_start(cur, *env, &lt)) t = parse_type_name(cur, *env, 0, &lt);
                else t = ty_decay(*env, gen_assign(depth + 1).type_id);
                a.pos = p0; a.num_relocs = r0;
                cur.match(TK_RPAREN);
                a.mov_ri64(RAX, (uint64_t)bi_type_class(env->types[t]));
                return true;
            }
            case BI_ALLOCA: {
                const ExprVal v = gen_assign(depth + 1);
                emit_cast(ty_decay(*env, v.type_id), TID_U64);
                int64_t al = 16;
                if (cur.match(TK_COMMA)) al = const_expr_here(cur) / 8;
                cur.match(TK_RPAREN);
                sc->seen_alloca = true;
                if (al > 16) a.add_ri64(RAX, (int32_t)al);
                gen_stack_block();
                if (al > 16) { a.add_ri64(RAX, (int32_t)al - 1); a.and_ri64(RAX, -(int32_t)al); }
                return true;
            }
            case BI_CACHE: { gen_assign(depth + 1); if (cur.match(TK_COMMA)) gen_assign(depth + 1); cur.match(TK_RPAREN); return true; }
            case BI_PAUSE: case BI_MFENCE: cur.match(TK_RPAREN); a.x87(u.op == BI_PAUSE ? ATOM_PAUSE : ATOM_FENCE); return true;
            case BI_RDTSC: cur.match(TK_RPAREN); a.x87(ATOM_RDTSC); a.shl_i64(RDX, 32); a.or_rr64(RAX, RDX); return true;
            default: break;
        }
        return true;
    }
