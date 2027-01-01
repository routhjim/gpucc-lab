// ============================================================
// Atomic operations: __sync_*, __atomic_*, and `=`, `op=`, `++`, `--` on objects of an _Atomic type. A part of struct FuncCodegen (included by
// gpu_func_codegen.cuh inside it). docs/atomics.md
//
// Each operation is one piece of machine code in one IR op (ATOM_* in x87_ops.hpp) that the optimizer neither moves nor removes nor looks through,
// so what stands in front of it in the program is done before and what stands behind it after, for the compiler. For the processor: x86 keeps loads
// in order with loads and stores, and stores with stores; only a sequentially consistent store needs more, an `xchg`, and every `lock` is a full fence.
//   RDX = the address, RAX = the operand and the value found, RCX = the new value of a compare-and-swap.
// ============================================================
    static __device__ __forceinline__ uint8_t atom_ix(uint32_t size) { return size == 1u ? 0 : size == 2u ? 1 : size == 4u ? 2 : 3; }
    __device__ __forceinline__ bool atom_size(uint32_t size) const { return size == 1u || size == 2u || size == 4u || size == 8u; }
    __device__ __noinline__ void atom_refuse() { tu_diag(*env, TUD_SYNC_BUILTIN); }

    // The value of type t in its register -> RAX as plain bits, and back (floating types of an _Atomic object)
    __device__ __noinline__ void atom_to_raw(uint32_t t) {
        switch (env->types[t].kind) {
            case TY_F32: a.movd_rx(RAX, XMM0); break;
            case TY_F64: a.movq_rx(RAX, XMM0); break;
            case TY_F16: f16_to_half(); break;
            default: break;
        }
    }
    __device__ __noinline__ void atom_from_raw(uint32_t t) {
        const TypeRec& r = env->types[t];
        switch (r.kind) {
            case TY_F32: a.movd_xr(XMM0, RAX); break;
            case TY_F64: a.movq_xr(XMM0, RAX); break;
            case TY_F16: a.movzx_rr16(RAX, RAX); f16_from_half(); break;
            case TY_BOOL: case TY_U8: a.movzx_rr8(RAX, RAX); break;
            case TY_I8:  a.movsx_rr8(RAX, RAX); break;
            case TY_U16: a.movzx_rr16(RAX, RAX); break;
            case TY_I16: a.movsx_rr16(RAX, RAX); break;
            case TY_U32: a.mov_rr32(RAX, RAX); break;
            case TY_I32: a.movsxd_rr(RAX, RAX); break;
            case TY_PTR: if (r.size == 4u) atom_refuse(); break;
            case TY_ENUM:
                if (r.size == 1u) { if (r.is_unsigned) a.movzx_rr8(RAX, RAX); else a.movsx_rr8(RAX, RAX); }
                else if (r.size == 2u) { if (r.is_unsigned) a.movzx_rr16(RAX, RAX); else a.movsx_rr16(RAX, RAX); }
                else if (r.size == 4u) { if (r.is_unsigned) a.mov_rr32(RAX, RAX); else a.movsxd_rr(RAX, RAX); }
                break;
            default: break;
        }
    }
    // RAX = the bytes at [RDX], zero-extended; nothing behind it in the program is read before it
    __device__ __noinline__ void atom_load_raw(uint32_t size) {
        switch (size) {
            case 1: a.movzx_rm8(RAX, RDX, 0); break;
            case 2: a.movzx_rm16(RAX, RDX, 0); break;
            case 4: a.mov_rm32(RAX, RDX, 0); break;
            default: a.mov_rm64(RAX, RDX, 0); break;
        }
        a.x87(ATOM_BARRIER);
    }
    __device__ __noinline__ void atom_put_raw(uint32_t size, uint8_t base, int32_t disp) {   // plain bytes of RAX
        switch (size) {
            case 1: a.mov_mr8(base, disp, RAX); break;
            case 2: a.mov_mr16(base, disp, RAX); break;
            case 4: a.mov_mr32(base, disp, RAX); break;
            default: a.mov_mr64(base, disp, RAX); break;
        }
    }
    __device__ __noinline__ void atom_store_raw(uint32_t size, int64_t order) {   // [RDX] = RAX; afterwards RAX is anything
        if (order >= 0 && order <= 4) { a.x87(ATOM_BARRIER); atom_put_raw(size, RDX, 0); a.x87(ATOM_BARRIER); }
        else a.x87((uint8_t)(ATOM_XCHG1 + atom_ix(size)));
    }

    // [the address in slot pa] = it op (the operand of type rt in slot r), for an object of type t. op: a TK_ operator, or TK_TILDE for `~(x & r)`.
    // The values before and after go to the slots was and now, as plain bits.
    __device__ __noinline__ void atom_rmw(uint32_t t, uint8_t op, int32_t pa, int32_t r, uint32_t rt, int32_t was, int32_t now) {
        const TypeRec& T = env->types[t];
        const uint32_t size = T.size;
        const uint8_t ix = atom_ix(size);
        const bool intish = T.kind != TY_BOOL && !ty_is_float(T);
        if (intish && (op == TK_PLUS || op == TK_MINUS) && ty_is_int(env->types[rt])) {      // one instruction
            emit_load(rt, RBP, r);
            if (T.kind == TY_PTR) { const uint32_t es = env->types[T.base].size; if (es > 1u) a.imul_rri64(RAX, RAX, (int32_t)es); }
            if (op == TK_MINUS) a.neg64(RAX);
            a.mov_mr64(RBP, now, RAX);
            a.mov_rm64(RDX, RBP, pa);
            a.x87((uint8_t)(ATOM_XADD1 + ix));
            a.mov_mr64(RBP, was, RAX);
            a.mov_rm64(RCX, RBP, now);
            a.add_rr64(RAX, RCX);
            a.mov_mr64(RBP, now, RAX);
            return;
        }
        a.mov_rm64(RDX, RBP, pa);
        atom_load_raw(size);
        a.mov_mr64(RBP, was, RAX);
        const uint32_t again = a.pos;
        a.mov_rm64(RAX, RBP, was);
        atom_from_raw(t);
        if (ty_is_float(T)) a.movsd_rr(XMM1, XMM0); else a.mov_rr64(RCX, RAX);
        emit_load(rt, RBP, r);
        uint32_t res;
        if (op == TK_TILDE) { res = emit_binary_op(TK_AMP, t, rt); emit_cast(res, TID_I64); a.not64(RAX); res = TID_I64; }
        else res = emit_binary_op(op, t, rt);
        emit_cast(res, t);
        atom_to_raw(t);
        a.mov_mr64(RBP, now, RAX);
        a.mov_rr64(RCX, RAX);
        a.mov_rm64(RAX, RBP, was);
        a.mov_rm64(RDX, RBP, pa);
        a.x87((uint8_t)(ATOM_CAS1 + ix));
        a.mov_mr64(RBP, was, RAX);
        a.patch_branch(a.jcc_rel32(CC_NE), again);
    }
    __device__ __forceinline__ void atom_result(uint32_t t, int32_t slot) { a.mov_rm64(RAX, RBP, slot); atom_from_raw(t); }

    // `x = v`, `x op= v` for the _Atomic object whose address is in RAX; cur at the operator
    __device__ __noinline__ ExprVal atom_assign(uint32_t lt, uint8_t op, int depth) {
        const uint32_t t = ty_decay(*env, lt);
        const int32_t pa = alloc_stack(8, 8), was = alloc_stack(8, 8), now = alloc_stack(8, 8), r = alloc_stack(16, 16);
        a.mov_mr64(RBP, pa, RAX);
        cur.pos++;
        const ExprVal v = gen_assign(depth + 1);
        uint32_t rt = ty_decay(*env, v.type_id);
        if (op == TK_ASSIGN) {
            emit_cast(rt, t);
            atom_to_raw(t);
            a.mov_mr64(RBP, now, RAX);
            a.mov_rm64(RDX, RBP, pa);
            atom_store_raw(env->types[t].size, 5);
        } else {
            emit_store(rt, RBP, r);
            uint8_t b = TK_PLUS;
            switch (op) {
                case TK_MUL_ASSIGN: b = TK_STAR; break;
                case TK_DIV_ASSIGN: b = TK_SLASH; break;
                case TK_MOD_ASSIGN: b = TK_PERCENT; break;
                case TK_SUB_ASSIGN: b = TK_MINUS; break;
                case TK_SHL_ASSIGN: b = TK_SHL; break;
                case TK_SHR_ASSIGN: b = TK_SHR; break;
                case TK_AND_ASSIGN: b = TK_AMP; break;
                case TK_XOR_ASSIGN: b = TK_CARET; break;
                case TK_OR_ASSIGN:  b = TK_PIPE; break;
                default: break;
            }
            atom_rmw(t, b, pa, r, rt, was, now);
        }
        atom_result(t, now);
        return {t, false, 0, 0};
    }
    // `++` / `--` of the _Atomic object at [RAX]
    __device__ __noinline__ ExprVal atom_step(uint32_t lt, bool inc, bool old) {
        const uint32_t t = ty_decay(*env, lt);
        const int32_t pa = alloc_stack(8, 8), was = alloc_stack(8, 8), now = alloc_stack(8, 8), r = alloc_stack(8, 8);
        a.mov_mr64(RBP, pa, RAX);
        a.mov_ri64(RAX, 1); a.mov_mr64(RBP, r, RAX);
        atom_rmw(t, inc ? TK_PLUS : TK_MINUS, pa, r, TID_I32, was, now);
        atom_result(t, old ? was : now);
        return {t, false, 0, 0};
    }

    // A memory order or another argument that has no effect here: its value if it is a constant, else 5 (it is evaluated then)
    __device__ __noinline__ int64_t atom_order(int depth) {
        uint32_t e = cur.pos; int d = 0;
        for (; e < cur.end; e++) { const uint8_t k = __ldg(cur.kinds + e); if (k == TK_LPAREN || k == TK_LBRACK || k == TK_LBRACE) d++; else if (k == TK_RPAREN || k == TK_RBRACK || k == TK_RBRACE) { if (d-- == 0) break; } else if (k == TK_COMMA && d == 0) break; }
        int64_t v = 5;
        if (is_range_const_bool(cur.pos, e, v)) { cur.pos = e; return v & 0xFFFF; }     // (with the bits above of __ATOMIC_HLE_...)
        gen_assign(depth + 1);
        return 5;
    }
    // A pointer argument into slot pa; the type it points to, without _Atomic
    __device__ __noinline__ uint32_t atom_pointer(int32_t pa, int depth) {
        const ExprVal v = gen_assign(depth + 1);
        const uint32_t pt = ty_decay(*env, v.type_id);
        a.mov_mr64(RBP, pa, RAX);
        if (env->types[pt].kind != TY_PTR) return TID_VOID;
        return ty_decay(*env, env->types[pt].base);
    }
    // A value argument as the plain bits of type t into slot s
    __device__ __noinline__ void atom_value(uint32_t t, int32_t s, int depth) {
        const ExprVal v = gen_assign(depth + 1);
        emit_cast(ty_decay(*env, v.type_id), t);
        atom_to_raw(t);
        a.mov_mr64(RBP, s, RAX);
    }

    // The call of `__sync_NAME` or `__atomic_NAME`, cur at its `(`. false: no such function.
    __device__ __noinline__ bool gen_atomic(const char* nm, uint32_t n, int depth, ExprVal& out) {
        const bool sync = dev_streq_cstr(nm, 7, "__sync_");
        const char* s = nm + (sync ? 7 : 9); n -= sync ? 7u : 9u;
        if (sync && n > 2u && s[n - 2u] == '_' && (s[n - 1u] == '1' || s[n - 1u] == '2' || s[n - 1u] == '4' || s[n - 1u] == '8')) n -= 2u;      // __sync_fetch_and_add_4
        const auto is = [&](const char* w) { return dev_streq_cstr(s, n, w); };
        // ---- fences ----
        if (is(sync ? "synchronize" : "thread_fence") || (!sync && is("signal_fence"))) {
            cur.match(TK_LPAREN);
            const int64_t o = sync || cur.kind() == TK_RPAREN ? 5 : atom_order(depth);
            while (cur.match(TK_COMMA)) gen_assign(depth + 1);
            cur.match(TK_RPAREN);
            a.x87(o == 5 && !is("signal_fence") ? ATOM_FENCE : ATOM_BARRIER);
            out = {TID_VOID, false, 0, 0};
            return true;
        }
        if (!sync && (is("always_lock_free") || is("is_lock_free"))) {
            cur.match(TK_LPAREN);
            const ExprVal v = gen_assign(depth + 1);
            emit_cast(ty_decay(*env, v.type_id), TID_U64);
            bi_skip_rest();
            a.mov_rr64(RCX, RAX); a.sub_ri64(RCX, 1); a.cmp_ri64(RCX, 8); a.setcc(CC_B, R11); a.movzx_rr8(R11, R11);      // 1 .. 8 and a power of two
            a.and_rr64(RCX, RAX); a.test_rr64(RCX, RCX); a.setcc(CC_E, RAX); a.movzx_rr8(RAX, RAX); a.and_rr64(RAX, R11);
            out = {TID_BOOL, false, 0, 0};
            return true;
        }
        // ---- the operation in the name ----
        enum { LOAD_N, STORE_N, XCHG_N, CAS_N, LOAD, STORE, XCHG, CAS, TAS, CLEAR, FETCH_OP, OP_FETCH, BOOL_CAS, VAL_CAS, LOCK_SET, LOCK_FREE, NONE };
        int w = NONE; uint8_t op = 0;
        const auto opname = [&](const char* x, uint32_t k) -> uint8_t {
            return dev_streq_cstr(x, k, "add") ? TK_PLUS : dev_streq_cstr(x, k, "sub") ? TK_MINUS : dev_streq_cstr(x, k, "and") ? TK_AMP : dev_streq_cstr(x, k, "or") ? TK_PIPE :
                   dev_streq_cstr(x, k, "xor") ? TK_CARET : dev_streq_cstr(x, k, "nand") ? TK_TILDE : 0;
        };
        if (sync) {
            if (is("bool_compare_and_swap")) w = BOOL_CAS; else if (is("val_compare_and_swap")) w = VAL_CAS; else if (is("lock_test_and_set")) w = LOCK_SET; else if (is("lock_release")) w = LOCK_FREE;
            else if (n > 10u && dev_streq_cstr(s, 10, "fetch_and_") && (op = opname(s + 10, n - 10u))) w = FETCH_OP;
            else if (n > 10u && dev_streq_cstr(s + n - 10u, 10, "_and_fetch") && (op = opname(s, n - 10u))) w = OP_FETCH;
        } else {
            if (is("load_n")) w = LOAD_N; else if (is("store_n")) w = STORE_N; else if (is("exchange_n")) w = XCHG_N; else if (is("compare_exchange_n")) w = CAS_N; else if (is("load")) w = LOAD; else if (is("store")) w = STORE;
            else if (is("exchange")) w = XCHG; else if (is("compare_exchange")) w = CAS; else if (is("test_and_set")) w = TAS; else if (is("clear")) w = CLEAR;
            else if (n > 6u && dev_streq_cstr(s, 6, "fetch_") && (op = opname(s + 6, n - 6u))) w = FETCH_OP;
            else if (n > 6u && dev_streq_cstr(s + n - 6u, 6, "_fetch") && (op = opname(s, n - 6u))) w = OP_FETCH;
        }
        if (w == NONE) return false;
        cur.match(TK_LPAREN);
        const int32_t pa = alloc_stack(8, 8), x = alloc_stack(8, 8), y = alloc_stack(8, 8), z = alloc_stack(8, 8);
        uint32_t t = atom_pointer(pa, depth);
        if (w == TAS || w == CLEAR) t = TID_U8;
        const uint32_t size = env->types[t].size;
        const bool whole = w == LOAD || w == STORE || w == XCHG || w == CAS;       // these take any type, as bytes
        if (!atom_size(size) || t == TID_VOID || (!whole && (ty_is_agg(env->types[t]) || ty_is_float(env->types[t]))) || ty_is_p32(env->types[t])) {
            atom_refuse();
            bi_skip_rest();
            out = {TID_I32, false, 0, 0};
            return true;
        }
        const uint8_t ix = atom_ix(size);
        out = {t, false, 0, 0};
        int64_t o = 5;
        const auto copy_in = [&](int32_t from, int32_t to) { a.mov_rm64(RCX, RBP, from); load_bytes(size, RCX); a.mov_mr64(RBP, to, RAX); };      // the bytes a pointer leads to
        switch (w) {
            case LOAD_N: case LOAD:
                if (w == LOAD) { cur.match(TK_COMMA); atom_pointer(x, depth); }
                if (cur.match(TK_COMMA)) o = atom_order(depth);
                cur.match(TK_RPAREN);
                a.mov_rm64(RDX, RBP, pa);
                atom_load_raw(size);
                if (w == LOAD) { a.mov_rm64(RCX, RBP, x); atom_put_raw(size, RCX, 0); out.type_id = TID_VOID; }
                else atom_from_raw(t);
                return true;
            case STORE_N: case STORE: case CLEAR: case LOCK_FREE:
                if (w == STORE_N) { cur.match(TK_COMMA); atom_value(t, x, depth); }
                else if (w == STORE) { cur.match(TK_COMMA); atom_pointer(y, depth); copy_in(y, x); }
                else { a.mov_ri64(RAX, 0); a.mov_mr64(RBP, x, RAX); }
                if (w == LOCK_FREE) o = 3;
                else if (cur.match(TK_COMMA)) o = atom_order(depth);
                bi_skip_rest();
                a.mov_rm64(RDX, RBP, pa);
                a.mov_rm64(RAX, RBP, x);
                atom_store_raw(size, o);
                out.type_id = TID_VOID;
                return true;
            case XCHG_N: case XCHG: case LOCK_SET: case TAS:
                if (w == TAS) { a.mov_ri64(RAX, 1); a.mov_mr64(RBP, x, RAX); }
                else if (w == XCHG) { cur.match(TK_COMMA); atom_pointer(y, depth); copy_in(y, x); cur.match(TK_COMMA); atom_pointer(z, depth); }
                else { cur.match(TK_COMMA); atom_value(t, x, depth); }
                if (cur.match(TK_COMMA)) atom_order(depth);
                bi_skip_rest();
                a.mov_rm64(RDX, RBP, pa);
                a.mov_rm64(RAX, RBP, x);
                a.x87((uint8_t)(ATOM_XCHG1 + ix));
                if (w == XCHG) { a.mov_rm64(RCX, RBP, z); atom_put_raw(size, RCX, 0); out.type_id = TID_VOID; }
                else atom_from_raw(t);
                if (w == TAS) out.type_id = TID_BOOL;
                return true;
            case CAS_N: case CAS: case BOOL_CAS: case VAL_CAS: {
                const bool sy = w == BOOL_CAS || w == VAL_CAS;
                cur.match(TK_COMMA);
                if (sy) atom_value(t, y, depth); else atom_pointer(x, depth);      // the expected value (x: where it is)
                cur.match(TK_COMMA);
                if (w == CAS) { atom_pointer(z, depth); copy_in(z, z); } else atom_value(t, z, depth);
                if (!sy) for (int i = 0; i < 3 && cur.match(TK_COMMA); i++) atom_order(depth);      // weak, and the two orders
                bi_skip_rest();
                if (!sy) copy_in(x, y);
                a.mov_rm64(RCX, RBP, z);
                a.mov_rm64(RDX, RBP, pa);
                a.mov_rm64(RAX, RBP, y);
                a.x87((uint8_t)(ATOM_CAS1 + ix));
                if (w == VAL_CAS) { atom_from_raw(t); return true; }
                a.setcc(CC_E, R11);
                a.movzx_rr8(R11, R11);
                if (!sy) {       // what was found goes to *expected if it was something else
                    a.mov_mr64(RBP, y, R11);
                    a.test_rr64(R11, R11);
                    const uint32_t j = a.jcc_rel32(CC_NE);
                    a.mov_rm64(RCX, RBP, x);
                    atom_put_raw(size, RCX, 0);
                    a.patch_branch(j, a.pos);
                    a.mov_rm64(RAX, RBP, y);
                } else a.mov_rr64(RAX, R11);
                out.type_id = TID_BOOL;
                return true;
            }
            default: {       // FETCH_OP, OP_FETCH
                if (env->types[t].kind == TY_BOOL) { atom_refuse(); bi_skip_rest(); return true; }
                // pointers count in bytes here
                const uint32_t it = env->types[t].kind == TY_PTR ? (uint32_t)TID_I64 : t;
                cur.match(TK_COMMA);
                const ExprVal v = gen_assign(depth + 1);
                emit_cast(ty_decay(*env, v.type_id), it);
                a.mov_mr64(RBP, x, RAX);
                if (cur.match(TK_COMMA)) atom_order(depth);
                bi_skip_rest();
                atom_rmw(it, op, pa, x, it, y, z);
                atom_result(it, w == FETCH_OP ? y : z);
                return true;
            }
        }
    }
    __device__ __noinline__ void load_bytes(uint32_t size, uint8_t base) {   // RAX = size bytes at [base], zero-extended
        if (size == 1u) a.movzx_rm8(RAX, base, 0); else if (size == 2u) a.movzx_rm16(RAX, base, 0); else if (size == 4u) a.mov_rm32(RAX, base, 0); else a.mov_rm64(RAX, base, 0);
    }
