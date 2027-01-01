// Included inside the code generator (gpu_func_codegen.cuh); the idea and the rules are in gpu_cg_tailloop.cuh.

    // Called in front of the body of a function or of an inlined copy, before its parameters are bound: are there calls to turn into jumps?
    __device__ __noinline__ bool tl_wanted(uint32_t sid, const TypeRec& ft, const TokenStreamSoA* ts, uint32_t s, uint32_t e) const {
#ifdef GPUCC_ARCH_D_ONLY
        if (!cf_hosted_opt(env->compile_flags) || (env->tgt.fe_off & FE_NO_TAIL_LOOP) || (env->prof.mode & 1u) || par_desc || par_in_chunk || !ts) return false;
        if (sid >= env->num_syms || ft.kind != TY_FUNC || ft.is_variadic || ft.members_count > 8u || ft.members_start + ft.members_count > env->max_params || s >= e) return false;
        const SymRec& y = env->syms[sid];
        if (y.is_weak || y.is_alias || (y.linkage != LINK_STATIC && (env->tgt.fe_off & FE_NO_EXTERN_INLINE))) return false;   // (another definition may take its place)
        for (uint32_t i = 0; i < ft.members_count; i++) {
            const FuncParamRec& pr = env->params[ft.members_start + i];
            const TypeRec& t = env->types[pr.type_id];
            if (pr.name_len == 0u || !(ty_is_int(t) || t.kind == TY_PTR || t.kind == TY_F32 || t.kind == TY_F64) || ty_is_atomic(t) || ty_has_vla(*env, pr.type_id)) return false;
        }
        return tl_body(ts->d_kind, ts->d_val, s, e, y.name_hash, env->types[ft.base].kind == TY_VOID) != 0u;
#else
        return false;
#endif
    }
    __device__ __forceinline__ void tl_open(uint32_t sid, const int32_t* slot, const uint32_t* tid, uint32_t n) {
        const_memo_epoch++;
        fx_loop_in();
        tl = {loop_mark(), sid, n, loop_depth, se_depth, cur.end - 1u, slot, tid};
    }

    // A statement that begins with `return` or a name, in a body that tl_open() was called for
    __device__ __noinline__ bool try_tail_loop(int depth) {
        uint32_t p = cur.pos;
        const bool ret = cur.kind() == TK_RETURN;
        if (ret) p++;
        if (se_depth != tl.se || p + 3u >= cur.end || __ldg(cur.kinds + p) != TK_IDENT || __ldg(cur.kinds + p + 1u) != TK_LPAREN ||
            __ldg(cur.vals + p) != env->syms[tl.sym].name_hash || find_local(__ldg(cur.vals + p), nullptr, __ldg(cur.lens + p)) >= 0) return false;
        const uint32_t rp = tl_close(cur.kinds, p + 1u, cur.end);
        if (rp + 1u >= cur.end || __ldg(cur.kinds + rp + 1u) != TK_SEMI) return false;
        if (!ret && (env->types[ret_tid].kind != TY_VOID || loop_depth != tl.loops || !tl_ends(cur.kinds, rp + 2u, tl.end))) return false;
        if (has_cleanup_in(fn_local_base) || sc->seen_vla) return false;
        for (uint32_t i = fn_local_base; i < num_locals; i++) {        // (the address of a scalar: see tl_body)
            const LocalVar& l = sc->locals[i];
            if (l.kind >= 4u || (l.kind == 0u && (ty_is_agg(env->types[l.type_id]) || env->types[l.type_id].kind == TY_ARRAY || env->types[l.type_id].kind == TY_VA_LIST))) return false;
        }
        uint32_t as[8], ae[8], n = 0u;
        for (uint32_t q = p + 2u, b = q; q <= rp; ) {
            const uint8_t k = __ldg(cur.kinds + q);
            if (q == rp || k == TK_COMMA) {
                if (q == rp && n == 0u && b == q) break;
                if (n >= 8u || b == q) return false;
                as[n] = b; ae[n++] = q; b = ++q;
                continue;
            }
            q = (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) ? tl_close(cur.kinds, q, rp) + 1u : q + 1u;
        }
        if (n != tl.n) return false;
        int32_t tmp[8];
        const TokCursor at = cur;
        for (uint32_t i = 0; i < n; i++) {
            tmp[i] = 0;
            if (ae[i] == as[i] + 1u && __ldg(at.kinds + as[i]) == TK_IDENT) {      // the parameter itself: it stays as it is
                const int32_t l = find_local(__ldg(at.vals + as[i]), nullptr, __ldg(at.lens + as[i]));
                if (l >= 0 && sc->locals[l].kind == 0 && sc->locals[l].rbp_off == tl.slot[i]) continue;
            }
            const uint32_t t = tl.tid[i];
            tmp[i] = alloc_stack(env->types[t].size, env->types[t].align);
            cur.pos = as[i]; cur.end = ae[i];
            const ExprVal v = gen_assign(depth + 1);
            emit_cast(ty_decay(*env, v.type_id), t);
            emit_store(t, RBP, tmp[i]);
        }
        for (uint32_t i = 0; i < n; i++) if (tmp[i]) { emit_load(tl.tid[i], RBP, tmp[i]); emit_store(tl.tid[i], RBP, tl.slot[i]); }
        a.patch_branch(a.jmp_rel32(), tl.top);
        cur = at; cur.pos = rp + 2u;
        stmt_terminated = true;
        return true;
    }
