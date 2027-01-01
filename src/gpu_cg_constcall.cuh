// ============================================================
// Library look-ups out of loops (docs/facts.md, "Calls that return the same pointer"). A part of struct FuncCodegen
// (included by gpu_func_codegen.cuh inside it).
//
// __ctype_b_loc, __ctype_tolower_loc, __ctype_toupper_loc and __errno_location (behind isspace() and its relatives,
// and errno) take nothing and return the same pointer every time in one thread. In a loop one call in front of it will do:
// the pointer goes to a frame slot, each call in the loop becomes a load of it, and a loop that had no other call
// has all registers to itself. What the pointer points to is loaded again as before (uselocale() may change it).
//
//   fx_loop_in    leaves CC_OPS dead ops and a slot in front of the loop, if the file's live code names one of the
//                 functions at all (the prototype of a function nobody names has no type);
//   gen_call      marks such a call (IRF_CALL_CONST) and notes its place;
//   fx_loop_out   looks at what the loop became: the function of the first call that is not on a cold path moves into the
//                 dead ops, in the same shape, so that the loop around this one can move it again.
//
// Not when control can enter the loop other than at its top (a label, a case of a switch around it): the slot would be
// unset there. Inlined bodies need no check: they are entered at their top, and the loops in them come here by themselves.
// Off: GPUCC_FE_OFF=8. Test: tests/hip/constcall.c.
// ============================================================
#define CC_OPS  8u    // the call as gen_call emits it, and the store
#define CC_MAXD 8     // loops inside each other
    struct CcLoop { uint32_t at, tok; int32_t slot, frame; };
    CcLoop   cc_loop[CC_MAXD];
    uint32_t cc_on;        // 1: a <ctype.h> table, 2: errno in this function's own text
    uint32_t cc_last;      // place behind the last call of this kind

    __device__ __noinline__ bool cc_named(const char* nm, uint32_t nl, uint64_t h) const {
        const int32_t sid = tu_find_sym(*env, cur.ts->d_src, env->sym_hash, h, nm, nl);
        if (sid < 0 || (uint32_t)sid >= env->num_syms) return false;
        const SymRec& s = env->syms[sid];
        return s.kind == SYM_FUNC && s.linkage == LINK_EXTERN && !s.is_defined && s.type_id != UINT32_MAX;
    }
    // At the start of a function (or of a part of one)
    __device__ __noinline__ void cc_setup() {
        cc_on = 0u; cc_last = 0u;
        for (int i = 0; i < CC_MAXD; i++) cc_loop[i].at = UINT32_MAX;
#ifdef GPUCC_ARCH_D_ONLY
        if (!cf_hosted_opt(env->compile_flags) || !(env->fx & FXE_RECORD) || (env->tgt.fe_off & FE_NO_CONST_CALL)) return;
        static constexpr uint64_t HB = decl_fnv1a_cstr("__ctype_b_loc"), HL = decl_fnv1a_cstr("__ctype_tolower_loc"),
                                  HU = decl_fnv1a_cstr("__ctype_toupper_loc"), HE = decl_fnv1a_cstr("__errno_location");
        if (cc_named("__ctype_b_loc", 13u, HB) || cc_named("__ctype_tolower_loc", 19u, HL) || cc_named("__ctype_toupper_loc", 19u, HU)) cc_on = 1u;
        else if (cc_named("__errno_location", 16u, HE))
            for (uint32_t p = cur.pos; p < cur.end; p++)
                if (__ldg(cur.kinds + p) == TK_IDENT && __ldg(cur.vals + p) == HE) { cc_on = 2u; break; }
#endif
    }
    __device__ __noinline__ void cc_loop_in() {
#ifdef GPUCC_ARCH_D_ONLY
        if (fx_depth < 1 || fx_depth > CC_MAXD) return;
        CcLoop& l = cc_loop[fx_depth - 1];
        l.frame = frame_used;
        l.slot = alloc_stack(8, 8);
        l.at = a.pos; l.tok = cur.pos;
        for (uint32_t i = 0; i < CC_OPS; i++) a.nop();
#endif
    }
    __device__ __noinline__ void cc_loop_out() {
#ifdef GPUCC_ARCH_D_ONLY
        if (fx_depth < 1 || fx_depth > CC_MAXD) return;
        CcLoop& l = cc_loop[fx_depth - 1];
        const uint32_t at = l.at;
        l.at = UINT32_MAX;
        if (at == UINT32_MAX) return;
        const bool any = cc_last > at && !a.overflow && !range_is_entered(l.tok, cur.pos);
        if (!any || !a.cc_move(at, l.slot)) { if (frame_used == -l.slot) frame_used = l.frame; }
#endif
    }
