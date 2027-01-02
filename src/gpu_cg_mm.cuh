// ============================================================
// Vectors of 16 and 32 bytes and the intrinsics of include/?mmintrin.h. A part of struct FuncCodegen (included by gpu_func_codegen.cuh inside
// it). docs/intrinsics.md
//
// A value of a vector type (TY_VEC) is the address of its bytes in RAX, as for structures, so everything that copies structures is right for it.
// An intrinsic leaves its result in XMM0, stores it in a slot of its own and gives that address; vec_end says where the code of the last one ends.
// Who reads the value right behind it takes the store and the address back. Scratch: XMM0 to XMM3, RAX, RCX, RDX.
//
// __builtin_gpucc_mm(insn, spec, args...), written by the headers (scripts/gen_mmintrin.py makes them):
//   insn   a row of gpu_vec_ops.hpp, or VI_SET (a vector of scalars), VI_LOW (the low element, or the vector as it is)
//   spec   kinds of 4 bits: the result, then up to three arguments, a fourth in bits 20-23; bit 16: 32 bytes; bits 17-19: the condition of the
//          result when it is a flag: 1 e, 2 b, 3 a, 4 s, 5 o; from bit 24 on the immediate byte
//   kinds  0 none, 1-3 __m128 __m128d __m128i, 4-6 the same of 32 bytes, 7 int, 8 long long, 9 float, 10 double, 11 address of the memory
//          operand, 12 a constant that is the immediate byte, 13 a shift count: constant, or else an int for the form with a register,
//          14 unsigned int, 15 unsigned long long
//   VI_SET: bits 4-7 are the element: 1 char, 2 short, 4 int, 8 long long, 9 float, 10 double; bit 16: the first argument is element 0;
//          bit 17: one argument for all elements
// ============================================================
    __device__ __noinline__ void mm_insn(uint32_t insn, uint32_t l, uint8_t d, uint8_t s1, uint8_t s2, uint8_t imm, bool mem = false, uint8_t base = 0, int32_t disp = 0) {
        a.vec_insn(insn, l, d, s1, s2, imm, mem, base, disp);
        if (!(env->tgt.isa & TGT_AVX2)) a.vec_legacy();      // (the encoder then does without AVX)
    }
    __device__ __forceinline__ void mm_ld(uint8_t x, uint8_t base, int32_t disp, uint32_t size) { mm_insn(VI_VMOVUPS_LD, size == 32u, x, 0, 0, 0, true, base, disp); }
    __device__ __forceinline__ void mm_st(uint8_t base, int32_t disp, uint8_t x, uint32_t size) { mm_insn(VI_VMOVUPS_ST, size == 32u, 0, x, 0, 0, true, base, disp); }
    __device__ __forceinline__ void mm_mov(uint8_t d, uint8_t s, uint32_t size) { if (d != s && size == 16u) a.movsd_rr(d, s); else if (d != s && !a.mov_ymm(d, s)) mm_insn(VI_VMOVAPS, size == 32u, d, 0, s, 0); }
    // Eightbytes of a parameter or result: hi and n as in SysvClass
    __device__ __forceinline__ void abi_ld(uint8_t x, uint8_t base, int32_t disp, uint8_t hi, uint8_t n) { if (hi == SYSV_SSEUP) mm_ld(x, base, disp, n * 8u); else a.movsd_xm(x, base, disp); }
    __device__ __forceinline__ void abi_st(uint8_t base, int32_t disp, uint8_t x, uint8_t hi, uint8_t n) { if (hi == SYSV_SSEUP) mm_st(base, disp, x, n * 8u); else a.movsd_mx(base, disp, x); }

    // Does the file have the types of <immintrin.h>? Then vectors of 32 bytes live in registers over statements (the mark on their ops), no
    // vzeroupper may stand in the middle of a function, and the optimizer puts them in front of calls and returns (o2vz_stage).
    __device__ __noinline__ bool has_typedef(const char* s, uint32_t n) { uint64_t h = decl_fnv1a_cstr(s); return tu_find_sym(*env, cur.ts->d_src, env->sym_hash, h, s, n) >= 0; }
    __device__ __noinline__ bool mm32_unit() { return (env->tgt.isa & TGT_AVX2) != 0u && !is_kernel_model() && has_typedef("__m256i", 7); }
    __device__ __noinline__ bool va_vec() { return !is_kernel_model() && has_typedef("__m128", 6); }       // (may va_arg ask for a vector?)
    __device__ __noinline__ void mm_ld_rax(uint8_t x, uint32_t size) { mm_insn(VI_VMOVUPS_LD, size == 32u, x, 0, 0, vec_const == a.pos ? 1 : 0, true, RAX, 0); }   // (1: vec_is_const_load)
    __device__ __noinline__ ExprVal mm_result(uint32_t tid) {     // XMM0
        const uint32_t sz = env->types[tid].size;
        const int32_t s = alloc_stack(sz, 16);
        mm_st(RBP, s, XMM0, sz);
        a.lea(RAX, RBP, s, sz);
        vec_end = a.pos;
        return {tid, false, 0, 0};
    }
    // Where the value is whose address the last ops left in RAX. 0: at [RAX]; 1: at [rbp + slot], the `lea` is taken back; 2: in XMM0 as well
    __device__ __noinline__ int mm_where(int32_t& slot) {
        const uint32_t p = a.pos;
        if (!a.take_frame_lea(slot)) return 0;
        return vec_end == p ? 2 : 1;
    }
    __device__ __noinline__ void mm_load(uint8_t x, uint32_t size) {       // the value at [RAX] -> x
        int32_t s = 0;
        const int w = mm_where(s);
        if (w == 2 && a.drop_vec_store(s)) { mm_mov(x, XMM0, size); return; }
        if (w) mm_ld(x, RBP, s, size); else mm_ld_rax(x, size);
    }
    __device__ __noinline__ void mm_copy(uint8_t base, int32_t disp, uint32_t size) {    // [RAX] -> [base + disp], RAX = that address
        const bool pr = base == RCX && a.drop_pop_rcx();
        if (pr && vec_end == a.pos + 1u) vec_end = UINT32_MAX;
        mm_load(XMM0, size);
        if (pr) a.pop(RCX);
        mm_st(base, disp, XMM0, size);
        a.lea(RAX, base, disp, size);
    }
    __device__ __noinline__ void mm_refuse() { tu_unsupported(*env, 0u, 0u); }

    __device__ __noinline__ uint32_t mm_arg_end() const {
        uint32_t p = cur.pos;
        for (int d = 0; p < cur.end; p++) {
            const uint8_t k = __ldg(cur.kinds + p);
            if (k == TK_LPAREN || k == TK_LBRACK || k == TK_LBRACE) d++;
            else if (k == TK_RPAREN || k == TK_RBRACK || k == TK_RBRACE) { if (d-- == 0) break; }
            else if (k == TK_COMMA && d == 0) break;
        }
        return p;
    }
    __device__ __noinline__ void mm_skip_call() { while (cur.pos < cur.end) { cur.pos = mm_arg_end(); if (cur.kind() != TK_COMMA) break; cur.pos++; } cur.match(TK_RPAREN); }
    // The constant at [s, e) as the bytes of an element
    __device__ __noinline__ bool mm_const(uint32_t s, uint32_t e, uint32_t el, uint64_t& bits) {
        int64_t v = 0;
        if (el <= 8u) { if (!is_range_pure_const(s, e, v)) return false; bits = (uint64_t)v; return true; }
        while (e > s + 2u && __ldg(cur.kinds + s) == TK_LPAREN && __ldg(cur.kinds + e - 1u) == TK_RPAREN) { s++; e--; }
        bool neg = false;
        if (s < e && __ldg(cur.kinds + s) == TK_MINUS) { neg = true; s++; }
        if (e != s + 1u) return false;
        double d = 0.0;
        const uint8_t k = __ldg(cur.kinds + s);
        const uint64_t tv = __ldg(cur.vals + s);
        if (k == TK_FLOAT) { const TokCursor c{cur.ts, s, e, cur.dscr}; if (c.tok_flags() & (TF_LDOUBLE | TF_CHAR16)) return false; memcpy(&d, &tv, 8); if (c.tok_flags() & TF_FLOAT32) d = (double)(float)d; }
        else if (k == TK_INT && tv < (1ull << 24)) { if (neg && tv == 0u) return false; d = (double)tv; }
        else return false;
        if (neg) d = -d;
        if (el == 9u) { const float f = (float)d; uint32_t b; memcpy(&b, &f, 4); bits = b; } else memcpy(&bits, &d, 8);
        return true;
    }
    __device__ __noinline__ void mm_splat(uint32_t el, uint32_t l) {   // RAX or the low element of XMM0 -> every element of XMM0
        const bool v2 = (env->tgt.isa & TGT_AVX2) != 0u || l;
        if (el <= 8u) {
            if (!v2 && el <= 2u) {
                if (el == 1u) a.movzx_rr8(RAX, RAX); else a.movzx_rr16(RAX, RAX);
                a.imul_rri64(RAX, RAX, el == 1u ? 0x01010101 : 0x00010001);
            }
            mm_insn(el == 8u ? VI_VMOVQ_GX : VI_VMOVD_GX, 0, XMM0, 0, RAX, 0);
            if (v2) mm_insn(el == 1u ? VI_VPBROADCASTB : el == 2u ? VI_VPBROADCASTW : el == 4u ? VI_VPBROADCASTD : VI_VPBROADCASTQ, l, XMM0, 0, XMM0, 0);
            else if (el == 8u) mm_insn(VI_VPUNPCKLQDQ, 0, XMM0, XMM0, XMM0, 0);
            else mm_insn(VI_VPSHUFD, 0, XMM0, 0, XMM0, 0);
        } else if (v2 && (el == 9u || l)) mm_insn(el == 9u ? VI_VBROADCASTSS : VI_VBROADCASTSD, l, XMM0, 0, XMM0, 0);
        else if (el == 9u) mm_insn(VI_VSHUFPS, 0, XMM0, XMM0, XMM0, 0);
        else mm_insn(VI_VUNPCKLPD, 0, XMM0, XMM0, XMM0, 0);
    }
    __device__ __noinline__ ExprVal gen_mm_set(uint32_t spec, int depth) {
        const uint32_t tid = TID_M128 + (spec & 15u) - 1u, sz = env->types[tid].size, el = (spec >> 4) & 15u;
        const uint32_t eb = el == 9u ? 4u : el == 10u ? 8u : el, lanes = sz / eb;
        const bool fwd = (spec >> 16) & 1u, splat = (spec >> 17) & 1u;
        const uint32_t n = splat ? 1u : lanes, start = cur.pos;
        // all constant?
        bool con = true, zero = true;
        uint64_t bits = 0;
        for (uint32_t i = 0; i < n && con; i++) {
            if (!cur.match(TK_COMMA)) { con = false; break; }
            const uint32_t e = mm_arg_end();
            con = mm_const(cur.pos, e, el, bits);
            if (con && (eb == 8u ? bits : bits & ((1ull << (8u * eb)) - 1u)) != 0u) zero = false;
            cur.pos = e;
        }
        if (con && zero) { cur.match(TK_RPAREN); if (sz == 32u) mm_insn(VI_VXORPS, 1, XMM0, XMM0, XMM0, 0); else a.pxor_xx(XMM0, XMM0); return mm_result(tid); }
        if (con) {
            cur.pos = start;
            const uint32_t ro = tu_alloc_rodata(*env, sz, sz);
            const bool fits = ro < env->rodata_cap && env->rodata_cap - ro >= sz;
            for (uint32_t i = 0; i < n; i++) {
                cur.match(TK_COMMA);
                const uint32_t e = mm_arg_end();
                mm_const(cur.pos, e, el, bits);
                cur.pos = e;
                for (uint32_t k = 0; k < (splat ? lanes : 1u) && fits; k++) memcpy(env->rodata + ro + eb * (splat ? k : fwd ? i : n - 1u - i), &bits, eb);
            }
            cur.match(TK_RPAREN);
            a.lea_rip_reloc(RAX, ro, 0, REL_RODATA);
            vec_const = a.pos;
            return {tid, false, 0, 0};
        }
        cur.pos = start;
        const uint32_t et = el == 1u ? TID_I8 : el == 2u ? TID_I16 : el == 4u ? TID_I32 : el == 8u ? TID_I64 : el == 9u ? TID_F32 : TID_F64;
        const int32_t base = splat ? 0 : alloc_stack(8u * n, 8);          // element i at base + 8 * i
        for (uint32_t i = 0; i < n; i++) {
            if (!cur.match(TK_COMMA)) { mm_refuse(); mm_skip_call(); return {tid, false, 0, 0}; }
            const ExprVal v = gen_assign(depth + 1);
            emit_cast(ty_decay(*env, v.type_id), et);
            if (splat) break;
            const int32_t s = base + 8 * (int32_t)(fwd ? i : n - 1u - i);
            if (el == 9u) a.movss_mx(RBP, s, XMM0); else if (el == 10u) a.movsd_mx(RBP, s, XMM0); else a.mov_mr64(RBP, s, RAX);
        }
        cur.match(TK_RPAREN);
        if (splat) { mm_splat(el, sz == 32u); return mm_result(tid); }
        for (uint32_t h = sz / 16u; h-- > 0u;) {
            const int32_t b = base + (int32_t)(h * 8u * (16u / eb));
            if (el == 9u) {
                for (uint32_t x = 0; x < 4u; x++) a.movss_xm((uint8_t)x, RBP, b + 8 * (int32_t)x);
                mm_insn(VI_VUNPCKLPS, 0, XMM0, XMM0, XMM1, 0); mm_insn(VI_VUNPCKLPS, 0, XMM2, XMM2, XMM3, 0);
                mm_insn(VI_VMOVLHPS, 0, XMM0, XMM0, XMM2, 0);
            } else if (el == 10u) {
                a.movsd_xm(XMM0, RBP, b); a.movsd_xm(XMM1, RBP, b + 8);
                mm_insn(VI_VUNPCKLPD, 0, XMM0, XMM0, XMM1, 0);
            } else {
                const uint32_t q = 8u / eb;
                for (uint32_t x = 2u; x-- > 0u;) {
                    for (uint32_t i = q; i-- > 0u;) {
                        const int32_t s = b + 8 * (int32_t)(x * q + i);
                        const uint8_t r = i + 1u == q ? RAX : RCX;
                        if (r == RCX) a.shl_i64(RAX, (uint8_t)(8u * eb));
                        if (eb == 1u) a.movzx_rm8(r, RBP, s); else if (eb == 2u) a.movzx_rm16(r, RBP, s); else if (eb == 4u) a.mov_rm32(r, RBP, s); else a.mov_rm64(r, RBP, s);
                        if (r == RCX) a.or_rr64(RAX, RCX);
                    }
                    mm_insn(VI_VMOVQ_GX, 0, x ? XMM1 : XMM0, 0, RAX, 0);
                }
                mm_insn(VI_VPUNPCKLQDQ, 0, XMM0, XMM0, XMM1, 0);
            }
            if (sz == 32u && h) { const int32_t up = alloc_stack(16, 16); mm_st(RBP, up, XMM0, 16); vec_up = up; }
        }
        if (sz == 32u) { mm_ld(XMM1, RBP, vec_up, 16); mm_insn(VI_VINSERTF128, 1, XMM0, XMM0, XMM1, 1); }
        return mm_result(tid);
    }
    // The shift by a count in a register that belongs to one by an immediate
    __device__ static __noinline__ uint32_t mm_shift_x(uint32_t insn) {
        switch (insn) {
            case VI_VPSLLW_I: return VI_VPSLLW_X; case VI_VPSRLW_I: return VI_VPSRLW_X; case VI_VPSRAW_I: return VI_VPSRAW_X;
            case VI_VPSLLD_I: return VI_VPSLLD_X; case VI_VPSRLD_I: return VI_VPSRLD_X; case VI_VPSRAD_I: return VI_VPSRAD_X;
            case VI_VPSLLQ_I: return VI_VPSLLQ_X; case VI_VPSRLQ_I: return VI_VPSRLQ_X;
            default: return 0u;
        }
    }
    __device__ __noinline__ ExprVal gen_gpucc_mm(int depth) {
        cur.pos++; cur.match(TK_LPAREN);
        uint32_t insn = 0, spec = 0;
        if (cur.kind() == TK_INT) { insn = (uint32_t)cur.tok_val(); cur.pos++; }
        cur.match(TK_COMMA);
        if (cur.kind() == TK_INT) { spec = (uint32_t)cur.tok_val(); cur.pos++; }
        if (is_kernel_model() || (env->compile_flags & CF_NO_SSE) || (insn < VI_SET && !vec_insn_info(insn))) { mm_refuse(); mm_skip_call(); return {TID_I32, false, 0, 0}; }
        if (insn == VI_SET) return gen_mm_set(spec, depth);
        const uint32_t rk = spec & 15u, l = (spec >> 16) & 1u;
        uint32_t imm = spec >> 24;
        int32_t s0 = 0, s1 = 0, s2 = 0;      // the slots of the arguments; live: the one in XMM0 or RAX
        int live = -1;
        uint32_t nv = 0;                     // vector and floating arguments
        auto kind_of = [&](uint32_t i) { return i < 3u ? (spec >> (4u + 4u * i)) & 15u : i == 3u ? (spec >> 20) & 15u : 0u; };
        auto is_x = [](uint32_t k) { return k <= 6u || k == 9u || k == 10u || k == 13u; };
        for (uint32_t i = 0; i < 4u; i++) {
            const uint32_t k = kind_of(i);
            if (!k) break;
            const bool last = !kind_of(i + 1u);
            if (!cur.match(TK_COMMA)) { mm_refuse(); break; }
            int32_t s = 0;
            if (k == 12u || k == 13u) {
                const uint32_t e = mm_arg_end();
                int64_t c = 0;
                if (is_range_pure_const(cur.pos, e, c)) {
                    if (k == 12u && (c < 0 || c > (int64_t)(spec >> 24))) { tu_diag(*env, TUD_INTRINSIC); mm_skip_call(); return {TID_I32, false, 0, 0}; }
                    if (k == 13u && (c < 0 || c > 255)) c = 255;
                    imm = (uint32_t)c & 255u; cur.pos = e;
                    continue;
                }
                insn = mm_shift_x(insn);
                if (k == 12u || !insn) { tu_diag(*env, TUD_INTRINSIC); mm_skip_call(); return {TID_I32, false, 0, 0}; }
                const ExprVal v = gen_assign(depth + 1);
                emit_cast(ty_decay(*env, v.type_id), TID_U32);
                mm_insn(VI_VMOVD_GX, 0, XMM0, 0, RAX, 0);
                nv++; live = (int)i;
                break;
            }
            const ExprVal v = gen_assign(depth + 1);
            const uint32_t vt = ty_decay(*env, v.type_id);
            if (k <= 6u) {
                const uint32_t sz = k <= 3u ? 16u : 32u;
                nv++;
                if (!ty_is_vec(env->types[vt]) || env->types[vt].size != sz) { mm_refuse(); mm_skip_call(); return {TID_I32, false, 0, 0}; }
                if (last) { mm_load(XMM0, sz); live = (int)i; }
                else if (!mm_where(s)) { mm_ld_rax(XMM0, sz); s = alloc_stack(sz, 16); mm_st(RBP, s, XMM0, sz); }
            } else {
                if (k != 11u) emit_cast(vt, k == 7u ? TID_I32 : k == 14u ? TID_U32 : k == 8u ? TID_I64 : k == 15u ? TID_U64 : k == 9u ? TID_F32 : TID_F64);
                if (k == 9u || k == 10u) nv++;
                if (last) live = (int)i;
                else {
                    s = alloc_stack(8, 8);
                    if (k == 9u) a.movss_mx(RBP, s, XMM0); else if (k == 10u) a.movsd_mx(RBP, s, XMM0); else a.mov_mr64(RBP, s, RAX);
                }
            }
            if (i == 0u) s0 = s; else if (i == 1u) s1 = s; else s2 = s;
        }
        cur.match(TK_RPAREN);
        const uint32_t in = vec_insn_info(insn), form = VX_FORM(in);
        const uint32_t rt = rk <= 6u ? TID_VOID : rk == 7u ? TID_I32 : rk == 8u ? TID_I64 : rk == 9u ? TID_F32 : rk == 10u ? TID_F64 : rk == 14u ? TID_U32 : TID_U64;
        if (insn != VI_LOW && form >= VF_GGG && form <= VF_GDG) {          // between general registers: the last argument is in RAX
            uint8_t first = RCX, second = RAX;
            if (form == VF_GDG) { a.mov_rr64(RCX, RAX); first = RAX; second = RCX; }
            if (form == VF_GGG || form == VF_GDG) { if (kind_of(0) == 15u || kind_of(0) == 8u) a.mov_rm64(first, RBP, s0); else a.mov_rm32(first, RBP, s0); }
            mm_insn(insn, 0, RAX, 0, second, 0, false, form == VF_GGG ? first : 0, 0);
            if (rk == 7u) a.movsxd_rr(RAX, RAX);
            return {rt, false, 0, 0};
        }
        // The arguments into registers: the one in XMM0 stays there, the others take XMM1 and XMM2
        uint8_t r0 = XMM0, r1 = XMM0, r2 = XMM0, nx = 0;       // of the first, second and third vector argument
        bool mem = false, gpr = false;
        const bool lx = live >= 0 && is_x(kind_of((uint32_t)live));
        uint8_t free_x = lx ? 1 : 0;
        for (uint32_t i = 0; i < 3u; i++) {
            const uint32_t k = kind_of(i);
            if (!k) break;
            if ((k == 12u || k == 13u) && live != (int)i) continue;
            const int32_t s = i == 0u ? s0 : i == 1u ? s1 : s2;
            const bool isx = is_x(k);
            uint8_t x = XMM0;
            if (live != (int)i) {
                if (isx) { x = free_x++; if (k <= 6u) mm_ld(x, RBP, s, k <= 3u ? 16u : 32u); else if (k == 9u) a.movss_xm(x, RBP, s); else a.movsd_xm(x, RBP, s); }
                else a.mov_rm64(RAX, RBP, s);
            }
            if (isx) { if (nx == 0) r0 = x; else if (nx == 1) r1 = x; else r2 = x; nx++; }
            else if (k == 11u) mem = true; else gpr = true;
        }
        if (insn == VI_LOW) return rk <= 6u ? mm_result(TID_M128 + rk - 1u) : ExprVal{rk == 9u ? TID_F32 : TID_F64, false, 0, 0};
        const bool fma = (VX_FLAGS(in) & VXF_FMA) != 0u;
        if ((VX_FLAGS(in) & VXF_IS4) && form != VF_MR) imm = (uint32_t)r2 << 4;
        if (form >= VF_FLG) {
            if (VX_FLAGS(in) & VXF_ELEN) { a.mov_rr64(RDX, RAX); a.shr_i64(RDX, 32); a.mov_rr32(RAX, RAX); }      // (two lengths in one argument)
            mm_insn(insn, form == VF_FLG ? l : 0u, 0, r0, r1, (uint8_t)imm);
            const uint32_t c = (spec >> 17) & 7u;
            if (c) { a.setcc(c == 1u ? CC_E : c == 2u ? CC_B : c == 3u ? CC_A : c == 4u ? 8 : 0, RAX); a.movzx_rr8(RAX, RAX); return {TID_I32, false, 0, 0}; }
            if (form == VF_STRM) return mm_result(TID_M128I);
            a.movsxd_rr(RAX, RCX);
            return {TID_I32, false, 0, 0};
        }
        switch (form) {
            case VF_RVM: if (fma) { mm_insn(insn, l, r0, r1, r2, 0, mem, RAX, 0); mm_mov(XMM0, r0, l ? 32u : 16u); } else mm_insn(insn, l, XMM0, r0, nx > 1 ? r1 : r0, (uint8_t)imm, mem, RAX, 0); break;
            case VF_RM:  mm_insn(insn, l, XMM0, 0, r0, (uint8_t)imm, mem, RAX, 0); break;
            case VF_MR:  mm_insn(insn, l, XMM0, form == VF_MR && (VX_FLAGS(in) & VXF_IS4) ? r1 : r0, 0, (uint8_t)((VX_FLAGS(in) & VXF_IS4) ? (uint32_t)r0 << 4 : imm), mem, RAX, 0); break;      // (a masked store: address, mask, value)
            case VF_VMI: mm_insn(insn, l, XMM0, r0, 0, (uint8_t)imm); break;
            case VF_GX:  mm_insn(insn, 0, XMM0, 0, RAX, 0); break;
            case VF_RVG: mm_insn(insn, 0, XMM0, r0, RAX, (uint8_t)imm); break;
            case VF_XG:  mm_insn(insn, 0, RAX, r0, 0, (uint8_t)imm); break;
            case VF_GR:  mm_insn(insn, l, RAX, 0, r0, (uint8_t)imm); break;
            default:     mm_insn(insn, 0, VX_DIGIT(in), 0, 0, 0, mem, RAX, 0); break;
        }
        (void)gpr;
        if (rk == 0u) return {TID_VOID, false, 0, 0};
        if (rk <= 6u) return mm_result(TID_M128 + rk - 1u);
        if (rk == 7u && insn != VI_VPEXTRW && insn != VI_VPMOVMSKB && insn != VI_VMOVMSKPS && insn != VI_VMOVMSKPD && insn != VI_VPEXTRB) a.movsxd_rr(RAX, RAX);
        return {rt, false, 0, 0};
    }

    // GNU C's operators on two vectors of the same type: the addresses are in RCX and RAX. Others, and a vector with a scalar, are refused.
    __device__ __noinline__ uint32_t emit_vec_op(uint8_t op, uint32_t ltid, uint32_t rtid) {
        const TypeRec &lt = env->types[ltid], &rt = env->types[rtid];
        uint32_t in = 0, imm = 0;
        bool swap = false, inv = false;
        if (ty_is_vec(lt) && ty_is_vec(rt) && lt.size == rt.size && env->types[lt.base].kind == env->types[rt.base].kind) {
            const TypeRec& et = env->types[lt.base];
            const uint32_t e = et.size, ix = e == 1u ? 0u : e == 2u ? 1u : e == 4u ? 2u : 3u;
            if (ty_is_float(et)) {
                const bool d = e == 8u;
                switch (op) {
                    case TK_PLUS: in = d ? VI_VADDPD : VI_VADDPS; break;
                    case TK_MINUS: in = d ? VI_VSUBPD : VI_VSUBPS; break;
                    case TK_STAR: in = d ? VI_VMULPD : VI_VMULPS; break;
                    case TK_SLASH: in = d ? VI_VDIVPD : VI_VDIVPS; break;
                    default: break;
                }
            } else {
                switch (op) {
                    case TK_PLUS: in = VI_VPADDB + ix; break;
                    case TK_MINUS: in = VI_VPSUBB + ix; break;
                    case TK_AMP: in = VI_VPAND; break;
                    case TK_PIPE: in = VI_VPOR; break;
                    case TK_CARET: in = VI_VPXOR; break;
                    case TK_STAR: in = e == 2u ? VI_VPMULLW : e == 4u && (lt.size == 32u || (env->tgt.isa & TGT_AVX2)) ? VI_VPMULLD : 0u; break;
                    default: break;
                }
            }
        }
        (void)imm; (void)swap; (void)inv;
        if (!in) { mm_refuse(); return ltid; }
        const bool pr = a.drop_pop_rcx();
        if (pr && vec_end == a.pos + 1u) vec_end = UINT32_MAX;
        mm_load(XMM0, lt.size);
        if (pr) a.pop(RCX);
        mm_ld(XMM1, RCX, 0, lt.size);
        mm_insn(in, lt.size == 32u, XMM0, XMM1, XMM0, 0);
        mm_result(ltid);
        return ltid;
    }
