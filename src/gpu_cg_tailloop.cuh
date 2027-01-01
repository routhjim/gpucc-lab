// A function whose last act is a call of itself jumps back to its start instead (docs/inlining.md, "The last call is the function itself").
//
//     int ack(int x, int y) { if (x == 0) return y + 1; return ack(x - 1, y ? ack(x, y - 1) : 1); }
//
// `return f(args);`, and `f(args);` as the last statement of a void function: the arguments are computed into temporaries, copied
// into the slots of the parameters, and control goes to the top of the body. It happens here and not in the optimizer because the
// inliner would otherwise copy the body into that very call; within such a copy the jump goes to the start of the copy.
//
// Nothing of the old activation may be reachable afterwards. tl_body() looks at the tokens of the whole body: no inline assembly, alloca,
// setjmp and the like, no compound literal, no address of a plain name. try_tail_loop() looks at what is in scope at the call: no array,
// aggregate, variable-length array or clean-up. Parameters are scalars; not for variadic functions.
//
// This part is used by k_classify_trivial (arch_d.cu) as well: calls that become jumps do not count as recursion there.
#pragma once

__device__ __forceinline__ uint32_t tl_close(const uint8_t* K, uint32_t p, uint32_t e) {   // p at an opening token: its partner (e if there is none)
    int d = 0;
    for (; p < e; p++) {
        const uint8_t k = __ldg(K + p);
        if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) d++;
        else if (k == TK_RPAREN || k == TK_RBRACE || k == TK_RBRACK) { if (--d == 0) return p; }
    }
    return e;
}

// Does the function end when control arrives at p? e: the closing brace of its body. Blocks that close on the way are taken for arms of
// `if`s or plain blocks: the caller makes sure that it is in no loop or switch.
__device__ __noinline__ bool tl_ends(const uint8_t* K, uint32_t p, uint32_t e) {
    while (p < e) {
        const uint8_t k = __ldg(K + p);
        if (k == TK_RBRACE || k == TK_SEMI) { p++; continue; }
        if (k == TK_RETURN) return p + 1u < e && __ldg(K + p + 1u) == TK_SEMI;
        if (k != TK_ELSE) return false;
        p++;                                       // over the other arm
        for (;;) {
            const uint8_t s = (p < e) ? __ldg(K + p) : (uint8_t)TK_EOF;
            if (s == TK_IF || s == TK_FOR || s == TK_WHILE || s == TK_SWITCH) {
                if (p + 1u >= e || __ldg(K + p + 1u) != TK_LPAREN) return false;
                p = tl_close(K, p + 1u, e) + 1u;
                continue;
            }
            if (s == TK_DO || s == TK_EOF) return false;
            if (s == TK_LBRACE) p = tl_close(K, p, e) + 1u;
            else {
                while (p < e && __ldg(K + p) != TK_SEMI) {
                    const uint8_t x = __ldg(K + p);
                    if (x == TK_RBRACE || x == TK_COLON) return false;
                    p = (x == TK_LPAREN || x == TK_LBRACE || x == TK_LBRACK) ? tl_close(K, p, e) + 1u : p + 1u;
                }
                p++;
            }
            if (p < e && __ldg(K + p) == TK_ELSE) { p++; continue; }
            break;
        }
    }
    return p == e;
}

// The number of calls of itself in the body [s, e] (its braces) that can become jumps; 0 as well if the body rules it out.
__device__ __noinline__ uint32_t tl_body(const uint8_t* K, const uint64_t* V, uint32_t s, uint32_t e, uint64_t self, bool is_void) {
    uint32_t n = 0u;
    for (uint32_t p = s + 1u; p < e; p++) {
        const uint8_t k = __ldg(K + p), b = __ldg(K + p - 1u), f = __ldg(K + p + 1u);
        if (k == TK_IDENT) {
            const uint64_t h = __ldg(V + p);
            if (h == self && f == TK_LPAREN) {
                const uint32_t c = tl_close(K, p + 1u, e);
                if (c + 1u < e && __ldg(K + c + 1u) == TK_SEMI &&
                    (b == TK_RETURN || (is_void && (b == TK_SEMI || b == TK_LBRACE || b == TK_RBRACE || b == TK_RPAREN || b == TK_ELSE) && tl_ends(K, c + 2u, e)))) n++;
            }
            else if (h == decl_fnv1a_cstr("alloca") || h == decl_fnv1a_cstr("__builtin_alloca_with_align") || h == decl_fnv1a_cstr("setjmp") || h == decl_fnv1a_cstr("_setjmp") ||
                     h == decl_fnv1a_cstr("__sigsetjmp") || h == decl_fnv1a_cstr("sigsetjmp") || h == decl_fnv1a_cstr("__builtin_setjmp") || h == decl_fnv1a_cstr("vfork") ||
                     h == decl_fnv1a_cstr("getcontext") || h == decl_fnv1a_cstr("__label__")) return 0u;
        }
        else if (k == TK_ASM || k == TK_BUILTIN_ALLOCA || k == TK_BUILTIN_RET_ADDR || k == TK_BUILTIN_FRAME_ADDR || k == TK_BUILTIN_VA_START) return 0u;
        else if (k == TK_LAND && f == TK_IDENT && b != TK_IDENT && b != TK_INT && b != TK_CHAR && b != TK_FLOAT && b != TK_STR && b != TK_RBRACK && b != TK_RPAREN) return 0u;   // &&label
        else if (k == TK_AMP && b != TK_IDENT && b != TK_INT && b != TK_CHAR && b != TK_FLOAT && b != TK_RBRACK) {
            uint32_t q = p + 1u;
            while (q < e && __ldg(K + q) == TK_LPAREN) q++;
            const uint8_t x = __ldg(K + q), y = __ldg(K + q + 1u);
            if (b == TK_RPAREN && x != TK_IDENT) continue;            // `(a) & 1`, or a cast in front of something that is no name
            if (x != TK_IDENT || (y != TK_ARROW && y != TK_LBRACK)) return 0u;
        }
        else if (k == TK_RPAREN && f == TK_LBRACE) {                   // `if (...) {` and its like, otherwise a compound literal
            int d = 0; uint32_t q = p;
            for (; q > s; q--) { const uint8_t x = __ldg(K + q); if (x == TK_RPAREN) d++; else if (x == TK_LPAREN && --d == 0) break; }
            const uint8_t x = __ldg(K + q - 1u);
            if (x != TK_IF && x != TK_FOR && x != TK_WHILE && x != TK_SWITCH) return 0u;
        }
    }
    return n;
}
