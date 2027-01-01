#pragma once
// The functions with a name `__builtin_...` that have no token of their own (the others are in lex_kw_hash): one table of what each is, the
// type of its result and the types its arguments are converted to. docs/inlining.md has the list for users.
//   ret, args: v void, i int, l long, u unsigned long, p pointer, T the floating type of the name (double; float with f, long double with l
//   behind the name), E long double, . = any further arguments as they are
#include "common.cuh"
enum BiOp : uint8_t {
    BI_NONE, BI_LIB,                                              // the library function of that name
    BI_POWI,                                                      // __powisf2, __powidf2, __powixf2 of libgcc
    BI_GT, BI_GE, BI_LT, BI_LE, BI_LG, BI_UNORD,                  // comparisons without an exception; types as for `+`
    BI_COPYSIGN, BI_INF, BI_NANS, BI_FABS,
    BI_NORMAL, BI_SUBNORMAL, BI_ZERO, BI_SIGNALING, BI_NAN, BI_ISINF, BI_FINITE, BI_SIGN, BI_FPCLASSIFY,      // of the argument's own type, or of T
    BI_PARITY, BI_CLRSB,                                          // names with l and ll
    BI_BITREV, BI_ROTL, BI_ROTR,                                  // names with the width; the stdc_ forms have the type of the argument
    BI_ASSUME, BI_EXPECT_P, BI_PASS, BI_CLASSIFY, BI_ALLOCA, BI_CACHE,
    BI_PAUSE, BI_RDTSC, BI_MFENCE,
    BI_OVF                                                        // __builtin_[su](add|sub|mul)[l|ll]_overflow, __builtin_(add|sub|mul)_overflow_p
};
struct BiRec { char nm[24]; uint8_t op, sfx; char ret; char args[7]; };      // sfx 1: also with the ending of a floating type, 2: with l and ll
struct BiUse { uint8_t op = BI_NONE, fp = 2, w = 0; char ret = 'i'; const char* args = ""; bool named = false; };   // fp: 1 float, 2 double, 3 long double; named: an ending gave it; w: see bi_find

__host__ __device__ inline const BiRec* bi_table(uint32_t& n) {
    static constexpr BiRec T[] = {
        {"abort", BI_LIB, 0, 'v', ""}, {"exit", BI_LIB, 0, 'v', "i"}, {"_exit", BI_LIB, 0, 'v', "i"}, {"_Exit", BI_LIB, 0, 'v', "i"}, {"free", BI_LIB, 0, 'v', "p"},
        {"printf", BI_LIB, 0, 'i', "p."}, {"fprintf", BI_LIB, 0, 'i', "pp."}, {"sprintf", BI_LIB, 0, 'i', "pp."}, {"snprintf", BI_LIB, 0, 'i', "pup."}, {"vprintf", BI_LIB, 0, 'i', "pp"}, {"vfprintf", BI_LIB, 0, 'i', "ppp"},
        {"vsprintf", BI_LIB, 0, 'i', "ppp"}, {"vsnprintf", BI_LIB, 0, 'i', "pupp"}, {"scanf", BI_LIB, 0, 'i', "p."}, {"fscanf", BI_LIB, 0, 'i', "pp."}, {"sscanf", BI_LIB, 0, 'i', "pp."}, {"vscanf", BI_LIB, 0, 'i', "pp"},
        {"vfscanf", BI_LIB, 0, 'i', "ppp"}, {"vsscanf", BI_LIB, 0, 'i', "ppp"}, {"puts", BI_LIB, 0, 'i', "p"}, {"putchar", BI_LIB, 0, 'i', "i"}, {"fputs", BI_LIB, 0, 'i', "pp"}, {"fputc", BI_LIB, 0, 'i', "ip"}, {"putc", BI_LIB, 0, 'i', "ip"},
        {"fwrite", BI_LIB, 0, 'u', "puup"}, {"printf_unlocked", BI_LIB, 0, 'i', "p."}, {"fprintf_unlocked", BI_LIB, 0, 'i', "pp."}, {"puts_unlocked", BI_LIB, 0, 'i', "p"}, {"putchar_unlocked", BI_LIB, 0, 'i', "i"},
        {"fputs_unlocked", BI_LIB, 0, 'i', "pp"}, {"fputc_unlocked", BI_LIB, 0, 'i', "ip"}, {"fwrite_unlocked", BI_LIB, 0, 'u', "puup"},
        {"malloc", BI_LIB, 0, 'p', "u"}, {"calloc", BI_LIB, 0, 'p', "uu"}, {"realloc", BI_LIB, 0, 'p', "pu"}, {"aligned_alloc", BI_LIB, 0, 'p', "uu"},
        {"memcmp", BI_LIB, 0, 'i', "ppu"}, {"memcpy", BI_LIB, 0, 'p', "ppu"}, {"memmove", BI_LIB, 0, 'p', "ppu"}, {"memset", BI_LIB, 0, 'p', "piu"}, {"memchr", BI_LIB, 0, 'p', "piu"}, {"mempcpy", BI_LIB, 0, 'p', "ppu"},
        {"bcmp", BI_LIB, 0, 'i', "ppu"}, {"bcopy", BI_LIB, 0, 'v', "ppu"}, {"bzero", BI_LIB, 0, 'v', "pu"}, {"index", BI_LIB, 0, 'p', "pi"}, {"rindex", BI_LIB, 0, 'p', "pi"},
        {"strlen", BI_LIB, 0, 'u', "p"}, {"strnlen", BI_LIB, 0, 'u', "pu"}, {"strcmp", BI_LIB, 0, 'i', "pp"}, {"strncmp", BI_LIB, 0, 'i', "ppu"}, {"strcasecmp", BI_LIB, 0, 'i', "pp"}, {"strncasecmp", BI_LIB, 0, 'i', "ppu"},
        {"strcpy", BI_LIB, 0, 'p', "pp"}, {"strncpy", BI_LIB, 0, 'p', "ppu"}, {"strcat", BI_LIB, 0, 'p', "pp"}, {"strncat", BI_LIB, 0, 'p', "ppu"}, {"stpcpy", BI_LIB, 0, 'p', "pp"}, {"stpncpy", BI_LIB, 0, 'p', "ppu"},
        {"strchr", BI_LIB, 0, 'p', "pi"}, {"strrchr", BI_LIB, 0, 'p', "pi"}, {"strstr", BI_LIB, 0, 'p', "pp"}, {"strpbrk", BI_LIB, 0, 'p', "pp"}, {"strspn", BI_LIB, 0, 'u', "pp"}, {"strcspn", BI_LIB, 0, 'u', "pp"},
        {"strdup", BI_LIB, 0, 'p', "p"}, {"strndup", BI_LIB, 0, 'p', "pu"},
        {"abs", BI_LIB, 0, 'i', "i"}, {"labs", BI_LIB, 0, 'l', "l"}, {"llabs", BI_LIB, 0, 'l', "l"}, {"imaxabs", BI_LIB, 0, 'l', "l"},
        {"isalnum", BI_LIB, 0, 'i', "i"}, {"isalpha", BI_LIB, 0, 'i', "i"}, {"isascii", BI_LIB, 0, 'i', "i"}, {"isblank", BI_LIB, 0, 'i', "i"}, {"iscntrl", BI_LIB, 0, 'i', "i"}, {"isdigit", BI_LIB, 0, 'i', "i"}, {"isgraph", BI_LIB, 0, 'i', "i"},
        {"islower", BI_LIB, 0, 'i', "i"}, {"isprint", BI_LIB, 0, 'i', "i"}, {"ispunct", BI_LIB, 0, 'i', "i"}, {"isspace", BI_LIB, 0, 'i', "i"}, {"isupper", BI_LIB, 0, 'i', "i"}, {"isxdigit", BI_LIB, 0, 'i', "i"}, {"toascii", BI_LIB, 0, 'i', "i"},
        {"tolower", BI_LIB, 0, 'i', "i"}, {"toupper", BI_LIB, 0, 'i', "i"},
        {"__memcpy_chk", BI_LIB, 0, 'p', "ppuu"}, {"__memmove_chk", BI_LIB, 0, 'p', "ppuu"}, {"__mempcpy_chk", BI_LIB, 0, 'p', "ppuu"}, {"__memset_chk", BI_LIB, 0, 'p', "piuu"}, {"__strcpy_chk", BI_LIB, 0, 'p', "ppu"},
        {"__stpcpy_chk", BI_LIB, 0, 'p', "ppu"}, {"__strcat_chk", BI_LIB, 0, 'p', "ppu"}, {"__strncpy_chk", BI_LIB, 0, 'p', "ppuu"}, {"__stpncpy_chk", BI_LIB, 0, 'p', "ppuu"}, {"__strncat_chk", BI_LIB, 0, 'p', "ppuu"},
        {"__sprintf_chk", BI_LIB, 0, 'i', "piup."}, {"__snprintf_chk", BI_LIB, 0, 'i', "puiup."}, {"__vsprintf_chk", BI_LIB, 0, 'i', "piupp"}, {"__vsnprintf_chk", BI_LIB, 0, 'i', "puiupp"},
        {"__printf_chk", BI_LIB, 0, 'i', "ip."}, {"__fprintf_chk", BI_LIB, 0, 'i', "pip."}, {"__vprintf_chk", BI_LIB, 0, 'i', "ipp"}, {"__vfprintf_chk", BI_LIB, 0, 'i', "pipp"},
        // <math.h>
        {"acos", BI_LIB, 1, 'T', "T"}, {"acosh", BI_LIB, 1, 'T', "T"}, {"asin", BI_LIB, 1, 'T', "T"}, {"asinh", BI_LIB, 1, 'T', "T"}, {"atan", BI_LIB, 1, 'T', "T"}, {"atanh", BI_LIB, 1, 'T', "T"}, {"cbrt", BI_LIB, 1, 'T', "T"},
        {"ceil", BI_LIB, 1, 'T', "T"}, {"cos", BI_LIB, 1, 'T', "T"}, {"cosh", BI_LIB, 1, 'T', "T"}, {"erf", BI_LIB, 1, 'T', "T"}, {"erfc", BI_LIB, 1, 'T', "T"}, {"exp", BI_LIB, 1, 'T', "T"}, {"exp10", BI_LIB, 1, 'T', "T"},
        {"exp2", BI_LIB, 1, 'T', "T"}, {"expm1", BI_LIB, 1, 'T', "T"}, {"floor", BI_LIB, 1, 'T', "T"}, {"gamma", BI_LIB, 1, 'T', "T"}, {"j0", BI_LIB, 1, 'T', "T"}, {"j1", BI_LIB, 1, 'T', "T"}, {"lgamma", BI_LIB, 1, 'T', "T"},
        {"log", BI_LIB, 1, 'T', "T"}, {"log10", BI_LIB, 1, 'T', "T"}, {"log1p", BI_LIB, 1, 'T', "T"}, {"log2", BI_LIB, 1, 'T', "T"}, {"logb", BI_LIB, 1, 'T', "T"}, {"nearbyint", BI_LIB, 1, 'T', "T"}, {"rint", BI_LIB, 1, 'T', "T"},
        {"round", BI_LIB, 1, 'T', "T"}, {"roundeven", BI_LIB, 1, 'T', "T"}, {"significand", BI_LIB, 1, 'T', "T"}, {"sin", BI_LIB, 1, 'T', "T"}, {"sinh", BI_LIB, 1, 'T', "T"}, {"sqrt", BI_LIB, 1, 'T', "T"}, {"tan", BI_LIB, 1, 'T', "T"},
        {"tanh", BI_LIB, 1, 'T', "T"}, {"tgamma", BI_LIB, 1, 'T', "T"}, {"trunc", BI_LIB, 1, 'T', "T"}, {"y0", BI_LIB, 1, 'T', "T"}, {"y1", BI_LIB, 1, 'T', "T"},
        {"atan2", BI_LIB, 1, 'T', "TT"}, {"drem", BI_LIB, 1, 'T', "TT"}, {"fdim", BI_LIB, 1, 'T', "TT"}, {"fmax", BI_LIB, 1, 'T', "TT"}, {"fmin", BI_LIB, 1, 'T', "TT"}, {"fmod", BI_LIB, 1, 'T', "TT"}, {"hypot", BI_LIB, 1, 'T', "TT"},
        {"nextafter", BI_LIB, 1, 'T', "TT"}, {"pow", BI_LIB, 1, 'T', "TT"}, {"remainder", BI_LIB, 1, 'T', "TT"}, {"scalb", BI_LIB, 1, 'T', "TT"}, {"fma", BI_LIB, 1, 'T', "TTT"}, {"nexttoward", BI_LIB, 1, 'T', "TE"},
        {"frexp", BI_LIB, 1, 'T', "Tp"}, {"modf", BI_LIB, 1, 'T', "Tp"}, {"remquo", BI_LIB, 1, 'T', "TTp"}, {"sincos", BI_LIB, 1, 'v', "Tpp"}, {"gamma_r", BI_LIB, 0, 'T', "Tp"}, {"lgamma_r", BI_LIB, 0, 'T', "Tp"},
        {"ldexp", BI_LIB, 1, 'T', "Ti"}, {"scalbn", BI_LIB, 1, 'T', "Ti"}, {"scalbln", BI_LIB, 1, 'T', "Tl"}, {"jn", BI_LIB, 1, 'T', "iT"}, {"yn", BI_LIB, 1, 'T', "iT"}, {"ilogb", BI_LIB, 1, 'i', "T"},
        {"lrint", BI_LIB, 1, 'l', "T"}, {"llrint", BI_LIB, 1, 'l', "T"}, {"lround", BI_LIB, 1, 'l', "T"}, {"llround", BI_LIB, 1, 'l', "T"}, {"powi", BI_POWI, 1, 'T', "Ti"},
        // computed in line
        {"isgreater", BI_GT, 0, 'i', ""}, {"isgreaterequal", BI_GE, 0, 'i', ""}, {"isless", BI_LT, 0, 'i', ""}, {"islessequal", BI_LE, 0, 'i', ""}, {"islessgreater", BI_LG, 0, 'i', ""}, {"isunordered", BI_UNORD, 0, 'i', ""},
        {"copysign", BI_COPYSIGN, 1, 'T', ""}, {"inf", BI_INF, 1, 'T', ""}, {"huge_val", BI_INF, 1, 'T', ""}, {"nans", BI_NANS, 1, 'T', ""}, {"fabs", BI_FABS, 1, 'T', ""},
        {"isnormal", BI_NORMAL, 0, 'i', ""}, {"issubnormal", BI_SUBNORMAL, 0, 'i', ""}, {"iszero", BI_ZERO, 0, 'i', ""}, {"issignaling", BI_SIGNALING, 0, 'i', ""}, {"isnan", BI_NAN, 1, 'i', ""}, {"isinf", BI_ISINF, 1, 'i', ""},
        {"isfinite", BI_FINITE, 0, 'i', ""}, {"finite", BI_FINITE, 1, 'i', ""}, {"signbit", BI_SIGN, 1, 'i', ""}, {"fpclassify", BI_FPCLASSIFY, 0, 'i', ""},
        {"parity", BI_PARITY, 2, 'i', ""}, {"clrsb", BI_CLRSB, 2, 'i', ""}, {"bitreverse", BI_BITREV, 3, 'w', ""}, {"rotateleft", BI_ROTL, 3, 'w', ""}, {"rotateright", BI_ROTR, 3, 'w', ""},
        {"stdc_rotate_left", BI_ROTL, 0, 'a', ""}, {"stdc_rotate_right", BI_ROTR, 0, 'a', ""},
        {"assume", BI_ASSUME, 0, 'v', ""}, {"expect_with_probability", BI_EXPECT_P, 0, 'l', ""}, {"speculation_safe_value", BI_PASS, 0, 'a', ""}, {"assoc_barrier", BI_PASS, 0, 'a', ""}, {"classify_type", BI_CLASSIFY, 0, 'i', ""},
        {"alloca_with_align", BI_ALLOCA, 0, 'p', ""}, {"__clear_cache", BI_CACHE, 0, 'v', ""}, {"ia32_pause", BI_PAUSE, 0, 'v', ""}, {"ia32_rdtsc", BI_RDTSC, 0, 'u', ""}, {"ia32_mfence", BI_MFENCE, 0, 'v', ""},
    };
    n = (uint32_t)(sizeof(T) / sizeof(T[0]));
    return T;
}
// What `__builtin_<s[0 .. n)>` is. w: for bit operations the width (0: int for the first two, the argument's own for rotations); for BI_OVF bits
// 0..1 = + - *, 4 = typed, 8 = unsigned, 16 = long, 32 = the _p form
static __host__ __device__ __noinline__ BiUse bi_find(const char* s, uint32_t n) {
    BiUse u;
    uint32_t cnt = 0; const BiRec* const T = bi_table(cnt);
    for (uint32_t i = 0; i < cnt; i++) {
        const BiRec& t = T[i];
        uint32_t k = 0;
        while (k < n && t.nm[k] && t.nm[k] == s[k]) k++;
        if (t.nm[k]) continue;
        const char* const e = s + k; const uint32_t r = n - k;      // the ending
        if (r) {
            if (!t.sfx) continue;
            if (t.sfx == 1) {
                const uint8_t f = dev_streq_cstr(e, r, "f") || dev_streq_cstr(e, r, "f32") ? 1 : dev_streq_cstr(e, r, "f64") || dev_streq_cstr(e, r, "f32x") ? 2 : dev_streq_cstr(e, r, "l") || dev_streq_cstr(e, r, "f64x") ? 3 : 0;
                if (!f) continue;
                u.fp = f; u.named = true;
            } else if (t.sfx == 2) { if (!dev_streq_cstr(e, r, "l") && !dev_streq_cstr(e, r, "ll")) continue; u.w = 64; }
            else { u.w = dev_streq_cstr(e, r, "8") ? 8 : dev_streq_cstr(e, r, "16") ? 16 : dev_streq_cstr(e, r, "32") ? 32 : dev_streq_cstr(e, r, "64") ? 64 : 0; if (!u.w) continue; }
        } else if (t.sfx == 3) continue;
        u.op = t.op; u.ret = t.ret; u.args = t.args;
        return u;
    }
    // [su](add|sub|mul)[l|ll]_overflow and (add|sub|mul)_overflow_p
    uint32_t p = 0, w = 0;
    if (n > 12u && (s[0] == 's' || s[0] == 'u') && !(s[0] == 's' && s[1] == 'u' && s[2] == 'b' && (s[3] == '_' || s[3] == 'l'))) { w = 4u | (s[0] == 'u' ? 8u : 0u); p = 1; }
    if (n > p + 11u) {
        const uint32_t op = dev_streq_cstr(s + p, 3, "add") ? 0u : dev_streq_cstr(s + p, 3, "sub") ? 1u : dev_streq_cstr(s + p, 3, "mul") ? 2u : 9u;
        p += 3;
        if (op < 9u) {
            if (w && s[p] == 'l') { w |= 16u; p++; if (s[p] == 'l') p++; }
            if (w ? dev_streq_cstr(s + p, n - p, "_overflow") : dev_streq_cstr(s + p, n - p, "_overflow_p")) { u.op = BI_OVF; u.w = (uint8_t)(w ? (w | op) : (32u | op)); u.ret = 'b'; }
        }
    }
    return u;
}
