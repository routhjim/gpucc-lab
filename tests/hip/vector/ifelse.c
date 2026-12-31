// Loop vectoriser: `if` / `else` in the loop body, computed on both sides with a mask, and elements that
// are read under a condition but accessed on every path. Prints a checksum per case; run.sh compares
// with gcc and reads the report:
//   if_*  must get a vector loop      no_*  must not (but still be right)
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <stdlib.h>
#include <sys/mman.h>
#define NI __attribute__((noinline))
#define N 203
typedef int16_t S; typedef uint16_t U; typedef uint32_t W; typedef int32_t I; typedef uint8_t B; typedef int64_t L; typedef float F; typedef double D;
// ---- x264's quantiser: 16-bit elements, 32-bit arithmetic, a reduction over the stored value ----
#define QUANT_ONE(coef, mf, f) { if ((coef) > 0) (coef) = ((f) + (W)(coef)) * (mf) >> 16; else (coef) = -(I)(((f) + (W)(-coef)) * (mf) >> 16); nz |= (coef); }
NI I if_quant(S* d, const U* mf, const U* f) { I nz = 0; for (int i = 0; i < 16; i++) QUANT_ONE(d[i], mf[i], f[i]); return nz; }
NI I if_quant4(S d[4][16], const U* mf, const U* f) { I nza = 0; for (int j = 0; j < 4; j++) { I nz = 0; for (int i = 0; i < 16; i++) QUANT_ONE(d[j][i], mf[i], f[i]); nza |= (!!nz) << j; } return nza; }
NI I if_quantn(S* d, const U* mf, const U* f, int n) { I nz = 0; for (int i = 0; i < n; i++) QUANT_ONE(d[i], mf[i], f[i]); return nz; }
// ---- one assignment per side ----
NI void if_i32(I* d, const I* a, const I* b, int n) { for (int i = 0; i < n; i++) if (a[i] > b[i]) d[i] = a[i] - b[i]; else d[i] = b[i] * 3; }
NI void if_blk(I* d, const I* a, const I* b, int n) { for (int i = 0; i < n; i++) { if (a[i] > b[i]) { d[i] = a[i] - b[i]; } else { d[i] = b[i] * 3; } } }
NI void if_opeq(I* d, const I* a, const I* b, int n) { for (int i = 0; i < n; i++) { if ((a[i] & 1) == 0) d[i] = 0; else d[i] = 1; } (void)b; }
NI void if_mix(I* d, const I* a, const I* b, int n) { for (int i = 0; i < n; i++) if (a[i] < b[i]) d[i] += b[i]; else d[i] ^= a[i]; }
NI void if_u8(B* d, const B* a, const B* b, int n) { for (int i = 0; i < n; i++) if (a[i] > b[i]) d[i] = (B)(a[i] - b[i]); else d[i] = b[i]; }
NI void if_s16(S* d, const S* a, const S* b, int n) { for (int i = 0; i < n; i++) if (a[i] + b[i] > 9) d[i] = a[i]; else d[i] = b[i]; }
NI void if_f32(F* d, const F* a, const F* b, int n) { for (int i = 0; i < n; i++) if (a[i] >= b[i]) d[i] = a[i] / b[i]; else d[i] = b[i] * 0.5f; }
NI void if_f64(D* d, const D* a, const D* b, int n) { for (int i = 0; i < n; i++) if (a[i] == b[i]) d[i] = 1; else d[i] = a[i] - b[i]; }
NI void if_own_type(D* d, const D* a, const D* b, int n, float f, long k) { for (int i = 0; i < n; i++) if (a[i] > b[i]) d[i] = f; else d[i] = k; }          // each side converts by itself: k is not rounded to float
NI void if_const(S* d, const S* a, int n) { for (int i = 0; i < n; i++) if (a[i] > 100) d[i] = 100; else d[i] = -1; }
// ---- several statements, chains, nesting, variables ----
NI void if_two(I* d, I* e, const I* a, const I* b, int n) { for (int i = 0; i < n; i++) if (a[i] > 0) { d[i] = a[i]; e[i] = d[i] + b[i]; } else { e[i] = b[i]; d[i] = e[i] * 5; } }   // the order differs per side
NI void if_self(I* d, const I* b, int n) { for (int i = 0; i < n; i++) if (d[i] > 0) { d[i] = -d[i]; d[i] += b[i]; } else d[i] = b[i]; }                                             // the condition's operand is changed by the side
NI void if_chain(I* d, const I* a, int n) { for (int i = 0; i < n; i++) if (a[i] > 1000) d[i] = 3; else if (a[i] > 0) d[i] = 2; else if (a[i] == 0) d[i] = 1; else d[i] = a[i]; }
NI void no_comma(I* d, const I* a, const I* b, int n) { for (int i = 0; i < n; i++) { d[i] = 9; if (a[i] > 0) { if (b[i] > 0) d[i] = a[i]; else { d[i] = b[i]; d[i] -= 4; } d[i]++, 0; } } }
NI void if_nest2(I* d, const I* a, const I* b, int n) { for (int i = 0; i < n; i++) { d[i] = b[i] ^ 9; if (a[i] > 0) { if (b[i] > 0) d[i] = a[i]; else { d[i] = b[i]; d[i] -= 4; } } } }
NI void if_local(I* d, const I* a, const I* b, int n) { for (int i = 0; i < n; i++) if (a[i] > b[i]) { int t = a[i] * 3; t ^= b[i]; d[i] = t; } else { W t = (W)b[i]; d[i] = (I)(t >> 3); } }   // two variables of one name
NI void if_var(I* d, const I* a, const I* b, int n) { for (int i = 0; i < n; i++) { int v; if (a[i] > b[i]) v = a[i]; else v = b[i] + 1; d[i] = v * 2; } }
NI I if_outer(I* d, const I* a, const I* b, int n) { int v = 5; for (int i = 0; i < n; i++) { if (a[i] > b[i]) v = a[i]; else v = b[i] + 1; d[i] = v * 2; } return v; }
NI void if_reset(I* d, const I* a, const I* b, int n) { for (int i = 0; i < n; i++) { int v = b[i], w = 3; if (a[i] < 0) v = w; if (a[i] < -500) { v += w; w = a[i]; } d[i] = v + w; } }
NI void if_uncond(I* d, const I* a, const I* b, int n) { for (int i = 0; i < n; i++) { d[i] = a[i]; if (b[i] > 0) d[i] = b[i]; } }
NI void if_later(I* d, const I* a, const I* b, int n) { for (int i = 0; i < n; i++) { if (b[i] > 0) d[i] = 7; else {} d[i] = a[i]; } }
// ---- reductions ----
NI I if_sum2(const I* a, const I* b, int n) { I s = 0; for (int i = 0; i < n; i++) if (a[i] > b[i]) s += a[i]; else s -= b[i]; return s; }
NI L if_sum64(const W* a, const I* b, const L* c, int n) { L s = 0; for (int i = 0; i < n; i++) { if (c[i] > 5) s += b[i]; else s -= a[i]; s += (W)b[i] ^ a[i]; } return s; }                                  // -a[i] in 64 bits, not in 32
NI I if_acc2(const I* a, int n, I* o) { I p = 0, q = 0, c = 0; for (int i = 0; i < n; i++) if (a[i] > 0) { p += a[i]; c++; } else { q ^= a[i]; c--; } *o = p; return q * 31 + c; }
NI I if_else_only(const I* a, int n) { I s = 0; for (int i = 0; i < n; i++) if (a[i] > 0) ; else s += a[i]; return s; }
NI I if_accnest(const I* a, const I* b, int n) { I s = 0; for (int i = 0; i < n; i++) { if (a[i] > 0) { if (b[i] > 0) s += a[i]; else s -= 3; } s += b[i]; } return s; }
NI I if_maxbrace(const I* a, int n) { I m = -7; for (int i = 0; i < n; i++) { if (a[i] > m) { m = a[i]; } } return m; }
static I gs; NI void if_global(const I* a, int n) { for (int i = 0; i < n; i++) if (a[i] > 0) gs += a[i]; else gs += 2; }
// ---- elements read under a condition, on every path ----
NI void if_tern(I* d, const I* a, const I* b, int n) { for (int i = 0; i < n; i++) d[i] = a[i] > 0 ? b[i] : -b[i]; }
NI void if_tern2(I* d, const I* a, const I* b, int n) { for (int i = 0; i < n; i++) d[i] = (a[i] > 0 ? b[i] : 4) + b[i]; }
NI void if_ternw(I* d, const I* a, int n) { for (int i = 0; i < n; i++) d[i] = a[i] > 0 ? d[i] : 4; }                          // written in every iteration, so readable
NI void if_inv(I* d, const I* a, const I* k, int n) { for (int i = 0; i < n; i++) if (a[i] > 0) d[i] = k[2]; else d[i] = k[2] * 3; }
// a constant first seen where a temporary of the same pass has already used the high registers (the 7)
NI void if_regs(F* x, F* y, const F* a, const F* b, int n) { for (int i = 0; i < n; i++) { D w = a[i] + b[i]; x[i] = (((x[i] - a[i]) == y[i] && (((1 - a[i]) != b[i] || (x[i] / b[i]) <= (-a[i])) ? b[i] : a[i]) > (y[i] + y[i])) ? b[i] : a[i]); y[i] = (7 + a[i]); } }
// ---- not vectorised ----
NI void no_store(I* d, const I* a, int n) { for (int i = 0; i < n; i++) if (a[i] > 0) d[i] = 1; }                               // d may be read-only where nothing is stored
NI void no_store_read(I* d, const I* a, I* e, int n) { for (int i = 0; i < n; i++) { e[i] = d[i]; if (a[i] > 0) d[i] = 1; } }   // readable is not writable
NI void no_store_nest(I* d, const I* a, const I* b, int n) { for (int i = 0; i < n; i++) if (a[i] > 0) { if (b[i] > 0) d[i] = 1; } else d[i] = 2; }
NI void no_read(I* d, const I* a, const I* b, int n) { for (int i = 0; i < n; i++) if (a[i] > 0) d[i] = b[i]; else d[i] = 0; }
NI void no_read_and(I* d, const I* a, const I* b, int n) { for (int i = 0; i < n; i++) if (a[i] > 0 && b[i] > 0) d[i] = b[i]; else d[i] = 0; }
NI void no_read_off(I* d, const I* a, const I* b, int n) { for (int i = 0; i < n; i++) if (a[i] > 0) d[i] = b[i]; else d[i] = b[i + 1]; }
NI void no_read_inv(I* d, const I* a, const I* k, int n) { for (int i = 0; i < n; i++) if (a[i] > 0) d[i] = k[2]; else d[i] = 1; }
NI I no_carry(I* d, const I* a, int n) { int v = 5; for (int i = 0; i < n; i++) { if (a[i] > 0) v = a[i]; d[i] = v; } return v; }
NI I no_last(const I* a, int n) { int v = 5; for (int i = 0; i < n; i++) if (a[i] > 0) v = a[i]; return v; }
NI I no_side(I* d, const I* a, int n) { int v = 5; for (int i = 0; i < n; i++) if (a[i] > 0) { v = a[i]; d[i] = 0; } else { d[i] = v; v = 1; } return v; }   // the other side reads the value of the iteration before
NI void no_div(I* d, const I* a, int n) { for (int i = 0; i < n; i++) if (a[i] != 0) d[i] = 1000 / a[i]; else d[i] = 0; }
NI I ext(I x) { return x * 3; }
NI void no_call(I* d, const I* a, int n) { for (int i = 0; i < n; i++) if (a[i] > 0) d[i] = ext(a[i]); else d[i] = 0; }
NI I no_break(I* d, const I* a, int n) { int i; for (i = 0; i < n; i++) { if (a[i] > 1900) break; else d[i] = a[i]; } return i; }
NI void no_continue(I* d, const I* a, int n) { for (int i = 0; i < n; i++) { if (a[i] > 0) continue; else d[i] = a[i]; } }
NI void no_vol(volatile I* d, const I* a, int n) { for (int i = 0; i < n; i++) if (a[i] > 0) d[i] = 1; else d[i] = 2; }
NI I no_maxelse(const I* a, int n) { I m = -7, c = 0; for (int i = 0; i < n; i++) if (a[i] > m) m = a[i]; else c++; return m * 5 + c; }
NI I no_reset(const I* a, int n) { I s = 0; for (int i = 0; i < n; i++) if (a[i] > 1500) s = 0; else s += a[i]; return s; }
NI void no_cmpval(I* d, const I* a, const I* b, int n) { for (int i = 0; i < n; i++) d[i] = a[i] > b[i] ? a[i] < 100 : 5; }    // a comparison as a number is 1, a mask -1
NI void no_carried(I* d, const I* a, int n) { for (int i = 1; i < n; i++) if (a[i] > 0) d[i] = d[i - 1] + a[i]; else d[i] = d[i - 1] ^ 3; }

static W rs = 7; static W rnd(void) { rs = rs * 1664525u + 1013904223u; return rs >> 8; }
static unsigned long long h64(const void* p, size_t n) { const unsigned char* c = p; unsigned long long h = 1469598103934665603ull; while (n--) h = (h ^ *c++) * 1099511628211ull; return h; }
static I a[N + 8], b[N + 8], d[N + 8], e[N + 8]; static S sa[N + 8], sb[N + 8], sd[N + 8]; static U mf[N + 8], bi[N + 8]; static B ua[N + 8], ub[N + 8], ud[N + 8];
static F fa[N + 8], fb[N + 8], fd[N + 8]; static D da[N + 8], db[N + 8], dd[N + 8]; static L lc[N + 8];
static void reset(void) {
    for (int i = 0; i < N + 8; i++) {
        a[i] = (I)(rnd() % 4001) - 2000; b[i] = (I)(rnd() % 4001) - 2000; if (i % 5 == 0) b[i] = a[i]; if (i % 11 == 0) a[i] = 0; d[i] = (I)rnd() - 8000000; e[i] = 5;
        sa[i] = (S)rnd(); sb[i] = (S)rnd(); sd[i] = (S)rnd(); if (i % 7 == 0) sd[i] = i % 2 ? -32768 : 32767; if (i % 6 == 0) sa[i] = 7; mf[i] = (U)rnd(); bi[i] = (U)rnd(); ua[i] = (B)rnd(); ub[i] = (B)rnd(); ud[i] = 1;
        fa[i] = a[i] * 0.25f; fb[i] = b[i] * 0.25f + 0.125f * (i & 1); fd[i] = 0; da[i] = a[i]; db[i] = b[i]; dd[i] = 0; lc[i] = (I)(rnd() % 11);
    }
    gs = 0;
}
#define T(name, call) do { unsigned long long h_ = 0; long r_ = 0; for (int n = 0; n <= N; n += n < 20 ? 1 : 61) { reset(); call; h_ = h_ * 31 + r_ + gs; \
    h_ ^= h64(d, sizeof d) + 3 * h64(e, sizeof e) + 5 * h64(sd, sizeof sd) + 7 * h64(ud, sizeof ud) + 11 * h64(fd, sizeof fd) + 13 * h64(dd, sizeof dd); } printf("%-12s %016llx\n", name, h_); } while (0)
int main(void) {
    T("quant", r_ = if_quant(sd + n % 8, mf, bi)); T("quant4", r_ = if_quant4((S(*)[16])(sd + n % 8), mf, bi)); T("quantn", r_ = if_quantn(sd, mf, bi, n)); T("quant_al", r_ = if_quant(sd, (U*)sd + 3, bi));
    T("i32", if_i32(d, a, b, n)); T("i32_same", if_i32(d, d, b, n)); T("i32_al", if_i32(d + 1, d, b, n)); T("blk", if_blk(d, a, b, n)); T("opeq", if_opeq(d, a, b, n)); T("mix", if_mix(d, a, b, n));
    T("u8", if_u8(ud, ua, ub, n)); T("s16", if_s16(sd, sa, sb, n)); T("f32", if_f32(fd, fa, fb, n)); T("f64", if_f64(dd, da, db, n)); T("own_type", if_own_type(dd, da, db, n, 0.1f, 123456789012345L)); T("const", if_const(sd, sa, n));
    T("two", if_two(d, e, a, b, n)); T("two_same", if_two(d, d, a, b, n)); T("self", if_self(d, b, n)); T("chain", if_chain(d, a, n)); T("comma", no_comma(d, a, b, n)); T("nest2", if_nest2(d, a, b, n));
    T("local", if_local(d, a, b, n)); T("var", if_var(d, a, b, n)); T("outer", r_ = if_outer(d, a, b, n)); T("reset", if_reset(d, a, b, n)); T("uncond", if_uncond(d, a, b, n)); T("later", if_later(d, a, b, n));
    T("sum2", r_ = if_sum2(a, b, n)); T("sum64", r_ = if_sum64((W*)a, b, lc, n)); T("acc2", r_ = if_acc2(a, n, e)); T("else_only", r_ = if_else_only(a, n)); T("accnest", r_ = if_accnest(a, b, n)); T("maxbrace", r_ = if_maxbrace(a, n)); T("global", if_global(a, n));
    T("tern", if_tern(d, a, b, n)); T("tern2", if_tern2(d, a, b, n)); T("ternw", if_ternw(d, a, n)); T("inv", if_inv(d, a, b, n)); T("inv_al", if_inv(d, a, d + 1, n));
    { static F fe[N + 8]; T("regs", { memset(fe, 0, sizeof fe); if_regs(fd, fe, fa, fb, n); r_ = (long)h64(fe, sizeof fe); }); }
    T("store", no_store(d, a, n)); T("store_read", no_store_read(d, a, e, n)); T("store_nest", no_store_nest(d, a, b, n)); T("read", no_read(d, a, b, n)); T("read_and", no_read_and(d, a, b, n)); T("read_off", no_read_off(d, a, b, n)); T("read_inv", no_read_inv(d, a, b, n));
    T("carry", r_ = no_carry(d, a, n)); T("last", r_ = no_last(a, n)); T("side", r_ = no_side(d, a, n)); T("div", no_div(d, a, n)); T("call", no_call(d, a, n)); T("break", r_ = no_break(d, a, n)); T("continue", no_continue(d, a, n));
    T("vol", no_vol(d, a, n)); T("maxelse", r_ = no_maxelse(a, n)); T("resets", r_ = no_reset(a, n)); T("cmpval", no_cmpval(d, a, b, n)); T("carried", no_carried(d, a, n));
    // a destination that cannot be written, a source that cannot be read: nothing the program would not do may happen
    I* ro = mmap(0, 8192, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); I neg[64]; for (int i = 0; i < 64; i++) neg[i] = -1;
    mprotect(ro, 4096, PROT_READ); no_store(ro, neg, 64); no_store_read(ro, neg, e, 64);
    mprotect(ro, 4096, PROT_NONE); no_read(d, neg, ro, 64); no_read_and(d, neg, ro, 64); no_read_inv(d, neg, ro, 64); no_store(ro, neg, 64);
    printf("pages ok %d\n", ro[1024] + d[5]);
    return 0;
}
