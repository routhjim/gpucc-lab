// Loop vectoriser, host side: find simple counted loops over arrays in preprocessed C text and put
// an AVX2 version in front of each, behind a run-time guard. docs/vectorize.md has the full story.
//
// Plain host C++ with no GPU or gpucc dependency (text in, text out), called by the front end
// between the preprocessor and the lexer, after the -fgpu-offload rewrite. A recognised loop
//
//     for (int i = 0; i < n; i++) y[i] = a * x[i] + y[i];
//
// becomes
//
//     { int i = 0; int T = 0;
//       if (<declared types are what the rewriter read> && <trip count >= 2 vectors>) {
//           long C = (long)(n) - (long)(i); float* P0 = &y[i]; const float* P1 = &x[i];
//           if (<[P0, P0 + C) and [P1, P1 + C) are the same range or do not overlap>) {
//               T = 1; long J = 0, M = C - 16;
//               <broadcast a>
//               while (J <= M) { <load, multiply, add, store: 2 x 8 elements at P + J>; J += 16; }
//               <the same for single vectors>; i += J; <vzeroupper>
//           } }
//       if (T) { for (; i < n; i++) y[i] = a * x[i] + y[i]; }
//       else { i = 0; for (; i < n; i++) y[i] = a * x[i] + y[i]; } }
//
// The original loop stays, without its initialisation: it is the scalar remainder, the fallback when
// the guard fails, and the reason the counter has the right value afterwards (two copies when the
// counter starts at a literal, see the end of loop()). The vector loop is written with
// `__builtin_gpucc_vec` (one vector instruction per call, src/gpu_vec_ops.hpp) on explicit YMM
// register numbers; the rewriter does instruction selection and register assignment, the code
// generator only encodes.
//
// The rewriter reads types from the declarations it can see in the text (parameters, locals,
// globals, typedefs) and applies C's conversion rules itself. Every type it relied on is checked
// again by the compiler proper (`__builtin_types_compatible_p(__typeof__(x), T)` in the guard, a
// compile-time constant), so a declaration it misread gives a guard that is false, not wrong code.
#pragma once
#include "target_desc.hpp"
#include "gpu_vec_ops.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace gpucc_vec {

struct Options {
    bool fp_reassoc = false;   // floating-point reductions (reorders the additions)
    bool fma = true;           // target has FMA: fma() in a loop is an operator
    bool contract = false;     // a * b + c becomes one fused operation (with fma)
    bool sum_fma = false;      // ... in `s += a * b`, where the sum is reordered anyway
    int  min_vectors = 2;      // the guard wants at least this many full vectors
    bool wide_copy = false;    // memcpy / memmove of a literal 16, 32, 48 or 64 bytes become 16-byte moves
    int  unroll = 0;           // vectors per loop pass: 1, 2 or 4; 0 = choose (4 for pure reductions, 2 with stores)
    std::vector<size_t> no_outer;    // the same for outer_sum(): the copies as written behind exchanged nests
    std::vector<size_t> keep_from;   // source offsets of nests that stay as written (their exchange gave no vector loop)
    bool interchange = true;   // loop nests: move the loop that walks the rows inside (behind a run-time test), see nest()
    bool ahead = true;         // elements read in front of where the loop stores: `a[i] = a[i + 1]` (GPUCC_VECTOR_AHEAD=0: off)
    bool lap = true;           // the remainder as one vector that overlaps the last one (GPUCC_VECTOR_LAP=0: off)
    bool near = true;          // a loop may read ahead of its stores (`a[i] = a[i + 1]`) or behind them, see order_need() (GPUCC_VECTOR_NEAR bit 1)
    bool reroll = true;        // four statements alike, `r[0] = ..; r[1] = ..;`, as one vector, see reroll() (GPUCC_VECTOR_NEAR bit 64)
    bool unit = true;          // `i += s`, `a[i * s]`: a loop of its own for s == 1, see unit_step() (GPUCC_VECTOR_NEAR bit 16)
    bool rows = true;          // `m[i][j]` along j with m a list of pointers to rows (GPUCC_VECTOR_NEAR bit 8)
    bool restr = true;         // two pointers declared `restrict` lead to different elements (GPUCC_VECTOR_NEAR bit 2)
    bool counter = true;       // the loop counter as a value: a[i] = i * k (GPUCC_VECTOR_COUNTER=0: off)
    bool members = true;       // `s->n`, `s->x[i]`, `g.tab[i]` like variables and arrays (GPUCC_VECTOR_MEMBERS=0: off)
    bool loops = true;         // (false: only the straight-line code, for a test of that text with another compiler)
    bool block = true;         // straight-line code in vectors of 4 (gpu_block_vec.hpp; GPUCC_VECTOR_BLOCK=0: off)
    bool walk = true;          // loops that step pointers become loops with subscripts, see walk() (GPUCC_VECTOR_WALK=0: off)
    bool index = true;         // `k = i + n * j; x[k] = ..`: the temporary becomes the counter plus a constant (GPUCC_VECTOR_INDEX=0: off)
    bool down = true;          // `for (i = n - 1; i >= 0; i--)` from the lowest element up where the order is free (GPUCC_VECTOR_DOWN=0: off)
    bool outer = true;         // `for (j) { s = 0; for (k) s += a[i][k] * b[k][j]; c[i][j] = s; }`: one lane per j, see outer_sum() (GPUCC_VECTOR_OUTER=0: off)
    bool word = true;          // values that fit 16 bits in lanes of 16 bits, sums of products with vpmaddwd (gpu_vec_word.hpp; GPUCC_VECTOR_WORD=0: off)
    bool bytes = true;         // counts, flags, conditions and sums over bytes in lanes of their own size (gpu_vec_bytes.hpp; GPUCC_VECTOR_BYTES=0: off)
    bool scan = true;          // loops that end at an element run ahead 32 bytes at a time (gpu_vec_scan.hpp; the compiler sets it only with GPUCC_VECTOR_SCAN=1)
    bool tight = true;         // constant trip counts: no loop behind the vectors when they cover every iteration; registers
                               // kept over the enclosing loop, see `Row` (GPUCC_VECTOR_TIGHT=0: off)
    int  order = 63;           // the same for matrices that are flat (1), lists of rows (2), members (4), integer sums over them (8); 16: large nests also without a vector loop; 32: `T (*const m)[n]` is a matrix. See gpu_loop_order.hpp (GPUCC_VECTOR_ORDER=0: off)
    std::vector<size_t> order_big;   // source offsets of those nests of `order` whose exchange gave no vector loop
    bool report_pos = false;   // report lines end in " @<byte offset of the `for`>", and loops whose header is not the
                               // counted form get a line too (scripts/llmrw maps report lines to loops with it)
};

enum Kind : int8_t { K_NONE = -1, K_I8, K_U8, K_I16, K_U16, K_I32, K_U32, K_I64, K_U64, K_F32, K_F64 };
inline int  ksize(Kind k) { static const int s[] = {1, 1, 2, 2, 4, 4, 8, 8, 4, 8}; return k < 0 ? 0 : s[k]; }
inline bool kfloat(Kind k) { return k == K_F32 || k == K_F64; }
inline bool kint(Kind k) { return k >= K_I8 && k <= K_U64; }
inline bool kunsigned(Kind k) { return k == K_U8 || k == K_U16 || k == K_U32 || k == K_U64; }
inline Kind kpromote(Kind k) { return (k >= K_I8 && k <= K_U16) ? K_I32 : k; }
inline Kind kcommon(Kind a, Kind b) {
    a = kpromote(a); b = kpromote(b);
    if (a == K_NONE || b == K_NONE) return K_NONE;
    if (a == K_F64 || b == K_F64) return K_F64;
    if (a == K_F32 || b == K_F32) return K_F32;
    if (a == K_U64 || b == K_U64) return K_U64;
    if (a == K_I64 || b == K_I64) return K_I64;
    if (a == K_U32 || b == K_U32) return K_U32;
    return K_I32;
}
inline const char* kname(Kind k) {
    static const char* const n[] = {"i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "f32", "f64"};
    return k < 0 ? "?" : n[k];
}
inline const char* cname(Kind k) {     // as C writes it
    static const char* const n[] = {"signed char", "unsigned char", "short", "unsigned short", "int", "unsigned int", "long", "unsigned long", "float", "double"};
    return k < 0 ? "?" : n[k];
}
// the compile-time test "expression or type name X has kind k"
inline std::string kcheck(const std::string& x, Kind k, bool is_type = false) {
    auto one = [&](const char* t) {
        return "__builtin_types_compatible_p(" + (is_type ? x : "__typeof__(" + x + ")") + ", " + t + ")";
    };
    switch (k) {
        case K_I8:  return "(" + one("signed char") + " || (" + one("char") + " && (char)-1 < 0))";
        case K_U8:  return one("unsigned char");
        case K_I16: return one("short");
        case K_U16: return one("unsigned short");
        case K_I32: return one("int");
        case K_U32: return one("unsigned");
        case K_I64: return "(" + one("long") + " || " + one("long long") + ")";
        case K_U64: return "(" + one("unsigned long") + " || " + one("unsigned long long") + ")";
        case K_F32: return one("float");
        case K_F64: return one("double");
        default:    return "0";
    }
}
inline int kvk(Kind k) {
    static const int v[] = {VK_I8, VK_U8, VK_I16, VK_U16, VK_I32, VK_U32, VK_I64, VK_U64, VK_F32, VK_F64};
    return v[k];
}

struct Tok { uint32_t off, len; uint8_t kind; char c0; };   // c0: first character
enum { T_ID = 0, T_NUM = 1, T_PUNCT = 2, T_STR = 3 };

inline void lex(std::string_view s, std::vector<Tok>& out) {
    auto idc = [](unsigned char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c == '$' || (c >= '0' && c <= '9'); };
    auto dig = [](unsigned char c) { return c >= '0' && c <= '9'; };
    size_t n = s.size(), i = 0;
    while (i < n) {
        unsigned char c = (unsigned char)s[i];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v' || c == 0) { i++; continue; }
        size_t b = i;
        if (c == '#') {   // a line marker or pragma left by the preprocessor: one opaque token
            while (i < n && s[i] != '\n') i++;
            out.push_back({(uint32_t)b, (uint32_t)(i - b), T_STR, (char)c});
        } else if (dig(c) || (c == '.' && i + 1 < n && dig((unsigned char)s[i + 1]))) {
            i++;
            while (i < n) {
                unsigned char d = (unsigned char)s[i];
                if ((d == '+' || d == '-') && (s[i - 1] == 'e' || s[i - 1] == 'E' || s[i - 1] == 'p' || s[i - 1] == 'P')) { i++; continue; }
                if (idc(d) || d == '.') { i++; continue; }
                break;
            }
            out.push_back({(uint32_t)b, (uint32_t)(i - b), T_NUM, (char)c});
        } else if (idc(c)) {
            while (i < n && idc((unsigned char)s[i])) i++;
            out.push_back({(uint32_t)b, (uint32_t)(i - b), T_ID, (char)c});
        } else if (c == '"' || c == '\'') {
            i++;
            while (i < n && s[i] != (char)c && s[i] != '\n') { if (s[i] == '\\' && i + 1 < n) i++; i++; }
            if (i < n) i++;
            out.push_back({(uint32_t)b, (uint32_t)(i - b), T_STR, (char)c});
        } else {
            // the longest punctuator: three characters (<<= >>= ...), two, or one
            size_t l = 1;
            const char c1 = i + 1 < n ? s[i + 1] : 0, c2 = i + 2 < n ? s[i + 2] : 0;
            switch (c) {
                case '<': case '>': if (c1 == (char)c) l = (c2 == '=') ? 3 : 2; else if (c1 == '=') l = 2; break;
                case '.': if (c1 == '.' && c2 == '.') l = 3; break;
                case '+': if (c1 == '+' || c1 == '=') l = 2; break;
                case '-': if (c1 == '-' || c1 == '=' || c1 == '>') l = 2; break;
                case '&': if (c1 == '&' || c1 == '=') l = 2; break;
                case '|': if (c1 == '|' || c1 == '=') l = 2; break;
                case '*': case '/': case '%': case '^': case '=': case '!': if (c1 == '=') l = 2; break;
                default: break;
            }
            i += l;
            out.push_back({(uint32_t)b, (uint32_t)l, T_PUNCT, (char)c});
        }
    }
}

struct Sym {
    Kind k = K_NONE;      // scalar kind of the element / the variable; K_NONE: not one this file handles
    int  ptr = 0;         // pointer levels
    int  dims = 0;        // array dimensions
    bool local = false;   // a parameter or a block-scope variable without `extern`
    bool vol = false;     // volatile or _Atomic somewhere in its declaration
    bool is_typedef = false;
    bool param = false;   // a parameter (an array-shaped one is a pointer variable)
    int  st = -1;         // the structure it is (k is K_NONE then), see `structs`
    bool restr = false;   // the variable itself is a `restrict` pointer
    bool path = false;    // not a variable: `s->n`, `g.tab.row`; what it is part of may be anywhere
};

struct Node {
    enum Op { REF, SCAL, LIT, TEMP, LOOPVAR, CAST, NEG, BNOT, ADD, SUB, MUL, DIV, AND, OR, XOR, SHL, SHR,
              LT, GT, LE, GE, EQ, NE, LAND, LOR, COND, CONV, INV,
              LNOT, MASK,         // made up for if / else: the opposite of a mask, a mask kept in temps[ref]
              AVG,                // (a + b + 1) >> 1 of two unsigned bytes
              CLIP,               // max(0, min(a, 255)) of an int, see clip_of()
              FMA,                // a * b + c, rounded once: fma / fmaf
              ABS, SQRT } op;   // abs / labs / llabs / fabs / fabsf and sqrt / sqrtf of the C library (name: which)
    int a = -1, b = -1, c = -1;
    Kind k = K_NONE;          // C type of the value (comparisons and && ||: the kind of the lanes of the mask)
    uint32_t t0 = 0, t1 = 0;  // token range
    int ref = -1;             // REF: index into refs; TEMP: index into temps; SCAL: index into irefs (an invariant element) or -1
    uint64_t ival = 0;        // LIT: value of an integer literal
    bool inv = false;         // no array element, temporary or counter below this node
    bool wide_mul = false;    // MUL of two values extended from 32 bits: vpmuldq / vpmuludq
    bool cond_ctx = false;    // REF: only evaluated under a condition in the source
    // COND made from an assignment on one or both sides of an `if`: each side converts to the target by
    // itself, not to the common type of the two. 1: a store or a variable of kind `to`; 2: added to an
    // accumulator of kind `to`, where side `negated` (1: a, 2: b) is subtracted.
    int8_t assign = 0, negated = 0;
    Kind to = K_NONE;
    std::string name;         // SCAL / cast type text
};
struct Ref {
    std::string name, text;   // array, and the element as written, e.g. `y[i]`
    Sym sym;
    bool stored = false, loaded = false;
    int group = -1;           // which pointer of the vector loop it goes through
    long off = 0;             // constant element offset from that pointer
    std::string group_text;   // the element the pointer starts at
    bool col = false;         // not consecutive elements: `B[k][j]` in a loop over k, `a[i * w + j]` over i, `y[n - i]`
    bool two = false;         // every second byte, `a[2 * i + 3]`: read in pairs, see pair_of (off: the constant; col is false)
    uint32_t t0 = 0, t1 = 0;  // its tokens (first occurrence)
    struct Occ { uint32_t t0, t1; bool cond; };
    std::vector<Occ> occ;     // every occurrence in the body (cond: evaluated only under a condition)
    std::string shape;        // the spelling with the counter's own constant offset left out, and that offset
    long shift = 0;           // (`v[j + 1][i]` over j: `v[j][i]` and 1); see carried elements in loop()
};
// An element with invariant subscripts (`x[i]` in a loop over j), or a scalar in memory that the loop
// updates (`g += a[i]` with g a global). Read-only: read once before the loop. Stored: kept in a
// local variable for the whole loop and written back after it ("promoted").
struct IRef {
    std::string name, text; Sym sym;
    bool stored = false;      // the loop assigns to it
    bool pure = false;        // every use is one of `X op= e`, `X = X op e`, `X = e op X`: a reduction
    std::string local;        // the variable that stands for it when promoted
    std::vector<std::pair<uint32_t, uint32_t>> occ;   // token ranges of its occurrences in the body
};
struct Temp { std::string name; Kind k; int reg = -1; std::string type_text; bool outer = false;
    bool assigned = true;     // while parsing: on every path of the iteration up to here
    bool mask = false;        // the condition of an `if`
};
static constexpr const char* IN_ORDER = "added up in the order of the source";     // (report: a floating-point sum without leave to reorder)

struct Stmt {
    enum K { STORE, REDUCE, TEMPSET, ISTORE } k;
    int iref = -1;            // ISTORE: the invariant element assigned; REDUCE: the promoted element it accumulates into, or -1
    int lvn = -1;             // ISTORE: the target's node
    std::vector<uint32_t> acc_toks;   // REDUCE: tokens where the accumulator's name stands
    int ref = -1;             // STORE
    int val = -1;             // value tree (STORE: already combined with the old element for `op=`)
    int cond = -1;            // REDUCE under `if (cond)`
    std::string acc; char op = 0;   // REDUCE: accumulator and '+', '-', '|', '&', '^'
    Kind lane = K_NONE;       // REDUCE: kind of the accumulator's lanes
    int temp = -1;            // TEMPSET
    bool count = false;       // REDUCE of the constant 1 under a condition
    bool skips_nan = true;    // REDUCE 'M' / 'm': a term that is a NaN leaves the accumulator alone (`if (e > m) m = e`), or takes its place (`m = m > e ? m : e`)
    bool chain = false;       // REDUCE: `acc = acc + a + b`, joined into one value: only for integers
    bool ordered = false;     // REDUCE: a floating-point sum added up in the order of the source, lane by lane
    bool sad = false;         // REDUCE: acc += abs(a[i] - b[i]) over unsigned bytes: vpsadbw on the refs sad_a, sad_b
    int sad_a = -1, sad_b = -1;
    enum : int8_t { B_NONE, B_COUNT, B_SUM, B_SSUM, B_ANY, B_ALL, B_BITS };
    int8_t bk = B_NONE;       // REDUCE in byte_loop(): what is collected, in register breg; bneg: the answer is the opposite; bval: what is added or assigned (-1: 1)
    bool bneg = false; int breg = -1, bval = -1;
    bool cond_store = false;  // STORE made from an assignment under a condition (one source statement or two)
    uint32_t eq_tok = 0, end_tok = 0;   // STORE: the assignment operator and the `;`
};

struct ScanStep { std::string name; int dir; bool ptr; Kind k; bool pre = false; };        // gpu_vec_scan.hpp: a variable that moves by one each time; pre: `while (++v < n)`
struct ScanLeaf { uint32_t a, b; bool neg; };        // tokens of one term of the condition under which the loop goes on (neg: of its opposite)
struct BlockFn { uint32_t s, lp, rp, lb, rb; };      // a static function: its declaration, parameter list and body (tokens)

class Rewriter {
    friend class BlockVec;
    bool block(uint32_t q, uint32_t fend, std::string& out, std::string& what);     // gpu_block_vec.hpp
    std::unordered_map<std::string_view, BlockFn> block_fn, sum_fn, expr_fn;
    // ---- lanes of 16 bits and calls of one-line functions: gpu_vec_word.hpp ----
    std::unordered_map<std::string_view, BlockFn> line_fn;      // static functions that are one `return`
    std::vector<std::pair<std::string, int>> line_par;          // the parameters of the one being read in place of its call, and their values
    // The values an integer expression can take: lo <= value <= hi + sum(sym[c] * c) over factors c >= 0 known at run time.
    struct Range {
        bool ok = false; long lo = 0, hi = 0;
        std::map<std::string, long> sym;
        bool in(long a, long b) const { return ok && sym.empty() && lo >= a && hi <= b; }
    };
    struct Word { struct Term { int a = -1, b = -1; bool neg = false; }; std::vector<Term> terms; bool byte = false; };     // byte: the value is 0 to 255
    std::vector<Word> words;                                    // one per statement
    std::map<int, Range> temp_range;
    std::set<std::string> word_guard;                           // tests at run time
    bool word_mode = false, word_wide = false, word_both = false, word_on = false;
    Range range(int n) const;
    bool twin(int a, int b) const;
    int clip_of(int n) const;
    bool computes_const(int n) const;
    int copy_tree(int n);
    int inline_call(const std::string& name, uint32_t t0);
    int fits16(int n);
    int word_tree(int n);
    bool word_stmts();
    bool word_loop(bool keep_last, std::string& vec, int& unroll);
    void word_store(const Stmt& st, const Word& w);
    void word_sum(const Word& w, int acc);
    // ---- loops in the order of memory: gpu_loop_order.hpp ----
    bool ord_first = false, ord_skip = false;
    bool ord = false;           // the nest is read for order_nest(): members, sums, casts and unsigned arithmetic in subscripts
    struct NRed { std::string name; Kind k; int cls; };         // `s += e` with s from outside the nest; cls: 1 + and -, 2 |, 3 &, 4 ^
    std::vector<NRed> nreds;
    static constexpr long order_strip = 1024;
    Kind idx_kind(int e) const;
    int idx_wraps(int e, bool top) const;
    bool int_tree(int n) const { return n < 0 || ((N[n].op == Node::LOOPVAR || N[n].k == K_NONE || kint(N[n].k)) && int_tree(N[n].a) && int_tree(N[n].b) && int_tree(N[n].c)); }
    std::string word_test;                                      // word_guard as one condition
    // ---- bytes and words in lanes of their own size: gpu_vec_bytes.hpp ----
    struct Val { Kind k = K_NONE; long lo = 0, hi = 0; };       // C's type of a value and the values it can have
    bool byte_on = false, narrow_temp = false, set_flags = false;
    int byte_lane = 0, byte_zero = -1, byte_high = -1;
    long byte_base = 0, byte_done = -1;
    std::map<int, Val> byte_temp;
    std::set<std::string> byte_guard;                           // tests at run time
    static Val val_full(Kind k);
    static Val val_fit(Kind k, __int128 lo, __int128 hi);
    bool val_inv(int n) const;
    Val val_of(int n) const;
    int byte_node(Node::Op op, int a, int b, Kind k);
    int byte_lit(long v, Kind k);
    int byte_low(int n);
    int byte_mask(int n);
    bool byte_stmts(bool narrow);
    bool byte_pass(int n);
    bool byte_gen(bool keep_last, int copies, int low, std::string& out);
    bool byte_loop(bool keep_last, std::string& vec, bool narrow);
    bool set_flag();
    // ---- loops that end at an element: gpu_vec_scan.hpp ----
    struct Scan;
    bool scan(uint32_t i, uint32_t fend, std::string& out, uint32_t& end, std::string& what);
    bool scan_terms(Scan& sc, uint32_t a, uint32_t b, bool neg, int depth);
    bool scan_step(Scan& sc, uint32_t a, uint32_t b, bool pre);
    bool scan_still(const Scan& sc, uint32_t a, uint32_t b, bool& sgn) const;
    bool scan_bound(Scan& sc, const struct ScanLeaf& l);
    bool scan_looks(Scan& sc, const struct ScanLeaf& l, std::string& out, bool& any);
    const struct ScanStep* scan_of(const Scan& sc, uint32_t t) const;
    // the `while` at i, behind a `}`: does it close a `do {`?
    bool do_tail(uint32_t i) const {
        int depth = 0;
        for (uint32_t j = i - 1; j > 0; j--) { if (is(j, "}")) depth++; else if (is(j, "{") && --depth == 0) return is(j - 1, "do"); }
        return false;
    }
    char s_last(uint32_t t) const { return s[T[t].off + T[t].len - 1]; }
    std::string row_loop(const std::string& flag, uint32_t o, uint32_t rp, const std::string& steps, const std::string& init, const std::string& types, const std::string& decls, const std::string& rest);
public:
    // (toks: the tokens of src, when somebody has them already)
    Rewriter(std::string_view src, const Options& o, std::vector<Tok>* toks = nullptr) : s(src), opt(o) { if (toks && !toks->empty()) { T.swap(*toks); return; } T.reserve(src.size() / 3 + 16); lex(s, T); }

    struct Rep { uint32_t t0, t1; std::string text; };
    std::vector<std::pair<size_t, std::string>> adds;       // text that goes in at a place: in front of and behind the loop over the rows (row_pre)
    std::string row_pre; uint32_t row_t0 = 0, row_t1 = 0;
    // An interchanged nest: what replaces it, and where in that text the new inner loop begins.
    struct NestRep { uint32_t t0, t1; std::string text; size_t inner_rel; uint32_t inner_for_off; std::string fn, outer, inner, what; bool split = false, walk = false, free = false, direct = false, order = false, big = false; size_t orig_rel = 0; };
    std::vector<NestRep> nest_reps;
    uint32_t tok_off(uint32_t i) const { return T[i].off; }
    uint32_t tok_end(uint32_t i) const { return T[i].off + T[i].len; }

    int run(std::string& out, std::vector<std::string>* report) {
        std::vector<Rep> reps;
        nest_reps.clear();
        scopes.clear(); scopes.emplace_back();
        uint32_t p = 0;
        const uint32_t n = (uint32_t)T.size();
        // library functions the rewriter knows as operators: not when this file defines them itself
        user_fns.clear();
        if (s.find("abs") != std::string_view::npos || s.find("sqrt") != std::string_view::npos || s.find("fma") != std::string_view::npos) {
            int depth = 0;
            for (uint32_t i = 0; i + 1 < n; i++) {
                if (T[i].kind == T_PUNCT) { if (is(i, "{")) depth++; else if (is(i, "}")) depth--; continue; }
                if (depth != 0 || T[i].kind != T_ID || !is(i + 1, "(")) continue;
                const std::string_view v = tx(i);
                if (!(v == "abs" || v == "labs" || v == "llabs" || v == "fabs" || v == "fabsf" || v == "sqrt" || v == "sqrtf" || v == "fma" || v == "fmaf")) continue;
                const uint32_t e = match_close(i + 1);
                if (e + 1 < n && !(is(e + 1, ";") || is(e + 1, ",") || is(e + 1, "__attribute__") || is(e + 1, "__asm__") || is(e + 1, "asm") || is(e + 1, ")"))) user_fns.insert(v);
            }
        }
        while (p < n) {
            // ---- file scope ----
            if (T[p].kind == T_STR) { p++; continue; }
            if (is(p, ";")) { p++; continue; }
            uint32_t q = p; bool fdef = false; std::string fname;
            if (!external(q, fdef, fname)) {
                // not understood: skip to the end of this declaration or function body
                while (q < n && !is(q, ";") && !is(q, "{")) q = skip_group(q);
                if (q < n && is(q, "{")) q = match_close(q) + 1; else q++;
                while (scopes.size() > 1) scopes.pop_back();
                p = q; continue;
            }
            if (!fdef) { p = q; continue; }
            // ---- a function body: q is at its `{`, the parameters are in scopes[1] ----
            const uint32_t fend = match_close(q);
            if (fend >= n) break;
            // Names whose address the function takes. Every doubt counts as taken: `(T)&x` and
            // `(a) & x` look alike without knowing whether the parentheses hold a type. The code
            // generator repeats this scan on its own tokens (VI_ISREG) for every name a guard relies on.
            addr_taken.clear(); fn_asm = false;
            for (uint32_t i = q; i < fend; i++) {
                if (T[i].kind == T_ID && T[i].c0 != '&' && (tx(i) == "asm" || tx(i) == "__asm__" || tx(i) == "__asm")) fn_asm = true;
                if (!is(i, "&")) continue;
                bool binary = i > 0 && (T[i - 1].kind == T_ID ? !keyword(tx(i - 1)) : (T[i - 1].kind == T_NUM || T[i - 1].kind == T_STR || is(i - 1, "]")));
                if (!binary && i > 0 && is(i - 1, ")")) {
                    uint32_t m = i - 1; int pd = 0;
                    while (m > q) { if (is(m, ")")) pd++; else if (is(m, "(")) { if (--pd == 0) break; } m--; }
                    // a call `f(..) & x`, or parentheses that cannot be a type name: two names, a name
                    // after `*`, a string, or an operator other than `*` and brackets
                    bool expr = m > q && ((T[m - 1].kind == T_ID && (!keyword(tx(m - 1)) || is(m - 1, "sizeof"))) || is(m - 1, ")") || is(m - 1, "]"));
                    int ids = 0;
                    for (uint32_t j = m + 1; j + 1 < i && !expr; j++) {
                        if (T[j].kind == T_ID) { if (!keyword(tx(j)) && (++ids > 1 || is(j - 1, "*"))) expr = true; }
                        else if (T[j].kind == T_STR) expr = true;
                        else if (T[j].kind == T_PUNCT && !(is(j, "*") || is(j, "(") || is(j, ")") || is(j, "[") || is(j, "]"))) expr = true;
                    }
                    binary = expr;
                }
                if (binary) continue;
                // `&name`, `&(name)`: the variable's own address. `&name[..]`, `&(name)[..]`, `&name->..`
                // only use its value.
                uint32_t j = i + 1; int par = 0;
                while (j < fend && is(j, "(")) { j++; par++; }
                if (j < fend && T[j].kind == T_ID) {
                    uint32_t e = j + 1;
                    while (par > 0 && is(e, ")")) { e++; par--; }
                    if (!is(e, "[") && !is(e, "->")) addr_taken.insert(tx(j));
                }
            }
            cur_fn = fname; fn_b = q; fn_e = fend;
            std::vector<uint32_t> for_end;   // ends of `for` statements whose header scope is open
            std::vector<size_t> for_depth;
            std::vector<uint32_t> for_beg;
            assigned.clear();
            if (opt.tight) for (uint32_t j = q; j < fend; j++) {     // parameters that are not assigned keep the caller's value
                if (T[j].kind != T_ID) continue;
                static const char* const as[] = {"=", "+=", "-=", "++", "--", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="};
                uint32_t a = j, b = j + 1;      // (`(p) = ..` and `*&p`: the parentheses are skipped, `&p` is in addr_taken)
                while (a > q && is(a - 1, "(") && is(b, ")")) { a--; b++; }
                bool w = a > q && (is(a - 1, "++") || is(a - 1, "--"));
                for (auto* x : as) w |= is(b, x);
                if (w) assigned.insert(tx(j));
            }
            if (opt.block && !fn_asm && q > 2 && is(q - 1, ")")) {
                // straight-line code in vectors: functions of moderate size with a counted loop
                uint32_t lp = q - 1; int d = 0;
                for (; lp > p; lp--) { if (is(lp, ")")) d++; else if (is(lp, "(") && --d == 0) break; }
                bool loops = false, arr = false;
                if (fend - q < 1500) for (uint32_t j = q; j < fend; j++) { loops |= T[j].c0 == 'f' && is(j, "for"); arr |= is(j, "["); }
                std::string text, what;
                if (loops && arr && block(q, fend, text, what)) {
                    reps.push_back({q, fend + 1, text});
                    if (report) report->push_back(fname + ": " + what);
                    while (scopes.size() > 1) scopes.pop_back();
                    p = fend + 1; continue;
                }
                if (fend - q < 200) for (uint32_t j = p; j < lp; j++) if (is(j, "static")) { block_fn[tx(lp - 1)] = {p, lp, q - 1, q, fend}; break; }
            }
            if (opt.word && fend - q < 80 && fend - q > 3 && q > 2 && is(q - 1, ")") && is(q + 1, "return") && is(fend - 1, ";")) {
                uint32_t lp = q - 1; int d = 0; bool st = false, one = true;
                for (; lp > p; lp--) { if (is(lp, ")")) d++; else if (is(lp, "(") && --d == 0) break; }
                for (uint32_t j = p; j < lp; j++) { st |= is(j, "static"); one &= !is(j, "noinline") && !is(j, "__noinline__"); }
                for (uint32_t j = q + 1; j < fend - 1; j++) one &= !is(j, ";");
                if (lp > p && st && one && is_name(lp - 1)) line_fn[tx(lp - 1)] = {p, lp, q - 1, q, fend};
            }
            if (opt.outer && fend - q < 150 && q > 2 && is(q - 1, ")")) {       // (for sum_call())
                uint32_t lp = q - 1; int d = 0, fors = 0;
                for (; lp > p; lp--) { if (is(lp, ")")) d++; else if (is(lp, "(") && --d == 0) break; }
                for (uint32_t j = q; j < fend; j++) fors += T[j].c0 == 'f' && is(j, "for");
                if (lp > p && fors == 1 && is_name(lp - 1)) sum_fn[tx(lp - 1)] = {p, lp, q - 1, q, fend};
            }
            if (opt.outer && opt.counter && fend - q < 80 && fend > q + 2 && is(q, "{") && is(q + 1, "return") && is(q - 1, ")")) {      // (for expr_call())
                uint32_t lp = q - 1; int d = 0;
                for (; lp > p; lp--) { if (is(lp, ")")) d++; else if (is(lp, "(") && --d == 0) break; }
                if (lp > p && is_name(lp - 1)) expr_fn[tx(lp - 1)] = {p, lp, q - 1, q, fend};
            }
            if (!opt.loops) { while (scopes.size() > 1) scopes.pop_back(); p = fend + 1; continue; }
            uint32_t i = q;
            while (i <= fend) {
                while (!for_end.empty() && i >= for_end.back()) { scopes.resize(for_depth.back()); for_end.pop_back(); for_depth.pop_back(); for_beg.pop_back(); }
                if (i == fend) break;
                if (is(i, "{")) { scopes.emplace_back(); i++; continue; }
                if (is(i, "}")) { if (scopes.size() > 2) scopes.pop_back(); i++; continue; }
                // memcpy / memmove of a literal 16, 32, 48 or 64 bytes: 16-byte moves
                if (opt.wide_copy && is_id(i) && (T[i].c0 == 'm' || T[i].c0 == '_') && is(i + 1, "(") && !(i > 0 && (is(i - 1, ".") || is(i - 1, "->"))) &&
                    (tx(i) == "memcpy" || tx(i) == "memmove" || tx(i) == "__builtin_memcpy" || tx(i) == "__builtin_memmove")) {
                    const Sym* sy = find(tx(i));
                    const uint32_t rp = match_close(i + 1);
                    uint32_t c1 = 0, c2 = 0; int commas = 0;
                    for (uint32_t j = i + 2; j < rp; j = skip_group(j)) if (is(j, ",")) { commas++; if (commas == 1) c1 = j; else c2 = j; }
                    if ((!sy || (!sy->local && !sy->is_typedef)) && rp < fend && commas == 2 && c1 > i + 2 && c2 > c1 + 1 && c2 + 1 < rp) {
                        uint32_t a = c2 + 1, b = rp;
                        while (b - a >= 3 && is(a, "(") && match_close(a) == b - 1) { a++; b--; }
                        const std::string_view sz = (b - a == 1 && T[a].kind == T_NUM) ? tx(a) : std::string_view();
                        if (sz == "16" || sz == "32" || sz == "48" || sz == "64") {
                            reps.push_back({i, rp + 1, "__builtin_gpucc_vec(" + std::to_string((int)VI_COPY) + ",0,0,0,0," + std::string(sz) + ",(" +
                                                       text(i + 2, c1) + "),(" + text(c1 + 1, c2) + "))"});
                            n_copies++;
                            i = rp + 1; continue;
                        }
                    }
                }
                if (opt.tight && opt.interchange && !fn_asm && is(i, "do") && is(i + 1, "{")) {
                    NestRep nr;
                    if (countdown(i, fend, nr)) { nr.fn = fname; i = nr.t1; nest_reps.push_back(nr); continue; }
                }
                if (opt.reroll && opt.interchange && !fn_asm && is(i + 1, "[") && is_name(i) && (is(i - 1, ";") || is(i - 1, "{") || is(i - 1, "}"))) {
                    NestRep nr;
                    if (!kept(i) && reroll(i, fend, nr)) { nr.fn = fname; i = nr.t1; nest_reps.push_back(nr); continue; }
                }
                if (opt.scan && !fn_asm && (is(i, "while") || is(i, "for")) && !(i > 0 && is(i - 1, "}") && is(i, "while") && do_tail(i))) {
                    std::string text, what; uint32_t end = 0;
                    const int id0 = loop_id;
                    if (scan(i, fend, text, end, what)) { reps.push_back({i, end, text}); if (report) report->push_back(fname + ": " + what + pos_tag(i)); i = end; continue; }
                    loop_id = id0;
                }
                if (opt.walk && opt.interchange && !fn_asm && (is(i, "while") || is(i, "do"))) {
                    NestRep nr;
                    if (!kept(i) && walk(i, fend, nr)) { nr.fn = fname; i = nr.t1; nest_reps.push_back(nr); continue; }
                }
                if (is(i, "for") && is(i + 1, "(")) {
                    const uint32_t fe = skip_stmt(i);
                    std::string text, what;
                    if (opt.interchange && !fn_asm && fe <= fend) {
                        NestRep nr;
                        if (split(i, fe, nr)) { nr.fn = fname; nest_reps.push_back(nr); i = fe; continue; }
                    }
                    if (fn_asm) { past_header = true; var = "?"; why = "the function contains an asm statement"; }
                    row = Row();
                    if (opt.tight && !fn_asm && fe <= fend && !for_beg.empty()) enclosing(for_beg.back(), for_end.back(), i, fe);
                    if (fe <= fend && !fn_asm && loop(i, fe, text, what)) {
                        if (row.done) {
                            const uint32_t o = for_beg.back(), oe = for_end.back();
                            reps.push_back({o, oe, text});
                            if (report) report->push_back(fname + ": " + what + pos_tag(i));
                            i = oe; continue;
                        }
                        reps.push_back({i, fe, text});
                        if (!row_pre.empty()) { adds.push_back({T[row_t0].off, row_pre}); adds.push_back({T[row_t1 - 1].off + T[row_t1 - 1].len, " }"}); }
                        if (report) report->push_back(fname + ": " + what + pos_tag(i));
                        i = fe; continue;
                    }
                    if (opt.walk && opt.interchange && !fn_asm && fe <= fend && !kept(i)) {
                        const std::string sv_var = var, sv_why = why; const bool sv_ph = past_header;
                        NestRep nr;
                        if (walk(i, fend, nr)) { nr.fn = fname; i = nr.t1; nest_reps.push_back(nr); continue; }
                        var = sv_var; why = sv_why; past_header = sv_ph;
                    }
                    if (opt.interchange && !fn_asm && fe <= fend && !kept(i)) {
                        const std::string sv_var = var, sv_why = why; const bool sv_ph = past_header;
                        NestRep nr;
                        // (only where that was the first thing loop() refused: a proposal that gives no vector loop costs another scan of the file)
                        if ((opt.index && sv_why == "temporary in a subscript" && index_temps(i, fe, nr)) || (opt.down && sv_why == "the counter runs downwards" && upwards(i, fe, nr)) ||
                            (opt.unit && (!sv_ph || sv_why == "stores elements that are not consecutive") && unit_step(i, fe, nr))) { nr.fn = fname; nest_reps.push_back(nr); i = fe; continue; }
                        var = sv_var; why = sv_why; past_header = sv_ph;
                    }
                    if (opt.outer && opt.interchange && !fn_asm && fe <= fend && !kept(i)) {
                        const std::string sv_var = var, sv_why = why; const bool sv_ph = past_header;
                        NestRep nr;
                        if (sum_call(i, fe, nr) || expr_call(i, fe, nr)) { nr.fn = fname; nest_reps.push_back(nr); i = fe; continue; }
                        var = sv_var; why = sv_why; past_header = sv_ph;
                    }
                    if ((opt.interchange || opt.outer) && !fn_asm && fe <= fend) {
                        // a nest whose inner loop walks down the rows: the loops change places (the
                        // new text is scanned again by rewrite(), which then sees a loop along a row)
                        const std::string sv_var = var, sv_why = why; const bool sv_ph = past_header;
                        NestRep nr;
                        if (nest(i, fe, nr)) {
                            if (nr.direct) { reps.push_back({i, fe, nr.text}); if (report) report->push_back(fname + ": " + nr.what + pos_tag(i)); i = fe; continue; }
                            nr.fn = fname; nest_reps.push_back(nr); i = fe; continue; }
                        var = sv_var; why = sv_why; past_header = sv_ph;
                    }
                    if (report && past_header) report->push_back(fname + ": loop over " + var + " not vectorised: " + (why.empty() ? "shape" : why) + pos_tag(i));
                    else if (report && opt.report_pos) report->push_back(fname + ": loop not vectorised: header is not `for (i = start; i < bound; i++)` over a local int/long counter" + pos_tag(i));
                    // not recognised: its header may declare a counter, visible to the end of the statement
                    for_end.push_back(fe); for_depth.push_back(scopes.size()); for_beg.push_back(i);
                    scopes.emplace_back();
                    uint32_t d = i + 2;
                    if (!decl(d, true)) d = i + 2;
                    i = d; continue;
                }
                const bool at_start = i > 0 && (is(i - 1, ";") || is(i - 1, "{") || is(i - 1, "}") || is(i - 1, ":"));   // (after a label too)
                if (at_start) { uint32_t d = i; if (decl(d, true)) { i = d; continue; } }
                i++;
            }
            while (scopes.size() > 1) scopes.pop_back();
            p = fend + 1;
        }
        if (report && n_copies) report->push_back(std::to_string(n_copies) + " constant-size memcpy/memmove call(s) of 16..64 bytes as 16-byte moves");
        if (reps.empty()) return 0;
        out.clear(); out.reserve(s.size() + reps.size() * 1024);
        size_t at = 0;
        struct Edit { size_t b, e; const std::string* text; };
        std::vector<Edit> edits;
        for (auto& r : reps) edits.push_back({T[r.t0].off, T[r.t1 - 1].off + T[r.t1 - 1].len, &r.text});
        for (auto& a : adds) edits.push_back({a.first, a.first, &a.second});
        std::stable_sort(edits.begin(), edits.end(), [](const Edit& x, const Edit& y) { return x.b < y.b; });
        for (auto& x : edits) { out.append(s.substr(at, x.b - at)); out += *x.text; at = x.e; }
        out.append(s.substr(at));
        return (int)reps.size();
    }

private:
    std::string_view s;
    Options opt;
    std::vector<Tok> T;
    // (keys are views into the source text, which outlives the tables)
    std::vector<std::unordered_map<std::string_view, Sym>> scopes;   // [0] file scope, [1] parameters, [2..] blocks
    std::unordered_set<std::string_view> addr_taken;
    std::unordered_set<std::string_view> assigned;     // names the function assigns to
    // The loop around a loop with a constant trip count, when it does nothing else but step integers and pointers:
    //     for (y = 0; y < h; y++) { for (x = 0; x < 16; x++) sum += abs(p[x] - q[x]);  p += sp; q += sq; }
    //     for (k = 0; k < 16; k++) for (j = 0; j < 16; j++) sum[j] += a[16 * i + k] * b[16 * k + j];
    // The accumulators, and elements that every pass loads and stores again, then stay in vector registers for all
    // passes: one value is not stored and loaded again per pass (the next pass waits for that), nor are the lanes added up.
    struct Row {
        bool on = false, done = false;
        bool runs = false;                  // at least one pass for certain
        std::set<std::string> names;        // every name in the header of the outer loop and behind the inner one
        std::string init, head, tail;       // `y = 0`, `; y < h; y++`, `p += sp; q += sq;`
        std::string decl;                   // `int y = 0` or `y = 0`
        std::string orig;                   // the whole statement as written
    } row;
    // only integers and pointers held in variables, constants and simple operators: no vector register is used by [a, b)
    bool plain_ints(uint32_t a, uint32_t b, std::set<std::string>& names) const {
        static const char* const ok[] = {"=", "+=", "-=", "++", "--", "+", "-", ";", "<", "<=", ">", ">=", "!=", "<<", "*", "&"};
        for (uint32_t j = a; j < b; j++) {
            if (T[j].kind == T_ID) {
                const Sym* y = find(tx(j));
                if (keyword(tx(j)) || !y || !y->local || y->vol || y->is_typedef || y->dims > (y->param ? 1 : 0)) return false;
                if (y->ptr == 0 && y->dims == 0 && !kint(y->k)) return false;
                names.insert(std::string(tx(j)));
            } else if (T[j].kind == T_NUM) {
                for (char ch : tx(j)) if (ch < '0' || ch > '9') return false;
            } else if (T[j].kind == T_PUNCT) {
                bool k = false;
                for (auto* x : ok) k |= is(j, x);
                if (!k) return false;
                // (`*` and `&` between two operands only: no load, no address)
                if ((is(j, "*") || is(j, "&")) && !(j > a && (T[j - 1].kind == T_ID || T[j - 1].kind == T_NUM))) return false;
            } else return false;
        }
        return true;
    }
    void enclosing(uint32_t o, uint32_t oe, uint32_t i, uint32_t fe) {
        const uint32_t lp = o + 1, rp = match_close(lp);
        if (rp >= i) return;
        uint32_t b = rp + 1;
        const bool block = is(b, "{");
        if (block) { b++; if (match_close(b - 1) != oe - 1) return; }
        while (b < i && T[b].c0 == '#') b++;
        if (b != i || (block ? fe > oe - 1 : fe != oe)) return;
        uint32_t s1 = lp + 1;
        while (s1 < rp && !is(s1, ";")) s1 = skip_group(s1);
        if (s1 >= rp) return;
        // `int y = 0` or `y = 0`
        uint32_t v = s1 >= lp + 4 ? s1 - 3 : 0;
        if (!v || T[v].kind != T_ID || keyword(tx(v)) || !is(v + 1, "=") || T[v + 2].kind != T_NUM) return;
        if (v != lp + 1 && !(v == lp + 2 && (is(lp + 1, "int") || is(lp + 1, "long") || is(lp + 1, "unsigned")))) return;
        Row r;
        if (!plain_ints(v, rp, r.names) || (block && !plain_ints(fe, oe - 1, r.names))) return;
        r.init = text(v, s1); r.decl = text(lp + 1, s1); r.head = text(s1, rp); r.tail = block ? text(fe, oe - 1) : std::string();
        // `y = 0; y < 16`
        if (is(s1 + 1, std::string(tx(v)).c_str()) && is(s1 + 2, "<") && T[s1 + 3].kind == T_NUM && is(s1 + 4, ";") && tx(s1 + 3).size() < 8 && tx(v + 2).size() < 8)
            r.runs = strtol(std::string(tx(s1 + 3)).c_str(), nullptr, 0) > strtol(std::string(tx(v + 2)).c_str(), nullptr, 0);
        r.orig = "\n" + std::string(s.substr(T[o].off, T[oe - 1].off + T[oe - 1].len - T[o].off)) + "\n";
        r.on = true;
        row = r;
    }
    std::map<int, std::vector<int>> held;      // stored element -> its registers, one per vector, when kept over the outer loop
    std::string outer_pre;                     // what comes in front of the outer loop
    bool fn_asm = false;        // the function contains an asm statement: nothing in it is touched
    mutable bool last_static = false;   // specs(): `static` or a thread-local specifier was among them
    std::string cur_fn;
    uint32_t fn_b = 0, fn_e = 0;        // the tokens of its body
    // An array in the frame, or in a structure there (`local.A`), whose elements the function also uses one by one, with literal subscripts
    // (`P(A[0], A[1], ..)`): for at least half of `trip`. Written out, a short loop over it leaves every element a register of its own;
    // a vector loop would keep the array in memory for all those uses. Above UNR_MAX_TRIP the scalar copies cost more: three uses for each of them.
    bool split_array(const Ref& r, long trip, uint32_t l0, uint32_t l1) const {
        uint32_t e = r.t0;
        while (e < r.t1 && !is(e, "[")) { if (is(e, "->")) return false; e++; }
        const uint32_t n = e - r.t0;
        const Sym* b = n ? find(tx(r.t0)) : nullptr;
        if (!b || !b->local || b->param || b->ptr || r.sym.ptr || r.sym.dims < 1 || (n == 1 && !b->dims)) return false;
        std::set<std::string> seen; long uses = 0;
        for (uint32_t t = fn_b; t + n < fn_e; t++) {
            if (t == l0) { t = l1 - 1; continue; }
            if (T[t].c0 != T[r.t0].c0 || !is(t + n, "[") || (t > fn_b && (is(t - 1, ".") || is(t - 1, "->")))) continue;
            bool same = true;
            for (uint32_t j = 0; j < n && same; j++) same = tx(t + j) == tx(r.t0 + j);
            uint32_t p = t + n; std::string subs;
            while (same && is(p, "[")) {
                const uint32_t m = match_close(p);
                for (uint32_t j = p + 1; j < m && same; j++) same = T[j].kind == T_NUM || is(j, "+") || is(j, "-") || is(j, "(") || is(j, ")") || is(j, "*");
                subs += text(p, m + 1); p = m + 1;
            }
            if (same) { seen.insert(subs); uses++; }
        }
        return 2 * (long)seen.size() >= trip && (trip <= (long)UNR_MAX_TRIP || uses >= 3 * trip);
    }
    int loop_id = 0;
    bool loop_down = false;   // the loop being read counts down
    int n_copies = 0;

    // ---------- tokens ----------
    std::string pos_tag(uint32_t i) const { return opt.report_pos ? " @" + std::to_string(T[i].off) : std::string(); }
    std::string_view tx(uint32_t i) const { return i < T.size() ? s.substr(T[i].off, T[i].len) : std::string_view(); }
    bool is(uint32_t i, const char* p) const {
        if (i >= T.size()) return false;
        const Tok& t = T[i];
        if (t.c0 != p[0] || t.kind == T_STR) return false;   // (almost every test ends here)
        const size_t n = strlen(p);
        return t.len == n && memcmp(s.data() + t.off, p, n) == 0;
    }
    bool is_id(uint32_t i) const { return i < T.size() && T[i].kind == T_ID; }
    static bool keyword(std::string_view v) {
        static const std::unordered_set<std::string_view> kw = {"for", "if", "else", "while", "do", "return", "sizeof", "int", "long", "unsigned", "signed", "short",
            "char", "double", "float", "const", "volatile", "static", "register", "struct", "union", "enum", "goto", "break", "continue",
            "switch", "case", "default", "void", "typedef", "extern", "auto", "restrict", "inline", "_Bool", "_Generic", "__typeof__", "typeof",
            "__restrict", "__restrict__", "__inline", "__inline__", "__extension__", "__attribute__", "_Atomic", "_Alignof", "__alignof__",
            "_Noreturn", "__const", "__volatile__", "__signed__", "_Complex", "__int128", "__asm__", "asm", "__builtin_va_list", "_Static_assert",
            "__typeof", "_Alignas", "_Thread_local", "__thread"};
        return kw.count(v) != 0;
    }
    bool is_name(uint32_t i) const { return is_id(i) && !keyword(tx(i)); }
    std::string text(uint32_t t0, uint32_t t1) const {
        return t1 > t0 ? std::string(s.substr(T[t0].off, T[t1 - 1].off + T[t1 - 1].len - T[t0].off)) : std::string();
    }
    // index of the token closing the bracket at i (T.size() when unbalanced)
    uint32_t match_close(uint32_t i) const {
        int d = 0;
        for (uint32_t j = i; j < T.size(); j++) {
            if (T[j].kind != T_PUNCT) continue;
            const char c = s[T[j].off];
            if (T[j].len == 1 && (c == '(' || c == '[' || c == '{')) d++;
            else if (T[j].len == 1 && (c == ')' || c == ']' || c == '}')) { if (--d == 0) return j; }
        }
        return (uint32_t)T.size();
    }
    // one token, or a whole bracketed group
    uint32_t skip_group(uint32_t i) const {
        if (is(i, "(") || is(i, "[") || is(i, "{")) { const uint32_t m = match_close(i); return m >= T.size() ? m : m + 1; }
        return i + 1;
    }
    // the token after the statement starting at i
    uint32_t skip_stmt(uint32_t i) const {
        const uint32_t n = (uint32_t)T.size();
        if (i >= n) return n;
        if (is(i, "{")) return skip_group(i);
        if ((is(i, "for") || is(i, "while") || is(i, "switch")) && is(i + 1, "(")) return skip_stmt(skip_group(i + 1));
        if (is(i, "if") && is(i + 1, "(")) {
            uint32_t e = skip_stmt(skip_group(i + 1));
            if (is(e, "else")) e = skip_stmt(e + 1);
            return e;
        }
        if (is(i, "do")) {
            uint32_t e = skip_stmt(i + 1);
            while (e < n && !is(e, ";")) e = skip_group(e);
            return e < n ? e + 1 : n;
        }
        while (i < n && !is(i, ";")) {
            if (is(i, "}")) return i;   // malformed: stop at the enclosing block's end
            i = skip_group(i);
        }
        return i < n ? i + 1 : n;
    }

    // ---------- declarations ----------
    const Sym* find(std::string_view name) const {
        if (!paths.empty() && name.find_first_of(".>") != std::string_view::npos) { auto it = paths.find(std::string(name)); return it == paths.end() ? nullptr : &it->second; }
        for (size_t i = scopes.size(); i-- > 0;) { auto it = scopes[i].find(name); if (it != scopes[i].end()) return &it->second; }
        return nullptr;
    }
    void skip_attrs(uint32_t& p) const {
        for (;;) {
            if ((is(p, "__attribute__") || is(p, "__asm__") || is(p, "asm") || is(p, "_Alignas")) && is(p + 1, "(")) p = skip_group(p + 1);
            else if (is(p, "__extension__")) p++;
            else break;
        }
    }
    // Declaration specifiers at p. False: no type here. `base.k == K_NONE`: a type this file does not handle.
    bool specs(uint32_t& p, Sym& base, bool& is_typedef, bool& is_extern) const {
        int n_long = 0; bool uns = false, sig = false, chr = false, sht = false, in = false, flt = false, dbl = false, other = false, any = false;
        bool td_used = false; Sym td; int st = -1;
        is_typedef = false; is_extern = false; base = Sym(); last_static = false;
        for (;;) {
            skip_attrs(p);
            if (!is_id(p)) break;
            const std::string_view v = tx(p);
            if (v == "typedef") { is_typedef = true; p++; }
            else if (v == "extern") { is_extern = true; p++; }
            else if (v == "static" || v == "_Thread_local" || v == "__thread") { last_static = true; p++; }
            else if (v == "register" || v == "inline" || v == "__inline" || v == "__inline__" || v == "const" || v == "__const" ||
                     v == "restrict" || v == "__restrict" || v == "__restrict__" || v == "auto" || v == "_Noreturn") p++;
            else if (v == "volatile" || v == "__volatile__" || v == "_Atomic") { base.vol = true; p++; if (is(p, "(")) { other = true; any = true; p = skip_group(p); } }
            else if (v == "unsigned") { uns = true; any = true; p++; }
            else if (v == "signed" || v == "__signed__") { sig = true; any = true; p++; }
            else if (v == "char") { chr = true; any = true; p++; }
            else if (v == "short") { sht = true; any = true; p++; }
            else if (v == "int") { in = true; any = true; p++; }
            else if (v == "long") { n_long++; any = true; p++; }
            else if (v == "float") { flt = true; any = true; p++; }
            else if (v == "double") { dbl = true; any = true; p++; }
            else if (v == "void" || v == "_Bool" || v == "_Complex" || v == "__int128" || v == "__builtin_va_list") { other = true; any = true; p++; }
            else if (v == "struct" || v == "union" || v == "enum") {
                other = true; any = true; p++;
                skip_attrs(p);
                std::string_view tag;
                if (is_name(p)) tag = tx(p++);
                if (v != "enum" && opt.members) st = struct_of(tag, p);
                if (is(p, "{")) p = skip_group(p);
            }
            else if (v == "__typeof__" || v == "typeof" || v == "__typeof") { other = true; any = true; p++; if (is(p, "(")) p = skip_group(p); }
            else if (!any && !keyword(v)) {
                const Sym* t = find(v);
                if (!t || !t->is_typedef) break;
                td = *t; td_used = true; any = true; p++;
            }
            else break;
        }
        if (!any) return false;
        if (td_used) {
            if (uns || sig || chr || sht || in || flt || dbl || n_long || other) base.k = K_NONE;
            else { base.k = td.k; base.ptr = td.ptr; base.dims = td.dims; base.st = td.st; }
            base.vol = base.vol || td.vol;
            return true;
        }
        if (other) { base.k = K_NONE; base.st = st; }
        else if (flt) base.k = (uns || sig || chr || sht || in || dbl || n_long) ? K_NONE : K_F32;
        else if (dbl) base.k = (uns || sig || chr || sht || in || n_long) ? K_NONE : K_F64;
        else if (chr) base.k = uns ? K_U8 : (sig || opt.walk) ? K_I8 : K_NONE;   // (plain char is taken as signed; the guard asks the compiler)
        else if (sht) base.k = uns ? K_U16 : K_I16;
        else if (n_long) base.k = uns ? K_U64 : K_I64;
        else base.k = uns ? K_U32 : K_I32;
        return true;
    }
    // ---------- structures ----------
    // The members of every structure and union defined in the file, by tag or by the place of the definition. What is
    // read here is only believed after the compiler agreed (the types in the guard); a tag defined twice has no members.
    struct Struct { bool known = false, twice = false; uint32_t at = 0; std::unordered_map<std::string_view, Sym> m; };
    mutable std::vector<Struct> structs;
    mutable std::unordered_map<std::string_view, int> tags;
    mutable std::unordered_map<uint32_t, int> unnamed;
    mutable std::unordered_map<std::string, Sym> paths;      // `s->n` -> what it is
    int struct_of(std::string_view tag, uint32_t p) const {
        int id;
        if (!tag.empty()) { auto it = tags.find(tag); id = it != tags.end() ? it->second : -1; if (id < 0) { id = (int)structs.size(); structs.emplace_back(); tags[tag] = id; } }
        else { auto it = unnamed.find(p); id = it != unnamed.end() ? it->second : -1; if (id < 0) { id = (int)structs.size(); structs.emplace_back(); unnamed[p] = id; } }
        if (!is(p, "{")) return id;
        if (structs[id].known) { if (structs[id].at != p) structs[id].twice = true; return id; }
        structs[id].known = true; structs[id].at = p;
        std::unordered_map<std::string_view, Sym> m;
        members_of(p, m);
        structs[id].m.swap(m);                               // (`structs` may have moved meanwhile)
        return id;
    }
    void members_of(uint32_t p, std::unordered_map<std::string_view, Sym>& m) const {
        const uint32_t e = match_close(p);
        const bool was_static = last_static;
        uint32_t q = p + 1;
        while (q < e) {
            Sym b; bool td = false, ex = false;
            uint32_t r = q;
            bool ok = specs(r, b, td, ex);
            if (ok && is(r, ";") && b.st >= 0) for (auto& x : structs[b.st].m) m.emplace(x);       // an unnamed one: its members are ours
            while (ok && r < e && !is(r, ";")) {
                Sym y = b; std::string_view name; uint32_t fn = 0;
                const uint32_t r0 = r;
                if (is(r, ":")) { r = skip_group(r + 1); }
                else {
                    if (!declarator(r, y, name, fn)) { ok = false; break; }
                    if (fn) { y.k = K_NONE; y.st = -1; }
                    if (is(r, ":")) { y.k = K_NONE; y.st = -1; while (r < e && !is(r, ",") && !is(r, ";")) r = skip_group(r); }      // a bit-field has no address
                    if (y.param) { y.k = K_NONE; y.param = false; }                           // (a pointer to rows)
                    if (!name.empty()) m[name] = y;
                }
                if (is(r, ",")) r++;
                if (r == r0) { ok = false; break; }
            }
            while (q < e && !is(q, ";")) q = skip_group(q);
            q++;
        }
        last_static = was_static;
    }
    // `name.a->b` from the member operator at p on: what it is, p behind it, `text` the whole. Every pointer that is read on the
    // way goes to `via`: it must hold still like the value itself.
    bool path_at(const Sym& base, const std::string& name, uint32_t& p, Sym& y, std::string& text, std::vector<std::pair<std::string, Sym>>& via) const {
        y = base; text = name;
        via.push_back({text, y});
        while (is(p, ".") || is(p, "->")) {
            const bool arrow = is(p, "->");
            const int depth = y.ptr + y.dims;
            if (y.st < 0 || y.vol || y.is_typedef || depth != (arrow ? 1 : 0) || !is_id(p + 1)) return false;
            const Struct& t = structs[y.st];
            if (!t.known || t.twice) return false;
            auto it = t.m.find(tx(p + 1));
            if (it == t.m.end() || tx(p + 1) == var || (nest_mode && tx(p + 1) == var2)) return false;
            const bool vol = y.vol;
            y = it->second; y.vol |= vol; y.local = false; y.param = false; y.path = true;
            text += std::string(tx(p)) + std::string(tx(p + 1));
            p += 2;
            if (is(p, "->")) via.push_back({text, y});
        }
        return true;
    }

    // One declarator at p. name empty: abstract. fn_lp: index of the `(` of a function declarator, else 0.
    bool declarator(uint32_t& p, Sym& sy, std::string_view& name, uint32_t& fn_lp) const {
        name = std::string_view(); fn_lp = 0;
        for (;;) {
            skip_attrs(p);
            if (is(p, "*")) { sy.ptr++; sy.restr = false; p++; }
            else if (is(p, "const") || is(p, "__const")) p++;
            else if (is(p, "restrict") || is(p, "__restrict") || is(p, "__restrict__")) { sy.restr = sy.ptr == 1; p++; }
            else if (is(p, "volatile") || is(p, "__volatile__") || is(p, "_Atomic")) { sy.vol = true; p++; }
            else break;
        }
        if (is(p, "(")) {   // (*name)(...), (*name)[n], (name): not a shape this file handles
            const uint32_t e = match_close(p);
            if (e >= T.size()) return false;
            uint32_t nm = p + 2;                                 // (`T (*const m)[n]`, `T (*restrict m)[n]`)
            if (opt.order & 32) while (is(nm, "const") || is(nm, "__const") || is(nm, "restrict") || is(nm, "__restrict") || is(nm, "__restrict__")) nm++;
            if (opt.members && is(p + 1, "*") && is_name(nm) && nm + 1 == e && is(e + 1, "[") && !sy.ptr && !sy.dims) {      // `T (*m)[n]`: a pointer to rows, like a parameter `T m[][n]`
                name = tx(nm); sy.dims = 1; sy.param = true; p = e + 1;
                while (is(p, "[")) { sy.dims++; p = skip_group(p); }
                skip_attrs(p);
                return true;
            }
            for (uint32_t j = p + 1; j < e; j++) if (is_name(j)) { name = tx(j); break; }
            sy.k = K_NONE;
            p = e + 1;
            while (is(p, "(") || is(p, "[")) p = skip_group(p);
            skip_attrs(p);
            return true;
        }
        if (is_name(p)) {
            name = tx(p); p++;
            if (is(p, "(")) { fn_lp = p; p = skip_group(p); sy.k = K_NONE; }
            else while (is(p, "[")) { sy.dims++; p = skip_group(p); }
        } else {
            while (is(p, "[")) { sy.dims++; p = skip_group(p); }
        }
        skip_attrs(p);
        return true;
    }
    void define(std::string_view name, const Sym& sy) { if (!name.empty()) scopes.back()[name] = sy; }
    // A declaration statement at p (block scope when `local`). True: its names are defined and p is after its `;`.
    bool decl(uint32_t& p, bool local) {
        uint32_t q = p; Sym base; bool td = false, ex = false;
        const bool have_specs = specs(q, base, td, ex);
        const bool is_static = last_static;
        if (!have_specs) {
            // `name name` or `name * name` where the first is not a known variable: a declaration with a
            // type this file does not know. The declared name must still hide outer ones.
            if (!is_name(q) || find(tx(q))) return false;
            uint32_t r = q + 1; bool star = false;
            while (is(r, "*") || is(r, "const") || is(r, "restrict") || is(r, "volatile")) { star = star || is(r, "*"); r++; }
            if (!is_name(r)) return false;
            if (!(is(r + 1, ";") || is(r + 1, "=") || is(r + 1, ",") || is(r + 1, "[") || (!star && is(r + 1, ")")))) return false;
            Sym u; u.local = local; define(tx(r), u);
            q = r + 1;
            while (q < T.size() && !is(q, ";")) { if (is(q, "}")) return false; q = skip_group(q); }
            p = q + 1; return true;
        }
        for (;;) {
            Sym sy = base; std::string_view name; uint32_t fn_lp = 0;
            if (!declarator(q, sy, name, fn_lp)) return false;
            sy.local = local && !ex && !is_static; sy.is_typedef = td;   // (a static local lives in memory like a global)
            if (fn_lp) sy.local = false;
            define(name, sy);
            if (is(q, "=")) {
                q++;
                while (q < T.size() && !is(q, ",") && !is(q, ";")) { if (is(q, "}") || is(q, ")")) return false; q = skip_group(q); }
            }
            if (is(q, ",")) { q++; continue; }
            if (is(q, ";")) { p = q + 1; return true; }
            return false;
        }
    }
    // A file-scope declaration or function definition at p. fdef: p is left at the body's `{` and the
    // parameters are in a new scope.
    bool external(uint32_t& p, bool& fdef, std::string& fname) {
        fdef = false;
        uint32_t q = p; Sym base; bool td = false, ex = false;
        if (!specs(q, base, td, ex)) return false;
        if (is(q, ";")) { p = q + 1; return true; }   // struct / enum definition alone
        for (;;) {
            Sym sy = base; std::string_view name; uint32_t fn_lp = 0;
            if (!declarator(q, sy, name, fn_lp)) return false;
            sy.is_typedef = td;
            define(name, sy);
            uint32_t kr = 0;                                 // `int f(a, n) int *a; {`: the declarations in between
            if (fn_lp && !td && opt.members && is_id(q) && !is(q, "__attribute__") && !is(q, "__asm__") && !is(q, "asm")) {
                uint32_t r = q; bool ok = true;
                while (r < T.size() && !is(r, "{")) { if (is(r, "}") || is(r, "=") || is(r, "(")) { ok = false; break; } r++; }
                if (ok && r < T.size() && is(r - 1, ";")) { kr = q; q = r; }
            }
            if (fn_lp && is(q, "{") && !td) {
                // parameters
                scopes.emplace_back();
                const uint32_t rp = match_close(fn_lp);
                uint32_t a = fn_lp + 1;
                while (a < rp) {
                    uint32_t e = a;
                    while (e < rp && !is(e, ",")) e = skip_group(e);
                    uint32_t r = a; Sym pb; bool ptd = false, pex = false;
                    if (specs(r, pb, ptd, pex)) {
                        Sym ps = pb; std::string_view pn; uint32_t plp = 0;
                        if (declarator(r, ps, pn, plp) && r == e) { ps.local = true; ps.param = true; if (plp) ps.k = K_NONE; define(pn, ps); }
                        else { for (uint32_t j = e; j-- > a;) if (is_name(j)) { Sym u; u.local = true; u.param = true; define(tx(j), u); break; } }
                    } else if (!is(a, "...")) {
                        for (uint32_t j = e; j-- > a;) if (is_name(j)) { Sym u; u.local = true; u.param = true; define(tx(j), u); break; }
                    }
                    a = e + 1;
                }
                while (kr && kr < q) {
                    Sym b; bool t2 = false, e2 = false;
                    if (!specs(kr, b, t2, e2)) break;
                    while (kr < q) {
                        Sym y = b; std::string_view n; uint32_t f2 = 0;
                        if (!declarator(kr, y, n, f2)) { kr = q; break; }
                        y.local = y.param = true; if (f2) y.k = K_NONE;
                        if (y.k == K_F32 && !y.ptr && !y.dims) y.k = K_NONE;     // (passed as a double)
                        define(n, y);
                        if (is(kr, ",")) { kr++; continue; }
                        if (is(kr, ";")) kr++; else kr = q;
                        break;
                    }
                }
                fname = std::string(name); fdef = true; p = q; return true;
            }
            if (fn_lp && !td && is_id(q)) {
                // an old-style definition: `name(a, b) int a; float *b; {`. The names between the
                // parentheses, then their declarations (a name without one is an int).
                const uint32_t rp = match_close(fn_lp);
                bool idlist = rp < T.size() && rp > fn_lp + 1 && ((rp - fn_lp) & 1) == 0;
                for (uint32_t a = fn_lp + 1; a < rp && idlist; a++) idlist = ((a - fn_lp) & 1) ? is_name(a) : is(a, ",");
                if (idlist) {
                    scopes.emplace_back();
                    for (uint32_t a = fn_lp + 1; a < rp; a += 2) { Sym u; u.k = K_I32; u.local = true; define(tx(a), u); }
                    uint32_t d = q; bool okd = true;
                    while (okd && d < T.size() && !is(d, "{")) okd = decl(d, true);
                    if (okd && is(d, "{")) {
                        for (auto& kv : scopes.back()) kv.second.param = true;   // (an array-shaped one is a pointer variable)
                        fname = std::string(name); fdef = true; p = d; return true;
                    }
                    scopes.pop_back();
                }
            }
            if (is(q, "=")) {
                q++;
                while (q < T.size() && !is(q, ",") && !is(q, ";")) q = skip_group(q);
            }
            if (is(q, ",")) { q++; continue; }
            if (is(q, ";")) { p = q + 1; return true; }
            return false;
        }
    }

    // ---------- the order of reads and stores ----------
    // Within one pass the vector loop runs the statements in the order of the source, each for all its elements. A store through x[i + k] and a read or a
    // store of the same place as y[i + m], in another step, then keep their order if the one that stands first in the body goes ahead: `a[i] = a[i + 1]`
    // reads every element before any pass stores it, `a[i] = ..; s = a[i - 1]` finds it stored already. So where the two ranges overlap it is enough that the
    // first one starts at the higher address (or at the same one). Returns 1: refs[r] has to start at or above refs[d], 2: at or below, 0: no such order.
    int order_need(size_t d, size_t r) const {
        const Ref *x = &refs[d], *y = &refs[r];      // (not with many elements: IRSmk, 27 of them, had 10% more instructions)
        if (!opt.near || refs.size() > 16 || x->col || y->col || x->two || y->two || ksize(x->sym.k) != ksize(y->sym.k)) return 0;
        struct Ev { uint32_t at; bool st; };
        auto events = [&](size_t n, std::vector<Ev>& v) {
            bool st = false, ld = false;
            for (auto& q : stmts) if (q.k == Stmt::STORE && q.ref == (int)n) {
                if (q.cond_store || q.cond >= 0 || q.end_tok <= q.eq_tok) return false;
                v.push_back({q.end_tok, true}); st = true;
            }
            for (auto& o : refs[n].occ) {
                bool target = false;
                for (auto& q : stmts) if (q.k == Stmt::STORE && q.ref == (int)n && q.eq_tok == o.t1 && is(q.eq_tok, "=")) target = true;
                if (!target) { v.push_back({o.t0, false}); ld = true; }
            }
            return st == refs[n].stored && (ld || !refs[n].loaded);
        };
        std::vector<Ev> a, b;
        if (!events(d, a) || !events(r, b)) return 0;
        int need = 0;
        for (auto& p : a) for (auto& q : b) if (p.st || q.st) need |= q.at < p.at ? 1 : 2;
        return need == 3 ? 0 : need;
    }
    // ---------- one loop ----------
    std::vector<Node> N;
    std::vector<Ref> refs;
    std::vector<IRef> irefs;
    std::vector<Temp> temps;
    std::vector<Stmt> stmts;
    std::string var;            // the counter
    Kind var_k = K_NONE;
    uint32_t pos = 0, lim = 0;  // parser position and end
    bool in_idx = false, in_cond = false, fail = false;
    std::set<std::string> scal_names, idx_names, cast_checks;
    std::set<std::string> row_ptrs;         // elements that are pointers to the rows the loop reads or stores
    std::set<std::string> path_via;         // variables and members that lead to the members the loop reads
    // While parsing the body: the elements every path of the iteration up to here reads or writes (refs:
    // index; irefs: index + must_iref), and those it writes. An element that is in `must` at the end of
    // the body is accessed in every iteration: reading it on the paths that do not is safe. Only an
    // element in `must_store` may be stored on the paths that do not store it.
    static constexpr int must_iref = 1 << 24;
    std::set<int> must, must_store;
    static std::set<int> both(const std::set<int>& a, const std::set<int>& b) {
        std::set<int> o;
        for (int x : a) if (b.count(x)) o.insert(x);
        return o;
    }
    std::string why;
    bool past_header = false;

    bool eat(const char* p) { if (pos < lim && is(pos, p)) { pos++; return true; } return false; }
    int mk(Node::Op op, int a, int b, uint32_t t0) {
        Node n; n.op = op; n.a = a; n.b = b; n.t0 = t0; n.t1 = pos;
        N.push_back(n); return (int)N.size() - 1;
    }
    int bad(const char* w) { if (why.empty()) why = w; fail = true; return -1; }
    int temp_of(std::string_view v) const {
        for (size_t i = 0; i < temps.size(); i++) if (temps[i].name == v) return (int)i;
        return -1;
    }
    // `(` type-name `)` at pos? Returns the kind (K_NONE: not a cast of a handled type), advances.
    bool cast_at(Kind& k, std::string& ttext) {
        if (!is(pos, "(")) return false;
        uint32_t q = pos + 1;
        if (!is_id(q)) return false;
        const std::string_view v = tx(q);
        bool typeish = v == "unsigned" || v == "signed" || v == "char" || v == "short" || v == "int" || v == "long" || v == "float" ||
                       v == "double" || v == "const" || v == "struct" || v == "union" || v == "enum" || v == "void" || v == "_Bool" || v == "volatile";
        if (!typeish) { const Sym* t = find(v); typeish = t && t->is_typedef && temp_of(v) < 0 && v != var; }
        if (!typeish) return false;
        Sym b; bool td = false, ex = false;
        if (!specs(q, b, td, ex) || td || ex) { k = K_NONE; return true; }
        if (!is(q, ")") || b.ptr || b.dims || b.vol) { k = K_NONE; return true; }
        ttext = text(pos + 1, q);
        k = b.k; pos = q + 1;
        return true;
    }
    // 'a', '\n', '\\', '\0', '\x7f'; -1: another one (from 128 on the value depends on the signedness of char)
    static int char_value(std::string_view v) {
        if (v.size() == 3 && v[1] != '\\') return (unsigned char)v[1] < 128 ? v[1] : -1;
        if (v.size() < 4 || v[1] != '\\') return -1;
        if (v.size() == 4) { static const char from[] = "ntrabfve\\'\"?", to[] = "\n\t\r\a\b\f\v\033\\'\"?"; if (const char* p = strchr(from, v[2])) return to[p - from]; }
        const bool hex = v[2] == 'x'; int x = 0;
        for (size_t i = hex ? 3 : 2; i + 1 < v.size(); i++) {
            const char c = v[i]; const int d = c >= '0' && c <= '9' ? c - '0' : hex && c >= 'a' && c <= 'f' ? c - 'a' + 10 : hex && c >= 'A' && c <= 'F' ? c - 'A' + 10 : 99;
            if (d >= (hex ? 16 : 8) || (x = x * (hex ? 16 : 8) + d) > 127) return -1;
        }
        return v.size() > (hex ? 4u : 3u) ? x : -1;
    }
    int primary() {
        if (fail || pos >= lim) return bad("expression");
        const uint32_t t0 = pos;
        { Kind ck; std::string tt;
          if (cast_at(ck, tt)) {
              if (ck == K_NONE || (in_idx && !(ord && kint(ck)))) return bad("cast");
              int e = unary(); if (e < 0) return -1;
              int n = mk(Node::CAST, e, -1, t0); N[n].k = ck; N[n].name = tt;
              cast_checks.insert(kcheck(tt, ck, true));
              return n;
          } }
        // `(p)[i]` and `(p + 2)[i]`, as macros write them
        uint32_t base = 0;
        if (opt.word && !nest_mode && !in_idx && line_par.empty() && is(pos, "(") && is_name(pos + 1)) {
            if (is(pos + 2, ")") && is(pos + 3, "[")) base = pos + 3;
            else if ((is(pos + 2, "+") || is(pos + 2, "-")) && T[pos + 3].kind == T_NUM && is(pos + 4, ")") && is(pos + 5, "[")) base = pos + 5;
            if (base) { const Sym* b = find(tx(pos + 1)); if (!b || b->ptr != 1 || b->dims || temp_of(tx(pos + 1)) >= 0) base = 0; }
        }
        if (!base && eat("(")) {
            int e = ternary(); if (e < 0) return -1;
            if (!eat(")")) return bad("parenthesis");
            N[e].t0 = t0; N[e].t1 = pos;   // the parentheses belong to the node's text
            return e;
        }
        if (opt.bytes && pos < lim && T[pos].kind == T_STR && T[pos].c0 == '\'' && !in_idx) {
            const int c = char_value(tx(pos)); pos++;
            if (c < 0) return bad("character constant");
            const int n = mk(Node::LIT, -1, -1, t0);
            N[n].ival = (uint64_t)c; N[n].k = K_I32; N[n].inv = true;
            return n;
        }
        if (pos < lim && T[pos].kind == T_NUM) {
            const std::string v(tx(pos)); pos++;
            int n = mk(Node::LIT, -1, -1, t0);
            const bool hex = v.size() > 1 && v[0] == '0' && (v[1] == 'x' || v[1] == 'X');
            const bool flt = v.find('.') != std::string::npos || (!hex && v.find_first_of("eE") != std::string::npos) || (hex && v.find_first_of("pP") != std::string::npos);
            if (flt) {
                const char l = v.back();
                if (l == 'f' || l == 'F') N[n].k = K_F32;
                else if (l == 'l' || l == 'L') return bad("long double constant");
                else N[n].k = K_F64;
                if (in_idx) return bad("floating-point subscript");
            } else {
                size_t e = v.size(); bool u = false; int l = 0;
                while (e > 0 && (v[e - 1] == 'u' || v[e - 1] == 'U' || v[e - 1] == 'l' || v[e - 1] == 'L')) { if (v[e - 1] == 'u' || v[e - 1] == 'U') u = true; else l++; e--; }
                char* endp = nullptr;
                const std::string digits = v.substr(0, e);
                const unsigned long long x = strtoull(digits.c_str(), &endp, 0);
                if (!endp || *endp) return bad("constant");
                const bool dec = !(digits.size() > 1 && digits[0] == '0');
                N[n].ival = x;
                if (l) N[n].k = u ? K_U64 : (x > 0x7FFFFFFFFFFFFFFFull ? K_U64 : K_I64);
                else if (u) N[n].k = x <= 0xFFFFFFFFull ? K_U32 : K_U64;
                else if (x <= 0x7FFFFFFFull) N[n].k = K_I32;
                else if (!dec && x <= 0xFFFFFFFFull) N[n].k = K_U32;
                else N[n].k = (x <= 0x7FFFFFFFFFFFFFFFull) ? K_I64 : K_U64;
            }
            N[n].inv = true;
            return n;
        }
        if (!base && !is_name(pos)) return bad("expression");
        std::string name(tx(base ? pos + 1 : pos));
        if (base) pos = base; else pos++;
        if (!line_par.empty()) {
            for (size_t x = 0; x < line_par.size(); x++) if (line_par[x].first == name && !is(pos, "(") && !is(pos, "[")) return copy_tree(line_par[x].second);
            return bad("call");
        }
        if (is(pos, "(") && opt.word && line_fn.count(name)) return inline_call(name, t0);
        if (is(pos, "(") && (name == "fma" || name == "fmaf" || name == "__builtin_fma" || name == "__builtin_fmaf")) {
            const bool lib = name[0] == 'f';
            const Sym* fs = lib ? find(name) : nullptr;
            if (!opt.fma || in_idx || (lib && (!fs || fs->local || fs->is_typedef || fs->ptr || fs->dims || user_fns.count(name)))) return bad("call");
            pos++;
            int e[3];
            for (int j = 0; j < 3; j++) { if ((j && !eat(",")) || (e[j] = ternary()) < 0) return bad("call"); }
            if (!eat(")")) return bad("call");
            const int n = mk(Node::FMA, e[0], e[1], t0); N[n].c = e[2]; N[n].k = name.back() == 'f' ? K_F32 : K_F64;
            return n;
        }
        if (is(pos, "(")) {
            // abs, labs, llabs, fabs, fabsf, sqrt, sqrtf: the C library's (declared, not defined in this
            // file, not hidden by a local name), as vector operators
            static const char* const fn[] = {"abs", "labs", "llabs", "fabs", "fabsf", "sqrt", "sqrtf"};
            static const Kind fk[] = {K_I32, K_I64, K_I64, K_F64, K_F32, K_F64, K_F32};
            int which = -1;
            for (int j = 0; j < 7; j++) if (name == fn[j]) which = j;
            const Sym* fs = which >= 0 ? find(name) : nullptr;
            if (!fs || fs->local || fs->is_typedef || fs->ptr || fs->dims || user_fns.count(name) || in_idx) return bad("call");
            if (which >= 5 && in_cond) return bad("call under a condition");   // (sqrt sets errno: only where the source evaluates it)
            pos++;
            int e = ternary(); if (e < 0) return -1;
            if (!eat(")")) return bad("call");
            int n = mk(which >= 5 ? Node::SQRT : Node::ABS, e, -1, t0); N[n].k = fk[which]; N[n].name = name;
            return n;
        }
        if (opt.members && (!nest_mode || ord) && (is(pos, ".") || is(pos, "->"))) {
            const Sym* b = name == var || temp_of(name) >= 0 ? nullptr : find(name);
            Sym y; std::string text; std::vector<std::pair<std::string, Sym>> via;
            if (!b || !path_at(*b, name, pos, y, text, via)) return bad("member access or increment");
            if (in_cond && (ord || !is(pos, "["))) return bad("member read only under a condition");       // (it is read in front of the loop)
            for (auto& v : via) { path_via.insert(v.first); if (v.second.path) paths[v.first] = v.second; }
            paths[text] = y; name = text;
        }
        if (is(pos, ".") || is(pos, "->") || is(pos, "++") || is(pos, "--")) return bad("member access or increment");
        if (name == var || (nest_mode && name == var2)) {
            if (!in_idx && (!opt.counter || is(pos, "["))) return bad("counter used as a value");
            if (!in_idx && nest_mode) {                          // (for outer_sum(): the lanes' numbers, or the same for all lanes)
                const Sym* sy = find(name);
                if (!sy || sy->k != K_I32 || sy->ptr || sy->dims) return bad("counter used as a value");
                int n = mk(Node::LOOPVAR, -1, -1, t0); N[n].k = K_I32; N[n].ref = name == var ? 0 : 1; nest_counter = true; return n;
            }
            if (!in_idx) { int n = mk(Node::LOOPVAR, -1, -1, t0); N[n].k = var_k; uses_counter = true; return n; }     // (a vector of its next values)
            if (is(pos, "[")) return bad("counter subscripted");
            int n = mk(Node::LOOPVAR, -1, -1, t0);
            if (nest_mode) N[n].ref = name == var ? 0 : 1;   // which of the nest's two counters
            return n;
        }
        const int ti = temp_of(name);
        if (ti >= 0) {
            if (in_idx || is(pos, "[")) return bad("temporary in a subscript");
            if (!temps[ti].assigned) return bad("a variable is read where it may not have been assigned in this iteration");
            int n = mk(Node::TEMP, -1, -1, t0); N[n].ref = ti; N[n].k = temps[ti].k;
            return n;
        }
        const Sym* sy = find(name);
        if (!sy || sy->is_typedef || sy->vol) return bad("unknown or volatile name");
        if (is(pos, "[")) {
            if (in_idx) return bad("indirect subscript");
            int k = 0;
            bool varies = false, strided = false, first_inner = false;
            int nuse = 0; std::vector<std::pair<uint32_t, uint32_t>> wrap;
            uint32_t ls0 = 0, ls1 = 0;
            while (is(pos, "[")) {
                pos++;
                ls0 = pos;
                in_idx = true;
                const size_t n0 = N.size();
                int e = ternary();
                in_idx = false;
                ls1 = pos;
                if (e < 0 || !eat("]")) return bad("subscript");
                k++;
                // the last subscript is counter + invariant, the others are invariant; or all are
                // invariant: one element, the same in every iteration
                // or (strided) linear in the counter in any other way: the address then moves by a
                // distance that is the same in every step and is measured at run time
                bool ok = true;
                const bool last = !is(pos, "[");
                if (nest_mode) {
                    // each subscript: invariant, or one of the two counters plus invariant terms
                    // or any linear mix of them (`b[k * w + j]`), see NRef::use
                    const int c0 = step_of(e, 0), c1 = step_of(e, 1);
                    if (c0 < 0 || c1 < 0) return bad("subscript is not linear in the counters");
                    if (ord) { const int w = idx_wraps(e, true); if (w < 0) return bad("subscript may wrap"); if (w) wrap.push_back({ls0, ls1}); if (k == 1 && c1) first_inner = true; }
                    else if ((c0 == 2 || c1 == 2) && !signed_only(e)) return bad("subscript is not counter + invariant");
                    if (c0) { nuse |= 1; if (!last || c0 == 2) nuse |= 4; }
                    if (c1) { nuse |= 2; if (!last || c1 == 2) nuse |= 8; }
                    if (c0 == 2 || c1 == 2) nuse |= 16;
                    if (c0 == 2 || (c0 && c1)) nuse |= 32;
                    if (N[e].op != Node::LOOPVAR && !signed_only(e)) nuse |= 64;
                    continue;
                }
                const int st = step_of(e);
                if (st < 0) return bad("subscript is not linear in the counter");
                if (st == 0) continue;
                if (varies || strided || !last || st != 1) {
                    if (!signed_only(e)) return bad("subscript is not counter + invariant");   // (unsigned arithmetic may wrap)
                    strided = true;
                }
                varies = true;
                (void)n0;
            }
            const bool arr = sy->ptr == 0 && sy->dims == k;
            const bool ptr = sy->ptr == 1 && sy->dims == 0 && k == 1;
            // rows through pointers, `int **m` or `int *m[N]`: for outer_sum() only
            const bool rowp = nest_mode && opt.outer && k == 2 && sy->k != K_NONE && ((sy->ptr == 2 && sy->dims == 0) || (sy->ptr == 1 && sy->dims == 1));
            // .. and for any loop along one row (`m[i][j]` over j, `s->m[i + 1][j]`): the pointers to the rows are read in front of the loop like any other invariant
            const bool row1 = opt.rows && !nest_mode && !base && !strided && sy->k != K_NONE && sy->ptr >= 1 && k >= 2 && sy->ptr + sy->dims == k;
            if ((!arr && !ptr && !rowp && !row1) || sy->k == K_NONE) return bad("array shape or element type");
            if (row1) {
                uint32_t p = t0; while (!is(p, "[")) p++;
                for (int x = 1; x < k; x++) { p = skip_group(p); if (x >= sy->dims) row_ptrs.insert(text(t0, p)); }
            }
            if (nest_mode) {
                NRef nr; nr.t0 = t0; nr.t1 = pos; nr.use = nuse;
                for (uint32_t t = t0; t < pos; t++) { nr.text += std::string(tx(t)); nr.text += ' '; }   // (spelling without regard to white space)
                nr.name = name; nr.sym = *sy; nr.row = rowp; nr.cond = in_cond; nr.first_inner = first_inner; nr.wrap.swap(wrap);
                nrefs.push_back(nr);
                int n = mk(Node::REF, -1, -1, t0); N[n].ref = (int)nrefs.size() - 1; N[n].k = sy->k;
                return n;
            }
            if (!varies) {
                // An invariant element is read once, before the loop. That is the same value in every
                // iteration only if no store of the loop hits it (a test in the guard), and reading it
                // early is only safe where the source reads it unconditionally.
                IRef ir; ir.name = name; ir.text = text(t0, pos); ir.sym = *sy;
                int have = -1;
                for (size_t x = 0; x < irefs.size(); x++) if (irefs[x].text == ir.text) have = (int)x;
                // (loop() refuses those that are not in `must` at the end of the body)
                if (have < 0) { irefs.push_back(ir); have = (int)irefs.size() - 1; }
                must.insert(must_iref + have);
                irefs[have].occ.push_back({t0, pos});
                int n = mk(Node::SCAL, -1, -1, t0); N[n].k = sy->k; N[n].inv = true; N[n].ref = have;
                return n;
            }
            Ref r; r.name = name; r.text = text(t0, pos); r.sym = *sy;
            // `name[..][e + 3]` and `name[..][e - 1]` share the pointer to `name[..][e]`: the last
            // subscript is tokens [ls0, ls1); a trailing binary `+ NUM` / `- NUM` outside parentheses
            // is a term of the whole subscript (its grammar is + - * and parentheses only)
            r.group_text = r.text;
            r.col = strided; r.t0 = t0; r.t1 = pos;
            if (!strided && ls1 >= ls0 + 3 && T[ls1 - 1].kind == T_NUM && (is(ls1 - 2, "+") || is(ls1 - 2, "-")) &&
                (T[ls1 - 3].kind != T_PUNCT || is(ls1 - 3, ")"))) {
                const std::string num(tx(ls1 - 1));
                bool digits = !num.empty() && num.size() < 9 && !(num.size() > 1 && num[0] == '0');
                for (char ch : num) if (ch < '0' || ch > '9') digits = false;
                int depth = 0;
                for (uint32_t j = ls0; j < ls1 - 2; j++) { if (is(j, "(")) depth++; else if (is(j, ")")) depth--; }
                if (digits && depth == 0) {
                    r.off = strtol(num.c_str(), nullptr, 10) * (is(ls1 - 2, "-") ? -1 : 1);
                    r.group_text = text(t0, ls1 - 2) + "]";
                }
            }
            if (strided && !loop_down && ptr && sy->k == K_U8) {          // `[2 * i]`, `[i * 2]`, `[2 * i + NUM]`
                const uint32_t m = ls1 - ls0;
                const bool tail = m == 5 && is(ls0 + 3, "+") && T[ls0 + 4].kind == T_NUM && T[ls0 + 4].len < 6 && tx(ls0 + 4).find_first_not_of("0123456789") == std::string_view::npos && (T[ls0 + 4].len == 1 || T[ls0 + 4].c0 != '0');
                if ((m == 3 || tail) && is(ls0 + 1, "*") && ((is(ls0, "2") && tx(ls0 + 2) == var) || (tx(ls0) == var && is(ls0 + 2, "2")))) {
                    r.two = true; r.col = false; r.off = tail ? strtol(std::string(tx(ls0 + 4)).c_str(), nullptr, 10) : 0;
                    r.group_text = text(t0, ls0 + 3) + "]";
                }
            }
            // (`&(p + 2)[i]` would count as the address of p being taken)
            if (base && !is(t0 + 2, ")")) { r.text = r.group_text = name + "[" + text(t0 + 2, t0 + 4) + " + (" + text(ls0, ls1) + ")]"; r.off = 0; if (r.col || r.two) return bad("array shape or element type"); }
            int ri = -1;
            for (size_t i = 0; i < refs.size(); i++) if (refs[i].text == r.text) ri = (int)i;
            if (ri < 0) { shape_of(r); refs.push_back(r); ri = (int)refs.size() - 1; }
            must.insert(ri);
            refs[ri].occ.push_back({t0, pos, in_cond});
            int n = mk(Node::REF, -1, -1, t0); N[n].ref = ri; N[n].k = sy->k; N[n].cond_ctx = in_cond;
            return n;
        }
        if (sy->ptr || sy->dims || sy->k == K_NONE) return bad("name is not an arithmetic scalar");
        if (in_idx) { if (!kint(sy->k)) return bad("floating-point subscript"); idx_names.insert(name); }
        else scal_names.insert(name);
        int n = mk(Node::SCAL, -1, -1, t0); N[n].k = sy->k; N[n].name = name; N[n].inv = true;
        return n;
    }
    // Ref::shape, Ref::shift. The counter must stand where `counter + NUM` is a sum of its own: behind
    // `[`, `(` or `+` and in front of `]`, `)`, `+` or `-`.
    void shape_of(Ref& r) const {
        int seen = 0;
        for (uint32_t t = r.t0; t < r.t1; t++) if (T[t].kind == T_ID && tx(t) == var) seen++;
        if (seen != 1) return;
        std::string o;
        for (uint32_t t = r.t0; t < r.t1; t++) {
            uint32_t next = t + 1;
            if (T[t].kind == T_ID && tx(t) == var) {
                if (!(is(t - 1, "[") || is(t - 1, "(") || is(t - 1, "+"))) return;
                if ((is(t + 1, "+") || is(t + 1, "-")) && T[t + 2].kind == T_NUM && (is(t + 3, "]") || is(t + 3, ")") || is(t + 3, "+") || is(t + 3, "-"))) {
                    const std::string num(tx(t + 2));
                    bool digits = !num.empty() && num.size() < 9 && !(num.size() > 1 && num[0] == '0');
                    for (char ch : num) if (ch < '0' || ch > '9') digits = false;
                    if (!digits) return;
                    r.shift = strtol(num.c_str(), nullptr, 10) * (is(t + 1, "-") ? -1 : 1);
                    next = t + 3;
                }
                // `(j)` and `j` are one spelling
                if (is(t - 1, "(") && is(next, ")") && o.size() >= 2) { o.erase(o.size() - 2); next++; }
            }
            o += std::string(tx(t)); o += ' ';
            t = next - 1;
        }
        r.shape = o;
    }
    // coefficient of the counter in a subscript expression (ok = false: not linear with integer invariants)
    // (which: -1 any counter; 0, 1: that counter of a nest)
    int lin(int e, bool& ok, int which = -1) const {
        const Node& n = N[e];
        switch (n.op) {
            case Node::LOOPVAR: return (which < 0 || n.ref == which) ? 1 : 0;
            case Node::SCAL: case Node::LIT: return 0;
            case Node::ADD: return lin(n.a, ok, which) + lin(n.b, ok, which);
            case Node::SUB: { const int a = lin(n.a, ok, which), b = lin(n.b, ok, which); if (b) ok = false; return a; }
            case Node::MUL: { const int a = lin(n.a, ok, which), b = lin(n.b, ok, which); if (a || b) ok = false; return 0; }
            case Node::NEG: { if (lin(n.a, ok, which)) ok = false; return 0; }
            case Node::DIV: { if (!opt.members || lin(n.a, ok, which) || lin(n.b, ok, which)) ok = false; return 0; }       // (of invariants)
            case Node::CAST: if (!ord) ok = false; return ord ? lin(n.a, ok, which) : 0;
            default: ok = false; return 0;
        }
    }
    // How a subscript moves with the counter: 0 not at all, 1 one element per step, 2 linear with another
    // coefficient (a negative one, or an invariant factor), -1 not linear.
    // (which: -1 any counter; 0, 1: that counter of a nest)
    int step_of(int e, int which = -1) const {
        const Node& n = N[e];
        switch (n.op) {
            case Node::LOOPVAR: return (which < 0 || n.ref == which) ? 1 : 0;
            case Node::SCAL: case Node::LIT: return n.ref >= 0 ? -1 : 0;
            case Node::ADD: case Node::SUB: {
                const int a = step_of(n.a, which), b = step_of(n.b, which);
                if (a < 0 || b < 0) return -1;
                if (b == 0) return a;
                return (a == 0 && n.op == Node::ADD) ? b : 2;
            }
            case Node::MUL: {
                const int a = step_of(n.a, which), b = step_of(n.b, which);
                if (a < 0 || b < 0 || (a && b)) return -1;
                return (a || b) ? 2 : 0;
            }
            case Node::NEG: { const int a = step_of(n.a, which); return a > 0 ? 2 : a; }
            case Node::DIV: return opt.members && step_of(n.a, which) == 0 && step_of(n.b, which) == 0 ? 0 : -1;
            case Node::CAST: return ord ? step_of(n.a, which) : -1;
            default: return -1;
        }
    }
    // every name and literal of a subscript signed: its arithmetic then does not wrap
    bool signed_only(int e) const {
        if (e < 0) return true;
        const Node& n = N[e];
        if (n.op == Node::LOOPVAR) return !kunsigned(var_k);
        if (n.op == Node::SCAL || n.op == Node::LIT) return !kunsigned(n.k);
        return signed_only(n.a) && signed_only(n.b);
    }
    int unary() {
        const uint32_t t0 = pos;
        if (eat("-")) { int e = unary(); if (e < 0) return -1; return mk(Node::NEG, e, -1, t0); }
        if (eat("+")) { int e = unary(); if (e < 0) return -1; N[e].t0 = t0; return e; }
        if (eat("~")) { int e = unary(); if (e < 0) return -1; return mk(Node::BNOT, e, -1, t0); }
        if (opt.counter && !in_idx && !nest_mode && is(pos, "!")) {
            pos++; const int e = unary(); if (e < 0) return -1;
            return is_mask(N[e].op) ? mk(Node::LNOT, e, -1, t0) : against_zero(Node::EQ, e);
        }
        if (is(pos, "!") || is(pos, "*") || is(pos, "&") || is(pos, "++") || is(pos, "--") || is(pos, "sizeof")) return bad("unary operator");
        return primary();
    }
    int binary(int level) {
        // levels, loosest first: || && | ^ & (== !=) (< > <= >=) (<< >>) (+ -) (* /)
        static const char* const ops[10][5] = {{"||"}, {"&&"}, {"|"}, {"^"}, {"&"}, {"==", "!="}, {"<", ">", "<=", ">="}, {"<<", ">>"}, {"+", "-"}, {"*", "/"}};
        static const Node::Op nop[10][5] = {{Node::LOR}, {Node::LAND}, {Node::OR}, {Node::XOR}, {Node::AND}, {Node::EQ, Node::NE},
                                            {Node::LT, Node::GT, Node::LE, Node::GE}, {Node::SHL, Node::SHR}, {Node::ADD, Node::SUB}, {Node::MUL, Node::DIV}};
        if (level == 10) return unary();
        const uint32_t t0 = pos;
        int l = binary(level + 1); if (l < 0) return -1;
        for (;;) {
            int which = -1;
            for (int j = 0; j < 5 && ops[level][j]; j++) if (pos < lim && is(pos, ops[level][j])) which = j;
            if (which < 0) {
                if (level == 9 && is(pos, "%")) return bad("remainder");
                return l;
            }
            pos++;
            const bool saved = in_cond;
            std::set<int> before;
            if (level <= 1) { in_cond = true; before = must; }   // the right side of && and || is evaluated conditionally
            int r = binary(level + 1);
            in_cond = saved;
            if (level <= 1) must.swap(before);
            if (r < 0) return -1;
            l = mk(nop[level][which], l, r, t0);
        }
    }
    int ternary() {
        const uint32_t t0 = pos;
        int c = binary(0); if (c < 0) return -1;
        if (!eat("?")) return c;
        if (in_idx) return bad("conditional subscript");
        const bool saved = in_cond; in_cond = true;
        const std::set<int> before = must;
        int a = ternary(); if (a < 0) return -1;
        if (!eat(":")) return bad("conditional");
        const std::set<int> first = must;
        must = before;
        int b = ternary(); if (b < 0) return -1;
        must = both(first, must);
        in_cond = saved;
        int n = mk(Node::COND, a, b, t0); N[n].c = c;
        return n;
    }

    // ---------- typing (C's conversions made explicit) ----------
    static bool is_cmp(Node::Op o) { return o >= Node::LT && o <= Node::NE; }
    static bool is_mask(Node::Op o) { return is_cmp(o) || o == Node::LAND || o == Node::LOR || o == Node::LNOT || o == Node::MASK; }
    int conv(int n, Kind to) {
        if (n < 0 || fail) return -1;
        if (N[n].k == to) return n;
        Node c; c.op = Node::CONV; c.a = n; c.k = to; c.t0 = N[n].t0; c.t1 = N[n].t1; c.inv = N[n].inv;
        const Kind from = N[n].k;
        if (!c.inv) {
            const bool same_int = kint(from) && kint(to) && ksize(from) == ksize(to);
            bool ok = same_int;
            if (kint(from) && kint(to) && ksize(from) < ksize(to)) ok = N[n].op == Node::REF || ksize(from) == 4;   // narrow elements widen at the load
            if ((from == K_I32) && kfloat(to)) ok = true;
            if (from == K_F32 && to == K_F64) ok = true;
            if (from == K_F64 && to == K_F32) ok = true;
            if (!ok) { bad("conversion not available as a vector instruction"); return -1; }
            if (same_int) return n;   // same lanes, same bits; the node keeps its own signedness
        }
        N.push_back(c); return (int)N.size() - 1;
    }
    // Types node n as a value; returns the node to use (n itself or a conversion above it).
    int ty(int n) {
        if (n < 0 || fail) return -1;
        Node::Op op = N[n].op;
        switch (op) {
            case Node::LIT: case Node::SCAL: N[n].inv = true; return n;
            case Node::TEMP: return n;
            case Node::REF: refs[N[n].ref].loaded = true; return n;
            case Node::LOOPVAR: if (N[n].k == K_NONE) { bad("counter used as a value"); return -1; } return n;
            case Node::CAST: {
                int a = ty(N[n].a); if (a < 0) return -1;
                const Kind to = N[n].k;
                if ((a = number(a, to)) < 0) return -1;
                // (a value that the type holds: nothing changes)
                if (opt.word && ksize(to) < 4 && kint(to) && !N[a].inv && (ksize(N[a].k) < 4 || N[a].k == K_I32) &&
                    range(a).in(kunsigned(to) ? 0 : -(1L << (8 * ksize(to) - 1)), (1L << (8 * ksize(to) - !kunsigned(to))) - 1)) return a;
                if (ksize(to) < 4) { bad("cast to a type narrower than int"); return -1; }
                a = conv(a, to); if (a < 0) return -1;
                N[n].a = a; N[n].inv = N[a].inv;
                return n;
            }
            case Node::NEG: case Node::BNOT: {
                int a = ty(N[n].a); if (a < 0) return -1;
                if ((a = number(a)) < 0) return -1;
                const Kind k = kpromote(N[a].k);
                if (op == Node::BNOT && !kint(k)) { bad("~ on a floating-point value"); return -1; }
                a = conv(a, k); if (a < 0) return -1;
                N[n].a = a; N[n].k = k; N[n].inv = N[a].inv;
                return n;
            }
            case Node::ADD: case Node::SUB: case Node::MUL: case Node::DIV: case Node::AND: case Node::OR: case Node::XOR:
            case Node::LT: case Node::GT: case Node::LE: case Node::GE: case Node::EQ: case Node::NE: {
                int a = ty(N[n].a), b = ty(N[n].b); if (a < 0 || b < 0) return -1;
                if ((a = number(a, N[b].k)) < 0 || (b = number(b, N[a].k)) < 0) return -1;
                const Kind k = kcommon(N[a].k, N[b].k);
                if (k == K_NONE) { bad("type"); return -1; }
                if ((op == Node::AND || op == Node::OR || op == Node::XOR) && !kint(k)) { bad("bit operation on floating point"); return -1; }
                if (op == Node::DIV && !kfloat(k)) { bad("integer division"); return -1; }
                const Kind ka = N[a].k, kb = N[b].k;
                a = conv(a, k); b = conv(b, k); if (a < 0 || b < 0) return -1;
                N[n].a = a; N[n].b = b; N[n].k = k; N[n].inv = !is_cmp(op) && N[a].inv && N[b].inv;
                if (op == Node::MUL && ksize(k) == 8 && kint(k) && !N[n].inv) {
                    // 64-bit lanes: only the product of two values extended from 32 bits exists (vpmuldq / vpmuludq)
                    auto from32 = [&](int x, Kind orig) { return N[x].op == Node::CONV ? N[N[x].a].k : (N[x].op == Node::CAST ? N[N[x].a].k : orig); };
                    auto src32 = [&](int x) -> Kind {
                        if (N[x].op == Node::CONV && ksize(N[N[x].a].k) == 4 && kint(N[N[x].a].k)) return N[N[x].a].k;
                        if (N[x].op == Node::CAST && N[N[x].a].op == Node::CONV && ksize(N[N[N[x].a].a].k) == 4 && kint(N[N[N[x].a].a].k)) return N[N[N[x].a].a].k;
                        return K_NONE;
                    };
                    (void)from32; (void)ka; (void)kb;
                    const Kind sa = src32(a), sb = src32(b);
                    if (sa == K_NONE || sb == K_NONE || sa != sb) { bad("64-bit multiply"); return -1; }
                    N[n].wide_mul = true;
                }
                if (is_cmp(op) && k == K_U64 && !(opt.bytes && (op == Node::EQ || op == Node::NE))) { bad("unsigned 64-bit comparison"); return -1; }
                return n;
            }
            case Node::FMA: {
                int e[3] = {N[n].a, N[n].b, N[n].c};
                for (int& x : e) {
                    if ((x = ty(x)) < 0) return -1;
                    if ((x = number(x, N[n].k)) < 0) return -1;
                    if ((x = conv(x, N[n].k)) < 0) return -1;
                }
                N[n].a = e[0]; N[n].b = e[1]; N[n].c = e[2]; N[n].inv = false;
                return n;
            }
            case Node::ABS: case Node::SQRT: {
                // the argument is converted to the parameter's type
                int a = ty(N[n].a); if (a < 0) return -1;
                if ((a = number(a)) < 0) return -1;
                const Kind k = N[n].k;
                if (kint(k) && (!kint(N[a].k) || ksize(N[a].k) > ksize(k))) { bad("argument of abs is not an integer of its parameter's width or less"); return -1; }
                if (kint(k) && ksize(k) == 4) a = conv(a, kpromote(N[a].k)); else a = conv(a, k);
                if (a < 0) return -1;
                N[n].a = a; N[n].inv = false;   // (never hoisted: as a scalar it is a call, and calls do not preserve YMM registers)
                return n;
            }
            case Node::SHL: case Node::SHR: {
                int a = ty(N[n].a), b = ty(N[n].b); if (a < 0 || b < 0) return -1;
                if ((a = number(a)) < 0 || (b = number(b)) < 0) return -1;
                const Kind k = kpromote(N[a].k);
                if (!kint(k) || !kint(N[b].k)) { bad("shift of a floating-point value"); return -1; }
                if (!N[b].inv) { bad("shift count varies"); return -1; }
                if (op == Node::SHR && k == K_I64) { bad("arithmetic 64-bit shift"); return -1; }
                a = conv(a, k); if (a < 0) return -1;
                N[n].a = a; N[n].b = b; N[n].k = k; N[n].inv = N[a].inv;
                return n;
            }
            case Node::LAND: case Node::LOR: {
                int a = tymask(N[n].a), b = tymask(N[n].b); if (a < 0 || b < 0) return -1;
                if (ksize(N[a].k) != ksize(N[b].k)) { bad("conditions on values of different width"); return -1; }
                N[n].a = a; N[n].b = b; N[n].k = N[a].k;
                return n;
            }
            case Node::MASK: N[n].k = temps[N[n].ref].k; return n;   // (its TEMPSET was typed before)
            case Node::LNOT: {
                int a = tymask(N[n].a); if (a < 0) return -1;
                N[n].a = a; N[n].k = N[a].k;
                return n;
            }
            case Node::COND: {
                const Kind to = N[n].to; const int mode = N[n].assign;
                if (mode == 1 && ksize(to) < 4) for (int* x : {&N[n].a, &N[n].b})   // `(uint8_t)(...)` is the store's own truncation
                    if (N[*x].op == Node::CAST && ksize(N[*x].k) == ksize(to)) { const int in = N[*x].a; N[*x].k = K_NONE; *x = in; }
                int c = tymask(N[n].c), a = ty(N[n].a), b = ty(N[n].b); if (a < 0 || b < 0 || c < 0) return -1;
                if ((a = number(a, N[b].k)) < 0 || (b = number(b, N[a].k)) < 0) return -1;
                Kind k = kcommon(N[a].k, N[b].k);
                if (mode == 1) k = ksize(to) < 4 ? K_I32 : to;
                else if (mode == 2) k = kcommon(kcommon(to, N[a].k), N[b].k);
                a = conv(a, k); b = conv(b, k); if (a < 0 || b < 0) return -1;
                if (N[n].negated) {
                    int& x = N[n].negated == 1 ? a : b;
                    Node m; m.op = Node::NEG; m.a = x; m.k = k;
                    N.push_back(m); x = (int)N.size() - 1;
                }
                if (ksize(N[c].k) != ksize(k)) { bad("condition and selected values of different width"); return -1; }
                N[n].a = a; N[n].b = b; N[n].c = c; N[n].k = k;
                if (const int x = opt.word ? clip_of(n) : -1; x >= 0) { Node m; m.op = Node::CLIP; m.a = x; m.k = K_I32; m.t0 = N[n].t0; m.t1 = N[n].t1; N.push_back(m); return (int)N.size() - 1; }
                return n;
            }
            default: bad("expression"); return -1;
        }
    }
    // The result of a comparison as a number: the lanes hold a mask, -1 where C says 1. `to`: what it meets or becomes. In lanes of 64 bits it can only be a number
    // of 64 bits (or a double), in lanes of 32 an int (or a float).
    int number(int a, Kind to = K_NONE) {
        if (a < 0 || !is_mask(N[a].op)) return a;
        const int w = ksize(N[a].k);
        const Kind k = kfloat(to) && ksize(to) == w ? to : w == 4 ? K_I32 : w == 8 && kint(to) && ksize(to) == 8 ? K_I64 : K_NONE;
        if (!opt.bytes || k == K_NONE) { bad("comparison result used as a number"); return -1; }
        Node one; one.op = Node::LIT; one.k = k; one.ival = 1; one.inv = true;
        Node m; m.k = k; m.t0 = N[a].t0; m.t1 = N[a].t1;
        if (kfloat(k)) { Node zero = one; zero.ival = 0; m.op = Node::COND; m.c = a; m.a = node(one); m.b = node(zero); }
        else { m.op = Node::AND; m.a = a; m.b = node(one); }
        return node(m);
    }
    // `r += (T)(a[i] == t)`, `r -= -(x > y)`: a count, whatever the width of the sum
    void counts(Stmt& st) {
        if (st.k != Stmt::REDUCE || st.cond >= 0 || (st.op != '+' && st.op != '-') || !kint(acc_kind(st.acc))) return;
        int v = st.val; char op = st.op;
        while (v >= 0 && ((N[v].op == Node::CAST && kint(N[v].k)) || N[v].op == Node::NEG)) { if (N[v].op == Node::NEG) { op = op == '+' ? '-' : '+'; } v = N[v].a; }
        if (v < 0 || !is_mask(N[v].op)) return;
        // (a sign and then a cast to something narrower than the sum, or unsigned, is another number)
        if (op != st.op || N[st.val].op == Node::NEG) for (int x = st.val; x != v; x = N[x].a) if (N[x].op == Node::CAST && (kunsigned(N[x].k) || ksize(N[x].k) < 4)) return;
        st.cond = v; st.val = lit_one(); st.op = op;
    }
    int against_zero(Node::Op op, int n) {
        Node z; z.op = Node::LIT; z.k = K_I32; z.inv = true; N.push_back(z);
        Node m; m.op = op; m.a = n; m.b = (int)N.size() - 1; m.t0 = N[n].t0; m.t1 = N[n].t1;
        N.push_back(m);
        return (int)N.size() - 1;
    }
    int tymask(int n) {
        if (n < 0 || fail) return -1;
        if (!is_mask(N[n].op)) {                            // `if (x & 1)`: is it different from zero?
            if (!opt.counter) { bad("condition is not a comparison"); return -1; }
            n = against_zero(Node::NE, n);
        }
        return ty(n);
    }

    // ---------- code generation ----------
    std::string pre, body, post;
    uint32_t free_regs = 0;         // bit r: YMM r is free
    uint32_t temp_regs = 0;         // bit r: the loop body has used YMM r as a temporary
    int vf = 0;
    std::map<std::string, int> inv_reg;      // broadcast invariants: key -> register
    std::map<int, int> load_reg;             // per statement: ref -> register (when it is read more than once)
    std::map<std::pair<int, int>, int> wide_reg;   // the same for (ref, size of the lanes it is widened to)
    std::map<int, int> ref_uses;
    int ones_reg = -1;
    int neg_reg = -1;               // sqrt: lanes that were negative, ORed over the loop
    std::string neg_fn;
    bool wide = true;               // the widest lanes fill 32 bytes (else 16: a short constant trip count)
    bool no_j = false;              // straight-line code for a constant trip count: no index variable
    long const_trip = -1;           // the trip count when start and bound are literals
    std::unordered_set<std::string_view> user_fns;   // abs, sqrt, ... defined in this file: not the library's

    int alloc(bool pinned) {
        // Values that live across statements (invariants, accumulators, the folded result) must sit in
        // YMM8..15: the scalar code between the builtins (the expression of a broadcast, the load of
        // an accumulator) uses XMM0..7, and nothing else in the function touches XMM8 and up (the
        // optimizer checks that before it puts a floating-point local there). Temporaries of one
        // statement of the loop body, where only addresses are computed in between, take YMM0..7 first.
        // A register that was a temporary once is no use for a value set in front of the loop: the body
        // would overwrite it on every pass, also where the temporary comes earlier in the text.
        if (pinned) {
            for (int r = 8; r < 16; r++) if (free_regs & ~temp_regs & (1u << r)) { free_regs &= ~(1u << r); return r; }
        } else {
            for (int r = 0; r < 16; r++) if (free_regs & (1u << r)) { free_regs &= ~(1u << r); temp_regs |= 1u << r; return r; }
        }
        bad("out of vector registers"); return 8;
    }
    void release(int r, bool owned) { if (owned && r >= 0) free_regs |= 1u << r; }
    static void ins(std::string& o, int insn, int l, int d, int s1, int s2, int imm, const std::string& expr = std::string()) {
        o += "__builtin_gpucc_vec(" + std::to_string(insn) + "," + std::to_string(l) + "," + std::to_string(d) + "," + std::to_string(s1) + "," +
             std::to_string(s2) + "," + std::to_string(imm);
        if (!expr.empty()) o += "," + expr;
        o += "); ";
    }
    int L(Kind k) const { return ksize(k) * vf == 32 ? 1 : 0; }
    int bytes(Kind k) const { return ksize(k) * vf; }
    int cur_copy = 0;   // which unrolled copy is being generated
    std::string jname, pname, bound_text;
    std::vector<std::string> groups;   // one pointer each: the element `name[...]` it points at on entry
    // address of the vector a reference touches in this pass
    // What is left behind the last whole vector, in one more vector that overlaps the one before (`lap`): it ends with the last element. Only when doing
    // some elements twice changes nothing: every statement stores, no stored element is read, and the loop does not work in place (`d == s`,
    // which the overlap tests let pass: LAP_TEST in the text stands for that question until they are known).
    bool lap = false;
    std::set<std::pair<size_t, size_t>> ahead_of;      // stored and read element of one pointer, the read one in front: nothing to ask at run time
    std::string part_pre, part_core;    // generate(): the last loop it made, in two parts (see rows_once)
    long lap_off = -1;                  // a constant trip count: where that vector starts
    static constexpr const char* LAP_TEST = "@LAP@";
    std::string addr(int ref) const {
        const long off = refs[ref].off + (lap_off >= 0 ? lap_off : byte_base + (long)cur_copy * vf);
        std::string a = "(" + pname + std::to_string(refs[ref].group) + (no_j ? std::string() : " + " + jname);
        if (off > 0) a += " + " + std::to_string(off); else if (off < 0) a += " - " + std::to_string(-off);
        return a + ")";
    }
    // Both bytes of a pair, 2 * i + c and 2 * i + c + 1, are read in every step: then one load of 2 * vf bytes reads nothing the loop does not read, and the
    // elements are the halves of its 16-bit lanes. Returns the smaller constant of the pair, -1: the other byte is not read.
    long pair_of(int ref) const {
        const Ref& r = refs[ref];
        for (long o : {r.off + 1, r.off - 1}) for (auto& x : refs) if (x.two && x.group == r.group && x.off == o) return std::min(o, r.off);
        return -1;
    }
    std::string addr_two(int ref) const {
        return "(" + pname + std::to_string(refs[ref].group) + (no_j ? std::string() : " + " + jname + " * 2") + " + " + std::to_string(pair_of(ref) + 2L * (lap_off >= 0 ? lap_off : (long)cur_copy * vf)) + ")";
    }
    struct R { int r; bool owned; };
    // An invariant value in every lane: in a register that lives for the whole loop (YMM8..15), or,
    // when those are all taken, in a 32-byte slot on the stack that is loaded where it is used.
    // element: `expr` is an array element of exactly kind k. It is broadcast from memory: loaded as a scalar first (movss), it
    // would keep the upper half of XMM0's last YMM value, so a loop around this one waits for a result of its last pass.
    R invariant(const std::string& expr, Kind k, bool element = false) {
        const std::string key = std::string(kname(k)) + ":" + std::to_string(L(k)) + ":" + expr;
        auto it = inv_reg.find(key);
        if (it != inv_reg.end()) return {it->second, false};
        if (halve && !L(k)) { auto w = inv_reg.find(std::string(kname(k)) + ":1:" + expr); if (w != inv_reg.end()) return {w->second, false}; }
        auto sp = inv_slot.find(key);
        if (sp == inv_slot.end()) {
            for (int r = 8; r < 16; r++) if (free_regs & ~temp_regs & (1u << r)) {
                free_regs &= ~(1u << r);
                if (element) ins(pre, k == K_F32 ? VI_VBROADCASTSS : L(k) ? VI_VBROADCASTSD : VI_VMOVDDUP, L(k), r, 0, 0, 0, "(&" + expr + ")");
                else ins(pre, VI_BCAST, L(k), r, 0, 0, kvk(k), "(" + expr + ")");
                inv_reg[key] = r;
                return {r, false};
            }
            const std::string slot = "__gvS" + std::to_string(loop_id) + "_" + std::to_string(inv_slot.size());
            spill_decls += "char " + slot + "[32]; ";
            // (the broadcast goes through XMM0; YMM7 is free here: nothing of the loop is live yet)
            ins(pre, VI_BCAST, L(k), 7, 0, 0, kvk(k), "(" + expr + ")");
            ins(pre, store_insn(k, bytes(k)), L(k), 0, 7, 0, 0, "(&" + slot + ")");
            sp = inv_slot.emplace(key, slot).first;
        }
        const int r = alloc(false);
        ins(body, load_insn(k, bytes(k)), L(k), r, 0, 0, 0, "(&" + sp->second + ")");
        return {r, true};
    }
    std::map<std::string, std::string> inv_slot;
    std::string spill_decls;
    int load_insn(Kind k, int nbytes) const {
        if (nbytes == 8) return VI_VMOVQ_LD;
        if (nbytes == 4) return VI_VMOVD_LD;
        return k == K_F32 ? VI_VMOVUPS_LD : k == K_F64 ? VI_VMOVUPD_LD : VI_VMOVDQU_LD;
    }
    int store_insn(Kind k, int nbytes) const {
        if (nbytes == 8) return VI_VMOVQ_ST;
        if (nbytes == 4) return VI_VMOVD_ST;
        return k == K_F32 ? VI_VMOVUPS_ST : k == K_F64 ? VI_VMOVUPD_ST : VI_VMOVDQU_ST;
    }
    // Is n an array element that can be the memory operand of an instruction on lanes of kind k?
    bool foldable(int n, Kind k) const {
        if (N[n].op != Node::REF || bytes(k) < 16 || refs[N[n].ref].col || refs[N[n].ref].two || held.count(N[n].ref)) return false;
        if (N[n].k != k && !(kint(N[n].k) && kint(k) && ksize(N[n].k) == ksize(k))) return false;
        auto it = ref_uses.find(N[n].ref);
        return it == ref_uses.end() || it->second <= 1;
    }
    // source text of an invariant node (a literal made up by the rewriter has none)
    std::string ntext(int n) const { return N[n].t1 > N[n].t0 ? text(N[n].t0, N[n].t1) : std::to_string(N[n].ival); }
    static int bin_insn(Node::Op op, Kind k) {
        switch (k) {
            case K_F32: return op == Node::ADD ? VI_VADDPS : op == Node::SUB ? VI_VSUBPS : op == Node::MUL ? VI_VMULPS : op == Node::DIV ? VI_VDIVPS : -1;
            case K_F64: return op == Node::ADD ? VI_VADDPD : op == Node::SUB ? VI_VSUBPD : op == Node::MUL ? VI_VMULPD : op == Node::DIV ? VI_VDIVPD : -1;
            case K_I32: case K_U32:
                return op == Node::ADD ? VI_VPADDD : op == Node::SUB ? VI_VPSUBD : op == Node::MUL ? VI_VPMULLD :
                       op == Node::AND ? VI_VPAND : op == Node::OR ? VI_VPOR : op == Node::XOR ? VI_VPXOR : -1;
            case K_I64: case K_U64:
                return op == Node::ADD ? VI_VPADDQ : op == Node::SUB ? VI_VPSUBQ :
                       op == Node::AND ? VI_VPAND : op == Node::OR ? VI_VPOR : op == Node::XOR ? VI_VPXOR : -1;
            case K_I8: case K_U8:
                return op == Node::ADD ? VI_VPADDB : op == Node::SUB ? VI_VPSUBB :
                       op == Node::AND ? VI_VPAND : op == Node::OR ? VI_VPOR : op == Node::XOR ? VI_VPXOR : -1;
            case K_I16: case K_U16:
                return op == Node::ADD ? VI_VPADDW : op == Node::SUB ? VI_VPSUBW : op == Node::MUL ? VI_VPMULLW :
                       op == Node::AND ? VI_VPAND : op == Node::OR ? VI_VPOR : op == Node::XOR ? VI_VPXOR : -1;
            default: return -1;
        }
    }
    // the instruction that joins a value to an accumulator: '+', '|', '&', '^', 'M' (maximum), 'm' (minimum)
    static int red_insn(char op, Kind k) {
        if (op == 'M' || op == 'm') {
            const bool mx = op == 'M';
            switch (k) {
                case K_F32: return mx ? VI_VMAXPS : VI_VMINPS;
                case K_F64: return mx ? VI_VMAXPD : VI_VMINPD;
                case K_I32: return mx ? VI_VPMAXSD : VI_VPMINSD;
                case K_U32: return mx ? VI_VPMAXUD : VI_VPMINUD;
                default: return -1;
            }
        }
        return bin_insn((op == '+' || op == '-') ? Node::ADD : op == '|' ? Node::OR : op == '&' ? Node::AND : Node::XOR, k);
    }
    int all_ones(Kind k) {
        if (ones_reg < 0) { ones_reg = alloc(true); ins(pre, VI_VPCMPEQD, wide ? 1 : 0, ones_reg, ones_reg, ones_reg, 0); }
        (void)k; return ones_reg;
    }
    // The next vf elements of a reference that is not consecutive, lane by lane. Q points at the first of
    // them and moves on after each vector (see generate).
    void load_col(int ref, Kind k, int r) {
        const std::string g = pname + std::to_string(refs[ref].group), q = g + "Q", d = g + "D", d3 = g + "D3";
        const std::string ty_ = ksize(k) == 8 ? "(double*)" : "(float*)";
        auto half = [&](int x, const std::string& b, int n) {
            const std::string ad[4] = {"(" + ty_ + b + ")", "(" + ty_ + "(" + b + " + " + d + "))", "(" + ty_ + "(" + b + " + " + d + " * 2))", "(" + ty_ + "(" + b + " + " + d3 + "))"};
            ins(body, ksize(k) == 8 ? VI_VMOVQ_LD : VI_VMOVD_LD, 0, x, 0, 0, 0, ad[0]);
            for (int m = 1; m < n; m++) {
                if (ksize(k) == 8) ins(body, VI_VMOVHPD_LD, 0, x, x, 0, 0, ad[m]);
                else ins(body, VI_VINSERTPS, 0, x, x, 0, m << 4, ad[m]);
            }
        };
        if (bytes(k) <= 16) { half(r, q, vf); return; }
        const int t = alloc(false);
        if (ksize(k) == 8) {
            half(r, q, 2);
            ins(body, VI_VMOVQ_LD, 0, t, 0, 0, 0, "((double*)(" + q + " + " + d + " * 2))");
            ins(body, VI_VMOVHPD_LD, 0, t, t, 0, 0, "((double*)(" + q + " + " + d3 + "))");
        } else {
            half(r, q, 4);
            half(t, "(" + q + " + " + d + "4)", 4);
        }
        ins(body, VI_VINSERTF128, 1, r, r, t, 1);
        release(t, true);
    }
    // `Q += vf steps` for every such reference, behind the code of one vector
    // The counter as a value: register counter_reg holds its next values, one per lane, and moves on by a whole vector behind each one.
    bool uses_counter = false;
    int counter_reg = -1, counter_by = -1;
    bool start_counter() {
        counter_reg = counter_by = -1;
        if (!uses_counter) return true;
        counter_reg = alloc(true); counter_by = alloc(true); const int t = alloc(true);
        if (fail) return false;
        const bool q = ksize(var_k) == 8;
        ins(pre, VI_BCAST, 0, t, 0, 0, VK_I64, "(0x0706050403020100L)");
        ins(pre, q ? VI_VPMOVZXBQ : VI_VPMOVZXBD, L(var_k), t, 0, t, 0);
        ins(pre, VI_BCAST, L(var_k), counter_reg, 0, 0, kvk(var_k), "(" + var + ")");
        ins(pre, q ? VI_VPADDQ : VI_VPADDD, L(var_k), counter_reg, counter_reg, t, 0);
        ins(pre, VI_BCAST, L(var_k), counter_by, 0, 0, kvk(var_k), "(" + std::to_string(vf) + ")");
        release(t, true);
        return true;
    }
    void step_counter() { if (counter_reg >= 0) ins(body, ksize(var_k) == 8 ? VI_VPADDQ : VI_VPADDD, L(var_k), counter_reg, counter_reg, counter_by, 0); }
    void step_cols() {
        for (auto& r : refs) if (r.col) { const std::string g = pname + std::to_string(r.group); body += g + "Q += " + g + "DV; "; }
    }
    // `(x + y + 1) >> 1` over unsigned bytes, x and y elements or such averages themselves: its AVG node (made if `make`), -1: something else.
    // The arithmetic is that of int and cannot overflow, and the result fits a byte: vpavgb is exactly this.
    int avg_tree(int n, bool make, bool top = true) {
        while (n >= 0 && N[n].op == Node::CONV && kint(N[n].k) && ksize(N[n].k) >= 4) n = N[n].a;
        if (n < 0) return -1;
        if (!top && N[n].op == Node::REF) return N[n].k == K_U8 && !refs[N[n].ref].col && !refs[N[n].ref].two ? n : -1;
        auto lit1 = [&](int x) { while (x >= 0 && N[x].op == Node::CONV) x = N[x].a; return x >= 0 && N[x].op == Node::LIT && N[x].ival == 1; };
        if (N[n].op != Node::SHR || !kint(N[n].k) || ksize(N[n].k) < 4 || !lit1(N[n].b)) return -1;
        std::vector<int> terms, todo{N[n].a}; int ones = 0;
        while (!todo.empty()) {
            int x = todo.back(); todo.pop_back();
            while (x >= 0 && N[x].op == Node::CONV && kint(N[x].k) && ksize(N[x].k) >= 4) x = N[x].a;
            if (x < 0) return -1;
            if (N[x].op == Node::ADD) { todo.push_back(N[x].b); todo.push_back(N[x].a); }
            else if (lit1(x)) ones++;
            else terms.push_back(x);
            if (terms.size() > 2) return -1;
        }
        if (ones != 1 || terms.size() != 2) return -1;
        const int a = avg_tree(terms[0], make, false), b = avg_tree(terms[1], make, false);
        if (a < 0 || b < 0) return -1;
        if (!make) return n;
        Node m = N[n]; m.op = Node::AVG; m.a = a; m.b = b; m.c = -1; m.k = K_U8; m.inv = false;
        N.push_back(m);
        return (int)N.size() - 1;
    }
    bool avg_mode = false;    // every statement of the loop stores such an average
    // A value of which only the low 8 or 16 bits are stored, computed in lanes of that size (kind k): the low bits of a sum, a difference, a product
    // and of `& | ^` depend on the low bits of the operands alone. Returns the tree in lanes of k (made if `make`), -1: not of that kind.
    bool slim_mode = false;   // every statement of the loop stores such a value
    bool two_mode = false;    // it reads every second byte (interleaved pictures: rows of 8 are common)
    bool quarter = false;     // (and behind that one comes a vector of 4)
    bool halve = false;       // generate(): the loop behind the main one takes vectors of half the size
    int slim_tree(int n, Kind k, bool make, int& nops) {
        if (n < 0 || !kint(N[n].k)) return -1;
        const int sz = ksize(k);
        if (N[n].inv) {
            if (!make) return n;
            Node c; c.op = Node::CONV; c.a = n; c.k = k; c.inv = true; N.push_back(c); return (int)N.size() - 1;
        }
        const Node nd = N[n];
        switch (nd.op) {
            case Node::REF: {
                if (refs[nd.ref].col || refs[nd.ref].two || ksize(nd.k) > sz) return -1;
                if (ksize(nd.k) == sz || !make) return n;
                Node c; c.op = Node::CONV; c.a = n; c.k = k; N.push_back(c); return (int)N.size() - 1;
            }
            case Node::CONV: return ksize(nd.k) >= sz ? slim_tree(nd.a, k, make, nops) : -1;
            case Node::MUL: if (sz < 2) return -1;      // (there is no multiplication of bytes)
            case Node::ADD: case Node::SUB: case Node::AND: case Node::OR: case Node::XOR: {
                if (ksize(nd.k) < 4) return -1;
                nops++;
                const int a = slim_tree(nd.a, k, make, nops), b = slim_tree(nd.b, k, make, nops);
                if (a < 0 || b < 0) return -1;
                if (!make) return n;
                Node m = nd; m.a = a; m.b = b; m.k = k; m.wide_mul = false; N.push_back(m); return (int)N.size() - 1;
            }
            default: return -1;
        }
    }
    // The same expression over the same elements (nothing is stored while an expression is evaluated).
    bool same_value(int a, int b) const {
        if (a == b) return true;
        if (a < 0 || b < 0) return false;
        const Node &x = N[a], &y = N[b];
        if (x.op != y.op || x.k != y.k || x.inv != y.inv || x.ref != y.ref || x.ival != y.ival || x.name != y.name || x.assign != y.assign || x.negated != y.negated) return false;
        if (x.inv) return ntext(a) == ntext(b);
        switch (x.op) {
            case Node::REF: case Node::TEMP: return true;
            case Node::ADD: case Node::SUB: case Node::MUL: case Node::DIV: case Node::NEG: case Node::CONV: case Node::ABS: case Node::FMA: return same_value(x.a, y.a) && same_value(x.b, y.b) && same_value(x.c, y.c);
            default: return false;
        }
    }
    // The multiplication under node n and its signs (-1: none, or one that is computed once in front of the loop).
    int product(int n, bool& neg) const {
        while (N[n].op == Node::NEG && !N[n].inv) { n = N[n].a; neg = !neg; }
        return N[n].op == Node::MUL && !N[n].inv ? n : -1;
    }
    // a * b + c with one rounding; neg: the product is subtracted, sub: c is.
    R fused(int a, int b, int c, bool neg, bool sub, Kind k) {
        auto sign = [&](int& n, bool& s) { while (N[n].op == Node::NEG && !N[n].inv) { n = N[n].a; s = !s; } };
        sign(a, neg); sign(b, neg); sign(c, sub);
        if (foldable(a, k) && !foldable(b, k)) std::swap(a, b);
        auto insn = [&](int order) { return (int)vec_fma((uint32_t)order, neg, sub, false, k == K_F64); };
        const bool bm = foldable(b, k), cm = !bm && foldable(c, k);
        R z{0, false}, y{0, false};
        if (!cm) z = gen(c);
        R x = gen(a);
        if (!bm) { if (N[a].op != Node::REF && !N[a].inv && same_value(a, b)) y = R{x.r, false}; else y = gen(b); }
        if (fail) return {0, false};
        if (!x.owned && y.owned) std::swap(x, y);
        auto own = [&](const R& v) { if (v.owned) return v.r; const int r = alloc(false); ins(body, VI_VMOVAPS, L(k), r, 0, v.r, 0); return r; };
        int r;
        if (cm) { r = own(x); ins(body, insn(1), L(k), r, y.r, 0, 0, addr(N[c].ref)); release(y.r, y.owned); }
        else if (bm) {
            if (!z.owned && x.owned) { r = x.r; ins(body, insn(0), L(k), r, z.r, 0, 0, addr(N[b].ref)); }
            else { r = own(z); ins(body, insn(2), L(k), r, x.r, 0, 0, addr(N[b].ref)); release(x.r, x.owned); }
        }
        else if (!z.owned && x.owned) { r = x.r; ins(body, insn(1), L(k), r, y.r, z.r, 0); release(y.r, y.owned); }
        else { r = own(z); ins(body, insn(2), L(k), r, x.r, y.r, 0); release(x.r, x.owned); release(y.r, y.owned); }
        return {r, true};
    }
    R gen(int n) {
        if (fail) return {0, false};
        const Node& nd = N[n];
        const Kind k = nd.k;
        if (nd.inv && nd.op != Node::CONV)
            return invariant(ntext(n), k, opt.tight && nd.op == Node::SCAL && nd.ref >= 0 && !irefs[nd.ref].stored && kfloat(k) && nd.k == k && irefs[nd.ref].sym.k == k && ntext(n) == irefs[nd.ref].text);
        switch (nd.op) {
            case Node::LOOPVAR: return {counter_reg, false};
            case Node::AVG: {
                const int nb = nd.b;
                R a = gen(nd.a), b = gen(nb);
                if (fail) return {0, false};
                const int r = a.owned ? a.r : b.owned ? b.r : alloc(false);
                ins(body, VI_VPAVGB, L(K_U8), r, a.r, b.r, 0);
                if (a.owned && b.owned) release(b.r, true);
                return {r, true};
            }
            case Node::TEMP: case Node::MASK:
                if (temps[nd.ref].reg < 0) { bad("a variable is read where it may not have been assigned in this iteration"); return {0, false}; }
                return {temps[nd.ref].reg, false};
            case Node::LNOT: {
                R a = gen(nd.a);
                const int r = a.owned ? a.r : alloc(false);
                ins(body, VI_VPXOR, L(k), r, a.r, all_ones(k), 0);
                return {r, true};
            }
            case Node::REF: {
                if (auto h = held.find(nd.ref); h != held.end()) return {h->second[cur_copy], false};
                auto it = load_reg.find(nd.ref);
                if (it != load_reg.end()) return {it->second, false};
                if (refs[nd.ref].two) { bad("every second byte, not widened to 32 bits"); return {0, false}; }
                const bool multi = ref_uses[nd.ref] > 1;
                const int r = alloc(false);
                if (refs[nd.ref].col) load_col(nd.ref, k, r);
                else ins(body, load_insn(k, bytes(k)), L(k), r, 0, 0, 0, addr(nd.ref));
                if (multi) { load_reg[nd.ref] = r; return {r, false}; }   // released at the end of the statement
                return {r, true};
            }
            case Node::CONV: {
                const Node& ch = N[nd.a];
                const Kind from = ch.k;
                if (nd.inv) return invariant(ntext(nd.a), k);   // the scalar is converted before the broadcast
                if (ch.op == Node::REF && refs[ch.ref].two && kint(k) && ksize(k) == 2) {      // the pairs are the lanes
                    const int r = alloc(false);
                    if (pair_of(ch.ref) == refs[ch.ref].off) { const R m = invariant("255", K_I16); ins(body, load_insn(k, bytes(k)), L(k), r, 0, 0, 0, addr_two(ch.ref)); ins(body, VI_VPAND, L(k), r, r, m.r, 0); release(m.r, m.owned); }
                    else { ins(body, load_insn(k, bytes(k)), L(k), r, 0, 0, 0, addr_two(ch.ref)); ins(body, VI_VPSRLW_I, L(k), r, r, 0, 8); }
                    return {r, true};
                }
                if (ch.op == Node::REF && refs[ch.ref].two && kint(k) && ksize(k) >= 4) {
                    const bool low = pair_of(ch.ref) == refs[ch.ref].off;
                    R m = low ? invariant("255", ksize(k) == 8 ? K_I64 : K_I32) : R{0, false};
                    const int r = alloc(false);
                    ins(body, ksize(k) == 8 ? VI_VPMOVZXWQ : VI_VPMOVZXWD, L(k), r, 0, 0, 0, addr_two(ch.ref));
                    if (low) { ins(body, VI_VPAND, L(k), r, r, m.r, 0); release(m.r, m.owned); }
                    else ins(body, ksize(k) == 8 ? VI_VPSRLQ_I : VI_VPSRLD_I, L(k), r, r, 0, 8);
                    return {r, true};
                }
                if (kint(from) && kint(k)) {   // widening
                    static const int zx[4][4] = {{0, VI_VPMOVZXBW, VI_VPMOVZXBD, VI_VPMOVZXBQ}, {0, 0, VI_VPMOVZXWD, VI_VPMOVZXWQ}, {0, 0, 0, VI_VPMOVZXDQ}, {0, 0, 0, 0}};
                    static const int sx[4][4] = {{0, VI_VPMOVSXBW, VI_VPMOVSXBD, VI_VPMOVSXBQ}, {0, 0, VI_VPMOVSXWD, VI_VPMOVSXWQ}, {0, 0, 0, VI_VPMOVSXDQ}, {0, 0, 0, 0}};
                    auto lg = [](int sz) { return sz == 1 ? 0 : sz == 2 ? 1 : sz == 4 ? 2 : 3; };
                    const int in = (kunsigned(from) ? zx : sx)[lg(ksize(from))][lg(ksize(k))];
                    const bool half = bytes(k) < 16;        // (vpmovzxbw reads 8 bytes, also for 4 elements)
                    if (ch.op == Node::REF && !half && !refs[ch.ref].col && load_reg.find(ch.ref) == load_reg.end() && ref_uses[ch.ref] <= 1) {
                        const int r = alloc(false);
                        ins(body, in, L(k), r, 0, 0, 0, addr(ch.ref));
                        return {r, true};
                    }
                    if (ch.op == Node::REF && !half && !refs[ch.ref].col) {   // used more than once in the statement: widened once
                        const std::pair<int, int> key(ch.ref, ksize(k));
                        auto it = wide_reg.find(key);
                        if (it != wide_reg.end()) return {it->second, false};
                        const int r = alloc(false);
                        ins(body, in, L(k), r, 0, 0, 0, addr(ch.ref));
                        wide_reg[key] = r;
                        return {r, false};
                    }
                    R a = gen(nd.a);
                    const int r = a.owned ? a.r : alloc(false);
                    ins(body, in, L(k), r, 0, a.r, 0);
                    return {r, true};
                }
                R a = gen(nd.a);
                const int r = a.owned ? a.r : alloc(false);
                if (from == K_I32 && k == K_F32) ins(body, VI_VCVTDQ2PS, L(k), r, 0, a.r, 0);
                else if (from == K_I32 && k == K_F64) ins(body, VI_VCVTDQ2PD, L(k), r, 0, a.r, 0);
                else if (from == K_F32 && k == K_F64) ins(body, VI_VCVTPS2PD, L(k), r, 0, a.r, 0);
                else if (from == K_F64 && k == K_F32) ins(body, VI_VCVTPD2PS, L(from), r, 0, a.r, 0);
                else bad("conversion");
                return {r, true};
            }
            case Node::CAST: return gen(nd.a);
            case Node::NEG: {
                R a = gen(nd.a);
                const int r = a.owned ? a.r : alloc(false);
                if (kfloat(k)) {   // flip the sign bit, as the scalar code does
                    const R m = invariant(k == K_F32 ? "-0.0f" : "-0.0", k);
                    ins(body, k == K_F32 ? VI_VXORPS : VI_VXORPD, L(k), r, a.r, m.r, 0);
                    release(m.r, m.owned);
                } else {
                    const int z = alloc(false);
                    ins(body, VI_VPXOR, L(k), z, z, z, 0);
                    ins(body, bin_insn(Node::SUB, k), L(k), r, z, a.r, 0);
                    release(z, true);
                }
                return {r, true};
            }
            case Node::BNOT: {
                R a = gen(nd.a);
                const int r = a.owned ? a.r : alloc(false);
                ins(body, VI_VPXOR, L(k), r, a.r, all_ones(k), 0);
                return {r, true};
            }
            case Node::ABS: {
                R a = gen(nd.a);
                const int r = a.owned ? a.r : alloc(false);
                if (k == K_I32) ins(body, VI_VPABSD, L(k), r, 0, a.r, 0);   // INT_MIN stays INT_MIN, as in the scalar code
                else if (k == K_I64) {
                    const int t = alloc(false);   // t = x < 0 ? -1 : 0;  (x ^ t) - t
                    ins(body, VI_VPXOR, L(k), t, t, t, 0);
                    ins(body, VI_VPCMPGTQ, L(k), t, t, a.r, 0);
                    ins(body, VI_VPXOR, L(k), r, a.r, t, 0);
                    ins(body, VI_VPSUBQ, L(k), r, r, t, 0);
                    release(t, true);
                } else {   // clear the sign bit
                    const R m = invariant(k == K_F32 ? "-0.0f" : "-0.0", k);
                    ins(body, k == K_F32 ? VI_VANDNPS : VI_VANDNPD, L(k), r, m.r, a.r, 0);
                    release(m.r, m.owned);
                }
                return {r, true};
            }
            case Node::CLIP: {
                if (k != K_I32) { bad("expression"); return {0, false}; }
                const R a = gen(nd.a), top = invariant("255", K_I32);
                if (fail) return {0, false};
                const int z = alloc(false), r = a.owned ? a.r : alloc(false);
                ins(body, VI_VPXOR, L(k), z, z, z, 0);
                ins(body, VI_VPMAXSD, L(k), r, a.r, z, 0);
                ins(body, VI_VPMINSD, L(k), r, r, top.r, 0);
                release(z, true); release(top.r, top.owned);
                return {r, true};
            }
            case Node::SQRT: {
                R a = gen(nd.a);
                // The library's sqrt sets errno for a negative argument. The lanes that were negative
                // are remembered, and the scalar function is called once after the loop if there were any.
                if (neg_reg < 0) { neg_reg = alloc(true); ins(pre, VI_VPXOR, 0, neg_reg, neg_reg, neg_reg, 0); neg_fn = nd.name; }
                const int z = alloc(false);
                ins(body, VI_VXORPS, L(k), z, z, z, 0);
                ins(body, k == K_F32 ? VI_VCMPPS : VI_VCMPPD, L(k), z, a.r, z, 1);   // a < 0 (false for -0.0 and NaN)
                ins(body, VI_VPOR, wide ? 1 : 0, neg_reg, neg_reg, z, 0);
                release(z, true);
                const int r = a.owned ? a.r : alloc(false);
                ins(body, k == K_F32 ? VI_VSQRTPS : VI_VSQRTPD, L(k), r, 0, a.r, 0);
                return {r, true};
            }
            case Node::FMA: return fused(nd.a, nd.b, nd.c, false, false, k);
            case Node::ADD: case Node::SUB: case Node::MUL: case Node::DIV: case Node::AND: case Node::OR: case Node::XOR: {
                if (opt.contract && opt.fma && kfloat(k) && (nd.op == Node::ADD || nd.op == Node::SUB) && __builtin_popcount(free_regs) >= 4) {
                    bool na = false, nb = false;
                    const int a = product(nd.a, na), b = a < 0 ? product(nd.b, nb) : -1;
                    const bool minus = nd.op == Node::SUB;
                    if (a >= 0) { const int x = N[a].a, y = N[a].b; return fused(x, y, nd.b, na, minus, k); }
                    if (b >= 0) { const int x = N[b].a, y = N[b].b; return fused(x, y, nd.a, nb != minus, false, k); }
                }
                int in = bin_insn(nd.op, k);
                int na = nd.a, nb = nd.b;
                if (nd.wide_mul) {
                    // both operands are 32-bit values extended to 64: the low halves of the 64-bit lanes are enough
                    auto src = [&](int x) { return N[x].op == Node::CONV ? x : N[x].a; };
                    const Kind sk = N[N[src(na)].a].k;
                    in = sk == K_U32 ? VI_VPMULUDQ : VI_VPMULDQ;
                }
                if (in < 0) { bad("operation not available for this element type"); return {0, false}; }
                if (kfloat(k) && N[na].op != Node::REF && !N[na].inv && same_value(na, nb)) {      // (x - y) * (x - y): one difference
                    R a = gen(na);
                    if (fail) return {0, false};
                    const int r = a.owned ? a.r : alloc(false);
                    ins(body, in, L(k), r, a.r, a.r, 0);
                    return {r, true};
                }
                const bool comm = nd.op != Node::SUB && nd.op != Node::DIV;
                if (comm && foldable(na, k) && !foldable(nb, k)) std::swap(na, nb);
                R a = gen(na);
                if (foldable(nb, k)) {
                    const int r = a.owned ? a.r : alloc(false);
                    ins(body, in, L(k), r, a.r, 0, 0, addr(N[nb].ref));
                    return {r, true};
                }
                R b = gen(nb);
                const int r = a.owned ? a.r : b.owned ? b.r : alloc(false);
                ins(body, in, L(k), r, a.r, b.r, 0);
                if (a.owned && b.owned) release(b.r, true);
                return {r, true};
            }
            case Node::SHL: case Node::SHR: {
                R a = gen(nd.a);
                const int r = a.owned ? a.r : alloc(false);
                const Node& c = N[nd.b];
                const bool w = ksize(k) == 2, q = ksize(k) == 8, left = nd.op == Node::SHL, arith = !left && !kunsigned(k);
                if (c.op == Node::LIT) {
                    if (c.ival >= (uint64_t)ksize(k) * 8) { bad("shift count out of range"); return {0, false}; }
                    const int in = w ? (left ? VI_VPSLLW_I : arith ? VI_VPSRAW_I : VI_VPSRLW_I) : q ? (left ? VI_VPSLLQ_I : VI_VPSRLQ_I) : (left ? VI_VPSLLD_I : arith ? VI_VPSRAD_I : VI_VPSRLD_I);
                    ins(body, in, L(k), r, a.r, 0, (int)c.ival);
                } else {
                    // the count is one scalar: in the low 64 bits of an XMM register
                    const std::string key = "cnt:" + text(c.t0, c.t1);
                    int cr;
                    auto it = inv_reg.find(key);
                    if (it != inv_reg.end()) cr = it->second;
                    else { cr = alloc(true); ins(pre, VI_BCAST, 0, cr, 0, 0, VK_I64, "(unsigned)(" + text(c.t0, c.t1) + ")"); inv_reg[key] = cr; }
                    const int in = w ? (left ? VI_VPSLLW_X : arith ? VI_VPSRAW_X : VI_VPSRLW_X) : q ? (left ? VI_VPSLLQ_X : VI_VPSRLQ_X) : (left ? VI_VPSLLD_X : arith ? VI_VPSRAD_X : VI_VPSRLD_X);
                    ins(body, in, L(k), r, a.r, cr, 0);
                }
                return {r, true};
            }
            case Node::LT: case Node::GT: case Node::LE: case Node::GE: case Node::EQ: case Node::NE: {
                R a = gen(nd.a), b = gen(nd.b);
                const int r = a.owned ? a.r : b.owned ? b.r : alloc(false);
                const int l = L(k);
                if (kfloat(k)) {
                    // ordered, non-signalling where C's operators are: LT 1, LE 2, EQ 0, NE 4 (true when unordered), GE 13, GT 14
                    const int pred = nd.op == Node::LT ? 1 : nd.op == Node::LE ? 2 : nd.op == Node::EQ ? 0 : nd.op == Node::NE ? 4 : nd.op == Node::GE ? 13 : 14;
                    ins(body, k == K_F32 ? VI_VCMPPS : VI_VCMPPD, l, r, a.r, b.r, pred);
                } else {
                    const bool b1 = ksize(k) == 1, w2 = ksize(k) == 2, q = ksize(k) == 8 || w2, u = kunsigned(k);       // (q: no minimum and maximum; unsigned words: for equality only)
                    const int eq = b1 ? VI_VPCMPEQB : w2 ? VI_VPCMPEQW : q ? VI_VPCMPEQQ : VI_VPCMPEQD, gt = b1 ? VI_VPCMPGTB : w2 ? VI_VPCMPGTW : q ? VI_VPCMPGTQ : VI_VPCMPGTD;
                    const int mx = b1 ? (u ? VI_VPMAXUB : VI_VPMAXSB) : u ? VI_VPMAXUD : VI_VPMAXSD, mn = b1 ? (u ? VI_VPMINUB : VI_VPMINSB) : u ? VI_VPMINUD : VI_VPMINSD;
                    bool neg = false;
                    if (nd.op == Node::EQ || nd.op == Node::NE) { ins(body, eq, l, r, a.r, b.r, 0); neg = nd.op == Node::NE; }
                    else if (!q && (nd.op == Node::GE || nd.op == Node::LE)) {
                        // a >= b  <=>  max(a, b) == a;   a <= b  <=>  min(a, b) == a
                        const int t = alloc(false);
                        ins(body, nd.op == Node::GE ? mx : mn, l, t, a.r, b.r, 0);
                        ins(body, eq, l, r, t, a.r, 0);
                        release(t, true);
                    } else if (!q && u) {
                        // unsigned a > b  <=>  !(min(a, b) == a);   a < b  <=>  !(max(a, b) == a)
                        const int t = alloc(false);
                        ins(body, nd.op == Node::GT ? mn : mx, l, t, a.r, b.r, 0);
                        ins(body, eq, l, r, t, a.r, 0);
                        release(t, true);
                        neg = true;
                    } else {
                        // signed: a > b, a < b (operands swapped), and for 64 bits a >= b = !(b > a), a <= b = !(a > b)
                        if (nd.op == Node::GT || nd.op == Node::LE) ins(body, gt, l, r, a.r, b.r, 0);
                        else ins(body, gt, l, r, b.r, a.r, 0);
                        neg = nd.op == Node::GE || nd.op == Node::LE;
                    }
                    if (neg) ins(body, VI_VPXOR, l, r, r, all_ones(k), 0);
                }
                if (a.owned && b.owned) release(b.r, true);
                return {r, true};
            }
            case Node::LAND: case Node::LOR: {
                R a = gen(nd.a), b = gen(nd.b);
                const int r = a.owned ? a.r : b.owned ? b.r : alloc(false);
                const bool f = kfloat(k);
                ins(body, nd.op == Node::LAND ? (f ? (k == K_F32 ? VI_VANDPS : VI_VANDPD) : VI_VPAND) : (f ? (k == K_F32 ? VI_VORPS : VI_VORPD) : VI_VPOR), L(k), r, a.r, b.r, 0);
                if (a.owned && b.owned) release(b.r, true);
                return {r, true};
            }
            case Node::COND: {
                // (a variable that no path has assigned yet: nothing to keep in the other lanes)
                auto unset = [&](int x) { return nd.assign && N[x].op == Node::TEMP && temps[N[x].ref].reg < 0; };
                if (unset(nd.b)) return gen(nd.a);
                if (unset(nd.a)) return gen(nd.b);
                R c = gen(nd.c), a = gen(nd.a), b = gen(nd.b);
                const int r = a.owned ? a.r : b.owned ? b.r : c.owned ? c.r : alloc(false);
                // lanes where the mask is set take the first value
                ins(body, k == K_F32 ? VI_VBLENDVPS : k == K_F64 ? VI_VBLENDVPD : VI_VPBLENDVB, L(k), r, b.r, a.r, c.r << 4);
                if (a.owned) { release(b.r, b.owned); release(c.r, c.owned); }
                else if (b.owned) release(c.r, c.owned);
                return {r, true};
            }
            default: bad("expression"); return {0, false};
        }
    }
    void count_refs(int n) {
        if (n < 0) return;
        const Node& nd = N[n];
        if (nd.inv && nd.op != Node::CONV) return;
        if (nd.op == Node::REF) { ref_uses[nd.ref]++; return; }
        count_refs(nd.a); count_refs(nd.b); count_refs(nd.c);
    }
    // Is there something to compute for this value besides loading and converting it?
    bool computes(int n) const {
        if (n < 0 || N[n].inv) return false;
        switch (N[n].op) {
            case Node::ADD: case Node::SUB: case Node::MUL: case Node::DIV: case Node::SQRT: case Node::FMA: case Node::COND: return true;
            case Node::CLIP: return true;
            case Node::CONV: case Node::CAST: case Node::NEG: case Node::ABS: return computes(N[n].a);
            default: return false;
        }
    }
    void max_size(int n, int& mx, bool under_conv) const {
        if (n < 0) return;
        const Node& nd = N[n];
        if (!(nd.op == Node::REF && under_conv)) mx = std::max(mx, ksize(nd.k));
        if (nd.inv) return;                                   // (converted before the broadcast: `bytes[i] = 0` has lanes of one byte)
        const bool widen = nd.op == Node::CONV && kint(nd.k) && kint(N[nd.a].k);
        max_size(nd.a, mx, widen);
        if (nd.op != Node::SHL && nd.op != Node::SHR) max_size(nd.b, mx, false);   // a shift count is one scalar
        max_size(nd.c, mx, false);
    }
    bool reads_ref(int n, int r) const { return n >= 0 && ((N[n].op == Node::REF && N[n].ref == r) || reads_ref(N[n].a, r) || reads_ref(N[n].b, r) || reads_ref(N[n].c, r)); }
    void names_in(int n, std::set<std::string>& out) const {
        if (n < 0) return;
        if (N[n].op == Node::SCAL) out.insert(N[n].name);
        names_in(N[n].a, out); names_in(N[n].b, out); names_in(N[n].c, out);
    }

    // ---------- loop nests: interchange ----------
    // A nest
    //     for (j = J0; j < JB; j++) { P; for (k = K0; k < KB; k++) { S } Q; }
    // whose statements P, S, Q are all assignments to array elements, where every assigned element
    // is selected by j alone (`C[i][j]`: the same element for every k, another one for every j), and
    // where S reads something down a column (`B[k][j]`: k in a subscript that is not the last). As
    // written the inner loop cannot be a vector loop. It becomes
    //     for (j ...) { P }   for (k ...) for (j ...) { S }   for (j ...) { Q }
    // whose inner loops run along rows.
    //
    // Why that is the same computation. Call "instance j" the statements P(j), S(j, K0), S(j, K0 + 1),
    // ..., Q(j). If no two instances touch a common byte that either of them writes, the instances
    // can be interleaved in any way as long as each one keeps its own order, and the new nest does
    // keep it: P(j) first, S(j, k) with k ascending, Q(j) last. Each value is computed by the same
    // operations on the same operands in the same order: results are bit-identical, floating point
    // included. The premise is established like this:
    //   - at compile time: the statements assign only to array elements (no scalar is assigned, no
    //     call is made); every assigned element has j, with coefficient 1, in at least one subscript
    //     and k in none, so within one array reference different j mean different elements; P and Q
    //     do not mention k; bounds and start values are expressions of local variables whose address
    //     is never taken (VI_ISREG checks that again) and of literals, and do not mention j or k: the
    //     nest is rectangular;
    //   - at run time: for every assigned element reference W and every other reference R of the
    //     nest that is not spelled exactly like W, the bytes W touches over the whole nest (from its
    //     element at the first j, k to its element at the last j, k) and the bytes R touches (from its
    //     element at the first j and k to its element at the last j and k; addresses grow with both
    //     counters) do not overlap. So the only memory written is what the W of each instance
    //     selects, and nobody else reads it.
    // The same holds with the roles of the counters exchanged, for a nest without P and Q: every
    // assigned element selected by k alone (`for (k) for (j <= i) C[i][j] += A[i][k] * A[j][k]`, syrk):
    // "instance k'" is then S(J0, k'), S(J0 + 1, k'), ..., and the new nest again keeps each one's order.
    // Both loops must run at least once (tested at run time): the addresses above are then of
    // elements the nest really accesses, and both counters end with the values the original leaves.
    // When a test fails the nest runs as written.
    bool nest_mode = false, nest_counter = false;      // (nest_counter: a statement of the nest uses a counter as a value)
    static constexpr long nest_strip = 256;
    std::string var2;           // the inner counter (var: the outer one)
    struct NRef { uint32_t t0 = 0, t1 = 0; int use = 0; bool stored = false, in_s = false; std::string text, name; Sym sym; bool row = false, cond = false, first_inner = false; std::vector<std::pair<uint32_t, uint32_t>> wrap; };   // (64: unsigned arithmetic in a subscript) use: 1 outer, 2 inner, 4 / 8: not in the last subscript or with a factor, 16: some factor (addresses need not grow with the counters), 32: not usable for a stored element (different outer counts might give one element)
    std::vector<NRef> nrefs;
    struct Part { uint32_t a, b; bool loop; };   // loop: [a, b) is the body of an inner loop, else plain statements
    std::vector<Part> parts;
    struct Hdr { uint32_t lp = 0, rp = 0, s1 = 0, s2 = 0, c0 = 0, start0 = 0, var_tok = 0; std::string var; Sym vs; bool declared = false, incl = false, down = false; };
    // `for (` [type] v = start `;` v < bound | v <= bound `;` v++ `)` at token i, or (Hdr::down)
    // `v > bound | v >= bound; v--` with a signed counter
    // steps: `v++, p += e, ..` is accepted too, and where the part behind the first comma begins is put there (h.rp: nothing)
    bool header(uint32_t i, uint32_t fe, Hdr& h, uint32_t* steps = nullptr) const {
        if (!is(i, "for") || !is(i + 1, "(")) return false;
        h.lp = i + 1; h.rp = match_close(h.lp);
        if (h.rp >= fe) return false;
        uint32_t s1 = h.lp + 1;
        while (s1 < h.rp && !is(s1, ";")) s1 = skip_group(s1);
        uint32_t s2 = s1 + 1;
        while (s2 < h.rp && !is(s2, ";")) s2 = skip_group(s2);
        if (s1 >= h.rp || s2 >= h.rp) return false;
        h.s1 = s1; h.s2 = s2; h.c0 = s1 + 1;
        uint32_t q = h.lp + 1; Sym b; bool td = false, ex = false;
        h.declared = false;
        if (specs(q, b, td, ex)) {
            if (td || ex || b.ptr || b.dims || last_static) return false;
            h.declared = true; h.vs = b; h.vs.local = true;
        } else q = h.lp + 1;
        if (!is_name(q) || !is(q + 1, "=") || q + 2 >= s1) return false;
        h.var = std::string(tx(q)); h.var_tok = q; h.start0 = q + 2;
        for (uint32_t j = h.start0; j < s1; j = skip_group(j)) if (is(j, ",")) return false;
        if (!h.declared) {
            const Sym* sy = find(h.var);
            if (!sy || addr_taken.count(h.var)) return false;
            h.vs = *sy;
        }
        const char* v = h.var.c_str();
        h.down = is(h.c0 + 1, ">") || is(h.c0 + 1, ">=");
        if (!(is(h.c0, v) && (h.down || is(h.c0 + 1, "<") || is(h.c0 + 1, "<=")))) return false;
        h.incl = is(h.c0 + 1, "<=") || is(h.c0 + 1, ">=");
        if (h.down && kunsigned(h.vs.k)) return false;
        if (h.vs.ptr || h.vs.dims || h.vs.vol || !h.vs.local || !(h.vs.k == K_I32 || h.vs.k == K_U32 || h.vs.k == K_I64 || h.vs.k == K_U64)) return false;
        uint32_t e3 = h.rp;
        if (steps) { for (uint32_t j = s2 + 1; j < h.rp; j = skip_group(j)) if (is(j, ",")) { e3 = j; break; } *steps = e3 < h.rp ? e3 + 1 : h.rp; }
        const uint32_t a = s2 + 1, n = e3 - a;
        const char* const pp = h.down ? "--" : "++"; const char* const pe = h.down ? "-=" : "+="; const char* const p1 = h.down ? "-" : "+";
        return (n == 2 && is(a, v) && is(a + 1, pp)) || (n == 2 && is(a, pp) && is(a + 1, v)) || (n == 3 && is(a, v) && is(a + 1, pe) && is(a + 2, "1")) ||
               (n == 5 && is(a, v) && is(a + 1, "=") && is(a + 2, v) && is(a + 3, p1) && is(a + 4, "1"));
    }
    // tokens [a, b): an integer expression of invariant names and literals (neither counter in it)
    bool nest_inv(uint32_t a, uint32_t b, Kind& k) {
        if (a >= b) return false;
        pos = a; lim = b; in_idx = true;
        const int e = ternary();
        in_idx = false;
        if (e < 0 || fail || pos != b) return false;
        bool ok = true;
        if (lin(e, ok, 0) != 0 || lin(e, ok, 1) != 0 || !ok) return false;
        k = bound_kind(e);
        return k != K_NONE;
    }
    // A scalar that every instance of the nest assigns before it reads it (`s = 0; for (k) s += ..; c[i][j] = s;`):
    // private to the instance. After the exchange all instances are under way at once, so it becomes
    // a row, one element per instance (see nest()).
    struct NTemp { std::string name; Kind k; bool declared; };
    std::vector<NTemp> ntemps;
    struct NStmt { int temp, ref; char op; int val; bool in_s; uint32_t at; };   // ntemps[temp] or nrefs[ref] `op=` N[val]; op 0: a plain assignment
    std::vector<NStmt> nstmts;
    std::vector<std::pair<uint32_t, uint32_t>> ntypes;   // tokens of the types of those declared in the nest
    int ntemp_of(std::string_view v) const { for (size_t x = 0; x < ntemps.size(); x++) if (ntemps[x].name == v) return (int)x; return -1; }
    // `t = e;`, `t op= e;`, `type t = e;`; 0: not of this kind, 1: done, -1: refused
    int nest_scalar() {
        uint32_t q = pos; Sym b; bool td = false, ex = false, decl = false;
        const Sym* t = is_id(pos) ? find(tx(pos)) : nullptr;
        if (is_name(pos) && !(t && t->is_typedef)) { if (is(pos + 1, "[") || (ord && (is(pos + 1, ".") || is(pos + 1, "->")))) return 0; }
        else {
            if (!specs(q, b, td, ex) || td || ex || last_static || b.vol || b.ptr || b.dims || !is_name(q) || !is(q + 1, "=")) return -1;
            for (uint32_t j = pos; j < q; j++) if (is(j, "const")) return -1;
            decl = true;
        }
        const std::string name(tx(q));
        int x = ntemp_of(name);
        if (name == var || name == var2 || (decl && (x >= 0 || scal_names.count(name)))) return -1;
        if (!decl && x < 0) {
            const Sym* sy = find(name);
            if (!sy || sy->ptr || sy->dims || sy->vol || sy->is_typedef || !sy->local || addr_taken.count(name)) return -1;
            b = *sy;
        }
        if (x < 0 && (b.k == K_NONE || ksize(b.k) < 4)) return -1;
        if (ord && x < 0 && !decl && kint(b.k)) {                // `s += e;`, `s = s + e;`: the order of such a sum is free
            const std::string_view o = tx(q + 1);
            const bool lng = o == "=" && tx(q + 2) == name && (is(q + 3, "+") || is(q + 3, "-"));
            const int cls = lng || o == "+=" || o == "-=" ? 1 : o == "|=" ? 2 : o == "&=" ? 3 : o == "^=" ? 4 : 0;
            if (cls) {
                for (auto& rd : nreds) if (rd.name == name && rd.cls != cls) return -1;
                pos = q + (lng ? 4 : 2);
                const int e = lng ? binary(8) : ternary();
                if (e < 0 || !eat(";") || !int_tree(e)) return -1;
                nreds.push_back({name, b.k, cls});
                nstmts.push_back({-1, -1, '?', e, false, q});
                return 1;
            }
        }
        const std::string_view o = tx(q + 1);
        const bool set = o == "=";
        if (!(set || o == "+=" || o == "-=" || o == "*=" || o == "/=" || o == "&=" || o == "|=" || o == "^=") || (x < 0 && !set)) return -1;
        if (decl) ntypes.push_back({pos, q});
        pos = q + 2;
        const int e = ternary();
        if (e < 0 || !eat(";")) return -1;
        if (x < 0) {
            if (scal_names.count(name)) return -1;   // read before the first assignment: a value from the instance before
            if (decl) { Sym d; d.k = b.k; d.local = true; define(tx(q), d); }
            ntemps.push_back({name, b.k, decl});
            x = (int)ntemps.size() - 1;
        }
        nstmts.push_back({x, -1, set ? '\0' : o[0], e, false, q});
        return 1;
    }
    // `X[..] = e;` or `X[..] op= e;`
    bool nest_statement(bool in_s) {
        if (!fail) {
            const size_t n1 = nrefs.size();
            const int r = nest_scalar();
            if (r < 0) return (bad("statement"), false);
            if (r > 0) { for (size_t x = n1; x < nrefs.size(); x++) nrefs[x].in_s = in_s; nstmts.back().in_s = in_s; return true; }
        }
        if (fail || !is_name(pos) || !(is(pos + 1, "[") || (ord && (is(pos + 1, ".") || is(pos + 1, "->"))))) return (bad("statement"), false);
        const size_t n0 = nrefs.size();
        const int lv = primary();
        if (lv < 0 || N[lv].op != Node::REF || nrefs.size() != n0 + 1) return (bad("statement"), false);
        const std::string_view o = tx(pos);
        if (!(o == "=" || o == "+=" || o == "-=" || o == "*=" || o == "/=" || o == "&=" || o == "|=" || o == "^=" || o == "<<=" || o == ">>=")) return (bad("statement"), false);
        pos++;
        const int e = ternary();
        if (e < 0 || !eat(";")) return (bad("statement"), false);
        nrefs[n0].stored = true;
        nstmts.push_back({-1, (int)n0, o == "=" ? '\0' : o == "<<=" || o == ">>=" ? '?' : o[0], e, in_s, nrefs[n0].t0});
        for (size_t x = n0; x < nrefs.size(); x++) nrefs[x].in_s = in_s;
        return true;
    }
    // the tokens [t0, t1) with the two counters replaced
    std::string nest_subst(uint32_t t0, uint32_t t1, const std::string& j, const std::string& k, bool paren = true) const {
        std::string o;
        for (uint32_t t = t0; t < t1; t++) {
            if (T[t].kind == T_ID && tx(t) == var) o += paren ? "(" + j + ")" : j;
            else if (T[t].kind == T_ID && tx(t) == var2) o += paren ? "(" + k + ")" : k;
            else o += std::string(tx(t));
            o += " ";
        }
        return o;
    }
    // The loop at i (to fe) is the body of a loop over rows that otherwise only moves pointers on. Sets row_pre and puts its flag in front of the tests `ov`.
    // core: the vector loop of one row without what is the same for every row (part_pre) -- then a second loop over the rows is written in front, for the case
    // that no ranges touch: constants in registers and every question answered once (gpu_vec_word.hpp, row_loop()).
    void rows_once(uint32_t i, uint32_t fe, const std::string& id, std::string& ov, const std::string& init, const std::string& types, const std::string& decls, const std::string& rest, long vt) {
        if (!irefs.empty() || !temps.empty() || i < 4) return;
        const bool braces = is(i - 1, "{") && is(i - 2, ")");
        if (!braces && !(opt.word && is(i - 1, ")"))) return;
        for (auto& st : stmts) if (st.k != Stmt::STORE) return;
        for (auto& r : refs) if (r.col || (is(r.t0, "(") && !is(r.t0 + 2, ")"))) return;
        // tests inside one group compare the trip count with a distance: they stay as they are
        for (size_t d = 0; d < refs.size(); d++) if (refs[d].stored) for (size_t r = 0; r < refs.size(); r++) if (r != d && refs[r].group == refs[d].group) return;
        uint32_t o = braces ? i - 2 : i - 1; int depth = 0;
        for (;; o--) { if (is(o, ")")) depth++; else if (is(o, "(") && --depth == 0) break; if (o == 0) return; }
        if (o == 0 || !is(o - 1, "for")) return;
        o--;
        const uint32_t be = braces ? match_close(i - 1) : fe, oe = braces ? be + 1 : fe;
        Hdr ho, hi; uint32_t st0 = 0;
        if (!header(o, oe + 1, ho, opt.word ? &st0 : nullptr) || ho.down || !header(i, fe + 1, hi) || hi.down || ho.var == hi.var) return;
        // the rest of the body and of the header: `p += e;`, `p -= e;`, `p = q;` with q such a pointer, each pointer once
        std::map<std::string, std::string> adv, from; std::vector<std::pair<uint32_t, uint32_t>> exprs;
        auto steps = [&](uint32_t t, uint32_t end, const char* sep) {
            while (t < end) {
                if (!is_name(t)) return false;
                const std::string p(tx(t)); const Sym* sy = find(p);
                uint32_t e = t; while (e < end && !is(e, sep)) e = skip_group(e);
                if ((e >= end && *sep == ';') || e > end || !sy || sy->ptr != 1 || sy->dims || !(sy->local || sy->param) || sy->vol || addr_taken.count(p) || adv.count(p) || from.count(p)) return false;
                if (is(t + 1, "+=") || is(t + 1, "-=")) { adv[p] = std::string(is(t + 1, "-=") ? "-" : "") + "(long)(" + text(t + 2, e) + ")"; exprs.push_back({t + 2, e}); }
                else if (opt.word && is(t + 1, "=") && is_name(t + 2) && e == t + 3 && tx(t + 2) != p) from[p] = std::string(tx(t + 2));
                else return false;
                t = e + 1;
            }
            return true;
        };
        if ((st0 && !steps(st0, ho.rp, ",")) || (braces && !steps(fe, be, ";"))) return;
        for (auto& f : from) { const Sym *a = find(f.first), *b = find(f.second); if (!adv.count(f.second) || !b || a->k != b->k) return; }
        // names that keep their value through all rows, and plain arithmetic
        auto steady = [&](uint32_t a, uint32_t b, bool elem) {
            int rows = 0;
            for (uint32_t t = a; t < b; t++) {
                if (T[t].kind == T_NUM || is(t, "+") || is(t, "-") || is(t, "*") || is(t, "(") || is(t, ")") || (elem && (is(t, "[") || is(t, "]")))) continue;
                if (!is_name(t)) return false;
                const std::string nm(tx(t));
                if (nm == ho.var) { if (!elem || ++rows > 1) return false; continue; }
                if (nm == hi.var || adv.count(nm) || from.count(nm)) { if (!elem) return false; continue; }
                const Sym* sy = find(nm);
                if (!sy || sy->is_typedef || sy->vol) return false;
                if (sy->dims && !sy->param) continue;                      // an array: its place is fixed
                if (!(sy->local || sy->param) || addr_taken.count(nm)) return false;
            }
            return true;
        };
        if (!steady(ho.start0, ho.s1, false) || !steady(ho.c0 + 2, ho.s2, false) || !steady(hi.start0, hi.s1, false) || !steady(hi.c0 + 2, hi.s2, false)) return;
        for (auto& x : exprs) if (!steady(x.first, x.second, false)) return;
        for (auto& r : refs) if (!steady(r.t0, r.t1, true)) return;
        const std::string R = "__gvY" + id + "r", W = "__gvY" + id + "w", flag = "__gvY" + id;
        const std::string y0 = "(" + text(ho.start0, ho.s1) + ")", x0 = "(" + text(hi.start0, hi.s1) + ")";
        auto place = [&](const Ref& r, bool last, const std::string& base = std::string()) {                        // the element of the first step of the first or last row
            std::string t;
            for (uint32_t q = r.t0; q < r.t1; q++) {
                const std::string nm(tx(q));
                if (T[q].kind != T_ID) t += nm;
                else if (nm == hi.var) t += x0;
                else if (nm == ho.var) t += last ? "(" + y0 + " + " + R + ")" : y0;
                else t += q == r.t0 && !base.empty() ? base : nm;
                t += " ";
            }
            const std::string& moves = base.empty() ? r.name : base;
            // (a step of the pointer is added behind the address: `&(p + n)[0]` would count as the address of p being taken)
            return "(char*)&" + t + (last && adv.count(moves) ? " + " + R + " * " + adv[moves] + " * " + std::to_string(ksize(r.sym.k)) : std::string());
        };
        for (auto& r : refs) for (uint32_t q = r.t0 + 1; q < r.t1; q++) if (T[q].kind == T_ID && (adv.count(std::string(tx(q))) || from.count(std::string(tx(q))))) return;      // (a pointer that moves only as the base)
        std::string t = "{ int " + flag + " = 0; { const long " + R + " = (long)(" + text(ho.c0 + 2, ho.s2) + ") - (long)" + y0 + (ho.incl ? "" : " - 1") + ", " + W + " = (long)(" + text(hi.c0 + 2, hi.s2) + ") - (long)" + x0 + (hi.incl ? " + 1" : "") +
                        "; if (" + R + " > 0 && " + W + " > 0) { ";
        // elements read at constant distances from each other, `s[x - 2]` to `s[x + 3]`, are one range; so are those of q when p = q follows it
        std::vector<char> in_other(refs.size(), 0); std::vector<long> lo(refs.size()), hi_(refs.size());
        for (size_t x = 0; x < refs.size(); x++) lo[x] = hi_[x] = refs[x].off;
        for (int linked = 0; linked < 2 && opt.word; linked++) for (size_t x = 0; x < refs.size(); x++) for (size_t z = 0; z < refs.size(); z++) {
            if (x == z || in_other[x] || in_other[z] || refs[x].stored || refs[z].stored || refs[x].two != refs[z].two || refs[x].sym.k != refs[z].sym.k) continue;
            auto f = from.find(refs[x].name);
            if (linked ? !(f != from.end() && f->second == refs[z].name && T[refs[x].t0].kind == T_ID && T[refs[z].t0].kind == T_ID && refs[x].group_text.substr(refs[x].name.size()) == refs[z].group_text.substr(refs[z].name.size()))
                       : !(x < z && refs[x].group == refs[z].group)) continue;
            in_other[z] = 1; lo[x] = std::min(lo[x], lo[z]); hi_[x] = std::max(hi_[x], hi_[z]);
        }
        for (size_t x = 0; x < refs.size(); x++) {
            if (in_other[x]) continue;
            const std::string a = "__gvY" + id + "a" + std::to_string(x), b = "__gvY" + id + "b" + std::to_string(x);
            t += "char *" + a + " = " + place(refs[x], false) + ", *" + b + " = " + place(refs[x], true) + "; if (" + b + " < " + a + ") { char* __gvq = " + a + "; " + a + " = " + b + "; " + b + " = __gvq; } ";
            // `p = q; q += e;`: p starts where it is and is then where q was
            if (auto f = from.find(refs[x].name); f != from.end()) for (bool last : {false, true})
                t += "{ char* __gvq = " + place(refs[x], last, f->second) + "; if (__gvq < " + a + ") " + a + " = __gvq; if (__gvq > " + b + ") " + b + " = __gvq; } ";
            t += b + " += " + W + " * " + std::to_string(ksize(refs[x].sym.k) * (refs[x].two ? 2 : 1)) + (hi_[x] > refs[x].off ? " + " + std::to_string((hi_[x] - refs[x].off) * ksize(refs[x].sym.k)) : std::string()) + "; ";
            if (lo[x] < refs[x].off) t += a + " -= " + std::to_string((refs[x].off - lo[x]) * ksize(refs[x].sym.k)) + "; ";
        }
        std::string all;
        for (size_t d = 0; d < refs.size(); d++) if (refs[d].stored) for (size_t x = 0; x < refs.size(); x++) if (x != d && !in_other[x] && !(refs[x].stored && x < d)) {
            auto n = [&](char c, size_t k) { return "__gvY" + id + std::string(1, c) + std::to_string(k); };
            all += (all.empty() ? "" : " && ") + std::string("(") + n('b', d) + " <= " + n('a', x) + " || " + n('b', x) + " <= " + n('a', d) + ")";
        }
        if (all.empty()) return;
        row_pre = t; row_t0 = o; row_t1 = oe;
        const std::string fast = row_loop(flag, o, ho.rp, braces ? text(fe, be) : std::string(), init, types, decls, rest);
        row_pre += fast.empty() ? flag + " = " + all + "; } } " : flag + " = (" + all + ") ? " + W + " >= " + std::to_string(vt) + " ? 3 : 1 : 0; } } " + fast;
        ov = "(" + flag + " || (" + ov + "))";
    }
    // ---------- splitting a loop at one step ----------
    // `for (j = S; j < B; j++) path[i][j] = f(path[i][j], path[i][K], ..)`: path[i][K] is one fixed element
    // of the very row the loop stores to, so the overlap test of the vector loop would always refuse.
    // Only the step j == K can change it. The loop is written as three pieces, j < K, j == K, j > K, in
    // which the body is unchanged: the same steps in the same order, whatever the body does, as long as
    // it changes none of S, B, K and j. The fixed element lies outside what the two loops store.
    bool kept(uint32_t i) const { return std::find(opt.keep_from.begin(), opt.keep_from.end(), (size_t)tok_off(i)) != opt.keep_from.end(); }
    // Loops that step pointers, as older C writes them:
    //     for (i = k + 1, a = .., m = ..; i < n; i++, a++, m++) *a += t * *m;
    //     for (i = 0; i < n; i++) *d++ = *s++ * 3;
    //     while (n--) { *d++ = *s; s++; }        while (n > 0) { ..; n--; }      do { .. } while (--n);      while (d < end) *d++ = 0;
    // Every pointer moves by one element, once in each pass and on every way through it. Then `*a` is `a[i]` counted from where the
    // loop starts, and the loop is one the vectoriser knows. Written for the second scan; taken back if that makes no vector loop.
    bool walk(uint32_t i, uint32_t fend, NestRep& out) {
        const bool isfor = is(i, "for"), isdo = is(i, "do");
        uint32_t t1 = 0, b0 = 0, b1 = 0;                     // end of the statement, the body
        uint32_t h0 = 0, h1 = 0, s1 = 0, s2 = 0;             // the header: (init; cond; step) or (cond)
        if (isdo) {
            if (!is(i + 1, "{")) return false;
            b0 = i + 1; b1 = match_close(b0) + 1;
            if (b1 + 1 >= fend || !is(b1, "while") || !is(b1 + 1, "(")) return false;
            h0 = b1 + 1; h1 = match_close(h0); t1 = h1 + 2;
            if (t1 > fend || !is(h1 + 1, ";")) return false;
        } else {
            if (!is(i + 1, "(")) return false;
            h0 = i + 1; h1 = match_close(h0);
            if (h1 + 1 >= fend || is(h1 + 1, ";")) return false;
            b0 = h1 + 1; b1 = skip_stmt(b0); t1 = b1;
            if (t1 > fend) return false;
        }
        uint32_t c0 = h0 + 1, c1 = h1;                       // the condition
        if (isfor) {
            s1 = h0 + 1; while (s1 < h1 && !is(s1, ";")) s1 = skip_group(s1);
            s2 = s1 + 1; while (s2 < h1 && !is(s2, ";")) s2 = skip_group(s2);
            if (s1 >= h1 || s2 >= h1) return false;
            c0 = s1 + 1; c1 = s2;
        }
        struct Pop { Rewriter* r; bool on = false; ~Pop() { if (on) r->scopes.pop_back(); } } pop{this};
        if (isfor) {                                         // `for (int i = 0; ..`
            uint32_t q = h0 + 1; Sym b; bool td = false, ex = false;
            if (specs(q, b, td, ex)) {
                if (td || ex || b.ptr || b.dims || last_static || !is_name(q) || !is(q + 1, "=")) return false;
                for (uint32_t j = q + 2; j < s1; j = skip_group(j)) if (is(j, ",")) return false;
                b.local = true; scopes.emplace_back(); pop.on = true; define(tx(q), b);
            }
        }
        if (b1 - b0 > 400) return false;
        if (is(b0, "{")) { b0++; b1--; }
        if (b0 >= b1) return false;
        std::set<std::string> names;
        auto local = [&](uint32_t t) -> const Sym* {
            const Sym* y = is_name(t) ? find(tx(t)) : nullptr;
            return y && y->local && !y->vol && !y->is_typedef && !addr_taken.count(tx(t)) ? y : nullptr;
        };
        auto integer = [&](const Sym* y) { return y && !y->ptr && !y->dims && (y->k == K_I32 || y->k == K_U32 || y->k == K_I64 || y->k == K_U64); };
        auto pointer = [&](const Sym* y) { return y && y->ptr + y->dims == 1 && (y->dims == 0 || y->param) && y->k != K_NONE; };
        // ---- the steps, in the header and in the body ----
        struct P { uint32_t at; bool head; uint32_t a, b; };                        // where it is stepped; the tokens that go away
        std::map<std::string, P> ptrs;
        std::string cnt; bool cnt_down = false; uint32_t cnt_a = 0, cnt_b = 0;     // the counter, if its step is a statement of its own
        bool bad_step = false;
        // `x++`, `++x`, `x += 1`, `x = x + 1` (or down) at [a, b): the name, 0 if it is something else
        auto step = [&](uint32_t a, uint32_t b, bool& down) -> uint32_t {
            const uint32_t n = b - a;
            if (n == 2 && is_name(a) && (is(a + 1, "++") || is(a + 1, "--"))) { down = is(a + 1, "--"); return a; }
            if (n == 2 && is_name(a + 1) && (is(a, "++") || is(a, "--"))) { down = is(a, "--"); return a + 1; }
            if (n == 3 && is_name(a) && (is(a + 1, "+=") || is(a + 1, "-=")) && is(a + 2, "1")) { down = is(a + 1, "-="); return a; }
            if (n == 5 && is_name(a) && is(a + 1, "=") && tx(a + 2) == tx(a) && (is(a + 3, "+") || is(a + 3, "-")) && is(a + 4, "1")) { down = is(a + 3, "-"); return a; }
            return 0;
        };
        auto take = [&](uint32_t a, uint32_t b, bool head) {                       // a step: of a pointer, or of the counter
            bool down = false;
            const uint32_t t = step(a, b, down);
            if (!t) return false;
            const Sym* y = local(t); const std::string nm(tx(t));
            if (pointer(y)) { if (down || ptrs.count(nm)) bad_step = true; else ptrs[nm] = P{t, head, a, b}; return true; }
            if (integer(y) && cnt.empty()) { cnt = nm; cnt_down = down; cnt_a = a; cnt_b = b; return true; }
            return false;
        };
        if (isfor) for (uint32_t a = s2 + 1; a < h1;) {
            uint32_t e = a; while (e < h1 && !is(e, ",")) e = skip_group(e);
            if (!take(a, e, true)) return false;
            a = e + 1;
        }
        // statements of the body: simple ones only
        for (uint32_t a = b0; a < b1;) {
            if (T[a].c0 == '#' || is(a, ";") || T[a].kind == T_STR) return false;
            const bool plain = !(is(a, "if") || is(a, "{"));
            if (is(a, "for") || is(a, "while") || is(a, "do") || is(a, "switch") || is(a, "return") || is(a, "break") || is(a, "goto") || is(a, "continue") || is(a, "else") || is(a + 1, ":")) return false;
            const uint32_t e = skip_stmt(a);
            if (e > b1) return false;
            if (!(plain && is(e - 1, ";") && take(a, e - 1, false))) {
                bool cond = !plain;
                for (uint32_t t = a; t < e; t++) if (is(t, "?") || is(t, "&&") || is(t, "||")) cond = true;
                for (uint32_t t = a; t < e; t++) {
                    if (T[t].kind == T_STR || is(t, "break") || is(t, "goto") || is(t, "return") || is(t, "continue") || is(t, "for") || is(t, "while") || is(t, "do")) return false;
                    if (is(t, "--")) return false;
                    if (!is(t, "++")) continue;
                    // `*p++`, or nothing we know
                    const Sym* y = t > a + 1 ? local(t - 1) : nullptr;
                    if (cond || !pointer(y) || !is(t - 2, "*") || ptrs.count(std::string(tx(t - 1)))) return false;
                    for (uint32_t u = a; u < e; u++) if (u != t - 1 && T[u].kind == T_ID && tx(u) == tx(t - 1)) return false;
                    ptrs[std::string(tx(t - 1))] = P{t - 1, false, t, t + 1};
                }
            }
            a = e;
        }
        if (bad_step || ptrs.empty()) return false;
        // ---- how many passes ----
        const std::string id = std::to_string(T[i].off), K = "__gvk" + id, N_ = "__gvn" + id;
        std::string count, after;                            // the number of passes (long), and what the counter is behind the loop
        bool keep_i = false;                                 // the loop goes on counting with the source's own counter
        std::string bound;
        uint32_t cn = 0;                                     // the counter's token in the condition
        auto zero = [&](uint32_t t) { return is(t, "0"); };
        const uint32_t cl = c1 - c0;
        const bool pre = cl >= 2 && is(c0, "--"), post = cl >= 2 && is(c0 + 1, "--");
        if (isfor && !cnt.empty() && !cnt_down && cnt_a > s2 && cnt_a < h1 && tx(c0) == cnt && (is(c0 + 1, "<") || is(c0 + 1, "<=")) && cl >= 3) {
            keep_i = true;
            for (uint32_t t = c0 + 2; t < c1; t++) {
                if (T[t].kind == T_ID) { const Sym* y = local(t); if (!integer(y) || tx(t) == cnt || ptrs.count(std::string(tx(t)))) return false; names.insert(std::string(tx(t))); }
                else if (!(T[t].kind == T_NUM || is(t, "+") || is(t, "-") || is(t, "*") || is(t, "(") || is(t, ")") || is(t, "/"))) return false;
            }
        } else if (pre || post) {                            // `n--`, `n-- > 0`, `--n`, `--n > 0`, `--n >= 0`
            cn = pre ? c0 + 1 : c0;
            if (!cnt.empty() || isfor || !integer(local(cn))) return false;
            const bool gt = cl == 4 && is(c0 + 2, ">") && zero(c0 + 3), ge = cl == 4 && is(c0 + 2, ">=") && zero(c0 + 3), ne = cl == 2 || (cl == 4 && is(c0 + 2, "!=") && zero(c0 + 3));
            cnt = std::string(tx(cn));
            if (post && (gt || ne)) { count = isdo ? "(long)" + cnt + " + 1" : "(long)" + cnt; after = "-1"; }
            else if (pre && (gt || ne) && isdo) { count = "(long)" + cnt; after = "0"; }
            else if (pre && (gt || ne)) { count = "(long)" + cnt + " - 1"; after = "0"; }
            else if (pre && ge && isdo) { count = "(long)" + cnt + " + 1"; after = "-1"; }
            else if (pre && ge) { count = "(long)" + cnt; after = "-1"; }
            else return false;
            if (ge && kunsigned(find(cnt)->k)) return false;
        } else if (!cnt.empty() && cnt_down && tx(c0) == cnt && (cl == 1 || (cl == 3 && (is(c0 + 1, ">") || is(c0 + 1, "!=")) && zero(c0 + 2)))) {
            if (isdo) return false;
            count = "(long)" + cnt; after = "0";             // `n > 0` with `n--` in the header or the body
        } else if (cl == 3 && (is(c0 + 1, "<") || is(c0 + 1, "!=")) && ptrs.count(std::string(tx(c0))) && !isdo) {
            const Sym *a = local(c0), *b = local(c0 + 2);    // `p < end`
            if (!cnt.empty() || !pointer(a) || !pointer(b) || a->k != b->k || ptrs.count(std::string(tx(c0 + 2)))) return false;
            names.insert(std::string(tx(c0 + 2))); bound = std::string(tx(c0 + 2));
            count = "(long)(" + std::string(tx(c0 + 2)) + " - " + std::string(tx(c0)) + ")";
        } else return false;
        if (!cnt.empty()) names.insert(cnt);
        // ---- the body with subscripts ----
        std::string b;
        for (uint32_t t = b0; t < b1; t++) {
            bool gone = false;
            if (!cnt.empty() && cnt_a >= b0 && cnt_a < b1 && t >= cnt_a && t <= cnt_b) gone = true;      // (with its `;`)
            for (auto& p : ptrs) if (!p.second.head && p.second.a >= b0 && t >= p.second.a && t < p.second.b + (p.second.b > p.second.a + 1 ? 1 : 0)) gone = true;
            if (gone) continue;
            const std::string idx = keep_i ? cnt : K;
            auto sub = [&](uint32_t at, const std::string& more) {
                const P& p = ptrs[std::string(tx(at))];
                const bool behind = !p.head && at > p.at;
                return "__gvw" + id + std::string(tx(at)) + "[" + idx + (behind ? " + 1" : "") + more + "] ";
            };
            if (is(t, "*") && T[t + 1].kind == T_ID && ptrs.count(std::string(tx(t + 1))) && !is(t + 2, "[")) { b += sub(t + 1, ""); t++; continue; }
            if (is(t, "*") && is(t + 1, "(") && T[t + 2].kind == T_ID && ptrs.count(std::string(tx(t + 2))) && (is(t + 3, "+") || is(t + 3, "-")) && T[t + 4].kind == T_NUM && is(t + 5, ")")) {
                b += sub(t + 2, " " + std::string(tx(t + 3)) + " " + std::string(tx(t + 4))); t += 5; continue;
            }
            if (T[t].kind == T_ID && ptrs.count(std::string(tx(t))) && !(t > b0 && (is(t - 1, ".") || is(t - 1, "->")))) {
                if (!is(t + 1, "[")) return false;           // (the pointer itself is used)
                const uint32_t e = match_close(t + 1);
                for (uint32_t u = t + 2; u < e; u++) if (!(T[u].kind == T_NUM || (T[u].kind == T_ID && integer(local(u)) && (keep_i || tx(u) != cnt)) || is(u, "+") || is(u, "-") || is(u, "*"))) return false;
                b += sub(t, " + (" + text(t + 2, e) + ")"); t = e; continue;
            }
            if (!keep_i && !cnt.empty() && T[t].kind == T_ID && tx(t) == cnt) return false;
            if (!bound.empty() && T[t].kind == T_ID && tx(t) == bound) return false;
            // (the bound and the counter must stay as they are)
            if (T[t].kind == T_ID && names.count(std::string(tx(t))) && t + 1 < b1 && T[t + 1].kind == T_PUNCT && tx(t + 1).back() == '=' && !is(t + 1, "==") && !is(t + 1, "!=") && !is(t + 1, "<=") && !is(t + 1, ">=")) return false;
            b += std::string(tx(t)) + " ";
        }
        // ---- the text ----
        std::string g = "__builtin_gpucc_vec(" + std::to_string((int)VI_ISREG) + ",0,0,0,0,0", chk, set, back;
        for (auto& p : ptrs) {
            const Kind k = find(p.first)->k; const std::string w = "__gvw" + id + p.first;
            names.insert(p.first); chk += " && " + kcheck("*" + p.first, k);
            set += std::string(cname(k)) + "* " + w + " = (" + cname(k) + "*)" + p.first + (keep_i ? " - (long)" + cnt : "") + "; ";
            back += p.first + " = " + p.first + " + " + (keep_i ? "((long)" + cnt + " - __gvs" + id + ")" : N_) + "; ";
        }
        for (auto& n : names) { g += "," + n; const Sym* y = find(n); if (!y->ptr && !y->dims) chk += " && " + kcheck(n, y->k); }
        g += ")" + chk;
        out.inner = cnt.empty() ? ptrs.begin()->first : cnt;
        if (keep_i) {
            const std::string orig = "for (; " + text(s1 + 1, h1) + ") " + text(h1 + 1, t1);
            std::string t = "{ " + text(h0 + 1, s1) + "; if (" + g + ") { long __gvs" + id + " = (long)" + cnt + "; " + set;
            out.inner_rel = t.size();
            t += "for (; " + text(c0, c1) + "; " + cnt + "++) { " + b + "} " + back + "} else { " + orig + " } }";
            out.text = t;
        } else {
            std::string t = "{ ";
            if (isfor) t += text(h0 + 1, s1) + "; ";
            t += "if (" + g + " && " + count + " > 0) { long " + N_ + " = " + count + "; " + set;
            out.inner_rel = t.size();
            t += "for (long " + K + " = 0; " + K + " < " + N_ + "; " + K + "++) { " + b + "} " + back + (cnt.empty() ? std::string() : cnt + " = " + after + "; ") + "} else { ";
            t += isfor ? "for (; " + text(s1 + 1, h1) + ") " + text(h1 + 1, t1) : std::string(text(i, t1));
            out.text = t + " } }";
        }
        out.t0 = i; out.t1 = t1; out.inner_for_off = T[i].off; out.outer = ptrs.begin()->first; out.walk = true;
        out.what = std::to_string(ptrs.size()) + " stepped pointer(s) as subscripts";
        return true;
    }
    //     do { m = *--p; *p = e(m); } while (--n);      or      do { *--p = e; } while (--n);
    // becomes a counted loop over p[-n .. -1], which the second scan can make a vector loop. Every step reads and writes its
    // own element only, so the order does not matter; m ends with the value of the last step, the lowest element.
    bool countdown(uint32_t i, uint32_t fend, NestRep& out) {
        const uint32_t be = match_close(i + 1);
        if (be + 6 >= fend || !is(be + 1, "while") || !is(be + 2, "(") || !is(be + 3, "--") || !is_name(be + 4) || !is(be + 5, ")") || !is(be + 6, ";")) return false;
        auto scalar = [&](uint32_t t) -> const Sym* {
            const Sym* y = is_name(t) ? find(tx(t)) : nullptr;
            return y && y->local && !y->vol && !y->is_typedef && !y->dims && !addr_taken.count(tx(t)) ? y : nullptr;
        };
        const std::string_view n = tx(be + 4);
        const Sym* ns = scalar(be + 4);
        if (!ns || ns->ptr || (ns->k != K_I32 && ns->k != K_U32 && ns->k != K_I64 && ns->k != K_U64)) return false;
        uint32_t t = i + 2;
        std::string_view m, p;
        const Sym *ms = nullptr;
        if (is_name(t) && is(t + 1, "=") && is(t + 2, "*") && is(t + 3, "--") && is_name(t + 4) && is(t + 5, ";") && is(t + 6, "*") && tx(t + 7) == tx(t + 4) && is(t + 8, "=")) {
            m = tx(t); p = tx(t + 4); ms = scalar(t); t += 9;
            if (!ms || ms->ptr || ms->k == K_NONE) return false;
        } else if (is(t, "*") && is(t + 1, "--") && is_name(t + 2) && is(t + 3, "=")) { p = tx(t + 2); t += 4; }
        else return false;
        const Sym* ps = nullptr;
        for (uint32_t j = i + 2; j < t; j++) if (tx(j) == p) ps = scalar(j);
        if (!ps || ps->ptr != 1 || ps->k == K_NONE || m == n || p == n || p == m) return false;
        // e: local numbers and constants, no memory, no call, no side effect
        const uint32_t e0 = t;
        for (; t < be && !is(t, ";"); t++) {
            if (T[t].kind == T_STR || is(t, "++") || is(t, "--") || is(t, "[") || is(t, "->") || is(t, ".") || is(t, "&") || is(t, ",") || is(t, "{")) return false;
            if (T[t].kind == T_PUNCT && tx(t).back() == '=' && !is(t, "==") && !is(t, "!=") && !is(t, "<=") && !is(t, ">=")) return false;
            if (is(t, "*") && !(t > e0 && (T[t - 1].kind == T_NUM || (T[t - 1].kind == T_ID && !keyword(tx(t - 1)))))) return false;
            if (T[t].kind != T_ID || keyword(tx(t))) continue;
            const Sym* y = find(tx(t));
            if (!y || tx(t) == p || tx(t) == n) return false;
            if (!y->is_typedef && (!y->local || y->vol || y->ptr || y->dims || is(t + 1, "("))) return false;
        }
        if (t <= e0 || t != be - 1) return false;
        const std::string N_(n), P(p), M(m), id = std::to_string(T[i].off), q = "__gvq" + id, k = "__gvk" + id;
        std::string g = "__builtin_gpucc_vec(" + std::to_string((int)VI_ISREG) + ",0,0,0,0,0," + N_ + "," + P + (ms ? "," + M : std::string()) + ") && " + kcheck("*" + P, ps->k) + " && " + kcheck(N_, ns->k);
        if (ms) g += " && " + kcheck(M, ms->k);
        std::string b = "{ if (" + g + " && (long)" + N_ + " > 0) { long __gvn" + id + " = (long)" + N_ + "; " + cname(ps->k) + " *" + q + " = " + P + " - __gvn" + id + "; ";
        if (ms) b += M + " = " + q + "[0]; ";
        out.inner_rel = b.size();
        std::string e;
        for (uint32_t j = e0; j < t; j++) e += (ms && T[j].kind == T_ID && tx(j) == m ? "__gvm" + id : std::string(tx(j))) + " ";
        b += "for (long " + k + " = 0; " + k + " < __gvn" + id + "; " + k + "++) { ";
        if (ms) b += std::string(cname(ms->k)) + " __gvm" + id + " = " + q + "[" + k + "]; ";
        b += q + "[" + k + "] = " + e + "; } " + P + " = " + q + "; " + N_ + " = 0; } else " + std::string(text(i, be + 7)) + " }";
        out.t0 = i; out.t1 = be + 7; out.text = b; out.inner_for_off = T[i].off; out.inner = P; out.outer = N_; out.split = true;
        out.what = "counted instead of run down to zero";
        return true;
    }
    // A local number whose address is never taken.
    const Sym* plain_local(uint32_t t) const {
        const Sym* y = is_name(t) ? find(tx(t)) : nullptr;
        return y && y->local && !y->vol && !y->is_typedef && !y->ptr && !y->dims && !y->path && y->st < 0 && y->k != K_NONE && !addr_taken.count(tx(t)) ? y : nullptr;
    }
    // Is the name at token t written, stepped or declared there? (every doubt: yes)
    bool written_at(uint32_t t) const {
        if (is(t + 1, "++") || is(t + 1, "--") || is(t - 1, "++") || is(t - 1, "--") || is(t - 1, ".") || is(t - 1, "->")) return true;
        if (T[t + 1].kind == T_PUNCT && tx(t + 1).back() == '=' && !is(t + 1, "==") && !is(t + 1, "!=") && !is(t + 1, "<=") && !is(t + 1, ">=")) return true;
        if (T[t - 1].kind == T_ID || is(t + 1, "(") || (is(t + 1, ":") && (is(t - 1, ";") || is(t - 1, "{") || is(t - 1, "}")))) return true;     // `int x`, a call, a label
        if (is(t - 1, ",") && (is(t + 1, ",") || is(t + 1, ";") || is(t + 1, "["))) return true;                     // `int a, x;`
        if (is(t - 1, "*") && T[t - 2].kind == T_ID) { const Sym* y = find(tx(t - 2)); if (!y || y->is_typedef || keyword(tx(t - 2))) return true; }   // `int *x`
        return is(t - 1, "*") && (is(t - 2, "*") || is(t - 2, ","));
    }
    bool written_in(uint32_t a, uint32_t b, std::string_view nm) const {
        for (uint32_t t = a; t < b; t++) if (T[t].kind == T_ID && tx(t) == nm && written_at(t)) return true;
        return false;
    }
    // A sum over `counter * c`, other local integers and literals, at tokens [p, e): value = c * counter + something the loop does not change.
    struct Lin { bool ok = false, lit = false; long c = 0, v = 0; };
    Lin lin_expr(uint32_t& p, uint32_t e, const std::string& ctr, const std::map<std::string, std::pair<long, bool>>& known, bool wide, std::set<std::string>& names, int depth = 0) const {
        Lin s; bool first = true;
        while (depth < 20) {
            int sign = 1;
            if (!first) { if (p < e && (is(p, "+") || is(p, "-"))) sign = is(p++, "-") ? -1 : 1; else { s.ok = true; return s; } }
            else if (p < e && is(p, "-")) { sign = -1; p++; }
            Lin t; bool f1 = true;
            while (true) {
                Lin x;
                if (p >= e) return Lin();
                if (is(p, "(")) { p++; x = lin_expr(p, e, ctr, known, wide, names, depth + 1); if (!x.ok || p >= e || !is(p, ")")) return Lin(); p++; }
                else if (T[p].kind == T_NUM) {
                    const std::string n(tx(p));
                    if (n.size() > 9 || (n.size() > 1 && n[0] == '0')) return Lin();
                    for (char ch : n) if (ch < '0' || ch > '9') return Lin();
                    x.lit = true; x.v = strtol(n.c_str(), nullptr, 10); p++;
                } else if (is(p, ctr.c_str())) { x.c = 1; p++; }          // (its type is the caller's business)
                else if (auto k = T[p].kind == T_ID ? known.find(std::string(tx(p))) : known.end(); k != known.end()) {
                    if (k->second.second && !wide) return Lin();
                    x.c = k->second.first; p++;
                } else if (const Sym* y = plain_local(p)) {
                    if (!kint(y->k) || y->k == K_U32 || y->k == K_U64 || (ksize(y->k) == 8 && !wide)) return Lin();
                    names.insert(std::string(tx(p++)));
                } else return Lin();
                if (f1) t = x;
                else if (t.lit && x.lit) { t.v *= x.v; if (t.v > 0x7fffffffL) return Lin(); }
                else if (t.c == 0 && x.c == 0) t.lit = false;
                else if (t.lit) { t.c = x.c * t.v; t.lit = false; }
                else if (x.lit) t.c = t.c * x.v;
                else return Lin();                                        // the counter times a variable
                if (t.c > 4096 || t.c < -4096) return Lin();
                f1 = false;
                if (p < e && is(p, "*")) { p++; continue; }
                break;
            }
            s.c += sign * t.c; s.v += sign * t.v; s.lit = (first || s.lit) && t.lit;
            if (s.v > 0x7fffffffL || s.v < -0x7fffffffL) return Lin();
            first = false;
        }
        return Lin();
    }
    //     for (i = a; i < b; i++) { k = i + n * j; x[k] = y[k + 1] * z[k - n]; }
    // k is a name for a linear function of the counter: every use becomes `i + B`, where B = k - i is computed once in front of the loop. The
    // second scan then sees subscripts that are linear in the counter. A k that lives on gets its last value behind the loop.
    bool index_temps(uint32_t i, uint32_t fe, NestRep& out) {
        Hdr h;
        if (!header(i, fe, h) || h.down || kunsigned(h.vs.k) || !is(h.rp + 1, "{") || fe - h.rp > 3000) return false;
        const uint32_t b0 = h.rp + 2, b1 = fe - 1;
        const std::string id = std::to_string(T[i].off), I = h.var;
        if (addr_taken.count(h.var)) return false;
        struct D { std::string name, base; Kind k; bool outer; long c; uint32_t a, e, e0; };
        std::vector<D> ds; std::map<std::string, std::pair<long, bool>> known;   // (.second: 64 bits)
        std::set<std::string> names;
        for (uint32_t a = b0; a < b1; a = skip_stmt(a)) {
            uint32_t q = a; Sym b; bool td = false, ex = false, decl_here = false;
            if (specs(q, b, td, ex)) { if (td || ex || last_static || b.vol || b.ptr || b.dims) continue; decl_here = true; } else q = a;
            if (!is_name(q) || !is(q + 1, "=")) continue;
            const uint32_t e = skip_stmt(a) - 1;
            if (e <= q + 2 || !is(e, ";")) continue;
            const std::string nm(tx(q));
            const Sym* y = decl_here ? &b : plain_local(q);
            if (!y || (y->k != K_I32 && y->k != K_I64) || nm == I || known.count(nm) || addr_taken.count(tx(q))) continue;
            if (y->k == K_I32 && h.vs.k != K_I32) continue;
            uint32_t p = q + 2; std::set<std::string> nn;
            const Lin l = lin_expr(p, e, I, known, y->k == K_I64, nn);
            if (!l.ok || p != e || l.c == 0 || nn.count(nm)) continue;
            // written nowhere else in the loop, and not used before this statement
            bool ok = true, used = false; int depth = 0;
            for (uint32_t t = b0; t < b1 && ok; t++) if (is(t, "[")) depth++; else if (is(t, "]")) depth--; else if (t != q && T[t].kind == T_ID && tx(t) == nm) { if (t < a || written_at(t)) ok = false; else used |= depth > 0; }
            if (!ok || !used) continue;
            names.insert(nn.begin(), nn.end());
            known[nm] = {l.c, y->k == K_I64};
            ds.push_back({nm, "__gvb" + id + "_" + std::to_string(ds.size()), y->k, !decl_here, l.c, a, e + 1, q + 2});
        }
        if (ds.empty()) return false;
        for (uint32_t t = b0; t < b1; t++) {
            if (T[t].c0 == '#' || is(t, "for") || is(t, "while") || is(t, "do") || is(t, "goto") || is(t, "return") || is(t, "asm") || is(t, "__asm__")) return false;
            if (T[t].kind == T_ID && (tx(t) == h.var || names.count(std::string(tx(t)))) && written_at(t)) return false;
        }
        for (uint32_t t = h.c0 + 2; t < h.s2; t++) {                      // the bound is evaluated once more
            if (is(t, "++") || is(t, "--") || (is(t, "(") && T[t - 1].kind == T_ID) || (T[t].kind == T_ID && (tx(t) == h.var || known.count(std::string(tx(t)))))) return false;
            if (T[t].kind == T_PUNCT && tx(t).back() == '=') return false;
        }
        for (uint32_t t = h.start0; t < h.s1; t++) if (T[t].kind == T_ID && tx(t) == h.var) return false;
        auto use = [&](const D& d) { return "(" + (d.c == 1 ? I : I + " * " + (d.c < 0 ? "(" + std::to_string(d.c) + ")" : std::to_string(d.c))) + " + " + d.base + ")"; };
        auto find_d = [&](uint32_t t) -> const D* { if (T[t].kind == T_ID) for (auto& d : ds) if (tx(t) == d.name) return &d; return nullptr; };
        // (as a number it keeps its type)
        auto sub = [&](uint32_t a, uint32_t e, int depth) {
            std::string o;
            for (uint32_t t = a; t < e; t++) {
                if (is(t, "[")) depth++; else if (is(t, "]")) depth--;
                const D* d = find_d(t);
                o += !d ? std::string(tx(t)) : depth > 0 ? use(*d) : std::string("((") + cname(d->k) + ")" + use(*d) + ")";
                o += s.substr(tok_end(t), tok_off(t + 1) - tok_end(t));         // (spaces as in the source: loop() compares addresses as text)
            }
            return o;
        };
        const std::string type = cname(h.vs.k), cond = text(h.c0, h.s2), step = text(h.s2 + 1, h.rp);
        const bool lit0 = h.s1 == h.start0 + 1 && T[h.start0].kind == T_NUM;
        const std::string again = I + " = " + (lit0 ? std::string(tx(h.start0)) : "__gvs" + id);
        std::string g = "__builtin_gpucc_vec(" + std::to_string((int)VI_ISREG) + ",0,0,0,0,0," + I, kinds = kcheck(I, h.vs.k), base, last;
        for (auto& n : names) { g += "," + n; kinds += " && " + kcheck(n, find(n)->k); }
        for (auto& d : ds) {
            if (d.outer) { g += "," + d.name; kinds += " && " + kcheck(d.name, d.k); last += d.name + " = (" + cname(d.k) + ")(" + std::to_string(d.c) + " * ((long)" + I + " - 1) + " + d.base + "); "; }
            base += "long " + d.base + " = (long)(" + sub(d.e0, d.e - 1, 0) + ") - " + std::to_string(d.c) + " * (long)" + I + "; ";
        }
        std::string b = "{ " + (h.declared ? std::string(text(h.lp + 1, h.var_tok)) + " " : std::string()) + I + " = " + text(h.start0, h.s1) + "; ";
        if (!lit0) b += type + " __gvs" + id + " = " + I + "; ";
        b += "if (" + g + ") && " + kinds + " && " + cond + ") { " + base;
        out.inner_rel = b.size();
        b += "for (" + again + "; " + cond + "; " + step + ") { ";
        uint32_t at = b0;
        for (auto& d : ds) { b += sub(at, d.a, 0); at = d.e; }
        b += sub(at, b1, 0) + "} " + last + "} else for (; " + cond + "; " + step + ") " + text(h.rp + 1, fe) + " }";
        out.t0 = i; out.t1 = fe; out.text = b; out.inner_for_off = T[i].off; out.inner = I; out.outer = ds[0].name; out.walk = true;
        out.what = std::to_string(ds.size()) + " index temporar" + (ds.size() == 1 ? "y" : "ies") + " as subscripts";
        return true;
    }
    //     for (i = n - 1; i >= 0; i--) y[i] += x[i];
    // When the steps do not depend on each other their order is free. The new loop runs upwards over the same elements; loop() writes only its vectors, for a
    // whole number of them at the upper end, and only behind its guard (`rev` there). The source's own loop does the elements below, or all of them.
    bool upwards(uint32_t i, uint32_t fe, NestRep& out) {
        Hdr h;
        if (!header(i, fe, h) || !h.down || (h.vs.k != K_I32 && h.vs.k != K_I64) || addr_taken.count(h.var) || fe - h.rp > 3000) return false;
        const uint32_t b0 = h.rp + 1;
        uint32_t p = h.c0 + 2; std::set<std::string> names;
        const Lin l = lin_expr(p, h.s2, h.var, {}, h.vs.k == K_I64, names);
        if (!l.ok || p != h.s2 || l.c != 0) return false;
        bool sub = false; int depth = 0;
        for (uint32_t t = b0; t < fe; t++) {
            if (T[t].c0 == '#' || is(t, "for") || is(t, "while") || is(t, "do") || is(t, "goto") || is(t, "return") || is(t, "break") || is(t, "asm") || is(t, "__asm__")) return false;
            if (is(t, "[")) depth++; else if (is(t, "]")) depth--;
            if (T[t].kind != T_ID) continue;
            if (tx(t) == h.var) sub |= depth > 0;
            if ((tx(t) == h.var || names.count(std::string(tx(t)))) && written_at(t)) return false;
        }
        if (!sub) return false;
        // `a[i] = a[i - k]` moves a row up inside one array: the ranges overlap whenever it runs, no vector loop would ever be entered
        for (uint32_t t = b0; t < fe; t++) {
            if (!is_name(t) || !is(t + 1, "[")) continue;
            const uint32_t e = skip_group(t + 1);
            if (e >= fe || T[e].kind != T_PUNCT || (tx(e).back() != '=' && !is(e, "++") && !is(e, "--")) || is(e, "==") || is(e, "!=") || is(e, "<=") || is(e, ">=")) continue;
            for (uint32_t u = b0; u < fe; u++) if (u != t && T[u].kind == T_ID && tx(u) == tx(t) && is(u + 1, "[") && text(u + 1, skip_group(u + 1)) != text(t + 1, e)) return false;
        }
        for (uint32_t t = h.start0; t < h.s1; t++) if (T[t].kind == T_ID && tx(t) == h.var) return false;
        const std::string id = std::to_string(T[i].off), I = h.var, r = "__gvr" + id, type = cname(h.vs.k);
        std::string g = "__builtin_gpucc_vec(" + std::to_string((int)VI_ISREG) + ",0,0,0,0,0," + I, kinds = kcheck(I, h.vs.k);
        for (auto& n : names) { g += "," + n; kinds += " && " + kcheck(n, find(n)->k); }
        const std::string cond = text(h.c0, h.s2);
        std::string b = "{ " + (h.declared ? std::string(text(h.lp + 1, h.var_tok)) + " " : std::string()) + I + " = " + text(h.start0, h.s1) + "; if (" + g + ") && " + kinds + " && " + cond + ") { long __gvl" + id +
                        " = (long)" + I + " + 1; " + type + " __gvh" + id + " = " + I + "; ";
        out.inner_rel = b.size();
        b += "for (" + type + " " + r + " = (" + text(h.c0 + 2, h.s2) + ")" + (h.incl ? "" : " + 1") + "; " + r + " <= __gvh" + id + "; " + r + "++) ";
        for (uint32_t t = b0; t < fe; t++) { b += T[t].kind == T_ID && tx(t) == h.var ? r : std::string(tx(t)); b += s.substr(tok_end(t), tok_off(t + 1) - tok_end(t)); }
        b += " " + I + " = (" + type + ")(__gvl" + id + " - 1); } for (; " + cond + "; " + text(h.s2 + 1, h.rp) + ") " + text(b0, fe) + " }";
        out.t0 = i; out.t1 = fe; out.text = b; out.inner_for_off = T[i].off; out.inner = I; out.outer = I; out.walk = true;
        out.what = "from the lowest element up";
        return true;
    }
    // `for (i = a; i < n; i += s) ..`, `for (..; i++) y[i * s] = ..` with s a local number: in most calls s is 1. `if (s == 1)` the loop with 1 in its place,
    // which has elements next to each other, `else` the loop as it was.
    // `r[0] = a[0] * s + b[0]; r[1] = a[1] * s + b[1]; ..`, 4, 8, .. statements that differ in the numbers of last subscripts only, which go up by one: a loop of
    // constant count, which becomes vectors like any other. Taken back when that needs a question about overlap: it would cost what the vector saves.
    bool reroll(uint32_t i, uint32_t fend, NestRep& out) const {
        uint32_t e = i + 1;
        while (e < fend && e - i < 160 && !is(e, ";") && !is(e, "{") && !is(e, "}")) e++;
        const uint32_t len = e + 1 - i;
        if (!is(e, ";") || len < 10 || (uint64_t)i + 4ull * len > fend) return false;
        for (uint32_t k = 1; k < 4; k++) if (T[i + k * len].kind != T_ID || tx(i + k * len) != tx(i) || !is(i + k * len + len - 1, ";")) return false;
        auto num = [&](uint32_t t) { const std::string_view v = tx(t); if (T[t].kind != T_NUM || v.size() > 6 || (v.size() > 1 && v[0] == '0')) return -1l; long x = 0; for (char c : v) { if (c < '0' || c > '9') return -1l; x = x * 10 + (c - '0'); } return x; };
        std::vector<uint32_t> up;                   // places of the numbers that go up
        uint32_t eq = 0; int ops = 0, loads = 0;
        for (uint32_t j = 0; j < len; j++) {
            const uint32_t t = i + j;
            if (is(t, "++") || is(t, "--") || T[t].kind == T_STR || (T[t].kind == T_PUNCT && assign_op(t) && eq)) return false;
            if (T[t].kind == T_ID && is(t + 1, "(")) return false;
            if (T[t].kind == T_PUNCT && assign_op(t)) { eq = j; ops += !is(t, "="); }
            if (eq && j > eq && (is(t, "+") || is(t, "-") || is(t, "*") || is(t, "/")) && !is(t - 1, "[")) ops++;
            if (tx(t) == tx(t + len)) { for (uint32_t k = 2; k < 4; k++) if (tx(t) != tx(t + k * len)) return false; continue; }
            const long c = num(t);
            if (c < 0 || !is(t - 1, "[") || !is(t + 1, "]") || is(t + 2, "[")) return false;
            for (uint32_t k = 1; k < 4; k++) if (num(t + k * len) != c + (long)k) return false;
            up.push_back(j); loads += eq != 0;
        }
        if (!eq || up.empty() || up[0] > eq || !loads || !ops) return false;
        uint32_t n = 4;
        for (; n < 16 && (uint64_t)i + (n + 1ull) * len <= fend; n++) {
            bool same = true; size_t u = 0;
            for (uint32_t j = 0; j < len && same; j++) {
                if (u < up.size() && up[u] == j) { same = num(i + n * len + j) == num(i + j) + (long)n; u++; } else same = tx(i + n * len + j) == tx(i + j);
            }
            if (!same) break;
        }
        n &= ~3u;
        const std::string v = "__gvk" + std::to_string(T[i].off);
        std::string b = "{ ";
        out.inner_rel = b.size();
        b += "for (int " + v + " = 0; " + v + " < " + std::to_string(n) + "; " + v + "++) ";
        size_t u = 0;
        for (uint32_t j = 0; j < len; j++) {
            const uint32_t t = i + j;
            if (u < up.size() && up[u] == j) { const long c = num(t); b += c ? v + " + " + std::to_string(c) : v; u++; } else b += std::string(tx(t));
            if (T[t].kind == T_ID && T[t + 1].kind != T_PUNCT) b += ' ';
            else b += s.substr(tok_end(t), tok_off(t + 1) - tok_end(t)).find('\n') == std::string::npos ? std::string(s.substr(tok_end(t), tok_off(t + 1) - tok_end(t))) : std::string(" ");
        }
        b += " }";
        out.t0 = i; out.t1 = i + n * len; out.text = b; out.inner_for_off = T[i].off; out.inner = v; out.outer = v; out.walk = true; out.free = true;
        out.what = std::to_string(n) + " statements alike";
        return true;
    }
    bool assign_op(uint32_t t) const { return tx(t).back() == '=' && !is(t, "==") && !is(t, "!=") && !is(t, "<=") && !is(t, ">="); }
    bool unit_step(uint32_t i, uint32_t fe, NestRep& out) {
        if (!is(i + 1, "(") || fe - i > 1500) return false;
        const uint32_t lp = i + 1, rp = match_close(lp);
        uint32_t s1 = lp + 1; while (s1 < rp && !is(s1, ";")) s1 = skip_group(s1);
        uint32_t s2 = s1 + 1; while (s2 < rp && !is(s2, ";")) s2 = skip_group(s2);
        if (rp >= fe || s2 >= rp || !is_name(s1 + 1) || !(is(s1 + 2, "<") || is(s1 + 2, "<="))) return false;
        const std::string v(tx(s1 + 1));
        std::string u;
        const bool step = rp == s2 + 4 && tx(s2 + 1) == v && is(s2 + 2, "+=") && is_name(s2 + 3);
        if (step) u = std::string(tx(s2 + 3));
        else for (uint32_t t = rp + 1; t + 2 < fe && u.empty(); t++) if (is(t + 1, "*") && is_name(t) && is_name(t + 2) && !is(t - 1, ".") && !is(t - 1, "->") && !is(t + 3, ".") && !is(t + 3, "->") && !is(t + 3, "[") && !is(t + 3, "("))
            { if (tx(t) == v) u = std::string(tx(t + 2)); else if (tx(t + 2) == v) u = std::string(tx(t)); }
        if (u.empty() || u == v) return false;
        const Sym* sy = find(u);
        if (!sy || !sy->local || sy->vol || sy->is_typedef || sy->ptr || sy->dims || ksize(sy->k) < 4 || !kint(sy->k) || addr_taken.count(u)) return false;
        bool sub = false; int depth = 0;
        for (uint32_t t = lp + 1; t < fe; t++) {
            if (T[t].c0 == '#' || (t > rp && (is(t, "for") || is(t, "while") || is(t, "do") || is(t, "goto") || is(t, "return") || is(t, "break") || is(t, "continue") || is(t, "asm") || is(t, "__asm__")))) return false;
            if (is(t, "[")) depth++; else if (is(t, "]")) depth--;
            if (T[t].kind != T_ID) continue;
            if (tx(t) == v) { sub |= depth > 0; if (t > rp && written_at(t)) return false; }
            if (tx(t) == u && !is(t - 1, ".") && !is(t - 1, "->") && ((written_at(t) && !(is(t - 1, "*") && tx(t - 2) == v)) || t <= lp + 2)) return false;
        }
        if (!sub) return false;
        auto one = [&](uint32_t a, uint32_t b) {
            std::string r;
            for (uint32_t t = a; t < b; t++) {
                const bool member = is(t - 1, ".") || is(t - 1, "->");
                uint32_t e = t; std::string w(tx(t));
                if (T[t].kind == T_ID && !member && is(t + 1, "*") && t + 2 < b && tx(t) == v && tx(t + 2) == u) e = t + 2;
                else if (T[t].kind == T_ID && !member && is(t + 1, "*") && t + 2 < b && tx(t) == u && tx(t + 2) == v && (is(t - 1, "[") || is(t - 1, "(") || is(t - 1, "+"))) { e = t + 2; w = v; }
                else if (T[t].kind == T_ID && !member && tx(t) == u) w = "1";
                r += w; r += s.substr(tok_end(e), tok_off(e + 1) - tok_end(e)); t = e;
            }
            return r;
        };
        std::string b = "{ if (" + u + " == 1) { ";
        out.inner_rel = b.size();
        b += "for (" + text(lp + 1, s1) + "; " + one(s1 + 1, s2) + "; " + v + "++) " + one(rp + 1, fe) + " } else " + text(i, fe) + " }";
        out.t0 = i; out.t1 = fe; out.text = b; out.inner_for_off = T[i].off; out.inner = v; out.outer = v; out.walk = true;
        out.what = "on its own for " + u + " == 1";
        return true;
    }
    bool split(uint32_t i, uint32_t fe, NestRep& out) {
        Hdr h;
        if (!header(i, fe, h) || h.incl || h.down) return false;
        std::set<std::string> names;
        auto plain = [&](uint32_t t) {      // a literal, or a signed local whose address is never taken
            if (T[t].kind == T_NUM) return tx(t).find_first_not_of("0123456789") == std::string_view::npos;   // (no suffix)
            const Sym* sy = is_name(t) ? find(tx(t)) : nullptr;
            if (!sy || !sy->local || sy->vol || sy->ptr || sy->dims || sy->k != h.vs.k || addr_taken.count(tx(t)) || tx(t) == h.var) return false;
            names.insert(std::string(tx(t)));
            return true;
        };
        if ((h.vs.k != K_I32 && h.vs.k != K_I64) || addr_taken.count(h.var)) return false;
        if (h.s2 != h.c0 + 3 || !plain(h.c0 + 2)) return false;                       // B: one token
        if (h.s1 == h.start0 + 3) { if (!is(h.start0 + 1, "+") || T[h.start0 + 2].kind != T_NUM) return false; }
        else if (h.s1 != h.start0 + 1) return false;                                   // S: one token, or name + literal
        if (!plain(h.start0)) return false;
        uint32_t b0 = h.rp + 1, b1 = fe;
        // the body: no jump, loop, label, declaration that outlives it, or call; it assigns no plain name
        std::string K;
        uint32_t d0 = 0, d1 = 0;
        std::string_view arr;
        for (uint32_t t = b0; t < b1; t++) {
            if (T[t].kind == T_STR) return false;
            if (T[t].kind != T_ID) {
                if (is(t, "++") || is(t, "--")) return false;
                if (is(t, "=") || (T[t].len >= 2 && tx(t).back() == '=' && !is(t, "==") && !is(t, "<=") && !is(t, ">=") && !is(t, "!="))) {
                    if (t == b0 || !is(t - 1, "]")) return false;                      // (stores to array elements only)
                    uint32_t m = t - 1;                                                // the last subscript
                    int dep = 0;
                    for (;; m--) { if (is(m, "]")) dep++; else if (is(m, "[") && --dep == 0) break; if (m <= b0) return false; }
                    if (m + 2 == t - 1 && tx(m + 1) == h.var) {
                        uint32_t a = m;                                                // its array name
                        while (a > b0 && is(a - 1, "]")) { int dd = 0; for (a--;; a--) { if (is(a, "]")) dd++; else if (is(a, "[") && --dd == 0) break; if (a <= b0) return false; } }
                        if (a <= b0 || !is_name(a - 1)) return false;
                        if (arr.empty()) { arr = tx(a - 1); d0 = a; d1 = m; }
                    }
                }
                continue;
            }
            const std::string_view v = tx(t);
            if (v == "break" || v == "continue" || v == "goto" || v == "return" || v == "for" || v == "while" || v == "do" || v == "switch" || v == "case" || v == "default") return false;
            if (!keyword(v) && is(t + 1, "(")) return false;
            if (is(t + 1, ":") && (t == b0 || is(t - 1, "{") || is(t - 1, "}") || is(t - 1, ";"))) return false;   // a label
        }
        if (arr.empty()) return false;
        for (uint32_t t = b0; t + 1 < b1 && K.empty(); t++) {                         // the same row with a fixed name last
            if (tx(t) != arr || T[t].kind != T_ID || (t > b0 && (is(t - 1, ".") || is(t - 1, "->")))) continue;
            const uint32_t n = d1 - d0;
            bool same = t + 1 + n + 2 < b1;
            for (uint32_t x = 0; x < n && same; x++) same = tx(t + 1 + x) == tx(d0 + x);
            const uint32_t q = t + 1 + n;
            if (same && is(q, "[") && is(q + 2, "]") && !is(q + 3, "[") && T[q + 1].kind == T_ID && tx(q + 1) != h.var && plain(q + 1)) K = std::string(tx(q + 1));
        }
        if (K.empty()) return false;
        const std::string S = text(h.start0, h.s1), B = text(h.c0 + 2, h.s2), body = text(b0, b1);
        if (B == K || (h.s1 == h.start0 + 3 && tx(h.start0) == K)) return false;       // (the element is outside already)
        if (!h.declared) names.insert(h.var);
        std::string g = "__builtin_gpucc_vec(" + std::to_string((int)VI_ISREG) + ",0,0,0,0,0";
        for (auto& nm : names) g += "," + nm;
        const std::string ty = text(h.lp + 1, h.var_tok), v = h.var, inc = "; " + v + "++) ";
        std::string t = "{ if (" + g + ") && " + S + " <= " + K + " && " + K + " < " + B + ") { ";
        out.inner_rel = t.size();
        t += "for (" + ty + " " + v + " = " + S + "; " + v + " < " + K + inc + body + " { " + ty + " " + v + " = " + K + "; " + body + " } ";
        t += "for (" + ty + " " + v + " = " + K + " + 1; " + v + " < " + B + inc + body + " } else { " + text(i, fe) + " } }";
        out.t0 = i; out.t1 = fe; out.text = t; out.inner_for_off = T[i].off; out.inner = v; out.outer = K; out.split = true;
        out.what = "split at " + v + " == " + K;
        return true;
    }
    // One byte range per distinct reference of the nest (`decls`), and the test that no assigned one meets another (`ov`); in_mem: names in memory that the
    // nest reads. (J0, JL: first and last outer count; Klo, Khi: smallest and largest inner count)
    void nest_ranges(const std::string& id, const std::string& J0, const std::string& JL, const std::string& Klo, const std::string& Khi, const std::vector<std::string>& in_mem,
                     std::string& decls, std::string& ov, int& n_tests) const {
        std::vector<std::string> texts; std::vector<bool> stored;
        for (auto& r : nrefs) {
            if (r.row && (r.use & 2) && (r.use & 8)) continue;   // (one range per row, see outer_sum())
            size_t x = 0;
            while (x < texts.size() && texts[x] != r.text) x++;
            if (x == texts.size()) {
                texts.push_back(r.text); stored.push_back(false);
                decls += "char* __gvL" + id + "_" + std::to_string(x) + " = (char*)&" + nest_subst(r.t0, r.t1, J0, Klo) + "; " +
                         "char* __gvH" + id + "_" + std::to_string(x) + " = (char*)(&" + nest_subst(r.t0, r.t1, JL, Khi) + " + 1); ";
                if (r.use & 16) {
                    // a factor may be negative: the lowest and the highest of the four corners
                    const std::string L = "__gvL" + id + "_" + std::to_string(x), H = "__gvH" + id + "_" + std::to_string(x), C = "__gvK" + id + "_" + std::to_string(x);
                    const std::string sz = std::to_string(ksize(r.sym.k));
                    decls += "if (" + L + " > " + H + " - " + sz + ") { char* " + C + " = " + L + "; " + L + " = " + H + " - " + sz + "; " + H + " = " + C + " + " + sz + "; } ";
                    for (int q = 0; q < 2; q++)
                        decls += "{ char* " + C + " = (char*)&" + nest_subst(r.t0, r.t1, q ? JL : J0, q ? Klo : Khi) + "; if (" + C + " < " + L + ") " + L + " = " + C + "; if (" + C + " + " + sz + " > " + H + ") " + H + " = " + C + " + " + sz + "; } ";
                }
            }
            if (r.stored) stored[x] = true;
        }
        for (size_t w = 0; w < texts.size(); w++) {
            if (!stored[w]) continue;
            for (size_t r = 0; r < texts.size(); r++) {
                if (r == w || (stored[r] && r < w)) continue;
                const std::string a = "__gvL" + id + "_" + std::to_string(w), ah = "__gvH" + id + "_" + std::to_string(w);
                const std::string b = "__gvL" + id + "_" + std::to_string(r), bh = "__gvH" + id + "_" + std::to_string(r);
                if (!ov.empty()) ov += " && ";
                ov += "(" + ah + " <= " + b + " || " + bh + " <= " + a + ")";
                n_tests++;
            }
            for (auto& nm : in_mem) {
                if (!ov.empty()) ov += " && ";
                ov += "(__gvH" + id + "_" + std::to_string(w) + " <= (char*)&" + nm + " || (char*)(&" + nm + " + 1) <= __gvL" + id + "_" + std::to_string(w) + ")";
                n_tests++;
            }
        }
    }
    // ---------- a sum inside, vectors over the loop around it ----------
    //     for (j ...) { s = 0;  for (k ...) s += a[i][k] * b[k][j];  c[i][j] = s; }
    // A floating-point sum may not be reordered, so the inner loop cannot be a vector loop. The loop around it can: one lane per j, and in every
    // lane the additions happen in the order of the source. Everything an instance j assigns (the scalars it sets before it reads them, and array elements
    // selected by j alone) is a vector register for the whole instance, called a slot below; the elements are stored at its end. The premise is that of nest():
    // instances are independent, by the same conditions and the same test at run time. What is read through row pointers (`b[k]` with `float **b`)
    // is tested row by row, and the row pointers themselves must be out of reach of the stores too. Nothing is stored before all tests are done.
    // Passes of two vectors, one and a half; everything when a test fails is the nest as written. So is what is left, which goes on at the j reached, when an
    // assigned element is read before it is set (`c[i][j] += ..`). Otherwise an instance done twice stores the same again: nothing it reads is stored by any. Then
    // the last pass starts so far back that it ends with the last j (GPUCC_VECTOR_LAP, as for single loops): the widest one that fits into all passes
    // and is more than half full.
    int outer_class = 0;        // 32, 64: integers of that size; -32, -64: floating point
    static int kclass(Kind k) { return k == K_F32 ? -32 : k == K_F64 ? -64 : k == K_I32 || k == K_U32 ? 32 : k == K_I64 || k == K_U64 ? 64 : 0; }
    Kind outer_kind(int n) const {                 // the type C gives the value (binary operations carry none in a nest)
        const Node& nd = N[n];
        return nd.op == Node::NEG ? kpromote(outer_kind(nd.a)) : nd.op == Node::ADD || nd.op == Node::SUB || nd.op == Node::MUL || nd.op == Node::DIV ? kcommon(outer_kind(nd.a), outer_kind(nd.b)) : nd.k;
    }
    bool outer_counts(int n, int which) const { return n >= 0 && ((N[n].op == Node::LOOPVAR && N[n].ref == which) || (N[n].op != Node::REF && (outer_counts(N[n].a, which) || outer_counts(N[n].b, which)))); }
    // `int` arithmetic on the counters among floating-point values: `1.0 / ((i + j) * (i + j + 1) / 2 + i + 1)`. Lanes of 32 bits, converted as a whole.
    bool outer_int_ok(int n) const {
        const Node& nd = N[n];
        switch (nd.op) {
            case Node::LOOPVAR: case Node::LIT: case Node::SCAL: return nd.k == K_I32;
            case Node::NEG: return outer_int_ok(nd.a);
            case Node::ADD: case Node::SUB: case Node::MUL: return outer_int_ok(nd.a) && outer_int_ok(nd.b);
            case Node::DIV: { const Node& d = N[nd.b]; return outer_int_ok(nd.a) && d.op == Node::LIT && d.k == K_I32 && d.ival >= 2 && d.ival <= (1u << 30) && !(d.ival & (d.ival - 1)); }
            default: return false;
        }
    }
    bool outer_is_int(int n) const { return outer_class < 0 && (outer_counts(n, 0) || outer_counts(n, 1)) && outer_int_ok(n); }
    // Can the value be computed in lanes of outer_class, every operation in the type C gives it?
    bool outer_ok(int n) const {
        const Node& nd = N[n];
        if (outer_is_int(n)) return true;
        if (outer_class < 0 && nd.op != Node::LIT && kint(outer_kind(n))) return false;       // (`1 / (i + 1)` is an integer)
        switch (nd.op) {
            case Node::LOOPVAR: return outer_class == 32;
            case Node::LIT: return kclass(nd.k) == outer_class || (nd.k == K_I32 && nd.ival < (1u << 24));
            case Node::SCAL: return kclass(nd.k) == outer_class || (outer_class == 32 && ksize(nd.k) < 4);
            case Node::REF: {
                const NRef& r = nrefs[nd.ref];
                if ((r.use & 4) || (r.use & 64)) return false;             // (not consecutive elements; unsigned subscripts may wrap)
                return kclass(nd.k) == outer_class || (outer_class == 32 && ksize(nd.k) < 4);
            }
            case Node::CAST: return kclass(nd.k) == outer_class && N[nd.a].op != Node::LIT && outer_ok(nd.a) && (outer_class > 0 || kclass(N[nd.a].k) == outer_class || N[nd.a].op != Node::SCAL);
            case Node::NEG: return !(N[nd.a].op == Node::LIT && outer_class < 0 && kint(N[nd.a].k)) && outer_ok(nd.a);
            case Node::ADD: case Node::SUB: case Node::MUL: case Node::DIV:
                if (nd.op == Node::MUL && outer_class == 64) return false;
                if (nd.op == Node::DIV && outer_class > 0) return false;
                if (N[nd.a].op == Node::LIT && N[nd.b].op == Node::LIT) return false;      // (`1 / 2` is an integer, `1u - 2` unsigned)
                return outer_ok(nd.a) && outer_ok(nd.b);
            default: return false;
        }
    }
    struct Outer { int w, l, c; std::map<std::string, int> inv, once; std::vector<std::vector<int>> slot; std::vector<std::string> sname;
                   std::vector<int> lane; std::map<std::string, int> uses, kept; bool keep = true; };     // lane: the numbers j of the lanes, one register per vector; uses, kept: see outer_int()
    int outer_slot(const Outer& u, int n) const {
        const std::string nm = N[n].op == Node::REF ? nrefs[N[n].ref].text : N[n].op == Node::SCAL ? N[n].name : std::string();
        for (size_t x = 0; x < u.sname.size(); x++) if (!nm.empty() && u.sname[x] == nm) return (int)x;
        return -1;
    }
    std::string outer_addr(const NRef& r, int off) const { return "(&" + nest_subst(r.t0, r.t1, off ? var + " + " + std::to_string(off) : var, var2, off != 0) + ")"; }
    std::string outer_key(int n) const {
        const Node& nd = N[n];
        if (nd.op == Node::LOOPVAR) return nd.ref ? "k" : "j";
        if (nd.op == Node::LIT || nd.op == Node::SCAL) return ntext(n);
        return std::string(nd.op == Node::ADD ? "(+ " : nd.op == Node::SUB ? "(- " : nd.op == Node::MUL ? "(* " : nd.op == Node::DIV ? "(/ " : "(~ ") + outer_key(nd.a) + " " + (nd.b >= 0 ? outer_key(nd.b) : "") + ")";
    }
    void outer_uses(Outer& u, int n) const {       // how often each integer operation stands in the value
        if (n < 0 || N[n].op == Node::REF || N[n].op == Node::LOOPVAR || N[n].op == Node::LIT || N[n].op == Node::SCAL) return;
        if (outer_int_ok(n) && u.uses[outer_key(n)]++) return;
        outer_uses(u, N[n].a); outer_uses(u, N[n].b);
    }
    // a value of outer_int_ok() in lanes of 32 bits; what the statement uses again stays in its register until the statement is done
    R outer_int(Outer& u, int n) {
        if (fail) return {0, false};
        const Node& nd = N[n];
        const int l = outer_class == -64 ? 0 : u.l;
        if (nd.op == Node::LOOPVAR && nd.ref == 0) { if (u.lane[u.c] < 0) u.lane[u.c] = alloc(true); return {u.lane[u.c], false}; }
        if (nd.op == Node::LOOPVAR) {
            auto it = u.once.find("#k");
            if (it != u.once.end()) return {it->second, false};
            const int d = alloc(false); ins(body, VI_BCAST, 1, d, 0, 0, VK_I32, "(" + var2 + ")"); u.once["#k"] = d;
            return {d, false};
        }
        if (nd.op == Node::LIT || nd.op == Node::SCAL) {
            const std::string key = "#" + ntext(n);
            auto it = u.inv.find(key);
            if (it == u.inv.end()) { const int r = alloc(true); ins(pre, VI_BCAST, 1, r, 0, 0, VK_I32, "(" + ntext(n) + ")"); it = u.inv.emplace(key, r).first; }
            return {it->second, false};
        }
        const std::string key = outer_key(n);
        if (auto it = u.kept.find(key); it != u.kept.end()) return {it->second, false};
        R a = outer_int(u, nd.a); int r;
        if (nd.op == Node::DIV) {                                // by 2^s, towards zero: 2^s - 1 more where negative
            int s = 1; while (N[nd.b].ival >> (s + 1)) s++;
            const int t = alloc(false);
            r = a.owned ? a.r : alloc(false);
            if (s > 1) ins(body, VI_VPSRAD_I, l, t, a.r, 0, 31);
            ins(body, VI_VPSRLD_I, l, t, s > 1 ? t : a.r, 0, 32 - s);
            ins(body, VI_VPADDD, l, r, a.r, t, 0);
            ins(body, VI_VPSRAD_I, l, r, r, 0, s);
            release(t, true);
        } else if (nd.op == Node::NEG) {
            const int z = alloc(false);
            r = a.owned ? a.r : alloc(false);
            ins(body, VI_VPXOR, l, z, z, z, 0); ins(body, VI_VPSUBD, l, r, z, a.r, 0);
            release(z, true);
        } else {
            R b = outer_int(u, nd.b);
            r = a.owned ? a.r : b.owned ? b.r : alloc(false);
            ins(body, nd.op == Node::ADD ? VI_VPADDD : nd.op == Node::SUB ? VI_VPSUBD : VI_VPMULLD, l, r, a.r, b.r, 0);
            if (b.owned && b.r != r) release(b.r, true);
        }
        if (u.keep && u.uses[key] > 1) { u.kept[key] = r; return {r, false}; }
        return {r, true};
    }
    R outer_gen(Outer& u, int n) {
        if (fail) return {0, false};
        const Node& nd = N[n];
        if (outer_is_int(n)) {
            R a = outer_int(u, n);
            if (fail) return a;
            const int r = a.owned ? a.r : alloc(false);
            ins(body, outer_class == -64 ? VI_VCVTDQ2PD : VI_VCVTDQ2PS, u.l, r, 0, a.r, 0);
            return {r, true};
        }
        const Kind k = outer_class == -32 ? K_F32 : outer_class == -64 ? K_F64 : outer_class == 32 ? K_I32 : K_I64;
        if (const int x = outer_slot(u, n); x >= 0) return {u.slot[x][u.c], false};
        switch (nd.op) {
            case Node::CAST: return outer_gen(u, nd.a);
            case Node::LOOPVAR: return outer_int(u, n);
            case Node::LIT: case Node::SCAL: {
                const std::string key = ntext(n);
                auto it = u.inv.find(key);
                if (it == u.inv.end()) {
                    const int r = alloc(true);
                    ins(pre, VI_BCAST, 1, r, 0, 0, kvk(k), "(" + key + ")");
                    it = u.inv.emplace(key, r).first;
                }
                return {it->second, false};
            }
            case Node::REF: {
                const NRef& r = nrefs[nd.ref];
                static const int sx[2][2] = {{VI_VPMOVSXBD, VI_VPMOVSXWD}, {VI_VPMOVZXBD, VI_VPMOVZXWD}};
                const int ext = ksize(nd.k) < 4 ? sx[kunsigned(nd.k)][ksize(nd.k) - 1] : 0;
                if (r.use & 1) {
                    const int d = alloc(false);
                    if (ext) ins(body, ext, u.l, d, 0, 0, 0, outer_addr(r, u.c * u.w));
                    else ins(body, load_insn(k, u.w * ksize(k)), u.l, d, 0, 0, 0, outer_addr(r, u.c * u.w));
                    return {d, true};
                }
                auto it = u.once.find(r.text);          // the same for every lane: once per statement and pass
                if (it != u.once.end()) return {it->second, false};
                const int d = alloc(false);
                const int b = ksize(nd.k) == 1 ? VI_VPBROADCASTB : ksize(nd.k) == 2 ? VI_VPBROADCASTW : k == K_F32 ? VI_VBROADCASTSS : k == K_F64 ? (u.l ? VI_VBROADCASTSD : VI_VMOVDDUP) : k == K_I32 ? VI_VPBROADCASTD : VI_VPBROADCASTQ;
                ins(body, b, ext ? 0 : u.l, d, 0, 0, 0, outer_addr(r, 0));
                if (ext) ins(body, ext, u.l, d, 0, d, 0);
                u.once[r.text] = d;
                return {d, false};
            }
            case Node::NEG: {
                R a = outer_gen(u, nd.a);
                if (fail) return a;
                const int r = a.owned ? a.r : alloc(false);
                if (k == K_F32 || k == K_F64) {
                    const std::string key = k == K_F32 ? "-0.0f" : "-0.0";
                    if (!u.inv.count(key)) { const int z = alloc(true); ins(pre, VI_BCAST, 1, z, 0, 0, kvk(k), "(" + key + ")"); u.inv[key] = z; }
                    ins(body, k == K_F32 ? VI_VXORPS : VI_VXORPD, u.l, r, a.r, u.inv[key], 0);
                } else {
                    const int z = alloc(false);
                    ins(body, VI_VPXOR, u.l, z, z, z, 0);
                    ins(body, bin_insn(Node::SUB, k), u.l, r, z, a.r, 0);
                    release(z, true);
                }
                return {r, true};
            }
            default: return outer_bin(u, nd.op, outer_gen(u, nd.op == Node::MUL && outer_folds(u, nd.a) && !outer_folds(u, nd.b) ? nd.b : nd.a), nd.op == Node::MUL && outer_folds(u, nd.a) && !outer_folds(u, nd.b) ? nd.a : nd.b, -1);
        }
    }
    bool outer_folds(const Outer& u, int n) const { return N[n].op == Node::REF && (nrefs[N[n].ref].use & 1) && ksize(N[n].k) >= 4 && u.w * ksize(N[n].k) >= 16 && outer_slot(u, n) < 0; }
    // a `op` N[n], into register `to` (-1: a's own or a new one)
    R outer_bin(Outer& u, Node::Op op, R a, int n, int to) {
        const Kind k = outer_class == -32 ? K_F32 : outer_class == -64 ? K_F64 : outer_class == 32 ? K_I32 : K_I64;
        const int in = bin_insn(op, k);
        if (in < 0) bad("operation not available for this element type");
        if (fail) return a;
        if (outer_folds(u, n)) {
            const int r = to >= 0 ? to : a.owned ? a.r : alloc(false);
            ins(body, in, u.l, r, a.r, 0, 0, outer_addr(nrefs[N[n].ref], u.c * u.w));
            return {r, true};
        }
        R b = outer_gen(u, n);
        if (fail) return b;
        const int r = to >= 0 ? to : a.owned ? a.r : b.owned ? b.r : alloc(false);
        ins(body, in, u.l, r, a.r, b.r, 0);
        if (b.owned && b.r != r) release(b.r, true);
        if (a.owned && a.r != r) release(a.r, true);
        return {r, true};
    }
    bool outer_sum(uint32_t i, uint32_t fe, const Hdr& ho, const Hdr& hi, Kind kj0, Kind kjb, Kind kk0, Kind kkb, NestRep& out) {
        // ---- what the slots are ----
        Outer u; std::set<int> cls; std::vector<int> slot_ref;       // (slot -> a stored reference or -1)
        for (auto& nt : ntemps) { if (idx_names.count(nt.name)) return false; cls.insert(kclass(nt.k)); u.sname.push_back(nt.name); slot_ref.push_back(-1); }
        for (auto& st : nstmts) if (st.ref >= 0) {
            const NRef& r = nrefs[st.ref];
            if (!(r.use & 1) || (r.use & (2 | 4 | 16 | 32 | 64))) return false;
            cls.insert(kclass(r.sym.k));
            if (std::find(u.sname.begin(), u.sname.end(), r.text) == u.sname.end()) { u.sname.push_back(r.text); slot_ref.push_back(st.ref); }
        }
        if (cls.size() != 1 || !*cls.begin() || u.sname.size() > 4) return false;
        outer_class = *cls.begin();
        bool sum = false, lane = false, column = false;
        auto slot_of = [&](const NStmt& st) { const std::string& nm = st.ref >= 0 ? nrefs[st.ref].text : ntemps[st.temp].name; return (int)(std::find(u.sname.begin(), u.sname.end(), nm) - u.sname.begin()); };
        auto reads = [&](auto&& self, int n, int sl) -> bool { return n >= 0 && (outer_slot(u, n) == sl || self(self, N[n].a, sl) || self(self, N[n].b, sl)); };
        for (auto& st : nstmts) {
            if (!(st.op == 0 || st.op == '+' || st.op == '-' || (st.op == '*' && outer_class != 64) || (st.op == '/' && outer_class < 0)) || !outer_ok(st.val)) return false;
            if (!st.in_s && outer_counts(st.val, 1)) return false;             // (behind the inner loop, or what the instance before left)
            if (st.in_s && outer_counts(st.val, 0)) lane = true;
            if (st.in_s && (st.op || reads(reads, st.val, slot_of(st)))) sum = true;
        }
        for (auto& r : nrefs) {
            if (r.sym.vol || (!r.in_s && (r.use & 2))) return false;
            if (r.in_s && !r.stored && (r.use & 1) && std::find(u.sname.begin(), u.sname.end(), r.text) == u.sname.end()) lane = true;
            if (r.in_s && (r.use & 8)) column = true;
        }
        if (!sum || !lane || (!column && outer_class > 0)) return false;     // (integers along rows: the inner loop is a better vector loop)
        // ---- the names, as in nest() ----
        std::set<std::string> names = scal_names; names.insert(idx_names.begin(), idx_names.end());
        for (auto& nt : ntemps) names.erase(nt.name);
        std::string g = "1";
        for (auto& nm : names) { const Sym* sy = find(nm); if (!sy || sy->k == K_NONE) return false; g += " && " + kcheck(nm, sy->k); }
        for (auto& r : nrefs) if (r.sym.ptr == 2 || (r.sym.ptr == 1 && !r.row) || (r.sym.dims > 0 && r.sym.param)) names.insert(r.name);
        std::vector<std::string> in_mem;
        for (auto& nm : names) {
            const Sym* sy = find(nm);
            if (!sy || sy->vol || sy->is_typedef) return false;
            if (!sy->local || addr_taken.count(nm)) in_mem.push_back(nm);
        }
        for (auto& nm : in_mem) names.erase(nm);
        names.insert(ho.var);
        if (!hi.declared) names.insert(hi.var);
        for (auto& nt : ntemps) if (!nt.declared) { names.insert(nt.name); g += " && " + kcheck(nt.name, nt.k); }
        for (auto& ty_ : ntypes) for (auto& nt : ntemps) if (nt.declared && tx(ty_.second) == nt.name) g += " && " + kcheck(text(ty_.first, ty_.second), nt.k, true);
        const std::string J0 = var, JB = text(ho.c0 + 2, ho.s2), K0 = text(hi.start0, hi.s1), KB = text(hi.c0 + 2, hi.s2);
        const std::string id = std::to_string(loop_id++), JL = "__gvOj" + id, JS = "__gvOs" + id, KL = hi.incl ? "(" + KB + ")" : "((" + KB + (hi.down ? ") + 1)" : ") - 1)");
        const std::string Klo = hi.down ? KL : K0, Khi = hi.down ? K0 : KL;
        g += " && __builtin_gpucc_vec(" + std::to_string((int)VI_ISREG) + ",0,0,0,0,0";
        for (auto& nm : names) g += "," + nm;
        g += ")";
        if (kunsigned(kcommon(ho.vs.k, kcommon(kj0, kjb)))) g += " && (long)" + J0 + " >= 0 && (long)(" + JB + ") >= 0";
        if (kunsigned(kcommon(hi.vs.k, kcommon(kk0, kkb)))) g += " && (long)(" + K0 + ") >= 0 && (long)(" + KB + ") >= 0";
        g += " && (long)(" + JB + ") - (long)" + J0 + " >= " + (ho.incl ? "3" : "4") + (hi.down ? " && (long)(" + K0 + ") - (long)(" + KB + ") >= " : " && (long)(" + KB + ") - (long)(" + K0 + ") >= ") + (hi.incl ? "0" : "1");
        std::set<std::string> seen;
        for (auto& r : nrefs) if (seen.insert(r.text).second) {
            g += " && " + kcheck(nest_subst(r.t0, r.t1, J0, Klo), r.sym.k);
            if (r.row) g += " && sizeof(" + nest_subst(r.t0, row_cell(r), J0, Klo) + ") == 8";
        }
        // ---- the tests ----
        std::string decls, ov; int n_tests = 0;
        nest_ranges(id, J0, JL, Klo, Khi, in_mem, decls, ov, n_tests);
        std::string rows; seen.clear(); std::vector<int> wr;
        {   // (the numbers nest_ranges() gave to the assigned ones)
            std::vector<std::string> texts; std::vector<bool> st_;
            for (auto& r : nrefs) {
                if (r.row && (r.use & 2) && (r.use & 8)) continue;
                size_t x = std::find(texts.begin(), texts.end(), r.text) - texts.begin();
                if (x == texts.size()) { texts.push_back(r.text); st_.push_back(false); }
                if (r.stored) st_[x] = true;
            }
            for (size_t x = 0; x < st_.size(); x++) if (st_[x]) wr.push_back((int)x);
        }
        if (wr.empty()) return false;
        const std::string ok = "__gvOk" + id, kk = "__gvOi" + id;
        int cells = 0;
        for (auto& r : nrefs) if (r.row) {
            const uint32_t ce = row_cell(r);
            const std::string cell = text(r.t0, ce);
            const bool by_k = r.use & 8;
            if (r.use & 16) return false;                        // (a factor in a subscript: the corners are not those below)
            if (seen.insert("&" + cell).second) {
                const std::string a = "__gvOa" + id + "_" + std::to_string(cells), b = "__gvOb" + id + "_" + std::to_string(cells); cells++;
                decls += "char* " + a + " = (char*)&" + nest_subst(r.t0, ce, J0, Klo) + "; char* " + b + " = (char*)(&" + nest_subst(r.t0, ce, J0, Khi) + " + 1); ";
                for (int w : wr) { const std::string n = id + "_" + std::to_string(w); ov += (ov.empty() ? "" : " && ") + std::string("(__gvH") + n + " <= " + a + " || " + b + " <= __gvL" + n + ")"; }
            }
            if (by_k && seen.insert(r.text).second) {
                // the row [q, q + len) and a stored range [L, H) meet when L - len < q < H
                const std::string q = "__gvOq" + id + "_" + std::to_string(cells++), len = "__gvOn" + q;
                const std::string first = nest_subst(r.t0, r.t1, J0, kk);
                if (r.use & 32) return false;
                decls += "long " + len + " = ((long)" + ((r.use & 1) ? JL + " - (long)" + J0 : "0") + " + 1) * " + std::to_string(ksize(r.sym.k)) + "; ";
                rows += "char* " + q + " = (char*)&" + first + "; if (";
                for (size_t x = 0; x < wr.size(); x++) {
                    const std::string n = id + "_" + std::to_string(wr[x]);
                    decls += "unsigned long " + q + "L" + std::to_string(x) + " = (unsigned long)__gvL" + n + " - " + len + " + 1, " + q + "W" + std::to_string(x) + " = (unsigned long)(__gvH" + n + " - __gvL" + n + ") + " + len + " - 1; ";
                    rows += (x ? " || " : "") + std::string("(unsigned long)") + q + " - " + q + "L" + std::to_string(x) + " < " + q + "W" + std::to_string(x);
                }
                rows += ") { " + ok + " = 0; break; } ";
            }
        }
        // ---- the passes ----
        const Kind k = outer_class == -32 ? K_F32 : outer_class == -64 ? K_F64 : outer_class == 32 ? K_I32 : K_I64;
        const int vf0 = 32 / ksize(k);
        long left = -1;                                          // the trip count, when start and bound are literals
        if (long a = 0, b = 0; const_int(ho.start0, ho.s1, a) && const_int(ho.c0 + 2, ho.s2, b)) left = b - a + (ho.incl ? 1 : 0);
        else if (ho.s1 == ho.start0 + 1 && ho.s2 == ho.c0 + 3 && T[ho.start0].kind == T_NUM && T[ho.c0 + 2].kind == T_NUM) left = strtol(std::string(tx(ho.c0 + 2)).c_str(), nullptr, 0) - strtol(std::string(tx(ho.start0)).c_str(), nullptr, 0) + (ho.incl ? 1 : 0);
        const std::string kfor = "for (" + text(hi.lp + 1, hi.rp) + ") { ";
        auto passes = [&](int copies, std::string& t) {
            fail = false; free_regs = 0xFFFFu; temp_regs = 0; pre.clear(); u.inv.clear(); t.clear();
            u.slot.assign(u.sname.size(), {});
            for (auto& sl : u.slot) for (int c = 0; c < copies; c++) sl.push_back(alloc(true));
            u.lane.assign(copies, -1); u.uses.clear(); u.kept.clear();
            long rest = left;
            bool lap = opt.lap;
            auto starts_old = [&](size_t x) {                    // is the stored element of slot x read before it is assigned?
                for (auto& st : nstmts) { if ((st.op && slot_of(st) == (int)x) || reads(reads, st.val, (int)x)) return true; if (slot_of(st) == (int)x) return false; }
                return true;
            };
            for (size_t x = 0; x < u.sname.size(); x++) if (slot_ref[x] >= 0 && starts_old(x)) lap = false;
            for (int pass = copies == 2 ? 0 : 1; pass < 3 && !fail; pass++) {
                const int w = pass == 2 ? vf0 / 2 : vf0, nc = pass == 0 ? 2 : 1, step = w * nc;
                const int over = pass == 2 ? 0 : step / 2;       // (more than that many left: worth a pass that overlaps the one before)
                bool back = lap;                                 // may this pass have to start further back?
                if (rest >= 0) {
                    const bool tail = lap && left >= step && rest % step > over;
                    if (rest < step && !tail) continue;
                    back = tail; rest = tail ? 0 : rest % step;
                }
                u.w = w; u.l = pass == 2 ? 0 : 1;
                body.clear();
                std::vector<bool> set(u.sname.size(), false);
                // elements read before they are assigned start from memory
                std::string first;
                for (size_t x = 0; x < u.sname.size(); x++) if (slot_ref[x] >= 0) {
                    if (starts_old(x)) for (int c = 0; c < nc; c++) ins(first, load_insn(k, w * ksize(k)), u.l, u.slot[x][c], 0, 0, 0, outer_addr(nrefs[slot_ref[x]], c * w));
                }
                size_t si = 0;
                for (auto& pt : parts) {
                    if (pt.loop) body += kfor;
                    for (; si < nstmts.size() && nstmts[si].in_s == pt.loop && !fail; si++) {
                        const NStmt& st = nstmts[si];
                        if (parts.size() > 1 && stmt_part(si) != &pt - &parts[0]) break;
                        const int sl = slot_of(st);
                        u.once.clear();
                        for (u.c = 0; u.c < nc && !fail; u.c++) {
                            const int d = u.slot[sl][u.c];
                            if (nest_counter) { for (auto& x : u.kept) release(x.second, true); u.kept.clear(); u.uses.clear(); outer_uses(u, st.val); }
                            if (st.op) { outer_bin(u, st.op == '+' ? Node::ADD : st.op == '-' ? Node::SUB : st.op == '*' ? Node::MUL : Node::DIV, {d, false}, st.val, d); continue; }
                            if (N[st.val].op == Node::LIT && N[st.val].ival == 0 && (kint(N[st.val].k) || strtod(ntext(st.val).c_str(), nullptr) == 0) && ntext(st.val)[0] != '(') { ins(body, VI_VPXOR, u.l, d, d, d, 0); continue; }
                            // (the last operation goes straight into the slot, unless its right side still reads it)
                            const Node& v = N[st.val];
                            if ((v.op == Node::ADD || v.op == Node::SUB || v.op == Node::MUL || v.op == Node::DIV) && outer_slot(u, v.a) == sl) { outer_bin(u, v.op, {d, false}, v.b, d); continue; }
                            R r = outer_gen(u, st.val);
                            if (!fail && r.r != d) ins(body, VI_VMOVAPS, u.l, d, 0, r.r, 0);
                            release(r.r, r.owned);
                        }
                        for (auto& o : u.once) release(o.second, true);
                        for (auto& x : u.kept) release(x.second, true);
                        u.once.clear(); u.kept.clear();
                    }
                    if (pt.loop) body += "} ";
                }
                for (int c = 0; c < nc; c++) if (u.lane[c] >= 0) {
                    auto it = u.inv.find("#lanes");
                    if (it == u.inv.end()) {
                        const int z = alloc(true);
                        ins(pre, VI_BCAST, 0, z, 0, 0, VK_I64, "(0x0706050403020100L)"); ins(pre, VI_VPMOVZXBD, 1, z, 0, z, 0);
                        it = u.inv.emplace("#lanes", z).first;
                    }
                    ins(first, VI_BCAST, 1, u.lane[c], 0, 0, VK_I32, "(" + var + " + " + std::to_string(c * w) + ")");
                    ins(first, VI_VPADDD, 1, u.lane[c], u.lane[c], it->second, 0);
                }
                for (size_t x = 0; x < u.sname.size(); x++) {
                    if (slot_ref[x] >= 0) for (int c = 0; c < nc; c++) ins(body, store_insn(k, w * ksize(k)), u.l, 0, u.slot[x][c], 0, 0, outer_addr(nrefs[slot_ref[x]], c * w));
                    else if (!ntemps[x].declared) {              // the value the last instance leaves
                        int r = u.slot[x][nc - 1];
                        if (u.l) { ins(body, VI_VEXTRACTI128, 1, 1, r, 0, 1); r = 1; }
                        ins(body, VI_VPSHUFD, 0, 1, 0, r, ksize(k) == 8 ? 0xEE : 0xFF);
                        body += ntemps[x].name + " = __builtin_gpucc_vec(" + std::to_string((int)VI_OUT) + ",0,0,1,0," + std::to_string((int)kvk(ntemps[x].k)) + "); ";
                    }
                }
                const bool once = left >= 0 && !back && (pass == 2 || (pass == 1 && copies == 2));
                const std::string at = JL + " - (long)" + var, last = std::to_string(step - 1);
                if (back) t += "while (" + at + " >= " + std::to_string(over) + (left >= 0 || pass == 2 ? "" : " && " + JL + " - " + JS + " >= " + last) + ") { if (" + at + " < " + last + ") " + var + " = " + JL + " - " + last + "; ";
                else t += once ? "{ " : "while (" + at + " >= " + last + ") { ";
                t += first + body + var + " += " + std::to_string(step) + "; } ";
            }
            t = pre + t;
            return !fail;
        };
        std::string code;
        const std::string why0 = why;
        if (!passes(2, code) && !passes(1, code) && (!nest_counter || (u.keep = false, !passes(1, code)))) { fail = false; why = why0; return false; }
        fail = false; why = why0;
        ins(code, VI_VZEROUPPER, 0, 0, 0, 0, 0);
        std::string t = "{ " + text(ho.lp + 1, ho.s1) + "; if (" + g + ") { long " + JL + " = (long)(" + JB + ")" + (ho.incl ? "" : " - 1") + ", " + JS + " = (long)" + var + "; " + decls + "int " + ok + " = " + (ov.empty() ? "1" : ov) + "; ";
        if (!rows.empty()) t += "if (" + ok + ") for (long " + kk + " = (long)" + Klo + "; " + kk + " <= (long)" + Khi + "; " + kk + "++) { " + rows + "} ";
        t += "if (" + ok + ") { " + code + "} } for (; " + text(ho.c0, ho.rp) + ") " + text(ho.rp + 1, fe) + " }";
        out.t0 = i; out.t1 = fe; out.text = t; out.direct = true;
        out.what = "loop over " + ho.var + ": " + std::to_string(vf0) + " elements per vector, one lane per " + ho.var + ", each sum over " + hi.var + " in its own order, " + std::to_string(n_tests) + " range test(s)" + (rows.empty() ? "" : ", rows tested one by one");
        return true;
    }
    uint32_t row_cell(const NRef& r) const { return skip_group(r.t0 + 1); }      // (the end of `m[k]` in `m[k][j]`)
    long stmt_part(size_t si) const { for (size_t x = 0; x < parts.size(); x++) if (nstmts[si].at >= parts[x].a && nstmts[si].at < parts[x].b) return (long)x; return -1; }

    // `for (j ...) f(&c[i][j], a, b, i, j);` where f is a small function of this file that is one such sum into `*result`: a proposal with the body of f in
    // place of the call, for outer_sum(). The types the arguments must have are checked by the compiler proper; otherwise the loop stays as it is.
    bool sum_call(uint32_t i, uint32_t fe, NestRep& out) {
        uint32_t c = i + 1;
        if (sum_fn.empty() || !is(c, "(")) return false;
        c = match_close(c) + 1;
        uint32_t ce = fe;
        if (is(c, "{")) { if (match_close(c) != fe - 1) return false; c++; ce--; }
        if (c >= ce || !is_name(c) || !is(c + 1, "(") || match_close(c + 1) + 2 != ce || !is(ce - 1, ";")) return false;
        auto fi = sum_fn.find(tx(c));
        const Sym* fs = find(tx(c));
        Hdr h;
        if (fi == sum_fn.end() || (fs && fs->local) || !header(i, fe, h) || h.down) return false;
        const BlockFn& f = fi->second;
        for (uint32_t t = f.s; t < f.lb; t++) if (is(t, "__attribute__") || is(t, "...")) return false;
        struct Par { std::string name, arg; bool deref; };
        std::vector<Par> ps; std::string g = "1";
        uint32_t a = c + 2, p = f.lp + 1;
        while (p < f.rp) {
            Sym b; bool td = false, ex = false; std::string_view nm; uint32_t fl = 0, q = p;
            if (!specs(q, b, td, ex) || !declarator(q, b, nm, fl) || nm.empty() || fl || b.vol || b.k == K_NONE || !(is(q, ",") || q == f.rp)) return false;
            uint32_t ae = a;
            while (ae < ce - 2 && !is(ae, ",")) ae = skip_group(ae);
            if (ae == a) return false;
            // the parameter's type, an array as the pointer it is; without the name, const and restrict
            std::string ty_; bool dim = false;
            for (uint32_t t = p; t < q; t++) {
                if (is(t, "const") || is(t, "restrict") || is(t, "__restrict") || is(t, "__restrict__") || is(t, "register")) continue;
                if (tx(t) == nm) { if (is(t + 1, "[")) { ty_ += "(*)"; t = skip_group(t + 1) - 1; dim = true; } continue; }
                ty_ += std::string(tx(t)) + " ";
            }
            Par pr{std::string(nm), text(a, ae), false};
            if (is(a, "&")) {
                uint32_t e = a + 2;
                if (!is_name(a + 1) || b.ptr != 1 || b.dims) return false;
                while (e < ae && is(e, "[")) e = skip_group(e);
                if (e != ae) return false;
                for (uint32_t t = a + 2; t < ae; t++) if (T[t].kind == T_ID) { const Sym* sy = find(tx(t)); if (tx(t) != h.var && (!sy || !sy->local || addr_taken.count(tx(t)))) return false; }
                const Sym* sy = find(tx(a + 1));
                if (!sy || !(sy->local || (sy->dims && !sy->ptr)) || addr_taken.count(tx(a + 1))) return false;
                pr.deref = true; pr.arg = text(a + 1, ae);
                g += " && __builtin_types_compatible_p(__typeof__(" + text(a, ae) + "), " + ty_ + ")";
            } else {
                if (ae != a + 1 || !is_name(a)) return false;
                const Sym* sy = find(tx(a));
                if (tx(a) != h.var && (!sy || !(sy->local || sy->dims) || addr_taken.count(tx(a)))) return false;
                const bool points = b.ptr || dim;
                g += " && __builtin_types_compatible_p(__typeof__(" + (points ? "&" + pr.arg + "[0]" : pr.arg) + "), " + ty_ + ")";
            }
            ps.push_back(pr);
            p = is(q, ",") ? q + 1 : q; a = is(ae, ",") ? ae + 1 : ae;
        }
        if (a != ce - 2 || ps.empty()) return false;
        // the body: plain declarations, then statements without calls or jumps
        uint32_t b = f.lb + 1; std::set<std::string> own; std::string decls, text_;
        const std::string tag = "__gvF" + std::to_string(loop_id++) + "_";
        for (;;) {
            Sym y; bool td = false, ex = false; uint32_t q = b;
            if (!is_id(b) || !specs(q, y, td, ex)) break;
            if (td || ex || last_static || y.ptr || y.dims || y.k == K_NONE) return false;
            decls += text(b, q) + " ";
            for (;;) {
                if (!is_name(q)) return false;
                for (auto& pr : ps) if (pr.name == tx(q)) return false;
                own.insert(std::string(tx(q))); decls += tag + std::string(tx(q)); q++;
                if (is(q, ",")) { decls += ", "; q++; continue; }
                if (!is(q, ";")) return false;
                decls += "; "; q++; break;
            }
            b = q;
        }
        uint32_t head = 0;                                       // (the `)` of the loop's header: a `*` behind it is no multiplication)
        for (uint32_t t = b; t < f.rb; t++) {
            if (T[t].kind != T_ID || keyword(tx(t))) {
                if (is(t, "for") && is(t + 1, "(")) head = match_close(t + 1);
                if (T[t].kind == T_STR || (T[t].kind == T_ID && !is(t, "for"))) return false;
                if (is(t, "*") && is_name(t + 1)) { bool hit = false; for (auto& pr : ps) if (pr.deref && pr.name == tx(t + 1) && T[t - 1].kind == T_PUNCT && (t - 1 == head || (!is(t - 1, ")") && !is(t - 1, "]")))) { text_ += pr.arg + " "; hit = true; } if (hit) { t++; continue; } }
                text_ += std::string(tx(t)) + " "; continue;
            }
            const std::string nm(tx(t));
            if (is(t + 1, "(") || is(t - 1, ".") || is(t - 1, "->") || is(t - 1, "&") || is(t + 1, ":")) return false;
            const Par* pr = nullptr;
            for (auto& x : ps) if (x.name == nm) pr = &x;
            if (pr) {
                static const char* const as[] = {"=", "+=", "-=", "++", "--", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="};
                if (pr->deref || is(t - 1, "++") || is(t - 1, "--")) return false;
                for (auto* x : as) if (is(t + 1, x)) return false;
                text_ += pr->arg + " ";
            } else if (own.count(nm)) text_ += tag + nm + " ";
            else { const Sym* sy = find(nm); if (!sy || sy->local || !scopes[0].count(tx(t))) return false; text_ += nm + " "; }
        }
        const std::string hd = text(i, h.rp + 1);
        std::string t = "{ if (" + g + ") { " + decls;
        out.inner_rel = t.size();
        t += hd + " { " + text_ + " } } else " + text(i, fe) + " }";
        out.t0 = i; out.t1 = fe; out.text = t; out.inner_for_off = T[i].off; out.inner = h.var; out.outer = h.var; out.walk = true;
        out.what = "the body of " + std::string(tx(c)) + " in place of the call";
        return true;
    }
    // `for (i ..) { .. for (j ..) s += f(i, j) * u[j]; .. }` where f is a function of this file that only returns an expression of its parameters: a proposal
    // with the expression in place of every call, for outer_sum(). The types (arguments, result) are checked by the compiler proper; otherwise the nest stays as it is.
    bool expr_call(uint32_t i, uint32_t fe, NestRep& out) {
        if (expr_fn.empty() || fe - i > 250) return false;
        Hdr h, hi; uint32_t in = 0; int calls = 0;
        for (uint32_t t = i + 1; t < fe; t++) {
            if (is(t, "for")) { if (in) return false; in = t; }
            else if (T[t].kind == T_ID && is(t + 1, "(") && !keyword(tx(t))) { const Sym* sy = find(tx(t)); if (!in || !expr_fn.count(tx(t)) || (sy && sy->local)) return false; calls++; }
        }
        if (!in || !calls || calls > 4 || !header(i, fe, h) || h.down || !header(in, skip_stmt(in), hi) || h.vs.k != K_I32 || hi.vs.k != K_I32) return false;
        std::string g = "1", text_;
        // the tokens [a, b) for the types of the guard: a counter that its loop declares is not visible there
        auto typed = [&](uint32_t a, uint32_t b) {
            std::string o;
            for (uint32_t t = a; t < b; t++) o += ((h.declared && tx(t) == h.var) || (hi.declared && tx(t) == hi.var) ? std::string("(int)0") : std::string(tx(t))) + " ";
            return o;
        };
        auto plain_type = [&](uint32_t a, uint32_t b, std::string_view nm, std::string& o) {
            for (uint32_t t = a; t < b; t++) {
                if (is(t, "static") || is(t, "extern") || is(t, "inline") || is(t, "__inline") || is(t, "__inline__") || is(t, "const") || is(t, "register") || (!nm.empty() && tx(t) == nm)) continue;
                if (T[t].kind != T_ID) return false;
                o += std::string(tx(t)) + " ";
            }
            return !o.empty();
        };
        for (uint32_t t = i; t < fe;) {
            if (!(T[t].kind == T_ID && is(t + 1, "(") && !keyword(tx(t)))) { text_ += std::string(tx(t)) + " "; t++; continue; }
            const BlockFn& f = expr_fn.find(tx(t))->second;
            struct Par { std::string name, arg, type; };
            std::vector<Par> ps;
            const uint32_t ce = match_close(t + 1);
            uint32_t a = t + 2;
            {   // the result
                Sym b; bool td = false, ex = false; uint32_t q = f.s; std::string ty_;
                if (!specs(q, b, td, ex) || td || q != f.lp - 1 || b.k == K_NONE || b.ptr || b.dims || b.vol || !plain_type(f.s, q, {}, ty_)) return false;
                g += " && __builtin_types_compatible_p(" + ty_ + ", __typeof__(";
            }
            std::string checks;
            for (uint32_t p = f.lp + 1; p < f.rp;) {
                Sym b; bool td = false, ex = false; std::string_view nm; uint32_t fl = 0, q = p; std::string ty_;
                if (!specs(q, b, td, ex) || !declarator(q, b, nm, fl) || nm.empty() || fl || b.vol || b.k == K_NONE || b.ptr || b.dims || !(is(q, ",") || q == f.rp) || !plain_type(p, q, nm, ty_)) return false;
                // the argument: names, numbers, elements and arithmetic, so it may stand in several places and in none
                uint32_t ae = a;
                while (ae < ce && !is(ae, ",")) ae = skip_group(ae);
                if (ae == a) return false;
                for (uint32_t x = a; x < ae; x++) if (!(T[x].kind == T_NUM || (is_name(x) && !is(x + 1, "(")) || is(x, "+") || is(x, "-") || is(x, "*") || is(x, "(") || is(x, ")") || is(x, "[") || is(x, "]"))) return false;
                ps.push_back({std::string(nm), ae == a + 1 ? std::string(tx(a)) : "( " + text(a, ae) + " )", typed(a, ae)});
                checks += " && __builtin_types_compatible_p(__typeof__(" + typed(a, ae) + "), " + ty_ + ")";
                p = is(q, ",") ? q + 1 : q;
                if ((p < f.rp) != (bool)is(ae, ",")) return false;
                a = is(ae, ",") ? ae + 1 : ae;
            }
            if (a != ce || ps.empty()) return false;
            std::string e, et;
            for (uint32_t x = f.lb + 2; x < f.rb - 1; x++) {
                const std::string nm(tx(x)); const Par* pr = nullptr;
                if (T[x].kind == T_NUM || is(x, "+") || is(x, "-") || is(x, "*") || is(x, "/") || is(x, "(") || is(x, ")") || is(x, "double") || is(x, "float") || is(x, "int")) { e += nm + " "; et += nm + " "; continue; }
                if (!is_name(x)) return false;
                for (auto& y : ps) if (y.name == nm) pr = &y;
                if (!pr) return false;
                e += pr->arg + " "; et += "( " + pr->type + ") ";
            }
            if (!is(f.rb - 1, ";") || e.empty()) return false;
            g += et + "))" + checks;
            text_ += "( " + e + ") ";
            t = ce + 1;
        }
        out.text = "{ if (" + g + ") { ";
        out.inner_rel = out.text.size();
        out.text += text_ + " } else " + text(i, fe) + " }";
        out.t0 = i; out.t1 = fe; out.inner_for_off = T[i].off; out.inner = h.var; out.outer = h.var; out.walk = true;
        out.what = std::to_string(calls) + " call(s) replaced by what the function returns";
        return true;
    }
    bool nest(uint32_t i, uint32_t fe, NestRep& out) {
        ord = false; ord_first = opt.order != 0; ord_skip = false;
        if (nest_as(i, fe, out)) return true;
        if (!opt.order || !opt.interchange || kept(i)) return false;
        ord = true;
        const bool r = nest_as(i, fe, out);
        ord = false; ord_first = false;
        if (r || !ord_skip) return r;
        ord_skip = false;
        return nest_as(i, fe, out);
    }
    bool nest_as(uint32_t i, uint32_t fe, NestRep& out) {
        Hdr ho, hi;
        if (!header(i, fe, ho) || ho.down) return false;   // (only the inner loop may run downwards)
        // the outer body: [P] for (...) S [Q], in braces or the inner loop alone
        uint32_t b0 = ho.rp + 1, b1 = fe;
        if (is(b0, "{")) { if (match_close(b0) != fe - 1) return false; b0++; b1 = fe - 1; }
        // (several inner loops: all with the same header, so that one range per reference serves them)
        parts.clear();
        uint32_t fi = 0, fie = 0; int n_loops = 0;
        for (uint32_t t = b0; t < b1;) {
            const uint32_t e = skip_stmt(t);
            if (e <= t || e > b1) return false;
            if (is(t, "for")) {
                Hdr h;
                if (!header(t, e, h)) return false;
                if (!fi) { fi = t; fie = e; hi = h; }
                else if (text(h.lp, h.rp) != text(hi.lp, hi.rp)) return false;
                uint32_t a = h.rp + 1, z = e;
                if (is(a, "{")) { if (match_close(a) != e - 1) return false; a++; z = e - 1; }
                if (a >= z) return false;
                parts.push_back({a, z, true}); n_loops++;
            } else if (!parts.empty() && !parts.back().loop) parts.back().b = e;
            else parts.push_back({t, e, false});
            t = e;
        }
        if (!fi || hi.var == ho.var) return false;
        N.clear(); refs.clear(); irefs.clear(); temps.clear(); stmts.clear(); scal_names.clear(); idx_names.clear(); cast_checks.clear(); nrefs.clear(); path_via.clear(); row_ptrs.clear(); nstmts.clear();
        ntemps.clear(); ntypes.clear(); nreds.clear();
        fail = false; in_idx = false; in_cond = false; why.clear(); nest_counter = false;
        scopes.emplace_back();
        if (ho.declared) define(tx(ho.var_tok), ho.vs);
        if (hi.declared) define(tx(hi.var_tok), hi.vs);
        var = ho.var; var2 = hi.var; nest_mode = true;
        var_k = kunsigned(ho.vs.k) || kunsigned(hi.vs.k) ? K_U32 : K_I32;   // (for signed_only)
        struct Done { Rewriter* r; ~Done() { r->scopes.pop_back(); r->nest_mode = false; r->var2.clear(); r->fail = false; r->in_idx = false; r->in_cond = false; } } done{this};
        Kind kj0, kjb, kk0, kkb;
        if (!nest_inv(ho.start0, ho.s1, kj0) || !nest_inv(ho.c0 + 2, ho.s2, kjb) || !nest_inv(hi.start0, hi.s1, kk0) || !nest_inv(hi.c0 + 2, hi.s2, kkb)) return false;
        if (hi.down && (kunsigned(kk0) || kunsigned(kkb))) return false;
        for (auto& pt : parts) {
            pos = pt.a; lim = pt.b;
            while (pos < lim) if (!nest_statement(pt.loop)) return false;
        }
        if (fail) return false;
        if (ord) return order_nest(i, fe, ho, hi, kj0, kjb, kk0, kkb, fi, n_loops, out);
        for (auto& n : N) if (n.op == Node::SQRT) return false;   // (a call that writes errno)
        // Where both are possible, outer_sum() is the faster one as long as the matrices fit into the first-level cache (40 x 40 float: 134 against 230 million
        // cycles); larger ones are read faster row by row, by the exchanged nest (2mm, 200 x 200 double: 1.28 times the time the other way).
        const bool lanes = opt.outer && !(hi.incl && kunsigned(hi.vs.k)) && std::find(opt.no_outer.begin(), opt.no_outer.end(), (size_t)tok_off(i)) == opt.no_outer.end();
        auto count = [&](const Hdr& h) {
            if (long a = 0, b = 0; !h.down && const_int(h.start0, h.s1, a) && const_int(h.c0 + 2, h.s2, b)) return b - a + (h.incl ? 1 : 0);
            if (h.down || h.s1 != h.start0 + 1 || h.s2 != h.c0 + 3 || T[h.start0].kind != T_NUM || T[h.c0 + 2].kind != T_NUM) return 1L << 20;
            return strtol(std::string(tx(h.c0 + 2)).c_str(), nullptr, 0) - strtol(std::string(tx(h.start0)).c_str(), nullptr, 0) + (h.incl ? 1 : 0);
        };
        const bool small = count(ho) * count(hi) <= 4096;
        if (lanes && small && outer_sum(i, fe, ho, hi, kj0, kjb, kk0, kkb, out)) return true;
        if (opt.interchange && !kept(i) && exchange(i, fe, ho, hi, kj0, kjb, kk0, kkb, fi, n_loops, b0, b1, out)) return true;
        fail = false;
        if (ord_skip) return false;                              // (order_nest() first)
        return lanes && !small && outer_sum(i, fe, ho, hi, kj0, kjb, kk0, kkb, out);
    }
    bool order_nest(uint32_t i, uint32_t fe, const Hdr& ho, const Hdr& hi, Kind kj0, Kind kjb, Kind kk0, Kind kkb, uint32_t fi, int n_loops, NestRep& out);      // gpu_loop_order.hpp
    bool exchange(uint32_t i, uint32_t fe, const Hdr& ho, const Hdr& hi, Kind kj0, Kind kjb, Kind kk0, Kind kkb, uint32_t fi, int n_loops, uint32_t b0, uint32_t b1, NestRep& out) {
        if (nest_counter) return false;
        for (auto& r : nrefs) if (r.row) return false;
        // (the same array in two spellings, `a[i][j] += a[i - 1][j]`: the ranges below always meet, order_nest() looks at the distance)
        if (ord_first) for (auto& a : nrefs) if (a.stored) for (auto& b : nrefs) if (!b.stored && a.name == b.name && a.text != b.text) ord_skip = true;
        if (ord_skip) return false;
        bool column = false;
        int sel = 0;   // which counter selects the assigned elements: 1 the outer, 2 the inner one (a perfect nest only)
        for (auto& r : nrefs) {
            if (r.sym.vol) return false;
            if (r.stored) {
                // assigned elements: selected by one counter alone, the same one for all of them; or by
                // both, each in a subscript of its own (`A[i][j]`): different j are then different elements
                // too, which is all the argument above needs, so this counts as "selected by the outer one"
                if ((r.use & 3) == 0 || (r.use & 32)) return false;
                const int by = (r.use & 1) ? 1 : 2;
                if (sel && sel != by) return false;
                sel = by;
            }
            if (!r.in_s && (r.use & 2)) return false;               // P and Q know nothing of the inner counter
            if (r.in_s && (r.use & 8)) column = true;               // the inner loop walks down a column here
            if (r.in_s && (r.use & 4)) return false;                // ... and along rows after the exchange
        }
        if (!column || !sel) return false;
        for (auto& nt : ntemps) {
            if (sel != 1 || idx_names.count(nt.name)) return false;
            scal_names.erase(nt.name);
        }
        if (sel == 2 && (n_loops != 1 || parts.size() != 1)) return false;
        // Two assigned spellings that name the same element in the first pass (`cov[i][j]` and
        // `cov[j][i]` from `j = i`): their ranges touch, the test at run time would refuse every time.
        // That pass is then done on its own, as written, and the nest starts one later.
        bool peel = false;
        if (ho.s1 == ho.start0 + 1 && hi.s1 == hi.start0 + 1) {
            const std::string j0(tx(ho.start0)), k0(tx(hi.start0));
            for (auto& a : nrefs) for (auto& b : nrefs)
                if (a.stored && b.stored && a.text != b.text && nest_subst(a.t0, a.t1, j0, k0, false) == nest_subst(b.t0, b.t1, j0, k0, false)) peel = true;
            if (peel && sel != 1) return false;
        }
        // every name read: a local whose address is never taken (the nest writes memory)
        std::set<std::string> names = scal_names; names.insert(idx_names.begin(), idx_names.end());
        for (auto& r : nrefs) if (r.sym.ptr == 1 || (r.sym.dims > 0 && r.sym.param)) names.insert(r.name);
        // (one in memory, `i < N` with N a global: no stored range may touch it, a test at run time like those between the references)
        std::vector<std::string> in_mem;
        for (auto& nm : names) {
            const Sym* sy = find(nm);
            if (!sy || sy->vol || sy->is_typedef) return false;
            if (!sy->local || addr_taken.count(nm)) { if (!opt.members) return false; in_mem.push_back(nm); }
        }
        for (auto& nm : in_mem) names.erase(nm);
        if (!ho.declared) names.insert(ho.var);
        if (!hi.declared) names.insert(hi.var);
        for (auto& nt : ntemps) if (!nt.declared) names.insert(nt.name);
        const std::string J0s = text(ho.start0, ho.s1), J0 = peel ? "(" + J0s + ") + 1" : J0s, JB = text(ho.c0 + 2, ho.s2), K0 = text(hi.start0, hi.s1), KB = text(hi.c0 + 2, hi.s2);
        const std::string JL = ho.incl ? "(" + JB + ")" : "((" + JB + ") - 1)", KL = hi.incl ? "(" + KB + ")" : "((" + KB + (hi.down ? ") + 1)" : ") - 1)");
        const std::string Klo = hi.down ? KL : K0, Khi = hi.down ? K0 : KL;   // the smallest and the largest inner count
        std::string g = "1";
        if (!names.empty()) {
            g = "__builtin_gpucc_vec(" + std::to_string((int)VI_ISREG) + ",0,0,0,0,0";
            for (auto& nm : names) g += "," + nm;
            g += ")";
        }
        if (kunsigned(kcommon(ho.vs.k, kcommon(kj0, kjb)))) g += " && (long)(" + J0 + ") >= 0 && (long)(" + JB + ") >= 0";
        if (kunsigned(kcommon(hi.vs.k, kcommon(kk0, kkb)))) g += " && (long)(" + K0 + ") >= 0 && (long)(" + KB + ") >= 0";
        g += " && (long)(" + JB + ") - (long)(" + J0 + ") >= " + (ho.incl ? "0" : "1") + (hi.down ? " && (long)(" + K0 + ") - (long)(" + KB + ") >= " : " && (long)(" + KB + ") - (long)(" + K0 + ") >= ") + (hi.incl ? "0" : "1");
        for (auto& nt : ntemps) if (!nt.declared) g += " && " + kcheck(nt.name, nt.k);
        // one byte range per distinct reference
        const std::string id = std::to_string(loop_id++);
        std::string decls, ov; int n_tests = 0;
        nest_ranges(id, J0, JL, Klo, Khi, in_mem, decls, ov, n_tests);
        const std::string ohd = text(ho.lp + 1, ho.start0) + " " + J0 + " " + text(ho.s1, ho.rp);
        const std::string oh = "for (" + ohd + ") ", ih = "for (" + text(hi.lp + 1, hi.rp) + ") ";
        const std::string flag = "__gvX" + id;
        std::string t;
        if (peel) t += "{ " + text(ho.lp + 1, ho.s1) + "; if (" + text(ho.c0, ho.s2) + ") { { " + text(b0, b1) + " } ";
        t += "{ int " + flag + " = 0; if (" + g + ") { " + decls + (ov.empty() ? "{ " : "if (" + ov + ") { ") + flag + " = 1; ";
        bool first = true;
        if (ntemps.empty()) {
            for (auto& pt : parts) {
                if (pt.loop) { t += ih; if (first) out.inner_rel = t.size(); first = false; }
                t += oh + "{ " + text(pt.a, pt.b) + " } ";
            }
        } else {
            // With private scalars: the instances are taken in strips of nest_strip, so that a row of
            // that many elements on the stack serves every trip count. Within a strip the order is the
            // same as above; strip after strip is an order in which instances do not even overlap.
            const std::string b = "__gvB" + id, z = "__gvZ" + id, l = "__gvW" + id, S = std::to_string(nest_strip);
            t += "long " + l + " = (long)" + JL + "; for (long " + b + " = (long)(" + J0 + "); " + b + " <= " + l + "; " + b + " += " + S + ") { long " + z + " = " + l + " - " + b +
                 " < " + S + " ? " + l + " : " + b + " + " + std::to_string(nest_strip - 1) + "; ";
            for (size_t x = 0; x < ntemps.size(); x++) t += std::string(ntemps[x].k == K_F32 ? "float" : ntemps[x].k == K_F64 ? "double" : ntemps[x].k == K_I32 ? "int" : ntemps[x].k == K_U32 ? "unsigned" : ntemps[x].k == K_I64 ? "long" : "unsigned long") + " __gvE" + id + "_" + std::to_string(x) + "[" + S + "]; ";
            const std::string sh = "for (" + ho.var + " = " + b + "; " + ho.var + " <= " + z + "; " + ho.var + "++) ";
            auto rows = [&](uint32_t a, uint32_t e) {
                std::string o;
                for (uint32_t q = a; q < e; q++) {
                    for (auto& ty_ : ntypes) if (q == ty_.first) q = ty_.second;
                    const int x = T[q].kind == T_ID ? ntemp_of(tx(q)) : -1;
                    if (x >= 0) o += "__gvE" + id + "_" + std::to_string(x) + "[" + ho.var + " - " + b + "] "; else o += std::string(tx(q)) + " ";
                }
                return o;
            };
            if (ho.declared) t += text(ho.lp + 1, ho.start0) + " " + b + "; ";
            for (auto& pt : parts) {
                if (pt.loop) { t += ih; if (first) out.inner_rel = t.size(); first = false; }
                t += sh + "{ " + rows(pt.a, pt.b) + " } ";
            }
            for (size_t x = 0; x < ntemps.size(); x++) if (!ntemps[x].declared) t += ntemps[x].name + " = __gvE" + id + "_" + std::to_string(x) + "[" + z + " - " + b + "]; ";
            t += "} ";
        }
        out.orig_rel = t.size() + strlen("} } if (!") + flag.size() + strlen(") { ");
        t += "} } if (!" + flag + ") { " + oh + text(ho.rp + 1, fe) + " } }";
        if (peel) t += " } }";
        out.t0 = i; out.t1 = fe; out.text = t; out.inner_for_off = T[fi].off; out.outer = ho.var; out.inner = hi.var;
        out.what = "nest over " + ho.var + ", " + hi.var + ": loops exchanged, " + (ntemps.empty() ? "" : std::to_string(ntemps.size()) + " scalar(s) as rows, ") + (peel ? "first pass on its own, " : "") + (n_loops > 1 ? std::to_string(n_loops) + " inner loops, " : "") + std::to_string(n_tests) + " range test(s)";
        return true;
    }

    // ---------- statements of the loop body ----------
    // `X >= e ? X : e` (any of < > <= >=, either way round), X the scalar or invariant element that is
    // assigned: a running maximum ('M') or minimum ('m') with e. 0: something else.
    template <class IsX>
    char min_max(int n, IsX isx, int& e, bool* skips_nan = nullptr) const {
        const Node& v = N[n];
        if (v.op != Node::COND || v.c < 0) return 0;
        const Node& cn = N[v.c];
        if (!(cn.op == Node::LT || cn.op == Node::GT || cn.op == Node::LE || cn.op == Node::GE)) return 0;
        const bool cl = isx(cn.a), cr = isx(cn.b), al = isx(v.a), ar = isx(v.b);
        if (cl == cr || al == ar) return 0;
        const int o = cl ? cn.b : cn.a, oa = al ? v.b : v.a;
        auto bare = [&](int k) {   // the spelling without outer parentheses
            uint32_t a = N[k].t0, b = N[k].t1;
            while (b > a + 1 && is(a, "(") && match_close(a) == b - 1) { a++; b--; }
            std::string t;
            for (uint32_t q = a; q < b; q++) { t += std::string(tx(q)); t += ' '; }
            return t;
        };
        if (N[o].t1 <= N[o].t0 || bare(o) != bare(oa)) return 0;
        // the condition says X is the greater one, and then X is taken: maximum
        const bool x_greater = (cn.op == Node::GT || cn.op == Node::GE) == cl;
        e = o;
        if (skips_nan) *skips_nan = ar;          // (a comparison with a NaN is false: the second one is taken)
        return x_greater == al ? 'M' : 'm';
    }
    bool statement() {
        if (fail) return false;
        if (eat(";")) return true;
        if (is(pos, "{")) return block();
        if (is(pos, "if") && is(pos + 1, "(")) return if_else();
        // a temporary declared in the body
        if (is_id(pos)) {
            const std::string_view v = tx(pos);
            const Sym* t = find(v);
            const bool typeish = v == "unsigned" || v == "signed" || v == "short" || v == "int" || v == "long" || v == "float" ||
                                 v == "double" || v == "const" || v == "char" || (t && t->is_typedef && temp_of(v) < 0);
            if (typeish) {
                uint32_t q = pos; Sym b; bool td = false, ex = false;
                if (!specs(q, b, td, ex) || td || ex || b.vol || b.ptr || b.dims || b.k == K_NONE || (ksize(b.k) < 4 && !opt.bytes)) return (bad("declaration in the body"), false);
                narrow_temp |= ksize(b.k) < 4;
                std::string tq = text(pos, q);   // the type without qualifiers, for the compile-time check
                const std::string ttext = tq;
                for (const char* w : {"const ", "register "}) { size_t f; while ((f = tq.find(w)) != std::string::npos) tq.erase(f, strlen(w)); }
                cast_checks.insert(kcheck(tq, b.k, true));
                for (;;) {   // `= e` or nothing (a variable that the statements below assign), and more names after a comma
                    if (!is_name(q) || !(is(q + 1, "=") || is(q + 1, ",") || is(q + 1, ";"))) return (bad("declaration in the body"), false);
                    const std::string name(tx(q));
                    if (temp_of(name) >= 0 || name == var) return (bad("temporary declared twice"), false);
                    pos = q + 1;
                    Temp t; t.name = name; t.k = b.k; t.type_text = ttext;
                    if (eat("=")) {
                        int e = ternary(); if (e < 0) return false;
                        temps.push_back(t);
                        Stmt st; st.k = Stmt::TEMPSET; st.temp = (int)temps.size() - 1; st.val = e;
                        stmts.push_back(st);
                    } else { t.assigned = false; temps.push_back(t); }
                    if (eat(";")) return true;
                    if (!eat(",")) return (bad("declaration in the body"), false);
                    q = pos;
                }
            }
        }
        // lvalue op expr ;
        const uint32_t t0 = pos;
        const bool paren = is(pos, "(");   // `(x[i]) = e;`, as macros write it
        if (!is_name(pos) && !paren) return (bad("statement"), false);
        const std::string name(paren ? std::string_view() : tx(pos));
        const int ti = temp_of(name);
        if (!paren && ti < 0 && !is(pos + 1, "[") && is(pos + 1, "=") &&
            !(is(pos + 2, name.c_str()) && (is(pos + 3, "+") || is(pos + 3, "|") || is(pos + 3, "^") || is(pos + 3, "&")))) {
            // `t = e;` with t declared outside the loop: a temporary, if every iteration assigns it
            // before reading it. Its value after the loop is the last iteration's: the vector loop
            // then always leaves the last iteration to the scalar loop.
            const Sym* sy = find(name);
            if (!sy || name == var) return (bad("statement"), false);
            if (sy->ptr || sy->dims || sy->vol || sy->is_typedef || sy->k == K_NONE || (ksize(sy->k) < 4 && !opt.bytes) || !sy->local || addr_taken.count(name))
                return (bad("assignment to a variable that is not a local temporary of 4 or 8 bytes"), false);
            narrow_temp |= ksize(sy->k) < 4;
            const Kind tk = sy->k;
            const bool read_before = scal_names.count(name) > 0;
            const uint32_t at = pos;
            pos += 2;
            int e = ternary(); if (e < 0) return false;
            if (!eat(";")) return (bad("statement"), false);
            {
                Stmt st; int v = -1;
                st.op = min_max(e, [&](int n) { return N[n].op == Node::SCAL && N[n].ref < 0 && N[n].name == name; }, v, &st.skips_nan);
                if (st.op && !read_before && !in_cond) {
                    scal_names.erase(name);   // (its uses in the expression are part of the form)
                    std::set<std::string> below; names_in(v, below);
                    if (below.count(name)) scal_names.insert(name);
                    st.k = Stmt::REDUCE; st.acc = name; st.val = v; st.acc_toks.push_back(at);
                    stmts.push_back(st);
                    return true;
                }
            }
            if (scal_names.count(name) || idx_names.count(name)) return (bad("a variable assigned in the loop is read before the assignment (its value comes from the iteration before)"), false);
            Temp t; t.name = name; t.k = tk; t.outer = true;
            temps.push_back(t);
            Stmt st; st.k = Stmt::TEMPSET; st.temp = (int)temps.size() - 1; st.val = e;
            stmts.push_back(st);
            return true;
        }
        if (!paren && ti < 0 && !is(pos + 1, "[") && !(opt.members && (is(pos + 1, ".") || is(pos + 1, "->")))) {
            // a reduction: acc += e, acc -= e, acc |= e, acc &= e, acc ^= e, acc = acc + e, acc++
            const Sym* sy = find(name);
            if (!sy || name == var) return (bad("assignment to the counter or an unknown name"), false);
            Stmt st; st.k = Stmt::REDUCE; st.acc = name; st.acc_toks.push_back(pos);
            pos++;
            int e = -1;
            if (eat("++")) { st.op = '+'; e = lit_one(); }
            else if (eat("--")) { st.op = '-'; e = lit_one(); }
            else {
                const std::string_view o = tx(pos);
                if (o == "+=" || o == "-=" || o == "|=" || o == "&=" || o == "^=") { st.op = o[0]; pos++; e = ternary(); }
                else if (o == "=" && is(pos + 1, name.c_str()) && (is(pos + 2, "+") || is(pos + 2, "|") || is(pos + 2, "^") || is(pos + 2, "&"))) {
                    st.op = s[T[pos + 2].off]; st.acc_toks.push_back(pos + 1); pos += 3;
                    // acc = acc + e: e must be the whole right operand (a product or looser would regroup otherwise)
                    e = (st.op == '+') ? binary(9) : (st.op == '&') ? binary(5) : (st.op == '^') ? binary(4) : binary(3);
                    // `acc = acc ^ a ^ b`, `acc = acc + a - b`: integers may be added up in any order (the types are looked at below)
                    while (opt.counter && e >= 0 && kint(sy->k) && (is(pos, std::string(1, st.op).c_str()) || (st.op == '+' && is(pos, "-")))) {
                        const Node::Op no = is(pos, "-") ? Node::SUB : st.op == '+' ? Node::ADD : st.op == '&' ? Node::AND : st.op == '^' ? Node::XOR : Node::OR;
                        pos++;
                        const int b = (st.op == '+') ? binary(9) : (st.op == '&') ? binary(5) : (st.op == '^') ? binary(4) : binary(3);
                        if (b < 0) return false;
                        e = mk(no, e, b, t0);
                        st.chain = true;
                    }
                    if (e >= 0 && !is(pos, ";")) return (bad("accumulator update is not acc = acc op value"), false);
                }
                else return (bad("statement"), false);
            }
            if (e < 0) return false;
            if (!eat(";")) return (bad("statement"), false);
            st.val = e;
            stmts.push_back(st);
            return true;
        }
        int lv;
        if (ti >= 0) { pos++; lv = mk(Node::TEMP, -1, -1, t0); N[lv].ref = ti; N[lv].k = temps[ti].k; }   // (not a read)
        else lv = primary();
        if (lv < 0) return false;
        const std::string_view o = tx(pos);
        char op = 0;
        if (o == "=") op = '=';
        else if (o == "+=" || o == "-=" || o == "*=" || o == "/=" || o == "&=" || o == "|=" || o == "^=") op = o[0];
        else if (o == "<<=") op = 'l';
        else if (o == ">>=") op = 'r';
        else return (bad("statement"), false);
        const uint32_t eq = pos;
        pos++;
        int e = ternary(); if (e < 0) return false;
        const uint32_t semi = pos;
        if (!eat(";")) return (bad("statement"), false);
        if (N[lv].op == Node::SCAL && N[lv].ref >= 0) {
            if (in_cond) return (bad("conditional store"), false);
            // the target is an invariant element: kept in a variable for the whole loop (see loop())
            Stmt st; st.k = Stmt::ISTORE; st.iref = N[lv].ref; st.lvn = lv; st.val = e; st.op = op;
            irefs[st.iref].stored = true;
            stmts.push_back(st);
            return true;
        }
        if (ti >= 0) {
            if (op != '=' && !temps[ti].assigned) return (bad("a variable is read where it may not have been assigned in this iteration"), false);
            temps[ti].assigned = true;
        }
        if (op != '=') {
            const Node::Op bo = op == '+' ? Node::ADD : op == '-' ? Node::SUB : op == '*' ? Node::MUL : op == '/' ? Node::DIV : op == '&' ? Node::AND :
                                op == '|' ? Node::OR : op == '^' ? Node::XOR : op == 'l' ? Node::SHL : Node::SHR;
            // the old value is read again: a second node for the same element
            Node again = N[lv]; N.push_back(again);
            Node b; b.op = bo; b.a = (int)N.size() - 1; b.b = e; b.t0 = t0; b.t1 = pos;
            N.push_back(b); e = (int)N.size() - 1;
        }
        Stmt st; st.val = e;
        if (N[lv].op == Node::TEMP) { st.k = Stmt::TEMPSET; st.temp = N[lv].ref; }
        else if (N[lv].op == Node::REF) { st.k = Stmt::STORE; st.ref = N[lv].ref; refs[st.ref].stored = true; must_store.insert(st.ref); st.eq_tok = eq; st.end_tok = semi; }
        else return (bad("assignment target"), false);
        stmts.push_back(st);
        return true;
    }
    // `{ ... }` inside the body: its statements; the names it declares end with it
    bool block() {
        const size_t t0 = temps.size();
        pos++;
        while (!is(pos, "}")) if (pos >= lim || !statement()) return (bad("block"), false);
        pos++;
        for (size_t t = t0; t < temps.size(); t++) if (!temps[t].outer) temps[t].name.clear();
        return true;
    }
    // `e > m) m = e;` (any of < > <= >=, m on either side, braces allowed) behind `if (`: a running maximum or minimum
    bool running_extreme() {
        const std::set<std::string> scal_before = scal_names;
        int c = ternary();
        if (c < 0 || !eat(")")) return false;
        const Node cn = N[c];
        if (!(cn.op == Node::LT || cn.op == Node::GT || cn.op == Node::LE || cn.op == Node::GE)) return false;
        const bool braces = eat("{");
        if (!is_name(pos) || !is(pos + 1, "=")) return false;
        const std::string m(tx(pos));
        const bool m_left = N[cn.a].op == Node::SCAL && N[cn.a].name == m, m_right = N[cn.b].op == Node::SCAL && N[cn.b].name == m;
        if (m_left == m_right || temp_of(m) >= 0 || m == var) return false;
        const int other = m_left ? cn.b : cn.a;
        const std::string etext = text(N[other].t0, N[other].t1);
        pos += 2;
        const uint32_t e0 = pos;
        int e = ternary(); if (e < 0) return false;
        if (text(e0, pos) != etext && "(" + text(e0, pos) + ")" != etext && text(e0, pos) != "(" + etext + ")") return false;
        if (!eat(";") || (braces && !eat("}")) || is(pos, "else")) return false;
        const bool greater = cn.op == Node::GT || cn.op == Node::GE;      // e > m: maximum; m > e: minimum
        Stmt st; st.k = Stmt::REDUCE; st.acc = m; st.val = e; st.op = (greater != m_left) ? 'M' : 'm';
        stmts.push_back(st);
        if (!scal_before.count(m)) scal_names.erase(m);   // its use in the condition is part of the form
        return true;
    }
    int node(const Node& n) { N.push_back(n); return (int)N.size() - 1; }
    // `if (c) A` and `if (c) A else B`, both sides computed in every lane. A side changes only the lanes
    // that take it, so the statements of the two may be interleaved in any way that keeps each side's
    // order: assignments to the same target are paired into one, `X = c ? a : b`; one that has no
    // partner keeps the old value in the other lanes, `X = c ? a : X` (for an element: only when every
    // path stores to it, see must_store; no store is made up). An accumulator gets the condition instead:
    // the other lanes add nothing. The condition is computed once, before either side can change what
    // it reads.
    bool if_else() {
        pos += 2;
        if (!in_cond) {
            const uint32_t p0 = pos;
            const auto N0 = N; const auto refs0 = refs; const auto irefs0 = irefs; const auto scal0 = scal_names, idx0 = idx_names, cast0 = cast_checks;
            const auto must0 = must;
            auto back = [&]() {
                pos = p0; N = N0; refs = refs0; irefs = irefs0; scal_names = scal0; idx_names = idx0; cast_checks = cast0; must = must0;
                fail = false; why.clear(); in_cond = false; in_idx = false;
            };
            if (running_extreme()) return true;
            back();
            if (opt.bytes && !nest_mode) { if (set_flag()) return true; back(); }
        }
        int c = ternary(); if (c < 0) return false;
        if (!eat(")")) return (bad("condition"), false);
        const bool outer_cond = in_cond;
        const size_t s0 = stmts.size(), t0 = temps.size();
        const auto must0 = must, store0 = must_store;
        std::vector<bool> set0, setA;
        for (auto& t : temps) set0.push_back(t.assigned);
        in_cond = true;
        if (!statement()) return false;
        std::vector<Stmt> A(stmts.begin() + s0, stmts.end()), B;
        stmts.resize(s0);
        const auto mustA = must, storeA = must_store;
        must = must0; must_store = store0;
        for (size_t t = 0; t < temps.size(); t++) { setA.push_back(temps[t].assigned); temps[t].assigned = t < t0 && set0[t]; }
        if (is(pos, "else") && pos < lim) {
            pos++;
            if (!statement()) return false;
            B.assign(stmts.begin() + s0, stmts.end());
            stmts.resize(s0);
        }
        in_cond = outer_cond;
        must = both(must, mustA); must_store = both(must_store, storeA);
        for (size_t t = 0; t < temps.size(); t++) temps[t].assigned = temps[t].assigned && t < setA.size() && setA[t];

        // variables declared inside a side, and conditions: nobody else sees them
        auto own = [&](const Stmt& st) { return st.k == Stmt::TEMPSET && (temps[st.temp].mask || ((size_t)st.temp >= t0 && !temps[st.temp].outer)); };
        auto sum = [](const Stmt& st) { return st.op == '+' || st.op == '-'; };
        auto pairs = [&](const Stmt& a, const Stmt& b) {
            if (a.k != b.k || own(a) || own(b)) return false;
            if (a.k == Stmt::STORE) return a.ref == b.ref;
            if (a.k == Stmt::TEMPSET) return a.temp == b.temp;
            return a.k == Stmt::REDUCE && a.acc == b.acc && a.cond < 0 && b.cond < 0 && (a.op == b.op || (sum(a) && sum(b)));
        };
        std::vector<std::pair<int, int>> plan;
        size_t j = 0;
        for (size_t i = 0; i < A.size(); i++) {
            size_t m = j;
            while (m < B.size() && !pairs(A[i], B[m])) m++;
            if (m < B.size()) { while (j < m) plan.push_back({-1, (int)j++}); plan.push_back({(int)i, (int)j++}); }
            else plan.push_back({(int)i, -1});
        }
        while (j < B.size()) plan.push_back({-1, (int)j++});
        int mt = -1;
        if (plan.size() > 1) {
            Temp t; t.mask = true; t.k = K_I32;
            temps.push_back(t); mt = (int)temps.size() - 1;
            Stmt st; st.k = Stmt::TEMPSET; st.temp = mt; st.val = c;
            stmts.push_back(st);
        }
        auto mask = [&]() { if (mt < 0) return c; Node n; n.op = Node::MASK; n.ref = mt; return node(n); };
        for (auto& pr : plan) {
            const bool first = pr.first >= 0, two = first && pr.second >= 0;
            Stmt st = first ? A[pr.first] : B[pr.second];
            if (own(st)) { stmts.push_back(st); continue; }
            Node n; n.op = Node::COND; n.assign = 1;
            if (st.k == Stmt::REDUCE) {
                if (st.op == 'M' || st.op == 'm') return (bad("minimum or maximum under a condition"), false);
                if (!two) {
                    int m = mask();
                    if (!first) { Node x; x.op = Node::LNOT; x.a = m; m = node(x); }
                    if (st.cond >= 0) { Node x; x.op = Node::LAND; x.a = m; x.b = st.cond; m = node(x); }
                    st.cond = m;
                    stmts.push_back(st); continue;
                }
                const Stmt& b = B[pr.second];
                const Sym* sy = find(st.acc);
                if (!sy || sy->k == K_NONE) return (bad("accumulator is not an arithmetic variable"), false);
                n.assign = 2; n.to = sy->k;
                if (st.op != b.op) { n.negated = st.op == '-' ? 1 : 2; st.op = '+'; }
                st.acc_toks.insert(st.acc_toks.end(), b.acc_toks.begin(), b.acc_toks.end());
            } else if (st.k == Stmt::STORE) { n.to = refs[st.ref].sym.k; st.cond_store = true; }
            else if (st.k == Stmt::TEMPSET) n.to = temps[st.temp].k;
            else return (bad("conditional store"), false);
            n.a = st.val; n.b = two ? B[pr.second].val : -1;
            if (!two) {   // the other lanes keep what they have
                Node old; old.k = n.to;
                if (st.k == Stmt::STORE) { old.op = Node::REF; old.ref = st.ref; old.cond_ctx = true; }
                else { old.op = Node::TEMP; old.ref = st.temp; }
                n.b = node(old);
                if (!first) std::swap(n.a, n.b);
            }
            n.c = mask();
            st.val = node(n);
            stmts.push_back(st);
        }
        return true;
    }
    int lit_one() { Node n; n.op = Node::LIT; n.k = K_I32; n.ival = 1; n.inv = true; n.t0 = n.t1 = pos; N.push_back(n); return (int)N.size() - 1; }

    // The loop at token i (`for`), ending before token fe. True: `out` replaces it.
    bool loop(uint32_t i, uint32_t fe, std::string& out, std::string& what) {
        N.clear(); refs.clear(); irefs.clear(); temps.clear(); stmts.clear(); scal_names.clear(); idx_names.clear(); cast_checks.clear(); path_via.clear(); row_ptrs.clear(); uses_counter = false; byte_on = narrow_temp = set_flags = false;
        inv_reg.clear(); load_reg.clear(); ref_uses.clear(); pre.clear(); body.clear(); post.clear();
        fail = false; in_idx = false; in_cond = false; why.clear(); ones_reg = -1; cur_copy = 0; past_header = false;
        const uint32_t lp = i + 1, rp = match_close(lp);
        if (rp >= fe) return false;
        // ---- header: for (init; var < bound; var++) ----
        uint32_t s1 = lp + 1;
        while (s1 < rp && !is(s1, ";")) s1 = skip_group(s1);
        uint32_t s2 = s1 + 1;
        while (s2 < rp && !is(s2, ";")) s2 = skip_group(s2);
        if (s1 >= rp || s2 >= rp) return false;
        const std::string init = text(lp + 1, s1);
        // the counter: declared in the header (`int i = ...`) or assigned there (`i = ...`), or just named in the condition
        bool declared = false; Sym vs; uint32_t var_tok = 0;
        {
            uint32_t q = lp + 1; Sym b; bool td = false, ex = false;
            if (q < s1 && specs(q, b, td, ex)) {
                if (td || ex || b.ptr || b.dims || !is_name(q) || !is(q + 1, "=")) return false;
                for (uint32_t j = q + 2; j < s1; j = skip_group(j)) if (is(j, ",")) return false;
                var = std::string(tx(q)); var_tok = q; vs = b; vs.local = true; declared = true;
            }
        }
        // condition
        uint32_t c0 = s1 + 1;
        if (!declared) {
            if (!is_name(c0)) return false;
            var = std::string(tx(c0));
            const Sym* sy = find(var);
            if (!sy) return false;
            vs = *sy;
            if (s1 > lp + 1) {   // an init expression must be an assignment to the counter (or anything not touching it)
                if (!(is(lp + 1, var.c_str()) && is(lp + 2, "="))) { for (uint32_t j = lp + 1; j < s1; j++) if (is(j, var.c_str())) return false; }
                for (uint32_t j = lp + 1; j < s1; j = skip_group(j)) if (is(j, ",")) return false;
            }
        }
        // (`for (j = n - 1; j >= b; j--)`: no vector loop, but elements can be kept in registers)
        const bool down = is(c0, var.c_str()) && (is(c0 + 1, ">") || is(c0 + 1, ">="));
        loop_down = down;
        const bool rev = var.compare(0, 5, "__gvr") == 0;          // the upward copy of a downward loop, see upwards()
        if (!(is(c0, var.c_str()) && (down || is(c0 + 1, "<") || is(c0 + 1, "<=")))) return false;
        const bool incl = is(c0 + 1, "<=") || is(c0 + 1, ">=");   // `i <= b`: one more iteration (counted in 64 bits, so b + 1 cannot wrap)
        if (vs.ptr || vs.dims || vs.vol || !vs.local || !(vs.k == K_I32 || vs.k == K_U32 || vs.k == K_I64 || vs.k == K_U64)) return false;
        if (addr_taken.count(var)) return false;
        var_k = vs.k;
        // step
        {
            const uint32_t a = s2 + 1, n = rp - a;
            const char* const pp = down ? "--" : "++"; const char* const pe = down ? "-=" : "+="; const char* const p1 = down ? "-" : "+";
            const bool ok = (n == 2 && is(a, var.c_str()) && is(a + 1, pp)) || (n == 2 && is(a, pp) && is(a + 1, var.c_str())) ||
                            (n == 3 && is(a, var.c_str()) && is(a + 1, pe) && is(a + 2, "1")) ||
                            (n == 5 && is(a, var.c_str()) && is(a + 1, "=") && is(a + 2, var.c_str()) && is(a + 3, p1) && is(a + 4, "1"));
            if (!ok) return false;
            if (down && kunsigned(var_k)) return false;
        }
        past_header = true;   // from here on a failure has a reason worth reporting
        // The header's scope: the counter hides any outer variable of the same name.
        scopes.emplace_back();
        if (declared) define(tx(var_tok), vs);   // (the key must be a view into the source text)
        struct Pop { Rewriter* r; ~Pop() { r->scopes.pop_back(); } } pop{this};
        // bound: an invariant integer expression
        pos = c0 + 2; lim = s2;
        in_idx = true;   // same restrictions as a subscript: integer names and constants, no array elements
        const std::string saved_var = var; var = "\x01";   // the counter itself may not appear in the bound
        int bnd = ternary();
        var = saved_var; in_idx = false;
        if (bnd < 0 || pos != s2) { bad("bound is not an invariant integer expression"); return false; }
        { bool ok = true; if (lin(bnd, ok) != 0 || !ok) { bad("bound is not an invariant integer expression"); return false; } }
        for (uint32_t j = c0 + 2; j < s2; j++) if (is(j, var.c_str())) { bad("bound uses the counter"); return false; }
        const std::string bound = text(c0 + 2, s2);
        const Kind bound_k = bound_kind(bnd);
        if (bound_k == K_NONE || (down && kunsigned(bound_k))) { bad("bound type"); return false; }
        const_trip = -1;
        {   // `i = 3; i < 16`: both ends are constants, the trip count is known here
            long a = 0, b = 0;
            uint32_t from = s1;
            while (from > lp + 1 && !is(from - 1, "=") && !is(from - 1, ",")) from--;
            if (!down && from >= lp + 3 && is(from - 1, "=") && is(from - 2, var.c_str()) && const_int(from, s1, a) && const_int(c0 + 2, s2, b)) const_trip = std::max(0L, b - a + (incl ? 1 : 0));
        }
        std::set<std::string> bound_names = idx_names;
        must.clear(); must_store.clear();
        // ---- body ----
        pos = rp + 1; lim = fe;
        const bool braces = eat("{");
        if (braces) lim = fe - 1;
        while (pos < lim && !fail) { if (!statement()) return false; }
        if (fail || stmts.empty()) { bad("empty body"); return false; }
        if (braces && !(pos == fe - 1 && is(pos, "}"))) { bad("body"); return false; }
        for (size_t x = 0; x < irefs.size(); x++) if (!must.count(must_iref + (int)x)) { bad("invariant element read under a condition"); return false; }
        for (auto& t : temps) if (t.outer && !t.assigned) { bad("a variable keeps its value from an earlier iteration on some path"); return false; }

        // sqrt can write errno, an `int` somewhere in the C library's memory. The vector loop makes
        // that one write after the loop and the promoted elements are read before it, so nothing the
        // loop reaches through a pointer may be that object: with sqrt in the body, no element of
        // `int` or character type through a pointer (an lvalue of another type cannot name errno).
        {
            bool has_sqrt = false;
            for (auto& n : N) if (n.op == Node::SQRT) has_sqrt = true;
            auto may_be_errno = [](const Sym& sy) { return (sy.ptr > 0 || sy.param) && (ksize(sy.k) == 1 || sy.k == K_I32 || sy.k == K_U32); };
            if (has_sqrt) {
                for (auto& r : refs) if (may_be_errno(r.sym)) { bad("sqrt next to int or char elements through a pointer (errno)"); return false; }
                for (auto& r : irefs) if (may_be_errno(r.sym)) { bad("sqrt next to int or char elements through a pointer (errno)"); return false; }
            }
        }

        // ---- what the loop assigns besides array elements that move with the counter ----
        // (a) accumulators that are not registers: globals, statics, locals whose address is taken
        // (b) elements with invariant subscripts: `x[i] += A[i][j] * y[j]` in a loop over j
        // Both are "promoted": read into a new local before the loop, updated there, written back
        // after it. That is the same computation in the same order as long as nothing else the loop
        // reads or writes is that memory, which the guard tests at run time.
        const std::string lid = std::to_string(loop_id);
        syn_acc.clear();
        for (auto& st : stmts) if (st.k == Stmt::REDUCE) {
            const Sym* sy = find(st.acc);
            if (!sy || sy->ptr || sy->dims || sy->vol || sy->is_typedef || sy->k == K_NONE || temp_of(st.acc) >= 0) { bad("accumulator is not an arithmetic variable"); return false; }
            if (sy->local && !addr_taken.count(st.acc)) continue;
            if (st.op == 'M' || st.op == 'm') { bad("minimum or maximum kept in a variable that is global or has its address taken"); return false; }
            if (st.cond >= 0) { bad("conditional update of a variable that is global or has its address taken"); return false; }
            if (scal_names.count(st.acc) || idx_names.count(st.acc)) { bad("accumulator read elsewhere in the loop"); return false; }
            int x = -1;
            for (size_t i = 0; i < irefs.size(); i++) if (irefs[i].text == st.acc) x = (int)i;
            if (x < 0) { IRef ir; ir.name = st.acc; ir.text = st.acc; ir.sym = *sy; ir.stored = true; ir.pure = true; irefs.push_back(ir); x = (int)irefs.size() - 1; }
            for (uint32_t t : st.acc_toks) irefs[x].occ.push_back({t, t + 1});
            st.iref = x;
        }
        int n_pe = 0; bool all_pure = true;
        for (size_t x = 0; x < irefs.size(); x++) {
            IRef& ir = irefs[x];
            if (!ir.stored) continue;
            if (ir.text != ir.name) {   // an element: is every use of it one accumulation?
                size_t uses = 0; bool pure = true;
                auto isx = [&](int n) { return n >= 0 && N[n].op == Node::SCAL && N[n].ref == (int)x; };
                for (auto& st : stmts) if (st.k == Stmt::ISTORE && st.iref == (int)x) {
                    if (st.op == '+' || st.op == '-' || st.op == '|' || st.op == '&' || st.op == '^') uses += 1;
                    else if (st.op == '=') {
                        const Node& v = N[st.val];
                        const bool comm = v.op == Node::ADD || v.op == Node::OR || v.op == Node::XOR || v.op == Node::AND;
                        if ((comm || v.op == Node::SUB) && isx(v.a) && !isx(v.b)) uses += 2;
                        else if (comm && isx(v.b) && !isx(v.a)) uses += 2;
                        else if (int e = -1; ksize(ir.sym.k) == 4 && min_max(st.val, isx, e)) uses += 3;
                        else pure = false;
                    } else pure = false;
                }
                ir.pure = pure && uses == ir.occ.size();
            }
            ir.local = "__gvA" + lid + "_" + std::to_string(x);
            n_pe++;
            if (ir.pure) syn_acc[ir.local] = ir.sym.k; else all_pure = false;
        }
        const bool has_pe = n_pe > 0;
        if (all_pure) {
            for (auto& st : stmts) {
                if (st.k == Stmt::ISTORE) {
                    const int x = st.iref;
                    if (st.op == '=') {
                        const Node& v = N[st.val];
                        if (int e = -1; char mm = min_max(st.val, [&](int n) { return N[n].op == Node::SCAL && N[n].ref == x; }, e, &st.skips_nan)) {
                            st.op = mm; st.val = e;
                            st.k = Stmt::REDUCE; st.acc = irefs[x].local;
                            continue;
                        }
                        const bool x_left = N[v.a].op == Node::SCAL && N[v.a].ref == x;
                        st.op = v.op == Node::ADD ? '+' : v.op == Node::SUB ? '-' : v.op == Node::OR ? '|' : v.op == Node::XOR ? '^' : '&';
                        st.val = x_left ? v.b : v.a;
                    }
                    st.k = Stmt::REDUCE; st.acc = irefs[x].local;
                } else if (st.k == Stmt::REDUCE && st.iref >= 0) st.acc = irefs[st.iref].local;
            }
        }

        // ---- checks that hold for the vector loop and for the scalar loop with promoted elements ----
        bool has_store = false;
        for (auto& st : stmts) if (st.k == Stmt::STORE) has_store = true;
        const bool writes = has_store || has_pe;
        // Every name the loop reads must hold still while the loop writes memory. A local whose
        // address is never taken does (`reg`: the compiler checks that claim again, VI_ISREG); anything
        // else is read once before the loop and its address goes into the guard (`mem`).
        std::set<std::string> all_scal = scal_names; all_scal.insert(idx_names.begin(), idx_names.end());
        std::set<std::string> reg, mem;
        for (auto& nm : all_scal) {
            const Sym* sy = find(nm);
            if (!sy || sy->vol) { bad("volatile name"); return false; }
            for (auto& ir : irefs) if (ir.stored && ir.text == nm) { bad("accumulator read elsewhere in the loop"); return false; }
            if (sy->local && !addr_taken.count(nm)) reg.insert(nm); else mem.insert(nm);
        }
        for (auto& nm : path_via) {
            const Sym* sy = find(nm);
            if (!sy || sy->vol) { bad("volatile name"); return false; }
            if (temp_of(nm) >= 0) { bad("name used two ways"); return false; }
            for (auto& st : stmts) if (st.k == Stmt::REDUCE && st.acc == nm) { bad("name used two ways"); return false; }
            if (sy->ptr + sy->dims == 0) continue;           // (a structure itself: nothing is read from it on the way)
            if (sy->local && !addr_taken.count(nm)) reg.insert(nm); else mem.insert(nm);
        }
        mem.insert(row_ptrs.begin(), row_ptrs.end());
        auto base_name = [&](const std::string& name, const Sym& sy) {
            const bool ptrvar = sy.ptr >= 1 || (sy.dims > 0 && sy.param);   // a true array cannot be assigned to
            if (!ptrvar) return;
            if (sy.local && !addr_taken.count(name)) reg.insert(name); else mem.insert(name);
        };
        for (auto& r : irefs) {
            if (r.sym.vol) { bad("volatile array"); return false; }
            if (temp_of(r.name) >= 0) { bad("name used two ways"); return false; }
            for (auto& st : stmts) if (st.k == Stmt::REDUCE && st.iref < 0 && st.acc == r.name) { bad("name used two ways"); return false; }
            if (r.text != r.name) base_name(r.name, r.sym);
        }
        for (auto& r : refs) {
            if (r.sym.vol) { bad("volatile array"); return false; }
            if (temp_of(r.name) >= 0) { bad("name used two ways"); return false; }
            for (auto& st : stmts) if (st.k == Stmt::REDUCE && st.iref < 0 && st.acc == r.name) { bad("name used two ways"); return false; }
            base_name(r.name, r.sym);
        }
        std::set<std::string> local_accs;   // accumulators that are register variables of the source
        for (auto& st : stmts) if (st.k == Stmt::REDUCE && st.iref < 0) local_accs.insert(st.acc);
        // (an accumulator used as a subscript or a value would not be invariant: `d[j] = a[i]; j++;`)
        for (auto& a : local_accs) if (scal_names.count(a) || idx_names.count(a)) { bad("accumulator read elsewhere in the loop"); return false; }
        bool keep_last = false;
        for (auto& t : temps) if (t.outer) { keep_last = true; if (local_accs.count(t.name)) { bad("name used two ways"); return false; } }

        groups.clear();
        for (auto& r : refs) {
            r.group = -1;
            for (size_t gi = 0; gi < groups.size(); gi++) if (groups[gi] == r.group_text) r.group = (int)gi;
            if (r.group < 0) { groups.push_back(r.group_text); r.group = (int)groups.size() - 1; }
        }
        bound_text = bound;
        const std::string cnt = down ? "((long)(" + var + ") - (long)(" + bound + ")" + (incl ? " + 1)" : ")")
                                     : "((long)(" + bound + ") - (long)(" + var + ")" + (incl ? " + 1)" : ")");

        // ---- the vector loop, if there can be one ----
        std::set<std::string> accs;
        int unroll = 1;
        std::string vec;
        auto try_vector = [&]() -> bool {
            if (down) { bad("the counter runs downwards"); return false; }
            if (!all_pure) { bad("an element with invariant subscripts is assigned in a way that is not an accumulation"); return false; }
            for (auto& st : stmts) if (st.k == Stmt::REDUCE) accs.insert(st.acc);
            if (byte_loop(keep_last, vec, true)) return true;
            if (narrow_temp) { bad("declaration in the body"); return false; }
            if (set_flags) { bad("a variable assigned under a condition lives on"); return false; }
            // typing
            std::vector<int> roots;                   // the values before they are converted to what they are stored as
            avg_mode = slim_mode = word_mode = word_both = quarter = false; temp_range.clear();
            for (auto& st : stmts) {
                // `(uint8_t)(...)` at the top of a value stored to a same-sized element is the store's own truncation
                if (st.k == Stmt::STORE && N[st.val].op == Node::CAST && ksize(N[st.val].k) < 4 && ksize(N[st.val].k) == ksize(refs[st.ref].sym.k))
                    { N[st.val].k = K_NONE; st.val = N[st.val].a; }
                if (st.k == Stmt::TEMPSET && temps[st.temp].mask) {
                    st.val = tymask(st.val); if (st.val < 0) return false;
                    temps[st.temp].k = N[st.val].k;
                    continue;
                }
                int v = ty(st.val); if (v < 0) return false;
                if ((v = number(v, st.k == Stmt::STORE ? refs[st.ref].sym.k : st.k == Stmt::TEMPSET ? temps[st.temp].k : acc_kind(st.acc))) < 0) return false;
                if (st.cond >= 0) { st.cond = tymask(st.cond); if (st.cond < 0) return false; }
                roots.push_back(v);
                if (st.k == Stmt::STORE) {
                    const Kind ek = refs[st.ref].sym.k;
                    Kind vk = N[v].k;
                    if (ksize(ek) < 4 && kint(vk) && ksize(vk) == 4 && !N[v].inv) { st.lane = vk; }   // narrowing store
                    else { v = conv(v, ek); if (v < 0) return false; st.lane = ek; }
                } else if (st.k == Stmt::TEMPSET) {
                    v = conv(v, temps[st.temp].k); if (v < 0) return false;
                } else {
                    const Kind ak = acc_kind(st.acc);
                    const Kind c = kcommon(ak, N[v].k);
                    // (joined, two 32-bit terms would be added in 32 bits, where the source adds each to a 64-bit sum)
                    if (st.chain && (ksize(ak) > 4 || !kint(c))) { bad("several terms for a 64-bit or floating-point accumulator"); return false; }
                    const bool mm = st.op == 'M' || st.op == 'm';
                    if (mm && c == K_U64) { bad("unsigned 64-bit minimum or maximum"); return false; }
                    // (kept in 8 or 16 bits every step would cut the value, unless the elements are of that type themselves)
                    if (mm && ksize(ak) < 4 && !(N[v].k == ak || (N[v].op == Node::CONV && N[N[v].a].k == ak))) { bad("minimum or maximum kept in 8 or 16 bits"); return false; }
                    if (kfloat(c)) {
                        if (ak != c) { bad("floating-point reduction that is rounded to a narrower type"); return false; }
                        // Without leave to reorder: the terms in vectors, their sum one lane after the other, in the order of the source.
                        // That pays when there is something to compute besides the sum.
                        if (mm) {
                            if (st.cond >= 0) { bad("minimum or maximum under a condition"); return false; }
                            if (has_store) { bad("floating-point minimum or maximum in a loop that stores"); return false; }      // (the loop may have to run again)
                        } else if (!opt.fp_reassoc) {
                            if ((st.op != '+' && st.op != '-') || st.cond >= 0 || !computes(v)) { bad("floating-point reduction (needs -fvectorize-fp-reassoc)"); return false; }
                            st.ordered = true;
                        }
                    }
                    else if (!kint(ak)) { bad("accumulator type"); return false; }
                    if (c == K_F32 || c == K_F64) { if (st.op != '+' && st.op != '-' && st.op != 'M' && st.op != 'm') { bad("accumulator operation"); return false; } }
                    st.count = st.cond >= 0 && N[v].op == Node::LIT && N[v].ival == 1 && (st.op == '+' || st.op == '-') && kint(c);
                    if (st.count && ksize(N[st.cond].k) != ksize(c)) st.count = false;
                    v = conv(v, c); if (v < 0) return false;
                    st.lane = c;
                    if (st.cond >= 0) {
                        if (ksize(N[st.cond].k) != ksize(c)) { bad("condition and accumulator of different width"); return false; }
                        if (st.op == '&') { bad("conditional &="); return false; }
                    }
                }
                st.val = v;
            }
            if (roots.size() == stmts.size() && !stmts.empty()) {
                avg_mode = true;
                for (size_t x = 0; x < stmts.size(); x++) avg_mode &= stmts[x].k == Stmt::STORE && stmts[x].cond < 0 && !stmts[x].cond_store && refs[stmts[x].ref].sym.k == K_U8 && !refs[stmts[x].ref].col && avg_tree(roots[x], false) >= 0;
                slim_mode = !avg_mode;
                int nops = 0;
                for (size_t x = 0; x < stmts.size() && slim_mode; x++) {
                    const Stmt& st = stmts[x];
                    const Kind ek = st.k == Stmt::STORE ? refs[st.ref].sym.k : K_NONE;
                    slim_mode = st.k == Stmt::STORE && st.cond < 0 && !st.cond_store && kint(ek) && ksize(ek) <= 2 && !refs[st.ref].col && ksize(ek) == ksize(refs[stmts[0].ref].sym.k) && slim_tree(roots[x], ek, false, nops) >= 0;
                }
                slim_mode &= nops > 0;
                if (slim_mode) for (size_t x = 0; x < stmts.size(); x++) { const Kind ek = refs[stmts[x].ref].sym.k; stmts[x].val = slim_tree(roots[x], ek, true, nops); stmts[x].lane = ek; }
                if (avg_mode) for (size_t x = 0; x < stmts.size(); x++) { stmts[x].val = avg_tree(roots[x], true); stmts[x].lane = K_U8; }
            }
            // one operation and one lane kind per accumulator; the accumulator appears nowhere else
            for (auto& a : accs) {
                int terms = 0; bool inorder = false;
                for (auto& st : stmts) if (st.k == Stmt::REDUCE && st.acc == a) { terms++; inorder |= st.ordered; }
                // Elements that are not next to each other have to be put together one by one: that costs what the vector saves (durbin, gramschmidt).
                if (inorder && std::any_of(refs.begin(), refs.end(), [](const auto& r) { return r.col; })) { bad("floating-point sum in order over elements that are not consecutive"); return false; }
                if (inorder && terms > 1) { bad("floating-point sum of several terms an iteration"); return false; }
                char op = 0; Kind lk = K_NONE;
                for (auto& st : stmts) if (st.k == Stmt::REDUCE && st.acc == a) {
                    const char o = st.op == '-' ? '+' : st.op;
                    if ((op && op != o) || (lk != K_NONE && lk != st.lane)) { bad("accumulator updated in two different ways"); return false; }
                    op = o; lk = st.lane;
                }
                if (scal_names.count(a) || idx_names.count(a)) { bad("accumulator read elsewhere in the loop"); return false; }
            }
            // conditionally evaluated elements must be read or written on every path of the iteration
            for (auto& st : stmts) if (st.k == Stmt::STORE && st.cond_store && !must_store.count(st.ref)) { bad("element stored only under a condition"); return false; }
            for (auto& n : N) if (n.op == Node::REF && n.cond_ctx && !must.count(n.ref)) { bad("element read only under a condition (it might not be readable in every iteration)"); return false; }
            bool twos = false;
            for (size_t x = 0; x < refs.size(); x++) if (refs[x].two) {
                twos = true;
                if (refs[x].stored) { bad("stores elements that are not consecutive"); return false; }
                if (pair_of((int)x) < 0) { bad("8- or 16-bit elements that are not consecutive"); return false; }
            }
            two_mode = twos;
            // ---- vector width ----
            int mx = 1;
            for (auto& st : stmts) {
                max_size(st.val, mx, false); max_size(st.cond, mx, false);
                if (st.k == Stmt::REDUCE) mx = std::max(mx, ksize(st.lane));
                if (st.k == Stmt::STORE && st.lane == refs[st.ref].sym.k) mx = std::max(mx, ksize(st.lane));
                if (st.k == Stmt::TEMPSET) mx = std::max(mx, ksize(temps[st.temp].k));
            }
            vf = avg_mode || slim_mode ? 8 : 32 / mx;             // (bytes and words are often computed over blocks 8 or 16 wide)
            for (auto& st : stmts) if (st.k == Stmt::STORE && st.lane != refs[st.ref].sym.k && !(vf == 8 && ksize(st.lane) == 4)) { bad("narrowing store next to 64-bit values"); return false; }
            // sums of absolute differences of unsigned bytes: vpsadbw, 32 bytes per vector
            sad_mode = !twos;
            for (auto& st : stmts) if (!sad_stmt(st)) sad_mode = false;
            if (sad_mode) { vf = 32; for (auto& st : stmts) { st.sad = true; st.lane = K_I64; } }
            // A constant trip count: 16-byte vectors when the loop is shorter than a 32-byte one (not
            // with a narrowing store, which packs a whole 32-byte vector, nor with a division in lanes
            // that would then be partly empty), and straight-line code for up to 8 vectors.
            fixed = 0;
            // (up to 3 iterations: the code generator writes them out, and an array of that size can live in registers)
            if (const_trip >= 0 && const_trip <= 3 && !(gpucc_target_cfg_ref().fe_off & FE_NO_UNROLL)) { bad("constant trip count of at most 3"); return false; }
            if (const_trip >= 0 && (const_trip <= (long)UNR_MAX_TRIP || (const_trip <= (long)UNR_ARR_TRIP && const_trip * (long)(fe - i) <= (long)UNR_ARR_TOKS)) && !(gpucc_target_cfg_ref().fe_off & FE_NO_UNROLL))
                for (auto& r : refs) if (split_array(r, const_trip, i, fe)) { bad("a short loop over an array whose elements are used one by one"); return false; }
            if (const_trip >= 0) {
                bool halvable = vf >= 4 && !avg_mode && !slim_mode;
                if (vf == 4) {
                    // two lanes: there is no 2-byte load, and an accumulator of two 32-bit lanes is not folded
                    for (auto& r : refs) if (ksize(r.sym.k) == 1) halvable = false;
                    for (auto& st : stmts) if (st.k == Stmt::REDUCE && ksize(st.lane) < 8) halvable = false;
                }
                for (auto& st : stmts) if (st.k == Stmt::STORE && st.lane != refs[st.ref].sym.k) halvable = false;
                for (auto& n : N) if (n.op == Node::DIV && ksize(n.k) < mx) halvable = false;
                if (sad_mode) { while (vf > 4 && vf > const_trip) vf /= 2; }
                else if (halvable && vf > const_trip) vf /= 2;
                long copies = const_trip / vf;
                if (keep_last && const_trip % vf == 0) copies--;
                if (copies < 1) { bad("constant trip count shorter than one vector"); return false; }
                if (copies <= 8) fixed = (int)copies;
            }
            // Elements that are not consecutive are loaded one by one into the lanes. Worth it when there is
            // arithmetic for the vectors to do: two operations per such element.
            {
                int nc = 0, nops = 0;
                for (auto& r : refs) if (r.col) {
                    if (r.stored) { bad("stores elements that are not consecutive"); return false; }
                    if (ksize(r.sym.k) < 4) { bad("8- or 16-bit elements that are not consecutive"); return false; }
                    nc++;
                }
                for (auto& st : stmts) {
                    nops += count_ops(st.val) + count_ops(st.cond) + (st.k == Stmt::REDUCE ? 1 : 0);
                }
                if (nc && nops < 2 * nc) { bad("elements that are not consecutive, and little to compute with them"); return false; }
            }
            wide = sad_mode ? vf == 32 : mx * vf == 32;
            // 8- and 16-bit lanes: only moves (no arithmetic on promoted values happens in them)
            for (auto& st : stmts) if (!lanes_ok(st.val) || !lanes_ok(st.cond)) { bad("arithmetic in 8- or 16-bit lanes"); return false; }
            // the same pointer at another constant offset: an iteration would read or write what another stores
            bool moves_down = false;
            ahead_of.clear();
            for (size_t d = 0; d < refs.size(); d++) {
                if (!refs[d].stored) continue;
                for (size_t r = 0; r < refs.size(); r++) {
                    if (r == d || refs[r].group != refs[d].group) continue;
                    const long dist = refs[r].off > refs[d].off ? refs[r].off - refs[d].off : refs[d].off - refs[r].off;
                    // `a[i] = a[i + 1]`: read before a later step stores it, and so it is in vectors, if no statement behind the store reads it
                    if (opt.ahead && !rev && !twos && !refs[r].stored && !refs[r].col && !refs[d].col && refs[r].off > refs[d].off) {
                        size_t last = 0, first = stmts.size();
                        for (size_t x = 0; x < stmts.size(); x++) {
                            if (reads_ref(stmts[x].val, (int)r) || reads_ref(stmts[x].cond, (int)r)) last = x;
                            if (stmts[x].k == Stmt::STORE && stmts[x].ref == (int)d) first = std::min(first, x);
                        }
                        if (last <= first && first < stmts.size()) { moves_down = true; ahead_of.insert({d, r}); continue; }
                    }
                    if (!rev && order_need(d, r) == (refs[r].off > refs[d].off ? 1 : 2)) { moves_down = true; ahead_of.insert({d, r}); ahead_of.insert({r, d}); continue; }
                    if (dist < (const_trip >= 0 ? const_trip : (long)opt.min_vectors * vf)) { bad("an iteration reads or writes an element another iteration stores (constant distance)"); return false; }
                }
            }
            if (rev) {      // (see upwards(): any order of the steps must give the same)
                if (keep_last) { bad("the counter runs downwards, and a variable lives on"); return false; }
                for (auto& ir : irefs) if (ir.stored) { bad("the counter runs downwards, and a sum is kept in memory"); return false; }
                for (auto& st : stmts) if (st.k == Stmt::REDUCE && !kint(st.lane)) { bad("the counter runs downwards in a floating-point reduction"); return false; }
            }
            lap = opt.lap && !rev && !keep_last && !uses_counter && has_store;
            for (auto& st : stmts) if (st.k != Stmt::TEMPSET && (st.k != Stmt::STORE || refs[st.ref].loaded)) lap = false;
            if (moves_down) lap = false;                           // (done twice, an element would come from the wrong place)
            for (auto& r : refs) if (r.col) lap = false;
            for (auto& t : temps) if (t.outer) lap = false;
            for (auto& n : N) if (n.op == Node::SQRT) lap = false;            // (it may call the library)
            if (!moves_down && word_loop(keep_last, vec, unroll)) return true;
            if (fixed) {
                if (!generate(1, keep_last, vec)) { if (why.empty()) bad("out of vector registers"); return false; }
                return true;
            }
            // ---- generate: most vectors per pass first, fewer when the registers run out ----
            const int want = !temps.empty() ? 1 : opt.unroll > 0 ? opt.unroll : std::any_of(stmts.begin(), stmts.end(), [](const Stmt& s) { return s.ordered; }) ? 1 : (has_store ? 2 : 4);      // (the additions of a sum in order wait for each other whatever the number of vectors)
            // Lanes of 8 or 16 bits: one vector of 16 elements per pass, then one of 8
            if ((avg_mode || slim_mode) && want == 2) {
                const int this_loop = loop_id;                 // (generate() counts the loop)
                vf = 16; wide = ksize(stmts[0].lane) == 2; halve = true;
                const bool ok = generate(1, keep_last, vec);
                vf = 8; wide = false; halve = false;
                if (ok) { unroll = 2; return true; }
                loop_id = this_loop;
            }
            for (unroll = want;; unroll >>= 1) {
                if (generate(unroll, keep_last, vec)) break;
                if (unroll <= 1) { bad("out of vector registers"); return false; }
            }
            return true;
        };
        if (opt.bytes) for (auto& st : stmts) counts(st);
        const auto stmts_p = stmts; const auto N_p = N; const auto refs_p = refs;
        bool vec_ok = try_vector();
        if (!vec_ok && !down && all_pure && opt.bytes && !narrow_temp) {
            const std::string why0 = why; const auto stmts_f = stmts; const auto N_f = N; const auto refs_f = refs;
            stmts = stmts_p; N = N_p; refs = refs_p; fail = false; why.clear();
            vec_ok = byte_loop(keep_last, vec, false);
            if (!vec_ok) { stmts = stmts_f; N = N_f; refs = refs_f; why = why0; fail = true; }
        }
        if (!vec_ok && (narrow_temp || set_flags)) return false;
        if (rev && !vec_ok) return false;
        std::string vec_why;
        // ---- carried elements ----
        // `p[i][j] = f(p[i][j - 1], ..)`: what one step stores, the next one reads. The value stays in a
        // variable, which spares the round trip through memory (on the path that limits the loop). N holds
        // the value stored in this step, C the one of the step before: C is read from memory in front of
        // the loop, every `p[i][j - 1]` becomes C, the store becomes `p[i][j] = N = ..`, and `C = N` ends
        // the body. No other store of the loop may hit the elements read this way (a test in the guard).
        struct Carry { int d, r; };
        std::vector<Carry> carries;
        if (!vec_ok) for (size_t d = 0; d < refs.size(); d++) {
            if (!refs[d].stored || refs[d].shape.empty()) continue;
            int n_st = 0; bool only = true;
            for (auto& st : stmts) if (st.k == Stmt::STORE && st.ref == (int)d) n_st += st.cond_store ? 2 : 1;   // (under a condition: not carried)
            for (size_t x = 0; x < refs.size(); x++) if (x != d && refs[x].stored && refs[x].shape == refs[d].shape) only = false;
            if (n_st != 1 || !only) continue;
            for (size_t r = 0; r < refs.size(); r++) {
                if (r == d || refs[r].shape != refs[d].shape || refs[r].shift != refs[d].shift + (down ? 1 : -1)) continue;
                bool always = false;   // (read in every step, so the early read is one the source makes too)
                for (auto& o : refs[r].occ) if (!o.cond) always = true;
                if (always) { carries.push_back({(int)d, (int)r}); break; }
            }
        }
        const bool in_regs = has_pe || !carries.empty();   // the scalar loop is rewritten
        if (!vec_ok) {
            if (!in_regs) return false;
            // no vector loop, but the scalar loop still gains from the promoted elements
            vec_why = why.empty() ? "shape" : why; why.clear(); fail = false;
            pname = "__gvP" + lid + "_";
            loop_id++;
        }
        const std::string id = lid;
        const std::string cv = "__gvC" + id;
        const bool trip_known = const_trip >= 1;                   // (a vector loop then exists only if the count is enough for it)
        bool narrow = opt.word && vec_ok && has_store && vf == 8;      // blocks 8 wide are common over bytes and words
        for (auto& st : stmts) narrow &= st.k != Stmt::REDUCE && (st.k != Stmt::STORE || ksize(refs[st.ref].sym.k) < 4);
        const long vt = vec_ok && !trip_known ? (long)(avg_mode || slim_mode || two_mode || (word_mode && has_store) || narrow || byte_on ? 1 : opt.min_vectors) * (quarter ? 4 : vf) : 1;   // iterations the vector loop needs

        // ---- the guard ----
        std::string g;
        auto add = [&](const std::string& c) { if (!g.empty()) g += " && "; g += c; };
        {   // compile-time part 1: these names are automatic variables whose address is never taken
            std::set<std::string> rn = local_accs;
            rn.insert(var);
            if (writes) rn.insert(reg.begin(), reg.end());
            for (auto& t : temps) if (t.outer) rn.insert(t.name);
            std::string l;
            for (auto& nm : rn) l += "," + nm;
            add("__builtin_gpucc_vec(" + std::to_string((int)VI_ISREG) + ",0,0,0,0,0" + l + ")");
        }
        // compile-time part 2: the types the rewriter read from the declarations
        add(kcheck(var, var_k));
        for (auto& nm : all_scal) add(kcheck(nm, find(nm)->k));
        for (auto& a : local_accs) add(kcheck(a, find(a)->k));
        for (auto& t : temps) if (t.outer) add(kcheck(t.name, t.k));
        for (auto& r : refs) add(kcheck(r.text, r.sym.k));
        for (auto& r : irefs) add(kcheck(r.text, r.sym.k));
        for (auto& c : cast_checks) add(c);
        const std::string g_types = g;
        // An unsigned comparison in the source equals the signed 64-bit one used here only for
        // non-negative operands.
        if (!trip_known) {
            if (kunsigned(kcommon(var_k, bound_k))) { add("(long)(" + var + ") >= 0"); add("(long)(" + bound + ") >= 0"); }
            add(cnt + " >= " + std::to_string(in_regs ? 1 : vt));
        }
        // Inside: the trip count and one pointer per group of references, then the overlap tests on
        // those pointers.
        std::string decls = "long " + cv + " = " + cnt + "; ";
        for (size_t gi = 0; gi < groups.size(); gi++)
            decls += "__typeof__(&" + groups[gi] + ") " + pname + std::to_string(gi) + " = &" + groups[gi] + "; ";
        // Not consecutive: the distance D in bytes from one step's element to the next, and the lowest
        // byte B and the length E of the range from the first to the last (D may be negative or zero).
        for (auto& r : refs) if (r.col) {
            const std::string x = std::to_string(r.group), p = "(char*)" + pname + x;
            decls += "long " + pname + x + "D = (char*)&" + nest_subst(r.t0, r.t1, "(" + var + (down ? ") - 1" : ") + 1"), "") + " - " + p + "; ";
            decls += "long " + pname + x + "E = (" + cv + " - 1) * " + pname + x + "D; char* " + pname + x + "B = " + p + "; ";
            decls += "if (" + pname + x + "E < 0) { " + pname + x + "B += " + pname + x + "E; " + pname + x + "E = -" + pname + x + "E; } " +
                     pname + x + "E += " + std::to_string(ksize(r.sym.k)) + "; ";
        }
        // every second byte: one range for all elements read through the pointer, tested with the lowest of them
        auto two_lo = [&](const Ref& r) { long v = r.off; for (auto& x : refs) if (x.two && x.group == r.group) v = std::min(v, x.off); return v; };
        auto two_hi = [&](const Ref& r) { long v = r.off; for (auto& x : refs) if (x.two && x.group == r.group) v = std::max(v, x.off); return v; };
        auto covered = [&](const Ref& r) { return r.two && !r.stored && r.off != two_lo(r); };
        auto at = [&](const Ref& r) {
            if (r.col) return pname + std::to_string(r.group) + "B";
            std::string a = "(char*)(" + pname + std::to_string(r.group);
            if (r.off > 0) a += " + " + std::to_string(r.off); else if (r.off < 0) a += " - " + std::to_string(-r.off);
            if (down) a += " - (" + cv + " - 1)";
            return a + ")";
        };
        // [a, a + an) and [b, b + bn) do not touch
        auto apart = [](const std::string& a, const std::string& an, const std::string& b, const std::string& bn) {
            return "(" + a + " + " + an + " <= " + b + " || " + b + " + " + bn + " <= " + a + ")";
        };
        auto rlen = [&](const Ref& r) { return r.col ? pname + std::to_string(r.group) + "E" : r.two ? cv + " * 2 + " + std::to_string(two_hi(r) - two_lo(r)) : cv + " * " + std::to_string(ksize(r.sym.k)); };
        auto eaddr = [](const IRef& r) { return "(char*)&" + r.text; };
        auto elen = [](const IRef& r) { return std::to_string(ksize(r.sym.k)); };
        // two different arrays (not pointers, not parameters), one of them declared in a block: they
        // cannot overlap, whatever the subscripts
        // (nor can a pointer the caller passed, never changed here, lead to an array that this call made)
        auto distinct = [&](const std::string& a, const Sym& sa, const std::string& b, const Sym& sb) {
            auto arr = [](const Sym& y) { return y.dims > 0 && !y.param && y.ptr == 0 && !y.path; };
            auto given = [&](const std::string& n, const Sym& y) { return opt.tight && y.param && (y.ptr + y.dims == 1 || (opt.reroll && !y.ptr && y.dims > 1)) && !assigned.count(n) && !addr_taken.count(n); };
            if ((arr(sa) && sa.local && given(b, sb)) || (arr(sb) && sb.local && given(a, sa))) return true;
            // (what is stored through one `restrict` pointer is not read or stored through another one, as long as both live)
            if (opt.restr && a != b && sa.restr && sb.restr && sa.ptr == 1 && sb.ptr == 1 && !sa.dims && !sb.dims && !sa.path && !sb.path && sa.local && sb.local) return true;
            // (nor what has a name: an access by name is not one through the pointer)
            auto only = [&](const Sym& y, const Sym& z) { return opt.restr && arr(y) && z.restr && z.ptr == 1 && !z.dims && !z.path && z.local; };
            if (a != b && (only(sa, sb) || only(sb, sa))) return true;
            return a != b && arr(sa) && arr(sb) && (sa.local || sb.local);
        };
        // Two pointers of which nothing is known, r read by no statement behind the one that stores d: as with one pointer (ahead_of) it is harmless when r
        // runs in front of d, touching or not.
        auto read_first = [&](size_t d, size_t r) {
            if (!opt.ahead || rev || down || refs[r].stored || refs[r].col || refs[r].two || refs[d].col || refs[d].two || ksize(refs[r].sym.k) != ksize(refs[d].sym.k)) return false;
            size_t last = 0, first = stmts.size();
            for (size_t x = 0; x < stmts.size(); x++) {
                if (reads_ref(stmts[x].val, (int)r) || reads_ref(stmts[x].cond, (int)r)) last = x;
                if (stmts[x].k == Stmt::STORE && stmts[x].ref == (int)d) first = std::min(first, x);
            }
            return last <= first && first < stmts.size();
        };
        std::string ov;
        std::set<std::pair<size_t, size_t>> near_pairs;       // ranges that the tests let overlap
        int n_pairs = 0;
        auto test = [&](const std::string& t) { if (!ov.empty()) ov += " && "; ov += t; n_pairs++; };
        if (vec_ok) {
            // A stored range may coincide exactly with another reference's (every iteration then
            // reads and writes its own element only) or be disjoint from it.
            for (size_t d = 0; d < refs.size(); d++) {
                if (!refs[d].stored) continue;
                for (size_t r = 0; r < refs.size(); r++) {
                    if (r == d || (refs[r].stored && r < d) || covered(refs[r]) || distinct(refs[d].name, refs[d].sym, refs[r].name, refs[r].sym)) continue;
                    if (refs[r].group == refs[d].group) {
                        if (ahead_of.count({d, r})) continue;              // (each is read before a later step stores it)
                        // the same pointer, a different constant offset: disjoint only when the loop is shorter than the distance
                        const long dist = refs[r].off > refs[d].off ? refs[r].off - refs[d].off : refs[d].off - refs[r].off;
                        test(cv + " <= " + std::to_string(dist));
                    } else {
                        const std::string pd = at(refs[d]), pr = at(refs[r]);
                        if (const int o = rev || byte_on || word_mode || word_both ? 0 : order_need(d, r)) {
                            near_pairs.insert({d, r}); near_pairs.insert({r, d});
                            test("(" + (o == 1 ? pd + " <= " + pr + " || " + pr + " + " + rlen(refs[r]) : pr + " <= " + pd + " || " + pd + " + " + rlen(refs[d])) + " <= " + (o == 1 ? pd : pr) + ")");
                            continue;
                        }
                        if (read_first(d, r)) { test("(" + pr + " >= " + pd + " || " + pr + " + " + rlen(refs[r]) + " <= " + pd + ")"); continue; }
                        // (the same start is harmless for elements of one size only: `short d[]` over `char a[]` runs ahead of what is read)
                        test("(" + (refs[r].col || refs[r].two || refs[d].two || ksize(refs[r].sym.k) != ksize(refs[d].sym.k) ? std::string() : pd + " == " + pr + " || ") + pd + " + " + rlen(refs[d]) + " <= " + pr + " || " + pr + " + " + rlen(refs[r]) + " <= " + pd + ")");
                    }
                }
            }
        }
        std::string in_place;            // LAP_TEST: no stored range is also read from
        if (vec_ok && lap) {
            for (size_t d = 0; d < refs.size(); d++) for (size_t r = 0; r < refs.size(); r++)
                if (r != d && near_pairs.count({d, r}) && r > d)
                    in_place += (in_place.empty() ? "" : " && ") + apart(at(refs[d]), rlen(refs[d]), at(refs[r]), rlen(refs[r]));
                else if (r != d && !near_pairs.count({d, r}) && refs[d].stored && refs[r].loaded && refs[r].group != refs[d].group && !distinct(refs[d].name, refs[d].sym, refs[r].name, refs[r].sym))
                    in_place += (in_place.empty() ? "" : " && ") + (read_first(d, r) ? "(" + at(refs[r]) + " < " + at(refs[d]) + " || " + at(refs[d]) + " + " + rlen(refs[d]) + " <= " + at(refs[r]) + ")" : at(refs[d]) + " != " + at(refs[r]));
            const std::string with = in_place.empty() ? "1" : in_place;
            for (size_t p = vec.find(LAP_TEST); p != std::string::npos; p = vec.find(LAP_TEST, p)) vec.replace(p, strlen(LAP_TEST), with);
        }
        for (size_t d = 0; d < refs.size(); d++) {
            if (!refs[d].stored) continue;
            // an invariant element that is only read, and every variable in memory, lie outside every stored range
            if (vec_ok) for (auto& r : irefs) if (!r.stored && !distinct(refs[d].name, refs[d].sym, r.name, r.sym)) test(apart(eaddr(r), elen(r), at(refs[d]), rlen(refs[d])));
            for (auto& m : mem) test(apart("(char*)&" + m, "sizeof(" + m + ")", at(refs[d]), rlen(refs[d])));
        }
        for (size_t x = 0; x < irefs.size(); x++) {
            // a promoted element lies outside everything else the loop reads or writes
            const IRef& pe = irefs[x];
            if (!pe.stored) continue;
            for (auto& r : refs) if (!distinct(pe.name, pe.sym, r.name, r.sym)) test(apart(eaddr(pe), elen(pe), at(r), rlen(r)));
            for (size_t y = 0; y < irefs.size(); y++) if (y != x && !(irefs[y].stored && y < x)) test(apart(eaddr(pe), elen(pe), eaddr(irefs[y]), elen(irefs[y])));
            for (auto& m : mem) test(apart(eaddr(pe), elen(pe), "(char*)&" + m, "sizeof(" + m + ")"));
        }
        for (auto& c : carries) {
            const Ref& r = refs[c.r];
            for (size_t x = 0; x < refs.size(); x++) if (refs[x].stored && (int)x != c.d && !distinct(r.name, r.sym, refs[x].name, refs[x].sym)) test(apart(at(r), rlen(r), at(refs[x]), rlen(refs[x])));
            if (refs[c.d].col) test(pname + std::to_string(refs[c.d].group) + "D != 0");
        }
        // ---- once for all rows ----
        // `for (y..) { for (x..) d[x] = a[x] + b[x]; d += ds; a += as; }`: the tests above would be made again for every row. If the ranges of all rows together
        // do not touch, no row's do: that is found out once, in front of the outer loop, and every row only looks at the answer.
        row_pre.clear();
        // ---- assemble ----
        const std::string head = "for (; " + text(s1 + 1, s2) + "; " + text(s2 + 1, rp) + ") ";
        const std::string rest = head + text(rp + 1, fe);
        // (not with variables in memory: a row may write them, and that is asked row by row)
        if (vec_ok && !ov.empty() && !rev && mem.empty()) rows_once(i, fe, id, ov, init, trip_known || !kunsigned(kcommon(var_k, bound_k)) ? g_types : std::string(), decls, rest, vt);
        // When the counter starts at a literal, the fallback copy sets it again right in front of its
        // loop (the same value): that is the shape in which the optimizer's loop stage recognises a
        // counter. Otherwise one copy serves both paths.
        std::string lit;
        if (s1 >= lp + 3 && is(s1 - 2, "=") && is(s1 - 3, var.c_str()) && T[s1 - 1].kind == T_NUM) {
            lit = std::string(tx(s1 - 1));
            for (char ch : lit) if (ch < '0' || ch > '9') lit.clear();
        }
        const std::string tmp = "__gvT" + id;
        if (rev) {
            // a whole number of vectors at the upper end; __gvl says how far down they reach (there is at least one step: upwards() asked)
            const std::string low = "__gvl" + var.substr(5), up = "((long)(" + bound + ") + 1)";
            out = "{ " + init + "; " + var + " = " + up + " - ((" + up + " - " + var + ") & -" + std::to_string(vf) + "L); if (" + g + ") { " + decls + (ov.empty() ? "{ " : "if (" + ov + ") { ") +
                  "long __gvz" + id + " = " + var + "; " + vec + low + " = __gvz" + id + "; } } }";
        }
        const bool exact = opt.tight && vec_ok && fixed && (const_trip == (long)fixed * vf || (lap && in_place.empty())) && !lit.empty() && !exact_mm;     // nothing is left behind the vectors (an exact maximum may have to run again there)
        // ---- registers kept over the enclosing loop ----
        if (!rev && !byte_on && exact && const_trip == (long)fixed * vf && row.on && (row.runs || declared) && ov.empty() && !in_regs && (temps.empty() || (word_mode && !keep_last)) && mem.empty() && !row.names.count(var)) {
            held.clear();
            bool ok = true, any = false;
            for (auto& st : stmts) {
                if (st.k == Stmt::REDUCE) { if (!local_accs.count(st.acc) || !kint(st.lane) || row.names.count(st.acc)) ok = false; any = true; }
            }
            for (size_t d = 0; d < refs.size() && ok; d++) {
                const Ref& r = refs[d];
                if (!r.stored || !r.loaded || !row.runs || r.col || r.two) continue;
                bool same = true;       // the same elements in every pass, reached by this reference only, whole registers
                for (auto& o : r.occ) for (uint32_t j = o.t0; j < o.t1; j++) if (T[j].kind == T_ID && row.names.count(std::string(tx(j)))) same = false;
                for (size_t x = 0; x < refs.size(); x++) if (x != d && refs[x].group == r.group) same = false;
                for (auto& st : stmts) if (st.k == Stmt::STORE && st.ref == (int)d && st.lane != r.sym.k) same = false;
                // (the address must not come from memory that a pass writes)
                if (!(r.sym.local && ((r.sym.dims > 0 && !r.sym.param && r.sym.ptr == 0) || r.sym.ptr + r.sym.dims == 1))) same = false;
                if (same && (held.size() + 1) * fixed <= 6) { held[(int)d]; any = true; }
            }
            if (ok && any) {
                std::string inner;
                outer_mode = true; loop_id--;
                const bool good = generate(1, false, inner);
                outer_mode = false; held.clear();
                if (!good) { fail = false; why.clear(); loop_id++; }
                else {
                    out = "{ " + row.decl + "; " + init + "; if (" + g + ") { " + decls + outer_pre + "for (" + row.init + row.head + ") { " + var + " = " + lit + "; " + decls + inner + row.tail + " } " + post +
                          "} else { " + row.orig + " } }";
                    row.done = true;
                    what = "loop over " + var + ": " + std::to_string(vf) + " elements per vector, constant trip count " + std::to_string(const_trip) + ": " + std::to_string(fixed) +
                           " vector(s) in line, registers kept over the enclosing loop" + (sad_mode ? " (vpsadbw)" : "");
                    return true;
                }
            }
            held.clear();
        }
        if (rev) {
        } else if (in_regs) {
            // The loop with every promoted element replaced by its variable: after the vector loop
            // (or instead of it), then the elements are written back. The original loop runs only
            // when the guard fails.
            std::vector<std::pair<std::pair<uint32_t, uint32_t>, std::string>> occ;
            for (auto& ir : irefs) if (ir.stored) for (auto& o : ir.occ) occ.push_back({o, ir.local});
            std::string load, store, cnew, cend;
            for (size_t x = 0; x < carries.size(); x++) {
                const Ref& r = refs[carries[x].r];
                const std::string nm = id + "_" + std::to_string(x), C = "__gvR" + nm, W = "__gvN" + nm;
                load += "__typeof__(" + r.text + ") " + C + " = " + r.text + "; ";
                cnew += "__typeof__(" + r.text + ") " + W + "; "; cend += C + " = " + W + "; ";
                for (auto& o : r.occ) occ.push_back({{o.t0, o.t1}, C});
                for (auto& st : stmts) if (st.k == Stmt::STORE && st.ref == carries[x].d) {
                    const std::string o(tx(st.eq_tok));   // `X += e` is `X = N = X + (e)`: the subscripts have no side effects
                    if (o == "=") { occ.push_back({{st.eq_tok, st.eq_tok + 1}, "= " + W + " ="}); continue; }
                    occ.push_back({{st.eq_tok, st.eq_tok + 1}, "= " + W + " = " + refs[st.ref].text + " " + o.substr(0, o.size() - 1) + " ("});
                    occ.push_back({{st.end_tok, st.end_tok}, ")"});
                }
            }
            std::sort(occ.begin(), occ.end(), [](const auto& a, const auto& b) { return a.first.first < b.first.first; });
            std::string sub; uint32_t at_tok = rp + 1;
            for (auto& o : occ) {
                if (o.first.first < at_tok) { bad("overlapping occurrences"); return false; }
                sub += text(at_tok, o.first.first) + " " + o.second + " ";
                at_tok = o.first.second;
            }
            sub += text(at_tok, fe);
            if (!carries.empty()) sub = "{ " + cnew + sub + " " + cend + "}";
            for (auto& ir : irefs) if (ir.stored) {
                load += "__typeof__(" + ir.text + ") " + ir.local + " = " + ir.text + "; ";
                store += ir.text + " = " + ir.local + "; ";
            }
            // (the counter is set again in front of a loop that starts at a literal, for the optimizer's loop stage)
            const std::string again = lit.empty() ? std::string() : var + " = " + lit + "; ";
            std::string loops;
            if (!vec_ok) loops = again + head + sub + " ";
            else if (vt > 1 && !lit.empty()) loops = "if (" + cv + " >= " + std::to_string(vt) + ") { " + vec + head + sub + " } else { " + again + head + sub + " } ";
            else if (vt > 1) loops = "if (" + cv + " >= " + std::to_string(vt) + ") { " + vec + "} " + head + sub + " ";
            else loops = vec + head + sub + " ";
            out = "{ " + init + "; int " + tmp + " = 0; if (" + g + ") { " + decls + (ov.empty() ? "{ " : "if (" + ov + ") { ") + tmp + " = 1; " + load + loops +
                  store + "} } if (!" + tmp + ") { " + again + rest + " } }";
        } else if (exact) {
            const std::string orig = " else { " + var + " = " + lit + "; " + rest + " }";
            out = "{ " + init + "; if (" + g + ") { " + decls + (ov.empty() ? vec + "}" : "if (" + ov + ") { " + vec + "}" + orig + " }") + orig + " }";
        } else if (lit.empty() || (trip_known && ov.empty())) {
            // (also when the whole guard is decided at compile time: one of the two paths is dropped)
            out = "{ " + init + "; if (" + g + ") { " + decls + (ov.empty() ? "{ " : "if (" + ov + ") { ") + vec + "} } " + rest + " }";
        } else {
            // The original loop appears twice: after the vector loop, for the elements that are left, and
            // alone when the guard fails. Sharing one copy would cost the fallback path its speed: after
            // the join the optimizer no longer knows where the counter started.
            out = "{ " + init + "; int " + tmp + " = 0; if (" + g + ") { " + decls + (ov.empty() ? "{ " : "if (" + ov + ") { ") + tmp + " = 1; " + vec + "} } " +
                  "if (" + tmp + ") { " + rest + " } else { " + var + " = " + lit + "; " + rest + " } }";
        }
        if (vec_ok) {
            what = "loop over " + var + ": " + std::to_string(byte_on ? 32 / byte_lane : vf) + " elements per vector";
            if (byte_on) what += std::string(" (in lanes of ") + std::to_string(8 * byte_lane) + " bits, down to " + std::to_string(vf) + ")";
            else if (fixed) what += ", constant trip count " + std::to_string(const_trip) + ": " + std::to_string(fixed) + " vector(s) in line";
            else if (unroll > 1) what += " x" + std::to_string(unroll);
            if (word_mode || word_both) what += std::string(" (in lanes of 16 bits") + (std::any_of(stmts.begin(), stmts.end(), [](const Stmt& s) { return s.k == Stmt::REDUCE; }) ? ", vpmaddwd)" : word_both ? " if the factors allow it)" : ")");
            if (byte_on) ; else if (sad_mode) what += " (vpsadbw)"; else if (avg_mode) what += " (vpavgb)"; else if (slim_mode) what += std::string(" (in lanes of ") + (ksize(stmts[0].lane) == 1 ? "8" : "16") + " bits)";
            what += ", " + std::to_string(refs.size()) + " array reference(s), " + std::to_string(accs.size()) + " reduction(s), ";
            if (std::any_of(stmts.begin(), stmts.end(), [](const Stmt& s) { return s.ordered; })) what += std::string(IN_ORDER) + ", ";
        } else {
            what = "loop over " + var + ": scalar loop (no vector loop: " + vec_why + "), ";
        }
        if (has_pe) what += std::to_string(n_pe) + " element(s) kept in a register, ";
        if (!carries.empty()) what += std::to_string(carries.size()) + " stored element(s) carried to the next step, ";
        what += std::to_string(n_pairs) + " overlap test(s)";
        return true;
    }
    bool sad_mode = false;      // every statement is a sum of absolute differences of unsigned bytes
    int fixed = 0;              // > 0: a constant trip count, this many vectors as straight-line code
    // `acc += abs(a[i] - b[i])` with unsigned byte elements (after typing)?
    bool sad_stmt(Stmt& st) {
        if (st.k != Stmt::REDUCE || st.op != '+' || st.cond >= 0 || !kint(st.lane)) return false;
        int v = st.val;
        if (N[v].op == Node::CONV && kint(N[v].k) && kint(N[N[v].a].k)) v = N[v].a;
        if (N[v].op != Node::ABS || N[v].k != K_I32) return false;
        const int d = N[v].a;
        if (N[d].op != Node::SUB || N[d].k != K_I32) return false;
        auto u8ref = [&](int x) { return (N[x].op == Node::CONV && N[x].k == K_I32 && N[N[x].a].op == Node::REF && N[N[x].a].k == K_U8) ? N[N[x].a].ref : -1; };
        const int a = u8ref(N[d].a), b = u8ref(N[d].b);
        if (a < 0 || b < 0) return false;
        st.sad_a = a; st.sad_b = b;
        return true;
    }
    std::map<std::string, Kind> syn_acc;   // accumulators made up for promoted elements
    Kind acc_kind(const std::string& a) const {
        auto it = syn_acc.find(a);
        if (it != syn_acc.end()) return it->second;
        const Sym* sy = find(a);
        return sy ? sy->k : K_NONE;
    }
    // operations of the vector loop below n
    int count_ops(int n) const {
        if (n < 0) return 0;
        const Node& nd = N[n];
        if (nd.inv || nd.op == Node::REF || nd.op == Node::TEMP || nd.op == Node::MASK) return 0;
        const bool conv_ = nd.op == Node::CONV || nd.op == Node::CAST;
        return (conv_ ? 0 : 1) + count_ops(nd.a) + count_ops(nd.b) + count_ops(nd.c);
    }
    // no arithmetic in 8- or 16-bit lanes below n
    bool lanes_ok(int n) const {
        if (n < 0 || slim_mode) return true;
        const Node& nd = N[n];
        if (nd.inv) return true;
        if (nd.op != Node::REF && nd.op != Node::CONV && nd.op != Node::AVG && nd.k != K_NONE && ksize(nd.k) < 4) return false;
        return lanes_ok(nd.a) && lanes_ok(nd.b) && lanes_ok(nd.c);
    }

    bool sad_first(const Stmt& st) const { return opt.tight && fixed && st.sad && stmts.size() == 1 && !outer_mode; }
    bool outer_mode = false;    // generate() writes the body of an outer loop, see Row
    // Lane by lane `a > b ? a : b` (op 'M') or `a < b ? a : b` ('m'), false for a NaN as in the source: that is what vmaxpd and vminpd do.
    void extreme(std::string& o, char op, Kind k, int l, int d, int a, int b) {
        if (k != K_I64) { ins(o, red_insn(op, k), l, d, a, b, 0); return; }
        const int t = alloc(false);
        if (op == 'M') ins(o, VI_VPCMPGTQ, l, t, a, b, 0); else ins(o, VI_VPCMPGTQ, l, t, b, a, 0);
        ins(o, VI_VPBLENDVB, l, d, b, a, t << 4);
        release(t, true);
    }
    // Floating-point minimum and maximum: does the scalar loop have to do it again? nan_reg collects the lanes that met a NaN where that counts.
    int nan_reg = -1; bool exact_mm = false;
    // One statement of the body for the unrolled copy `cur_copy`, appended to `body`.
    bool gen_stmt(Stmt& st, std::map<std::string, std::vector<int>>& acc_reg) {
        load_reg.clear(); wide_reg.clear(); ref_uses.clear();
        const Word* word = word_mode ? &words[&st - stmts.data()] : nullptr;
        if (word && st.k == Stmt::REDUCE) {
            for (auto& t : word->terms) { count_refs(t.a); if (t.b != t.a) count_refs(t.b); }
            word_sum(*word, acc_reg[st.acc][cur_copy % acc_reg[st.acc].size()]);
        } else count_refs(st.val), count_refs(st.cond);
        if (word && (st.k == Stmt::REDUCE || (st.k == Stmt::STORE && ksize(refs[st.ref].sym.k) == 1))) {
            if (st.k == Stmt::STORE) word_store(st, *word);
        } else if (st.k == Stmt::STORE) {
            const Kind ek = refs[st.ref].sym.k;
            const bool clip = N[st.val].op == Node::CLIP && ksize(ek) == 1 && N[st.val].k == K_I32 && vf == 8;      // the packs saturate: to a signed word, then to 0 .. 255
            R v = gen(clip ? N[st.val].a : st.val);
            if (fail) return false;
            if (clip) {
                const int t = alloc(false);
                ins(body, VI_VEXTRACTI128, 1, t, v.r, 0, 1);
                ins(body, VI_VPACKSSDW, 0, t, v.r, t, 0); ins(body, VI_VPACKUSWB, 0, t, t, t, 0);
                ins(body, VI_VMOVQ_ST, 0, 0, t, 0, 0, addr(st.ref));
                release(t, true);
            } else if (auto h = held.find(st.ref); h != held.end()) {
                if (v.r != h->second[cur_copy]) ins(body, VI_VMOVAPS, wide ? 1 : 0, h->second[cur_copy], 0, v.r, 0);
            } else if (st.lane == ek) {
                const int nb = bytes(ek);
                const int in = nb == 8 ? VI_VMOVQ_ST : nb == 4 ? VI_VMOVD_ST : ek == K_F32 ? VI_VMOVUPS_ST : ek == K_F64 ? VI_VMOVUPD_ST : VI_VMOVDQU_ST;
                ins(body, in, L(ek), 0, v.r, 0, 0, addr(st.ref));
            } else {
                // eight 32-bit lanes to eight bytes or words: keep the low bits, then pack (the packs
                // saturate, which the mask makes a no-op)
                const bool b8 = ksize(ek) == 1;
                const R m = invariant(b8 ? "255" : "65535", K_I32);
                const int t = alloc(false), u = alloc(false);
                ins(body, VI_VPAND, 1, t, v.r, m.r, 0);
                release(m.r, m.owned);
                ins(body, VI_VEXTRACTI128, 1, u, t, 0, 1);
                ins(body, VI_VPACKUSDW, 0, t, t, u, 0);
                if (b8) { ins(body, VI_VPACKUSWB, 0, t, t, t, 0); ins(body, VI_VMOVQ_ST, 0, 0, t, 0, 0, addr(st.ref)); }
                else ins(body, VI_VMOVDQU_ST, 0, 0, t, 0, 0, addr(st.ref));
                release(t, true); release(u, true);
            }
            release(v.r, v.owned);
        } else if (st.k == Stmt::TEMPSET) {
            R v = gen(st.val);
            if (fail) return false;
            Temp& t = temps[st.temp];
            int r = v.r;
            if (!v.owned) {   // a register that belongs to something else: copy
                r = alloc(false);
                ins(body, VI_VMOVAPS, wide ? 1 : 0, r, 0, v.r, 0);
            }
            if (t.reg >= 0) release(t.reg, true);
            t.reg = r;
        } else {
            const int ar = acc_reg[st.acc][cur_copy % acc_reg[st.acc].size()];
            const Kind lk = st.lane;
            const bool f = kfloat(lk);
            if (st.sad) {
                // vf bytes of each operand; vpsadbw leaves one sum per 8 bytes in 64-bit lanes
                const bool first = sad_first(st) && cur_copy < (int)acc_reg[st.acc].size();     // (nothing to add to yet)
                const int a = first ? ar : alloc(false);
                ins(body, load_insn(K_U8, vf), L(K_U8), a, 0, 0, 0, addr(st.sad_a));
                if (vf >= 16) ins(body, VI_VPSADBW, L(K_U8), a, a, 0, 0, addr(st.sad_b));
                else {
                    const int b = alloc(false);
                    ins(body, load_insn(K_U8, vf), 0, b, 0, 0, 0, addr(st.sad_b));
                    ins(body, VI_VPSADBW, 0, a, a, b, 0);
                    release(b, true);
                }
                if (!first) { ins(body, VI_VPADDQ, wide ? 1 : 0, ar, ar, a, 0); release(a, true); }
            } else if (st.ordered) {
                R v = gen(st.val);
                if (fail) return false;
                const bool d = lk == K_F64;
                const int add = st.op == '-' ? (d ? VI_VSUBSD : VI_VSUBSS) : (d ? VI_VADDSD : VI_VADDSS), nb = bytes(lk);
                if (nb < 16) { bad("vector width"); return false; }
                const int u = alloc(false);
                auto half = [&](int x) {                              // the lanes of 16 bytes, lowest first
                    ins(body, add, 0, ar, ar, x, 0);
                    if (d) { ins(body, VI_VUNPCKHPD, 0, u, x, x, 0); ins(body, add, 0, ar, ar, u, 0); return; }
                    ins(body, VI_VMOVSHDUP, 0, u, 0, x, 0); ins(body, add, 0, ar, ar, u, 0);
                    ins(body, VI_VMOVHLPS, 0, u, x, x, 0); ins(body, add, 0, ar, ar, u, 0);
                    ins(body, VI_VMOVSHDUP, 0, u, 0, u, 0); ins(body, add, 0, ar, ar, u, 0);
                };
                half(v.r);
                if (nb == 32) {
                    const int t = v.owned ? v.r : alloc(false);
                    ins(body, VI_VEXTRACTF128, 1, t, v.r, 0, 1);
                    half(t);
                    if (!v.owned) release(t, true);
                }
                release(u, true); release(v.r, v.owned);
                if (fail) return false;
            } else if (st.count) {
                R m = gen(st.cond);
                if (fail) return false;
                ins(body, bin_insn(Node::SUB, lk), L(lk), ar, ar, m.r, 0);   // the mask is -1 in the lanes that count
                release(m.r, m.owned);
            } else {
                const Node& vn = N[st.val];
                const bool fma = f && opt.sum_fma && opt.fma && st.cond < 0 && vn.op == Node::MUL && !vn.inv && (st.op == '+' || st.op == '-');
                if (fma) {
                    int na = vn.a, nb = vn.b;
                    if (foldable(na, lk) && !foldable(nb, lk)) std::swap(na, nb);
                    R a = gen(na);
                    const int in = lk == K_F32 ? VI_VFMADD231PS : VI_VFMADD231PD;
                    if (foldable(nb, lk)) ins(body, in, L(lk), ar, a.r, 0, 0, addr(N[nb].ref));
                    else { R b = gen(nb); ins(body, in, L(lk), ar, a.r, b.r, 0); release(b.r, b.owned); }
                    release(a.r, a.owned);
                } else if (st.op == 'M' || st.op == 'm') {
                    R v = gen(st.val);
                    if (fail) return false;
                    if (f && !st.skips_nan) {
                        const int z = alloc(false);
                        ins(body, lk == K_F32 ? VI_VCMPPS : VI_VCMPPD, L(lk), z, v.r, v.r, 3);      // a NaN is not comparable with itself
                        ins(body, VI_VPOR, wide ? 1 : 0, nan_reg, nan_reg, z, 0);
                        release(z, true);
                    }
                    if (st.skips_nan || !f) extreme(body, st.op, lk, L(lk), ar, v.r, ar); else extreme(body, st.op, lk, L(lk), ar, ar, v.r);
                    release(v.r, v.owned);
                } else {
                    // `acc -= e` adds e up as well; the scalar statement after the loop subtracts the total
                    const int in = red_insn(st.op, lk);
                    if (in < 0) { bad("accumulator operation"); return false; }
                    if (st.cond < 0 && foldable(st.val, lk)) ins(body, in, L(lk), ar, ar, 0, 0, addr(N[st.val].ref));
                    else {
                        R v = gen(st.val);
                        if (fail) return false;
                        if (st.cond >= 0) {
                            // lanes whose condition is false contribute zero
                            R m = gen(st.cond);
                            const int r = v.owned ? v.r : m.owned ? m.r : alloc(false);
                            ins(body, f ? (lk == K_F32 ? VI_VANDPS : VI_VANDPD) : VI_VPAND, L(lk), r, v.r, m.r, 0);
                            ins(body, in, L(lk), ar, ar, r, 0);
                            release(r, true);
                            if (v.owned && m.owned) release(m.r, true);
                        } else {
                            ins(body, in, L(lk), ar, ar, v.r, 0);
                            release(v.r, v.owned);
                        }
                    }
                }
            }
        }
        for (auto& lr : load_reg) release(lr.second, true);
        for (auto& lr : wide_reg) release(lr.second, true);
        load_reg.clear(); wide_reg.clear();
        return !fail;
    }

    // The vector part of the loop, `unroll` vectors per pass: the text that goes inside the guard.
    // False: not possible with this many vectors per pass (registers).
    // keep_last: the vector loop stops at least one iteration before the end (see "outer" temporaries).
    bool generate(int unroll, bool keep_last, std::string& out) {
        fail = false; why.clear();
        inv_slot.clear(); spill_decls.clear(); neg_reg = -1; neg_fn.clear();
        inv_reg.clear(); load_reg.clear(); ref_uses.clear(); pre.clear(); body.clear(); post.clear(); ones_reg = -1;
        free_regs = 0xFFFFu; temp_regs = 0;
        outer_pre.clear();
        const std::string id = std::to_string(loop_id);
        jname = "__gvJ" + id; pname = "__gvP" + id + "_";
        no_j = fixed > 0;
        const int nacc = fixed ? (fixed >= 4 ? 4 : fixed >= 2 ? 2 : 1) : unroll;
        const int ncopy = fixed ? fixed : unroll;
        // one accumulator register per reduction and unrolled copy: the copies are independent chains
        std::map<std::string, std::vector<int>> acc_reg;
        std::map<std::string, Kind> acc_lane;
        std::map<std::string, char> acc_op;
        std::set<std::string> in_order;                  // floating-point sums that keep the order of the source
        nan_reg = -1; exact_mm = false;
        for (auto& st : stmts) if (st.k == Stmt::REDUCE && (st.op == 'M' || st.op == 'm') && kfloat(st.lane)) {
            exact_mm = true;
            if (st.skips_nan) continue;
            if (nan_reg < 0) { nan_reg = alloc(true); if (fail) return false; ins(pre, VI_VPXOR, wide ? 1 : 0, nan_reg, nan_reg, nan_reg, 0); }
            const int z = alloc(false);                  // (the accumulator itself may be one)
            ins(pre, VI_BCAST, L(st.lane), z, 0, 0, kvk(st.lane), "(" + st.acc + ")");
            ins(pre, st.lane == K_F32 ? VI_VCMPPS : VI_VCMPPD, L(st.lane), z, z, z, 3);
            ins(pre, VI_VPOR, wide ? 1 : 0, nan_reg, nan_reg, z, 0);
            release(z, true);
        }
        for (auto& st : stmts) if (st.k == Stmt::REDUCE && !acc_reg.count(st.acc)) {
            acc_lane[st.acc] = st.lane; acc_op[st.acc] = st.op == '-' ? '+' : st.op;
            for (int c = 0; c < (st.ordered ? 1 : nacc); c++) {
                const int r = alloc(true);
                if (fail) return false;
                acc_reg[st.acc].push_back(r);
                std::string& pre = outer_mode ? outer_pre : this->pre;
                if (sad_first(st)) continue;
                if (st.ordered) { in_order.insert(st.acc); ins(pre, VI_BCAST, L(st.lane), r, 0, 0, kvk(st.lane), "(" + st.acc + ")"); continue; }      // goes on with the sum so far
                if (st.op == '&') ins(pre, VI_VPCMPEQD, wide ? 1 : 0, r, r, r, 0);
                else if (st.op == 'M' || st.op == 'm') ins(pre, VI_BCAST, L(st.lane), r, 0, 0, kvk(st.lane), "(" + st.acc + ")");   // every lane starts at the current value
                else ins(pre, VI_VPXOR, wide ? 1 : 0, r, r, r, 0);
            }
        }
        if (!start_counter()) return false;
        if (outer_mode) for (auto& h : held) {
            h.second.clear();
            const Kind k = refs[h.first].sym.k;
            for (cur_copy = 0; cur_copy < ncopy; cur_copy++) {
                const int r = alloc(true);
                if (fail) return false;
                h.second.push_back(r);
                ins(outer_pre, load_insn(k, bytes(k)), L(k), r, 0, 0, 0, addr(h.first));
            }
        }
        for (cur_copy = 0; cur_copy < ncopy; cur_copy++) {
            for (auto& t : temps) t.reg = -1;
            for (auto& st : stmts) if (!gen_stmt(st, acc_reg)) return false;
            for (auto& t : temps) if (t.reg >= 0) { release(t.reg, true); t.reg = -1; }
            step_cols(); step_counter();
        }
        // what is left after the unrolled passes, one vector at a time
        std::string tail;
        const int vf1 = halve ? vf / 2 : vf;
        if (!fixed && (unroll > 1 || halve)) {
            std::string main_body; main_body.swap(body);
            cur_copy = 0;
            const int vf0 = vf; const bool wide0 = wide;
            if (halve) { vf = vf1; wide = false; }
            for (auto& st : stmts) if (!gen_stmt(st, acc_reg)) return false;
            step_cols(); step_counter();
            tail.swap(body); body.swap(main_body);
            vf = vf0; wide = wide0;
        }
        std::string last4;                                // lanes of 16 bits: four more elements, in half a register
        if (!fixed && halve && quarter) {
            std::string main_body; main_body.swap(body);
            cur_copy = 0;
            const int vf0 = vf; const bool wide0 = wide;
            vf = 4; wide = false;
            for (auto& st : stmts) if (!gen_stmt(st, acc_reg)) return false;
            last4.swap(body); body.swap(main_body);
            vf = vf0; wide = wide0;
        }
        std::string lapped;
        if (lap && fixed && !outer_mode && const_trip > (long)fixed * vf) {
            std::string main_body; main_body.swap(body);
            cur_copy = 0; lap_off = const_trip - vf;
            for (auto& t : temps) t.reg = -1;
            bool ok = true;
            for (auto& st : stmts) ok = ok && gen_stmt(st, acc_reg);
            lap_off = -1;
            if (!ok) return false;
            for (auto& t : temps) if (t.reg >= 0) { release(t.reg, true); t.reg = -1; }
            lapped.swap(body); body.swap(main_body);
        }
        cur_copy = 0;
        temp_regs = 0;
        // ---- after the loop: fold each accumulator's copies and lanes into the scalar ----
        for (auto& ir : inv_reg) release(ir.second, true);   // the invariants are dead after the loop
        if (ones_reg >= 0) release(ones_reg, true);
        // A zero has the sign of the one the source meets first, and a NaN that takes the accumulator's place makes the order count: then nothing of
        // this is taken over, the counter goes back, and the scalar loop behind this one does it all.
        std::string again, take; int nr = 0;
        auto into = [&](const std::string& a) -> std::string {
            if (!exact_mm) return a;
            const std::string v = "__gvR" + id + "_" + std::to_string(nr++);
            post += "__typeof__(" + a + ") " + v + " = " + a + "; ";
            if (kfloat(acc_lane[a]) && (acc_op[a] == 'M' || acc_op[a] == 'm')) again += (again.empty() ? "" : " || ") + v + " == 0";
            take += a + " = " + v + "; ";
            return v;
        };
        for (auto& ar : acc_reg) {
            if (in_order.count(ar.first)) {                            // the sum is complete, in the lowest lane
                post += into(ar.first) + " = __builtin_gpucc_vec(" + std::to_string((int)VI_OUT) + ",0,0," + std::to_string(ar.second[0]) + ",0," + std::to_string((int)kvk(acc_lane[ar.first])) + "); ";
                release(ar.second[0], true);
                continue;
            }
            const Kind lk = acc_lane[ar.first];
            const char op = acc_op[ar.first];
            const bool f = kfloat(lk), q = ksize(lk) == 8;
            const int in = red_insn(op, lk);
            auto join = [&](int l, int d, int a, int b) { if (op == 'M' || op == 'm') extreme(post, op, lk, l, d, a, b); else ins(post, in, l, d, a, b, 0); };
            const int r = ar.second[0];
            // (the sums of vpsadbw are four or two 64-bit lanes whatever the element count says)
            const int acc_l = sad_mode ? (wide ? 1 : 0) : word_mode ? (word_wide ? 1 : 0) : L(lk);
            const bool acc_16 = sad_mode ? vf >= 16 || !opt.tight : word_mode || bytes(lk) >= 16;      // (8 bytes or less: the upper sum is zero)
            for (int c = nacc; c > 1; c >>= 1)   // pairwise: (0 + 2) + (1 + 3)
                for (int k = 0; k < c / 2; k++) { join(acc_l, ar.second[k], ar.second[k], ar.second[k + c / 2]); }
            for (int c = 1; c < nacc; c++) release(ar.second[c], true);
            const int t = alloc(true), u = alloc(true);
            if (fail) return false;
            int x = r;
            if (acc_l) {
                ins(post, f ? VI_VEXTRACTF128 : VI_VEXTRACTI128, 1, t, r, 0, 1);
                join(0, t, t, r);
                x = t;
            }
            if (acc_16) {
                if (lk == K_F64) { ins(post, VI_VUNPCKHPD, 0, u, x, x, 0); join(0, t, x, u); }
                else if (lk == K_F32) {
                    ins(post, VI_VMOVHLPS, 0, u, x, x, 0); join(0, t, x, u);
                    ins(post, VI_VMOVSHDUP, 0, u, 0, t, 0); join(0, t, t, u);
                } else {
                    ins(post, VI_VPSHUFD, 0, u, 0, x, 0xEE); join(0, t, x, u);
                    if (!q) { ins(post, VI_VPSHUFD, 0, u, 0, t, 0x55); join(0, t, t, u); }
                }
                x = t;
            }
            // which statement operator joins the folded value to the scalar
            char sop = op;
            bool all_minus = true, any_minus = false;
            for (auto& st : stmts) if (st.k == Stmt::REDUCE && st.acc == ar.first) { if (st.op == '-') any_minus = true; else all_minus = false; }
            if (any_minus && !all_minus) { bad("+= and -= on one accumulator"); return false; }
            if (any_minus) sop = '-';
            post += into(ar.first) + " " + (op == 'M' || op == 'm' ? std::string() : std::string(1, sop)) + "= __builtin_gpucc_vec(" + std::to_string((int)VI_OUT) + ",0,0," + std::to_string(x) + ",0," + std::to_string(kvk(lk)) + "); ";
            release(t, true); release(u, true); release(r, true);
        }
        // ---- the text ----
        // The vector loop has its own 64-bit index, counted from 0, and one pointer per group of
        // references that differ by a constant: nothing of the source's subscript arithmetic is redone
        // per pass.
        const int step = vf * unroll;
        for (auto& r : refs) if (r.col) {
            const std::string g = pname + std::to_string(r.group);
            spill_decls += "char* " + g + "Q = (char*)" + g + "; long " + g + "D3 = " + g + "D * 3, " + g + "D4 = " + g + "D * 4, " + g + "DV = " + g + "D * " + std::to_string(vf) + "; ";
        }
        if (outer_mode) {
            if (neg_reg >= 0) return false;
            for (auto& h : held) {
                const Kind k = refs[h.first].sym.k;
                const int in = bytes(k) == 8 ? VI_VMOVQ_ST : k == K_F32 ? VI_VMOVUPS_ST : k == K_F64 ? VI_VMOVUPD_ST : VI_VMOVDQU_ST;
                for (cur_copy = 0; cur_copy < ncopy; cur_copy++) ins(post, in, L(k), 0, h.second[cur_copy], 0, 0, addr(h.first));
            }
            cur_copy = 0;
            if (wide) ins(post, VI_VZEROUPPER, 0, 0, 0, 0, 0);
            out = spill_decls + pre + body + var + " += " + std::to_string(fixed * vf) + "; ";
            loop_id++;
            return true;
        }
        if (fixed) {
            out = body;
            if (lapped.empty()) out += var + " += " + std::to_string(fixed * vf) + "; ";
            else out += std::string("if (") + LAP_TEST + ") { " + lapped + var + " += " + std::to_string(const_trip) + "; } else { " + var + " += " + std::to_string(fixed * vf) + "; } ";
            out += post;
            part_pre = spill_decls + pre; part_core = out;
            out = part_pre + out;
        } else {
            out = "long " + jname + " = 0, __gvM" + id + " = __gvC" + id + " - " + std::to_string(step + (keep_last ? 1 : 0)) + "; ";
            out += "while (" + jname + " <= __gvM" + id + ") { " + body + jname + " += " + std::to_string(step) + "; } ";
            if (unroll > 1 || halve) out += "__gvM" + id + " += " + std::to_string(step - vf1) + "; while (" + jname + " <= __gvM" + id + ") { " + tail + jname + " += " + std::to_string(vf1) + "; } ";
            if (lap) out += "if (" + jname + " < __gvC" + id + (!quarter ? std::string() : " && __gvC" + id + " >= " + std::to_string(vf1)) + " && (" + LAP_TEST + ")) { " + jname + " = __gvC" + id + " - " + std::to_string(vf1) + "; " + (unroll > 1 || halve ? tail : body) + jname + " = __gvC" + id + "; } ";
            if (!last4.empty()) out += "if (" + jname + " <= __gvC" + id + " - 4) { " + last4 + jname + " += 4; } ";
            out += var + " += " + jname + "; " + post;
            part_pre = spill_decls + pre; part_core = out;
            out = part_pre + out;
        }
        if (neg_reg >= 0 || nan_reg >= 0 || counter_reg >= 0) part_core.clear();
        if (neg_reg >= 0) {
            // sqrt saw a negative value in some lane: the library function sets errno (the low half of
            // XMM0 survives vzeroupper; the call comes last because it preserves no vector register)
            if (wide) { ins(out, VI_VEXTRACTI128, 1, 1, neg_reg, 0, 1); ins(out, VI_VPOR, 0, 0, 1, neg_reg, 0); }
            else ins(out, VI_VMOVAPS, 0, 0, 0, neg_reg, 0);
            ins(out, VI_VPSHUFD, 0, 1, 0, 0, 0xEE);
            ins(out, VI_VPOR, 0, 0, 0, 1, 0);
        }
        if (nan_reg >= 0) {
            const int x = nan_reg == 0 ? 1 : 0, y = nan_reg == 2 ? 1 : 2;
            if (wide) { ins(out, VI_VEXTRACTI128, 1, x, nan_reg, 0, 1); ins(out, VI_VPOR, 0, nan_reg, nan_reg, x, 0); }
            ins(out, VI_VPSHUFD, 0, y, 0, nan_reg, 0xEE);
            ins(out, VI_VPOR, 0, nan_reg, nan_reg, y, 0);
            out += "long __gvN" + id + " = __builtin_gpucc_vec(" + std::to_string((int)VI_OUT) + ",0,0," + std::to_string(nan_reg) + ",0," + std::to_string((int)VK_I64) + "); ";
            again += " || __gvN" + id;
        }
        if (wide) ins(out, VI_VZEROUPPER, 0, 0, 0, 0, 0);   // (16-byte code leaves the upper halves as they were)
        if (neg_reg >= 0) out += "if (__builtin_gpucc_vec(" + std::to_string((int)VI_OUT) + ",0,0,0,0," + std::to_string((int)VK_I64) + ")) (void)" + neg_fn + "(-1.0); ";
        if (exact_mm) out += "if (" + again + ") " + var + " -= " + (fixed ? std::to_string(fixed * vf) : jname) + "; else { " + take + "} ";
        loop_id++;
        return true;
    }
    // C type of the bound expression (for the signedness of the loop condition)
    // The tokens [p, e) are a constant of type int written with decimal numbers, + - * / % and brackets (a macro such as `150-7`): its value, from 0 to 9999999,
    // and so for every step on the way, where one may also be negative. Anything else, a suffix or another base: false.
    bool const_int(uint32_t p, uint32_t e, long& o) const {
        const auto ok = [](long v) { return v > -10000000L && v < 10000000L; };
        const auto prim = [&](auto&& self, long& v) -> bool {
            if (p >= e) return false;
            if (is(p, "(")) { p++; if (!self(self, v, 0) || p >= e || !is(p, ")")) return false; p++; return true; }
            const std::string_view t = tx(p);
            if (T[p].kind != T_NUM || t.empty() || t.size() > 7 || (t.size() > 1 && t[0] == '0')) return false;
            v = 0;
            for (char ch : t) { if (ch < '0' || ch > '9') return false; v = v * 10 + (ch - '0'); }
            p++; return true;
        };
        const auto expr = [&](auto&& self, long& v, int mul) -> bool {       // mul: a product only
            if (mul ? !prim(self, v) : !self(self, v, 1)) return false;
            while (p < e && (mul ? is(p, "*") || is(p, "/") || is(p, "%") : is(p, "+") || is(p, "-"))) {
                const char op = tx(p++)[0]; long b = 0;
                if (mul ? !prim(self, b) : !self(self, b, 1)) return false;
                if ((op == '/' || op == '%') && b == 0) return false;
                v = op == '*' ? v * b : op == '/' ? v / b : op == '%' ? v % b : op == '+' ? v + b : v - b;
                if (!ok(v)) return false;
            }
            return true;
        };
        return expr(expr, o, 0) && p == e && o >= 0;
    }
    Kind bound_kind(int n) const {
        const Node& nd = N[n];
        switch (nd.op) {
            case Node::LIT: case Node::SCAL: return kpromote(nd.k);
            case Node::NEG: return bound_kind(nd.a);
            case Node::ADD: case Node::SUB: case Node::MUL: case Node::DIV: return kcommon(bound_kind(nd.a), bound_kind(nd.b));
            case Node::CAST: return ord ? kpromote(nd.k) : K_NONE;
            default: return K_NONE;
        }
    }
};

// Rewrites the recognised loops of one preprocessed translation unit. Returns their number; `out` is
// only written when it is not zero. report: one line per loop.
inline int rewrite(std::string_view src, std::string& out, const Options& opt, std::vector<std::string>* report = nullptr, std::vector<Tok>* toks = nullptr) {
    if (src.find("for") == std::string_view::npos && src.find("mem") == std::string_view::npos && !(opt.scan && src.find("while") != std::string_view::npos)) return 0;
    Rewriter r(src, opt, toks);
    std::vector<std::string> rep1;
    const int n = r.run(out, report ? &rep1 : nullptr);
    if (r.nest_reps.empty()) {
        if (report) report->insert(report->end(), rep1.begin(), rep1.end());
        return n;
    }
    // Nests were exchanged: only they are applied, and the result is scanned once more for loops,
    // the new inner loops among them. An exchange whose new inner loop did not become a vector loop is
    // taken back: a scalar sum in a register waits for its own last addition every step, where the loop
    // as written had independent ones (syrk: 1.57 s exchanged, 0.48 s as written).
    struct Span { size_t orig_b, orig_e, mid_b, mid_e; };
    std::vector<Span> spans;
    std::string mid;
    mid.reserve(src.size() + r.nest_reps.size() * 1024);
    size_t at = 0;
    for (auto& nr : r.nest_reps) {
        const size_t b = r.tok_off(nr.t0), e = r.tok_end(nr.t1 - 1);
        mid.append(src.substr(at, b - at));
        spans.push_back({b, e, mid.size(), mid.size() + nr.text.size()});
        mid += nr.text; at = e;
    }
    mid.append(src.substr(at));
    Options o2 = opt; o2.interchange = false; o2.report_pos = true;
    for (size_t x = 0; x < spans.size(); x++) if (r.nest_reps[x].orig_rel) o2.no_outer.push_back(spans[x].mid_b + r.nest_reps[x].orig_rel);
    std::vector<std::string> rep2;
    std::string out2;
    int n2 = 0;
    {
        Rewriter r2(mid, o2);
        n2 = r2.run(out2, &rep2);
    }
    if (std::vector<size_t> drop = opt.keep_from, big = opt.order_big; true) {
        const size_t before = drop.size();
        for (size_t x = 0; x < spans.size(); x++) {
            const auto& nr = r.nest_reps[x];
            if (nr.split) continue;
            const std::string tag = " @" + std::to_string(spans[x].mid_b + nr.inner_rel);
            bool vec = false;
            for (auto& line : rep2) vec |= line.size() > tag.size() && line.compare(line.size() - tag.size(), tag.size(), tag) == 0 && line.find(" elements per vector") != std::string::npos && (!nr.free || line.find(", 0 overlap test") != std::string::npos) && line.find(IN_ORDER) == std::string::npos;      // (a sum in order is not worth an exchange)
            if (!vec && nr.order && nr.big) continue;            // (worth it for the cache alone: it only runs when the matrix is large)
            if (!vec && nr.order && (opt.order & 16)) { big.push_back(spans[x].orig_b); continue; }
            if (!vec) drop.push_back(spans[x].orig_b);
        }
        if (drop.size() > before || big.size() > opt.order_big.size()) { Options o = opt; o.order_big = big; o.keep_from = drop; return rewrite(src, out, o, report); }   // (each round drops at least one)
    }
    if (n2 > 0) out.swap(out2); else out = mid;
    if (report) {
        std::vector<bool> seen(spans.size(), false);
        for (auto& line : rep2) {
            const size_t tag = line.rfind(" @");
            if (tag == std::string::npos) { report->push_back(line); continue; }
            const size_t off = strtoull(line.c_str() + tag + 2, nullptr, 10);
            std::string body = line.substr(0, tag);
            size_t orig = off, x = 0; bool inside = false;
            for (; x < spans.size(); x++) {
                if (off < spans[x].mid_b) break;
                if (off < spans[x].mid_e) { inside = true; break; }
                orig = off - spans[x].mid_e + spans[x].orig_e;
            }
            if (!inside) {
                if (!opt.report_pos && body.find(": loop not vectorised: header is not") != std::string::npos) continue;   // (a line of the position mode only)
                report->push_back(body + (opt.report_pos ? " @" + std::to_string(orig) : std::string())); continue;
            }
            // a loop of an exchanged nest: only the new inner loop is reported, as the fate of the old one
            const auto& nr = r.nest_reps[x];
            if (off != spans[x].mid_b + nr.inner_rel) continue;
            seen[x] = true;
            const size_t c = body.find(": ");
            const std::string rest = c == std::string::npos ? body : body.substr(c + 2);
            const bool rej = rest.find(" not vectorised: ") != std::string::npos;
            if (nr.split || nr.walk) { report->push_back(nr.fn + ": loop over " + nr.inner + (rej ? " not vectorised: " : ": ") + nr.what + (rej ? ", but then: " : "; then ") + rest + (opt.report_pos ? " @" + std::to_string(nr.inner_for_off) : std::string())); continue; }
            report->push_back(nr.fn + ": loop over " + nr.inner + (rej ? " not vectorised: exchanged with the loop over " + nr.outer + ", but then: " : ": exchanged with the loop over " + nr.outer + " (" + nr.what + "); then ") + rest +
                              (opt.report_pos ? " @" + std::to_string(nr.inner_for_off) : std::string()));
        }
        for (size_t x = 0; x < spans.size(); x++) if (!seen[x]) {
            const auto& nr = r.nest_reps[x];
            report->push_back(nr.fn + ": loop over " + nr.inner + " not vectorised: " + (nr.split || nr.walk ? nr.what : "exchanged with the loop over " + nr.outer) + ", but the new inner loop was not recognised" +
                              (opt.report_pos ? " @" + std::to_string(nr.inner_for_off) : std::string()));
        }
    }
    return n2 + (int)r.nest_reps.size();
}

}  // namespace gpucc_vec

#include "gpu_block_vec.hpp"
#include "gpu_vec_word.hpp"
#include "gpu_vec_bytes.hpp"
#include "gpu_vec_scan.hpp"
#include "gpu_loop_order.hpp"
