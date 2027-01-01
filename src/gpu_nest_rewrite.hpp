// GPU offload of time-stepped loop nests (docs/gpu-offload.md, "Time-stepped loops"): find
//
//     for (t = lo; t < hi; t++) {            the steps, which stay sequential (also do ... while, while)
//         for (i ...) for (j ...) B[i][j] = f(A[i-1][j], ...);      one or more nests
//         update(A, B, n);                   or calls of functions of this file that hold them
//         tmp = a; a = b; b = tmp;           or this, for arrays reached through pointers
//         err = 0; for (...) ...             and whatever has to run in order, which stays on the CPU
//     }
//
// in preprocessed C text, prove that the outer loops of the nests can run in parallel, write a GPU
// kernel for each, and wrap the time loop in a run-time test that hands the whole of it to the run-time
// library (runtime/gpucc_offload.c). The arrays stay on the GPU for all steps, which is what makes it
// pay. The program's own loop stays behind the test.
//
// Plain host C++ like gpu_offload_rewrite.hpp: text in, text out; the caller supplies the compiler for
// the kernels. Calls are expanded first, then the loop is parsed into a small tree, from which come the
// proof, the kernels (C++ for the GPU), the host parts (C, compiled by gpucc like the rest of the file)
// and the test. A kernel evaluates the source's own expressions, one thread per iteration of the
// parallel loops, so every element gets the value the source gives it.
//
// The proof. A loop over x may run in parallel when any two accesses to one array, at least one of them
// a store, are apart whenever x differs: some subscript position holds x + c in both, with the same c,
// or holds constants that differ. Scalars set in a nest must be set before they are used in every
// iteration and not be needed afterwards, or be sums of integers or minima and maxima. Subscripts have
// to stay inside their dimension. For accesses that surely happen the generated test checks that
// beforehand from the bounds; the memory they touch is the memory that is copied. Every other access
// (under a condition, or through another array) is checked by the kernel when it happens, against that
// memory: one that falls outside is not made, and the program's own loop does the work instead.
//
// Types are read from the declarations as a guess, which the generated test makes the compiler verify.
// Anything not understood refuses the loop, with a reason for -fgpu-offload-report.
#pragma once
#include <algorithm>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include "gpu_offload_rewrite.hpp"

namespace gpucc_nest {
using gpucc_offload::Tok; using gpucc_offload::T_ID; using gpucc_offload::T_NUM; using gpucc_offload::T_PUNCT; using gpucc_offload::T_STR;
typedef std::string str;
typedef std::string_view sv;

// Source text of the kernels of one file -> code object bytes ("" and a reason in `why` when it cannot be had).
typedef std::function<str(const str& source, str& why)> KernelCompiler;

enum Ty { BAD = -1, C8, I8, U8, I16, U16, I32, U32, I64, U64, F32, F64 };
inline bool is_fp(int t) { return t >= F32; }
inline const char* cname(int t) { static const char* const n[] = {"char", "signed char", "unsigned char", "short", "unsigned short", "int", "unsigned int", "long", "unsigned long", "float", "double"}; return n[t]; }
inline int size_of(int t) { static const int n[] = {1, 1, 1, 2, 2, 4, 4, 8, 8, 4, 8}; return n[t]; }
inline int promote(int t) { return t == BAD || t >= I32 ? t : (int)I32; }
inline int join(int a, int b) { return a < 0 || b < 0 ? (int)BAD : std::max(promote(a), promote(b)); }   // usual arithmetic conversions
inline bool is_unsigned(int t) { return t == U32 || t == U64; }

// Sums of products of names and integers: subscripts and bounds.
struct Poly {
    std::map<std::vector<str>, long> t; bool ok = true;
    static Poly num(long v) { Poly p; if (v) p.t[{}] = v; return p; }
    static Poly name(const str& n) { Poly p; p.t[{n}] = 1; return p; }
    static Poly none() { Poly p; p.ok = false; return p; }
    void add(const std::vector<str>& m, long c) { long& x = t[m]; x += c; if (!x) t.erase(m); }
    Poly plus(const Poly& o, long f = 1) const { if (!ok || !o.ok) return none(); Poly p = *this; for (auto& e : o.t) p.add(e.first, e.second * f); return p; }
    Poly times(const Poly& o) const {
        if (!ok || !o.ok) return none();
        Poly p;
        for (auto& a : t) for (auto& b : o.t) {
            if (labs(a.second) > 1000000000 || labs(b.second) > 1000000000) return none();
            auto m = a.first; m.insert(m.end(), b.first.begin(), b.first.end()); std::sort(m.begin(), m.end()); p.add(m, a.second * b.second);
        }
        return p;
    }
    bool constant() const { return ok && (t.empty() || (t.size() == 1 && t.begin()->first.empty())); }
    long value() const { return t.empty() ? 0 : t.begin()->second; }
    bool has(const str& n) const { for (auto& e : t) for (auto& x : e.first) if (x == n) return true; return false; }
    long coef(const str& n) const { auto i = t.find({n}); return i == t.end() ? 0 : i->second; }
    bool operator==(const Poly& o) const { return ok && o.ok && t == o.t; }
    str text() const {
        if (t.empty()) return "0L";
        str s = "(";
        for (auto& e : t) { if (s.size() > 1) s += " + "; s += std::to_string(e.second) + "L"; for (auto& n : e.first) s += " * (long)(" + n + ")"; }
        return s + ")";
    }
};

struct Var { int ty = BAD; bool ptr = false, isconst = false; std::vector<long> dims; bool array() const { return ptr || !dims.empty(); }   // ptr: the first dimension is not known
             size_t rank() const { return dims.size() + ptr; } };

// Where every name stands in the file, and the simple typedefs (`typedef double real;`, `typedef real grid[N][M];`): built once.
struct Index {
    std::unordered_map<sv, std::vector<uint32_t>> at;
    std::unordered_map<sv, uint32_t> typedefs;     // name -> its `typedef` token, the first one
    Index(sv s, const std::vector<Tok>& T, const std::vector<int>& D) {
        auto tx = [&](uint32_t i) { return s.substr(T[i].off, T[i].len); };
        for (uint32_t i = 0; i < T.size(); i++) {
            if (T[i].kind != T_ID) continue;
            at[tx(i)].push_back(i);
            if (D[i] == 0 && tx(i) == "typedef") {
                uint32_t e = i + 1, nm = 0;            // the name: in front of the dimensions or the semicolon
                while (e < T.size() && e < i + 40 && tx(e) != ";" && tx(e) != "{" && tx(e) != "(") { if (T[e].kind == T_ID && !nm && e + 1 < T.size() && (tx(e + 1) == "[" || tx(e + 1) == ";")) nm = e; e++; }
                if (nm && e < T.size() && tx(e) == ";") typedefs.emplace(tx(nm), i);
            }
        }
    }
};

inline bool reserved(sv v) {
    static const std::unordered_set<sv> k = {"for", "if", "else", "while", "do", "return", "sizeof", "int", "long", "unsigned", "signed", "short", "char", "double", "float", "const",
        "volatile", "static", "register", "struct", "union", "enum", "goto", "break", "continue", "switch", "case", "default", "void", "typedef", "extern", "auto", "restrict", "__restrict",
        "__restrict__", "inline", "_Bool", "_Generic", "__typeof__", "typeof", "_Complex", "_Atomic", "asm", "__asm__", "__extension__",
        // names that mean something else in the language of the kernels
        "new", "delete", "class", "this", "template", "operator", "private", "public", "protected", "friend", "virtual", "try", "catch", "throw", "namespace", "using", "bool", "true",
        "false", "mutable", "explicit", "export", "typename", "typeid", "and", "or", "not", "xor", "bitand", "bitor", "compl", "nullptr", "decltype", "constexpr", "noexcept", "alignas",
        "alignof", "static_assert", "thread_local", "wchar_t", "char16_t", "char32_t"};
    return k.count(v) || v.substr(0, 4) == "__gk";
}

// Tokens of a text, with the lookups every part needs. The file is one, an expanded time loop another.
struct Text {
    sv s; const std::vector<Tok>& T; const Index* X;               // X: the file's index, for typedefs
    const Text* file;                                             // where typedefs are read
    sv tx(uint32_t i) const { return i < T.size() ? s.substr(T[i].off, T[i].len) : sv(); }
    bool is(uint32_t i, const char* p) const { return i < T.size() && T[i].kind != T_STR && tx(i) == p; }
    bool name(uint32_t i) const { return i < T.size() && T[i].kind == T_ID && !reserved(tx(i)); }
    uint32_t match_paren(uint32_t p) const { int n = 0; for (; p < T.size(); p++) { if (is(p, "(")) n++; else if (is(p, ")") && --n == 0) return p; } return p; }
    uint32_t match_brace(uint32_t p) const { int n = 0; for (; p < T.size(); p++) { if (is(p, "{")) n++; else if (is(p, "}") && --n == 0) return p; } return p; }
    // One past the last token of the statement at p.
    uint32_t statement_end(uint32_t p) const {
        if (is(p, "do")) { p = statement_end(p + 1); return is(p, "while") ? match_paren(p + 1) + 2 : (uint32_t)T.size(); }
        if (is(p, "for") || is(p, "while")) return statement_end(match_paren(p + 1) + 1);
        if (is(p, "if")) { p = statement_end(match_paren(p + 1) + 1); return is(p, "else") ? statement_end(p + 1) : p; }
        if (is(p, "{")) return match_brace(p) + 1;
        int n = 0;
        while (p < T.size() && !(n == 0 && is(p, ";"))) { if (is(p, "(") || is(p, "{")) n++; if (is(p, ")") || is(p, "}")) n--; p++; }
        return p + 1;
    }
    // Reads specifiers and a type name; dims: the dimensions a typedef brings along.
    int base_type(uint32_t& p, bool& cst, std::vector<long>* dims = nullptr, int deep = 0) const {
        int uns = 0, sgn = 0, in = 0, lng = 0, fl = 0, db = 0, ch = 0, sh = 0; bool any = false;
        for (;; p++) {
            if (is(p, "const")) cst = true;
            else if (is(p, "static") || is(p, "extern") || is(p, "register") || is(p, "__extension__")) {}
            else if (is(p, "unsigned")) uns = 1; else if (is(p, "signed")) sgn = 1; else if (is(p, "int")) in = 1; else if (is(p, "char")) ch = 1; else if (is(p, "short")) sh = 1;
            else if (is(p, "long")) lng++; else if (is(p, "float")) fl = 1; else if (is(p, "double")) db = 1;
            else if (is(p, "volatile") || is(p, "_Atomic")) return BAD;
            else break;
            any |= uns || sgn || in || lng || fl || db || ch || sh;
        }
        if (fl) return !db && !lng ? F32 : BAD;
        if (db) return lng ? BAD : F64;
        if (ch) return uns ? (int)U8 : sgn ? (int)I8 : (int)C8;             // (plain char: its sign depends on an option, which the generated test looks at)
        if (sh) return uns ? U16 : I16;
        if (any) return lng ? (uns ? U64 : I64) : (uns ? U32 : I32);
        if (!name(p) || deep > 4) return BAD;
        auto td = X->typedefs.find(tx(p));
        if (td == X->typedefs.end() || (file == this && td->second >= p)) return BAD;
        uint32_t q = td->second + 1; bool c = false; std::vector<long> d;
        const int t = file->base_type(q, c, &d, deep + 1);
        if (t == BAD || file->tx(q) != tx(p)) return BAD;
        std::vector<long> own;
        for (q++; file->is(q, "["); q++) {
            uint32_t e = q + 1; int n = 1; for (; e < file->T.size() && n; e++) { if (file->is(e, "[")) n++; if (file->is(e, "]")) n--; }
            Poly v = file->poly(q + 1, e - 1); if (!v.constant() || v.value() < 1) return BAD;
            own.push_back(v.value()); q = e - 1;
        }
        if (!file->is(q, ";")) return BAD;
        own.insert(own.end(), d.begin(), d.end());
        if (!own.empty()) { if (!dims) return BAD; *dims = own; }
        p++; cst |= c; while (is(p, "const")) { cst = true; p++; }
        return t;
    }
    // A constant of an `enum` of the file: known by that one definition, which has to be the only one of its name.
    bool enumerator(sv n, long& v, int deep = 0) const {
        auto all = X->at.find(n); uint32_t open = 0, def = 0;
        if (all == X->at.end() || deep > 8) return false;
        for (uint32_t i : all->second) {
            if (i < 2 || !(file->is(i - 1, "{") || file->is(i - 1, ",")) || !(file->is(i + 1, ",") || file->is(i + 1, "=") || file->is(i + 1, "}"))) continue;
            uint32_t b = i; int k = 0;
            for (; b > 0; b--) { if (file->is(b - 1, ")")) k++; else if (file->is(b - 1, "(") && k-- == 0) break; else if (file->is(b - 1, "{") || file->is(b - 1, "}") || file->is(b - 1, ";")) break; }
            if (b < 2 || !file->is(b - 1, "{") || !(file->is(b - 2, "enum") || (b > 2 && file->is(b - 3, "enum")))) continue;
            if (def) return false;
            def = i; open = b;
        }
        if (!def) return false;
        long next = 0;
        for (uint32_t i = open; i <= def;) {
            uint32_t e = i + 1; int k = 0;
            while (e < file->T.size() && !(k == 0 && (file->is(e, ",") || file->is(e, "}")))) { if (file->is(e, "(")) k++; if (file->is(e, ")")) k--; e++; }
            if (file->is(i + 1, "=")) { if (e - i > 24) return false; Poly c = file->poly(i + 2, e); if (!c.constant()) return false; next = c.value(); }
            if (next < 0 || next > 2000000000L) return false;
            if (i == def) { v = next; return true; }
            next++; i = e + 1;
        }
        return false;
    }
    // Constant expressions: dimensions.
    Poly poly(uint32_t a, uint32_t b) const { uint32_t p = a; Poly r = padd(p, b); return p == b ? r : Poly::none(); }
    Poly padd(uint32_t& p, uint32_t b) const { Poly l = pmul(p, b); while (p < b && (is(p, "+") || is(p, "-"))) { long f = is(p, "+") ? 1 : -1; p++; l = l.plus(pmul(p, b), f); } return l; }
    Poly pmul(uint32_t& p, uint32_t b) const { Poly l = pprim(p, b); while (p < b && is(p, "*")) { p++; l = l.times(pprim(p, b)); } return l; }
    Poly pprim(uint32_t& p, uint32_t b) const {
        if (p >= b) return Poly::none();
        if (is(p, "(")) { p++; Poly r = padd(p, b); if (p >= b || !is(p, ")")) return Poly::none(); p++; return r; }
        if (long c; T[p].kind == T_ID && file->enumerator(tx(p), c)) { p++; return Poly::num(c); }
        if (T[p].kind != T_NUM) return Poly::none();
        str v(tx(p)); char* e; long x = strtol(v.c_str(), &e, 0);
        if (*e || x < 0 || x > 2000000000L) return Poly::none();
        p++; return Poly::num(x);
    }
};

// What a name means at a place of the file.
class File : public Text {
public:
    const std::vector<int>& D;
    File(sv src, const std::vector<Tok>& toks, const std::vector<int>& depth, const Index& index) : Text{src, toks, &index, this}, D(depth) {}
    struct Func { uint32_t name, p0, p1, b0, b1; };                // tokens: name, ( ) of the parameters, { } of the body
    bool function(sv n, uint32_t before, Func& f) const {
        auto all = X->at.find(n);
        if (all == X->at.end()) return false;
        for (uint32_t i : all->second) if (i < before && D[i] == 0 && is(i + 1, "(")) { f.name = i; f.p0 = i + 1; f.p1 = match_paren(i + 1); f.b0 = f.p1 + 1; if (is(f.b0, "{")) { f.b1 = match_brace(f.b0); return true; } }
        return false;
    }
    // `__attribute__((gpucc_ptr32))` that ends in front of token a: the mark of a small pointer (docs/ptr32.md)
    bool small_mark(uint32_t a, uint32_t floor) const { return a >= floor + 6 && is(a - 1, ")") && is(a - 2, ")") && is(a - 3, "gpucc_ptr32") && is(a - 4, "(") && is(a - 5, "(") && is(a - 6, "__attribute__"); }

    // ---- members of structures ----
    // `g->b` in a loop, where g is a pointer to a structure of the file, gets a name of its own (gkm_0) before the loop is parsed; the test
    // in the program uses the path again. What a member is comes from the definition of the structure, and the test checks
    // it (_Generic, sizeof).
    struct Hidden { Var v; str path; std::vector<str> derefs, inner; bool leaf = false; };     // derefs: pointers that are followed; inner: those of them that are members; leaf: a value or a pointer in memory
    mutable std::map<str, Hidden> hidden;
    // The `{` of the structure that a declaration starting at p names, or 0. p moves behind the type.
    uint32_t structure(uint32_t& p, int deep = 0) const {
        while (is(p, "const") || is(p, "static") || is(p, "extern") || is(p, "register")) p++;
        if (is(p, "struct")) {
            if (!name(p + 1)) return 0;
            uint32_t open = 0; auto all = X->at.find(tx(p + 1)); if (all == X->at.end()) return 0;
            for (uint32_t i : all->second) if (D[i] == 0 && i && is(i - 1, "struct") && is(i + 1, "{")) { if (open) return 0; open = i + 1; }
            p += 2; while (is(p, "const")) p++;
            return open;
        }
        if (!name(p) || deep > 3) return 0;
        uint32_t open = 0; auto all = X->at.find(tx(p)); if (all == X->at.end()) return 0;
        for (uint32_t i : all->second) if (D[i] == 0 && i && is(i + 1, ";")) {            // typedef struct ... NAME;
            uint32_t o = 0;
            if (is(i - 1, "}")) { int n = 0; uint32_t b = i - 1; for (;; b--) { if (is(b, "}")) n++; if (is(b, "{") && --n == 0) break; if (!b) return 0; }
                const uint32_t h = b > 0 && name(b - 1) ? b - 1 : b; if (h >= 2 && is(h - 1, "struct") && is(h - 2, "typedef")) o = b; }
            else if (name(i - 1)) { uint32_t q = i - 1; if (is(q - 1, "struct")) q--; if (q && is(q - 1, "typedef")) o = structure(q, deep + 1); }
            if (!o) continue;
            if (open) return 0;
            open = o;
        }
        p++; while (is(p, "const")) p++;
        return open;
    }
    // The name at token i declared as a structure or a pointer to one: its `{`, and how many stars.
    bool of_structure(uint32_t i, uint32_t floor, uint32_t& open, int& stars) const {
        uint32_t a = i; stars = 0;
        for (; a > floor; a--) { if (is(a - 1, "*")) stars++; else if (is(a - 1, "const") || is(a - 1, "restrict") || is(a - 1, "__restrict") || is(a - 1, "__restrict__")) {} else if (small_mark(a, floor)) a -= 5; else break; }
        uint32_t b = a; int nest = 0;
        for (; b > floor; b--) { if (is(b - 1, ")")) nest++; else if (is(b - 1, "(")) { if (!nest) break; nest--; } else if (!nest && (is(b - 1, ";") || is(b - 1, "{") || is(b - 1, "}"))) break; }
        if (b > 0 && is(b - 1, "(")) { for (uint32_t c = b, e = a; c < e; c++) if (is(c, ",")) b = c + 1; }
        for (uint32_t c = b; c < a; c++) if (is(c, "volatile") || is(c, "_Atomic") || is(c, "typedef")) return false;
        uint32_t p = b; open = structure(p);
        if (!open || stars > 1 || p > a || !(is(i + 1, ";") || is(i + 1, ",") || is(i + 1, "=") || is(i + 1, ")"))) return false;
        for (uint32_t c = p; c < a; c++) if (is(c, "[")) return false;
        return p == a || is(p, "*") || is(p, ",") || name(p);
    }
    // The one field of that name directly in the structure.
    uint32_t field(uint32_t open, sv n) const {
        const uint32_t close = match_brace(open); uint32_t f = 0;
        for (uint32_t i = open + 1, par = 0; i < close; i++) {
            if (is(i, "(")) par++; else if (is(i, ")")) par--;
            if (T[i].kind != T_ID || D[i] != D[open] + 1 || tx(i) != n || !(par == 0 || (par == 1 && is(i - 1, "*") && is(i - 2, "(") && is(i + 1, ")") && is(i + 2, "[")))) continue;
            if (!(is(i + 1, ";") || is(i + 1, ",") || is(i + 1, "[") || is(i + 1, ")"))) { if (is(i + 1, ":")) return 0; continue; }
            if (f) return 0;
            f = i;
        }
        return f;
    }
    // The declaration of a structure or pointer to one that `n` means at token t0.
    bool root(const str& n, uint32_t t0, uint32_t fn, uint32_t& open, int& stars, bool& local) const {
        uint32_t p0 = fn; int nest = 0;
        while (p0 > 0) { p0--; if (is(p0, ")")) nest++; if (is(p0, "(") && --nest == 0) break; if (is(p0, ";") || (is(p0, "}") && !nest)) break; }
        int low = D[t0]; local = true;
        for (uint32_t i = t0; i-- > p0;) {
            low = std::min(low, D[i]);
            if (T[i].kind != T_ID || tx(i) != n || D[i] > low || is(i - 1, ".") || is(i - 1, "->")) continue;
            if (of_structure(i, p0, open, stars)) return in_scope(i, p0, t0);
            Var v; if (declarator(i, p0, v) || refused(i, p0)) return false;
        }
        local = false;
        auto all = X->at.find(n); if (all == X->at.end()) return false;
        for (size_t k = all->second.size(); k-- > 0;) if (const uint32_t i = all->second[k]; i < p0 && D[i] == 0 && i) { if (of_structure(i, 0, open, stars)) return true; Var v; if (declarator(i, 0, v) || refused(i, 0)) return false; }
        return false;
    }
    // Y's tokens a to b as text, members under names of their own. What cannot be named stays as it is, and is refused later.
    str hide(const Text& Y, uint32_t a, uint32_t b, uint32_t t0, uint32_t fn) const {
        auto at = [&](uint32_t i) { return Y.is(i, ".") || Y.is(i, "->"); };
        std::map<sv, bool> fine;                            // names in front of a `.` or `->`: nothing else may be done with them here
        for (uint32_t i = a; i < b; i++) if (Y.name(i) && !(i > a && at(i - 1))) { const sv n = Y.tx(i); if (at(i + 1)) fine.emplace(n, true); }
        for (uint32_t i = a; i < b; i++) if (Y.T[i].kind == T_ID && !(i > a && at(i - 1)) && !at(i + 1)) { auto f = fine.find(Y.tx(i)); if (f != fine.end()) f->second = false; }
        str o;
        for (uint32_t i = a; i < b; i++) {
            uint32_t open = 0; int stars = 0; bool local = false; const str n(Y.tx(i));
            if (Y.name(i) && at(i + 1) && !(i > a && at(i - 1)) && fine[Y.tx(i)] && root(n, t0, fn, open, stars, local)) {
                Hidden h; h.path = n; uint32_t j = i + 1; bool ok = false;
                for (;; j += 2) {
                    if (Y.is(j, "->") != (stars == 1) || !at(j)) break;
                    if (stars) { h.derefs.push_back(h.path); if (h.path != n) h.inner.push_back(h.path); }
                    const uint32_t f = field(open, Y.tx(j + 1)); if (!f) break;
                    h.path += str(Y.tx(j)) + str(Y.tx(j + 1));
                    const uint32_t floor = open + 1;
                    if (!at(j + 2)) { ok = declarator(f, floor, h.v); h.leaf = !(h.v.array() && !h.v.ptr); break; }
                    if (!of_structure(f, floor, open, stars)) break;
                }
                if (ok) {
                    str k; for (auto& x : hidden) if (x.second.path == h.path && x.second.v.ty == h.v.ty && x.second.v.ptr == h.v.ptr && x.second.v.dims == h.v.dims && x.second.inner == h.inner) k = x.first;
                    if (k.empty()) { k = "gkm_" + std::to_string(hidden.size()); hidden[k] = h; }
                    o += k + " "; i = j + 1; continue;
                }
            }
            o += Y.tx(i); o += ' ';
        }
        return o;
    }
    // The declarator that has its name at token i, or false.
    bool declarator(uint32_t i, uint32_t floor, Var& v) const {
        uint32_t a = i; int stars = 0; bool paren = false;
        for (; a > floor; a--) {
            if (is(a - 1, "*")) stars++;
            else if (is(a - 1, "restrict") || is(a - 1, "__restrict") || is(a - 1, "__restrict__") || is(a - 1, "const")) {}
            else if (small_mark(a, floor)) a -= 5;
            else if (is(a - 1, "(") && stars && !paren && is(i + 1, ")")) paren = true;
            else break;
        }
        if (stars > 1) return false;
        // back over earlier declarators of the same list
        uint32_t b = a; int nest = 0;
        for (; b > floor; b--) {
            if (is(b - 1, ")") || is(b - 1, "]") ) nest++;
            else if (is(b - 1, "(") || is(b - 1, "[")) { if (!nest) break; nest--; }
            else if (!nest && (is(b - 1, ";") || is(b - 1, "{") || is(b - 1, "}") || T[b - 1].kind == T_STR)) break;
        }
        const bool params = b > 0 && is(b - 1, "(");
        if (params) for (uint32_t c = b, e = a; c < e; c++) if (is(c, ",")) b = c + 1;     // every parameter has its own type
        uint32_t p = b; bool cst = false;
        while (p < a && !(T[p].kind == T_ID)) p++;                                     // (a label or `#` line would stop here and fail below)
        v = Var();
        std::vector<long> td;
        v.ty = base_type(p, cst, &td);
        if (v.ty == BAD || p > i) return false;
        if (!(p == a || is(p, "*") || is(p, "(") || name(p))) return false;
        if (p == a || is(p, "*") || is(p, "(")) {} else if (tx(p) != tx(i) && !is(p + 1, ",") && !is(p + 1, "=") && !is(p + 1, "[")) return false;
        v.isconst = cst; v.ptr = stars == 1;
        uint32_t q = i + 1; if (paren) q++;
        bool first = true, dropped = false;
        while (is(q, "[")) {
            uint32_t e = q + 1; int n = 1;
            for (; e < T.size() && n; e++) { if (is(e, "[")) n++; if (is(e, "]")) n--; }
            uint32_t save = q + 1;
            while (is(save, "static") || is(save, "const") || is(save, "restrict")) save++;
            if (first && params && !paren && !v.ptr) { v.ptr = true; dropped = true; }                  // a parameter's first dimension means nothing
            else { Poly d = poly(save, e - 1); if (!d.constant() || d.value() < 1) return false; v.dims.push_back(d.value()); }
            first = false; q = e;
        }
        // a typedef'd array: its dimensions come last, and a parameter loses the first of all
        if (!td.empty()) {
            v.dims.insert(v.dims.end(), td.begin(), td.end());
            if (params && !v.ptr && !dropped) { v.dims.erase(v.dims.begin()); v.ptr = true; }
        }
        return is(q, ",") || is(q, ";") || is(q, "=") || is(q, ")") || is(q, "__attribute__");
    }
    // A declaration in the header of a `for` ends with that loop.
    bool in_scope(uint32_t i, uint32_t floor, uint32_t t0) const {
        int n = 0;
        for (uint32_t k = i; k-- > floor;) {
            if (is(k, ")")) n++;
            else if (is(k, "(") && n-- == 0) return !(k > 0 && is(k - 1, "for")) || statement_end(k - 1) > t0;
            else if (is(k, "{") || is(k, "}")) break;
        }
        return true;
    }
    // Does the name at i look like it is being declared, in a way declarator() does not accept?
    bool refused(uint32_t i, uint32_t floor) const {
        uint32_t b = i; int nest = 0;
        for (; b > floor; b--) {
            if (is(b - 1, ")") || is(b - 1, "]")) nest++;
            else if (is(b - 1, "(") || is(b - 1, "[")) { if (nest) nest--; }
            else if (!nest && (is(b - 1, ";") || is(b - 1, "{") || is(b - 1, "}"))) break;
        }
        for (uint32_t k = b; k < i; k++) if (is(k, "volatile") || is(k, "_Atomic") || is(k, "typeof") || is(k, "__typeof__") || is(k, "__typeof") || is(k, "struct") || is(k, "union") || is(k, "enum")) return true;
        return b < i && T[b].kind == T_ID && i > b + 0 && (T[i - 1].kind == T_ID ? !is(i - 1, "return") && !is(i - 1, "else") && !is(i - 1, "do") && !is(i - 1, "sizeof") && !is(i - 1, "case") && !is(i - 1, "goto") : false);
    }
    // `n` at token t0, inside the function whose body starts at fn. local: only what the function itself declares.
    bool resolve(const str& n, Var& v, uint32_t t0, uint32_t fn, bool* local = nullptr, bool* other = nullptr) const {      // other: it is declared, as something else
        if (local) *local = true;
        if (n.compare(0, 4, "gkm_") == 0) { auto h = hidden.find(n); if (other) *other = false; if (h == hidden.end()) return false; v = h->second.v; return true; }
        auto member = [&](uint32_t i) { return i > 0 && (is(i - 1, ".") || is(i - 1, "->")); };     // `double *b = g->b;` declares the first
        if (other) *other = false;
        uint32_t p0 = fn; int nest = 0;                                                   // the parameter list in front of the body
        while (p0 > 0) { p0--; if (is(p0, ")")) nest++; if (is(p0, "(") && --nest == 0) break; if (is(p0, ";") || (is(p0, "}") && !nest)) break; }
        int low = D[t0];                                                                  // shallowest block between the candidate and the loop
        for (uint32_t i = t0; i-- > p0;) {
            low = std::min(low, D[i]);
            if (member(i)) continue;
            if (T[i].kind == T_ID && tx(i) == n && D[i] <= low && declarator(i, p0, v) && in_scope(i, p0, t0)) return true;
            // the nearest declaration decides, also when it is one this parser refuses (volatile, for one)
            if (T[i].kind == T_ID && tx(i) == n && D[i] <= low && i > p0 && i < t0 && refused(i, p0) && in_scope(i, p0, t0)) { if (other) *other = true; return false; }
        }
        if (local) *local = false;
        auto all = X->at.find(n);
        if (all == X->at.end()) return false;
        for (size_t k = all->second.size(); k-- > 0;) if (const uint32_t i = all->second[k]; i < p0 && D[i] == 0) { if (declarator(i, 0, v)) return true; if (refused(i, 0)) { if (other) *other = true; return false; } }
        return false;
    }

};

inline bool math_name(sv n) { return n == "fabs" || n == "fabsf" || n == "sqrt" || n == "sqrtf"; }

// ---- calls ----
// Replaces calls of functions of the same file by their bodies: `f(...);` of a void function by a block, a
// call of a function that is one `return` by its expression. Parameters that are never assigned become
// the arguments; the others, and the function's own variables, get names of their own.
class Expander {
public:
    Expander(const File& file, uint32_t loop, uint32_t body) : F(file), t0(loop), fn(body) {}
    str why;
    bool expand(const Text& X, uint32_t a, uint32_t b, str& out, int deep = 0) {
        for (uint32_t i = a; i < b; i++) {
            File::Func f;
            if (!(X.name(i) && X.is(i + 1, "(") && F.function(X.tx(i), t0, f))) { out += X.tx(i); out += ' '; continue; }
            const str n(X.tx(i));
            if (deep > 5 || f.b0 == fn) return fail("a call of `" + n + "`");
            const uint32_t e = X.match_paren(i + 1);
            if (e >= b) return fail("a call of `" + n + "`");
            std::vector<str> args;
            if (e > i + 2) for (uint32_t p = i + 2, s = p, k = 0; p <= e; p++) {
                if (X.is(p, "(") || X.is(p, "[")) k++;
                if ((p == e || X.is(p, ",")) && k == 0) { str x; if (!expand(X, s, p, x, deep + 1)) return false; args.push_back(x); s = p + 1; }
                else if (X.is(p, ")") || X.is(p, "]")) k--;
            }
            const bool statement = X.is(e + 1, ";") && (i == a || X.is(i - 1, ";") || X.is(i - 1, "{") || X.is(i - 1, "}") || X.is(i - 1, ")") || X.is(i - 1, "else") || X.is(i - 1, "do"));
            if (!inline_(f, n, args, statement, out, deep)) return false;
            i = statement ? e + 1 : e;
        }
        return true;
    }

private:
    const File& F; uint32_t t0, fn; int serial = 0;
    bool fail(const str& w) { if (why.empty()) why = w; return false; }
    bool assigned(sv n, uint32_t a, uint32_t b) const {
        for (uint32_t i = a; i < b; i++) if (F.T[i].kind == T_ID && F.tx(i) == n) {
            for (const char* o : {"=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>=", "++", "--"}) if (F.is(i + 1, o)) return true;
            if (F.is(i - 1, "++") || F.is(i - 1, "--") || (F.is(i - 1, "&") && !(F.T[i - 2].kind != T_PUNCT || F.is(i - 2, ")") || F.is(i - 2, "]")))) return true;
        }
        return false;
    }
    bool inline_(const File::Func& f, const str& n, const std::vector<str>& args, bool statement, str& out, int deep) {
        const str call = "a call of `" + n + "`";
        // what it returns
        bool isvoid = false; uint32_t r = f.name;
        while (r > 0 && F.D[r - 1] == 0 && !F.is(r - 1, ";") && !F.is(r - 1, "}")) r--;
        int rty = BAD;
        for (uint32_t i = r; i < f.name; i++) if (F.is(i, "void")) isvoid = true;
        for (uint32_t i = r; i < f.name; i++) if (F.is(i, "*") || F.is(i, "__attribute__") || F.is(i, "volatile")) return fail(call);
        if (!isvoid) { uint32_t p = r; bool c = false; while (F.is(p, "static") || F.is(p, "inline") || F.is(p, "__inline") || F.is(p, "__inline__") || F.is(p, "extern")) p++; rty = F.base_type(p, c); if (rty == BAD || p != f.name) return fail(call); }
        if (isvoid != statement) return fail(call);
        uint32_t b0 = f.b0 + 1, b1 = f.b1;
        if (isvoid) { if (b1 - b0 >= 2 && F.is(b1 - 1, ";") && F.is(b1 - 2, "return")) b1 -= 2; }
        else { if (!F.is(b0, "return") || F.statement_end(b0) != b1) return fail(call + ", which is more than one expression"); b0++; b1--; }
        for (uint32_t i = b0; i < b1; i++) if (F.is(i, "return") || F.is(i, "goto") || F.is(i, "static") || F.is(i, "extern") || F.is(i, "asm") || F.is(i, "__asm__")) return fail(call + ", which has `" + str(F.tx(i)) + "`");
        // parameters
        std::map<str, str> to; str decls; size_t na = 0; const str tag = "__gk" + std::to_string(++serial);
        if (!(f.p1 == f.p0 + 1 || (f.p1 == f.p0 + 2 && F.is(f.p0 + 1, "void")))) {
            for (uint32_t s = f.p0 + 1, p = s; p <= f.p1; p++) if (p == f.p1 || F.is(p, ",")) {
                uint32_t nm = 0; Var v;
                for (uint32_t i = s; i < p && !nm; i++) if (F.name(i) && (i + 1 == p || F.is(i + 1, "[") || F.is(i + 1, ")")) && F.declarator(i, f.p0, v)) nm = i;
                if (!nm || na >= args.size()) return fail(call);
                const str pn(F.tx(nm)), &a = args[na++]; const bool set = assigned(pn, b0, b1);
                std::vector<Tok> at; gpucc_offload::lex(a, at); const Text A{a, at, F.X, &F};
                if (v.array()) {
                    Var w; const str an(A.tx(0));
                    if (set || at.size() != 1 || !A.name(0) || !F.resolve(an, w, t0, fn) || !w.array() || w.ty != v.ty) return fail(call + " with something other than an array for `" + pn + "`");
                    std::vector<long> x = v.dims, y = w.dims; if (!v.ptr) x.erase(x.begin()); if (!w.ptr) y.erase(y.begin());
                    if (x != y) return fail(call + " with an array of another shape for `" + pn + "`");
                    to[pn] = an;
                } else {
                    bool keep = set;                                 // the parameter needs a variable of its own
                    for (uint32_t i = 0; i < at.size(); i++) { if (A.is(i, "[") && statement) keep = true; if (A.name(i) && assigned(A.tx(i), b0, b1)) keep = true; }
                    if (keep && !statement) return fail(call);
                    if (keep) { to[pn] = pn + tag; decls += str(cname(v.ty)) + " " + pn + tag + " = " + a + "; "; }
                    else {      // converted as by the call, unless it has the parameter's type anyway
                        Var w; const bool plain = at.size() == 1 && ((A.name(0) && F.resolve(str(A.tx(0)), w, t0, fn) && !w.array() && w.ty == v.ty) ||
                                                                     (v.ty == I32 && at[0].kind == T_NUM && A.tx(0).find_first_not_of("0123456789") == sv::npos && A.tx(0).size() < 10));
                        to[pn] = plain ? str(A.tx(0)) : str("((") + cname(v.ty) + ")(" + a + "))";
                    }
                }
                s = p + 1;
            }
        }
        if (na != args.size()) return fail(call);
        // its own variables
        for (uint32_t i = b0; i < b1; i++) {
            if (!(i == b0 || F.is(i - 1, ";") || F.is(i - 1, "{") || F.is(i - 1, "}") || (F.is(i - 1, "(") && F.is(i - 2, "for")))) continue;
            uint32_t p = i; bool c = false; std::vector<long> d;
            if (F.base_type(p, c, &d) == BAD || p == i) continue;
            while (p < b1) {
                while (F.is(p, "*") || F.is(p, "(") || F.is(p, "restrict") || F.is(p, "const")) p++;
                if (!F.name(p)) return fail(call);
                to[str(F.tx(p))] = str(F.tx(p)) + tag;
                int k = 0; for (; p < b1 && !(k == 0 && (F.is(p, ",") || F.is(p, ";"))); p++) { if (F.is(p, "(") || F.is(p, "[") || F.is(p, "{")) k++; if (F.is(p, ")") || F.is(p, "]") || F.is(p, "}")) k--; }
                if (!F.is(p, ",")) break;
                p++;
            }
        }
        str body;
        for (uint32_t i = b0; i < b1; i++) {
            auto m = F.T[i].kind == T_ID ? to.find(str(F.tx(i))) : to.end();
            if (m != to.end()) { if (F.is(i - 1, ".") || F.is(i - 1, "->")) return fail(call); body += m->second; }
            else {
                // a name of the file's: it must not mean something else where the call is
                Var v; bool local = false;
                if (F.name(i) && !F.is(i + 1, "(")) { (void)F.resolve(str(F.tx(i)), v, t0, fn, &local); if (local) return fail(call + ": `" + str(F.tx(i)) + "` means something else there"); }
                body += F.tx(i);
            }
            body += ' ';
        }
        std::vector<Tok> bt; gpucc_offload::lex(body, bt); const Text B{body, bt, F.X, &F}; str inner;
        if (!expand(B, 0, (uint32_t)bt.size(), inner, deep + 1)) return false;
        if (statement) out += "{ " + decls + inner + "} ";
        else out += str("((") + cname(rty) + ")(" + inner + ")) ";
        return true;
    }
};

// ---- the tree ----
struct Sym {
    str n; int ty = BAD; Var v;
    enum K { OUT, REG, LOC } k = OUT;       // declared outside the time loop, in it, in a nest
    int sets = 0;                           // stores in the whole time loop (a counter's loop counts as one)
    std::set<int> in;                       // nests that set it (-1: outside the nests)
    bool counter = false, has_val = false; Poly val; bool global = false; int slot = -1; bool used_out = false;
};
struct Ex { enum K { NUM, NAME, IDX, UN, BIN, CND, CAST, CALL } k; str op; int sym = -1; int ty = BAD; std::vector<int> a; int acc = -1; };
struct St { enum K { BLOCK, FOR, IF, DECL, SET, CONT, BREAK, SWAP } k; std::vector<int> s; int e = -1, l = -1; int loop = -1, sym = -1; str op; };
struct Loop { int sym = -1; int e0 = -1, e1 = -1; str rel; long step = 1; int body = -1, up = -1, nest = -1; bool decl = false;
              bool rect = false;      // bounds that never change, and every iteration surely happens
              bool aff = false, sure = false;                 // bounds known from the step and the counters around it; every iteration surely happens
              Poly first, last, bound; double w = 0; int btype = I32;
              Poly count() const { return step > 0 ? last.plus(first, -1).plus(Poly::num(1)) : first.plus(last, -1).plus(Poly::num(1)); }
              const Poly& lo() const { return step > 0 ? first : last; } const Poly& hi() const { return step > 0 ? last : first; } };
struct Access { int arr; std::vector<Poly> orig, subs; bool valid = true, write = false, cond = false, wrap = false, narrow = false; std::vector<int> loops; int nest, ex; bool exact = true; bool guarded = false; std::vector<Poly> guards; bool sure() const { return valid && !cond; } };
struct Red { int sym; char op; };           // '+', '>' (largest), '<' (smallest)
struct Check { int ex; size_t d; Poly at; };    // a store by ex must change nothing where its position d is `at`
struct Nest { int st; std::vector<int> band; std::vector<Red> red; std::vector<int> priv; bool host = false; double w = 0;
              std::vector<int> slice; int root = -1; std::vector<Check> checks;   // slice: loops that are one parallel loop together; root: what a thread runs
              std::vector<int> wave; std::vector<long> by; };   // loops run as wavefronts, and the factors of their counters in the number of the wave
struct Item { enum K { NEST, HOST, SWAP } k; int nest = -1; std::vector<int> st; std::set<int> arr; int op = -1; bool red = false; };

class Region {
public:
    Region(const File& file) : F(file) {}
    str why, kernels, host, open, close, what;
    uint32_t t0 = 0, t1 = 0;
    bool looked_like = false;              // a loop over loops, worth a line in the report when refused

    bool dense = false;                    // the statement is one nest by itself, not a loop over steps
    str instead;                           // another text for the loop, which computes the same

    bool match(uint32_t at, uint32_t body, int id) {
        t0 = at; fn = body; t1 = F.statement_end(at);
        if (t1 > F.T.size()) return false;
        bool loops = false, calls = false;
        for (uint32_t i = at + 1; i < t1; i++) { loops |= F.is(i, "for"); File::Func f; if (F.name(i) && F.is(i + 1, "(") && !calls && F.function(F.tx(i), at, f)) calls = true; if (F.is(i, "return") || F.is(i, "goto") || F.T[i].kind == T_STR) return false; }
        if (!loops && !calls) return false;
        Expander ex(F, at, body);
        if (!instead.empty()) text = instead;
        else if (const str named = F.hide(F, at, t1, at, body); ![&] {
                std::vector<Tok> nt; gpucc_offload::lex(named, nt); const Text Y{named, nt, F.X, &F}; str x;
                if (!ex.expand(Y, 0, (uint32_t)nt.size(), x)) return false;
                if (x.find("->") == str::npos && x.find(" . ") == str::npos) { text = x; return true; }
                std::vector<Tok> xt; gpucc_offload::lex(x, xt); const Text Z{x, xt, F.X, &F}; text = F.hide(Z, 0, (uint32_t)xt.size(), at, body); return true;      // members of an argument's structure
            }()) { why = ex.why; looked_like = loops; return false; }
        looked_like = loops || text.find("for ") != str::npos;
        gpucc_offload::lex(text, tok);
        X.reset(new Text{text, tok, F.X, &F});
        for (uint32_t i = 1; i < tok.size(); i++) if (X->is(i, "for")) {
            gpucc_offload::Parser mm(text, tok); gpucc_offload::Match m;
            if (mm.match(i, m)) return fail("a matrix multiply, which has kernels of its own");
        }
        scope.push_back({}); scope.push_back({});
        if (dense ? !one_nest() : !time_loop()) return false;
        parsed = true;
        return analyze() && members() && emit(id);
    }

    bool parsed = false;
    bool waves = false;      // try wavefronts (only when nothing else works)
    // The loop as an equivalent one that goes column by column, or "" (see by_steps).
    str by_steps_text() { return parsed ? by_steps() : str(); }

private:
    const File& F; uint32_t fn = 0;
    str text; std::vector<Tok> tok; std::unique_ptr<Text> X; uint32_t pos = 0;
    std::vector<Sym> S; std::vector<Ex> E; std::vector<St> B; std::vector<Loop> L; std::vector<Nest> N; std::vector<Access> A; std::vector<Item> I;
    std::vector<std::map<str, int>> scope;          // [0]: names from outside
    int nest = -1, lcur = -1, depth_if = 0;
    // the time loop: `for` with a counter, or a condition that is evaluated on the host
    bool counted = false, before = false; int tsym = -1; Poly tfirst, tlast; int cond = -1; Poly steps; bool tdecl = false; int tbound = -1;
    std::vector<int> top;                           // its statements
    int sw_a = -1, sw_b = -1; str sw_t; bool sw_decl = false;

    bool is(uint32_t i, const char* p) const { return X->is(i, p); }
    bool eat(const char* p) { if (is(pos, p)) { pos++; return true; } return false; }
    sv tx(uint32_t i) const { return X->tx(i); }
    bool name(uint32_t i) const { return X->name(i); }
    bool fail(const str& w) { if (why.empty()) why = w; return false; }
    int bad(const str& w) { fail(w); return -1; }
    int mk(Ex e) { E.push_back(std::move(e)); return (int)E.size() - 1; }
    int ms(St s) { B.push_back(std::move(s)); return (int)B.size() - 1; }
    template <class V> static bool has(const V& v, int x) { return std::find(v.begin(), v.end(), x) != v.end(); }

    // ---- names ----
    int find(const str& n) const { for (size_t i = scope.size(); i-- > 0;) { auto f = scope[i].find(n); if (f != scope[i].end()) return f->second; } return -1; }
    std::map<str, long> enums;                          // constants used, with their values
    int lookup(const str& n) {
        int s = find(n);
        if (s >= 0) return s;
        Var v; bool local = true;
        if (!F.resolve(n, v, t0, fn, &local)) return bad("the type of `" + n + "`");
        for (auto& x : S) if (x.n == n) return bad("two variables called `" + n + "`");
        Sym y; y.n = n; y.ty = v.ty; y.v = v; y.global = !local;
        if (v.array() && v.rank() > 4) return bad("more than four dimensions");
        S.push_back(y); scope[0][n] = (int)S.size() - 1;
        return (int)S.size() - 1;
    }
    int declare(const str& n, int ty) {
        // in the generated code all names of one kind share a scope: a second meaning would be mixed up
        for (auto& x : S) if (x.n == n && (x.k != Sym::LOC || nest < 0)) return bad("two variables called `" + n + "`");
        Sym y; y.n = n; y.ty = ty; y.k = nest < 0 ? Sym::REG : Sym::LOC;
        S.push_back(y); scope.back()[n] = (int)S.size() - 1;
        return (int)S.size() - 1;
    }

    // ---- expressions ----
    int cast_to(int e, int ty) { if (e < 0 || E[e].ty == ty) return e; Ex c{Ex::CAST, "", -1, ty, {e}}; return mk(c); }
    int bin(const str& op, int l, int r) {
        if (l < 0 || r < 0) return -1;
        const int a = E[l].ty, b = E[r].ty;
        Ex x{Ex::BIN, op, -1, join(a, b), {l, r}};
        if (op == "&&" || op == "||" || op == "<" || op == ">" || op == "<=" || op == ">=" || op == "==" || op == "!=") x.ty = I32;
        else if (op == "%" || op == "&" || op == "|" || op == "^") { if (is_fp(x.ty)) return bad("an expression"); }
        else if (op == "<<" || op == ">>") {
            x.ty = promote(a);
            if (is_fp(a) || E[r].k != Ex::NUM || is_fp(b) || strtol(E[r].op.c_str(), nullptr, 0) >= 8 * size_of(x.ty)) return bad("a shift by a variable amount");
        }
        return mk(x);
    }
    int level(int p) {
        static const std::vector<std::vector<const char*>> ops = {{"||"}, {"&&"}, {"|"}, {"^"}, {"&"}, {"==", "!="}, {"<", ">", "<=", ">="}, {"<<", ">>"}, {"+", "-"}, {"*", "/", "%"}};
        if (p == (int)ops.size()) return unary();
        int l = level(p + 1);
        for (;;) {
            const char* o = nullptr; for (const char* c : ops[p]) if (is(pos, c)) o = c;
            if (l < 0 || !o) return l;
            pos++; l = bin(o, l, level(p + 1));
        }
    }
    int expr() {
        int c = level(0);
        if (c < 0 || !eat("?")) return c;
        int a = expr(); if (a < 0) return a;
        if (!eat(":")) return bad("an expression");
        int b = expr(); if (b < 0) return b;
        return mk({Ex::CND, "", -1, join(E[a].ty, E[b].ty), {c, a, b}});
    }
    int unary() {
        for (const char* o : {"-", "+", "!", "~"}) if (eat(o)) {
            int e = unary(); if (e < 0) return e;
            if (*o == '~' && is_fp(E[e].ty)) return bad("an expression");
            return mk({Ex::UN, o, -1, *o == '!' ? (int)I32 : promote(E[e].ty), {e}});
        }
        if (is(pos, "(")) {
            uint32_t p = pos + 1; bool c = false; const int t = X->base_type(p, c);
            if (t != BAD && is(p, ")")) { pos = p + 1; int e = unary(); if (e < 0) return e; return mk({Ex::CAST, "", -1, t, {e}}); }
        }
        return primary();
    }
    int primary() {
        if (eat("(")) { int e = expr(); if (e < 0) return e; return eat(")") ? e : bad("an expression"); }
        if (pos < tok.size() && tok[pos].kind == T_NUM) {
            const str v(tx(pos++)); const bool hex = v.size() > 1 && (v[1] == 'x' || v[1] == 'X');
            if (!hex && v.find_first_of(".eE") != str::npos) {
                if (v.find_first_not_of("0123456789.eE+-fF") != str::npos) return bad("a constant");
                return mk({Ex::NUM, v, -1, v.back() == 'f' || v.back() == 'F' ? F32 : F64, {}});
            }
            char* e; errno = 0; const unsigned long x = strtoul(v.c_str(), &e, 0); const str suf(e);
            if (errno || x > 2147483647ul || !(suf.empty() || suf == "u" || suf == "U" || suf == "l" || suf == "L" || suf == "ul" || suf == "UL")) return bad("a constant");
            return mk({Ex::NUM, v, -1, suf.empty() ? I32 : suf.size() == 2 ? U64 : suf == "l" || suf == "L" ? I64 : U32, {}});
        }
        if (!name(pos)) return bad(str("`") + str(tx(pos)) + "`");
        const str n(tx(pos));
        if (is(pos + 1, "(")) {
            if (!math_name(n)) return bad("a call of `" + n + "`");
            pos += 2; int e = expr(); if (e < 0) return e; if (!eat(")")) return bad("an expression");
            const int t = n.back() == 'f' ? F32 : F64;
            return mk({Ex::CALL, n, -1, t, {cast_to(e, t)}});
        }
        pos++;
        if (long c; find(n) < 0 && F.enumerator(n, c)) {
            Var v; bool other = false;
            if (!F.resolve(n, v, t0, fn, nullptr, &other) && !other) { enums[n] = c; return mk({Ex::NUM, std::to_string(c), -1, I32, {}}); }
        }
        const int s = lookup(n);
        if (s < 0) return s;
        Ex x{Ex::NAME, n, s, S[s].ty, {}};
        while (is(pos, "[")) { pos++; int e = expr(); if (e < 0) return e; if (is_fp(E[e].ty) || !eat("]")) return bad("a subscript"); x.k = Ex::IDX; x.a.push_back(e); }
        if (is(pos, ".") || is(pos, "->")) return bad("a member of `" + n + "`");
        if (S[s].v.array() ? x.a.size() != S[s].v.rank() : x.k == Ex::IDX) return bad("`" + n + "` with other subscripts than dimensions");
        return mk(x);
    }

    // ---- statements ----
    void set(int s) { S[s].sets++; S[s].in.insert(nest); }
    int block_until(const char* end) {
        St b{St::BLOCK, {}}; scope.push_back({});
        while (!is(pos, end)) { if (pos >= tok.size()) return bad("the end of a block"); int s = stmt(); if (s < 0) return s; b.s.push_back(s); }
        pos++; scope.pop_back();
        return ms(b);
    }
    int stmt() {
        if (eat(";")) return ms({St::BLOCK, {}});
        if (eat("{")) return block_until("}");
        if (is(pos, "for")) return for_();
        if (is(pos, "(") && is(pos + 1, "void") && is(pos + 2, ")")) { pos += 3; if (expr() < 0) return -1; return eat(";") ? ms({St::BLOCK, {}}) : bad("a statement that is not an assignment"); }
        if (is(pos, "do") || is(pos, "while")) return bad("a `" + str(tx(pos)) + "` loop inside the time loop");
        if (eat("if")) {
            if (!eat("(")) return bad("a condition");
            St s{St::IF, {}}; s.e = expr(); if (s.e < 0) return -1; if (!eat(")")) return bad("a condition");
            depth_if++;
            int t = stmt(); if (t < 0) return t; s.s.push_back(t);
            if (eat("else")) { int u = stmt(); if (u < 0) return u; s.s.push_back(u); }
            depth_if--;
            return ms(s);
        }
        if (is(pos, "continue") || is(pos, "break")) {
            const bool b = is(pos, "break"); pos++;
            if (lcur < 0 || !eat(";")) return bad(b ? "a `break` out of the time loop" : "a `continue` of the time loop");
            return ms({b ? St::BREAK : St::CONT, {}});
        }
        if (nest < 0) { int s = swap(); if (s != -2) return s; }
        if (nest < 0 && lcur < 0 && !depth_if && name(pos) && is(pos + 1, "[")) {      // a single store: a nest without loops
            nest = (int)N.size(); N.push_back({});
            const int s = assign(); if (s < 0) return s;
            N[nest].st = s; single[s] = nest; nest = -1;
            return s;
        }
        uint32_t p = pos; bool c = false; const int ty = X->base_type(p, c);
        if (ty != BAD && name(p)) {                                       // a declaration
            pos = p; St b{St::BLOCK, {}}; b.op = ",";
            do {
                if (!name(pos)) return bad("a declaration");
                const str n(tx(pos++)); St d{St::DECL, {}};
                if (eat("=")) { d.e = conv(expr(), ty); if (d.e < 0) return -1; }
                d.sym = declare(n, ty); if (d.sym < 0) return -1;
                if (d.e >= 0) set(d.sym);
                b.s.push_back(ms(d));
            } while (eat(","));
            if (!eat(";")) return bad("a declaration");
            return ms(b);
        }
        return assign();
    }
    std::map<int, int> single;
    int conv(int e, int ty) { return e < 0 ? -1 : E[e].ty == ty ? e : cast_to(e, ty); }
    int assign() {
        St s{St::SET, {}}; str pre;
        if (eat("++")) pre = "+"; else if (eat("--")) pre = "-";
        if (!name(pos)) return bad(str("`") + str(tx(pos)) + "`");
        const str n(tx(pos));
        if (is(pos + 1, "(") ) return bad("a call of `" + n + "`");
        s.l = primary(); if (s.l < 0) return -1;
        if (!pre.empty() || is(pos, "++") || is(pos, "--")) {
            if (pre.empty()) { pre = is(pos, "++") ? "+" : "-"; pos++; }
            s.op = pre; s.e = mk({Ex::NUM, "1", -1, I32, {}});
        } else {
            bool ok = false;
            for (const char* o : {"=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^="}) if (eat(o)) { s.op = str(o).substr(0, strlen(o) - 1); ok = true; break; }
            if (!ok) return bad("a statement that is not an assignment");
            s.e = expr(); if (s.e < 0) return -1;
        }
        if (!eat(";")) return bad("a statement that is not an assignment");
        const int ex = s.l, sy = E[ex].sym;
        if (E[ex].k == Ex::NAME && S[sy].v.array()) return bad("a store to the pointer `" + n + "`");
        if (S[sy].v.isconst && S[sy].v.array()) return bad("a store to a constant");
        if (!s.op.empty()) { s.e = bin(s.op, mk(Ex(E[ex])), s.e); if (s.e < 0) return -1; }      // x op= e is x = x op (e)
        s.e = conv(s.e, E[ex].ty);
        if (E[ex].k == Ex::NAME) { s.sym = sy; for (int l = lcur; l >= 0; l = L[l].up) if (L[l].sym == sy) return bad("a store to the counter `" + n + "`"); if (sy == tsym) return bad("a store to the counter `" + n + "`"); set(sy); }
        return ms(s);
    }
    bool header(Loop& l) {                                                  // behind `for`
        if (!eat("(")) return fail("loop header");
        uint32_t p = pos; bool c = false; const int ty = X->base_type(p, c);
        if (ty != BAD) { if (is_fp(ty) || ty < I32 || !name(p) || !is(p + 1, "=")) return fail("loop header"); pos = p; l.decl = true; }
        if (!name(pos) || !is(pos + 1, "=")) return fail("loop header");
        const str n(tx(pos)); pos += 2;
        l.e0 = expr(); if (l.e0 < 0) return false;
        l.sym = l.decl ? declare(n, ty) : lookup(n);
        if (l.sym < 0) return false;
        if (S[l.sym].v.array() || is_fp(S[l.sym].ty) || S[l.sym].ty < I32) return fail("the counter `" + n + "`");
        l.e0 = conv(l.e0, S[l.sym].ty);
        if (!eat(";") || tx(pos) != n) return fail("loop condition");
        pos++;
        for (const char* o : {"<", "<=", ">", ">="}) if (is(pos, o)) l.rel = o;
        if (l.rel.empty()) return fail("loop condition");
        pos++; l.e1 = level(7); if (l.e1 < 0) return false;
        if (!eat(";")) return fail("loop condition");
        auto num = [&](long& v) { if (pos < tok.size() && tok[pos].kind == T_NUM) { const str t(tx(pos)); char* e; v = strtol(t.c_str(), &e, 0); if (!*e && v > 0 && v < 1000000) { pos++; return true; } } return false; };
        long k = 0;
        if (is(pos, "++") || is(pos, "--")) { l.step = is(pos, "++") ? 1 : -1; pos++; if (tx(pos++) != n) return fail("loop step"); }
        else {
            if (tx(pos++) != n) return fail("loop step");
            if (eat("++")) l.step = 1; else if (eat("--")) l.step = -1;
            else if (eat("+=") && num(k)) l.step = k; else if (is(pos - 1, "-=") || (is(pos, "-=") && ++pos)) { if (!num(k)) return fail("loop step"); l.step = -k; }
            else if (eat("=") && tx(pos) == n) { pos++; const bool m = is(pos, "-"); if (!(m || is(pos, "+"))) return fail("loop step"); pos++; if (!num(k)) return fail("loop step"); l.step = m ? -k : k; }
            else return fail("loop step");
        }
        if (!eat(")") || (l.step > 0) != (l.rel[0] == '<')) return fail("loop step");
        l.btype = join(S[l.sym].ty, E[l.e1].ty);
        return !is_fp(E[l.e1].ty) || fail("a floating-point bound");
    }
    int for_() {
        pos++;
        const bool outer = nest < 0 && lcur < 0;
        if (outer) { nest = (int)N.size(); N.push_back({}); }
        scope.push_back({});
        Loop l; if (!header(l)) return -1;
        S[l.sym].counter = true; set(l.sym);
        for (int o = lcur; o >= 0; o = L[o].up) if (L[o].sym == l.sym) return bad("a counter used by two loops at once");
        if (l.sym == tsym) return bad("a counter used by two loops at once");
        l.up = lcur; l.nest = nest; const int id = (int)L.size(); L.push_back(l); lcur = id;
        const int b = stmt(); if (b < 0) return -1;
        L[id].body = b; lcur = L[id].up; scope.pop_back();
        St s{St::FOR, {b}}; s.loop = id; const int r = ms(s);
        if (outer) { N[nest].st = r; nest = -1; }
        return r;
    }
    // [type *] tmp = a; a = b; b = tmp;      -2: something else
    int swap() {
        uint32_t p = pos; bool d = false;
        if (!(name(p) && is(p + 1, "="))) { bool c = false; if (X->base_type(p, c) == BAD || !is(p, "*")) return -2; p++; d = true; while (is(p, "restrict") || is(p, "__restrict")) p++; }
        if (!(name(p) && is(p + 1, "=") && name(p + 2) && is(p + 3, ";") && is(p + 5, "=") && name(p + 6) && is(p + 7, ";") && is(p + 9, "=") && is(p + 11, ";"))) return -2;
        if (tx(p + 4) != tx(p + 2) || tx(p + 8) != tx(p + 6) || tx(p + 10) != tx(p) || tx(p + 2) == tx(p + 6) || tx(p) == tx(p + 2) || tx(p) == tx(p + 6)) return -2;
        const int a = lookup(str(tx(p + 2))), b = lookup(str(tx(p + 6)));
        if (a < 0 || b < 0) return -1;
        if (!S[a].v.array() && !S[b].v.array()) return -2;               // three scalars
        if (sw_a >= 0 || depth_if) return bad("a second pointer swap");
        for (int x : {a, b}) if (!S[x].v.ptr) return bad("a swap of something other than two pointers");
        if (S[a].ty != S[b].ty || S[a].v.dims != S[b].v.dims || S[a].v.isconst != S[b].v.isconst) return bad("a swap of pointers of different types");
        sw_t = str(tx(p)); sw_a = a; sw_b = b; sw_decl = d;
        if (!d) { Var v; if (!F.resolve(sw_t, v, t0, fn) || !v.ptr || v.dims != S[a].v.dims || v.ty != S[a].ty) return bad("the type of `" + sw_t + "`"); }
        for (auto& x : S) if (x.n == sw_t && !(d && x.k == Sym::LOC)) return bad("the swap's helper is used elsewhere");
        pos = p + 12;
        return ms({St::SWAP, {}});
    }
    void flatten(int s) { if (B[s].k == St::BLOCK) { auto v = B[s].s; for (int x : v) flatten(x); } else top.push_back(s); }

    bool one_nest() {
        if (!is(0, "for")) return false;
        const int s = stmt(); if (s < 0) return false;
        counted = true; tdecl = true; tsym = -1; tfirst = tlast = Poly(); steps = Poly::num(1);
        flatten(s);
        return N.size() == 1;
    }
    bool time_loop() {
        int b = -1;
        if (is(0, "for")) {
            pos = 1; Loop l;
            if (!header(l) || l.step != 1) return fail("the time loop's header");
            counted = true; tsym = l.sym; tdecl = l.decl; S[tsym].counter = true; S[tsym].sets = 1;
            tfirst = poly(l.e0); tlast = poly(l.e1); tbound = l.btype;
            if (l.rel == "<") tlast = tlast.plus(Poly::num(1), -1);
            b = stmt(); if (b < 0) return false;
            if (!invariant(tfirst) || !invariant(tlast)) return fail("bounds of the time loop that change in it");
            steps = tlast.plus(tfirst, -1).plus(Poly::num(1));
        } else if (is(0, "do")) {
            pos = 1; b = stmt(); if (b < 0) return false;
            if (!eat("while") || !eat("(")) return fail("the time loop's condition");
            cond = expr(); if (cond < 0) return false;
        } else if (is(0, "while")) {
            pos = 1; before = true; if (!eat("(")) return false;
            cond = expr(); if (cond < 0 || !eat(")")) return fail("the time loop's condition");
            b = stmt(); if (b < 0) return false;
        } else return false;
        flatten(b);
        if (N.empty() || N.size() > 12) return fail("no loop nest inside");
        looked_like = true;
        return true;
    }

    // ---- polynomials of the tree ---- counters appear as "#<loop>", the step as "#t"
    static bool is_counter(const str& n) { return n[0] == '#'; }
    std::vector<int> open_;                                              // loops around the place being looked at
    // 32-bit unsigned arithmetic is arithmetic modulo 2^32: fine for a whole subscript, whose value is checked
    // to lie below 2^32, but not for a part of a wider one. up: the type around the expression.
    Poly poly(int e, int up = BAD) {
        const Ex& x = E[e];
        if ((x.k == Ex::UN || x.k == Ex::BIN) && x.ty == U32 && up != BAD && up != U32) return Poly::none();
        switch (x.k) {
            case Ex::NUM: return is_fp(x.ty) ? Poly::none() : Poly::num(strtol(x.op.c_str(), nullptr, 0));
            case Ex::NAME: {
                const Sym& s = S[x.sym];
                for (size_t i = open_.size(); i-- > 0;) if (L[open_[i]].sym == x.sym) return Poly::name("#" + std::to_string(open_[i]));
                if (x.sym == tsym) return Poly::name("#t");
                if (s.has_val) { for (auto& t : s.val.t) for (auto& n : t.first) if (is_counter(n) && n != "#t" && !has(open_, atoi(n.c_str() + 1))) return Poly::none(); return s.val; }
                return s.k == Sym::OUT && !s.sets && !is_fp(s.ty) ? Poly::name(s.n) : Poly::none();
            }
            case Ex::UN: if (x.op == "+") return poly(x.a[0], x.ty); if (x.op != "-") return Poly::none(); return Poly().plus(poly(x.a[0], x.ty), -1);
            case Ex::BIN: {
                if ((x.op == "/" || x.op == "%") && !is_fp(x.ty)) {              // of constants: N / 2
                    const Poly l = poly(x.a[0], x.ty), r = poly(x.a[1], x.ty);
                    return l.constant() && r.constant() && l.value() >= 0 && r.value() > 0 ? Poly::num(x.op == "/" ? l.value() / r.value() : l.value() % r.value()) : Poly::none();
                }
                if (!(x.op == "+" || x.op == "-" || x.op == "*") || is_fp(x.ty)) return Poly::none();
                const Poly l = poly(x.a[0], x.ty), r = poly(x.a[1], x.ty);
                return x.op == "*" ? l.times(r) : l.plus(r, x.op == "+" ? 1 : -1);
            }
            case Ex::CAST: { const int f = E[x.a[0]].ty; if (is_fp(x.ty) || is_fp(f) || size_of(x.ty) < size_of(f) || x.ty < I32 || (f == U32 && x.ty == I32)) return Poly::none(); return poly(x.a[0], f == U32 && x.ty != U32 ? x.ty : (int)BAD); }
            default: return Poly::none();
        }
    }
    bool invariant(const Poly& p) const { if (!p.ok) return false; for (auto& t : p.t) for (auto& n : t.first) { if (is_counter(n)) return false; for (auto& s : S) if (s.n == n && s.k == Sym::OUT && s.sets) return false; } return true; }
    // A poly as C text. kernel: with the counters' names, for use inside a kernel.
    str ptext(const Poly& p, bool kernel = false) const {
        if (p.t.empty()) return "0L";
        str s = "(";
        for (auto& e : p.t) {
            if (s.size() > 1) s += " + ";
            s += std::to_string(e.second) + "L";
            for (auto& n : e.first) s += " * (long)(" + (!is_counter(n) ? n : kernel ? n == "#t" ? S[tsym].n : S[L[atoi(n.c_str() + 1)].sym].n : str("0")) + ")";
        }
        return s + ")";
    }

    // ---- walking a nest ----
    struct Walk { int nest; bool host; std::set<int> set; bool cond; double w; bool hard = false; std::vector<Poly> guards; };   // set: scalars that surely have a value of this iteration; guards: conditions around, as sums >= 0; hard: there are others
    bool reads(int e, int sym) const { if (e < 0) return false; if (E[e].sym == sym) return true; for (int a : E[e].a) if (reads(a, sym)) return true; return false; }
    int count_reads(int st, int sym) const {
        const St& s = B[st]; int n = 0;
        std::function<int(int)> in = [&](int e) { if (e < 0) return 0; int k = E[e].k == Ex::NAME && E[e].sym == sym; for (int a : E[e].a) k += in(a); return k; };
        n += in(s.e); if (s.l >= 0) for (int a : E[s.l].a) n += in(a);
        if (s.loop >= 0) n += in(L[s.loop].e0) + in(L[s.loop].e1);
        for (int k : s.s) n += count_reads(k, sym);
        return n;
    }
    int count_sets(int st, int sym) const { const St& s = B[st]; int n = (s.k == St::SET || s.k == St::DECL) && s.sym == sym && s.e >= 0; if (s.loop >= 0) n += L[s.loop].sym == sym; for (int k : s.s) n += count_sets(k, sym); return n; }
    bool same(int a, int b) const { const Ex &x = E[a], &y = E[b]; if (x.k != y.k || x.op != y.op || x.sym != y.sym || x.ty != y.ty || x.a.size() != y.a.size()) return false; for (size_t i = 0; i < x.a.size(); i++) if (!same(x.a[i], y.a[i])) return false; return true; }
    static int only(const std::vector<St>& B, int s) { while (B[s].k == St::BLOCK && B[s].s.size() == 1) s = B[s].s[0]; return s; }
    int strip(int e) const { while (E[e].k == Ex::CAST) e = E[e].a[0]; return e; }

    // s += e, s = s + e, s -= e  over integers: e, and the sign. -1: not that
    int sum_term(int st, int sym, bool& neg) const {
        const St& s = B[st];
        if (s.k != St::SET || s.sym != sym || is_fp(S[sym].ty)) return -1;
        const Ex& x = E[strip(s.e)];
        if (x.k != Ex::BIN || (x.op != "+" && x.op != "-") || is_fp(x.ty)) return -1;
        for (int k = 0; k < (x.op == "+" ? 2 : 1); k++) if (E[strip(x.a[k])].k == Ex::NAME && E[strip(x.a[k])].sym == sym && !reads(x.a[1 - k], sym)) { neg = x.op == "-"; return x.a[1 - k]; }
        return -1;
    }
    // if (e > m) m = e;    -1: not that
    int extreme_term(int st, int sym, char& op) const {
        const St& s = B[st];
        if (s.k != St::IF || s.s.size() != 1) return -1;
        const Ex& c = E[s.e];
        if (c.k != Ex::BIN || (c.op != ">" && c.op != "<")) return -1;
        const int in = only(B, s.s[0]);
        if (B[in].k != St::SET || B[in].sym != sym) return -1;
        for (int k = 0; k < 2; k++) if (E[c.a[k]].k == Ex::NAME && E[c.a[k]].sym == sym) {
            const int e = c.a[1 - k];
            if (reads(e, sym) || E[e].ty != S[sym].ty || S[sym].ty == U64 || !same(e, B[in].e)) return -1;
            op = (c.op == ">") == (k == 1) ? '>' : '<';
            return e;
        }
        return -1;
    }
    bool find_red(int st, int sym, char& op, bool& pure) const {               // all stores to sym below st have one of these forms
        const St& s = B[st]; bool neg; char o = 0;
        if (s.k == St::SET && s.sym == sym) { if (sum_term(st, sym, neg) < 0) return pure = false; o = '+'; }
        else if (s.k == St::IF && extreme_term(st, sym, o) >= 0) {}
        else { for (int k : s.s) if (!find_red(k, sym, op, pure)) return false; return true; }
        if (op && op != o) return pure = false;
        op = o; return true;
    }

    bool visit(int e, Walk& w) {
        if (e < 0) return true;
        Ex& x = E[e];
        switch (x.k) {
            case Ex::NUM: return true;
            case Ex::NAME: {
                const Sym& s = S[x.sym];
                if (s.v.array()) return fail("`" + s.n + "` without subscripts");
                for (int l : open_) if (L[l].sym == x.sym) return true;
                if (w.set.count(x.sym) || x.sym == tsym) return true;
                if (!w.host) { if (s.in.count(w.nest)) return fail("`" + s.n + "`, which may be used before it is set in the nest"); }
                for (int n : s.in) if (n >= 0 && n != w.nest && !N[n].host && !is_red(n, x.sym)) return fail("`" + s.n + "`, used after the nest that sets it");
                return true;
            }
            case Ex::IDX: {
                {   // address arithmetic costs the processor next to nothing
                    const double w0 = w.w; const auto subs = x.a;
                    for (int a : subs) if (!visit(a, w)) return false;
                    w.w = w0;
                }
                Access a; a.arr = x.sym; a.cond = w.cond; a.loops = open_; a.nest = w.nest; a.ex = e;
                a.guarded = w.cond && !w.hard && !w.guards.empty(); a.guards = w.guards;
                for (int l : open_) if (!L[l].sure) { a.cond = true; a.guarded = false; }
                for (int k : E[e].a) { Poly p = poly(k); a.valid &= p.ok; if (!p.ok) w.w += 2; a.wrap |= E[k].ty == U32; a.narrow |= E[k].ty == I32; a.orig.push_back(p); }
                E[e].acc = (int)A.size(); A.push_back(a);
                return true;
            }
            case Ex::BIN: if (x.op == "&&" || x.op == "||") { const int l = x.a[0], r = x.a[1]; if (!visit(l, w)) return false; const bool c = w.cond, h = w.hard; w.cond = w.hard = true; const bool ok = visit(r, w); w.cond = c; w.hard = h; w.w += 1; return ok; }
                w.w += x.op == "/" || x.op == "%" ? 12 : 1; break;
            case Ex::CND: { const auto a = x.a; if (!visit(a[0], w)) return false; const bool c = w.cond, h = w.hard; w.cond = w.hard = true; const bool ok = visit(a[1], w) && visit(a[2], w); w.cond = c; w.hard = h; w.w += 1; return ok; }
            case Ex::CALL: w.w += x.op[0] == 's' ? 16 : 1; break;
            default: break;
        }
        const auto a = x.a;
        for (int k : a) if (!visit(k, w)) return false;
        return true;
    }
    bool is_red(int n, int sym) const { for (auto& r : N[n].red) if (r.sym == sym) return true; return false; }

    bool walk(int st, Walk& w) {
        const St s = B[st];
        switch (s.k) {
            case St::BLOCK: for (int k : s.s) if (!walk(k, w)) return false; return true;
            case St::CONT: case St::BREAK: {
                // what follows in the loop may not happen
                if (s.k == St::BREAK) for (int l : open_) if (l == open_.back() && has(bandset, l)) return fail("a `break` out of a parallel loop");
                jumped = true; w.cond = w.hard = true; return true;
            }
            case St::DECL: {
                if (s.e < 0) return true;
                if (!visit(s.e, w)) return false;
                w.w += 0.5; value(s.sym, s.e); w.set.insert(s.sym); return true;
            }
            case St::SET: {
                bool neg;
                if (!w.host && s.sym >= 0 && is_red(w.nest, s.sym)) { w.w += 1; return visit(sum_term(st, s.sym, neg), w); }
                if (!visit(s.e, w)) return false;
                w.w += 0.5;
                if (s.sym >= 0) { value(s.sym, s.e); if (!w.host) priv(w.nest, s.sym); w.set.insert(s.sym); return true; }
                if (!visit(s.l, w)) return false;
                A[E[s.l].acc].write = true; return true;
            }
            case St::IF: {
                char op;
                if (!w.host) for (auto& r : N[w.nest].red) if (extreme_term(st, r.sym, op) >= 0) { w.w += 1; return visit(extreme_term(st, r.sym, op), w); }
                if (!visit(s.e, w)) return false;
                const bool c = w.cond, h = w.hard; w.cond = true; w.w += 1; const auto before_ = w.set; const double w0 = w.w;
                const auto around = w.guards; std::vector<Poly> g; const bool plain = guard(s.e, g);
                if (plain) w.guards.insert(w.guards.end(), g.begin(), g.end()); else w.hard = true;
                if (!walk(s.s[0], w)) return false;
                w.guards = around; w.hard = h || jumped || !plain || g.size() != 1;
                if (!w.hard) w.guards.push_back(Poly::num(-1).plus(g[0], -1));          // not (g >= 0)
                auto after = w.set; w.set = before_;
                if (s.s.size() > 1 && !walk(s.s[1], w)) return false;
                std::set<int> both; for (int x : w.set) if (after.count(x)) both.insert(x);
                w.set = both; w.w = w0 + (w.w - w0) / 2; w.guards = around; w.hard = h || jumped; w.cond = c || jumped; return true;
            }
            case St::FOR: {
                Loop& l = L[s.loop];
                if (!visit(l.e0, w) || !visit(l.e1, w)) return false;
                l.first = poly(l.e0); l.bound = poly(l.e1); l.last = l.rel == "<" ? l.bound.plus(Poly::num(1), -1) : l.rel == ">" ? l.bound.plus(Poly::num(1)) : l.bound;
                l.rect = !w.cond && !breaks(l.body) && labs(l.step) == 1 && invariant(l.first) && invariant(l.last) && !(is_unsigned(l.btype) && l.step < 0);
                for (int o : open_) l.rect &= L[o].rect;
                l.aff = labs(l.step) == 1 && affine(l.first) && affine(l.last) && !(is_unsigned(l.btype) && l.step < 0) && unit(l.count());
                l.sure = l.aff && !w.cond && !breaks(l.body);
                for (int o : open_) l.sure &= L[o].sure;
                if (!l.aff) {      // its bound must stay put, so that it ends
                    std::set<int> v; names(l.e1, v);
                    for (int x : v) if (count_sets(l.body, x)) return fail("a loop that changes its own bound");
                    if (loads(l.e1)) return fail("a loop bound taken from an array");
                }
                const auto keep = w.set; const double w0 = w.w; w.w = 0; const bool c = w.cond, h = w.hard, j = jumped;
                open_.push_back(s.loop); jumped = false;
                const bool ok = walk(l.body, w);
                open_.pop_back(); jumped = j; w.cond = c; w.hard = h;
                l.w = w.w; w.w = w0 + 0.5; w.set = keep;
                if (!w.host && S[l.sym].k != Sym::LOC) priv(w.nest, l.sym);
                return ok;
            }
            case St::SWAP: return true;
        }
        return false;
    }
    bool breaks(int st) const { if (B[st].k == St::BREAK) return true; if (B[st].k == St::FOR) return false; for (int k : B[st].s) if (breaks(k)) return true; return false; }
    // A condition on the counters alone, as sums that have to be >= 0: `i < j - 1 && i + 1 < n`.
    bool guard(int e, std::vector<Poly>& g) {
        const Ex& x = E[e = strip(e)];
        if (x.k != Ex::BIN) return false;
        const str op = x.op; const int a = x.a[0], b = x.a[1];
        if (op == "&&") return guard(a, g) && guard(b, g);
        if (op != "<" && op != "<=" && op != ">" && op != ">=") return false;
        for (int q : {a, b}) if (E[q].ty != I32 && E[q].ty != I64) return false;
        const Poly l = poly(a), r = poly(b); if (!affine(l) || !affine(r)) return false;
        Poly d = op[0] == '<' ? r.plus(l, -1) : l.plus(r, -1); if (op.size() == 1) d = d.plus(Poly::num(1), -1);
        if (!unit(d)) return false;
        g.push_back(d); return true;
    }
    // Over what never changes, the step, and counters of the loops around that are known themselves.
    bool affine(const Poly& p) const {
        if (!p.ok) return false;
        Poly inv;
        for (auto& t : p.t) {
            bool c = false; for (auto& n : t.first) c |= is_counter(n);
            if (!c) { inv.add(t.first, t.second); continue; }
            if (t.first.size() != 1) return false;
            if (t.first[0] != "#t") { const int l = atoi(t.first[0].c_str() + 1); if (!has(open_, l) || !L[l].aff) return false; }
        }
        return invariant(inv);
    }
    static bool unit(const Poly& count) { for (auto& t : count.t) if (t.first.size() == 1 && is_counter(t.first[0]) && labs(t.second) != 1) return false; return true; }
    bool jumped = false; std::vector<int> bandset;
    void names(int e, std::set<int>& v) const { if (E[e].k == Ex::NAME) v.insert(E[e].sym); for (int a : E[e].a) names(a, v); }
    bool loads(int e) const { if (E[e].k == Ex::IDX) return true; for (int a : E[e].a) if (loads(a)) return true; return false; }
    bool int_div(int e) const { if (E[e].k == Ex::BIN && (E[e].op == "/" || E[e].op == "%") && !is_fp(E[e].ty) && E[strip(E[e].a[1])].k != Ex::NUM) return true; for (int a : E[e].a) if (int_div(a)) return true; return false; }
    void value(int sym, int e) {                                                 // an integer that is set once stands for its expression
        Sym& s = S[sym]; s.has_val = false;
        if (is_fp(s.ty) || s.ty == U32 || (s.sets != 1 && !(vnest >= 0 && s.in.count(vnest) && count_sets(N[vnest].st, sym) == 1))) return;
        const int in = strip(e); if (E[in].ty == U32 || size_of(E[in].ty) > size_of(s.ty)) return;
        Poly p = poly(e); if (p.ok) { s.val = p; s.has_val = true; }
    }
    int vnest = -1;                                        // the nest being walked: a value holds inside it
    void forget() { for (auto& s : S) if (s.has_val && !(s.k == Sym::REG && s.sets == 1 && invariant(s.val))) s.has_val = false; }
    void priv(int n, int sym) { if (!has(N[n].priv, sym)) N[n].priv.push_back(sym); }

    // `x = ...;` as a statement of a block; `for (x = ...`
    bool block_level(uint32_t i) const { return i > 0 && (F.is(i - 1, ";") || F.is(i - 1, "{") || F.is(i - 1, "}")); }
    bool sets_at(uint32_t i) const { return F.is(i + 1, "=") && block_level(i); }
    bool starts_for(uint32_t i) const { return F.is(i + 1, "=") && i > 1 && F.is(i - 1, "(") && F.is(i - 2, "for"); }
    // Is the value the scalar has after the time loop never looked at?
    bool dead(int sym) const {
        const Sym& s = S[sym];
        if (s.k != Sym::OUT) return true;
        if (s.global) return false;
        const uint32_t end = F.match_brace(fn); uint32_t from = t1;
        for (uint32_t i = fn; i < end; i++) {
            if (F.is(i, "goto") || F.is(i, "setjmp")) return false;
            if (i < t0 && (F.is(i, "for") || F.is(i, "while") || F.is(i, "do")) && F.statement_end(i) > t1) from = std::min(from, i);
        }
        for (uint32_t i = fn; i < end; i++) if (F.T[i].kind == T_ID && F.tx(i) == s.n) {
            if (F.is(i - 1, "&") && F.T[i - 2].kind == T_PUNCT && !F.is(i - 2, ")") && !F.is(i - 2, "]")) return false;
            if (i < from || (i >= t0 && i < t1)) continue;
            if (from < t0) return false;
            // behind the loop: fine if it is set anew before, in a statement every path to this place goes through
            if (sets_at(i) || starts_for(i)) continue;
            bool anew = false; int low = F.D[i];
            for (uint32_t p = i; p-- > t1 && !anew;) {
                low = std::min(low, F.D[p]);
                if (F.T[p].kind != T_ID || F.tx(p) != s.n || F.D[p] > low) continue;
                anew = sets_at(p) || (starts_for(p) && (i < F.statement_end(p - 2) || block_level(p - 2)));
            }
            if (!anew) return false;
        }
        return true;
    }

    // ---- the values a counter really takes ----
    // For the loops around an access, from the inside out: the lower and upper bounds of every counter, narrowed so
    // that the loops inside it run at least once. need: what has to be >= 0 for there to be any iteration.
    struct Lims { std::vector<Poly> lo, hi; };
    static str cn(int l) { return "#" + std::to_string(l); }
    bool limits(const std::vector<int>& loops, std::map<str, Lims>& m, std::vector<Poly>& need, const std::vector<Poly>* guards = nullptr) const {
        for (int l : loops) { if (!L[l].aff) return false; m[cn(l)] = {{L[l].lo()}, {L[l].hi()}}; }
        m["#t"] = {{tfirst}, {tlast}};
        if (guards) for (auto& d : *guards) {                                 // conditions around the place: bounds like those of the loops
            str o; for (size_t i = loops.size(); i-- > 0 && o.empty();) if (d.coef(cn(loops[i]))) o = cn(loops[i]);
            if (o.empty() && d.coef("#t")) o = "#t";
            if (o.empty()) { if (!(d.constant() && d.value() >= 0)) need.push_back(d); continue; }
            const long k = d.coef(o); Poly rest = d; rest.add({o}, -k); if (labs(k) != 1) return false;
            if (k > 0) m[o].lo.push_back(Poly().plus(rest, -1)); else m[o].hi.push_back(rest);
        }
        auto settle = [&](const str& c) {
            const Lims x = m[c];
            for (auto& a : x.lo) for (auto& b : x.hi) {
                const Poly d = b.plus(a, -1);                                     // has to be >= 0
                str o; for (size_t i = loops.size(); i-- > 0 && o.empty();) if (d.coef(cn(loops[i]))) o = cn(loops[i]);
                if (o.empty() && d.coef("#t")) o = "#t";
                if (o.empty()) { if (!(d.constant() && d.value() >= 0)) need.push_back(d); continue; }
                const long k = d.coef(o); Poly rest = d; rest.add({o}, -k);          // k*o + rest >= 0: a bound for the innermost counter in it
                if (o == c || labs(k) != 1 || m[o].lo.size() + m[o].hi.size() > 12) return false;
                if (k > 0) m[o].lo.push_back(Poly().plus(rest, -1)); else m[o].hi.push_back(rest);
            }
            return true;
        };
        for (size_t i = loops.size(); i-- > 0;) if (!settle(cn(loops[i]))) return false;
        return settle("#t");
    }
    // Every bound for p's smallest or largest value over the loops: the true one is the largest or smallest of them.
    // keep_t: with the step as a parameter.
    void extremes(const Poly& p, const std::vector<int>& loops, const std::map<str, Lims>& m, bool top_, bool keep_t, std::vector<Poly>& out) const {
        str c; for (size_t i = loops.size(); i-- > 0 && c.empty();) if (p.coef(cn(loops[i]))) c = cn(loops[i]);
        if (c.empty() && !keep_t && p.coef("#t")) c = "#t";
        if (c.empty()) { if (out.size() < 32) out.push_back(p); return; }
        const long k = p.coef(c); Poly rest = p; rest.add({c}, -k);
        for (auto& b : (k > 0) == top_ ? m.at(c).hi : m.at(c).lo) extremes(rest.plus(b, k), loops, m, top_, keep_t, out);
    }
    // Is p (over its loops) always below or always above q (over its own), at any one step?
    bool off(const Poly& p, const std::vector<int>& pl, const Poly& q, const std::vector<int>& ql) const {
        std::map<str, Lims> mp, mq; std::vector<Poly> n1, n2;
        if (!limits(pl, mp, n1) || !limits(ql, mq, n2)) return false;
        for (bool top_ : {false, true}) {
            std::vector<Poly> a, b; extremes(p, pl, mp, top_, true, a); extremes(q, ql, mq, !top_, true, b);
            for (auto& x : a) for (auto& y : b) { const Poly d = top_ ? y.plus(x, -1) : x.plus(y, -1); if (d.constant() && d.value() > 0) return true; }
        }
        return false;
    }

    // ---- the parallel loops ----
    struct Shape { std::vector<Poly> stride, limit; };
    std::map<int, Shape> shape;
    bool pcounter(const str& x) const { return is_counter(x); }
    bool shapes() {
        std::set<int> arrs; for (auto& a : A) arrs.insert(a.arr);
        for (int n : arrs) {
            const Var& v = S[n].v; Shape sh;
            std::vector<Access*> use; for (auto& a : A) if (a.arr == n && a.valid) use.push_back(&a);
            for (auto* a : use) a->subs = a->orig;
            if (v.rank() == 1) {                                  // one flat subscript, whether a pointer or a declared array
                for (int guard = 0; guard < 3; guard++) {
                    str Sx; long C = 0; std::map<str, int> votes;
                    for (auto* a : use) for (auto& t : a->subs[0].t) {
                        if (t.first.size() >= 2) { bool c = false; for (auto& f : t.first) c |= is_counter(f); if (c) for (auto& f : std::set<str>(t.first.begin(), t.first.end())) if (!is_counter(f)) votes[f]++; }
                        if (t.first.size() == 1 && is_counter(t.first[0]) && labs(t.second) >= 8 && (!C || labs(t.second) < C)) C = labs(t.second);
                    }
                    for (auto& x : votes) if (Sx.empty() || x.second > votes[Sx]) Sx = x.first;
                    if (Sx.empty() && !C) break;
                    for (auto* a : use) {
                        Poly hi, lo;
                        for (auto& t : a->subs[0].t) {
                            auto m = t.first; auto f = Sx.empty() ? m.end() : std::find(m.begin(), m.end(), Sx);
                            if (f != m.end()) { m.erase(f); hi.add(m, t.second); }
                            else if (Sx.empty() && m.size() == 1 && is_counter(m[0]) && t.second % C == 0) hi.add(m, t.second / C);
                            else if (Sx.empty() && m.empty()) { long q = (t.second >= 0 ? t.second + C / 2 : t.second - C / 2) / C; hi.add(m, q); lo.add(m, t.second - q * C); }
                            else lo.add(m, t.second);
                        }
                        a->subs[0] = hi; a->subs.insert(a->subs.begin() + 1, lo);
                    }
                    sh.limit.insert(sh.limit.begin(), Sx.empty() ? Poly::num(C) : Poly::name(Sx));
                }
                sh.limit.insert(sh.limit.begin(), Poly::num(0));
            } else {
                sh.limit.push_back(Poly::num(v.ptr ? 0 : v.dims[0]));
                for (size_t i = v.ptr ? 0 : 1; i < v.dims.size(); i++) sh.limit.push_back(Poly::num(v.dims[i]));
            }
            Poly d = Poly::num(1); sh.stride.assign(sh.limit.size(), Poly());
            for (size_t i = sh.limit.size(); i-- > 0;) { sh.stride[i] = d; d = d.times(sh.limit[i]); }
            shape[n] = sh;
        }
        for (auto& a : A) if (a.valid) for (auto& p : a.subs) for (auto& t : p.t) {
            int k = 0; for (auto& x : t.first) k += is_counter(x);
            if (k > 1 || (k && t.first.size() > 1)) { a.valid = false; break; }
        }
        return true;
    }
    // inside: only the accesses in loop l itself count (for the estimates: can the processor vectorise it?)
    bool parallel(int n, int l, bool inside = false) {
        const str x = "#" + std::to_string(l); const str xn = S[L[l].sym].n;
        for (size_t i = 0; i < A.size(); i++) for (size_t j = i; j < A.size(); j++) {
            const Access &a = A[i], &b = A[j];
            if (a.nest != n || b.nest != n || a.arr != b.arr || !(a.write || b.write) || (inside && !(has(a.loops, l) && has(b.loops, l)))) continue;
            const str arr = S[a.arr].n;
            if (!a.valid || !b.valid) return fail("a subscript of `" + arr + "`, which the nest also stores to, that is not a sum of counters");
            bool apart = false;
            for (size_t d = 0; d < a.subs.size() && !apart; d++) {
                const Poly &p = a.subs[d], &q = b.subs[d];
                auto free_of = [&](const Poly& y, bool but) { for (auto& t : y.t) for (auto& v : t.first) if (is_counter(v) && v != "#t" && !(but && v == x)) return false; return true; };
                if (p == q && p.coef(x) != 0 && free_of(p, true)) apart = true;
                const Poly diff = p.plus(q, -1);
                if (free_of(p, false) && free_of(q, false) && diff.constant() && diff.value() != 0) apart = true;
            }
            for (size_t d = 0; d < a.subs.size() && !apart; d++) apart = off(a.subs[d], a.loops, b.subs[d], b.loops);
            // A[i][j] and A[j][i] with j never below i (or never above): they meet only in one iteration
            if (!apart && a.subs.size() == 2 && a.subs[0] == b.subs[1] && a.subs[1] == b.subs[0]) for (int u : a.loops) for (int v : a.loops)
                if (a.subs[0] == Poly::name(cn(u)) && a.subs[1] == Poly::name(cn(v)) && u != v && L[v].aff) {
                    const Poly lo = L[v].lo().plus(Poly::name(cn(u)), -1), hi = L[v].hi().plus(Poly::name(cn(u)), -1);
                    if ((lo.constant() && lo.value() >= 0) || (hi.constant() && hi.value() <= 0)) apart = true;
                    const Poly lo2 = L[u].lo().plus(Poly::name(cn(v)), -1), hi2 = L[u].hi().plus(Poly::name(cn(v)), -1);
                    if ((lo2.constant() && lo2.value() >= 0) || (hi2.constant() && hi2.value() <= 0)) apart = true;
                }
            // A row or column that the step reads everywhere and also stores to (path[i][k] in Floyd-Warshall): if those stores
            // change nothing, every read sees the same value in any order. The kernel checks that they do not.
            if (!apart && a.write != b.write) {
                const Access &st = a.write ? a : b, &rd = a.write ? b : a;
                for (size_t d = 0; d < st.subs.size() && !apart; d++) {
                    bool fixed_ = rd.subs[d].has("#t"), moving = false;
                    for (auto& t : rd.subs[d].t) for (auto& v : t.first) if (is_counter(v) && v != "#t") fixed_ = false;
                    for (auto& t : st.subs[d].t) for (auto& v : t.first) if (is_counter(v) && v != "#t") moving = true;
                    if (fixed_ && moving) { N[n].checks.push_back({st.ex, d, rd.subs[d]}); apart = true; }
                }
            }
            if (!apart) return fail("iterations of the loop over `" + xn + "` that depend on each other through `" + arr + "`");
        }
        return true;
    }
    // The only loop directly inside loop l, apart from declarations without a value; -1: something else is there too
    int single_inner(int l) const {
        int r = -1; bool other = false;
        std::function<void(int)> go = [&](int s) { if (B[s].k == St::BLOCK) for (int k : B[s].s) go(k); else if (B[s].k == St::DECL && B[s].e < 0) {} else if (B[s].k == St::FOR && r < 0) r = B[s].loop; else other = true; };
        go(L[l].body);
        return other ? -1 : r;
    }
    bool gpu_nest(int n) {
        Nest& x = N[n]; x.red.clear(); x.priv.clear(); x.band.clear(); x.checks.clear(); x.slice.clear(); x.wave.clear(); x.by.clear();
        const size_t a0 = A.size();
        // reductions first: they are exempt from "set before used"
        for (size_t s = 0; s < S.size(); s++) if (S[s].k != Sym::LOC && S[s].in.count(n) && !S[s].counter) {
            char op = 0; bool pure = true;
            find_red(x.st, (int)s, op, pure);
            if (!op || !pure) continue;
            int want = 0; std::function<void(int)> cnt = [&](int st) { bool g; char o; if (B[st].k == St::SET && B[st].sym == (int)s && sum_term(st, (int)s, g) >= 0) want++; else if (B[st].k == St::IF && extreme_term(st, (int)s, o) >= 0) want++; else for (int k : B[st].s) cnt(k); };
            cnt(x.st);
            if (count_reads(x.st, (int)s) == want) x.red.push_back({(int)s, op});
        }
        if (x.red.size() > 4) return fail("too many sums");
        // which loops could be the parallel ones (for `break`)
        bandset.clear(); for (int l = B[x.st].loop; l >= 0 && bandset.size() < 3; l = single_inner(l)) bandset.push_back(l);
        Walk w{n, false, {}, false, 0}; open_.clear(); jumped = false; forget(); vnest = n;
        // a value is needed from the start of the innermost parallel loop only; anything set further out would be shared
        if (!walk(x.st, w)) { A.resize(a0); return false; }
        for (int s : x.priv) if (!S[s].counter && !dead(s)) { A.resize(a0); return fail("`" + S[s].n + "`, which is set in the nest and used after the loop"); }
        for (int s : x.priv) if (S[s].counter && S[s].k == Sym::OUT) { bool r = true; for (auto& l : L) if (l.nest == n && l.sym == s) r &= l.rect; if (!r && !dead(s)) { A.resize(a0); return fail("the counter `" + S[s].n + "`, whose last value is needed"); } }
        return true;
    }
    // Loops inside st that hold all its stores and run over the same values: together they are one more parallel
    // loop, each thread doing its own value in all of them (for (k) { t = ...; for (j) ... } per i: threads per (i, j)).
    bool find_slice(int st, std::vector<int>& J, bool& ok) const {                 // does st hold a store?
        const St& s = B[st];
        if (s.k == St::SET && s.sym < 0) { ok = false; return true; }                // one outside every such loop
        if (s.k == St::FOR) {
            bool inner = false; std::function<void(int)> go = [&](int x) { if (B[x].k == St::FOR) { bool w = false; std::function<void(int)> g2 = [&](int y) { w |= B[y].k == St::SET && B[y].sym < 0; for (int z : B[y].s) g2(z); }; g2(x); inner |= w; } for (int y : B[x].s) go(y); };
            go(L[s.loop].body);
            bool w = false; std::function<void(int)> g3 = [&](int y) { w |= B[y].k == St::SET && B[y].sym < 0; for (int z : B[y].s) g3(z); }; g3(L[s.loop].body);
            if (w && !inner) { J.push_back(s.loop); return true; }
            return find_slice(L[s.loop].body, J, ok);
        }
        bool any = false; for (int k : s.s) any |= find_slice(k, J, ok);
        return any;
    }
    bool slice(int n, int root) {
        Nest& x = N[n]; std::vector<int> J; bool ok = true;
        if (!x.red.empty()) return false;
        find_slice(root, J, ok);
        if (!ok || J.empty()) return false;
        std::set<int> seqs; for (int j : J) for (int l = L[j].up; l >= 0 && !has(x.band, l); l = L[l].up) seqs.insert(l);
        if (seqs.empty() && J.size() == 1) return false;                               // (an ordinary inner loop)
        for (int j : J) {
            if (!L[j].sure || !(L[j].first == L[J[0]].first) || !(L[j].last == L[J[0]].last) || L[j].step != L[J[0]].step || S[L[j].sym].ty != S[L[J[0]].sym].ty) return false;
            for (int q : seqs) if (L[j].first.has(cn(q)) || L[j].last.has(cn(q))) return false;
            // what such a loop leaves in a scalar would be its last value
            std::set<int> v; setters(L[j].body, v);
            for (int y : v) if (S[y].k != Sym::LOC && count_reads(root, y) != count_reads(L[j].body, y)) return false;
        }
        const auto keepA = A; const str keep = why;
        auto name_ = [&](Poly& p) { Poly r; for (auto t : p.t) { auto m = t.first; for (auto& v : m) for (int j : J) if (v == cn(j)) v = cn(J[0]); r.add(m, t.second); } r.ok = p.ok; p = r; };
        for (auto& a : A) if (a.nest == n) { for (auto& p : a.subs) name_(p); for (auto& p : a.orig) name_(p); for (int& l : a.loops) if (has(J, l)) l = J[0]; }
        if (!parallel(n, J[0])) { A = keepA; why = keep; return false; }
        x.slice = J; x.band.push_back(J[0]); x.root = root;
        return true;
    }
    // ---- wavefronts ----
    // Gauss-Seidel sweeps, dynamic programming: every element depends on neighbours that were stored a moment ago, so no loop is
    // parallel. But with the right factors the points with the same sum w = f1*t + f2*i + j do not touch each other, and
    // the sums can be run one after the other. Right means: whatever two points do with the same element, the one that
    // comes first in the program has the smaller w.
    //
    // Every store has to be to the element that belongs to its point (counter plus constant in each dimension), so
    // that it is known which point stores an element: one in every sweep of a loop t around, which is in no subscript. An
    // access to an element d away (in the order of the loops; d a range where it depends on further loops) then asks:
    //     d before the point:  stored already in this sweep: f*d <= -1; stored again in the next one: f*d + ft >= 1
    //     d behind the point:  stored in the last sweep:     f*d - ft <= -1; not yet in this one:      f*d >= 1
    Poly norm(int l) const { return L[l].step > 0 ? Poly::name(cn(l)) : Poly().plus(Poly::name(cn(l)), -1); }
    bool wavefront(int n) {
        Nest& x = N[n]; std::vector<int> c;
        for (int l = B[x.st].loop; l >= 0 && c.size() < 3; l = single_inner(l)) { if (!L[l].aff || labs(L[l].step) != 1) break; c.push_back(l); }
        if (!x.red.empty() || c.empty()) return false;
        // the loops whose counters place the stores
        std::set<int> at; bool some = false;
        for (auto& a : A) if (a.nest == n && a.write) {
            std::set<int> mine; some = true;
            if (!a.valid) return fail("stores to `" + S[a.arr].n + "` at places that are not sums of counters");
            for (auto& p : a.subs) { int k = 0; for (auto& t : p.t) if (!t.first.empty()) { int l = -1; for (int q : c) if (t.first.size() == 1 && t.first[0] == cn(q)) l = q; if (l < 0 || t.second != 1 || ++k > 1 || !mine.insert(l).second) return false; } if (!k) return false; }
            if (!at.empty() && at != mine) return false;
            at = mine;
        }
        if (!some) return false;
        while (!c.empty() && !at.count(c.back())) c.pop_back();
        const bool sweep = c.size() == at.size() + 1 && !at.count(c[0]);
        if (c.size() < 2 || (!sweep && c.size() != at.size())) return false;
        struct D { std::vector<long> lo, hi; bool lo_ok[3], hi_ok[3]; bool first; };            // distances, outermost loop first
        std::vector<D> ds;
        for (auto& w : A) if (w.nest == n && w.write) for (auto& q : A) if (q.nest == n && q.arr == w.arr) {
            if (!q.valid || q.subs.size() != w.subs.size()) return fail("a subscript of `" + S[w.arr].n + "`, which the nest also stores to, that is not a sum of counters");
            std::map<str, Lims> m; std::vector<Poly> need; if (!limits(q.loops, m, need)) return false;
            D d; d.first = false; const size_t k0 = sweep ? 1 : 0; bool zero = true;
            for (size_t k = k0; k < c.size(); k++) {
                Poly p; for (size_t i = 0; i < w.subs.size(); i++) if (w.subs[i].has(cn(c[k]))) p = q.subs[i].plus(w.subs[i], -1);
                if (L[c[k]].step < 0) p = Poly().plus(p, -1);
                std::vector<Poly> lo, hi; extremes(p, q.loops, m, false, false, lo); extremes(p, q.loops, m, true, false, hi);
                long a = 0, b = 0; bool ka = false, kb = false;
                for (auto& v : lo) if (v.constant()) { a = ka ? std::max(a, v.value()) : v.value(); ka = true; }
                for (auto& v : hi) if (v.constant()) { b = kb ? std::min(b, v.value()) : v.value(); kb = true; }
                if (labs(a) > 1000 || labs(b) > 1000) return false;
                d.lo_ok[k - k0] = ka; d.hi_ok[k - k0] = kb; d.lo.push_back(a); d.hi.push_back(b); zero &= ka && kb && !a && !b;
            }
            if (zero) continue;                            // its own element: the same thread, and sweeps come in order
            int side = 0;                                  // before or behind, in the order of the loops
            for (int s_ : {-1, 1}) for (size_t k = 0; k < d.lo.size(); k++) {
                const bool never = s_ < 0 ? d.hi_ok[k] && d.hi[k] <= 0 : d.lo_ok[k] && d.lo[k] >= 0, surely = s_ < 0 ? d.hi_ok[k] && d.hi[k] <= -1 : d.lo_ok[k] && d.lo[k] >= 1;
                if (surely) { side = s_; break; }
                if (!never) break;
            }
            if (!side) return false;
            d.first = side < 0; ds.push_back(d);
        }
        // the smallest factors that do; the innermost counter has 1, so that it follows from the others
        std::vector<long> best; long cost = 1000;
        for (long ft = sweep ? 1 : 0; ft <= (sweep ? 12 : 0); ft++) for (long f1 = 0; f1 <= 6; f1++) {
            std::vector<long> f; if (c.size() - sweep >= 2) f.push_back(f1); else if (f1) break;
            f.push_back(1);
            if (f.size() != at.size()) { if (at.size() != 3) return false; f.insert(f.begin(), f1); }          // (three dimensions: one factor for both outer ones)
            long sum = ft; for (long v : f) sum += v;
            if (sum >= cost) continue;
            bool ok = true;
            for (auto& d : ds) {
                long lo = 0, hi = 0; bool lk = true, hk = true;
                for (size_t k = 0; k < f.size(); k++) if (f[k]) { lk &= d.lo_ok[k]; hk &= d.hi_ok[k]; lo += f[k] * d.lo[k]; hi += f[k] * d.hi[k]; }
                ok &= d.first ? hk && hi <= -1 && (!sweep || (lk && lo + ft >= 1)) : lk && lo >= 1 && (!sweep || (hk && hi - ft <= -1));
            }
            if (!ok) continue;
            cost = sum; best = f; if (sweep) best.insert(best.begin(), ft);
        }
        if (best.empty()) return false;
        x.wave = c; x.by = best; x.band.assign(c.begin(), c.end() - 1); x.root = L[c.back()].body; x.checks.clear();
        return true;
    }
    // The part of the wave's number that the loops from the d'th on add.
    Poly wave_sum(const Nest& x, size_t d) const { Poly p; for (; d < x.wave.size(); d++) p = p.plus(norm(x.wave[d]), x.by[d]); return p; }
    bool spread(const Nest& x, int l) const { return has(x.band, l) || has(x.slice, l) || (!x.wave.empty() && x.wave.back() == l); }       // not run by one thread
    bool band(int n) {
        Nest& x = N[n]; int stop = B[x.st].k == St::FOR ? B[x.st].loop : -1; x.root = x.st;
        const str was = why; const bool wave_ = waves && wavefront(n); if (!wave_) why = was;
        for (int l = stop; !wave_ && l >= 0 && x.band.size() < 3; l = single_inner(l)) {
            stop = l;
            if (!L[l].sure) { if (x.band.empty() && (dense || !slice(n, x.st))) return fail("bounds of the outer loop that are not known"); break; }
            const str keep = why; const auto ck = x.checks;
            if (!parallel(n, l)) { x.checks = ck; const str because = why; why = keep; if (x.band.empty() && (dense || !slice(n, x.st))) { why = because; return false; } break; }
            x.band.push_back(l); x.root = L[l].body;
        }
        if (!wave_ && x.slice.empty() && !x.band.empty() && x.band.size() < 3) slice(n, x.root);
        // scalars set between the parallel loops, or outside the innermost of them, would need a value per thread there: they get it,
        // because the statements are inside the innermost parallel loop's thread; loops of the band hold nothing else
        for (auto& a : A) if (a.nest == n && a.write) {
            if (!a.valid) return fail("stores to `" + S[a.arr].n + "` at places that are not sums of counters");
            for (int l : a.loops) { if (!L[l].aff) return fail("stores to `" + S[a.arr].n + "` in a loop whose bounds are not known"); if (!L[l].rect) a.exact = false; }
            std::vector<str> seen;
            for (auto& p : a.subs) { int k = 0; for (auto& t : p.t) for (auto& v : t.first) if (is_counter(v)) {
                if (++k > 1 || labs(t.second) != 1 || std::count(seen.begin(), seen.end(), v)) a.exact = false;      // not every place is stored to: only changes go back
                seen.push_back(v);
            } }
        }
        return true;
    }

    bool analyze() {
        // integers set once per step from what does not change in the loop stand for their expression from the start
        open_.clear();
        for (int s : top) if (B[s].k == St::DECL && B[s].e >= 0) { value(B[s].sym, B[s].e); if (S[B[s].sym].has_val && !invariant(S[B[s].sym].val)) S[B[s].sym].has_val = false; }
        for (int s : top) {
            if (B[s].k == St::SWAP) { I.push_back({Item::SWAP}); continue; }
            if (B[s].k == St::FOR) {
                const int n = L[B[s].loop].nest; const str keep = why;
                if (dense) { if (!gpu_nest(n)) return false; Item i{Item::NEST}; i.nest = n; i.red = !N[n].red.empty(); I.push_back(i); continue; }
                if (gpu_nest(n)) { Item i{Item::NEST}; i.nest = n; i.red = !N[n].red.empty(); I.push_back(i); continue; }
                bool writes = false; std::function<void(int)> chk = [&](int k) { writes |= B[k].k == St::SET && B[k].sym < 0; for (int j : B[k].s) chk(j); }; chk(s);
                if (writes) return false;
                N[n].host = true;
                why = keep;                                                // it only reads: it runs on the host, in order
            }
            if (single.count(s)) { const int n = single[s]; if (!gpu_nest(n)) return false; Item i{Item::NEST}; i.nest = n; I.push_back(i); continue; }
            if (I.empty() || I.back().k != Item::HOST) I.push_back({Item::HOST});
            I.back().st.push_back(s);
        }
        int gpu = 0;
        for (auto& i : I) {
            if (i.k == Item::NEST) gpu += B[N[i.nest].st].k == St::FOR;
            if (i.k != Item::HOST) continue;
            Walk w{-1, true, {}, false, 0}; vnest = -1;
            for (int s : i.st) {
                forget(); vnest = B[s].k == St::FOR ? L[B[s].loop].nest : -1;
                std::function<void(int)> mark = [&](int k) { if (B[k].k == St::FOR) N[L[B[k].loop].nest].host = true; for (int j : B[k].s) mark(j); }; mark(s);
                const size_t a0 = A.size(); open_.clear(); jumped = false; bandset.clear(); w.w = 0;
                if (!walk(s, w)) return false;
                for (size_t a = a0; a < A.size(); a++) {
                    if (A[a].write) return fail("stores to `" + S[A[a].arr].n + "` that have to run in order");
                    if (!A[a].sure()) return fail("a part that has to run in order and reads `" + S[A[a].arr].n + "` under a condition");
                    i.arr.insert(A[a].arr);
                }
                hostw.push_back({s, w.w});
            }
        }
        if (!gpu) return fail(why.empty() ? "no nest that can run in parallel" : why);
        if (cond >= 0) { Walk w{-1, true, {}, false, 0}; if (loads(cond)) return fail("a time loop's condition that looks at an array"); if (!visit(cond, w)) return false; if (E[cond].ty == BAD) return false; known_steps(); }
        if (!shapes()) return false;
        // a conditional access to what the same place reads anyway is as certain as that one
        for (auto& a : A) if (a.valid && a.cond) for (auto& b : A) if (b.sure() && b.nest == a.nest && b.arr == a.arr && b.orig == a.orig && b.loops == a.loops && !a.write) { a.cond = false; break; }
        for (auto& a : A) if (a.sure()) { std::map<str, Lims> m; std::vector<Poly> need; if (!limits(a.loops, m, need)) a.cond = true; }
        for (auto& a : A) if (a.guarded) { std::map<str, Lims> m; std::vector<Poly> need; a.guarded = a.valid && limits(a.loops, m, need, &a.guards); }
        for (auto& i : I) if (i.k == Item::NEST && !band(i.nest)) return false;
        // scalars that a nest sets for itself must not be what another part reads (checked in visit), nor live in two worlds
        for (auto& i : I) if (i.k == Item::NEST) for (int s : N[i.nest].priv) if (S[s].in.count(-1) && !dead(s)) return fail("`" + S[s].n + "`, set both in a nest and outside");
        bool swapped = false; for (auto& i : I) { if (swapped && (i.k == Item::NEST || !i.arr.empty())) return fail("a loop after the pointer swap"); swapped |= i.k == Item::SWAP; }
        bool any = false;
        for (auto& a : A) {
            any |= a.write;
        }
        // An array with as many counters in its subscripts as there are loops around the deepest statement is walked
        // once: copying it costs what computing with it does, so that cannot pay.
        size_t deepest = 0; for (size_t l = 0; l < L.size(); l++) if (L[l].body >= 0 && L[l].w > 0 && !N[L[l].nest].host) deepest = std::max(deepest, chain((int)l).size() + !dense);
        for (auto& a : A) if (a.valid && a.nest >= 0) {
            std::set<str> c; for (auto& p : a.subs) for (auto& t : p.t) for (auto& v : t.first) if (is_counter(v)) c.insert(v);
            if (c.size() >= deepest) return fail("a single pass over `" + S[a.arr].n + "`");
        }
        if (!any) return fail("nothing is stored");
        for (auto& a : A) if (S[a.arr].v.isconst && a.write) return fail("a store to a constant");
        // memory that is safe to copy is memory that is surely accessed
        std::set<int> arrs; for (auto& a : A) arrs.insert(a.arr);
        for (int x : arrs) { bool ok = false; for (auto& a : A) ok |= a.arr == x && (a.sure() || a.guarded); if (!ok) return fail("`" + S[x].n + "`, of which no element is accessed for certain"); }
        if (arrs.size() > 12) return fail("too many arrays");
        arrays.assign(arrs.begin(), arrs.end());
        if (sw_a >= 0 && (!arrs.count(sw_a) || !arrs.count(sw_b))) return fail("a swap of pointers that no nest uses");
        // everything known at compile time, and too little of it
        double sum = 0; bool fixed = steps.constant() && counted;
        for (size_t l = 0; l < L.size(); l++) if (L[l].body >= 0) { double k = L[l].w; for (int c : chain((int)l)) { if (!L[c].rect || !L[c].count().constant()) { fixed = false; break; } k *= (double)L[c].count().value(); } sum += k; }
        if (tsym >= 0) for (auto& a : A) if (a.valid) for (auto& p : a.subs) for (auto& t : p.t) if (t.first.size() > 1) for (auto& v : t.first) if (v == "#t") return fail("a subscript with a multiple of the step");
        if (fixed && sum * (double)steps.value() < 2e7) return fail("too little work");
        return true;
    }
    std::vector<int> arrays; std::vector<std::pair<int, double>> hostw;
    std::vector<int> chain(int l) const { std::vector<int> c; for (; l >= 0; l = L[l].up) c.push_back(l); return c; }
    // do { ...; i++; } while (i < n): the number of steps is known beforehand
    bool have_steps = false; str steps_text;
    void known_steps() {
        const Ex& c = E[cond];
        if (c.k != Ex::BIN || (c.op != "<" && c.op != "<=") || E[c.a[0]].k != Ex::NAME) return;
        const int v = E[c.a[0]].sym; open_.clear(); const Poly p = poly(c.a[1]);
        if (S[v].sets != 1 || is_fp(S[v].ty) || S[v].k != Sym::OUT || !invariant(p)) return;
        for (int s : top) if (B[s].k == St::SET && B[s].sym == v) {
            const Ex& x = E[strip(B[s].e)];
            if (x.k == Ex::BIN && x.op == "+" && E[strip(x.a[0])].sym == v && E[strip(x.a[1])].k == Ex::NUM && E[strip(x.a[1])].op == "1") {
                have_steps = true; steps_text = "__gpucc_max(" + str(before ? "0L" : "1L") + ", " + ptext(p) + " - (long)(" + S[v].n + ")" + (c.op == "<=" ? " + 1L" : "") + ")";
            }
        }
    }

    // ---- factorisations written row by row ----
    // LU and Cholesky factorisation compute every element as A[i][j] minus products for k = 0, 1, 2, ..., then divided
    // by a pivot or square-rooted. Written row by row, the rows depend on themselves and hardly anything can run in
    // parallel; written step by step over k, whole submatrices can. The operations on each element, their order and
    // their operands (finished elements in both forms) are the same, and so is every bit of the result.
    str flat_text(int st) const {                                                // the statement without optional braces and blanks
        const St& s = B[st];
        auto x = [&](int e) { return const_cast<Region*>(this)->px(e); };
        switch (s.k) {
            case St::BLOCK: { str o; for (int k : s.s) o += flat_text(k); return o; }
            case St::DECL: return s.e < 0 ? str() : S[s.sym].n + "=" + x(s.e) + ";";
            case St::SET: return x(s.l) + "=" + x(s.e) + ";";
            case St::FOR: { const Loop& l = L[s.loop]; return "for(" + S[l.sym].n + "=" + x(l.e0) + ";" + l.rel + x(l.e1) + ";" + std::to_string(l.step) + "){" + flat_text(l.body) + "}"; }
            default: return "?";
        }
    }
    str by_steps() const {
        if (!counted || dense || L.size() < 2 || tsym < 0) return "";
        str I_ = S[tsym].n, n, body; for (int s : top) body += flat_text(s);
        if (!(tfirst.constant() && tfirst.value() == 0)) return "";
        const Poly np = tlast.plus(Poly::num(1)); if (np.t.size() != 1 || np.t.begin()->second != 1 || np.t.begin()->first.size() != 1) return "";
        n = np.t.begin()->first[0];
        // the element A[i][j] as this loop writes it
        int arr = -1; const Ex* el = nullptr; for (auto& s : B) if (s.k == St::SET && s.sym < 0 && !el) { el = &E[s.l]; arr = el->sym; }
        if (!el || !is_fp(S[arr].ty) || S[arr].v.rank() > 2) return "";
        str stride;
        if (el->a.size() == 1) { const Ex& p = E[el->a[0]]; if (p.k != Ex::BIN || p.op != "+" || E[p.a[0]].k != Ex::BIN || E[p.a[0]].op != "*") return ""; stride = const_cast<Region*>(this)->px(E[p.a[0]].a[1]); }
        const str a = S[arr].n;
        auto A_ = [&](const str& r, const str& c) { return stride.empty() ? a + "[" + r + "][" + c + "]" : a + "[((" + r + " * " + stride + ") + " + c + ")]"; };
        const char* t = cname(S[arr].ty); (void)t;
        std::set<str> cs, ws; for (auto& l : L) cs.insert(S[l.sym].n);
        for (auto& s : S) if (!s.v.array() && !s.counter && s.sets && s.ty == S[arr].ty) ws.insert(s.n);
        str root = S[arr].ty == F32 ? "sqrtf" : "sqrt";
        for (auto& s : S) if (s.sets && !s.v.array() && s.k == Sym::OUT && !dead((int)(&s - &S[0]))) return "";
        const str cty = cname(S[tsym].ty), k = "gkr_k", i = "gkr_i", j = "gkr_j";
        auto lp = [&](const str& v, const str& from, const str& rel) { return "for (" + cty + " " + v + " = " + from + "; " + v + " " + rel + "; " + v + "++) "; };
        for (auto& J : cs) for (auto& Kc : cs) if (J != Kc && J != I_ && Kc != I_) {
            auto F_ = [](const str& v, const str& from, const str& to, const str& b) { return "for(" + v + "=" + from + ";" + to + ";1){" + b + "}"; };
            const str &I = I_, &K = Kc;
            auto minus = [&](const str& acc, const str& x, const str& y) { return acc + "=(" + acc + " - (" + x + " * " + y + "));"; };
            std::vector<str> lu, ch;
            lu.push_back(F_(J, "0", "<" + I, F_(K, "0", "<" + J, minus(A_(I, J), A_(I, K), A_(K, J))) + A_(I, J) + "=(" + A_(I, J) + " / " + A_(J, J) + ");") + F_(J, I, "<" + n, F_(K, "0", "<" + I, minus(A_(I, J), A_(I, K), A_(K, J)))));
            ch.push_back(F_(J, "0", "<" + I, F_(K, "0", "<" + J, minus(A_(I, J), A_(I, K), A_(J, K))) + A_(I, J) + "=(" + A_(I, J) + " / " + A_(J, J) + ");") + F_(K, "0", "<" + I, minus(A_(I, I), A_(I, K), A_(I, K))) + A_(I, I) + "=" + root + "(" + A_(I, I) + ");");
            for (auto& w : ws) {
                const str low = F_(J, "0", "<" + I, w + "=" + A_(I, J) + ";" + F_(K, "0", "<" + J, minus(w, A_(I, K), A_(K, J))) + A_(I, J) + "=(" + w + " / " + A_(J, J) + ");"), up = F_(J, I, "<" + n, w + "=" + A_(I, J) + ";" + F_(K, "0", "<" + I, minus(w, A_(I, K), A_(K, J))) + A_(I, J) + "=" + w + ";");
                lu.push_back(low + up);
                lu.push_back(up + F_(J, "(" + I + " + 1)", "<" + n, w + "=" + A_(J, I) + ";" + F_(K, "0", "<" + I, minus(w, A_(J, K), A_(K, I))) + A_(J, I) + "=(" + w + " / " + A_(I, I) + ");"));     // Crout, as in Rodinia's lud
            }
            for (auto& f : lu) if (f == body)
                return lp(k, "0", "< " + n) + "{ " + lp(i, k + " + 1", "< " + n) + A_(i, k) + " = " + A_(i, k) + " / " + A_(k, k) + "; " + lp(i, k + " + 1", "< " + n) + lp(j, k + " + 1", "< " + n) + A_(i, j) + " = " + A_(i, j) + " - " + A_(i, k) + " * " + A_(k, j) + "; }";
            for (auto& f : ch) if (f == body)
                return lp(k, "0", "< " + n) + "{ " + A_(k, k) + " = " + root + "(" + A_(k, k) + "); " + lp(i, k + " + 1", "< " + n) + A_(i, k) + " = " + A_(i, k) + " / " + A_(k, k) + "; " + lp(i, k + " + 1", "< " + n) + lp(j, k + " + 1", "<= " + i) + A_(i, j) + " = " + A_(i, j) + " - " + A_(i, k) + " * " + A_(j, k) + "; }";
        }
        return "";
    }

    // ---- output ----
    static str num(long v) { return std::to_string(v) + "L"; }
    static str fnum(double v) { char b[40]; snprintf(b, sizeof b, "%.6g", v); str o = b; if (o.find_first_of(".e") == str::npos) o += ".0"; return o; }
    int aidx(int sym) const { return (int)(std::find(arrays.begin(), arrays.end(), sym) - arrays.begin()); }
    std::vector<int> slots_i, slots_f;                      // scalars that travel, integers and floating point
    int gen_nest = -1;                                      // the nest being printed; -1: a host part

    // ---- one check for a whole inner loop ----
    // An access that every iteration of a sequential innermost loop makes, at a place linear in the loop's counter, is inside
    // the copied memory when its first and its last place are, and lie as far apart as the stride says (so nothing wrapped
    // around in between). The kernel works both places out in front of the loop, from the subscripts as they are
    // printed in the loop and the variables that are in scope there: a mistake in a bound or a counter shows here as
    // it would at each access. If a place is outside, the loop does not run.
    std::set<int> ended;                                    // accesses that are covered by such a check
    // An element that an innermost loop stores to again and again (x[i][j] = x[i][j] - ... over k) stays in a register for the
    // length of the loop, if the loop's other accesses to the array are to that element as well or, in a wavefront, to elements
    // of other waves. Without the stores in between, several iterations can have their loads under way at once.
    std::set<int> piped;                                    // loops that are unrolled for that
    std::map<int, str> kept; int nkept = 0;
    void keep(int loop, str& before_, str& after_) {
        const Nest& x = N[gen_nest]; if (!x.checks.empty()) return;
        for (auto& w : A) {
            if (w.nest != gen_nest || !w.write || !w.sure() || w.loops.back() != loop || !ended.count(w.ex) || kept.count(w.ex)) continue;
            bool ok = true; for (auto& p : w.orig) ok &= !p.has(cn(loop));
            std::vector<int> same;
            for (auto& q : A) if (ok && q.nest == gen_nest && q.arr == w.arr && has(q.loops, loop)) { if (q.valid && q.orig == w.orig) same.push_back(q.ex); else ok = !x.wave.empty() && q.valid && !(q.subs == w.subs); }
            if (!ok) continue;
            const str at = px(w.ex), v = "__gko" + std::to_string(nkept++), t = cname(E[w.ex].ty);
            before_ += t + " " + v + " = 0; if (__gkr) " + v + " = " + at + ";\n"; after_ += "if (__gkr) " + at + " = " + v + ";\n";
            for (int e : same) kept[e] = v;
        }
    }
    bool quiet(int st) const { const St& s = B[st]; if (s.k == St::SET && s.sym < 0 && !kept.count(s.l)) return false; for (int k : s.s) if (!quiet(k)) return false; return true; }      // no store to memory
    bool counters_only(int e, const std::vector<int>& loops) const {       // no variable that the loop's body could set
        const Ex& x = E[e];
        if (x.k == Ex::IDX || x.k == Ex::CALL) return false;
        if (x.k == Ex::NAME) { for (int l : loops) if (L[l].sym == x.sym) return true; return x.sym == tsym || (S[x.sym].k == Sym::OUT && S[x.sym].sets == 0); }
        for (int a : x.a) if (!counters_only(a, loops)) return false;
        return true;
    }
    str ends(int loop) {
        const Loop& l = L[loop]; const str c = cn(loop), v = S[l.sym].n, ty = cname(S[l.sym].ty); str o;
        for (auto& m : L) if (m.up == loop && m.body >= 0) return "";
        if (S[l.sym].ty == U32 || S[l.sym].ty == U64) return "";
        for (auto& a : A) {
            if (a.nest != gen_nest || !a.sure() || a.wrap || a.loops.empty() || a.loops.back() != loop || ended.count(a.ex)) continue;
            const Ex& x = E[a.ex]; const Var& w = S[x.sym].v; bool ok = a.orig.size() == x.a.size(); Poly stride; long size = size_of(w.ty);
            for (int q : x.a) ok = ok && counters_only(q, a.loops);
            for (size_t d = a.orig.size(); ok && d-- > 0;) {
                Poly by;                                    // the factor of the counter in this subscript
                for (auto& t : a.orig[d].t) if (const long n = std::count(t.first.begin(), t.first.end(), c)) { ok = ok && n == 1; auto r = t.first; r.erase(std::find(r.begin(), r.end(), c)); by.add(r, t.second); }
                stride = stride.plus(by, size);
                if (d) size *= w.dims[d - (w.ptr ? 1 : 0)];
            }
            if (!ok || !stride.ok) continue;
            str at = S[x.sym].n; for (int q : x.a) at += "[" + px(q) + "]";
            o += "__gke &= __gk_ends([&](const " + ty + " " + v + ") { (void)" + v + "; return &" + at + "; }, (" + ty + ")__gk1, (" + ty + ")__gk2, (__gk2 - __gk1) * " + ptext(stride, true) + ", __gka, " + std::to_string(aidx(x.sym)) + ");\n";
            ended.insert(a.ex);
        }
        if (o.empty()) return "";
        const str a = "(long)(" + px(l.e0) + ")", b = "(long)(" + px(l.e1) + ")", st = std::to_string(labs(l.step)) + "L", eq = l.rel.size() > 1 ? " + 1" : "";
        return "bool __gke = true, __gkr = false; { const long __gk1 = " + a + ", __gkn = " + (l.step > 0 ? b + " - __gk1" : "__gk1 - " + b) + eq + ";\nif (__gkn > 0) { const long __gk2 = __gk1 " + (l.step > 0 ? "+" : "-") + " (__gkn - 1) / " + st + " * " + st + ";\n__gkr = true;\n" + o + "} }\nif (!__gke) __gkbad = true; else ";
    }

    str args(const Ex& x, const char* sep) { str o; for (size_t i = 0; i < x.a.size(); i++) o += (i ? sep : "") + px(x.a[i]); return o; }
    str px(int e) {                                         // an expression, for a kernel or for the host
        const Ex& x = E[e]; const bool k = gen_nest >= 0; const str bad_ = "__gkbad";
        switch (x.k) {
            case Ex::NUM: return x.op;
            case Ex::NAME: return S[x.sym].n;
            case Ex::IDX: {
                if (k && kept.count(e)) return kept[e];
                str o = S[x.sym].n; for (int a : x.a) o += "[" + px(a) + "]";
                if (!k || ended.count(e)) return o;
                const Access* a = nullptr; bool stored = false;
                for (auto& y : A) { if (y.nest == gen_nest && y.ex == e) a = &y; stored |= y.nest == gen_nest && y.arr == x.sym && y.write; }
                // Every access is checked, also those the proof says are inside: a mistake here must not become a page fault
                // on the device, which can take the whole machine's display down.
                str pos_;
                if (stored && a && a->valid && !a->sure()) {              // the proof counts on subscripts that stay inside their dimension
                    const Shape& sh = shape[x.sym];
                    for (size_t d = 1; d < a->subs.size(); d++) pos_ += "__gk_pos(" + ptext(a->subs[d], true) + ", " + ptext(sh.limit[d], true) + ", " + bad_ + "), ";
                    if (a->wrap) for (auto& p : a->orig) pos_ += "__gk_pos(" + ptext(p, true) + ", 4294967296L, " + bad_ + "), ";
                }
                return "(*(" + pos_ + "__gk_in(&" + o + ", __gka, " + std::to_string(aidx(x.sym)) + ", " + bad_ + ")))";
            }
            case Ex::UN: return "(" + x.op + " " + px(x.a[0]) + ")";
            case Ex::BIN:
                if (k && (x.op == "/" || x.op == "%") && !is_fp(x.ty)) {
                    const Ex& r = E[strip(x.a[1])];
                    if (r.k != Ex::NUM || strtol(r.op.c_str(), nullptr, 0) == 0) return str(x.op == "/" ? "__gk_div" : "__gk_mod") + "<" + cname(x.ty) + ">(" + px(x.a[0]) + ", " + px(x.a[1]) + ", " + bad_ + ")";
                }
                return "(" + px(x.a[0]) + " " + x.op + " " + px(x.a[1]) + ")";
            case Ex::CND: return "(" + px(x.a[0]) + " ? " + px(x.a[1]) + " : " + px(x.a[2]) + ")";
            case Ex::CAST: if (k && is_fp(E[x.a[0]].ty) && !is_fp(x.ty)) return str("__gk_toint<") + cname(x.ty) + ">(" + px(x.a[0]) + ", " + bad_ + ")"; return str("((") + cname(x.ty) + ")" + px(x.a[0]) + ")";
            case Ex::CALL: return (k ? (x.op[0] == 'f' ? "__builtin_" : "__gk_") : str()) + x.op + "(" + px(x.a[0]) + ")";
        }
        return "";
    }
    int red_index(int sym) const { if (gen_nest >= 0) for (size_t i = 0; i < N[gen_nest].red.size(); i++) if (N[gen_nest].red[i].sym == sym) return (int)i; return -1; }
    str ps(int st) {
        const St& s = B[st];
        switch (s.k) {
            case St::BLOCK: { str o; for (int k : s.s) o += ps(k); return s.op == "," ? o : "{ " + o + "}\n"; }
            case St::CONT: return "continue; ";
            case St::BREAK: return "break; ";
            case St::DECL: if (gen_nest >= 0) for (int l : N[gen_nest].band) if (L[l].sym == s.sym) return ""; if (gen_nest >= 0) for (int l : N[gen_nest].slice) if (L[l].sym == s.sym) return ""; if (gen_nest >= 0) for (int l : N[gen_nest].wave) if (L[l].sym == s.sym) return "";      // the thread's own, defined at the top
                return S[s.sym].k == Sym::LOC || gen_nest >= 0 ? str(cname(S[s.sym].ty)) + " " + S[s.sym].n + (s.e >= 0 ? " = " + px(s.e) : "") + ";\n" : s.e >= 0 ? S[s.sym].n + " = " + px(s.e) + ";\n" : str();
            case St::SET: {
                if (s.sym >= 0) {
                    const int r = red_index(s.sym); bool neg = false;
                    if (r >= 0) { const int t = sum_term(st, s.sym, neg); return "__gkr" + std::to_string(r) + (neg ? " -= " : " += ") + "(long)(" + px(t) + ");\n"; }
                    return S[s.sym].n + " = " + px(s.e) + ";\n";
                }
                const str t = cname(E[s.l].ty);
                str chk;
                if (gen_nest >= 0) {
                    std::set<str> c;
                    for (auto& k : N[gen_nest].checks) if (k.ex == s.l) for (auto& a : A) if (a.ex == s.l && a.nest == gen_nest) c.insert(ptext(a.subs[k.d], true) + " == " + ptext(k.at, true));
                    for (auto& q : c) chk += (chk.empty() ? "" : " || ") + q;
                    if (!chk.empty()) chk = "if (" + chk + ") { const " + t + " __gkw = " + px(s.l) + "; __gkbad |= __gk_differ(__gkw, __gkv); } ";
                }
                return "{ const " + t + " __gkv = " + px(s.e) + "; " + (is_fp(E[s.l].ty) ? "__gknan |= __gkv != __gkv; " : "") + chk + px(s.l) + " = __gkv; }\n";
            }
            case St::IF: {
                char op;
                if (gen_nest >= 0) for (size_t i = 0; i < N[gen_nest].red.size(); i++) { const int t = extreme_term(st, N[gen_nest].red[i].sym, op); if (t >= 0) return "__gk_ext(" + px(t) + ", __gkr" + std::to_string(i) + ", " + (op == '>' ? "true" : "false") + ");\n"; }
                return "if (" + px(s.e) + ") { " + ps(s.s[0]) + "}" + (s.s.size() > 1 ? " else { " + ps(s.s[1]) + "}\n" : "\n");
            }
            case St::FOR: {
                const Loop& l = L[s.loop]; const str v = S[l.sym].n;
                if (gen_nest >= 0 && has(N[gen_nest].slice, s.loop)) return "do { " + ps(l.body) + "} while (0);\n";
                const str first = gen_nest >= 0 ? ends(s.loop) : str();
                str pre, post; if (!first.empty()) keep(s.loop, pre, post);
                const str many = !first.empty() && quiet(l.body) ? "\n#pragma clang loop unroll_count(8)\n" : "";
                if (!many.empty()) piped.insert(s.loop);
                const str run_ = many + "for (" + (l.decl ? str(cname(S[l.sym].ty)) + " " : str()) + v + " = " + px(l.e0) + "; " + v + " " + l.rel + " " + px(l.e1) + "; " + v + (l.step > 0 ? " += " : " -= ") + std::to_string(labs(l.step)) + ") { " + ps(l.body) + "}\n";
                return first.empty() ? run_ : "{ " + first + "{ " + pre + run_ + post + "} }\n";
            }
            case St::SWAP: return "";
        }
        return "";
    }
    str adecl(int sym, const str& q, const str& from) const {
        const Var& v = S[sym].v; str dims; for (size_t k = v.ptr ? 0 : 1; k < v.dims.size(); k++) dims += "[" + std::to_string(v.dims[k]) + "]";
        const str el = q + cname(v.ty);
        return (dims.empty() ? el + "* " + S[sym].n : el + " (*" + S[sym].n + ")" + dims) + " = (" + (dims.empty() ? el + "*" : el + " (*)" + dims) + ")" + from + "; (void)" + S[sym].n + ";\n";
    }
    void kernel(int id, int k, int n) {
        const Nest& x = N[n]; str o; gen_nest = n; ended.clear(); kept.clear(); nkept = 0;
        const size_t nd = std::max<size_t>(1, x.band.size()); static const char* const ax[3][3] = {{"x"}, {"y", "x"}, {"z", "y", "x"}}; static const char* const wg[3][3] = {{"256"}, {"4", "64"}, {"2", "2", "64"}};
        o += "extern \"C\" __attribute__((global, amdgpu_flat_work_group_size(256, 256))) void gk" + std::to_string(id) + "_" + std::to_string(k) + "(__gk_args __gka) {\n";
        for (size_t d = 0; d < nd; d++) {
            const str q = std::to_string(d), a = ax[nd - 1][d];
            o += "const long __gk" + q + " = __gka.first[" + q + "] + (long)__builtin_amdgcn_workgroup_id_" + a + "() * " + wg[nd - 1][d] + " + __builtin_amdgcn_workitem_id_" + a + "(); if (__gk" + q + " >= __gka.n[" + q + "]) return;\n";
        }
        o += "bool __gknan = false, __gkbad = false;\n";
        for (size_t i = 0; i < x.red.size(); i++) o += "long __gkr" + std::to_string(i) + " = " + (x.red[i].op == '+' ? "0" : x.red[i].op == '>' ? "__gk_lowest" : "__gk_highest") + ";\n";
        std::set<int> bandv; for (int l : x.band) bandv.insert(L[l].sym); for (int l : x.slice) bandv.insert(L[l].sym); for (int l : x.wave) bandv.insert(L[l].sym);
        for (size_t i = 0; i < arrays.size(); i++) { bool use = false; for (auto& a : A) use |= a.nest == n && a.arr == arrays[i]; if (use) o += adecl(arrays[i], "__gk_global ", "__gka.buf[" + std::to_string(i) + "]"); }
        auto load = [&](const std::vector<int>& v, const char* f) {
            for (size_t i = 0; i < v.size(); i++) if (!has(x.priv, v[i]) && !bandv.count(v[i]) && red_index(v[i]) < 0) { const Sym& s = S[v[i]]; o += str("const ") + cname(s.ty) + " " + s.n + " = (" + cname(s.ty) + ")__gka." + f + "[" + std::to_string(i) + "]; (void)" + s.n + ";\n"; }
        };
        load(slots_i, "iv"); load(slots_f, "fv");
        if (tsym >= 0) o += str("const ") + cname(S[tsym].ty) + " " + S[tsym].n + " = (" + cname(S[tsym].ty) + ")__gka.t; (void)" + S[tsym].n + ";\n";
        for (int s : x.priv) if (!bandv.count(s)) o += str(cname(S[s].ty)) + " " + S[s].n + ";\n";
        if (!x.wave.empty()) {                               // the thread's point of wave __gka.t
            o += "long __gkl = __gka.t;\n";
            for (size_t d = 0; d < x.wave.size(); d++) {
                const Loop& l = L[x.wave[d]]; const str v = S[l.sym].n, t = cname(S[l.sym].ty), q = std::to_string(d), f = num(x.by[d]);
                if (d + 1 < x.wave.size()) {
                    const Poly own = norm(x.wave[d]), rest = wave_sum(x, d + 1);
                    str a = range(own, x.wave, false), b = range(own, x.wave, true);
                    if (x.by[d]) { a = "__gpucc_max(" + a + ", __gk_up(__gkl - " + range(rest, x.wave, true) + ", " + f + "))"; b = "__gpucc_min(" + b + ", __gk_down(__gkl - " + range(rest, x.wave, false) + ", " + f + "))"; }
                    o += "const long __gkm" + q + " = " + a + " + __gk" + q + "; if (__gkm" + q + " > " + b + ") return;\n__gkl -= " + f + " * __gkm" + q + ";\n";
                } else o += "const long __gkm" + q + " = __gkl;\n";
                o += "const long __gkv" + q + " = " + (l.step > 0 ? "" : "-") + "__gkm" + q + "; const " + t + " " + v + " = (" + t + ")__gkv" + q + "; (void)" + v + ";\n";
                o += "if (__gkv" + q + " < " + ptext(l.lo(), true) + " || __gkv" + q + " > " + ptext(l.hi(), true) + ") return;\n";
            }
        }
        std::set<str> given;
        for (size_t d = 0; d < (x.wave.empty() ? x.band.size() : 0); d++) {
            const Loop& l = L[x.band[d]]; const str q = std::to_string(d), t = cname(S[l.sym].ty);
            std::vector<int> vs{l.sym}; if (d + 1 == x.band.size()) for (int j : x.slice) vs.push_back(L[j].sym);
            for (int v : vs) if (given.insert(S[v].n).second) o += "const " + t + " " + S[v].n + " = (" + t + ")(__gka.lo[" + q + "] " + (l.step > 0 ? "+" : "-") + " __gk" + q + "); (void)" + S[v].n + ";\n";
            bool dep = false; for (int b : x.band) dep |= l.first.has(cn(b)) || l.last.has(cn(b));       // a triangle: launched as the box around it
            if (dep) o += "if ((long)" + S[l.sym].n + " < " + ptext(l.lo(), true) + " || (long)" + S[l.sym].n + " > " + ptext(l.hi(), true) + ") return;\n";
        }
        // variables declared between the parallel loops
        for (size_t d = 0; d < x.band.size(); d++) if (x.root != L[x.band[d]].body && !has(x.slice, x.band[d])) { std::function<void(int)> go = [&](int s) { if (B[s].k == St::BLOCK) for (int j : B[s].s) go(j); else if (B[s].k == St::DECL && !bandv.count(B[s].sym)) o += str(cname(S[B[s].sym].ty)) + " " + S[B[s].sym].n + ";\n"; }; go(L[x.band[d]].body); }
        o += "do { " + ps(x.root) + "} while (0);\n";
        for (size_t i = 0; i < x.red.size(); i++) { const str q = std::to_string(i); o += (x.red[i].op == '+' ? "if (__gkr" + q + ") __hip_atomic_fetch_add" : str("if (__gkr") + q + (x.red[i].op == '>' ? " != __gk_lowest) __hip_atomic_fetch_max" : " != __gk_highest) __hip_atomic_fetch_min")) + "(__gka.cell + " + q + ", __gkr" + q + ", __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);\n"; }
        o += "if (__gknan) *__gka.flag = 1u;\nif (__gkbad) *__gka.flag = 2u;\n}\n";
        kernels += o; gen_nest = -1;
    }
    // What a nest found, added to the scalar the way the loop does it.
    str combine(int n) const {
        str o;
        for (size_t i = 0; i < N[n].red.size(); i++) {
            const Sym& s = S[N[n].red[i].sym]; const str c = "__gkc[" + std::to_string(i) + "]", t = cname(s.ty); const char op = N[n].red[i].op;
            if (op == '+') { o += s.n + " = (" + t + ")((unsigned long)" + s.n + " + (unsigned long)" + c + "); "; continue; }
            o += "if (" + c + " != " + (op == '>' ? "(-9223372036854775807L - 1L)" : "9223372036854775807L") + ") { ";
            if (is_fp(s.ty)) {
                o += "union { long l; double d; } __gku; __gku.l = " + c + " < 0 ? (-9223372036854775807L - 1L) - " + c + " : " + c + "; const " + t + " __gkx = (" + t + ")__gku.d; ";
                o += str("if (__gkx ") + op + " " + s.n + ") { if (__gkx == 0) return 2; " + s.n + " = __gkx; } ";      // +0 or -0: the first one met
            } else o += "const " + t + " __gkx = (" + t + ")" + c + "; if (__gkx " + op + " " + s.n + ") " + s.n + " = __gkx; ";
            o += "} ";
        }
        return o;
    }

    str range(const Poly& p, const std::vector<int>& loops, bool top_, const std::vector<Poly>* guards = nullptr) const {
        std::map<str, Lims> m; std::vector<Poly> need, out; std::vector<str> v;
        limits(loops, m, need, guards); extremes(p, loops, m, top_, false, out);
        for (auto& x : out) v.push_back(ptext(x));
        return fold(top_ ? "__gpucc_min" : "__gpucc_max", v);
    }
    static str fold(const char* f, std::vector<str> v) {
        std::sort(v.begin(), v.end()); v.erase(std::unique(v.begin(), v.end()), v.end());
        str o = v[0]; for (size_t i = 1; i < v.size(); i++) o = str(f) + "(" + o + ", " + v[i] + ")";
        return o;
    }
    void setters(int st, std::set<int>& v) const { const St& s = B[st]; if ((s.k == St::SET || (s.k == St::DECL && s.e >= 0)) && s.sym >= 0) v.insert(s.sym); if (s.loop >= 0) v.insert(L[s.loop].sym); for (int k : s.s) setters(k, v); }

    // how often a loop runs, for the estimates: half of its largest count where that changes
    // (worst: its largest count, where that depends on the thread)
    str howmany(int l, bool worst = false) const {
        if (L[l].rect) return "(double)__gk_n" + std::to_string(l);
        if (!L[l].aff) return "8.0";
        std::vector<int> c = chain(l); std::reverse(c.begin(), c.end()); c.pop_back();
        std::map<str, Lims> m; std::vector<Poly> need, out; if (!limits(c, m, need)) return "8.0";
        extremes(L[l].count(), c, m, true, false, out);
        std::vector<str> v; for (auto& x : out) v.push_back(ptext(x));
        bool dep = false; for (int o : c) dep |= L[l].first.has(cn(o)) || L[l].last.has(cn(o));
        return str(worst && dep ? "(" : "(0.5 * ") + "(double)" + fold("__gpucc_min", v) + ")";
    }
    // The values a parallel loop spans at step t, whatever the parallel loops around it do.
    Poly box(int l, bool top_, const std::vector<int>& band_) const {
        Poly p = top_ ? L[l].hi() : L[l].lo();
        for (size_t i = band_.size(); i-- > 0;) if (const long k = p.coef(cn(band_[i]))) { p.add({cn(band_[i])}, -k); p = p.plus((k > 0) == top_ ? L[band_[i]].hi() : L[band_[i]].lo(), k); }
        return p;
    }
    // ---- members ----
    static bool is_hidden(const str& n) { return n.compare(0, 4, "gkm_") == 0; }
    std::vector<str> ahead;                                 // conditions under which every pointer may be followed, in this order
    std::vector<str> watch;                                 // members that no store may reach. (Plain variables cannot be reached: the library refuses stored arrays below 16 bytes.)
    // The program reads `g->b` when it gets there; the test reads it in front of the loop. That is the same only if the loop follows g for certain:
    // in its first look at its own header, or because all loops around a place that does run at least once. And
    // the nest sees one value of `g->b` from start to end: no store of it may reach the pointer, whatever its type.
    bool members() {
        std::vector<int> h; for (size_t i = 0; i < S.size(); i++) if (is_hidden(S[i].n)) { h.push_back((int)i); if (S[i].sets || (int)i == sw_a || (int)i == sw_b) return fail("a member that the loop changes"); }
        if (h.empty()) return true;
        std::set<str> good, all, seen;
        str head; bool sure_ = true;                        // what the loop evaluates first
        if (F.is(t0, "for") || F.is(t0, "while")) for (uint32_t i = t0 + 2, e = F.match_paren(t0 + 1), semi = 0; i < e; i++) { if (F.is(i, ";") && ++semi == 2) break; if (F.is(i, "&&") || F.is(i, "||") || F.is(i, "?")) sure_ = false; head += F.tx(i); }
        auto hid = [&](int i) -> const File::Hidden& { return F.hidden.at(S[i].n); };
        for (int i : h) for (auto& d : hid(i).derefs) {
            all.insert(d);
            const str f = d + "->"; for (size_t q = 0; sure_ && (q = head.find(f, q)) != str::npos; q++) if (!q || !(isalnum((unsigned char)head[q - 1]) || head[q - 1] == '_' || head[q - 1] == '.' || head[q - 1] == '>')) { good.insert(d); break; }
        }
        auto known = [&](const Poly& p) {                  // made of values that may be read already
            for (auto& t : p.t) for (auto& n : t.first) { if (is_counter(n)) return false; if (is_hidden(n)) for (auto& d : F.hidden.at(n).derefs) if (!good.count(d)) return false; }
            return p.ok;
        };
        auto reached = [&](int l) {                        // do all loops from l outwards run? adds the conditions
            std::vector<str> c; std::vector<int> ch = chain(l); std::reverse(ch.begin(), ch.end()); std::map<str, Lims> m; std::vector<Poly> need;
            if (before || !limits(ch, m, need)) return false;
            for (int k : ch) if (!L[k].sure) return false;
            for (auto& q : need) { if (!known(q)) return false; c.push_back(ptext(q) + " >= 0"); }
            for (auto& x : c) if (seen.insert(x).second) ahead.push_back(x);
            return true;
        };
        for (bool more = true; more;) {
            more = false;
            auto add = [&](int sym) { for (auto& d : hid(sym).derefs) more |= good.insert(d).second; };
            auto open = [&](int sym) { for (auto& d : hid(sym).derefs) if (!good.count(d)) return true; return false; };
            for (auto& a : A) if (a.sure() && is_hidden(S[a.arr].n) && open(a.arr) && reached(a.loops.empty() ? -1 : a.loops.back())) add(a.arr);
            for (auto& l : L) if (l.body >= 0) { std::set<int> v; names(l.e0, v); names(l.e1, v); for (int x : v) if (is_hidden(S[x].n) && open(x) && reached(l.up)) add(x); }
        }
        for (auto& d : all) if (!good.count(d)) return fail("a pointer to a structure, `" + d + "`, that is not followed for certain");
        std::set<str> w;
        for (int i : h) { for (auto& x : hid(i).inner) w.insert(x); if (hid(i).leaf) w.insert(hid(i).path); }
        watch.assign(w.begin(), w.end());
        return true;
    }
    // The program's text again: paths in place of the names.
    str paths(const str& o) const {
        str r; for (size_t i = 0; i < o.size();) {
            if (o.compare(i, 4, "gkm_") == 0 && (!i || !(isalnum((unsigned char)o[i - 1]) || o[i - 1] == '_'))) { size_t j = i + 4; while (j < o.size() && isdigit((unsigned char)o[j])) j++; auto h = F.hidden.find(o.substr(i, j - i)); if (h != F.hidden.end()) { r += "(" + h->second.path + ")"; i = j; continue; } }
            r += o[i++];
        }
        return r;
    }
    bool emit(int id) {
        for (size_t s = 0; s < S.size(); s++) if (S[s].k != Sym::LOC && !S[s].v.array() && (int)s != tsym) (is_fp(S[s].ty) ? slots_f : slots_i).push_back((int)s);
        if (slots_i.size() > 40 || slots_f.size() > 24) return fail("too many scalars");
        std::vector<int> ks;                                                     // nests in the order of their kernels
        for (auto& i : I) if (i.k == Item::NEST) { i.op = (int)ks.size(); ks.push_back(i.nest); kernel(id, i.op, i.nest); }
        // the host's part: one function, told what to do
        str H; int ops = 0; str items; int nitems = 0; std::set<int> harr;
        for (auto& i : I) {
            if (i.k == Item::NEST) {
                items += ", 0L, " + num(i.op) + ", 0L"; nitems++;
                if (i.red) { H += "if (__gkop == " + std::to_string(ops) + ") { " + combine(i.nest) + "}\n"; items += ", 3L, " + num(ops++) + ", 0L"; nitems++; }
            } else if (i.k == Item::HOST) {
                long mask = 0; for (int a : i.arr) { mask |= 1L << aidx(a); harr.insert(a); }
                H += "if (__gkop == " + std::to_string(ops) + ") {\n"; for (int s : i.st) H += ps(s); H += "}\n";
                items += ", 1L, " + num(ops++) + ", " + num(mask); nitems++;
            } else { items += ", 2L, 0L, 0L"; nitems++; }
        }
        const int cop = ops;
        if (cond >= 0) { H += "if (__gkop == " + std::to_string(cop) + ") return !(" + px(cond) + ");\n"; ops++; }
        const str hname = "__gk_host" + std::to_string(id);
        if (ops) {
            host = "static long " + hname + "(long __gkop, void* const* __gkb, long* __gki, double* __gkf, long __gkt, const long* __gkc) {\n(void)__gkb; (void)__gki; (void)__gkf; (void)__gkt; (void)__gkc;\n";
            for (int a : harr) host += adecl(a, "const ", "__gkb[" + std::to_string(aidx(a)) + "]");
            auto each = [&](const std::vector<int>& v, const char* f, const char* t, bool back) { for (size_t i = 0; i < v.size(); i++) { const Sym& s = S[v[i]]; if (!back) host += str(cname(s.ty)) + " " + s.n + " = (" + cname(s.ty) + ")" + f + "[" + std::to_string(i) + "]; (void)" + s.n + ";\n"; else if (s.sets) host += str(f) + "[" + std::to_string(i) + "] = (" + t + ")" + s.n + ";\n"; } };
            each(slots_i, "__gki", "long", false); each(slots_f, "__gkf", "double", false);
            if (tsym >= 0) host += str("const ") + cname(S[tsym].ty) + " " + S[tsym].n + " = (" + cname(S[tsym].ty) + ")__gkt; (void)" + S[tsym].n + ";\n";
            host += H;
            each(slots_i, "__gki", "long", true); each(slots_f, "__gkf", "double", true);
            host += "return 0;\n}\n";
        }
        // ---- the test: types ----
        auto tyname = [](int t) { return t == I64 ? str("long: 1, long long: 1") : t == U64 ? str("unsigned long: 1, unsigned long long: 1") : str(cname(t)) + ": 1"; };
        auto typtr = [](int t) { str o; for (const char* c : {"", "const "}) { if (!o.empty()) o += ", "; o += str(c) + cname(t) + "*: 1"; if (t == I64) o += str(", ") + c + "long long*: 1"; if (t == U64) o += str(", ") + c + "unsigned long long*: 1"; } return o; };
        str g = "1";
        for (int a : arrays) {
            const Var& v = S[a].v; const str& n = S[a].n; str at = "&(" + n + ")", row = n; const size_t k = v.rank();
            for (size_t i = 0; i < k; i++) at += "[0]";
            long sz = size_of(v.ty); std::vector<long> want;
            for (size_t i = k; i-- > 1;) { sz *= v.dims[i - (v.ptr ? 1 : 0)]; want.insert(want.begin(), sz); }
            for (long w : want) { row = "(" + row + ")[0]"; g += " && sizeof(" + row + ") == " + std::to_string(w); }
            g += " && _Generic(" + at + ", " + typtr(v.ty) + ", default: 0)";
        }
        for (auto& s : S) if (s.ty == C8) { g += " && (char)-1 < 0"; break; }               // as in the kernels
        for (auto& c : enums) g += " && (" + c.first + ") == " + std::to_string(c.second);
        for (auto& s : S) if (s.k == Sym::OUT && !s.v.array()) g += " && _Generic((" + s.n + "), " + tyname(s.ty) + ", default: 0)";
        const Nest* wv = nullptr; for (int n : ks) if (!N[n].wave.empty()) wv = &N[n];
        const str wfirst = wv ? range(wave_sum(*wv, 0), wv->wave, false) : str();
        const str steps_ = wv ? "(" + range(wave_sum(*wv, 0), wv->wave, true) + " - " + wfirst + " + 1L)" : counted ? ptext(steps) : have_steps ? steps_text : str("50L");
        // The rest of the test is a function of its own: inside the program's function it would take registers
        // from the loop it guards. It returns what the loop leaves in scalars, or null.
        // It gets its values as arguments, however many: an array of them in the program's function would have its address
        // taken, and then the code generator keeps that function's floating-point variables in memory (seidel-2d: 13 -> 21 s).
        const str tname = "__gk_try" + std::to_string(id); str have, pass;
        for (size_t i = 0; i < arrays.size(); i++) {
            const Var& v = S[arrays[i]].v; str at = "&(" + S[arrays[i]].n + ")"; for (size_t k = 0; k < v.rank(); k++) at += "[0]";
            have += (i ? ", " : "") + str("void* const __gk_p") + std::to_string(i); pass += (i ? ", " : "") + str("(void*)") + at;
        }
        for (auto& x : S) if (x.k == Sym::OUT && !x.v.array()) { have += ", const " + str(cname(x.ty)) + " " + x.n; pass += ", " + x.n; }
        for (size_t w = 0; w < watch.size(); w++) { const str q = std::to_string(w); have += ", const void* const __gk_w" + q + ", const long __gk_z" + q; pass += ", (const void*)&(" + watch[w] + "), (long)sizeof(" + watch[w] + ")"; }
        str o = "static __attribute__((noinline)) const long* " + tname + "(" + have + ") {\nlong __gk_V[" + std::to_string(slots_i.size() + 1) + "]; double __gk_W[" + std::to_string(slots_f.size() + 1) + "]; const long __gk_s = " + steps_ + ";\n";
        // ---- counts: what follows relies on every loop with fixed bounds running at least once ----
        str some, work, cpu, hostw_, lat = "0.0";
        for (size_t l = 0; l < L.size(); l++) if (L[l].rect) { o += "const long __gk_n" + std::to_string(l) + " = " + ptext(L[l].count()) + "; "; some += " && __gk_n" + std::to_string(l) + " > 0"; }
        for (size_t l = 0; l < L.size(); l++) if (L[l].body >= 0) {
            str x = fnum(L[l].w); for (int c : chain((int)l)) x += " * " + howmany(c);
            const Nest& n = N[L[l].nest]; bool seq = !n.host && (!n.wave.empty() ? n.wave.back() == (int)l || !spread(n, (int)l) : !spread(n, (int)l));
            bool across = false;                                          // elements of a column, one in every row
            if (!n.host) {
                bool moves = false, deeper = false; const auto ck = n.checks; const str keep = why;
                const int l1 = has(n.slice, (int)l) ? n.slice[0] : (int)l;
                for (auto& a : A) if (a.nest == L[l].nest && has(a.loops, l1)) for (size_t d = 0; d < a.subs.size(); d++) if (a.subs[d].has(cn(l1))) {
                    moves |= a.write;
                    bool swap_ = false; if (n.wave.empty()) for (int b : n.band) swap_ |= b != l1 && a.subs.back().has(cn(b));           // the loops could change places
                    across |= d + 1 < a.subs.size() && !swap_;
                }
                for (auto& m : L) deeper |= m.up == (int)l && m.body >= 0;
                const bool par = parallel(L[l].nest, l1, true); why = keep; N[L[l].nest].checks = ck;
                seq = seq && !par && moves;                                // a recurrence (a sum over l is not one: the loops change places)
                across = across && (par || !n.wave.empty()) && !deeper;
            }
            bool ind = false; for (auto& a : A) ind |= !n.host && a.nest == L[l].nest && !a.valid;     // indices the CPU has to look up one by one
            if (!n.host) cpu += (cpu.empty() ? "" : " + ") + x + (seq ? " * 3.0" : ind || across ? " * 2.5" : "");
            (n.host ? hostw_ : work) += " + " + x;
            // what one thread does one after the other
            if (!n.host && !spread(n, (int)l)) { str y = fnum(piped.count((int)l) ? 30 + 5 * L[l].w : 190 + 25 * L[l].w); for (int c : chain((int)l)) if (!spread(n, c)) y += " * " + howmany(c, true); lat += " + " + y; }
        }
        o += str("const double __gk_q = ") + (wv ? "1.0 / (double)__gk_s" : "1.0") + "; const double __gk_w = (0.0" + work + ") * __gk_q;\nif (__gk_s >= 1" + some + " && __gk_w * (double)__gk_s >= gpucc_rt_region_min) {\n";
        // ---- the memory ----
        str inside = "1";
        auto unsig = [&](const Poly& first, const Poly& bound, int bt, int ct) { if (is_unsigned(bt) || is_unsigned(ct)) { for (auto* p : {&first, &bound}) { inside += " && " + ptext(*p) + " >= 0"; if (bt == U32 || ct == U32) inside += " && " + ptext(*p) + " <= 4294967295L"; } } };
        for (auto& l : L) if (l.rect) unsig(l.first, l.bound, l.btype, S[l.sym].ty);
        if (counted && tsym >= 0) unsig(tfirst, tlast.plus(Poly::num(1)), tbound, S[tsym].ty);
        std::vector<str> lo(arrays.size()), hi(arrays.size());
        for (size_t i = 0; i < arrays.size(); i++) {
            const Shape& sh = shape[arrays[i]]; std::vector<str> los, his; std::vector<std::vector<str>> mn(sh.limit.size()), mx(sh.limit.size());
            bool certain = false; for (auto& a : A) certain |= a.arr == arrays[i] && a.sure();
            for (auto& a : A) if (a.arr == arrays[i] && (a.sure() || a.guarded)) {      // (under conditions on counters: where those hold)
                const auto* gs = a.sure() ? nullptr : &a.guards;
                std::map<str, Lims> m; std::vector<Poly> need; limits(a.loops, m, need, gs);
                str holds; if (certain && gs) for (auto& q : need) holds += (holds.empty() ? "" : " && ") + ptext(q) + " >= 0";      // (if they never do, it adds nothing)
                auto where = [&](const str& v, bool top_) { return holds.empty() ? v : "((" + holds + ") ? " + v + " : " + (top_ ? "-4611686018427387904L" : "4611686018427387904L") + ")"; };
                str l = "0L", h = "0L";
                for (size_t d = 0; d < a.subs.size(); d++) { const str x = range(a.subs[d], a.loops, false, gs), y = range(a.subs[d], a.loops, true, gs); mn[d].push_back(where(x, false)); mx[d].push_back(where(y, true)); l += " + " + x + " * " + ptext(sh.stride[d]); h += " + " + y + " * " + ptext(sh.stride[d]); }
                los.push_back(where(l, false)); his.push_back(where(h, true));
                if (holds.empty()) { for (auto& q : need) { const str c = " && " + ptext(q) + " >= 0"; if (inside.find(c) == str::npos) inside += c; } }
                if (!holds.empty()) {}              // (the kernel checks what it reads under conditions)
                else if (a.wrap) for (auto& p : a.orig) inside += " && " + range(p, a.loops, false, gs) + " >= 0 && " + range(p, a.loops, true, gs) + " <= 4294967295L";
                // an int subscript that overflows is the program's error, but the GPU must not follow it to a wild address
                else if (a.narrow) for (auto& p : a.orig) if (!p.constant()) inside += " && " + range(p, a.loops, false, gs) + " >= -2147483647L && " + range(p, a.loops, true, gs) + " <= 2147483647L";
            }
            for (size_t d = 0; d < sh.limit.size(); d++) if (d || !sh.limit[0].t.empty()) inside += " && " + fold("__gpucc_min", mn[d]) + " >= 0 && " + fold("__gpucc_max", mx[d]) + " < " + ptext(sh.limit[d]);
            lo[i] = fold("__gpucc_min", los); hi[i] = fold("__gpucc_max", his);
            if (S[arrays[i]].v.rank() == 1 && !S[arrays[i]].v.dims.empty()) inside += " && __gk_x" + std::to_string(i) + " >= 0 && __gk_y" + std::to_string(i) + " < " + num(S[arrays[i]].v.dims[0]);
            o += "const long __gk_x" + std::to_string(i) + " = " + lo[i] + ", __gk_y" + std::to_string(i) + " = " + hi[i] + ";\n";
        }
        int ia = -1, ib = -1;
        if (sw_a >= 0) {     // two pointers that change places: both arrays are used both ways, from the second step on
            ia = aidx(sw_a); ib = aidx(sw_b); const str a = std::to_string(ia), b = std::to_string(ib);
            inside += str(" && (") + (counted || have_steps ? "__gk_s >= 2 || " : "") + "(__gk_x" + a + " == __gk_x" + b + " && __gk_y" + a + " == __gk_y" + b + "))";
        }
        for (size_t w = 0; w < watch.size(); w++) for (size_t i = 0; i < arrays.size(); i++) {      // the pointers and bounds the nest was given stay as they are
            bool stored = false; for (auto& a : A) stored |= a.write && (a.arr == arrays[i] || ((a.arr == sw_a || a.arr == sw_b) && (arrays[i] == sw_a || arrays[i] == sw_b)));
            const int es = size_of(S[arrays[i]].ty); if (!stored) continue;
            const str p = "(unsigned long)__gk_p" + std::to_string(i), q = std::to_string(w), x = std::to_string((int)i == ia || (int)i == ib ? ia : (int)i), y = std::to_string((int)i == ia || (int)i == ib ? ib : (int)i);
            inside += " && ((unsigned long)__gk_w" + q + " + (unsigned long)__gk_z" + q + " <= " + p + " + (unsigned long)(__gpucc_min(__gk_x" + x + ", __gk_x" + y + ") * " + num(es) + ") || (unsigned long)__gk_w" + q + " >= " + p + " + (unsigned long)((__gpucc_max(__gk_y" + x + ", __gk_y" + y + ") + 1L) * " + num(es) + "))";
        }
        for (size_t i = 0; i < arrays.size(); i++) if (is_hidden(S[arrays[i]].n) && !S[arrays[i]].v.ptr) inside += " && (unsigned long)__gk_p" + std::to_string(i) + " % " + num(size_of(S[arrays[i]].ty)) + " == 0";      // (a packed structure)
        str P, D_;
        for (size_t i = 0; i < arrays.size(); i++) {
            const Var& v = S[arrays[i]].v; str I_ = std::to_string(i), l = "__gk_x" + I_, h = "__gk_y" + I_;
            if ((int)i == ia || (int)i == ib) { const str a = std::to_string(ia), b = std::to_string(ib); l = "__gpucc_min(__gk_x" + a + ", __gk_x" + b + ")"; h = "__gpucc_max(__gk_y" + a + ", __gk_y" + b + ")"; }
            const str es = num(size_of(v.ty));
            P += (i ? ", " : "") + str("__gk_p") + I_; D_ += ", " + l + " * " + es + ", (" + h + " - " + l + " + 1L) * " + es;
        }
        str K;
        for (int n : ks) {
            const Nest& x = N[n]; K += ", " + num((long)std::max<size_t>(1, x.band.size()));
            for (size_t d = 0; d < 3; d++) {
                if (d >= x.band.size()) { K += ", 0L, 1L, 0L, 0L"; continue; }
                if (!x.wave.empty()) {                       // as many as the widest wave can have
                    const Poly own = norm(x.wave[d]), rest = wave_sum(x, d + 1); str c = "(" + range(own, x.wave, true) + " - " + range(own, x.wave, false) + " + 1L)";
                    if (x.by[d]) c = "__gpucc_min(" + c + ", (" + range(rest, x.wave, true) + " - " + range(rest, x.wave, false) + ") / " + num(x.by[d]) + " + 1L)";
                    K += ", 0L, " + c + ", 0L, 0L"; continue;
                }
                const Loop& l = L[x.band[d]]; Poly lo_ = box(x.band[d], false, x.band), hi_ = box(x.band[d], true, x.band), st = l.step > 0 ? lo_ : hi_, cnt = hi_.plus(lo_, -1).plus(Poly::num(1));
                const long a = st.coef("#t"), b = cnt.coef("#t"); st.add({"#t"}, -a); cnt.add({"#t"}, -b);
                for (auto* q : {&st, &cnt}) for (auto& t : q->t) for (auto& v : t.first) if (is_counter(v)) return fail("bounds of a parallel loop");
                K += ", " + ptext(st) + ", " + ptext(cnt) + ", " + num(a) + ", " + num(b);
            }
            for (size_t i = 0; i < 4; i++) K += ", " + (i < x.red.size() ? num(x.red[i].op == '+' ? 1 : x.red[i].op == '>' ? 2 : 3) : "0L");
        }
        // What comes back: for every store, under whatever condition, all places it can have, from its own subscripts and the
        // loops around it. No store stands for another. The same places twice are one box; they need no look at what
        // changed when one of the stores surely happens at each of them.
        std::vector<std::pair<str, bool>> seen; str boxes; int nbox = 0;
        for (auto& a : A) if (a.write) {
            const Shape& sh = shape[a.arr]; const int es = size_of(S[a.arr].ty); const size_t k = a.subs.size(); str off = "0L"; std::vector<str> cnt, st;
            for (size_t d = 0; d < k; d++) { const str x = range(a.subs[d], a.loops, false), y = range(a.subs[d], a.loops, true); off += " + " + x + " * " + ptext(sh.stride[d]); cnt.push_back("(" + y + " - " + x + " + 1L)"); st.push_back(ptext(sh.stride[d]) + " * " + num(es)); }
            str r = ", " + num(aidx(a.arr)) + ", (" + off + ") * " + num(es) + ", " + cnt[k - 1] + " * " + num(es);
            for (size_t d = 0; d < 3; d++) r += d + 1 < k ? ", " + cnt[d] + ", " + st[d] : str(", 1L, 0L");
            bool known = false; for (auto& b : seen) if (b.first == r) { b.second |= a.sure() && a.exact; known = true; }
            if (!known) seen.push_back({r, a.sure() && a.exact});
        }
        for (auto& b : seen) { boxes += b.first + (b.second ? ", 0L" : ", 1L"); nbox++; }
        bool dbl = false; for (int a : arrays) dbl |= size_of(S[a].ty) == 8;
        const str cw = dbl ? "0.05" : "0.025";
        // memory traffic: every nest runs over its arrays; what does not fit the caches costs 0.01 ns a byte
        str mem = "0.0";
        for (int n : ks) {       // (or, where a step covers less than the arrays, what it touches)
            std::set<int> use; int refs = 0; int deep = -1; for (auto& a : A) if (a.nest == n) { refs++; bool row = false; for (auto& q : a.subs) row |= q.has("#t"); if (!row) use.insert(aidx(a.arr)); }      // (of some arrays a step sees one row)
            for (size_t l = 0; l < L.size(); l++) if (L[l].nest == n && L[l].body >= 0 && (deep < 0 || chain((int)l).size() > chain(deep).size())) deep = (int)l;
            if (deep < 0) continue;
            str all = "0.0", part = "8.0 * " + fnum(refs); for (int i : use) all += " + " + std::to_string(size_of(S[arrays[i]].ty)) + ".0 * (double)(__gk_y" + std::to_string(i) + " - __gk_x" + std::to_string(i) + ")";
            for (int c : chain(deep)) part += " * " + howmany(c);
            mem += " + (" + all + " > 2e7 ? __gpucc_least(" + all + ", " + part + ") : 0.0)";
        }
        o += "const double __gk_m = " + mem + ";\n";
        o += "const double __gk_lat = " + lat + ";\n";
        inside += " && __gk_lat < 1.5e9";             // one launch must not keep the card from drawing the desktop
        o += "if (" + inside + ") {\nvoid* const __gk_P[] = {" + P + "};\nconst double __gk_F[] = {((" + cpu + ") * " + cw + " + 0.01 * __gk_m) * __gk_q + (0.0" + hostw_ + ") * 0.3, __gk_w * " + (dbl ? "0.007" : "0.0035") + " + __gk_lat, (0.0" + hostw_ + ") * 0.3};\n";
        o += "const long __gk_D[] = {" + num((long)arrays.size()) + ", " + num((long)ks.size()) + ", " + num(nbox) + ", " + num((long)slots_i.size()) + ", " + num((long)slots_f.size()) + ", " + (wv ? wfirst : counted ? ptext(tfirst) : str("0L")) + ", " + (counted || have_steps ? "__gk_s" : "-1L") + ", " +
             num(nitems) + ", " + num(id) + ", " + num(ia) + ", " + num(ib) + ", " + num(cond >= 0 ? cop : -1) + ", " + num(before) + D_ + K + items + boxes + "};\n";
        for (size_t i = 0; i < slots_i.size(); i++) o += "__gk_V[" + std::to_string(i) + "] = " + (S[slots_i[i]].k == Sym::OUT ? "(long)(" + S[slots_i[i]].n + ")" : str("0")) + "; ";
        for (size_t i = 0; i < slots_f.size(); i++) o += "__gk_W[" + std::to_string(i) + "] = " + (S[slots_f[i]].k == Sym::OUT ? "(double)(" + S[slots_f[i]].n + ")" : str("0")) + "; ";
        o += "\nreturn gpucc_rt_region_p(__gpucc_gk_code, sizeof __gpucc_gk_code, __gk_P, __gk_D, __gk_F, __gk_V, __gk_W, " + (ops ? hname : str("0")) + ");\n} }\nreturn 0;\n}\n";
        host += o;
        for (auto& c : ahead) g += " && " + c;
        o = "{ const long* __gk_r = 0; if (" + g + ") __gk_r = " + tname + "(" + pass + "); if (__gk_r) {";
        // ---- what the loop leaves in scalars: the last part of the step that sets each decides ----
        std::map<int, str> fin;
        auto slot = [&](int s) { const auto& v = is_fp(S[s].ty) ? slots_f : slots_i; return str("(") + cname(S[s].ty) + (is_fp(S[s].ty) ? ")((const double*)(__gk_r + 64))[" : ")__gk_r[") + std::to_string(std::find(v.begin(), v.end(), s) - v.begin()) + "]"; };
        for (auto& i : I) {
            if (i.k == Item::HOST) { std::set<int> v; for (int s : i.st) setters(s, v); for (int s : v) fin[s] = slot(s); }
            if (i.k != Item::NEST) continue;
            for (auto& r : N[i.nest].red) fin[r.sym] = slot(r.sym);
            for (int s : N[i.nest].priv) { fin.erase(s); if (S[s].counter && !dead(s)) for (auto& l : L) if (l.nest == i.nest && l.sym == s && l.rect) fin[s] = ptext(l.last.plus(Poly::num(l.step))); }
        }
        if (counted && !tdecl) fin[tsym] = ptext(tlast.plus(Poly::num(1)));
        if (sw_a >= 0) {
            const str n = "__gk_r[" + std::to_string(slots_i.size()) + "] & 1", a = S[sw_a].n, b = S[sw_b].n;
            o += " void* __gk_x = (void*)" + a + "; void* __gk_y = (void*)" + b + "; if (" + n + ") { " + a + " = __gk_y; " + b + " = __gk_x; }";
            if (!sw_decl) o += " " + sw_t + " = (" + n + ") ? __gk_x : __gk_y;";
        }
        for (auto& f : fin) if (S[f.first].k == Sym::OUT) o += " " + S[f.first].n + " = " + f.second + ";";
        o += " } else ";
        open = paths(o); close = " }";
        uint32_t fnm = fn; { int n = 0; while (fnm > 0) { fnm--; if (F.is(fnm, ")")) n++; if (F.is(fnm, "(") && --n == 0) break; } }
        what = "in `" + str(fnm ? F.tx(fnm - 1) : sv()) + "`, " + (dense ? str("loop nest: ") : counted ? "time loop over `" + S[tsym].n + "`: " : str("time loop: ")) + std::to_string(ks.size()) + (ks.size() == 1 ? " nest, " : " nests, ") + std::to_string(arrays.size()) + (arrays.size() == 1 ? " array" : " arrays") + (ops ? ", a part on the host" : "");
        for (int n : ks) { what += n == ks[0] ? "; parallel over " : " | "; if (!N[n].wave.empty()) { what += "wavefronts "; for (size_t i = 0; i < N[n].wave.size(); i++) what += (i ? " + " : "") + (N[n].by[i] == 1 ? str() : std::to_string(N[n].by[i]) + "*") + (L[N[n].wave[i]].step > 0 ? "" : "-") + S[L[N[n].wave[i]].sym].n; continue; } if (N[n].band.empty()) what += "(one store)"; for (size_t i = 0; i < N[n].band.size(); i++) what += (i ? "," : "") + S[L[N[n].band[i]].sym].n; }
        what = paths(what);
        return true;
    }
};

inline const char* kernel_prologue() {
    return R"(#define __gk_global __attribute__((address_space(1)))
#define __gk_fn __attribute__((device, always_inline)) static inline
#define __gk_lowest (-9223372036854775807L - 1L)
#define __gk_highest 9223372036854775807L
struct __gk_args { __gk_global void* buf[12]; long off[12], len[12], iv[40]; double fv[24]; long t, lo[3], n[3]; __gk_global unsigned* flag; __gk_global long* cell; long first[3]; };
// an access that is not certain to happen: inside the memory that was copied, or not at all
template <class T> __gk_fn __gk_global T* __gk_in(__gk_global T* p, const __gk_args& a, int k, bool& bad) {
    __gk_global char* b = (__gk_global char*)a.buf[k] + a.off[k]; __gk_global char* q = (__gk_global char*)p;
    if (q < b || q + sizeof(T) > b + a.len[k]) { bad = true; return (__gk_global T*)b; }
    return p;
}
// the first and the last place of an access in a loop: both inside, and as far apart as they should be
template <class F, class I> __gk_fn bool __gk_ends(F at, I first, I last, long apart, const __gk_args& a, int k) {
    const auto p = at(first), q = at(last); const long b = (long)a.buf[k] + a.off[k], e = b + a.len[k] - (long)sizeof(*p);
    return (long)p >= b && (long)p <= e && (long)q >= b && (long)q <= e && (long)q - (long)p == apart;
}
__gk_fn long __gpucc_min(long a, long b) { return a < b ? a : b; }
__gk_fn long __gpucc_max(long a, long b) { return a > b ? a : b; }
__gk_fn long __gk_down(long a, long b) { const long q = a / b; return q * b > a ? q - 1 : q; }      // a / b, rounded down and up; b > 0
__gk_fn long __gk_up(long a, long b) { return -__gk_down(-a, b); }
__gk_fn void __gk_pos(long v, long limit, bool& bad) { if (v < 0 || v >= limit) bad = true; }
// not the same bits
template <int N> struct __gk_bits; template <> struct __gk_bits<1> { typedef unsigned char t; }; template <> struct __gk_bits<2> { typedef unsigned short t; };
template <> struct __gk_bits<4> { typedef unsigned t; }; template <> struct __gk_bits<8> { typedef unsigned long t; };
template <class T> __gk_fn bool __gk_differ(T a, T b) { typedef typename __gk_bits<sizeof(T)>::t U; return __builtin_bit_cast(U, a) != __builtin_bit_cast(U, b); }
// a division the processor traps on is left to the program's own loop
template <class T> __gk_fn bool __gk_traps(T a, T b) { return b == 0 || ((T)-1 < (T)0 && b == (T)-1 && a == (T)((T)1 << (sizeof(T) * 8 - 1))); }
template <class T> __gk_fn T __gk_div(T a, T b, bool& bad) { if (__gk_traps<T>(a, b)) { bad = true; return 0; } return a / b; }
template <class T> __gk_fn T __gk_mod(T a, T b, bool& bad) { if (__gk_traps<T>(a, b)) { bad = true; return 0; } return a % b; }
// so is a conversion that does not fit, whose result differs between processors
template <class T> __gk_fn T __gk_toint(double x, bool& bad) {
    const bool sg = (T)-1 < (T)0; const double top = (double)(1ul << (sizeof(T) * 8 - 1)) * (sg ? 1.0 : 2.0);
    if (!(x < top && (sg ? (sizeof(T) == 8 ? x >= -top : x > -top - 1.0) : x > -1.0))) { bad = true; return 0; }
    return (T)x;
}
// the square root rounded correctly, as the processor does it: the right one is the s for which x lies
// between s times its two neighbours
__gk_fn double __gk_sqrt(double x) {
    if (!(x > 0.0) || x == __builtin_inf()) return x == 0.0 || x > 0.0 ? x : __builtin_nan("");
    double k = 1.0;
    if (x < 0x1p-900) { x *= 0x1p200; k = 0x1p-100; } else if (x > 0x1p900) { x *= 0x1p-200; k = 0x1p100; }
    double s = __builtin_sqrt(x);
    for (int i = 0; i < 2; i++) {
        const long b = __builtin_bit_cast(long, s); const double lo = __builtin_bit_cast(double, b - 1), hi = __builtin_bit_cast(double, b + 1);
        if (__builtin_fma(s, lo, -x) >= 0.0) s = lo; else if (__builtin_fma(s, hi, -x) < 0.0) s = hi;
    }
    return s * k;
}
__gk_fn float __gk_sqrtf(float x) { return (float)__gk_sqrt((double)x); }
// largest and smallest: numbers as integers in the same order (-0 and 0 are one)
__gk_fn long __gk_key(double x) { const long b = __builtin_bit_cast(long, x); return b < 0 ? __gk_lowest - b : b; }
__gk_fn long __gk_key(float x) { return __gk_key((double)x); }
__gk_fn long __gk_key(int x) { return x; }
__gk_fn long __gk_key(unsigned x) { return x; }
__gk_fn long __gk_key(long x) { return x; }
template <class T> __gk_fn void __gk_ext(T x, long& r, bool up) { if (x != x) return; const long k = __gk_key(x); if (up ? k > r : k < r) r = k; }
)";
}

// Can the text hold a loop this pass takes? Spares nearly every file the full pass: a loop without
// strings, characters, `->`, return, goto or switch, that holds a `for` or calls a
// function that does, and calls nothing from outside the file.
// Lines that start with # (pragmas) are skipped.
// all: the places of every loop that could be one, in order; without it the first is enough.
inline bool maybe(sv s, std::vector<size_t>* all = nullptr) {
    static const struct Tab { bool id[256] = {}; Tab() { for (int c = 0; c < 256; c++) id[c] = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c == '$' || (c >= '0' && c <= '9'); } } tab;
    const size_t n = s.size(); const char* b = s.data();
    auto idc = [&](size_t i) { return i < n && tab.id[(unsigned char)b[i]]; };
    auto word = [&](size_t i, const char* w, size_t l) { return i + l <= n && memcmp(b + i, w, l) == 0 && !idc(i + l) && (i == 0 || !idc(i - 1)); };
    // A definition of the function in this text; loops: one with a loop and nothing that rules it out.
    // It has to stand before the loop, at `end`; a later question goes on where the last one stopped.
    struct Def { int r = 0; size_t upto = 0; bool one = false; };                // r: 0 none, 1 there, 2 with a loop
    std::unordered_map<sv, Def> known;
    auto function = [&](sv w, size_t end) {
        Def& f = known[w];
        if (f.r || f.upto >= end) return f.r;
        int r = 0;
        for (const char* q = b + f.upto; !r && q < b + end && (q = (const char*)memmem(q, end - (size_t)(q - b), w.data(), w.size())); q += w.size()) {
            size_t i = (size_t)(q - b); if (!word(i, w.data(), w.size())) continue;
            for (i += w.size(); i < n && b[i] == ' '; i++) {}
            if (i >= n || b[i] != '(') continue;
            int d = 0; for (; i < n; i++) { if (b[i] == '(') d++; else if (b[i] == ')' && --d == 0) break; }
            for (i++; i < n && (b[i] == ' ' || b[i] == '\n'); i++) {}
            if (i >= n || b[i] != '{') continue;
            { size_t k = i + 1; while (k < n && (b[k] == ' ' || b[k] == '\n')) k++; f.one |= word(k, "return", 6); }
            bool loop = false, fine = true;
            for (d = 0; i < n && fine; i++) {
                const char c = b[i];
                if (c == '{') d++; else if (c == '}') { if (--d == 0) break; }
                else if (c == '"' || c == '\'' || (c == '-' && i + 1 < n && b[i + 1] == '>')) fine = false;      // (it would need a structure as its argument)
                else if (c == 'f' && word(i, "for", 3)) loop = true;
            }
            r = loop && fine ? 2 : 1;
        }
        f.upto = end;
        return f.r = r;
    };
    std::vector<sv> stats, values;                             // calls that are statements, and inside expressions
    auto loop_at = [&](size_t i, size_t kw) {
        int par = 0, br = 0, semi = 0, fpar = -1, fsemi = 0; bool inner = false, head = kw != 2;    // head: still in the header
        stats.clear(); values.clear();
        const size_t start = i;
        auto verdict = [&] {                                    // the cheap questions are answered; now the others
            if (!inner && stats.empty()) return false;
            for (sv w : stats) { const int f = function(w, start); if (!f) return false; inner |= f == 2; }
            if (!inner) return false;
            for (sv w : values) if (!function(w, start) || !known[w].one) return false;      // (in an expression: one `return`)
            return true;
        };
        const size_t e = std::min(n, i + 65536);
        for (i += kw; i < e; i++) {
            const char c = b[i];
            if (c == '"' || c == '\'' || c == '\\' || c == '@' || c == '`') return false;
            if (c == '#') { while (i < e && b[i] != '\n') i++; continue; }
            // things the pass always refuses, seen without parsing: a field of an element, a store to a member, `*p` and `&x`
            const bool arrow = c == '-' && i + 1 < e && b[i + 1] == '>';
            if (arrow || (c == '.' && idc(i + 1) && !(b[i + 1] >= '0' && b[i + 1] <= '9') && !(b[i - 1] >= '0' && b[i - 1] <= '9'))) {
                size_t k = i; while (k > start && (b[k - 1] == ' ' || b[k - 1] == '\n')) k--;
                if (b[k - 1] == ']' || b[k - 1] == ')') return false;
                k = i + (arrow ? 2 : 1); while (k < e && (b[k] == ' ' || b[k] == '\n')) k++;
                while (idc(k)) k++;
                while (k < e && (b[k] == ' ' || b[k] == '\n')) k++;
                if (k + 1 < e && ((b[k] == '=' && b[k + 1] != '=') || (strchr("+-*/%&|^", b[k]) && (b[k + 1] == '=' || (b[k + 1] == b[k] && (b[k] == '+' || b[k] == '-')))))) return false;
                if (k < e && b[k] == '(') return false;              // a call through a member
                if ((head && semi >= 2) || (fpar >= 0 && fsemi >= 2)) return false;                 // `p = p->next`, or a step that is not a constant
                i += arrow; continue;
            }
            if ((c == '*' || c == '&') && i + 1 < e && b[i + 1] != '=' && b[i + 1] != c && b[i - 1] != c) {
                size_t k = i; while (k > start && (b[k - 1] == ' ' || b[k - 1] == '\n')) k--;
                if (strchr("(=,;{}[?:!+-<>|&", b[k - 1]) && !(b[k - 1] == '(' && b[i + 1] == ')')) return false;
            }
            if (c == ';' && head) semi++;
            if (c == ';' && fpar >= 0) fsemi++;
            if (c == ')' && fpar >= 0 && par == fpar + 1) fpar = -1;
            if (c == '(') par++;
            else if (c == ')') { if (--par == 0 && head) head = false; }
            else if (c == '{') br++;
            else if (c == '}') { if (--br <= 0) return verdict(); }
            else if (c == ';' && par == 0 && br == 0) return verdict();
            else if (tab.id[(unsigned char)c] && !idc(i - 1)) {
                size_t j = i; while (idc(j)) j++;
                const sv w = s.substr(i, j - i);
                if (w == "return" || w == "goto" || w == "switch" || w == "sizeof" || w == "struct") return false;
                if (!head && w == "for") { inner = true; fpar = par; fsemi = 0; }
                size_t k = j; while (k < e && b[k] == ' ') k++;
                if (k < e && b[k] == '(' && w != "for" && w != "if" && w != "while" && !math_name(w) && !(c >= '0' && c <= '9')) { size_t q = i; while (q > start && (b[q - 1] == ' ' || b[q - 1] == '\n')) q--; (par == 0 && (strchr(";{})", b[q - 1]) || (q >= 4 && (word(q - 4, "else", 4) || word(q - 2, "do", 2)))) ? stats : values).push_back(w); }
                i = j - 1;
            }
        }
        return false;
    };
    for (const char* w : {"for", "do", "while"}) {
        const size_t l = strlen(w);
        for (const char* q = b; (q = (const char*)memmem(q, n - (size_t)(q - b), w, l)); q += l) { const size_t i = (size_t)(q - b); if (word(i, w, l) && loop_at(i, l)) { if (!all) return true; all->push_back(i); } }
    }
    if (all) std::sort(all->begin(), all->end());
    return all && !all->empty();
}

// Rewrite one translation unit; returns the number of time loops wrapped, `out` is set only when > 0.
inline int rewrite(sv src, str& out, const KernelCompiler& cc, std::vector<str>* report = nullptr, gpucc_offload::Options opt = {}) {
    std::vector<size_t> could;
    if (!maybe(src) || src.find("FENV_ACCESS") != sv::npos || !maybe(src, &could)) return 0;
    std::vector<Tok> toks;
    gpucc_offload::lex(src, toks);
    {   // without the lines that start with # (gpucc ignores pragmas)
        size_t w = 0, until = 0;
        for (auto& t : toks) {
            if (t.off < until) continue;
            if (t.kind == T_PUNCT && src[t.off] == '#') { size_t e = src.find('\n', t.off); until = e == sv::npos ? src.size() : e; continue; }
            toks[w++] = t;
        }
        toks.resize(w);
    }
    std::vector<int> depth(toks.size());
    int d = 0;
    for (size_t i = 0; i < toks.size(); i++) { const char c = toks[i].kind == T_PUNCT ? src[toks[i].off] : 0; if (c == '}') d--; depth[i] = d; if (c == '{') d++; }
    const Index index(src, toks, depth);
    const File file(src, toks, depth, index);
    std::vector<std::pair<size_t, str>> put;      // text to insert, by place
    std::vector<str> lines; str kernels; uint32_t fn = 0; int found = 0;
    for (uint32_t i = 0; i < toks.size(); i++) {
        if (toks[i].kind == T_PUNCT && src[toks[i].off] == '{' && depth[i] == 0) fn = i;
        if (toks[i].kind != T_ID || depth[i] < 1) continue;
        const sv w = file.tx(i);
        if ((w != "for" && w != "do" && w != "while") || !std::binary_search(could.begin(), could.end(), (size_t)toks[i].off)) continue;
        if (w == "for") {   // a matrix multiply is the other pass's
            gpucc_offload::Parser mm(src, toks, opt); gpucc_offload::Match m;
            if (mm.match(i, m)) { i = m.t1 - 1; continue; }
        }
        // a nest by itself first, then a loop over steps, then the steps of a factorisation written by rows
        std::unique_ptr<Region> rp(new Region(file));
        rp->dense = true;
        bool got = w == "for" && rp->match(i, fn, found);
        const bool tangled = !got && rp->why.find("depend on each other") != str::npos;
        if (!got) {
            rp.reset(new Region(file));
            got = rp->match(i, fn, found);
            const str other = got ? str() : rp->by_steps_text();
            if (!other.empty()) { std::unique_ptr<Region> q(new Region(file)); q->instead = other; if (q->match(i, fn, found)) { q->what += " (its rows as steps)"; rp.swap(q); got = true; } }
            if (!got && tangled) {        // wavefronts, when nothing else works
                std::unique_ptr<Region> q(new Region(file)); q->dense = q->waves = true;
                if (q->match(i, fn, found)) { rp.swap(q); got = true; }
            }
        }
        Region& r = *rp;
        if (!got) {
            if (report && r.looked_like && r.why != "stores whose place depends on the step" && r.why != "too little work" && r.why.compare(0, 13, "a single pass") != 0)
                report->push_back("time loop at `" + str(src.substr(toks[i].off, 40)) + "...` stays on the CPU: " + r.why);
            continue;
        }
        if (!r.host.empty()) {                    // in front of the function
            uint32_t p = fn; int n = 0;
            while (p > 0) { p--; if (file.is(p, ")")) n++; if (file.is(p, "(") && --n == 0) break; }
            while (p > 0 && depth[p - 1] == 0 && !file.is(p - 1, ";") && !(file.is(p - 1, "}"))) p--;
            put.push_back({toks[p].off, r.host});
        }
        put.push_back({toks[r.t0].off, r.open}); put.push_back({toks[r.t1 - 1].off + toks[r.t1 - 1].len, r.close});
        lines.push_back(r.what); kernels += r.kernels; found++;
        i = r.t1 - 1;
    }
    if (!found) return 0;
    str why; const str code = cc(kernel_prologue() + kernels, why);
    if (code.empty()) { if (report) report->push_back(std::to_string(found) + " time loop(s) stay on the CPU: " + why); return 0; }
    if (report) report->insert(report->end(), lines.begin(), lines.end());
    out.clear();
    out += "typedef long (*__gpucc_gk_hostfn)(long, void* const*, long*, double*, long, const long*); "
           "__attribute__((weak)) const long* (*gpucc_rt_region_p)(const void*, long, void* const*, const long*, const double*, long*, double*, __gpucc_gk_hostfn) = 0; __attribute__((weak)) double gpucc_rt_region_min = 1e300; "
           "static inline long __gpucc_min(long a, long b) { return a < b ? a : b; } static inline long __gpucc_max(long a, long b) { return a > b ? a : b; } static inline double __gpucc_least(double a, double b) { return a < b ? a : b; }\n"
           "static const unsigned long __gpucc_gk_code[] = {";
    for (size_t i = 0; i < code.size(); i += 8) { unsigned long v = 0; memcpy(&v, code.data() + i, std::min<size_t>(8, code.size() - i)); char b[24]; snprintf(b, sizeof b, "%#lx,", v); out += b; }
    out += "};\n";
    std::stable_sort(put.begin(), put.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    size_t at = 0;
    for (auto& p : put) { out.append(src.substr(at, p.first - at)); out += p.second; at = p.first; }
    out.append(src.substr(at));
    return found;
}
}  // namespace gpucc_nest
