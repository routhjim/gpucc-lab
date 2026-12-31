// GPU offload of time-stepped loop nests (docs/gpu-offload.md, "Time-stepped stencils"): find
//
//     for (t = lo; t < hi; t++) {            the steps, which stay sequential
//         for (i ...) for (j ...) B[i][j] = f(A[i-1][j], ...);      one or more nests
//         for (i ...) for (j ...) A[i][j] = B[i][j];
//         tmp = a; a = b; b = tmp;           or this, for arrays reached through pointers
//     }
//
// in preprocessed C text, prove that the outer loops of every nest can run in parallel, write a GPU
// kernel for each nest, and wrap the time loop in a run-time test that hands the whole of it to the
// run-time library (runtime/gpucc_offload.c). The arrays stay on the GPU for all steps, which is what
// makes it pay. The program's own loop stays behind the test.
//
// Plain host C++ like gpu_offload_rewrite.hpp: text in, text out; the caller supplies the compiler for
// the kernels. A kernel runs the statements of the nest as they stand in the source, one thread per
// iteration of the parallel loops, so every element gets the value of the source's own expression.
//
// The proof. A loop over x may run in parallel when any two accesses to one array, at least one of them
// a store, differ whenever x differs: some subscript position holds x + c in both, with the same c. Two
// accesses that can never meet (constants that differ in some position) do not count. Subscripts must
// stay inside their dimension for that, which the generated test checks at run time from the bounds; it
// also checks that the arrays do not overlap each other (the library does), and it leaves types to
// the compiler proper: what this file reads from the declarations is a guess that the test verifies.
//
// Anything not understood refuses the loop: calls, conditions, stores to outside scalars, subscripts that
// are not sums of counters, bounds that change with the step.
#pragma once
#include <algorithm>
#include <functional>
#include <map>
#include <set>
#include "gpu_offload_rewrite.hpp"

namespace gpucc_nest {
using gpucc_offload::Tok; using gpucc_offload::T_ID; using gpucc_offload::T_NUM; using gpucc_offload::T_PUNCT; using gpucc_offload::T_STR;
typedef std::string str;
typedef std::string_view sv;

// Source text of the kernels of one file -> code object bytes ("" and a reason in `why` when it cannot be had).
typedef std::function<str(const str& source, str& why)> KernelCompiler;

enum Ty { BAD = -1, I32, U32, I64, U64, F32, F64 };
inline bool is_fp(int t) { return t >= F32; }
inline const char* cname(int t) { static const char* const n[] = {"int", "unsigned int", "long", "unsigned long", "float", "double"}; return n[t]; }
inline int size_of(int t) { return t == I32 || t == U32 || t == F32 ? 4 : 8; }
inline int join(int a, int b) { return a < 0 || b < 0 ? BAD : std::max(a, b); }   // usual arithmetic conversions among the six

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

struct Var { int ty = BAD; bool ptr = false, isconst = false; std::vector<long> dims; bool array() const { return ptr || !dims.empty(); } };   // ptr: the first dimension is not known
struct Loop { str v; bool decl = false; int ty = BAD, dir = 1; Poly first, last; uint32_t t0 = 0, body0 = 0, t1 = 0; Poly count() const { return dir > 0 ? last.plus(first, -1).plus(Poly::num(1)) : first.plus(last, -1).plus(Poly::num(1)); }
              const Poly& lo() const { return dir > 0 ? first : last; } const Poly& hi() const { return dir > 0 ? last : first; } };
struct Access { str a; Poly sub; std::vector<Poly> subs; bool write; std::vector<int> loops; int nest; };
struct Nest { uint32_t t0, t1; std::vector<int> band; uint32_t body0 = 0, body1 = 0; double ops = 0; };

// Where every name stands in the file, and the simple typedefs (`typedef double real;`): built once.
struct Index {
    std::unordered_map<sv, std::vector<uint32_t>> at;
    std::unordered_map<sv, uint32_t> typedefs;     // name -> its `typedef` token, the first one
    Index(sv s, const std::vector<Tok>& T, const std::vector<int>& D) {
        auto tx = [&](uint32_t i) { return s.substr(T[i].off, T[i].len); };
        for (uint32_t i = 0; i < T.size(); i++) {
            if (T[i].kind != T_ID) continue;
            at[tx(i)].push_back(i);
            if (D[i] == 0 && tx(i) == "typedef") {
                uint32_t e = i + 1;
                while (e < T.size() && e < i + 16 && tx(e) != ";") e++;
                if (e < T.size() && tx(e) == ";" && T[e - 1].kind == T_ID) typedefs.emplace(tx(e - 1), i);
            }
        }
    }
};

class Region {
public:
    Region(sv src, const std::vector<Tok>& toks, const std::vector<int>& depth, const Index& index) : s(src), T(toks), D(depth), X(index) {}
    str why;                       // why the loop at hand was refused
    str kernels, open, close, what; // results
    uint32_t t0 = 0, t1 = 0;

    // The `for` at token `at`, inside the function whose body starts at `body`. id: unique in the file.
    bool match(uint32_t at, uint32_t body, int id) {
        t0 = at; fn = body;
        if (!time_loop(at)) return false;
        return analyze() && emit(id);
    }
    bool looked_like = false;      // a time loop over nests, worth a line in the report when refused

private:
    sv s; const std::vector<Tok>& T; const std::vector<int>& D; const Index& X;
    uint32_t fn = 0, pos = 0;
    Loop time; std::vector<Loop> L; std::vector<Nest> N; std::vector<Access> A;
    std::vector<int> stack;                       // open loops
    std::map<str, Var> env;                       // arrays and scalars from outside
    std::vector<str> arrays, scalars;
    struct Local { str n; int ty; int nest; };
    std::vector<Local> locals;                    // temporaries declared inside a nest, in scope
    double ops = 0;                               // weight of the statements read so far, per iteration of the innermost open loop
    str swap_a, swap_b, swap_t; bool swap_decl = false;
    std::map<uint32_t, std::pair<uint32_t, uint32_t>> store_lhs;   // floating-point stores: token behind the statement -> tokens of the element, tested for NaN there

    sv tx(uint32_t i) const { return i < T.size() ? s.substr(T[i].off, T[i].len) : sv(); }
    bool is(uint32_t i, const char* p) const { return i < T.size() && T[i].kind != T_STR && tx(i) == p; }
    bool eat(const char* p) { if (is(pos, p)) { pos++; return true; } return false; }
    bool fail(const str& w) { if (why.empty()) why = w; return false; }
    int bad(const str& w) { fail(w); return BAD; }
    static bool reserved(sv v) {
        static const std::unordered_set<sv> k = {"for", "if", "else", "while", "do", "return", "sizeof", "int", "long", "unsigned", "signed", "short", "char", "double", "float", "const",
            "volatile", "static", "register", "struct", "union", "enum", "goto", "break", "continue", "switch", "case", "default", "void", "typedef", "extern", "auto", "restrict", "__restrict",
            "__restrict__", "inline", "_Bool", "_Generic", "__typeof__", "typeof", "_Complex", "_Atomic", "asm", "__asm__", "__extension__",
            // names that mean something else in the language of the kernels
            "new", "delete", "class", "this", "template", "operator", "private", "public", "protected", "friend", "virtual", "try", "catch", "throw", "namespace", "using", "bool", "true",
            "false", "mutable", "explicit", "export", "typename", "typeid", "and", "or", "not", "xor", "bitand", "bitor", "compl", "nullptr", "decltype", "constexpr", "noexcept", "alignas",
            "alignof", "static_assert", "thread_local", "wchar_t", "char16_t", "char32_t", "int8_t"};
        return k.count(v) || v.substr(0, 4) == "__gk";
    }
    bool name(uint32_t i) const { return i < T.size() && T[i].kind == T_ID && !reserved(tx(i)); }
    static bool contains(const std::vector<str>& v, const str& n) { return std::find(v.begin(), v.end(), n) != v.end(); }
    str toks(uint32_t a, uint32_t b) const { str o; for (; a < b; a++) { o += tx(a); o += ' '; } return o; }

    // ---- declarations: what is `n` where the region starts? ----
    int base_type(uint32_t& p, bool& cst, int deep = 0) const {     // reads specifiers
        int uns = 0, sgn = 0, in = 0, lng = 0, fl = 0, db = 0; bool any = false;
        for (;; p++) {
            if (is(p, "const")) cst = true;
            else if (is(p, "static") || is(p, "extern") || is(p, "register") || is(p, "__extension__")) {}
            else if (is(p, "unsigned")) uns = 1; else if (is(p, "signed")) sgn = 1; else if (is(p, "int")) in = 1;
            else if (is(p, "long")) lng++; else if (is(p, "float")) fl = 1; else if (is(p, "double")) db = 1;
            else if (is(p, "volatile") || is(p, "_Atomic")) return BAD;
            else break;
            any |= uns || sgn || in || lng || fl || db;
        }
        if (fl) return any && !db && !lng ? F32 : BAD;
        if (db) return lng ? BAD : F64;
        if (any) return lng ? (uns ? U64 : I64) : (uns ? U32 : I32);
        if (!name(p) || deep > 4) return BAD;
        auto td = X.typedefs.find(tx(p));                          // a typedef name
        if (td != X.typedefs.end() && td->second < p) {
            uint32_t q = td->second + 1; bool c = false;
            int t = base_type(q, c, deep + 1);
            if (t != BAD && tx(q) == tx(p) && is(q + 1, ";")) { p++; cst |= c; while (is(p, "const")) { cst = true; p++; } return t; }
        }
        return BAD;
    }
    // The declarator that has its name at token i, or false.
    bool declarator(uint32_t i, uint32_t floor, Var& v) const {
        uint32_t a = i; int stars = 0; bool paren = false;
        for (; a > floor; a--) {
            if (is(a - 1, "*")) stars++;
            else if (is(a - 1, "restrict") || is(a - 1, "__restrict") || is(a - 1, "__restrict__") || is(a - 1, "const")) {}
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
        v.ty = base_type(p, cst);
        if (v.ty == BAD || p > i) return false;
        if (!(p == a || is(p, "*") || is(p, "(") || name(p))) return false;
        if (p == a || is(p, "*") || is(p, "(")) {} else if (tx(p) != tx(i) && !is(p + 1, ",") && !is(p + 1, "=") && !is(p + 1, "[")) return false;
        v.isconst = cst; v.ptr = stars == 1;
        uint32_t q = i + 1; if (paren) q++;
        bool first = true;
        while (is(q, "[")) {
            uint32_t e = q + 1; int n = 1;
            for (; e < T.size() && n; e++) { if (is(e, "[")) n++; if (is(e, "]")) n--; }
            uint32_t save = q + 1;
            while (is(save, "static") || is(save, "const") || is(save, "restrict")) save++;
            if (first && params && !paren && !v.ptr) { v.ptr = true; }                  // a parameter's first dimension means nothing
            else { Poly d = poly(save, e - 1); if (!d.constant() || d.value() < 1) return false; v.dims.push_back(d.value()); }
            first = false; q = e;
        }
        return is(q, ",") || is(q, ";") || is(q, "=") || is(q, ")") || is(q, "__attribute__");
    }
    // A declaration in the header of a `for` ends with that loop.
    bool in_scope(uint32_t i, uint32_t floor) const {
        int n = 0;
        for (uint32_t k = i; k-- > floor;) {
            if (is(k, ")")) n++;
            else if (is(k, "(") && n-- == 0) return !(k > 0 && is(k - 1, "for")) || statement_end(k - 1) > t0;
            else if (is(k, "{") || is(k, "}")) break;
        }
        return true;
    }
    uint32_t statement_end(uint32_t p) const {                                                 // of the statement at p, a loop; one past its last token
        while (is(p, "for") || is(p, "while") || is(p, "if")) p = match_paren(p + 1) + 1;
        if (is(p, "{")) { int n = 0; for (; p < T.size(); p++) { if (is(p, "{")) n++; if (is(p, "}") && --n == 0) return p + 1; } return p; }
        while (p < T.size() && !is(p, ";")) p++;
        return p + 1;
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
    bool resolve(const str& n, Var& v) const {
        uint32_t p0 = fn; int nest = 0;                                                   // the parameter list in front of the body
        while (p0 > 0) { p0--; if (is(p0, ")")) nest++; if (is(p0, "(") && --nest == 0) break; if (is(p0, ";") || (is(p0, "}") && !nest)) break; }
        int low = D[t0];                                                                  // shallowest block between the candidate and the loop
        for (uint32_t i = t0; i-- > p0;) {
            low = std::min(low, D[i]);
            if (T[i].kind == T_ID && tx(i) == n && D[i] <= low && declarator(i, p0, v) && in_scope(i, p0)) return true;
            // the nearest declaration decides, also when it is one this parser refuses (volatile, for one)
            if (T[i].kind == T_ID && tx(i) == n && D[i] <= low && i > p0 && i < t0 && refused(i, p0) && in_scope(i, p0)) return false;
        }
        auto all = X.at.find(n);
        if (all == X.at.end()) return false;
        for (size_t k = all->second.size(); k-- > 0;) if (const uint32_t i = all->second[k]; i < p0 && D[i] == 0) { if (declarator(i, 0, v)) return true; if (refused(i, 0)) return false; }
        return false;
    }

    // ---- polynomials over tokens [a, b) ----
    Poly poly(uint32_t a, uint32_t b) const { uint32_t p = a; Poly r = padd(p, b); return p == b ? r : Poly::none(); }
    Poly padd(uint32_t& p, uint32_t b) const {
        Poly l = pmul(p, b);
        while (p < b && (is(p, "+") || is(p, "-"))) { long f = is(p, "+") ? 1 : -1; p++; l = l.plus(pmul(p, b), f); }
        return l;
    }
    Poly pmul(uint32_t& p, uint32_t b) const {
        Poly l = pprim(p, b);
        while (p < b && is(p, "*")) { p++; l = l.times(pprim(p, b)); }
        return l;
    }
    Poly pprim(uint32_t& p, uint32_t b) const {
        if (p >= b) return Poly::none();
        if (is(p, "-")) { p++; return Poly().plus(pprim(p, b), -1); }
        if (is(p, "(")) { p++; Poly r = padd(p, b); if (p >= b || !is(p, ")")) return Poly::none(); p++; return r; }
        if (T[p].kind == T_NUM) {
            str v(tx(p)); char* e; long x = strtol(v.c_str(), &e, 0);
            if (*e || x < 0 || x > 2000000000L) return Poly::none();                       // plain int constants only
            p++; return Poly::num(x);
        }
        if (name(p)) return Poly::name(str(tx(p++)));
        return Poly::none();
    }

    // ---- loops ----
    uint32_t match_paren(uint32_t p) const { int n = 0; for (; p < T.size(); p++) { if (is(p, "(")) n++; else if (is(p, ")") && --n == 0) return p; } return p; }
    uint32_t find_semi(uint32_t p, uint32_t e) const { while (p < e && !is(p, ";")) p++; return p; }
    bool header(uint32_t at, Loop& l) {
        l.t0 = at;
        if (!is(at, "for") || !is(at + 1, "(")) return fail("not a for loop");
        uint32_t e = match_paren(at + 1), p = at + 2, c1 = find_semi(p, e), c2 = find_semi(c1 + 1, e);
        if (c2 >= e) return fail("loop header");
        if (!name(p) || !is(p + 1, "=")) { bool c = false; uint32_t q = p; l.ty = base_type(q, c); if (l.ty == BAD || is_fp(l.ty) || c || !name(q)) return fail("loop header"); p = q; l.decl = true; }
        l.v = str(tx(p));
        if (!is(p + 1, "=")) return fail("loop header");
        l.first = poly(p + 2, c1);
        p = c1 + 1;
        if (tx(p) != l.v || T[p].kind != T_ID) return fail("loop condition");
        const bool lt = is(p + 1, "<"), le = is(p + 1, "<="), gt = is(p + 1, ">"), ge = is(p + 1, ">=");
        if (!(lt || le || gt || ge)) return fail("loop condition");
        l.last = poly(p + 2, c2);
        if (lt) l.last = l.last.plus(Poly::num(1), -1);
        if (gt) l.last = l.last.plus(Poly::num(1));
        l.dir = lt || le ? 1 : -1;
        p = c2 + 1;
        const char* one = l.dir > 0 ? "++" : "--"; const char* as = l.dir > 0 ? "+=" : "-="; const char* op = l.dir > 0 ? "+" : "-";
        const bool st = (e == p + 2 && ((tx(p) == l.v && is(p + 1, one)) || (is(p, one) && tx(p + 1) == l.v))) || (e == p + 3 && tx(p) == l.v && is(p + 1, as) && is(p + 2, "1")) ||
                        (e == p + 5 && tx(p) == l.v && is(p + 1, "=") && tx(p + 2) == l.v && is(p + 3, op) && is(p + 4, "1"));
        if (!st) return fail("loop step");
        if (!l.first.ok || !l.last.ok || l.first.has(l.v) || l.last.has(l.v)) return fail("loop bounds");
        l.body0 = e + 1;
        return true;
    }

    bool time_loop(uint32_t at) {
        if (!header(at, time) || time.dir < 0) return false;
        pos = time.body0;
        const bool block = eat("{");
        for (;;) {
            if (block && is(pos, "}")) { pos++; break; }
            if (is(pos, ";")) { pos++; continue; }
            if (is(pos, "for")) {
                if (!swap_a.empty()) return fail("a loop after the pointer swap");
                looked_like = true;
                Nest n; n.t0 = pos; ops = 0; N.push_back(n);
                double w = 0;
                if (!stmt(w)) return false;
                N.back().t1 = pos; N.back().ops = w;
            } else if (!swap()) return fail("a statement in the time loop that is neither a loop nor a pointer swap");
            if (!block) break;
        }
        t1 = pos;
        if (N.empty() || N.size() > 12) return fail("no loop nest inside");
        return true;
    }
    // [type *] tmp = a; a = b; b = tmp;
    bool swap() {
        uint32_t p = pos; bool d = false;
        if (!swap_a.empty()) return false;
        if (!(name(p) && is(p + 1, "="))) { bool c = false; if (base_type(p, c) == BAD || !is(p, "*")) return false; p++; d = true; while (is(p, "restrict") || is(p, "__restrict")) p++; }
        if (!(name(p) && is(p + 1, "=") && name(p + 2) && is(p + 3, ";") && is(p + 5, "=") && name(p + 6) && is(p + 7, ";") && is(p + 9, "=") && is(p + 11, ";"))) return false;
        if (tx(p + 4) != tx(p + 2) || tx(p + 8) != tx(p + 6) || tx(p + 10) != tx(p) || tx(p + 2) == tx(p + 6) || tx(p) == tx(p + 2) || tx(p) == tx(p + 6)) return false;
        swap_t = str(tx(p)); swap_a = str(tx(p + 2)); swap_b = str(tx(p + 6)); swap_decl = d;
        pos = p + 12;
        return true;
    }

    // ---- statements of a nest; w: weight per execution of the statement ----
    bool stmt(double& w) {
        w = 0;
        if (eat(";")) return true;
        if (eat("{")) {
            const size_t keep = locals.size();
            while (!is(pos, "}")) { double x; if (pos >= T.size() || !stmt(x)) return false; w += x; }
            pos++; locals.resize(keep);
            return true;
        }
        if (is(pos, "for")) {
            Loop l;
            if (!header(pos, l)) return false;
            for (int o : stack) if (L[o].v == l.v || l.first.has(L[o].v) || l.last.has(L[o].v)) return fail("loop bounds that depend on another counter");
            if (l.v == time.v || l.first.has(time.v) || l.last.has(time.v)) return fail("loop bounds that depend on the step");
            for (auto& x : locals) if (x.n == l.v) return fail("a counter that hides a variable");
            const int id = (int)L.size();
            L.push_back(l); stack.push_back(id);
            pos = l.body0;
            double x;
            if (!stmt(x)) return false;
            stack.pop_back();
            L[id].t1 = pos;
            weights.push_back({id, x});
            w = 0.5;
            return true;
        }
        if (stack.empty()) return fail("a statement outside the loops");
        const double before = ops;
        bool c = false; uint32_t p = pos; int ty = name(p) && (is(p + 1, "=") || is(p + 1, "[") || is(p + 1, "+=") || is(p + 1, "-=") || is(p + 1, "*=") || is(p + 1, "/=")) ? (int)BAD : base_type(p, c);
        if (ty != BAD) {                                                                 // temporaries
            pos = p;
            do {
                if (!name(pos)) return fail("a declaration in the nest");
                str n(tx(pos++));
                if (!eat("=")) return fail("a temporary without a value");
                int r = ternary();
                if (r == BAD || (is_fp(r) && !is_fp(ty))) return fail("conversion from floating point to integer");
                for (int o : stack) if (L[o].v == n) return fail("a temporary that hides a counter");
                if (n == time.v) return fail("a temporary that hides a counter");
                locals.push_back({n, ty, (int)N.size() - 1});
            } while (eat(","));
            if (!eat(";")) return fail("a declaration in the nest");
            w = ops - before + 0.5; ops = before;
            return true;
        }
        if (!name(pos)) return fail(str("`") + str(tx(pos)) + "` in the nest");
        const uint32_t l0 = pos; const str n(tx(pos));
        int lt = BAD; size_t acc = A.size(); bool arr = is(pos + 1, "[");
        if (arr) { lt = primary(); if (lt == BAD) return false; }
        else { for (auto& x : locals) if (x.n == n) lt = x.ty; if (lt == BAD) return fail("a store to `" + n + "`, which lives outside the nest"); pos++; }
        const uint32_t l1 = pos; bool comp = true;
        if (eat("=")) comp = false; else if (is(pos, "+=") || is(pos, "-=") || is(pos, "*=") || is(pos, "/=")) { ops += is(pos, "/=") ? 12 : 1; if (is(pos, "/=") && !is_fp(lt)) return fail("integer division"); pos++; }
        else return fail("a statement in the nest that is not an assignment");
        int r = ternary();
        if (r == BAD) return false;
        if (is_fp(r) && !is_fp(lt)) return fail("conversion from floating point to integer");
        if (!eat(";")) return fail("a statement in the nest that is not an assignment");
        if (arr) { if (comp) { Access x = A[acc]; x.write = true; A.push_back(x); } else A[acc].write = true; if (is_fp(lt)) { store_lhs[pos] = {l0, l1}; } }
        w = ops - before + 0.5; ops = before;
        return true;
    }
    std::vector<std::pair<int, double>> weights;   // per loop: weight of its body's own statements

    // ---- expressions: type, accesses, weight ----
    int ternary() { int c = add(); if (is(pos, "?") ) return bad("a condition in the nest"); return c; }
    int add() {
        int l = mul();
        while (l != BAD && (is(pos, "+") || is(pos, "-"))) { pos++; ops += 1; l = join(l, mul()); }
        return l;
    }
    int mul() {
        int l = unary();
        while (l != BAD && (is(pos, "*") || is(pos, "/"))) {
            const bool dv = is(pos, "/"); pos++; ops += dv ? 12 : 1;
            l = join(l, unary());
            if (dv && l != BAD && !is_fp(l)) return bad("integer division");
        }
        return l;
    }
    int unary() {
        if (eat("-") || eat("+")) return unary();
        if (is(pos, "(")) {                                                              // a cast?
            uint32_t p = pos + 1; bool c = false;
            int t = base_type(p, c);
            if (t != BAD && is(p, ")")) { pos = p + 1; int r = unary(); if (r != BAD && is_fp(r) && !is_fp(t)) return bad("conversion from floating point to integer"); return r == BAD ? r : t; }
        }
        return primary();
    }
    int primary() {
        if (eat("(")) { int r = ternary(); if (r == BAD || !eat(")")) return bad("an expression"); return r; }
        if (pos < T.size() && T[pos].kind == T_NUM) {
            const str v(tx(pos++));
            const bool hex = v.size() > 1 && (v[1] == 'x' || v[1] == 'X');
            if (!hex && v.find_first_of(".eE") != str::npos) {
                if (v.find_first_not_of("0123456789.eE+-fF") != str::npos) return bad("a constant");
                return v.back() == 'f' || v.back() == 'F' ? F32 : F64;
            }
            char* e; errno = 0; unsigned long x = strtoul(v.c_str(), &e, 0);
            if (*e || errno || x > 2147483647ul) return bad("a constant");
            return I32;
        }
        if (!name(pos)) return bad(str("`") + str(tx(pos)) + "` in the nest");
        const str n(tx(pos));
        if (is(pos + 1, "(")) {
            if ((n == "fabs" || n == "fabsf") && !defined(n)) { pos += 2; int r = ternary(); if (r == BAD || !eat(")")) return bad("an expression"); ops += 1; return n == "fabs" ? F64 : F32; }
            return bad("a call of `" + n + "`");
        }
        pos++;
        if (!is(pos, "[")) {
            if (is(pos, ".") || is(pos, "->") || is(pos, "++") || is(pos, "--")) return bad("`" + n + "`");
            for (size_t i = locals.size(); i-- > 0;) if (locals[i].n == n) return locals[i].ty;
            for (int o : stack) if (L[o].v == n) return counter_type(L[o]);
            if (n == time.v) return counter_type(time);
            return scalar(n);
        }
        for (auto& x : locals) if (x.n == n) return bad("`" + n + "`");
        Access a; a.a = n; a.write = false; a.loops = stack; a.nest = (int)N.size() - 1;
        if (!array(n)) return BAD;
        const Var& v = env[n]; const size_t want = v.dims.size() + (v.ptr ? 1 : 0);
        while (is(pos, "[")) {
            uint32_t e = pos + 1; int k = 1;
            while (e < T.size() && k) { if (is(e, "[")) k++; if (is(e, "]")) k--; e++; }
            Poly p = poly(pos + 1, e - 1);
            if (!p.ok) return bad("a subscript of `" + n + "` that is not a sum of counters");
            for (auto& t : p.t) for (auto& x : t.first) if (!known(x)) return BAD;
            a.subs.push_back(p); pos = e;
        }
        if (a.subs.size() != want) return bad("`" + n + "` with other subscripts than dimensions");
        A.push_back(a);
        return v.ty;
    }
    bool defined(const str& n) const { auto all = X.at.find(n); if (all != X.at.end()) for (uint32_t i : all->second) if (D[i] == 0 && is(i + 1, "(") && is(match_paren(i + 1) + 1, "{")) return true; return false; }
    bool known(const str& x) {                                                         // a name in a subscript
        for (int o : stack) if (L[o].v == x) return true;                             // (their types are checked in analyze)
        if (x == time.v) return true;
        for (auto& l : locals) if (l.n == x) return fail("a subscript that uses a temporary");
        int t = scalar(x);
        return t != BAD && (!is_fp(t) || fail("a subscript")) && (t != U32 || fail("32-bit unsigned arithmetic in a subscript"));
    }
    int counter_type(const Loop& l) {
        if (l.decl) return l.ty;
        Var v;
        if (!resolve(l.v, v) || v.array() || is_fp(v.ty)) return bad("the type of `" + l.v + "`");
        return v.ty;
    }
    int scalar(const str& n) {
        for (auto& l : L) if (l.v == n) return bad("a counter used after its loop");
        auto i = env.find(n);
        if (i == env.end()) {
            Var v;
            if (!resolve(n, v) || v.array()) return bad("the type of `" + n + "`");
            env[n] = v; scalars.push_back(n); return v.ty;
        }
        return i->second.array() ? bad("`" + n + "` without subscripts") : i->second.ty;
    }
    bool array(const str& n) {
        auto i = env.find(n);
        if (i != env.end()) return i->second.array() || fail("`" + n + "`");
        Var v;
        if (!resolve(n, v) || !v.array()) return fail("the type of `" + n + "`");
        if (v.dims.size() + v.ptr > 4) return fail("more than four dimensions");
        env[n] = v; arrays.push_back(n);
        return true;
    }

    // ---- analysis ----
    struct Shape { std::vector<Poly> stride; std::vector<Poly> limit; };               // per position: distance in elements, and the size of the dimension (positions after the first)
    std::map<str, Shape> shape;

    // p[(z*ny + y)*nx + x]: take the subscript apart into positions, with strides common to all accesses.
    bool shapes() {
        for (auto& n : arrays) {
            const Var& v = env[n]; Shape sh;
            if (v.dims.empty()) {                                                        // one flat subscript
                std::vector<Access*> use;
                for (auto& a : A) if (a.a == n) use.push_back(&a);
                for (int guard = 0; guard < 3; guard++) {
                    // the stride: a name that multiplies a counter, else a large constant that does
                    str S; long C = 0;
                    std::map<str, int> votes;
                    for (auto* a : use) for (auto& t : a->subs[0].t) {
                        if (t.first.size() >= 2) for (auto& f : std::set<str>(t.first.begin(), t.first.end())) if (!counter(f)) votes[f]++;
                        if (t.first.size() == 1 && counter(t.first[0]) && labs(t.second) >= 8 && labs(t.second) > C) C = labs(t.second);
                    }
                    for (auto& x : votes) if (S.empty() || x.second > votes[S]) S = x.first;
                    if (S.empty() && !C) break;
                    if (S.empty()) {                                                        // the smallest stride first
                        for (auto* a : use) for (auto& t : a->subs[0].t) if (t.first.size() == 1 && counter(t.first[0]) && labs(t.second) >= 8 && labs(t.second) < C) C = labs(t.second);
                    }
                    for (auto* a : use) {
                        Poly hi, lo;
                        for (auto& t : a->subs[0].t) {
                            auto m = t.first; auto f = S.empty() ? m.end() : std::find(m.begin(), m.end(), S);
                            if (f != m.end()) { m.erase(f); hi.add(m, t.second); }
                            else if (S.empty() && m.size() == 1 && counter(m[0]) && t.second % C == 0) hi.add(m, t.second / C);
                            else if (S.empty() && m.empty()) { long q = (t.second >= 0 ? t.second + C / 2 : t.second - C / 2) / C; hi.add(m, q); lo.add(m, t.second - q * C); }
                            else lo.add(m, t.second);
                        }
                        a->subs[0] = hi; a->subs.insert(a->subs.begin() + 1, lo);
                    }
                    sh.limit.insert(sh.limit.begin(), S.empty() ? Poly::num(C) : Poly::name(S));
                }
                sh.limit.insert(sh.limit.begin(), Poly::num(0));
            } else {
                sh.limit.push_back(Poly::num(v.ptr ? 0 : v.dims[0]));
                for (size_t i = v.ptr ? 0 : 1; i < v.dims.size(); i++) sh.limit.push_back(Poly::num(v.dims[i]));
            }
            Poly d = Poly::num(1);
            sh.stride.assign(sh.limit.size(), Poly());
            for (size_t i = sh.limit.size(); i-- > 0;) { sh.stride[i] = d; d = d.times(sh.limit[i]); }
            shape[n] = sh;
        }
        for (auto& a : A) for (auto& p : a.subs) for (auto& t : p.t) {
            int k = 0; for (auto& x : t.first) k += counter(x);
            if (k > 1 || (k && t.first.size() > 1)) return fail("a subscript of `" + a.a + "` that is not a sum of counters");
        }
        return true;
    }
    bool counter(const str& x) const { if (x == time.v) return true; for (auto& l : L) if (l.v == x) return true; return false; }

    // May the iterations of loop l run in parallel, in nest n?
    bool parallel(int n, int l) {
        const str& x = L[l].v;
        for (size_t i = 0; i < A.size(); i++) for (size_t j = i; j < A.size(); j++) {
            const Access &a = A[i], &b = A[j];
            if (a.nest != n || b.nest != n || a.a != b.a || !(a.write || b.write)) continue;
            bool apart = false;
            for (size_t d = 0; d < a.subs.size() && !apart; d++) {
                const Poly &p = a.subs[d], &q = b.subs[d];
                auto free_of = [&](const Poly& y, bool but) { for (auto& t : y.t) for (auto& v : t.first) if (v != time.v && counter(v) && !(but && v == x)) return false; return true; };
                if (p == q && p.coef(x) != 0 && free_of(p, true)) apart = true;
                const Poly diff = p.plus(q, -1);
                if (free_of(p, false) && free_of(q, false) && diff.constant() && diff.value() != 0) apart = true;
            }
            if (!apart) return fail("iterations of the loop over `" + x + "` that depend on each other through `" + a.a + "`");
        }
        return true;
    }

    bool analyze() {
        if (!swap_a.empty()) {
            for (auto& n : {swap_a, swap_b}) if (!contains(arrays, n) || !env[n].ptr || !env[n].dims.empty()) return fail("a swap of something other than two pointers to elements");
            if (env[swap_a].ty != env[swap_b].ty || env[swap_a].isconst != env[swap_b].isconst) return fail("a swap of pointers of different types");
            if (contains(arrays, swap_t) || contains(scalars, swap_t)) return fail("the swap's helper is used in a nest");
            Var v; if (!swap_decl && (!resolve(swap_t, v) || !v.ptr || !v.dims.empty() || v.ty != env[swap_a].ty)) return fail("the type of `" + swap_t + "`");
        }
        for (auto* l : {&time.first, &time.last}) if (!invariant(*l)) return false;
        for (auto& l : L) if (!invariant(l.first) || !invariant(l.last)) return false;
        if (counter_type(time) == BAD) return false;
        for (auto& l : L) { l.ty = counter_type(l); if (l.ty == BAD) return false; }
        time.ty = counter_type(time);
        // Bounds and subscripts are worked out in whole numbers: arithmetic that wraps at 32 bits is not that,
        // and an unsigned counter that runs down to 0 never stops.
        for (auto& l : L) if (l.ty == U32 || (l.ty == U64 && l.dir < 0)) return fail("an unsigned counter");
        if (time.ty == U32) return fail("an unsigned counter");
        // a counter must not be an array's or a scalar's name (declared in a header it could hide one)
        for (auto& l : L) if (env.count(l.v)) return fail("a counter that hides a variable");
        if (env.count(time.v)) return fail("a counter that hides a variable");
        if (arrays.size() > 12 || scalars.size() > 30) return fail("too many arrays or scalars");
        if (!shapes()) return false;
        bool any_write = false;
        for (auto& a : A) if (a.write) {
            any_write = true;
            if (env[a.a].isconst) return fail("a store to a constant");
            // every element between the smallest and the largest subscript is stored: one counter per position, each once
            std::vector<str> seen;
            for (auto& p : a.subs) {
                int k = 0;
                for (auto& t : p.t) for (auto& x : t.first) if (counter(x)) {
                    if (x == time.v) return fail("stores whose place depends on the step");
                    if (++k > 1 || labs(t.second) != 1 || contains(seen, x)) return fail("stores to `" + a.a + "` that leave gaps");
                    seen.push_back(x);
                }
            }
        }
        if (!any_write) return fail("nothing is stored");
        // The parallel loops of each nest: from the outside in, as long as each loop holds only the next.
        size_t li = 0;
        for (size_t n = 0; n < N.size(); n++) {
            size_t end = li; while (end < L.size() && L[end].t0 < N[n].t1) end++;
            for (size_t l = li; l < end && N[n].band.size() < 3; l++) {
                if (l > li && !(L[l].t0 == inner_start(L[l - 1]) && inner_end(L[l - 1], L[l]))) break;
                str keep = why;
                if (!parallel((int)n, (int)l)) { if (l == li) return false; why = keep; break; }
                N[n].band.push_back((int)l);
            }
            li = end;
        }
        // An array walked afresh at every step (A[t][j] in a loop over j) is copied once per use: a single pass
        // over the data in the clothes of a time loop, which cannot pay.
        for (auto& a : A) {
            bool st = false; size_t in = 0;
            for (auto& p : a.subs) st |= p.has(time.v);
            for (int l : a.loops) { bool h = false; for (auto& p : a.subs) h |= p.has(L[l].v); in += h; }
            if (st && in == a.loops.size()) return fail("a single pass over `" + a.a + "`");
        }
        // everything known at compile time, and too little of it
        double total = 1; bool fixed = time.count().constant();
        if (fixed) total = (double)time.count().value();
        double sum = 0;
        for (auto& w : weights) { double k = w.second; for (int l : chain(w.first)) { Poly c = L[l].count(); if (!c.constant()) fixed = false; else k *= (double)c.value(); } sum += k; }
        if (fixed && total * sum < 2e7) return fail("too little work");
        return true;
    }
    uint32_t inner_start(const Loop& l) const { uint32_t p = l.body0; while (is(p, "{")) p++; return p; }
    bool inner_end(const Loop& out, const Loop& in) const { for (uint32_t p = in.t1; p < out.t1; p++) if (!is(p, "}")) return false; return true; }
    std::vector<int> chain(int l) const { std::vector<int> c; for (int i = 0; i <= l; i++) if (L[i].t0 <= L[l].t0 && L[i].t1 >= L[l].t1) c.push_back(i); return c; }
    bool invariant(const Poly& p) {
        for (auto& t : p.t) for (auto& x : t.first) { if (counter(x)) return fail("bounds that depend on a counter"); int ty = scalar(x); if (ty == BAD) return false; if (is_fp(ty)) return fail("a floating-point bound"); if (ty == U32) return fail("32-bit unsigned arithmetic in a bound"); }
        return true;
    }

    // ---- output ----
    static str L_(double v) { char b[40]; snprintf(b, sizeof b, "%.6g", v); str o = b; if (o.find_first_of(".e") == str::npos) o += ".0"; return o; }
    str range(const Poly& p, const std::vector<int>& loops, bool top) const {             // smallest or largest value
        Poly r;
        for (auto& t : p.t) {
            const Loop* c = nullptr;
            if (t.first.size() == 1) { if (t.first[0] == time.v) c = &time; for (int l : loops) if (L[l].v == t.first[0]) c = &L[l]; }
            if (!c) r.add(t.first, t.second);
            else r = r.plus((t.second > 0) == top ? c->hi() : c->lo(), t.second);
        }
        return r.text();
    }
    static str fold(const char* f, std::vector<str> v) {
        std::sort(v.begin(), v.end()); v.erase(std::unique(v.begin(), v.end()), v.end());
        str o = v[0]; for (size_t i = 1; i < v.size(); i++) o = str(f) + "(" + o + ", " + v[i] + ")";
        return o;
    }
    std::vector<str> iv, fv;     // scalars by kind, in the order the kernels expect

    void kernel(int id, int n) {
        const Nest& N_ = N[n]; str o;
        const size_t nd = N_.band.size(); static const char* const ax[3][3] = {{"x"}, {"y", "x"}, {"z", "y", "x"}}; static const char* const wg[3][3] = {{"256"}, {"4", "64"}, {"2", "2", "64"}};
        o += "extern \"C\" __attribute__((global, amdgpu_flat_work_group_size(256, 256))) void gk" + std::to_string(id) + "_" + std::to_string(n) + "(__gk_args __gka) {\n";
        for (size_t d = 0; d < nd; d++) {
            const str q = std::to_string(d), a = ax[nd - 1][d];
            o += "const long __gk" + q + " = (long)__builtin_amdgcn_workgroup_id_" + a + "() * " + wg[nd - 1][d] + " + __builtin_amdgcn_workitem_id_" + a + "(); if (__gk" + q + " >= __gka.n[" + q + "]) return;\n";
        }
        o += "bool __gknan = false;\n";
        for (size_t i = 0; i < arrays.size(); i++) {
            const Var& v = env[arrays[i]]; str dims;
            for (size_t k = v.ptr ? 0 : 1; k < v.dims.size(); k++) dims += "[" + std::to_string(v.dims[k]) + "]";
            const str el = str("__gk_global ") + cname(v.ty), p = dims.empty() ? el + "* " + arrays[i] : el + " (*" + arrays[i] + ")" + dims, c = dims.empty() ? el + "*" : el + " (*)" + dims;
            o += p + " = (" + c + ")__gka.buf[" + std::to_string(i) + "]; (void)" + arrays[i] + ";\n";
        }
        for (size_t i = 0; i < iv.size(); i++) o += str("const ") + cname(env[iv[i]].ty) + " " + iv[i] + " = (" + cname(env[iv[i]].ty) + ")__gka.iv[" + std::to_string(i) + "]; (void)" + iv[i] + ";\n";
        for (size_t i = 0; i < fv.size(); i++) o += str("const ") + cname(env[fv[i]].ty) + " " + fv[i] + " = (" + cname(env[fv[i]].ty) + ")__gka.fv[" + std::to_string(i) + "]; (void)" + fv[i] + ";\n";
        o += str("const ") + cname(time.ty) + " " + time.v + " = (" + cname(time.ty) + ")__gka.t; (void)" + time.v + ";\n";
        for (size_t d = 0; d < nd; d++) { const Loop& l = L[N_.band[d]]; const str q = std::to_string(d); o += str("const ") + cname(l.ty) + " " + l.v + " = (" + cname(l.ty) + ")(__gka.lo[" + q + "] " + (l.dir > 0 ? "+" : "-") + " __gk" + q + "); (void)" + l.v + ";\n"; }
        // the body of the innermost parallel loop, word for word; counters of inner loops get a declaration
        const Loop& in = L[N_.band.back()];
        o += "{\n";
        for (size_t l = (size_t)N_.band.back() + 1; l < L.size() && L[l].t0 < in.t1; l++) if (!L[l].decl) { bool dup = false; for (size_t m = (size_t)N_.band.back() + 1; m < l; m++) dup |= !L[m].decl && L[m].v == L[l].v; if (!dup) o += str(cname(L[l].ty)) + " " + L[l].v + ";\n"; }
        for (uint32_t p = in.body0; p < in.t1; p++) {
            const sv w = tx(p);
            auto st = store_lhs.end();
            for (auto i = store_lhs.begin(); i != store_lhs.end(); ++i) if (i->second.first == p) st = i;
            if (st != store_lhs.end()) o += "{ ";
            if (T[p].kind == T_ID && (w == "fabs" || w == "fabsf") && is(p + 1, "(")) o += "__builtin_";
            if (T[p].kind == T_ID && (w == "restrict" || w == "register" || w == "static")) {} else o += w;
            o += ' ';
            st = store_lhs.find(p + 1);
            if (st != store_lhs.end()) { const str e = toks(st->second.first, st->second.second); o += "__gknan |= " + e + " != " + e + "; }\n"; }
        }
        o += "}\nif (__gknan) *__gka.nan = 1u;\n}\n";
        kernels += o;
    }

    bool emit(int id) {
        for (auto& n : scalars) (is_fp(env[n].ty) ? fv : iv).push_back(n);
        if (fv.size() > 16) return fail("too many scalars");
        for (size_t n = 0; n < N.size(); n++) kernel(id, (int)n);
        auto tyname = [](int t) { return t == I64 ? str("long: 1, long long: 1") : t == U64 ? str("unsigned long: 1, unsigned long long: 1") : str(cname(t)) + ": 1"; };
        auto typtr = [](int t) { str o; for (const char* c : {"", "const "}) { if (!o.empty()) o += ", "; o += str(c) + cname(t) + "*: 1"; if (t == I64) o += str(", ") + c + "long long*: 1"; if (t == U64) o += str(", ") + c + "unsigned long long*: 1"; } return o; };
        str g;
        auto also = [&](const str& x) { if (!g.empty()) g += " && "; g += x; };
        for (auto& n : arrays) {
            const Var& v = env[n]; str at = "&(" + n + ")", row = n; size_t k = v.dims.size() + v.ptr;
            for (size_t i = 0; i < k; i++) at += "[0]";
            // the rows first: a row that is a pointer must not be taken for an array
            long sz = size_of(v.ty); std::vector<long> want;
            for (size_t i = k; i-- > 1;) { sz *= v.dims[i - (v.ptr ? 1 : 0)]; want.insert(want.begin(), sz); }
            for (long w : want) { row = "(" + row + ")[0]"; also("sizeof(" + row + ") == " + std::to_string(w)); }
            also("_Generic(" + at + ", " + typtr(v.ty) + ", default: 0)");
        }
        for (auto& n : scalars) also("_Generic((" + n + "), " + tyname(env[n].ty) + ", default: 0)");
        std::vector<str> done;
        for (size_t i = 0; i <= L.size(); i++) { const Loop& l = i < L.size() ? L[i] : time; if (!l.decl && !contains(done, l.v)) { done.push_back(l.v); also("_Generic((" + l.v + "), " + tyname(l.ty) + ", default: 0)"); } }
        str o = "{ int __gk_ok = 0; if (" + g + ") { const long __gk_s = " + time.count().text() + ";\n";
        // counts first: everything below relies on every loop running at least once
        str pos_, work, cpu;     // cpu: the same with recurrences, which the CPU cannot vectorise either, counted three times
        for (size_t i = 0; i < L.size(); i++) { o += "const long __gk_n" + std::to_string(i) + " = " + L[i].count().text() + "; "; pos_ += " && __gk_n" + std::to_string(i) + " > 0"; }
        for (auto& w : weights) { str x = L_(w.second); for (int l : chain(w.first)) x += " * (double)__gk_n" + std::to_string(l); work += (work.empty() ? "" : " + ") + x;
            bool seq = false; for (auto& n : N) if (L[w.first].t0 >= n.t0 && L[w.first].t1 <= n.t1) seq = !std::count(n.band.begin(), n.band.end(), w.first);
            cpu += (cpu.empty() ? "" : " + ") + x + (seq ? " * 3.0" : ""); }
        o += "const double __gk_w = " + work + ";\nif (__gk_s >= " + str(swap_a.empty() ? "1" : "2") + pos_ + " && __gk_w * (double)__gk_s >= gpucc_rt_region_min) {\n";
        // the span of every subscript position
        std::vector<str> spans(arrays.size());
        str inside = "1", P, D_, boxes; int nbox = 0;
        for (size_t i = 0; i < arrays.size(); i++) {
            const Shape& sh = shape[arrays[i]]; const str I = std::to_string(i); std::vector<str> los, his;
            // the span copied: from the lowest to the highest element that some access really touches
            for (auto& a : A) if (a.a == arrays[i] || (!swap_a.empty() && ((arrays[i] == swap_a && a.a == swap_b) || (arrays[i] == swap_b && a.a == swap_a)))) {
                if (a.subs.size() != sh.limit.size()) return fail("swapped arrays with different shapes");
                str l = "0L", h = "0L";
                for (size_t d = 0; d < a.subs.size(); d++) { l += " + " + range(a.subs[d], a.loops, false) + " * " + sh.stride[d].text(); h += " + " + range(a.subs[d], a.loops, true) + " * " + sh.stride[d].text(); }
                los.push_back(l); his.push_back(h);
            }
            o += "const long __gk_l" + I + " = " + fold("__gpucc_min", los) + ", __gk_h" + I + " = " + fold("__gpucc_max", his) + ";\n";
            for (size_t d = 0; d < sh.limit.size(); d++) {
                std::vector<str> mn, mx;
                for (auto& a : A) if (a.a == arrays[i] || (!swap_a.empty() && ((arrays[i] == swap_a && a.a == swap_b) || (arrays[i] == swap_b && a.a == swap_a)))) {
                    if (d < a.subs.size()) { mn.push_back(range(a.subs[d], a.loops, false)); mx.push_back(range(a.subs[d], a.loops, true)); }
                }
                const str q = I + "_" + std::to_string(d);
                o += "const long __gk_a" + q + " = " + fold("__gpucc_min", mn) + ", __gk_b" + q + " = " + fold("__gpucc_max", mx) + ";\n";
                if (d > 0) inside += " && __gk_a" + q + " >= 0 && __gk_b" + q + " < " + sh.limit[d].text();
                else if (!sh.limit[0].t.empty()) inside += " && __gk_a" + q + " >= 0 && __gk_b" + q + " < " + sh.limit[0].text();
            }
            const str es = std::to_string(size_of(env[arrays[i]].ty)) + "L"; str at = "&(" + arrays[i] + ")";
            for (size_t k = 0; k < env[arrays[i]].dims.size() + env[arrays[i]].ptr; k++) at += "[0]";
            P += (i ? ", " : "") + str("(void*)") + at;
            D_ += ", __gk_l" + I + " * " + es + ", (__gk_h" + I + " - __gk_l" + I + " + 1L) * " + es;
        }
        if (!swap_a.empty()) {   // the two arrays change places, so they must look alike
            const Shape &x = shape[swap_a], &y = shape[swap_b];
            if (x.limit.size() != y.limit.size()) return fail("swapped arrays with different shapes");
            for (size_t d = 0; d < x.limit.size(); d++) if (!(x.limit[d] == y.limit[d])) return fail("swapped arrays with different shapes");
        }
        for (size_t i = 0; i <= L.size(); i++) {      // comparisons with an unsigned bound: negative values would mean something else
            const Loop& l = i < L.size() ? L[i] : time; bool u = l.ty == U64;
            for (auto* p : {&l.first, &l.last}) for (auto& t : p->t) for (auto& x : t.first) u |= env.count(x) && env[x].ty == U64;
            if (u) inside += " && " + l.lo().text() + " >= 0";
        }
        str K;
        for (auto& n : N) {
            K += ", " + std::to_string(n.band.size()) + "L";
            for (size_t d = 0; d < 3; d++) K += d < n.band.size() ? ", " + L[n.band[d]].first.text() + ", __gk_n" + std::to_string(n.band[d]) : str(", 0L, 1L");
        }
        std::vector<str> seen;
        for (auto& a : A) if (a.write) {
            const Shape& sh = shape[a.a]; const int es = size_of(env[a.a].ty); const size_t k = a.subs.size();
            if (k > 4) return fail("more than four dimensions");
            str off = "0L"; std::vector<str> cnt, str_;
            for (size_t d = 0; d < k; d++) {
                const str lo = range(a.subs[d], a.loops, false), hi = range(a.subs[d], a.loops, true);
                off += " + " + lo + " * " + sh.stride[d].text(); cnt.push_back("(" + hi + " - " + lo + " + 1L)"); str_.push_back(sh.stride[d].text() + " * " + std::to_string(es) + "L");
            }
            str b = ", (" + off + ") * " + std::to_string(es) + "L, " + cnt[k - 1] + " * " + std::to_string(es) + "L";
            for (size_t d = 0; d < 3; d++) b += d + 1 < k ? ", " + cnt[d] + ", " + str_[d] : str(", 1L, 0L");
            for (size_t i = 0; i < arrays.size(); i++) if (arrays[i] == a.a || (!swap_a.empty() && ((arrays[i] == swap_a && a.a == swap_b) || (arrays[i] == swap_b && a.a == swap_a)))) {
                const str r = ", " + std::to_string(i) + "L" + b;
                if (!contains(seen, r)) { seen.push_back(r); boxes += r; nbox++; }
            }
        }
        str IV, FV;
        for (auto& n : iv) IV += ", (long)(" + n + ")";
        for (auto& n : fv) FV += ", (double)(" + n + ")";
        // the estimate: ns of one step on the CPU at its best, and on the GPU. The weights are floating-point operations.
        bool dbl = false; for (auto& n : arrays) dbl |= size_of(env[n].ty) == 8;
        str lat = "0.0";
        for (auto& n : N) for (size_t l = (size_t)n.band.back() + 1; l < L.size() && L[l].t0 < n.t1; l++) lat += " + 500.0 * (double)__gk_n" + std::to_string(l);
        long ia = -1, ib = -1;
        for (size_t i = 0; i < arrays.size(); i++) { if (arrays[i] == swap_a) ia = (long)i; if (arrays[i] == swap_b) ib = (long)i; }
        o += "if (" + inside + ") {\nvoid* const __gk_P[] = {" + P + "};\nconst double __gk_F[] = {(" + cpu + ") * " + (dbl ? "0.035" : "0.0175") + ", __gk_w * " + (dbl ? "0.004" : "0.002") + " + " + lat + FV + "};\n";
        o += "const long __gk_D[] = {" + std::to_string(arrays.size()) + "L, " + std::to_string(N.size()) + "L, " + std::to_string(nbox) + "L, " + std::to_string(iv.size()) + "L, " + std::to_string(fv.size()) + "L, " +
             time.first.text() + ", __gk_s, " + std::to_string(ia) + "L, " + std::to_string(ib) + "L, " + std::to_string(id) + "L" + D_ + K + boxes + IV + "};\n";
        o += "__gk_ok = gpucc_rt_region_p(__gpucc_gk_code, sizeof __gpucc_gk_code, __gk_P, __gk_D, __gk_F) == 0;\n} } } if (__gk_ok) {";
        std::map<str, str> fin; std::vector<str> order;
        for (size_t i = 0; i <= L.size(); i++) { const Loop& l = i < L.size() ? L[i] : time; if (!l.decl) { if (!fin.count(l.v)) order.push_back(l.v); fin[l.v] = l.last.plus(Poly::num(l.dir)).text(); } }
        // the pointers: after an odd number of steps they have changed places
        if (!swap_a.empty()) {
            const str t = str(cname(env[swap_a].ty));
            o += " const long __gk_s = " + time.count().text() + "; void* __gk_x = (void*)" + swap_a + "; void* __gk_y = (void*)" + swap_b + ";";
            o += " if (__gk_s & 1) { " + swap_a + " = __gk_y; " + swap_b + " = __gk_x; }";
            if (!swap_decl) o += " " + swap_t + " = (__gk_s & 1) ? __gk_x : __gk_y;";
        }
        for (auto& v : order) o += " " + v + " = " + fin[v] + ";";
        o += " } else ";
        open = o; close = " }";
        what = "time loop over `" + time.v + "`: " + std::to_string(N.size()) + (N.size() == 1 ? " nest, " : " nests, ") + std::to_string(arrays.size()) + (arrays.size() == 1 ? " array" : " arrays");
        for (auto& n : N) { what += &n == &N[0] ? "; parallel over " : " | "; for (size_t i = 0; i < n.band.size(); i++) what += (i ? "," : "") + L[n.band[i]].v; }
        return true;
    }
};

inline const char* kernel_prologue() {
    return "#define __gk_global __attribute__((address_space(1)))\n"
           "struct __gk_args { __gk_global void* buf[12]; long iv[30]; double fv[16]; long t, lo[3], n[3]; __gk_global unsigned* nan; };\n";
}

// Is there a `for` whose body starts with another `for` and holds none of the characters that no accepted
// loop contains? Spares nearly every file the full pass. Lines that start with # (pragmas) are skipped.
inline bool maybe(sv s) {
    auto idc = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c == '$' || (c >= '0' && c <= '9'); };
    const size_t n = s.size();
    auto skip = [&](size_t i, bool brace) { for (; i < n; i++) { if (s[i] == '#') { while (i < n && s[i] != '\n') i++; } else if (!(s[i] == ' ' || (s[i] >= 9 && s[i] <= 13) || (brace && (s[i] == '{' || s[i] == ';')))) break; } return i; };
    auto word = [&](size_t i) { return i + 3 < n && s.compare(i, 3, "for") == 0 && !idc(s[i + 3]) && (i == 0 || !idc(s[i - 1])); };
    const char* b = s.data();
    for (const char* q = b; (q = (const char*)memmem(q, n - (size_t)(q - b), "for", 3)); q += 3) {
        size_t i = (size_t)(q - b);
        if (!word(i)) continue;
        i = skip(i + 3, false);
        if (i >= n || s[i] != '(') continue;
        int d = 0; const size_t e = std::min(n, i + 512);
        for (; i < e; i++) { if (s[i] == '(') d++; else if (s[i] == ')' && --d == 0) break; }
        if (i >= e) continue;
        const size_t body = i + 1;
        if (!word(skip(body, true))) continue;
        bool fine = true; d = 0;
        for (i = skip(body, false); i < n && i < body + 65536; i++) {
            const char c = s[i];
            if (c == '#') { while (i < n && s[i] != '\n') i++; continue; }
            if (c == '{') d++; else if (c == '}') { if (--d <= 0) break; } else if (c == ';' && d == 0) { bool in = false; for (size_t k = body, p = 0; k < i; k++) { p += s[k] == '('; p -= s[k] == ')'; in = p > 0; } if (!in) break; }
            if (c == '?' || c == '!' || c == '&' || c == '|' || c == '^' || c == '~' || c == '%' || c == '"' || c == '\'' || c == ':' || c == '\\' ||
                (c == '-' && i + 1 < n && s[i + 1] == '>') || (c == 'i' && s.compare(i, 2, "if") == 0 && !idc(s[i - 1]) && !idc(s[i + 2]))) { fine = false; break; }
        }
        if (fine) return true;
    }
    return false;
}

// Rewrite one translation unit; returns the number of time loops wrapped, `out` is set only when > 0.
inline int rewrite(sv src, str& out, const KernelCompiler& cc, std::vector<str>* report = nullptr, gpucc_offload::Options opt = {}) {
    if (!maybe(src) || src.find("FENV_ACCESS") != sv::npos) return 0;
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
    std::vector<gpucc_offload::Match> ms; str kernels; uint32_t fn = 0;
    for (uint32_t i = 0; i < toks.size(); i++) {
        if (toks[i].kind == T_PUNCT && src[toks[i].off] == '{' && depth[i] == 0) fn = i;
        if (toks[i].kind != T_ID || toks[i].len != 3 || depth[i] < 1 || src.compare(toks[i].off, 3, "for") != 0) continue;
        {   // a matrix multiply is the other pass's
            gpucc_offload::Parser mm(src, toks, opt); gpucc_offload::Match m;
            if (mm.match(i, m)) { i = m.t1 - 1; continue; }
        }
        Region r(src, toks, depth, index);
        if (!r.match(i, fn, (int)ms.size())) { if (report && r.looked_like && r.why != "stores whose place depends on the step" && r.why != "too little work" && r.why.compare(0, 13, "a single pass") != 0) report->push_back("time loop at `" + str(src.substr(toks[i].off, 40)) + "...` stays on the CPU: " + r.why); continue; }
        gpucc_offload::Match m; m.t0 = r.t0; m.t1 = r.t1; m.guard_open = r.open; m.guard_close = r.close; m.what = r.what;
        kernels += r.kernels;
        i = r.t1 - 1;
        ms.push_back(m);
    }
    if (ms.empty()) return 0;
    str why; const str code = cc(kernel_prologue() + kernels, why);
    if (code.empty()) { if (report) report->push_back(std::to_string(ms.size()) + " time loop(s) stay on the CPU: " + why); return 0; }
    out.clear();
    out += "__attribute__((weak)) int (*gpucc_rt_region_p)(const void*, long, void* const*, const long*, const double*) = 0; __attribute__((weak)) double gpucc_rt_region_min = 1e300; "
           "static inline long __gpucc_min(long a, long b) { return a < b ? a : b; } static inline long __gpucc_max(long a, long b) { return a > b ? a : b; }\n"
           "static const unsigned long __gpucc_gk_code[] = {";
    for (size_t i = 0; i < code.size(); i += 8) { unsigned long v = 0; memcpy(&v, code.data() + i, std::min<size_t>(8, code.size() - i)); char b[24]; snprintf(b, sizeof b, "%#lx,", v); out += b; }
    out += "};\n";
    size_t at = 0;
    for (auto& m : ms) {
        const size_t b = toks[m.t0].off, e = toks[m.t1 - 1].off + toks[m.t1 - 1].len;
        out.append(src.substr(at, b - at)); out += m.guard_open; out.append(src.substr(b, e - b)); out += m.guard_close;
        at = e;
        if (report) report->push_back(m.what);
    }
    out.append(src.substr(at));
    return (int)ms.size();
}
}  // namespace gpucc_nest
