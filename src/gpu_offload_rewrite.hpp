// GPU offload (on by default for hosted builds): find matrix-multiply loop nests in preprocessed C
// text and wrap each one in a run-time test that hands the multiply to the GPU run-time library
// (runtime/gpucc_offload.c).
//
// This is plain host C++ with no GPU or gpucc dependency: text in, text out. The front end calls it
// between the preprocessor and the lexer (src/frontend.cu), and tests/hip/offload/ builds it into a
// stand-alone filter so that the rewrite can be checked with any C compiler.
//
// A recognised nest
//
//     for (i = 0; i < n; i++) for (j = 0; j < m; j++) for (k = 0; k < p; k++) C[i][j] += A[i][k] * B[k][j];
//
// becomes
//
//     { if (<types are right> && <big enough> && gpucc_rt_mm_p(...) == 0) { i = (n); j = (m); k = (p); }
//       else <the nest, untouched> }
//
// The result must be the loop's bit for bit, so the recogniser keeps track of where the scalars stand
// in the product (floating-point multiplication does not associate) and passes that on; a grouping
// the kernels cannot reproduce is only accepted with Options::relaxed (-ffast-math).
//
// The recogniser only looks at the shape of the nest. Everything that needs types (element type,
// "is this really a two-dimensional array", row length, integer bounds) is written into the test as
// _Generic / sizeof expressions on the program's own variables, so the compiler proper decides it,
// and a nest whose types are wrong keeps running its own loop. The overlap, size and "is there a
// GPU" checks are made by the library at run time. The test goes through a function pointer and a
// limit of which every object carries weak definitions (null, LONG_MAX): an object links and runs
// without the library, and the library's own definitions replace them when it is linked in.
// docs/gpu-offload.md lists the accepted forms.
#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>
#include "../runtime/gpucc_offload_mm.h"

namespace gpucc_offload {

struct Options { bool relaxed = false; };          // relaxed: sums and products may be reordered

struct Tok { uint32_t off, len; uint8_t kind; };   // kind: 0 identifier, 1 number, 2 punctuator, 3 string/char literal
enum { T_ID = 0, T_NUM = 1, T_PUNCT = 2, T_STR = 3 };

inline void lex(std::string_view s, std::vector<Tok>& out) {
    auto idc = [](unsigned char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c == '$' || (c >= '0' && c <= '9'); };
    auto dig = [](unsigned char c) { return c >= '0' && c <= '9'; };
    size_t n = s.size(), i = 0;
    while (i < n) {
        unsigned char c = (unsigned char)s[i];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v' || c == 0) { i++; continue; }
        size_t b = i;
        if (dig(c) || (c == '.' && i + 1 < n && dig((unsigned char)s[i + 1]))) {
            i++;
            while (i < n) {
                unsigned char d = (unsigned char)s[i];
                if ((d == '+' || d == '-') && (s[i - 1] == 'e' || s[i - 1] == 'E' || s[i - 1] == 'p' || s[i - 1] == 'P')) { i++; continue; }
                if (idc(d) || d == '.') { i++; continue; }
                break;
            }
            out.push_back({(uint32_t)b, (uint32_t)(i - b), T_NUM});
        } else if (idc(c)) {
            while (i < n && idc((unsigned char)s[i])) i++;
            out.push_back({(uint32_t)b, (uint32_t)(i - b), T_ID});
        } else if (c == '"' || c == '\'') {
            i++;
            while (i < n && s[i] != (char)c && s[i] != '\n') { if (s[i] == '\\' && i + 1 < n) i++; i++; }
            if (i < n) i++;
            out.push_back({(uint32_t)b, (uint32_t)(i - b), T_STR});
        } else {
            static const char* const p3[] = {"<<=", ">>=", "..."};
            static const char* const p2[] = {"+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "++", "--", "->", "<<", ">>", "<=", ">=", "==", "!=", "&&", "||", "##"};
            size_t l = 1;
            for (const char* p : p3) if (i + 3 <= n && s.compare(i, 3, p) == 0) l = 3;
            if (l == 1) for (const char* p : p2) if (i + 2 <= n && s.compare(i, 2, p) == 0) l = 2;
            i += l;
            out.push_back({(uint32_t)b, (uint32_t)l, T_PUNCT});
        }
    }
}

// ---- the small language of a candidate nest ----
struct Expr {
    enum K { ID, NUM, MUL, ADD, IDX } k;
    int a = -1, b = -1;          // operands (IDX: a = base, b = subscript)
    uint32_t t0 = 0, t1 = 0;     // token range [t0, t1)
};
struct Stmt {
    enum K { FOR, BLOCK, DECL, ASSIGN } k;
    std::vector<int> kids;       // BLOCK: statements; FOR: the body (one entry)
    // FOR
    std::string var, bound;      // counter, and the text of its upper bound
    bool bound_is_num = false, declares = false;
    // DECL
    std::string type, name;
    // DECL: init expression; ASSIGN: lhs op rhs
    int lhs = -1, rhs = -1;
    char op = 0;                 // '=', '+' (+=), '-' (-=), '*' (*=)
    uint32_t t0 = 0, t1 = 0;
};

struct Ref {                     // one use of a matrix element
    std::string name, r, c, ld;  // array, row counter, column counter, row stride text (flat form only)
    bool flat = false;
    bool same(const Ref& o) const { return name == o.name && r == o.r && c == o.c && ld == o.ld && flat == o.flat; }
};
// A product of matrix elements and scalars. The first two members are the bag of factors; the rest
// is how the source groups them. form: where the one scalar part `s` stands.
struct Prod {
    std::vector<Ref> refs; std::vector<std::string> scal;
    enum { NONE, ON_FIRST, ON_SECOND, POST, OTHER } form = NONE;   // OTHER: more than one scalar part
    std::string s;
};

struct Match {
    uint32_t t0, t1;             // token range of the nest's outermost for statement
    std::string guard_open, guard_close;   // text to put before and after it
    std::string what;            // one-line description for -fgpu-offload reports
    std::vector<std::string> names;        // every name the test reads (arrays, bounds, scale factors, counters)
};

class Parser {
public:
    Parser(std::string_view src, const std::vector<Tok>& toks, Options o = {}) : s(src), T(toks), opt(o) {}

    // Try to read a matrix-multiply nest starting at token `at` (a `for`). True: `m` is filled.
    bool match(uint32_t at, Match& m) {
        E.clear(); S.clear(); pos = at;
        int f1 = stmt(0);
        if (f1 < 0 || S[f1].k != Stmt::FOR) return false;
        if (!analyze(f1)) return false;
        m.t0 = at; m.t1 = pos;
        emit(m);
        return true;
    }

private:
    std::string_view s;
    const std::vector<Tok>& T;
    Options opt;
    std::vector<Expr> E;
    std::vector<Stmt> S;
    uint32_t pos = 0;

    std::string_view tx(uint32_t i) const { return i < T.size() ? s.substr(T[i].off, T[i].len) : std::string_view(); }
    bool is(uint32_t i, const char* p) const { return i < T.size() && T[i].kind != T_STR && tx(i) == p; }
    bool eat(const char* p) { if (is(pos, p)) { pos++; return true; } return false; }
    bool is_id(uint32_t i) const { return i < T.size() && T[i].kind == T_ID; }
    static bool keyword(std::string_view v) {
        static const char* const kw[] = {"for", "if", "else", "while", "do", "return", "sizeof", "int", "long", "unsigned", "signed", "short",
            "char", "double", "float", "const", "volatile", "static", "register", "struct", "union", "enum", "goto", "break", "continue",
            "switch", "case", "default", "void", "typedef", "extern", "auto", "restrict", "inline", "_Bool", "_Generic", "__typeof__", "typeof"};
        for (const char* k : kw) if (v == k) return true;
        return false;
    }
    bool is_name(uint32_t i) const { return is_id(i) && !keyword(tx(i)); }
    std::string text(uint32_t t0, uint32_t t1) const {
        return t1 > t0 ? std::string(s.substr(T[t0].off, T[t1 - 1].off + T[t1 - 1].len - T[t0].off)) : std::string();
    }

    // ---- expressions: names, numbers, parentheses, subscripts, * and + only ----
    int mk(Expr::K k, int a, int b, uint32_t t0) { E.push_back({k, a, b, t0, pos}); return (int)E.size() - 1; }
    int primary() {
        uint32_t t0 = pos;
        int e;
        if (eat("(")) { e = add(); if (e < 0 || !eat(")")) return -1; }
        else if (is_name(pos)) { pos++; e = mk(Expr::ID, -1, -1, t0); }
        else if (pos < T.size() && T[pos].kind == T_NUM) { pos++; e = mk(Expr::NUM, -1, -1, t0); }
        else return -1;
        while (eat("[")) {
            int ix = add();
            if (ix < 0 || !eat("]")) return -1;
            e = mk(Expr::IDX, e, ix, t0);
        }
        return e;
    }
    int mul() {
        uint32_t t0 = pos;
        int e = primary();
        while (e >= 0 && is(pos, "*")) { pos++; int r = primary(); if (r < 0) return -1; e = mk(Expr::MUL, e, r, t0); }
        return e;
    }
    int add() {
        uint32_t t0 = pos;
        int e = mul();
        while (e >= 0 && is(pos, "+")) { pos++; int r = mul(); if (r < 0) return -1; e = mk(Expr::ADD, e, r, t0); }
        return e;
    }
    std::string etext(int e) const { return text(E[e].t0, E[e].t1); }
    bool e_is_id(int e, std::string* name = nullptr) const {
        if (e < 0 || E[e].k != Expr::ID) return false;
        if (name) *name = std::string(tx(E[e].t0));   // (parentheses are not part of a node's range)
        return true;
    }
    static bool zero_literal(std::string_view v) {
        std::string z(v);
        char* end = nullptr;
        double d = strtod(z.c_str(), &end);
        if (end == z.c_str() || d != 0.0) return false;
        for (; *end; end++) if (*end != 'f' && *end != 'F' && *end != 'l' && *end != 'L' && *end != 'u' && *end != 'U') return false;
        return true;
    }
    static bool int_literal(std::string_view v) {
        if (v.empty()) return false;
        for (char c : v) if (!((c >= '0' && c <= '9') || c == 'u' || c == 'U' || c == 'l' || c == 'L' || c == 'x' || c == 'X' || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))) return false;
        return v[0] >= '0' && v[0] <= '9';
    }

    // ---- statements ----
    int stmt(int depth) {
        if (depth > 8) return -1;
        Stmt st{};
        st.t0 = pos;
        if (eat("{")) {
            st.k = Stmt::BLOCK;
            while (!is(pos, "}")) {
                if (pos >= T.size()) return -1;
                int c = stmt(depth + 1);
                if (c < 0) return -1;
                st.kids.push_back(c);
            }
            pos++;
        } else if (eat("for")) {
            st.k = Stmt::FOR;
            if (!eat("(")) return -1;
            // init: [int | unsigned [int] | long | unsigned long | <one type name, e.g. size_t>] v = 0
            uint32_t d0 = pos;
            while (is(pos, "int") || is(pos, "unsigned") || is(pos, "long")) pos++;
            std::string ty = text(d0, pos);
            if (pos > d0) {
                bool ok = false;
                for (const char* t : {"int", "unsigned", "unsigned int", "long", "unsigned long", "long int", "unsigned long int"}) ok |= (squeeze(ty) == t);
                if (!ok) return -1;
                st.declares = true;
            } else if (is_name(pos) && is_name(pos + 1)) {
                st.type = std::string(tx(pos++));   // the test checks that it names a plain integer type
                st.declares = true;
            }
            if (!is_name(pos)) return -1;
            st.var = std::string(tx(pos++));
            if (!eat("=") || !(pos < T.size() && T[pos].kind == T_NUM && tx(pos) == "0")) return -1;
            pos++;
            if (!eat(";")) return -1;
            // condition: v < bound, the bound a name or an integer constant
            if (!(is_name(pos) && tx(pos) == st.var)) return -1;
            pos++;
            if (!eat("<")) return -1;
            int b = add();
            std::string bn;
            if (b < 0) return -1;
            if (e_is_id(b, &bn)) st.bound = bn;
            else if (E[b].k == Expr::NUM && int_literal(inner_num(b))) { st.bound = std::string(inner_num(b)); st.bound_is_num = true; }
            else return -1;
            if (!eat(";")) return -1;
            // step: v++, ++v, v += 1, v = v + 1
            bool ok = false;
            if (is_name(pos) && tx(pos) == st.var) {
                if (is(pos + 1, "++")) { pos += 2; ok = true; }
                else if (is(pos + 1, "+=") && tx(pos + 2) == "1") { pos += 3; ok = true; }
                else if (is(pos + 1, "=") && tx(pos + 2) == st.var && is(pos + 3, "+") && tx(pos + 4) == "1") { pos += 5; ok = true; }
            } else if (is(pos, "++") && tx(pos + 1) == st.var) { pos += 2; ok = true; }
            if (!ok || !eat(")")) return -1;
            int body = stmt(depth + 1);
            if (body < 0) return -1;
            st.kids.push_back(body);
        } else if (is(pos, "double") || is(pos, "float") || is(pos, "const") || is(pos, "int") || is(pos, "unsigned") || is(pos, "long")) {
            st.k = Stmt::DECL;
            eat("const");
            if (is(pos, "double") || is(pos, "float")) st.type = std::string(tx(pos++));
            else {
                uint32_t d0 = pos;
                while (is(pos, "int") || is(pos, "unsigned") || is(pos, "long")) pos++;
                st.type = squeeze(text(d0, pos));
                bool ok = false;
                for (const char* t : {"int", "unsigned", "unsigned int", "long", "unsigned long", "long int", "unsigned long int", "long long", "unsigned long long"}) ok |= (st.type == t);
                if (!ok) return -1;
            }
            eat("const");
            if (!is_name(pos)) return -1;
            st.name = std::string(tx(pos++));
            if (!eat("=")) return -1;
            st.rhs = add();
            if (st.rhs < 0 || !eat(";")) return -1;
        } else {
            st.k = Stmt::ASSIGN;
            st.lhs = primary();
            if (st.lhs < 0) return -1;
            if (eat("=")) st.op = '='; else if (eat("+=")) st.op = '+'; else if (eat("-=")) st.op = '-'; else if (eat("*=")) st.op = '*'; else return -1;
            st.rhs = add();
            if (st.rhs < 0 || !eat(";")) return -1;
        }
        st.t1 = pos;
        S.push_back(std::move(st));
        return (int)S.size() - 1;
    }
    static std::string squeeze(const std::string& v) {
        std::string o;
        for (char c : v) {
            bool sp = (c == ' ' || c == '\t' || c == '\n' || c == '\r');
            if (sp) { if (!o.empty() && o.back() != ' ') o += ' '; } else o += c;
        }
        while (!o.empty() && o.back() == ' ') o.pop_back();
        return o;
    }
    std::string_view inner_num(int e) const { return tx(E[e].t0); }

    // ---- analysis ----
    std::vector<std::string> counters;                 // of the three loops on the path, outermost first
    struct Temp { std::string name, type; Prod p; };
    std::vector<Temp> temps;
    std::string acc_name, acc_type;                    // scalar accumulator ("double s = 0;"), if any
    std::vector<std::string> outer_names;              // names the nest reads from outside (for the shadowing check)

    bool is_counter(const std::string& v) const { for (auto& c : counters) if (c == v) return true; return false; }
    bool opened(const std::string& v, int open) const { for (int i = 0; i < open; i++) if (counters[i] == v) return true; return false; }
    const Temp* temp(const std::string& v) const { for (auto& t : temps) if (t.name == v) return &t; return nullptr; }

    // A[r][c], or A[r*ld + c] in any order of the operands; r and c loop counters that are open.
    bool ref(int e, int open, Ref& out) {
        if (E[e].k != Expr::IDX) return false;
        int base = E[e].a, ix = E[e].b;
        std::string r, c, name;
        if (E[base].k == Expr::IDX) {
            if (!e_is_id(E[base].a, &name) || !e_is_id(E[base].b, &r) || !e_is_id(ix, &c)) return false;
            out = Ref{name, r, c, "", false};
        } else {
            if (!e_is_id(base, &name) || E[ix].k != Expr::ADD) return false;
            int x = E[ix].a, y = E[ix].b;
            if (E[x].k != Expr::MUL) std::swap(x, y);
            if (E[x].k != Expr::MUL || !e_is_id(y, &c)) return false;
            int u = E[x].a, v = E[x].b;
            std::string un, vn;
            bool uc = e_is_id(u, &un) && is_counter(un), vc = e_is_id(v, &vn) && is_counter(vn);
            if (uc == vc) return false;
            if (vc) { std::swap(u, v); std::swap(un, vn); }
            // u is the row counter, v the stride: a name from outside the nest or an integer constant
            std::string ld;
            if (e_is_id(v, &ld)) { if (!outer(ld)) return false; }
            else if (E[v].k == Expr::NUM && int_literal(inner_num(v))) ld = std::string(inner_num(v));
            else return false;
            out = Ref{name, un, c, ld, true};
        }
        if (!opened(out.r, open) || !opened(out.c, open) || out.r == out.c) return false;
        return outer(out.name);
    }
    // A name that must mean the same thing before the nest as inside it.
    bool outer(const std::string& v) {
        if (is_counter(v) || temp(v) || v == acc_name) return false;
        outer_names.push_back(v);
        return true;
    }
    // e as a product of matrix elements and outside scalars, temporaries expanded.
    bool prod(int e, int open, Prod& p) {
        switch (E[e].k) {
            case Expr::MUL: {
                Prod x, y;
                if (!prod(E[e].a, open, x) || !prod(E[e].b, open, y)) return false;
                p = times(x, y);
                return true;
            }
            case Expr::IDX: { Ref r; if (!ref(e, open, r)) return false; p.refs.push_back(r); return true; }
            case Expr::NUM: p.scal.push_back(std::string(inner_num(e))); p.s = p.scal[0]; return true;
            case Expr::ID: {
                std::string v;
                e_is_id(e, &v);
                if (const Temp* t = temp(v)) {
                    p = t->p;
                    if (p.refs.empty()) p.s = "(" + t->type + ")(" + p.s + ")";
                    return true;
                }
                if (!outer(v)) return false;
                p.scal.push_back(v);
                p.s = v;
                return true;
            }
            default: return false;
        }
    }
    // The product x * y (which is y * x bit for bit).
    static Prod times(const Prod& x, const Prod& y) {
        Prod p;
        p.refs = x.refs; p.refs.insert(p.refs.end(), y.refs.begin(), y.refs.end());
        p.scal = x.scal; p.scal.insert(p.scal.end(), y.scal.begin(), y.scal.end());
        if (x.refs.empty() && y.refs.empty()) { p.s = "(" + x.s + ") * (" + y.s + ")"; return p; }
        if (x.form == Prod::OTHER || y.form == Prod::OTHER) { p.form = Prod::OTHER; return p; }
        if (x.refs.empty() || y.refs.empty()) {
            const Prod& sc = x.refs.empty() ? x : y; const Prod& el = x.refs.empty() ? y : x;
            p.s = sc.s;
            p.form = el.form != Prod::NONE ? Prod::OTHER : el.refs.size() == 1 ? Prod::ON_FIRST : Prod::POST;
            return p;
        }
        if (x.form == Prod::NONE && y.form == Prod::NONE) return p;
        if (x.refs.size() != 1 || y.refs.size() != 1 || (x.form != Prod::NONE && y.form != Prod::NONE)) { p.form = Prod::OTHER; return p; }
        p.form = x.form != Prod::NONE ? Prod::ON_FIRST : Prod::ON_SECOND;
        p.s = x.form != Prod::NONE ? x.s : y.s;
        return p;
    }
    std::vector<int> body(int f) const {
        int b = S[f].kids[0];
        return S[b].k == Stmt::BLOCK ? S[b].kids : std::vector<int>{b};
    }

    // What the nest computes, filled by analyze().
    Ref C, A, B;
    bool ta = false, tb = false;
    std::string alpha, beta, bp, bq, bz;               // scale factors (as one double) and the three bounds as text
    std::string s_alpha, s_beta;                       // the scalar in the product and the scale of C as the source groups them
    int mode = 0;                                      // GPUCC_MM_*
    bool negative = false;                             // C -= product
    std::vector<std::pair<std::string, std::string>> finals;   // counters declared outside the nest, with their bounds
    std::vector<std::string> pre_counters, bounds_to_check, scalar_types, counter_types;
    std::string order;

    // Scaling statement on C: "C = 0", "C *= b", "C = C * b". Sets beta.
    bool init_stmt(int si, int open, Ref& target) {
        const Stmt& st = S[si];
        if (st.k != Stmt::ASSIGN || !ref(st.lhs, open, target)) return false;
        if (st.op == '=' && E[st.rhs].k == Expr::NUM && zero_literal(inner_num(st.rhs))) { beta = "0"; mode |= GPUCC_MM_CLEAR; return true; }
        Prod p;
        if (st.op == '*') { if (!prod(st.rhs, open, p) || !p.refs.empty()) return false; }
        else if (st.op == '=') { if (!prod(st.rhs, open, p) || p.refs.size() != 1 || !p.refs[0].same(target)) return false; }
        else return false;
        if (p.form == Prod::POST || p.form == Prod::OTHER) { if (!opt.relaxed) return false; }
        beta = join(p.scal); s_beta = p.s;
        if (!p.scal.empty()) mode |= GPUCC_MM_SCALE;
        return true;
    }
    static std::string join(const std::vector<std::string>& v) {
        if (v.empty()) return "1";
        std::string o;
        for (auto& x : v) { if (!o.empty()) o += " * "; o += "(double)(" + x + ")"; }
        return o;
    }
    bool temp_decl(int si, int open) {
        const Stmt& st = S[si];
        if (st.k != Stmt::DECL || temp(st.name) || is_counter(st.name) || st.name == acc_name) return false;
        Temp t{st.name, st.type, {}};
        if (!prod(st.rhs, open, t.p)) return false;
        temps.push_back(t);
        scalar_types.push_back(st.type);
        return true;
    }

    bool analyze(int f1) {
        counters.clear(); temps.clear(); acc_name.clear(); acc_type.clear(); outer_names.clear();
        finals.clear(); pre_counters.clear(); bounds_to_check.clear(); scalar_types.clear(); counter_types.clear();
        alpha.clear(); beta = "1"; s_alpha.clear(); s_beta.clear(); mode = 0; negative = false;
        // The path of three loops: the last statement of each of the two outer bodies is the next loop
        // (after it only the accumulator's store may follow).
        std::vector<int> b1 = body(f1);
        int f2 = -1, f3 = -1, fi = -1;      // fi: a separate loop that scales one row or column of C
        size_t i2 = 0, i3 = 0;
        for (size_t i = 0; i < b1.size(); i++) if (S[b1[i]].k == Stmt::FOR) { if (f2 >= 0) { if (fi >= 0) return false; fi = f2; } f2 = b1[i]; i2 = i; }
        if (f2 < 0 || i2 + 1 != b1.size()) return false;
        std::vector<int> b2 = body(f2);
        for (size_t i = 0; i < b2.size(); i++) if (S[b2[i]].k == Stmt::FOR) { if (f3 >= 0) return false; f3 = b2[i]; i3 = i; }
        if (f3 < 0) return false;
        std::vector<int> b3 = body(f3);
        counters = {S[f1].var, S[f2].var, S[f3].var};
        if (counters[0] == counters[1] || counters[0] == counters[2] || counters[1] == counters[2]) return false;
        if (fi >= 0 && S[fi].var == counters[0]) return false;

        // Level 1: temporaries, then possibly the scaling loop, then loop 2.
        int init_si = -1, init_open = 0;
        for (size_t i = 0; i < i2; i++) {
            int si = b1[i];
            if (si == fi) {
                std::vector<int> bi = body(fi);
                if (bi.size() != 1) return false;
                init_si = bi[0];
            } else if (!temp_decl(si, 1)) return false;
        }
        // Level 2: temporaries, the accumulator, a scaling statement; loop 3; the accumulator's store.
        int store_si = -1;
        for (size_t i = 0; i < b2.size(); i++) {
            int si = b2[i];
            if (i == i3) continue;
            const Stmt& st = S[si];
            if (i > i3) { if (store_si >= 0 || acc_name.empty() || st.k != Stmt::ASSIGN) return false; store_si = si; continue; }
            if (st.k == Stmt::DECL && E[st.rhs].k == Expr::NUM && zero_literal(inner_num(st.rhs))) {
                if (!acc_name.empty() || temp(st.name) || is_counter(st.name)) return false;
                acc_name = st.name; acc_type = st.type; scalar_types.push_back(st.type);
            } else if (st.k == Stmt::DECL) { if (!temp_decl(si, 2)) return false; }
            else if (st.k == Stmt::ASSIGN) { if (init_si >= 0) return false; init_si = si; init_open = 2; }
            else return false;
        }
        if (!acc_name.empty() && store_si < 0) return false;
        // Level 3: temporaries, then the one statement that accumulates.
        if (b3.empty()) return false;
        for (size_t i = 0; i + 1 < b3.size(); i++) if (!temp_decl(b3[i], 3)) return false;
        const Stmt& acc = S[b3.back()];
        if (acc.k != Stmt::ASSIGN) return false;

        // The accumulation: X += P, or X = X + P, or X = P + X; X the element of C or the accumulator.
        Prod P;
        std::string lhs_name;
        bool lhs_acc = e_is_id(acc.lhs, &lhs_name) && !acc_name.empty() && lhs_name == acc_name;
        if (!lhs_acc && !ref(acc.lhs, 3, C)) return false;
        auto same_as_lhs = [&](int e) {
            std::string v;
            if (lhs_acc) return e_is_id(e, &v) && v == acc_name;
            Ref r;
            return E[e].k == Expr::IDX && ref(e, 3, r) && r.same(C);
        };
        if (acc.op == '+' || acc.op == '-') { if (!prod(acc.rhs, 3, P)) return false; negative = acc.op == '-'; }
        else if (acc.op == '=' && E[acc.rhs].k == Expr::ADD) {
            int x = E[acc.rhs].a, y = E[acc.rhs].b;
            if (same_as_lhs(x)) { if (!prod(y, 3, P)) return false; }
            else if (same_as_lhs(y)) { if (!prod(x, 3, P)) return false; }
            else return false;
        } else return false;
        if (lhs_acc) {
            // "C[p][q] = s;" after loop 3 (the old C is replaced) or "C[p][q] += s;"
            const Stmt& st = S[store_si];
            std::string v;
            if (!ref(st.lhs, 2, C) || !e_is_id(st.rhs, &v) || v != acc_name) return false;
            mode |= GPUCC_MM_ACC;
            if (st.op == '=') { beta = "0"; mode |= GPUCC_MM_CLEAR; } else if (st.op != '+') return false;
            if (init_si >= 0) return false;
        } else if (!acc_name.empty()) return false;

        // Roles: C[p][q], one factor over (p, z), the other over (q, z).
        const std::string& p = C.r; const std::string& q = C.c;
        std::string z;
        for (auto& c : counters) if (c != p && c != q) z = c;
        if (z.empty() || !is_counter(p) || !is_counter(q)) return false;
        if (P.refs.size() != 2) return false;
        bool gotA = false, gotB = false;
        for (const Ref& r : P.refs) {
            if (r.name == C.name) return false;
            bool hasp = (r.r == p || r.c == p), hasq = (r.r == q || r.c == q), hasz = (r.r == z || r.c == z);
            if (!hasz || hasp == hasq) return false;
            if (hasp) { if (gotA) return false; gotA = true; A = r; ta = (r.r == z); }
            else      { if (gotB) return false; gotB = true; B = r; tb = (r.r == q); }
        }
        if (!gotA || !gotB) return false;
        alpha = join(P.scal);
        s_alpha = P.s;
        // c - p is c + (-p) bit for bit, and the sign can go to any factor
        if (negative) { alpha = "-(" + alpha + ")"; if (P.form == Prod::NONE) { P.form = Prod::ON_FIRST; s_alpha = "1"; } }
        const bool first_is_a = P.refs[0].name == A.name && P.refs[0].same(A);
        switch (P.form) {
            case Prod::NONE: break;
            case Prod::ON_FIRST: mode |= (first_is_a ? GPUCC_MM_SA : GPUCC_MM_SB) << GPUCC_MM_FORM_SHIFT; break;
            case Prod::ON_SECOND: mode |= (first_is_a ? GPUCC_MM_SB : GPUCC_MM_SA) << GPUCC_MM_FORM_SHIFT; break;
            case Prod::POST: mode |= GPUCC_MM_POST << GPUCC_MM_FORM_SHIFT; break;
            default: if (!opt.relaxed) return false; mode |= GPUCC_MM_ANYFORM;
        }
        if (opt.relaxed) mode |= GPUCC_MM_RELAXED;

        // The scaling statement must run once for every element of C, before that element's first
        // accumulation: directly in loop 2 with loop 3 running over z, or as its own loop over the
        // second index of C inside the loop over the first.
        if (init_si >= 0) {
            Ref t;
            if (init_open == 2) {
                if (counters[2] != z) return false;
                if (!init_stmt(init_si, 2, t) || !t.same(C)) return false;
            } else {
                const std::string& w = S[fi].var;
                if (counters[0] != p && counters[0] != q) return false;
                if (w != (counters[0] == p ? q : p)) return false;
                // analyse it with the scaling loop standing in for loop 2
                std::vector<std::string> keep = counters;
                counters = {keep[0], w, z};
                bool ok = init_stmt(init_si, 2, t);
                counters = keep;
                if (!ok || !t.same(C)) return false;
                int fw = (S[f2].var == w) ? f2 : f3;
                if (S[fi].bound != S[fw].bound) return false;
                if (!S[fi].declares) { pre_counters.push_back(w); if (S[fw].declares) finals.push_back({w, S[fw].bound}); }
            }
        } else if (fi >= 0) return false;
        if (!acc_name.empty() && counters[2] != z) return false;

        // Bounds: names from outside the nest (not counters, temporaries) or constants.
        for (int f : {f1, f2, f3}) {
            const Stmt& st = S[f];
            if (!st.bound_is_num) { if (!outer(st.bound)) return false; bounds_to_check.push_back(st.bound); }
            if (!st.declares) { pre_counters.push_back(st.var); finals.push_back({st.var, st.bound}); }
            if (st.var == p) bp = st.bound; else if (st.var == q) bq = st.bound; else bz = st.bound;
        }
        for (const Ref* r : {&C, &A, &B}) if (r->flat && !int_literal(r->ld)) bounds_to_check.push_back(r->ld);
        // No name declared inside the nest may hide one that the test reads outside it.
        for (auto& o : outer_names) {
            if (o == acc_name || temp(o)) return false;
            for (int f : {f1, f2, f3}) if (S[f].declares && S[f].var == o) return false;
            if (fi >= 0 && S[fi].declares && S[fi].var == o) return false;
        }
        for (int f : {f1, f2, f3, fi}) if (f >= 0 && !S[f].type.empty()) counter_types.push_back(S[f].type);
        order = counters[0] + "," + counters[1] + "," + counters[2];
        return true;
    }

    // ---- the test, as C text ----
    static std::vector<std::string> uniq(const std::vector<std::string>& v) {
        std::vector<std::string> o;
        for (auto& x : v) { bool seen = false; for (auto& y : o) seen |= (x == y); if (!seen) o.push_back(x); }
        return o;
    }
    static std::string elem0(const Ref& r) { return r.flat ? "&(" + r.name + ")[0]" : "&(" + r.name + ")[0][0]"; }
    static std::string stride(const Ref& r) {
        return r.flat ? "(long)(" + r.ld + ")" : "(long)(sizeof((" + r.name + ")[0]) / sizeof((" + r.name + ")[0][0]))";
    }
    void emit(Match& m) const {
        const char* INTS = "int: 1, unsigned int: 1, long: 1, unsigned long: 1, long long: 1, unsigned long long: 1, default: 0";
        const std::string I4 = "int*: 3, unsigned int*: 3", I8 = "long*: 4, unsigned long*: 4, long long*: 4, unsigned long long*: 4";
        const std::string CI = "const int*: 3, const unsigned int*: 3, const long*: 4, const unsigned long*: 4, const long long*: 4, const unsigned long long*: 4";
        std::string tc = "_Generic(" + elem0(C) + ", double*: 2, float*: 1, " + I4 + ", " + I8 + ", default: 0)";
        std::string g = "(" + tc + ") != 0";
        for (const Ref* r : {&A, &B})
            g += " && _Generic(" + elem0(*r) + ", double*: 2, const double*: 2, float*: 1, const float*: 1, " + I4 + ", " + I8 + ", " + CI + ", default: -1) == (" + tc + ")";
        // X[i][j] must be an array of arrays (or a pointer to rows), not an array of row pointers
        for (const Ref* r : {&C, &A, &B})
            if (!r->flat)
                for (const char* t : {"double*", "const double*", "float*", "const float*", "int*", "const int*", "unsigned*", "const unsigned*", "long*", "const long*",
                                      "unsigned long*", "const unsigned long*", "long long*", "const long long*", "unsigned long long*", "const unsigned long long*"})
                    g += " && !__builtin_types_compatible_p(__typeof__((" + r->name + ")[0]), " + t + ")";
        for (auto& t : uniq(scalar_types)) g += " && _Generic(" + elem0(C) + ", " + t + "*: 1, default: 0)";
        for (auto& v : uniq(pre_counters)) g += " && _Generic((" + v + "), " + INTS + ")";
        for (auto& t : uniq(counter_types)) g += " && _Generic((" + t + ")0, " + INTS + ")";
        for (auto& v : uniq(bounds_to_check)) g += " && _Generic((" + v + ") + 0, " + INTS + ")";
        g += " && ((long)(" + bp + ") >= gpucc_rt_gemm_min_dim || (long)(" + bq + ") >= gpucc_rt_gemm_min_dim || (long)(" + bz + ") >= gpucc_rt_gemm_min_dim)";
        // A scalar must not widen the arithmetic (float elements times a double), nor be floating point
        // among integers. It reaches the library converted the way the loop converts it.
        auto scalar_ok = [&](const std::string& v) {
            const std::string fp = opt.relaxed ? "(" + tc + ") <= 2" : "(" + tc + ") == 2";
            return " && _Generic((" + v + "), double: " + fp + ", float: (" + tc + ") <= 2, " + INTS + ")";
        };
        auto as_fp = [&](const std::string& v) { return "((" + tc + ") == 1 ? (double)(float)(" + v + ") : (double)(" + v + "))"; };
        auto as_int = [&](const std::string& v) { return "(long)_Generic((" + v + "), double: 0, float: 0, default: (" + v + "))"; };
        const bool any = (mode & GPUCC_MM_ANYFORM) != 0, sa = any || !s_alpha.empty(), sb = (mode & GPUCC_MM_SCALE) != 0;
        const std::string neg = negative ? "-" : "";
        if (!any && sa) g += scalar_ok(s_alpha);
        if (any) g += " && (" + tc + ") <= 2";
        if (sb && !s_beta.empty()) g += scalar_ok(s_beta);
        g += " && gpucc_rt_mm_p(" + tc + ", " + (ta ? "1" : "0") + ", " + (tb ? "1" : "0") + ", " + std::to_string(mode) + ", (long)(" + bp + "), (long)(" + bq + "), (long)(" + bz + "), " +
             (any ? alpha : sa ? neg + as_fp(s_alpha) : "1.0") + ", " + (!any && sa ? neg + as_int(s_alpha) : "1L") +
             ", (const void*)" + elem0(A) + ", " + stride(A) + ", (const void*)" + elem0(B) + ", " + stride(B) + ", " +
             (sb ? as_fp(s_beta) : "1.0") + ", " + (sb ? as_int(s_beta) : "1L") + ", (void*)" + elem0(C) + ", " + stride(C) + ") == 0";
        std::string fin;
        for (auto& f : finals) fin += " " + f.first + " = (" + f.second + ");";
        m.names = uniq(outer_names);
        for (auto& t : counter_types) m.names.push_back(t);
        for (auto& v : pre_counters) m.names.push_back(v);
        m.guard_open = "{ if (" + g + ") {" + fin + " } else ";
        m.guard_close = " }";
        auto el = [](const Ref& r) { return r.name + (r.flat ? "[" + r.r + "*" + r.ld + "+" + r.c + "]" : "[" + r.r + "][" + r.c + "]"); };
        m.what = "matrix multiply, loops " + order.substr(0, order.size()) + ": " + el(C) + " = " +
                 (beta == "1" ? el(C) + " + " : beta == "0" ? "" : "beta * " + el(C) + " + ") + (alpha == "1" ? "" : negative ? "-alpha * " : "alpha * ") +
                 "sum(" + el(A) + " * " + el(B) + ")";
    }
};

// gpucc's _Generic does not tell "volatile double*" from "double*", so the test in the rewritten text
// cannot refuse volatile (or _Atomic) operands, whose every access the loop must really make. This
// does it from the text instead, erring on the side of refusing: a nest is dropped when any
// declaration or statement that mentions one of its names also mentions volatile, _Atomic, typeof,
// or a typedef name whose definition involves one of those.
inline void drop_qualified(std::string_view src, const std::vector<Tok>& toks, std::vector<Match>& ms) {
    auto tx = [&](uint32_t i) { return src.substr(toks[i].off, toks[i].len); };
    auto qual = [&](uint32_t i) {
        if (toks[i].kind != T_ID) return false;
        std::string_view v = tx(i);
        return v == "volatile" || v == "_Atomic" || v == "__volatile__" || v == "__volatile";
    };
    auto typeof_ = [&](uint32_t i) {
        if (toks[i].kind != T_ID) return false;
        std::string_view v = tx(i);
        return v == "typeof" || v == "__typeof__" || v == "__typeof" || v == "typeof_unqual" || v == "__auto_type";
    };
    bool any = false;
    for (uint32_t i = 0; i < toks.size() && !any; i++) any = qual(i);
    if (!any) return;
    std::unordered_set<std::string_view> tainted;
    auto bad = [&](uint32_t i) { return qual(i) || typeof_(i) || (toks[i].kind == T_ID && tainted.count(tx(i))); };
    for (uint32_t i = 0; i < toks.size(); i++) {
        if (toks[i].kind != T_ID || tx(i) != "typedef") continue;
        uint32_t j = i + 1;
        int depth = 0;
        bool q = false;
        for (; j < toks.size(); j++) {
            if (toks[j].kind == T_PUNCT) {
                char c = src[toks[j].off];
                if (c == '{') depth++; else if (c == '}') depth--; else if (c == ';' && depth <= 0) break;
            }
            q |= bad(j);
        }
        if (q)
            for (uint32_t t = i + 1; t + 1 <= j && t + 1 < toks.size(); t++)
                if (toks[t].kind == T_ID && toks[t + 1].kind == T_PUNCT) {
                    char c = src[toks[t + 1].off];
                    if (c == ';' || c == ',' || c == '[' || c == ')') tainted.insert(tx(t));
                }
        i = j;
    }
    std::vector<Match> keep;
    for (Match& m : ms) {
        bool drop = false;
        for (uint32_t i = 0; i < toks.size() && !drop; i++) {
            if (toks[i].kind != T_ID) continue;
            bool mine = false;
            for (auto& n : m.names) if (tx(i) == n) { mine = true; break; }
            if (!mine) continue;
            for (uint32_t y = i; y-- > 0;) {
                if (toks[y].kind == T_PUNCT) { char c = src[toks[y].off]; if (c == ';' || c == '{' || c == '}') break; }
                if (bad(y)) { drop = true; break; }
            }
        }
        if (!drop) keep.push_back(std::move(m));
    }
    ms.swap(keep);
}

// Declarations the rewritten text needs, put at the start of the translation unit.
inline const char* prologue() {
    return "__attribute__((weak)) int (*gpucc_rt_mm_p)(int, int, int, int, long, long, long, double, long, const void*, long, const void*, long, double, long, void*, long) = 0; "
           "__attribute__((weak)) long gpucc_rt_gemm_min_dim = 0x7fffffffffffffffL; ";
}

// Cheap test that spares nearly every input the full pass: is there a `for` with two more `for`
// inside the few hundred characters a multiply nest takes, and does the nest there match?
inline bool maybe(std::string_view src, Options opt) {
    auto idc = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c == '$' || (c >= '0' && c <= '9'); };
    size_t p[2] = {std::string_view::npos, std::string_view::npos};    // the two `for` before this one
    enum { GAP = 1024, WINDOW = 8192 };
    std::vector<Tok> toks;
    const char* b = src.data(); const char* end = b + src.size();
    for (const char* q = b; (q = (const char*)memmem(q, (size_t)(end - q), "for", 3)) != nullptr; q += 3) {
        size_t at = (size_t)(q - b);
        if ((at && idc(src[at - 1])) || at + 3 >= src.size() || idc(src[at + 3])) continue;
        // characters that no nest the parser reads can contain between its first and third `for`
        if (p[0] != std::string_view::npos && at - p[1] < GAP && p[1] - p[0] < GAP &&
            src.substr(p[0], at - p[0]).find_first_of("?!&|^~%/'\":>#\\,") == std::string_view::npos) {
            toks.clear();
            lex(src.substr(p[0], WINDOW), toks);
            Parser ps(src.substr(p[0], WINDOW), toks, opt);
            Match m;
            if (ps.match(0, m)) return true;
        }
        p[0] = p[1]; p[1] = at;
    }
    return false;
}

// Rewrite one translation unit. Returns the number of nests wrapped; `out` is set only when > 0.
// `report`, when given, receives one line per nest.
inline int rewrite(std::string_view src, std::string& out, std::vector<std::string>* report = nullptr, Options opt = {}) {
    if (!maybe(src, opt)) return 0;
    // the program looks at the floating-point environment (flags raised by the loop, for one)
    if (src.find("FENV_ACCESS") != std::string_view::npos) return 0;
    std::vector<Tok> toks;
    lex(src, toks);
    std::vector<Match> ms;
    Parser ps(src, toks, opt);
    int depth = 0;
    for (uint32_t i = 0; i < toks.size(); i++) {
        if (toks[i].kind == T_PUNCT) { char c = src[toks[i].off]; if (c == '{') depth++; else if (c == '}') depth--; continue; }
        if (toks[i].kind != T_ID || toks[i].len != 3 || depth < 1 || src.compare(toks[i].off, 3, "for") != 0) continue;
        Match m;
        if (!ps.match(i, m)) continue;
        ms.push_back(m);
        i = m.t1 - 1;    // the nest is balanced, so the brace depth is unchanged
    }
    if (!ms.empty()) drop_qualified(src, toks, ms);
    if (ms.empty()) return 0;
    out.clear();
    out.reserve(src.size() + ms.size() * 2048 + 256);
    out += prologue();
    size_t at = 0;
    for (const Match& m : ms) {
        size_t b = toks[m.t0].off, e = toks[m.t1 - 1].off + toks[m.t1 - 1].len;
        out.append(src.substr(at, b - at));
        out += m.guard_open;
        out.append(src.substr(b, e - b));
        out += m.guard_close;
        at = e;
        if (report) report->push_back(m.what);
    }
    out.append(src.substr(at));
    return (int)ms.size();
}

} // namespace gpucc_offload
