// gpu_range_cut.hpp: questions about a loop's counter asked only where the answer changes (docs/rangecut.md).
//
//     for (j = 0; j < n; j++) { k = j - r; if (k < 0) k = 0; if (k >= n) k = n - 1; s += a[k]; }        edges: few steps at either end
//     while (n > 0) { if (n >= 1) ..  if (n >= 2) ..  if (n >= 3) ..  n -= 3; }                         groups: only the last one is not full
//
// A comparison of values that are linear in what moves by a fixed amount per pass is true in one stretch of the passes and false in the rest. For each such
// comparison one answer is assumed, the one of the long stretch, and written down as a guard `g >= 0` over the values at the START of a pass. The loop
// becomes: the original while the guards do not hold yet, a copy without the questions while they hold, the original for the rest.
//
// Why it is right: the copy is the original body with comparisons replaced by what they give whenever the guard is true at the start of the pass, and it only runs
// then. Nothing is assumed about how the counter moves except that the guards, once true, stay true up to the computed end (linear, a fixed step, no wrapping:
// tested). Statements, their order and the accesses to memory are those of the original.
//
// Values are followed through the body by walk(): locals whose address is never taken, as linear forms of the values at the start of the pass, of names that
// do not change in the loop, and of counters of inner loops, which run over a known range (the guard then holds for the whole range). Arithmetic in C's types: a form is
// the exact value, or the value modulo 2^32 or 2^64; where the exact one is needed, the range becomes a guard as well. So `(unsigned)(i - 1) < n` works.
//
// Host code, text in and out, in front of the vectoriser. Types and registers are tested again by the compiler (`__builtin_types_compatible_p`, VI_ISREG).
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "gpu_vec_rewrite.hpp"     // the tokenizer and the kinds of types

namespace gpucc_cut {
using namespace gpucc_vec;
typedef std::string_view sv;

struct Options {
    uint32_t max_toks = 1000;     // largest loop that is copied
    uint32_t max_fn = 5000;       // largest function looked at: in an interpreter's main loop the new names cost more in registers than a question does (Lua +0.4% instructions)
    bool edges = true, groups = true, still = true;
    bool sums = true;           // places in new memory that a loop adds to (behind the cuts)
    int round = 0;
    const std::map<std::string, int>* only = nullptr;          // look at these functions alone: 2 everything, 1 sums
};

enum NK : uint8_t { N_ID, N_NUM, N_STR, N_CALL, N_INDEX, N_MEMBER, N_DEREF, N_ADDR, N_UN, N_BIN, N_LOGIC, N_COND, N_ASSIGN, N_INC, N_COMMA, N_CAST, N_SIZE };
struct Node { NK k; uint32_t b, e, op; int sym; std::vector<int> ch; Kind ck; };     // tokens [b, e), parentheses included; op: the operator; ck: the type of a cast
enum SK : uint8_t { S_BLOCK, S_EXPR, S_DECL, S_IF, S_FOR, S_WHILE, S_DO, S_SWITCH, S_CASE, S_LABEL, S_RETURN, S_BREAK, S_CONTINUE, S_GOTO, S_EMPTY, S_ODD };
struct Stmt { SK k = S_EMPTY; uint32_t b = 0, e = 0; std::vector<Stmt> sub; int x = -1, step = -1, init = -1; std::vector<std::pair<int, int>> dec; bool stat = false; };
struct Var { sv name; Kind k; bool bad, param; uint32_t at; Kind to = K_NONE; bool array = false; };     // bad: not a plain automatic integer; to: an automatic pointer to this kind, or an array of it

struct Form { std::map<int, long> c; long k = 0; bool big = false; };      // sum of c[s] * s + k
struct Val { bool ok = false; Form f; Kind k = K_NONE; int need = 0; std::vector<Form> ob; };      // need: f is the value only if f >= the type's minimum (1), <= its maximum (2); ob: forms that must be >= 0
struct Sm { enum { INV, START, INNER } t; std::string text; Kind k; int var; Form lo, hi; std::vector<Form> ob; std::vector<int> vars; };
typedef std::map<int, Val> Env;

class Pass {
public:
    Pass(sv src, const Options& o, std::vector<Tok>* toks) : s(src), opt(o) { if (toks && !toks->empty()) T.swap(*toks); else { T.reserve(src.size() / 4); lex(src, T); } }
    std::vector<Tok> T;

    int run(std::string& out, std::vector<std::string>* rep) {
        report = rep; n = (uint32_t)T.size();
        T.push_back({(uint32_t)s.size(), 0, T_PUNCT, 0}); T.push_back({(uint32_t)s.size(), 0, T_PUNCT, 0}); T.push_back({(uint32_t)s.size(), 0, T_PUNCT, 0});
        match(); file_scope();
        T.resize(n);
        if (cuts.empty()) return 0;
        if (nstill) std::stable_sort(cuts.begin(), cuts.end(), [](const Piece& a, const Piece& b) { return a.b < b.b; });
        out.clear(); size_t at = 0;
        for (auto& c : cuts) { out.append(s.substr(at, c.b - at)); out += c.text; at = c.e; }
        out.append(s.substr(at));
        return (int)cuts.size();
    }

private:
    struct Bad {};
    struct Piece { size_t b, e; std::string text; };
    struct FnInfo { uint32_t size; bool calls, loop; };
    sv s; Options opt; uint32_t n = 0; std::vector<std::string>* report = nullptr;
    std::vector<uint32_t> mt; std::vector<Piece> cuts; int serial = 0, nstill = 0;
public:
    int stills() const { return nstill; }
    std::map<std::string, int> left_;          // functions for the run after this one (see Options::only)

private:

    std::unordered_map<sv, Kind> tds; std::unordered_set<sv> enums; std::unordered_map<sv, FnInfo> fns;
    // ---- one function ----
    std::string fn; std::vector<Node> N; std::vector<Var> V; std::vector<std::unordered_map<sv, int>> sc; std::set<int> taken;
    std::vector<Sm> Y; std::map<std::string, int> ykey;

    sv tx(uint32_t i) const { return s.substr(T[i].off, T[i].len); }
    bool is(uint32_t i, const char* p) const { return T[i].c0 == p[0] && T[i].kind != T_STR && tx(i) == p; }
    std::string text(uint32_t b, uint32_t e) const { return b < e ? std::string(s.substr(T[b].off, T[e - 1].off + T[e - 1].len - T[b].off)) : std::string(); }
    bool punct(uint32_t i, char c) const { return T[i].kind == T_PUNCT && T[i].len == 1 && T[i].c0 == c; }

    void match() {
        mt.assign(n + 3, 0); std::vector<uint32_t> st;
        for (uint32_t i = 0; i < n; i++) {
            if (T[i].kind != T_PUNCT || T[i].len != 1) continue;
            const char c = T[i].c0;
            if (c == '(' || c == '[' || c == '{') st.push_back(i);
            else if ((c == ')' || c == ']' || c == '}') && !st.empty()) { mt[i] = st.back(); mt[st.back()] = i; st.pop_back(); }
        }
    }
    uint32_t close(uint32_t i) const { if (!mt[i]) throw Bad(); return mt[i]; }

    static bool in(sv x, std::initializer_list<const char*> l) { for (auto p : l) if (x == p) return true; return false; }
    static bool reserved(sv x) {
        static const std::unordered_set<sv> k = {"if", "else", "for", "while", "do", "switch", "case", "default", "return", "break", "continue", "goto", "sizeof", "_Alignof", "__alignof__", "_Generic", "asm", "__asm__", "__asm",
            "typeof", "__typeof__", "__typeof", "__attribute__", "__attribute", "__extension__", "static", "extern", "typedef", "register", "auto", "inline", "__inline", "__inline__", "const", "__const", "__const__", "volatile", "__volatile__", "__volatile",
            "restrict", "__restrict", "__restrict__", "struct", "union", "enum", "void", "char", "short", "int", "long", "float", "double", "signed", "__signed__", "__signed", "unsigned", "_Bool", "_Complex", "__complex__", "__int128", "_Atomic", "__thread", "_Thread_local",
            "_Static_assert", "_Alignas", "_Noreturn", "__auto_type", "__label__", "__real__", "__imag__"};
        return k.count(x) != 0;
    }
    static bool type_word(sv x) {
        static const std::unordered_set<sv> k = {"static", "extern", "typedef", "register", "auto", "const", "__const", "__const__", "volatile", "__volatile__", "__volatile", "struct", "union", "enum", "void", "char", "short", "int", "long", "float", "double",
            "signed", "__signed__", "__signed", "unsigned", "_Bool", "_Complex", "__complex__", "__int128", "_Atomic", "__thread", "_Thread_local", "typeof", "__typeof__", "__typeof", "__attribute__", "__extension__", "_Alignas", "__auto_type", "inline", "__inline", "__inline__"};
        return k.count(x) != 0;
    }
    int local(sv x) const { for (size_t k = sc.size(); k-- > 0;) { auto f = sc[k].find(x); if (f != sc[k].end()) return f->second; } return -1; }
    bool type_at(uint32_t i) const { if (T[i].kind != T_ID) return false; const sv x = tx(i); return type_word(x) || (tds.count(x) && local(x) < 0); }

    struct Specs { Kind k = K_NONE, e = K_NONE; bool td = false, stat = false, odd = false, any = false; };
    Specs specs(uint32_t& i) const {
        Specs r; int u = 0, g = 0, l = 0, sh = 0, ch = 0, in_ = 0, other = 0, fl = 0, n0 = 0; Kind tk = K_NONE; bool named = false;
        for (; i < n && T[i].kind == T_ID; i++) {
            const sv x = tx(i);
            if (x == "typedef") r.td = true;
            else if (x == "static" || x == "extern") r.stat = true;
            else if (in(x, {"volatile", "__volatile__", "__volatile", "_Atomic", "__thread", "_Thread_local"})) r.odd = true;
            else if (in(x, {"const", "__const", "__const__", "register", "auto", "__extension__", "inline", "__inline", "__inline__", "restrict", "__restrict", "__restrict__", "_Noreturn"})) {}
            else if (x == "__attribute__" || x == "_Alignas") { i = close(i + 1); r.odd = true; }
            else if (in(x, {"typeof", "__typeof__", "__typeof"})) { i = close(i + 1); other = 1; named = true; }
            else if (x == "struct" || x == "union" || x == "enum") { other = 1; named = true; while (is(i + 1, "__attribute__")) i = close(i + 2); if (T[i + 1].kind == T_ID) i++; if (punct(i + 1, '{')) i = close(i + 1); }
            else if (x == "unsigned") u = named = 1; else if (x == "signed" || x == "__signed__" || x == "__signed") g = named = 1;
            else if (x == "long") { l++; named = true; } else if (x == "short") sh = named = 1; else if (x == "char") ch = named = 1; else if (x == "int") in_ = named = 1;
            else if (x == "float" || x == "double") { fl = x == "float" ? 1 : 2; n0++; other = 1; named = true; }
            else if (type_word(x)) { other = 1; n0 = 9; named = true; }
            else { auto t = tds.find(x); if (named || t == tds.end() || local(x) >= 0) break; tk = t->second; if (tk == K_NONE) { other = 1; n0 = 9; } named = true; }
            r.any = true;
        }
        if (other) r.k = K_NONE;
        else if (tk != K_NONE) r.k = tk;
        else if (ch) r.k = u ? K_U8 : g ? K_I8 : K_NONE;          // (plain `char`: its sign is the target's)
        else if (sh) r.k = u ? K_U16 : K_I16;
        else if (l) r.k = u ? K_U64 : K_I64;
        else if (u || g || in_) r.k = u ? K_U32 : K_I32;
        r.e = r.odd || r.stat || r.td ? K_NONE : r.k != K_NONE ? r.k : fl && n0 == 1 && !l && !ch ? (fl == 1 ? K_F32 : K_F64) : K_NONE;
        return r;
    }
    Kind points_to(const Specs& sp, uint32_t name) const {          // `float *name`, one level
        if (sp.e == K_NONE || punct(name + 1, '[') || punct(name + 1, '(') || punct(name + 1, ')')) { if (sp.e == K_NONE || !punct(name + 1, ')') || punct(name + 2, '(') || punct(name + 2, '[')) return K_NONE; }
        uint32_t j = name - 1; while (T[j].kind == T_ID && in(tx(j), {"const", "__const", "restrict", "__restrict", "__restrict__"})) j--;
        if (!punct(j, '*')) return K_NONE;
        do j--; while (T[j].kind == T_ID && in(tx(j), {"const", "__const"}));
        return T[j].kind == T_ID || (punct(j, ',')) ? sp.e : K_NONE;
    }
    struct Decl { uint32_t name = 0; bool plain = true, func = false; };     // plain: no pointer, array or function
    Decl declarator(uint32_t& i) const {
        Decl d;
        for (; punct(i, '*') || (T[i].kind == T_ID && in(tx(i), {"const", "__const", "volatile", "restrict", "__restrict", "__restrict__", "__const__", "__volatile__"})); i++) d.plain = false;
        if (is(i, "__attribute__")) { i = close(i + 1) + 1; d.plain = false; }
        if (punct(i, '(')) { uint32_t j = i + 1; const uint32_t e = close(i); Decl q = declarator(j); d.name = q.name; d.plain = false; i = e + 1; }
        else if (T[i].kind == T_ID && !reserved(tx(i))) d.name = i++;
        for (;;) {
            if (punct(i, '[')) { i = close(i) + 1; d.plain = false; }
            else if (punct(i, '(')) { i = close(i) + 1; d.plain = false; d.func = true; }
            else break;
        }
        while (is(i, "__attribute__") || is(i, "__asm__") || is(i, "asm")) { i = close(i + 1) + 1; d.plain = false; }
        return d;
    }

    // ---- the file ----
    void file_scope() {
        uint32_t from = 0;
        for (uint32_t i = 0; i < n; i++) {
            if (T[i].kind == T_ID && T[i].c0 == 'e' && is(i, "enum")) enum_names(i);
            if (T[i].kind == T_ID && T[i].c0 == 't' && is(i, "typedef")) { uint32_t e = i; try { while (e < n && !punct(e, ';')) e = T[e].kind == T_PUNCT && T[e].len == 1 && strchr("([{", T[e].c0) ? close(e) + 1 : e + 1; typedefs(i, e); } catch (Bad&) {} i = e; from = i + 1; continue; }
            if (punct(i, ';')) { if (!(i + 1 < n && from < i)) from = i + 1; else { // `int f(a) int a;` goes on: only a `{` tells
                uint32_t q = i + 1; (void)q; last_semi = i; } continue; }
            if (punct(i, '(') || punct(i, '[')) { if (!mt[i]) return; i = mt[i]; continue; }
            if (!punct(i, '{')) continue;
            if (!mt[i]) return;
            const uint32_t e = mt[i];
            uint32_t p = i; uint32_t rp = 0;
            if (p && punct(p - 1, ')')) { rp = p - 1; while (rp > 2 && mt[rp] > 1 && is(mt[rp] - 1, "__attribute__")) { rp = mt[rp] - 2; if (!punct(rp, ')')) { rp = 0; break; } } }
            else if (p && punct(p - 1, ';')) {          // parameters declared behind the list
                for (uint32_t q = p - 1; q > 1;) { if (punct(q, ')') || punct(q, ']')) { if (punct(q, ')') && T[q + 1].kind == T_ID && T[mt[q] - 1].kind == T_ID && !is(q + 1, "__attribute__")) { rp = q; break; } q = mt[q]; if (!q) break; } else if (punct(q, '}') || punct(q, '{') || punct(q, '=')) break; q--; }
            }
            if (!rp || mt[rp] < 1 || T[mt[rp] - 1].kind != T_ID || reserved(tx(mt[rp] - 1))) { i = e; continue; }
            const sv name = tx(mt[rp] - 1);
            bool loops = false, calls = false, allocs = false;
            for (uint32_t k = i; k < e; k++) if (T[k].kind == T_ID) {
                if ((T[k].c0 == 'f' || T[k].c0 == 'w' || T[k].c0 == 'd') && (is(k, "for") || is(k, "while") || is(k, "do"))) loops = true;
                else if (punct(k + 1, '(') && !reserved(tx(k))) { calls = true; if (is(k, "malloc") || is(k, "calloc") || is(k, "aligned_alloc")) allocs = true; }
            }
            fns[name] = {e - i, calls, loops};
            const int next = opt.only ? (opt.only->count(std::string(name)) ? opt.only->at(std::string(name)) : 0) : 2;          // 0 not this one, 1 sums only, 2 everything
            if (loops && e - i <= opt.max_fn && next) {
                const bool ch = opt.still && next == 2 && choice(i, e), w = next == 2 && (opt.edges || opt.groups) && worth(i, e), su = opt.sums && (allocs || sums_in(i, e));
                if (ch || w || su) { fn = std::string(name); function(mt[rp], rp, i, ch, w, su); }
            }
            i = e; from = e + 1;
        }
    }
    uint32_t last_semi = 0; 
    void enum_names(uint32_t i) {
        uint32_t q = i + 1; if (T[q].kind == T_ID) q++;
        if (!punct(q, '{') || !mt[q]) return;
        bool start = true;
        for (uint32_t k = q + 1; k < mt[q]; k++) {
            if (start && T[k].kind == T_ID) enums.insert(tx(k));
            start = punct(k, ',');
            if (punct(k, '(') && mt[k]) k = mt[k];
        }
    }
    void typedefs(uint32_t i, uint32_t e) {
        for (uint32_t k = i; k < e; k++) if (is(k, "enum")) enum_names(k);
        uint32_t q = i; Specs sp = specs(q);
        while (q < e) { Decl d = declarator(q); if (d.name) tds[tx(d.name)] = d.plain && !sp.odd ? sp.k : K_NONE; if (!punct(q, ',')) break; q++; }
    }
    // The tokens have a `?` inside a loop.
    bool choice(uint32_t b, uint32_t e) const {
        for (uint32_t i = b; i < e; i++) {
            if (T[i].kind != T_ID || !(is(i, "for") || is(i, "while") || is(i, "do"))) continue;
            uint32_t l = i + 1; if (punct(l, '(') && mt[l]) l = mt[l] + 1;
            if (punct(l, '{') && mt[l]) l = mt[l]; else while (l < e && !punct(l, ';')) l = (punct(l, '{') || punct(l, '(')) && mt[l] ? mt[l] + 1 : l + 1;
            for (uint32_t k = i + 1; k < l; k++) if (punct(k, '?')) return true;
        }
        return false;
    }
    // An array of the function, and `x[..] op= ..` or `x[..] = ..` in a loop.
    bool sums_in(uint32_t b, uint32_t e) const {
        bool arr = false, sum_ = false, loop = false;
        for (uint32_t i = b + 1; i < e; i++) {
            if (T[i].kind == T_ID && (is(i, "for") || is(i, "while") || is(i, "do"))) loop = true;
            if (!punct(i, '[') || !mt[i]) continue;
            const uint32_t c = mt[i] + 1;
            if (loop && assign_op(c)) sum_ = true;
            if (T[i - 1].kind == T_ID && (punct(c, ';') || punct(c, ',') || punct(c, '=')) && (T[i - 2].kind == T_ID ? !is(i - 2, "return") && !is(i - 2, "else") : punct(i - 2, ','))) arr = true;
            if (arr && sum_) return true;
        }
        return false;
    }
    // A look at the tokens only: is there a loop that is not too long with a question in it that names something the loop moves?
    bool worth(uint32_t b, uint32_t e) const {
        for (uint32_t i = b; i < e; i++) {
            if (T[i].kind != T_ID || !(is(i, "for") || is(i, "while"))) continue;
            if (!punct(i + 1, '(') || !mt[i + 1]) continue;
            const uint32_t rp = mt[i + 1]; uint32_t l = rp + 1;
            if (punct(l, '{')) l = mt[l]; else { uint32_t lim = std::min(e, l + opt.max_toks); while (l < lim && !punct(l, ';')) l = punct(l, '{') || punct(l, '(') ? mt[l] + 1 : l + 1; if (is(l + 1, "else")) l = lim; }
            if (l < rp || l - i > opt.max_toks) continue;
            std::vector<sv> mv;
            for (uint32_t k = i + 2; k < l; k++) if (T[k].kind == T_PUNCT && T[k].len >= 1) {
                const char c = T[k].c0; const sv o = tx(k);
                if (o == "++" || o == "--" || (T[k].len == 2 && (c == '+' || c == '-') && o[1] == '=') || o == "=") { if (T[k - 1].kind == T_ID) mv.push_back(tx(k - 1)); if (o.size() == 2 && T[k + 1].kind == T_ID) mv.push_back(tx(k + 1)); }
            }
            if (mv.empty()) continue;
            for (uint32_t k = rp + 1; k < l; k++) {
                if (T[k].kind != T_PUNCT) { if (!(T[k].c0 == 'i' && is(k, "if") && punct(k + 1, '('))) continue;
                    const uint32_t c = mt[k + 1]; for (uint32_t q = k + 2; q < c; q++) if (T[q].kind == T_ID && std::find(mv.begin(), mv.end(), tx(q)) != mv.end()) return true;
                    continue; }
                if (T[k].c0 == '?') for (uint32_t q = k > i + 24 ? k - 24 : i; q < k; q++) if (T[q].kind == T_ID && std::find(mv.begin(), mv.end(), tx(q)) != mv.end()) return true;
            }
        }
        return false;
    }

    // ---- parsing a function ----
    int new_var(sv name, Kind k, bool bad, bool param, uint32_t at) { V.push_back({name, k, bad || !kint(k), param, at}); sc.back()[name] = (int)V.size() - 1; return (int)V.size() - 1; }
    void function(uint32_t lp, uint32_t rp, uint32_t lb, bool ch, bool cutting, bool su) {
        N.clear(); V.clear(); sc.assign(1, {}); taken.clear(); Y.clear(); ykey.clear();
        Stmt body;
        try {
            if (rp + 1 < lb && !is(rp + 1, "__attribute__")) {
                for (uint32_t i = rp + 1; i < lb;) { Specs sp = specs(i); if (!sp.any) return; while (i < lb) { Decl d = declarator(i); if (!d.name) return; V[new_var(tx(d.name), sp.k, !d.plain || sp.odd || sp.stat, true, d.name)].to = points_to(sp, d.name); if (punct(i, ',')) { i++; continue; } break; } if (!punct(i, ';')) return; i++; }
                for (uint32_t i = lp + 1; i < rp; i++) if (T[i].kind == T_ID && local(tx(i)) < 0) new_var(tx(i), K_I32, false, true, i);
            } else for (uint32_t i = lp + 1; i < rp;) { if (is(i, "...")) break; Specs sp = specs(i); if (!sp.any) return; Decl d = declarator(i); if (d.name) V[new_var(tx(d.name), sp.k, !d.plain || sp.odd, true, d.name)].to = points_to(sp, d.name); if (i < rp && !punct(i, ',')) return; i++; }
            uint32_t i = lb; body = stmt(i);
        } catch (Bad&) { return; }
        for (auto& x : N) if (x.k == N_ADDR) { int c = x.ch[0]; while (N[c].k == N_MEMBER && is(N[c].op, ".")) c = N[c].ch[0]; if (N[c].k == N_ID && N[c].sym >= 0) taken.insert(N[c].sym); }
        if (ch) { const int was = nstill; unchanging(body); if (nstill > was) { if (cutting || su) left_[fn] = cutting ? 2 : 1; return; } }          // (the rest in the next run)
        const size_t was = cuts.size(); std::vector<const Stmt*> around;
        if (cutting) find(body, around);
        if (!su) return;
        if (cuts.size() > was) { left_[fn] = 1; return; }
        G_.made = false; fn_body = &body; stores(body, around);
    }
    int mk(NK k, uint32_t b, uint32_t e, uint32_t op, std::vector<int> ch) { N.push_back({k, b, e, op, -1, std::move(ch), K_NONE}); return (int)N.size() - 1; }
    int expr(uint32_t& i) { const uint32_t b = i; int l = assign(i); while (punct(i, ',')) { uint32_t o = i++; int r = assign(i); l = mk(N_COMMA, b, i, o, {l, r}); } return l; }
    bool assign_op(uint32_t i) const {
        if (T[i].kind != T_PUNCT) return false;
        const sv o = tx(i); if (o == "=") return true;
        return o.size() >= 2 && o.back() == '=' && !(o == "==" || o == "!=" || o == "<=" || o == ">=");
    }
    int assign(uint32_t& i) {
        const uint32_t b = i; int l = cond(i);
        if (assign_op(i)) { uint32_t o = i++; int r = assign(i); return mk(N_ASSIGN, b, i, o, {l, r}); }
        return l;
    }
    int cond(uint32_t& i) {
        const uint32_t b = i; int c = binary(i, 0);
        if (punct(i, '?')) { uint32_t o = i++; if (punct(i, ':')) throw Bad(); int x = expr(i); need(i, ":"); int y = cond(i); return mk(N_COND, b, i, o, {c, x, y}); }
        return c;
    }
    int prec(uint32_t i) const {
        if (T[i].kind != T_PUNCT || T[i].len > 2) return -1;
        const sv o = tx(i);
        if (o == "||") return 0; if (o == "&&") return 1; if (o == "|") return 2; if (o == "^") return 3; if (o == "&") return 4; if (o == "==" || o == "!=") return 5;
        if (o == "<" || o == ">" || o == "<=" || o == ">=") return 6; if (o == "<<" || o == ">>") return 7; if (o == "+" || o == "-") return 8; if (o == "*" || o == "/" || o == "%") return 9;
        return -1;
    }
    int binary(uint32_t& i, int lo) {
        const uint32_t b = i; int l = unary(i);
        for (int p; (p = prec(i)) >= lo && p >= 0;) { uint32_t o = i++; int r = binary(i, p + 1); l = mk(p < 2 ? N_LOGIC : N_BIN, b, i, o, {l, r}); }
        return l;
    }
    void need(uint32_t& i, const char* p) const { if (!is(i, p)) throw Bad(); i++; }
    int unary(uint32_t& i) {
        const uint32_t b = i;
        if (T[i].kind == T_PUNCT) {
            const sv x = tx(i);
            if (x == "++" || x == "--") { i++; int c = unary(i); return mk(N_INC, b, i, b, {c}); }
            if (x == "&") { i++; int c = unary(i); return mk(N_ADDR, b, i, b, {c}); }
            if (x == "*") { i++; int c = unary(i); return mk(N_DEREF, b, i, b, {c}); }
            if (x == "+" || x == "-" || x == "!" || x == "~") { i++; int c = unary(i); return mk(N_UN, b, i, b, {c}); }
            if (x == "(" && type_at(i + 1)) {
                const uint32_t e = close(i); uint32_t j = i + 1; Specs sp = specs(j); Decl d = declarator(j); if (j != e || d.name) throw Bad();
                i = e + 1; if (punct(i, '{')) throw Bad();
                int c = unary(i), r = mk(N_CAST, b, i, b, {c}); N[r].ck = d.plain && !sp.odd ? sp.k : K_NONE; return r;
            }
        } else if (T[i].kind == T_ID) {
            if (is(i, "sizeof") || is(i, "_Alignof") || is(i, "__alignof__")) { i++; if (punct(i, '(') && type_at(i + 1)) i = close(i) + 1; else unary(i); return mk(N_SIZE, b, i, b, {}); }
            if (is(i, "__extension__")) { i++; return unary(i); }
        }
        return postfix(i);
    }
    int postfix(uint32_t& i) {
        const uint32_t b = i; int l;
        if (punct(i, '(')) { i++; if (punct(i, '{')) throw Bad(); l = expr(i); need(i, ")"); N[l].b = b; N[l].e = i; }
        else if (T[i].kind == T_NUM) { i++; l = mk(N_NUM, b, i, b, {}); }
        else if (T[i].kind == T_STR && T[i].c0 != '#') { while (T[i].kind == T_STR && T[i].c0 != '#') i++; l = mk(N_STR, b, i, b, {}); }
        else if (is(i, "__builtin_types_compatible_p") && punct(i + 1, '(')) { i = close(i + 1) + 1; l = mk(N_SIZE, b, i, b, {}); }          // (evaluates nothing)
        else if (is(i, "_Generic") && punct(i + 1, '(')) {          // (the tests in front of a loop that may run on the GPU) nobody looks inside, as long as it stores and calls nothing
            const uint32_t e = close(i + 1); for (uint32_t k = i + 2; k < e; k++) if (assign_op(k) || is(k, "++") || is(k, "--") || (punct(k, '(') && T[k - 1].kind == T_ID)) throw Bad();
            i = e + 1; l = mk(N_STR, b, i, b, {});
        }
        else if (T[i].kind == T_ID && !reserved(tx(i))) { i++; l = mk(N_ID, b, i, b, {}); N[l].sym = local(tx(b)); }
        else throw Bad();
        for (;;) {
            if (punct(i, '[')) { uint32_t o = i++; int x = expr(i); need(i, "]"); l = mk(N_INDEX, b, i, o, {l, x}); }
            else if (punct(i, '(')) { uint32_t o = i++; std::vector<int> c{l}; while (!punct(i, ')')) { c.push_back(assign(i)); if (!punct(i, ')')) need(i, ","); } i++; l = mk(N_CALL, b, i, o, c); }
            else if (is(i, ".") || is(i, "->")) { uint32_t o = i++; if (T[i].kind != T_ID) throw Bad(); i++; l = mk(N_MEMBER, b, i, o, {l}); }
            else if (is(i, "++") || is(i, "--")) { uint32_t o = i++; l = mk(N_INC, b, i, o, {l}); }
            else return l;
        }
    }
    Stmt stmt(uint32_t& i) {
        const uint32_t b = i; const size_t depth = sc.size(), nn = N.size();
        try { return stmt1(i); }
        catch (Bad&) {             // not understood: a statement nobody looks into; every name in it is unknown from here on
            sc.resize(depth); (void)nn;
            uint32_t e = b; 
            if (is(e, "if") || is(e, "for") || is(e, "while") || is(e, "switch") || is(e, "do") || is(e, "case") || is(e, "default") || (T[e].kind == T_ID && punct(e + 1, ':'))) throw;
            if (punct(e, '{')) e = close(e) + 1; else { while (e < n && !punct(e, ';')) { if (punct(e, '}')) throw; e = punct(e, '(') || punct(e, '{') || punct(e, '[') ? close(e) + 1 : e + 1; } e++; }
            bool expr_ = punct(b, '(');          // an expression (`assert` with a block in it): declares nothing out here, and changes only what stands beside an operator that does
            for (uint32_t k = b; k < e; k++) if (T[k].kind == T_ID && (is(k, "asm") || is(k, "__asm__") || is(k, "__asm") || is(k, "goto"))) expr_ = false;
            for (uint32_t k = b; k < e; k++) if (T[k].kind == T_ID && !reserved(tx(k))) {
                const int v = local(tx(k));
                if (expr_) { uint32_t q = k + 1, p = k - 1; while (punct(q, ')')) q++; while (punct(p, '(')) p--; if (v >= 0 && (assign_op(q) || is(q, "++") || is(q, "--") || is(p, "++") || is(p, "--") || is(p, "&") || punct(q, '.') || punct(q, '['))) V[v].bad = true, V[v].to = K_NONE; continue; }
                if (v >= 0) V[v].bad = true, V[v].to = K_NONE;
                new_var(tx(k), K_NONE, true, false, k);
            }
            i = e; Stmt st; st.k = S_ODD; st.b = b; st.e = e; return st;
        }
    }
    void paren(uint32_t& i, Stmt& st) { need(i, "("); st.x = expr(i); need(i, ")"); }
    Stmt stmt1(uint32_t& i) {
        Stmt st; st.b = i;
        if (T[i].kind == T_STR && T[i].c0 == '#') throw Bad();
        if (punct(i, '{')) { const uint32_t e = close(i); st.k = S_BLOCK; i++; sc.emplace_back(); while (i < e) { if (T[i].kind == T_STR && T[i].c0 == '#') { i++; continue; } st.sub.push_back(stmt(i)); } if (i != e) throw Bad(); sc.pop_back(); i++; }
        else if (punct(i, ';')) { i++; }
        else if (T[i].kind == T_ID && punct(i + 1, ':') && !is(i, "default")) { i += 2; st.k = S_LABEL; if (!punct(i, '}')) st.sub.push_back(stmt(i)); }
        else if (is(i, "case")) { i++; st.k = S_CASE; st.x = cond(i); if (is(i, "...")) { i++; cond(i); } need(i, ":"); if (!punct(i, '}')) st.sub.push_back(stmt(i)); }
        else if (is(i, "default")) { i++; st.k = S_CASE; need(i, ":"); if (!punct(i, '}')) st.sub.push_back(stmt(i)); }
        else if (is(i, "if")) { i++; st.k = S_IF; paren(i, st); st.sub.push_back(stmt(i)); if (is(i, "else")) { i++; st.sub.push_back(stmt(i)); } }
        else if (is(i, "while")) { i++; st.k = S_WHILE; paren(i, st); st.sub.push_back(stmt(i)); }
        else if (is(i, "switch")) { i++; st.k = S_SWITCH; paren(i, st); st.sub.push_back(stmt(i)); }
        else if (is(i, "do")) { i++; st.k = S_DO; st.sub.push_back(stmt(i)); need(i, "while"); paren(i, st); need(i, ";"); }
        else if (is(i, "for")) {
            i++; st.k = S_FOR; need(i, "("); sc.emplace_back();
            if (type_at(i)) st.sub.push_back(decl(i)); else { Stmt q; q.b = i; if (!punct(i, ';')) { q.k = S_EXPR; q.x = expr(i); } need(i, ";"); q.e = i; st.sub.push_back(q); }
            if (!punct(i, ';')) st.x = expr(i);
            need(i, ";"); if (!punct(i, ')')) st.step = expr(i);
            need(i, ")"); st.sub.push_back(stmt(i)); sc.pop_back();
        }
        else if (is(i, "break")) { i++; st.k = S_BREAK; need(i, ";"); }
        else if (is(i, "continue")) { i++; st.k = S_CONTINUE; need(i, ";"); }
        else if (is(i, "return")) { i++; st.k = S_RETURN; if (!punct(i, ';')) st.x = expr(i); need(i, ";"); }
        else if (is(i, "goto")) { i++; st.k = S_GOTO; if (T[i].kind != T_ID) throw Bad(); i++; need(i, ";"); }
        else if (type_at(i)) return decl(i);
        else { st.k = S_EXPR; st.x = expr(i); need(i, ";"); }
        st.e = i; return st;
    }
    Stmt decl(uint32_t& i) {
        Stmt st; st.k = S_DECL; st.b = i; Specs sp = specs(i); if (sp.td) throw Bad();
        st.stat = sp.stat;
        while (!punct(i, ';')) {
            Decl d = declarator(i); if (!d.name) throw Bad();
            const int v = new_var(tx(d.name), sp.k, !d.plain || sp.odd || sp.stat, false, d.name); int x = -1; V[v].to = points_to(sp, d.name);
            if (sp.e != K_NONE && punct(d.name + 1, '[') && !punct(close(d.name + 1) + 1, '[') && !punct(close(d.name + 1) + 1, '(') && (T[d.name - 1].kind == T_ID || punct(d.name - 1, ','))) { V[v].to = sp.e; V[v].array = true; }
            if (is(i, "=")) {
                i++;
                if (punct(i, '{')) { const uint32_t e = close(i); for (uint32_t k = i; k < e; k++) if (assign_op(k) ? !is(k, "=") : is(k, "++") || is(k, "--") || punct(k, '(')) throw Bad(); V[v].bad = true; i = e + 1; }
                else x = assign(i);
            }
            st.dec.push_back({v, x});
            if (!punct(i, ';')) need(i, ",");
        }
        i++; st.e = i; return st;
    }

    // ---- linear forms ----
    static Form cst(long k) { Form f; f.k = k; return f; }
    Form add(const Form& a, const Form& b, long m = 1) const {
        Form r = a; r.big |= b.big; const long L = 1L << 40; r.k += m * b.k; if (r.k > L || r.k < -L) { r.big = true; r.k = 0; }
        for (auto& c : b.c) { long& q = r.c[c.first]; q += m * c.second; if (q > 65536 || q < -65536) { r.big = true; q = 1; } if (!q) r.c.erase(c.first); }
        return r;
    }
    Form mul(const Form& a, long m) const { return add(cst(0), a, m); }
    int sym_of(int t, const std::string& tt, Kind k, int var, const std::vector<int>& vars) {
        const std::string key = std::to_string(t) + ":" + std::to_string(var) + ":" + tt;
        auto f = ykey.find(key); if (f != ykey.end()) return f->second;
        Sm y; y.t = (decltype(y.t))t; y.text = tt; y.k = k; y.var = var; y.vars = vars; Y.push_back(y); return ykey[key] = (int)Y.size() - 1;
    }
    Val of_sym(int y) const { Val v; v.ok = true; v.f.c[y] = 1; v.k = Y[y].k; return v; }
    static long kmin(Kind k) { switch (k) { case K_I8: return -128; case K_I16: return -32768; case K_I32: return -2147483648L; default: return 0; } }
    static long kmax(Kind k) { switch (k) { case K_I8: return 127; case K_U8: return 255; case K_I16: return 32767; case K_U16: return 65535; case K_I32: return 2147483647L; case K_U32: return 4294967295L; default: return 0; } }
    // The value is f itself from here on: what that takes becomes a guard
    void exact(Val& v) const {
        if ((v.need & 1) && v.k != K_I64) ob(v, add(v.f, cst(kmin(v.k)), -1));
        if ((v.need & 2) && ksize(v.k) < 8) ob(v, add(cst(kmax(v.k)), v.f, -1));
        v.need = 0;
    }
    static void ob(Val& v, const Form& g) { if (g.c.empty() && !g.big && g.k >= 0) return; v.ob.push_back(g); }
    Val to(Val v, Kind k) const {
        if (!v.ok) { v.k = k; return v; }
        if (!kint(k)) return Val();
        if (v.k == k) return v;
        const bool su = !kunsigned(v.k);
        if (ksize(k) > ksize(v.k)) { exact(v); v.need = (su && kunsigned(k)) ? 1 : 0; }
        else if (ksize(k) == ksize(v.k)) v.need = v.need ? 3 : su ? 1 : 2;
        else v.need = 3;
        v.k = k; return v;
    }
    Val promote(Val v) const { return v.ok && ksize(v.k) < 4 ? to(v, K_I32) : v; }
    Val sum(Val a, Val b, long m, long ma = 1) const {
        if (!a.ok || !b.ok) return Val();
        a = promote(a); b = promote(b); const Kind k = kcommon(a.k, b.k); a = to(a, k); b = to(b, k);
        if (!kunsigned(k)) { exact(a); exact(b); }
        Val r; r.ok = true; r.k = k; r.f = add(mul(a.f, ma), b.f, m); r.ob = a.ob; r.ob.insert(r.ob.end(), b.ob.begin(), b.ob.end()); r.need = kunsigned(k) ? 3 : 0;
        if (r.f.big) return Val();
        return r;
    }

    // ---- what a loop changes ----
    struct Range { uint32_t b, e; };
    std::set<int> changed(uint32_t b, uint32_t e) const {
        std::set<int> r;
        for (auto& x : N) if ((x.k == N_ASSIGN || x.k == N_INC) && x.b >= b && x.e <= e) { const Node& c = N[x.ch[0]]; if (c.k == N_ID && c.sym >= 0) r.insert(c.sym); }
        for (size_t v = 0; v < V.size(); v++) if (V[v].at >= b && V[v].at < e) r.insert((int)v);
        return r;
    }

    // ---- following the values ----
    const Stmt* L = nullptr; std::set<int> lset; bool deciding = false, plain_calls = true; int level = 0;
    std::map<int, long> delta;                     // variables that change by a fixed amount in every pass
    std::map<int, int> dec;                        // node -> what it is taken to give
    std::set<int> banned;
    struct Guard { Form g; int node; bool hot; }; int nsize = 0, nexit = 0;      // questions of size that do not leave the loop, and those that do
    std::vector<Guard> guards; int hot = 0; std::vector<Env> conts; std::set<int> inner_ok;
    struct Around { int var = -1; Form init; bool has_init = false; Form h; bool has_h = false; long step = 0; };   // h: >= 0 as long as the loop goes on
    std::vector<Around> outer; Around self; int depth = 0;
    std::set<uint32_t> gone;                       // `break`s that a taken answer removes need no exit
    std::vector<int> visited_breaks;

    bool tracked(int v) const { return v >= 0 && !V[v].bad && !taken.count(v); }
    Val read(Env& env, int v) {
        if (!tracked(v)) return Val();
        auto f = env.find(v); if (f != env.end()) return f->second;
        return of_sym(sym_of(lset.count(v) ? Sm::START : Sm::INV, std::string(V[v].name), V[v].k, v, {v}));
    }
    // The type of an expression over names that do not change in the loop and numbers; K_NONE: it is none
    Kind steady(int x, std::vector<int>& vars) const {
        const Node& q = N[x];
        switch (q.k) {
            case N_ID: if (q.sym < 0) return enums.count(tx(q.op)) ? K_I32 : K_NONE; if (!tracked(q.sym) || lset.count(q.sym)) return K_NONE; vars.push_back(q.sym); return V[q.sym].k;
            case N_NUM: { long v; Kind k; return number(q.op, v, k) ? k : K_NONE; }
            case N_CAST: return kint(q.ck) && steady(q.ch[0], vars) != K_NONE ? q.ck : K_NONE;
            case N_UN: { if (is(q.op, "!")) return K_NONE; const Kind k = steady(q.ch[0], vars); return k == K_NONE ? k : kpromote(k); }
            case N_BIN: {
                const sv o = tx(q.op); if (prec(q.op) < 7 && !(o == "&" || o == "|" || o == "^")) return K_NONE;
                const Kind a = steady(q.ch[0], vars), b = steady(q.ch[1], vars); if (a == K_NONE || b == K_NONE) return K_NONE;
                long v; Kind k; const Node& r = N[q.ch[1]];
                if (o == "/" || o == "%" || o == "<<" || o == ">>") { if (r.k != N_NUM || !number(r.op, v, k) || v <= 0 || ((o == "<<" || o == ">>") && v > 31)) return K_NONE; }
                return o == "<<" || o == ">>" ? kpromote(a) : kcommon(kpromote(a), kpromote(b));
            }
            default: return K_NONE;
        }
    }
    bool number(uint32_t t, long& v, Kind& k) const {
        if (T[t].kind != T_NUM) return false;
        const std::string x(tx(t)); const bool hex = x.size() > 1 && x[0] == '0' && (x[1] == 'x' || x[1] == 'X');
        if (x.find('.') != std::string::npos || (!hex && x.find_first_of("eEfF") != std::string::npos) || (hex && x.find_first_of("pP") != std::string::npos) || (x.size() > 1 && (x[1] == 'b' || x[1] == 'B'))) return false;
        char* e; const unsigned long u = strtoull(x.c_str(), &e, 0); bool us = false, lg = false;
        for (; *e; e++) { if (*e == 'u' || *e == 'U') us = true; else if (*e == 'l' || *e == 'L') lg = true; else return false; }
        if (u > (1UL << 40)) return false;
        if (!lg && u <= 0x7fffffffUL) k = us ? K_U32 : K_I32;
        else if (!lg && u <= 0xffffffffUL && (us || x[0] == '0')) k = K_U32;
        else k = us ? K_U64 : K_I64;
        v = (long)u; return true;
    }
    static std::string squeeze(const std::string& t) { std::string r; for (char c : t) if (!isspace((unsigned char)c)) r += c; return r; }

    bool effects(int x) const { const Node& q = N[x]; if (q.k == N_ASSIGN || q.k == N_INC || q.k == N_CALL) return true; for (int c : q.ch) if (effects(c)) return true; return false; }
    bool loads(int x) const { const Node& q = N[x]; if (q.k == N_INDEX || q.k == N_DEREF || q.k == N_MEMBER) return true; for (int c : q.ch) if (loads(c)) return true; return false; }

    void kill(Env& env, const std::set<int>& w) { for (int v : w) env[v] = Val(); }
    void store(Env& env, int v, Val x) { if (v < 0) return; if (tracked(v) && x.ok) { x = to(x, V[v].k); env[v] = x; } else env[v] = Val(); }

    bool call_ok(const Node& q) const {
        const Node& f = N[q.ch[0]]; if (f.k != N_ID || f.sym >= 0) return false;
        const sv x = tx(f.op);
        if (in(x, {"sqrt", "sqrtf", "fabs", "fabsf", "abs", "labs", "fmin", "fmax", "fminf", "fmaxf", "floor", "ceil", "floorf", "ceilf", "memcpy", "memset", "__builtin_expect", "__builtin_sqrt", "__builtin_fabs", "__builtin_abs", "__builtin_bswap32", "__builtin_bswap64", "__builtin_clz", "__builtin_ctz", "__builtin_popcount"})) return true;
        auto d = fns.find(x); return d != fns.end() && d->second.size <= 120 && !d->second.loop && !d->second.calls;
    }

    // The value of an expression; what it stores goes into env. Comparisons are decided on the way.
    Val eval(Env& env, int x) {
        const Node q = N[x];
        switch (q.k) {
            case N_ID: if (q.sym < 0) { if (enums.count(tx(q.op))) return of_sym(sym_of(Sm::INV, std::string(tx(q.op)), K_I32, -1, {})); return Val(); } return read(env, q.sym);
            case N_NUM: { long v; Kind k; if (!number(q.op, v, k)) return Val(); Val r; r.ok = true; r.k = k; r.f = cst(v); return r; }
            case N_CAST: { Val v = eval(env, q.ch[0]); return q.ck == K_NONE || !v.ok ? Val() : to(v, q.ck); }
            case N_UN: {
                Val v = eval(env, q.ch[0]);
                if (is(q.op, "!")) { auto d = dec.find(q.ch[0]); if (d == dec.end() && N[q.ch[0]].k != N_BIN && N[q.ch[0]].k != N_LOGIC && v.ok) ask(x, v, num(0), "==", effects(q.ch[0])); return Val(); }
                if (is(q.op, "-")) { if (v.ok) { Val r = sum(num(0), v, -1); if (r.ok) return r; } return inv(x); }
                if (is(q.op, "+")) return promote(v);
                return inv(x);
            }
            case N_BIN: {
                Val a = eval(env, q.ch[0]), b = eval(env, q.ch[1]); const sv o = tx(q.op); const int p = prec(q.op);
                if (p == 5 || p == 6) { if (a.ok && b.ok) ask(x, a, b, std::string(o), effects(x)); return Val(); }
                if (o == "+" || o == "-") { Val r = sum(a, b, o == "+" ? 1 : -1); if (r.ok) return r; }
                if (o == "*" && a.ok && b.ok) {
                    if (b.f.c.empty() && !a.f.c.empty()) { Val r = sum(a, num(0), 0, b.f.k); r.k = r.ok ? kcommon(kpromote(a.k), kpromote(b.k)) : K_NONE; if (r.ok && r.k == kpromote(a.k)) return r; }
                    else if (a.f.c.empty()) { Val r = sum(b, num(0), 0, a.f.k); if (r.ok && kcommon(kpromote(a.k), kpromote(b.k)) == r.k) return r; }
                }
                return inv(x);
            }
            case N_LOGIC: {
                const bool land = is(q.op, "&&");
                eval(env, q.ch[0]); const int l = truth(q.ch[0]);
                if (l >= 0 && (land ? l == 0 : l == 1)) return Val();
                Env e2 = env; eval(e2, q.ch[1]);
                if (l >= 0) env = e2; else env = merge(env, e2);
                return Val();
            }
            case N_COND: {
                test(env, q.ch[0]); const int c = truth(q.ch[0]);
                if (c >= 0) { Val v = eval(env, q.ch[c ? 1 : 2]); return v; }      // (the common type of the arms: see pick())
                Env a = env, b = env; const Val va = eval(a, q.ch[1]), vb = eval(b, q.ch[2]); env = merge(a, b);
                return va.ok && vb.ok && va.k == vb.k && same(va, vb) ? va : Val();
            }
            case N_ASSIGN: {
                const Node& l = N[q.ch[0]]; if (l.k != N_ID) eval(env, q.ch[0]);
                Val v = eval(env, q.ch[1]);
                if (l.k != N_ID) return Val();
                const int w = N[q.ch[0]].sym; if (w < 0) return Val();
                if (is(q.op, "+=") || is(q.op, "-=")) { Val o = read(env, w); v = sum(o, v, is(q.op, "+=") ? 1 : -1); }
                else if (!is(q.op, "=")) v = Val();
                store(env, w, v); return read(env, w);
            }
            case N_INC: {
                const Node& l = N[q.ch[0]]; if (l.k != N_ID) { eval(env, q.ch[0]); return Val(); }
                if (l.sym < 0) return Val();
                const Val o = read(env, l.sym); const bool pre = q.b == q.op || (punct(q.b, '(') && q.op < l.b);
                store(env, l.sym, sum(o, num(1), is(q.op, "++") ? 1 : -1)); return pre ? read(env, l.sym) : o;
            }
            case N_COMMA: eval(env, q.ch[0]); return eval(env, q.ch[1]);
            case N_CALL: for (size_t k = 1; k < q.ch.size(); k++) eval(env, q.ch[k]); if (N[q.ch[0]].k != N_ID) eval(env, q.ch[0]); if (!call_ok(q)) plain_calls = false; return Val();
            case N_SIZE: case N_STR: return Val();
            default: for (int c : q.ch) eval(env, c); return Val();
        }
    }
    static bool same(const Val& a, const Val& b) { return a.f.c == b.f.c && a.f.k == b.f.k && a.need == b.need; }
    Val num(long v) const { Val r; r.ok = true; r.k = K_I32; r.f = cst(v); return r; }
    Val inv(int x) {
        if (effects(x)) return Val();
        std::vector<int> vars; const Kind k = steady(x, vars); if (k == K_NONE || ksize(k) < 4 || vars.empty()) return Val();
        return of_sym(sym_of(Sm::INV, "(" + squeeze_ids(N[x].b, N[x].e) + ")", k, -1, vars));
    }
    std::string squeeze_ids(uint32_t b, uint32_t e) const { std::string r; for (uint32_t i = b; i < e; i++) { if (i > b && T[i].kind != T_PUNCT && T[i - 1].kind != T_PUNCT) r += ' '; else if (i > b && T[i].kind == T_PUNCT && T[i - 1].kind == T_PUNCT) r += ' '; r += tx(i); } return r; }
    Env merge(const Env& a, const Env& b) {
        Env r; std::set<int> ks; for (auto& x : a) ks.insert(x.first); for (auto& x : b) ks.insert(x.first);
        Env a2 = a, b2 = b;
        for (int v : ks) { const Val x = read(a2, v), y = read(b2, v); Val z; if (x.ok && y.ok && same(x, y)) { z = x; z.ob.insert(z.ob.end(), y.ob.begin(), y.ob.end()); } r[v] = z; }
        return r;
    }
    // What a condition gives, as far as decided: 0, 1, or -1
    int truth(int x) const {
        auto d = dec.find(x); if (d != dec.end()) return d->second;
        const Node& q = N[x];
        if (q.k == N_UN && is(q.op, "!")) { const int t = truth(q.ch[0]); return t < 0 ? t : !t; }
        if (q.k == N_LOGIC) {
            const int a = truth(q.ch[0]), b = truth(q.ch[1]); const bool land = is(q.op, "&&");
            if (a >= 0) return (land ? a == 0 : a == 1) ? a : b;
            if (b >= 0 && (land ? b == 0 : b == 1) && !effects(q.ch[0])) return b;
            return -1;
        }
        return -1;
    }
    // a condition: a bare integer is compared with zero
    void test(Env& env, int x) {
        const Node& q = N[x]; const bool cmp = (q.k == N_BIN && (prec(q.op) == 5 || prec(q.op) == 6)) || q.k == N_LOGIC || (q.k == N_UN && is(q.op, "!"));
        const Val v = eval(env, x);
        if (!cmp && v.ok) ask(x, v, num(0), "!=", effects(x));
    }

    // ---- deciding ----
    Form at_ends(Form g, std::vector<Form>& obs) const {           // the smallest value over the ranges of inner counters
        for (bool m = true; m;) {
            m = false;
            for (auto it = g.c.rbegin(); it != g.c.rend(); ++it) if (Y[it->first].t == Sm::INNER) {
                const int y = it->first; const long c = it->second; Form h = g; h.c.erase(y);
                g = add(h, c > 0 ? Y[y].lo : Y[y].hi, c); for (auto& o : Y[y].ob) obs.push_back(o); m = true; break;
            }
        }
        return g;
    }
    int width(const Form& f) const {          // how far from nothing a distance is: names count, then the number
        int c = 0; for (auto& t : f.c) { (void)t; c += 1000; }
        const long k = f.k < 0 ? -f.k : f.k; return f.big ? 1 << 20 : c + (int)std::min(k, 900L);
    }
    bool near(const Form& f, long d, const Around& a, int y, bool& start) const {
        // the distance from the crossing at the first pass and at the last one
        int ws = 1 << 20, we = 1 << 20; auto fy = f.c.find(y); std::vector<Form> dump;
        const Form* i0 = a.has_init ? &a.init : nullptr; if (&a == &self && y >= 0) { auto q = inits.find(Y[y].var); if (q != inits.end()) i0 = &q->second; }
        if (i0 && fy != f.c.end()) { Form g = f; const long c = fy->second; g.c.erase(y); ws = width(at_ends(add(g, *i0, c), dump)); }
        if (a.has_h) { long dh = 0; for (auto& t : a.h.c) dh += t.second * slope(t.first, a, y); if (dh && d % dh == 0) we = width(at_ends(add(f, a.h, -(d / dh)), dump)); }
        if (ws >= 1000 && we >= 1000) {          // neither is a number: a comparison with a number is taken for the lower end (`k < 0`), one with a name for the upper end (`k >= n`)
            if (ws >= 1 << 20 && we >= 1 << 20) return false;
            bool name = false; for (auto& c : f.c) if (Y[c.first].t == Sm::INV && c.first != y) name = true;
            start = name != (fy != f.c.end() && fy->second * d > 0); return true;
        }
        if (ws == we) return false;
        start = ws < we; return true;
    }
    long slope(int y, const Around& a, int ay) const { if (Y[y].t == Sm::START) { auto d = delta.find(Y[y].var); return d == delta.end() ? 0 : d->second; } return y == ay ? a.step : 0; }
    int leave = 0;                 // 1: a yes leaves the loop, -1: a no does
    void ask(int x, Val a, Val b, const std::string& o, bool eff) {
        if (dec.count(x) || !L) return;
        a = promote(a); b = promote(b); const Kind k = kcommon(a.k, b.k); a = to(a, k); b = to(b, k); exact(a); exact(b);
        Form f = add(a.f, b.f, -1); if (f.big) return;
        std::vector<Form> obs = a.ob; obs.insert(obs.end(), b.ob.begin(), b.ob.end());
        if (f.c.empty() && obs.empty() && !eff) { const long v = f.k; dec[x] = o == "<" ? v < 0 : o == "<=" ? v <= 0 : o == ">" ? v > 0 : o == ">=" ? v >= 0 : o == "==" ? v == 0 : v != 0; return; }
        if (!deciding || banned.count(x)) return;
        if (eff && !(x == eff_ok)) return;
        // how it moves
        long d = 0; bool start = false; int by = -1; 
        for (auto& c : f.c) if (Y[c.first].t == Sm::START) { auto q = delta.find(Y[c.first].var); if (q == delta.end()) return; d += c.second * q->second; by = c.first; }
        if (d) {
            if (!near(f, d, self, by, start)) { if (!leave) return; start = false; }
        } else {
            if (by >= 0) return;           // (moves, but the sum stands still: nothing to cut)
            bool found = false;
            for (size_t q = outer.size(); q-- > 0 && !found;) { const int y = sym_find(Sm::INV, outer[q].var); auto c = f.c.find(y); if (y < 0 || c == f.c.end() || !outer[q].step) continue; d = c->second * outer[q].step; if (!near(f, d, outer[q], y, start)) return; found = true; }
            if (!found) return;
        }
        // f moves in the direction of d and crosses zero near the first pass (start) or near the last one: the sign on the far side
        const bool pos = start ? d > 0 : d < 0; int val; Form g;
        const Form m1 = add(f, cst(1), -1), neg = mul(f, -1), n1 = add(neg, cst(1), -1);
        if (o == "==" || o == "!=") { val = o == "!="; g = pos ? m1 : n1; }
        else if (o == "<") { val = !pos; g = pos ? f : n1; }
        else if (o == "<=") { val = !pos; g = pos ? m1 : neg; }
        else if (o == ">") { val = pos; g = pos ? m1 : neg; }
        else if (o == ">=") { val = pos; g = pos ? f : n1; }
        else return;
        g = at_ends(g, obs);
        bool ok = !g.big && !(g.c.empty() && g.k < 0);
        for (size_t q = 0; q < obs.size(); q++) { std::vector<Form> more; obs[q] = at_ends(obs[q], more); obs.insert(obs.end(), more.begin(), more.end()); if (obs.size() > 24) return; }
        for (auto& h : obs) if (h.big || (h.c.empty() && h.k < 0)) ok = false;
        bool moves = false; for (auto& c : g.c) { if (Y[c.first].t == Sm::START) moves = true; for (auto& w : outer) if (Y[c.first].t == Sm::INV && Y[c.first].var == w.var && w.var >= 0) moves = true; }
        if (!ok || (!moves && !g.c.empty())) return;
        dec[x] = val; const bool h = !has_loop; if (h) { hot++; if (leave) nexit++; else if (o[0] == '<' || o[0] == '>') nsize++; }
        if (!always(g)) guards.push_back({g, x, h}); for (auto& q : obs) if (!q.c.empty() && !always(q)) guards.push_back({q, x, false});
    }
    bool always(const Form& g) const { for (auto& c : g.c) if (c.second < 0 || !kunsigned(Y[c.first].k)) return false; return g.k >= 0; }
    int eff_ok = -1; bool has_loop = false;
    int sym_find(int t, int v) const { if (v < 0) return -1; auto f = ykey.find(std::to_string(t) + ":" + std::to_string(v) + ":" + std::string(V[v].name)); return f == ykey.end() ? -1 : f->second; }

    static bool leaves(const Stmt& s) { return s.k == S_BREAK || s.k == S_RETURN || s.k == S_GOTO || (s.k == S_BLOCK && !s.sub.empty() && leaves(s.sub.back())); }
    static bool loop_in(const Stmt& s) { if (s.k == S_FOR || s.k == S_WHILE || s.k == S_DO) return true; for (auto& c : s.sub) if (loop_in(c)) return true; return false; }

    // false: control does not go on behind the statement
    bool walk(Env& env, const Stmt& st) {
        switch (st.k) {
            case S_BLOCK: for (auto& c : st.sub) if (!walk(env, c)) return false; return true;
            case S_EXPR: eval(env, st.x); return true;
            case S_DECL: for (auto& d : st.dec) { Val v; if (d.second >= 0) v = eval(env, d.second); store(env, d.first, v); } return true;
            case S_IF: {
                leave = leaves(st.sub[0]) && level == 0 ? 1 : 0; eff_ok = effects(st.x) ? simple_effect(st.x) : -1;
                test(env, st.x); leave = 0; eff_ok = -1; const int c = truth(st.x);
                if (c == 1) return walk(env, st.sub[0]);
                if (c == 0) return st.sub.size() < 2 || walk(env, st.sub[1]);
                Env a = env, b = env; const bool la = walk(a, st.sub[0]), lb = st.sub.size() < 2 || walk(b, st.sub[1]);
                if (la && lb) env = merge(a, b); else if (la) env = a; else env = b;
                return la || lb;
            }
            case S_FOR: case S_WHILE: case S_DO: return inner(env, st);
            case S_SWITCH: {
                eval(env, st.x); std::set<int> w = changed(st.sub[0].b, st.sub[0].e); kill(env, w); Env e = env; const int lv = level++; in_switch++; for (auto& c : st.sub) walk_all(e, c); in_switch--; level = lv; kill(env, w); return true;
            }
            case S_CASE: case S_LABEL: for (auto& c : st.sub) if (!walk(env, c)) return false; return true;
            case S_RETURN: if (st.x >= 0) eval(env, st.x); return false;
            case S_BREAK: if (level == 0) seen_break = true; return false;
            case S_CONTINUE: if (level == in_switch) conts.push_back(env); return false;
            case S_GOTO: return false;
            case S_ODD: odd = true; return true;
            default: return true;
        }
    }
    int in_switch = 0; bool odd = false, seen_break = false;
    void walk_all(Env& env, const Stmt& st) {          // the body of a switch: entered anywhere
        if (st.k == S_BLOCK || st.k == S_CASE || st.k == S_LABEL) { for (auto& c : st.sub) { Env e = env; if (c.k == S_CASE || c.k == S_LABEL || c.k == S_BLOCK) walk_all(e, c); else walk(e, c); } return; }
        Env e = env; walk(e, st);
    }
    int simple_effect(int x) const {        // `(v -= 3) < 0`: the assignment stays, the question goes
        const Node& q = N[x]; if (q.k != N_BIN || (prec(q.op) != 5 && prec(q.op) != 6)) return -1;
        const Node& a = N[q.ch[0]]; if ((a.k != N_ASSIGN && a.k != N_INC) || effects(q.ch[1])) return -1;
        const Node& l = N[a.ch[0]]; if (l.k != N_ID || l.sym < 0 || (a.k == N_ASSIGN && effects(a.ch[1]))) return -1;
        std::set<int> u; names(q.ch[1], u); return u.count(l.sym) ? -1 : x;
    }
    void names(int x, std::set<int>& o) const { if (N[x].k == N_ID && N[x].sym >= 0) o.insert(N[x].sym); for (int c : N[x].ch) names(c, o); }

    // How much a variable moves per pass of an inner loop, when every change is a statement of its own that every pass runs
    bool fixed_step(const Stmt& lp, int v, long& by) const {
        long sum_ = 0; size_t found = 0, all = 0;
        for (auto& x : N) if ((x.k == N_ASSIGN || x.k == N_INC) && x.b >= lp.b && x.e <= lp.e && N[x.ch[0]].k == N_ID && N[x.ch[0]].sym == v && !(lp.k == S_FOR && x.b >= lp.sub[0].b && x.e <= lp.sub[0].e)) all++;
        auto one = [&](auto&& me, int x) -> bool {
            const Node& q = N[x]; if (q.k == N_COMMA) return me(me, q.ch[0]) && me(me, q.ch[1]);
            long k; Kind kd;
            if (q.k == N_INC && N[q.ch[0]].k == N_ID && N[q.ch[0]].sym == v) { sum_ += is(q.op, "++") ? 1 : -1; found++; }
            else if (q.k == N_ASSIGN && N[q.ch[0]].k == N_ID && N[q.ch[0]].sym == v) {
                const Node& r = N[q.ch[1]];
                if ((is(q.op, "+=") || is(q.op, "-=")) && r.k == N_NUM && number(r.op, k, kd)) { sum_ += is(q.op, "+=") ? k : -k; found++; }
                else if (is(q.op, "=") && r.k == N_BIN && (is(r.op, "+") || is(r.op, "-")) && N[r.ch[0]].k == N_ID && N[r.ch[0]].sym == v && N[r.ch[1]].k == N_NUM && number(N[r.ch[1]].op, k, kd)) { sum_ += is(r.op, "+") ? k : -k; found++; }
                else return false;
            }
            return true;
        };
        if (lp.k == S_FOR && lp.step >= 0 && !one(one, lp.step)) return false;
        const size_t in_step = found;
        const Stmt& b = lp.sub.back();
        if (found < all) { if (b.k == S_BLOCK) { for (auto& c : b.sub) if (c.k == S_EXPR && !one(one, c.x)) return false; } else if (b.k == S_EXPR && !one(one, b.x)) return false; }
        if (found != all || (found > in_step && skips(b, true))) return false;
        by = sum_; return true;
    }
    static bool skips(const Stmt& s, bool top) { if (s.k == S_CONTINUE || s.k == S_LABEL || s.k == S_GOTO) return true; if (!top && (s.k == S_FOR || s.k == S_WHILE || s.k == S_DO)) return false; for (auto& c : s.sub) if (skips(c, false)) return true; return false; }

    // a loop's own test `v < B` (or >, <=, >=, !=): form that is >= 0 while it goes on. cnt: the variable
    bool head(const Stmt& lp, Env& env, int& cnt, Val& bound, std::string& rel) {
        if (lp.x < 0) return false;
        const Node& q = N[lp.x]; if (q.k != N_BIN || (prec(q.op) != 6 && !is(q.op, "!="))) return false;
        const Node &a = N[q.ch[0]]; rel = std::string(tx(q.op));
        if (a.k != N_ID || a.sym < 0 || !tracked(a.sym) || effects(q.ch[1])) return false;
        cnt = a.sym; const bool dd = deciding; deciding = false; bound = eval(env, q.ch[1]); deciding = dd;
        std::set<int> u; names(q.ch[1], u); const std::set<int> w = changed(lp.k == S_FOR ? lp.sub[0].e : lp.b, lp.e); for (int v : u) if (w.count(v)) return false;
        return bound.ok;
    }
    bool inner(Env& env, const Stmt& lp) {
        if (lp.k == S_FOR) walk(env, lp.sub[0]);
        const std::set<int> w = changed(lp.k == S_FOR ? lp.sub[0].e : lp.b, lp.e);
        int cnt = -1; Val B; std::string rel; long by = 0; bool counted = false; Env e = env;
        if (lp.k == S_FOR && head(lp, env, cnt, B, rel) && fixed_step(lp, cnt, by) && by && (rel != "!=") && (by > 0 ? rel[0] == '<' : rel[0] == '>')) {
            Val m0 = read(env, cnt); const Kind vk = V[cnt].k, ck = kcommon(kpromote(vk), kpromote(B.k));
            if (m0.ok && step_only(lp, cnt)) {
                exact(m0); Val b = to(promote(B), ck); exact(b);
                Val mc = to(promote(m0), ck); exact(mc);           // (a negative start compared as unsigned)
                Sm y; y.t = Sm::INNER; y.k = vk; y.var = cnt; const long in_ = rel.size() == 2 ? 0 : 1;
                y.lo = by > 0 ? m0.f : add(b.f, cst(in_)); y.hi = by > 0 ? add(b.f, cst(in_), -1) : m0.f;
                y.ob = mc.ob; y.ob.insert(y.ob.end(), b.ob.begin(), b.ob.end());
                const Form last = by > 0 ? add(y.hi, cst(by)) : add(y.lo, cst(by));      // no wrapping behind the last pass
                if (vk != K_I32 && vk != K_I64) { Val t; if (by > 0 && ksize(vk) < 8) ob(t, add(cst(kmax(vk)), last, -1)); if (by < 0) ob(t, add(last, cst(kmin(vk)), -1)); y.ob.insert(y.ob.end(), t.ob.begin(), t.ob.end()); }
                bool big = y.lo.big || y.hi.big; for (auto& o : y.ob) big |= o.big;
                if (!big) {
                    Y.push_back(y); const int id = (int)Y.size() - 1; counted = true; counters.push_back({cnt, lp.b, lp.e, y.lo, y.hi, by});
                    for (int v : w) {
                        if (v == cnt) { e[v] = of_sym(id); continue; }
                        long c; Val v0 = read(env, v); if (v0.ok && fixed_step(lp, v, c) && c % by == 0) { exact(v0); Form f = add(add(v0.f, mul(of_sym(id).f, c / by)), m0.f, -(c / by)); Val r = v0; r.f = f; r.need = kunsigned(V[v].k) || ksize(V[v].k) < 4 ? 3 : 0; e[v] = f.big ? Val() : r; } else e[v] = Val();
                    }
                }
            }
        }
        if (!counted) kill(e, w);
        const int lv = level, sw = in_switch; level = 100; depth++; 
        const bool od = has_loop; has_loop = loop_in(lp.sub.back());
        if (!counted && lp.x >= 0 && lp.k != S_DO) { const bool dd = deciding; deciding = false; test(e, lp.x); deciding = dd; }
        walk(e, lp.sub.back());
        if (lp.step >= 0) eval(e, lp.step);
        if (lp.k == S_DO) eval(e, lp.x);
        has_loop = od; depth--; level = lv; in_switch = sw;
        kill(env, w); return true;
    }
    struct Ctr { int var; uint32_t b, e; Form lo, hi; long by; }; std::vector<Ctr> counters;
    bool step_only(const Stmt& lp, int v) const {          // changed by the third part of the `for` alone
        for (auto& x : N) if ((x.k == N_ASSIGN || x.k == N_INC) && x.b >= lp.sub.back().b && x.e <= lp.sub.back().e && N[x.ch[0]].k == N_ID && N[x.ch[0]].sym == v) return false;
        return true;
    }

    static const char* ctype(Kind k) { static const char* const t[] = {"signed char", "unsigned char", "short", "unsigned short", "int", "unsigned", "long", "unsigned long", "float", "double"}; return t[k]; }
    // ---- a choice between values that do not change: made once, in front of the loop ----
    //     for (y = lo; y <= (a > b ? a : b); y++)      ->      { unsigned long m = (a > b ? a : b); for (y = lo; y <= m; y++) .. }
    // The loop stage of the compiler moves what has no jumps; a choice has some, and it also keeps the loop from being recognised as a counted one.
    // Only locals never in memory, only operations that cannot trap. Arithmetic (signed overflow) only where the loop asks in any case.
    bool entered(const Stmt& x, bool sw) const {          // something outside may jump into it
        if (x.k == S_LABEL || x.k == S_ODD || (x.k == S_CASE && !sw)) return true;
        for (auto& c : x.sub) if (entered(c, sw || x.k == S_SWITCH)) return true;
        return false;
    }
    bool constant(int x, const Stmt& lp, const std::set<int>& w, bool sure, int& names_) const {
        const Node& q = N[x]; long v; Kind k;
        switch (q.k) {
            case N_NUM: return number(q.op, v, k);
            case N_ID: if (q.sym < 0 || !tracked(q.sym) || w.count(q.sym) || (V[q.sym].at >= lp.b && V[q.sym].at < lp.e)) return false; names_++; return true;
            case N_CAST: if (!kint(q.ck)) return false; break;
            case N_UN: if (!is(q.op, "!") && !is(q.op, "~") && !is(q.op, "+") && !(sure && is(q.op, "-"))) return false; break;
            case N_BIN: if (is(q.op, "/") || is(q.op, "%") || (prec(q.op) >= 7 && !sure)) return false; break;
            case N_LOGIC: case N_COND: break;
            default: return false;
        }
        for (int c : q.ch) if (!constant(c, lp, w, sure, names_)) return false;
        return true;
    }
    void choices(int x, const Stmt& lp, const std::set<int>& w, bool sure, std::map<std::string, std::string>& made, std::string& decl) {
        if (x < 0) return;
        const Node& q = N[x]; int nm = 0;
        if (q.k == N_COND && kind_of(x) != K_NONE && constant(x, lp, w, sure, nm) && nm > 0) {
            std::string t = squeeze_ids(q.b, q.e);
            auto f = made.find(t);
            if (f == made.end()) { f = made.emplace(t, "__gpucc_same" + std::to_string(opt.round) + "_" + std::to_string(nstill++)).first; decl += std::string(ctype(kind_of(x))) + " " + f->second + " = " + t + "; "; }
            std::string r = " " + f->second + " "; for (size_t c = T[q.b].off, e = T[q.e - 1].off; c < e; c++) if (s[c] == '\n') r += '\n';
            cuts.push_back({T[q.b].off, (size_t)T[q.e - 1].off + T[q.e - 1].len, r}); return;
        }
        for (size_t c = 0; c < q.ch.size(); c++) choices(q.ch[c], lp, w, sure && !(c > 0 && (q.k == N_LOGIC || q.k == N_COND)), made, decl);
    }
    void unchanging(const Stmt& st) {
        for (auto& c : st.sub) unchanging(c);
        if ((st.k != S_FOR && st.k != S_WHILE && st.k != S_DO) || T_count(st) > opt.max_toks || entered(st, false)) return;
        const std::set<int> w = changed(st.b, st.e); std::map<std::string, std::string> made; std::string decl;
        const size_t was = cuts.size();
        choices(st.x, st, w, st.k != S_DO, made, decl);
        if (!loop_in(st.sub.back())) for (auto& c : st.sub.back().k == S_BLOCK ? st.sub.back().sub : st.sub) { if (&c != &st.sub.front() || st.sub.size() == 1) if (c.k == S_EXPR || c.k == S_IF || c.k == S_DECL) { choices(c.x, st, w, false, made, decl); for (auto& d : c.dec) choices(d.second, st, w, false, made, decl); } }
        if (cuts.size() == was) return;
        cuts.insert(cuts.begin() + was, Piece{T[st.b].off, T[st.b].off, "{ " + decl});
        cuts.push_back({(size_t)T[st.e - 1].off + T[st.e - 1].len, (size_t)T[st.e - 1].off + T[st.e - 1].len, " }"});
        if (report) report->push_back(fn + ": " + std::to_string(made.size()) + " choice(s) in front of the loop");
    }

    // ---- a place in new memory that a loop adds to ----
#include "gpu_loop_store.hpp"

    // ---- finding loops ----
    void find(const Stmt& st, std::vector<const Stmt*>& around) {
        if (st.k == S_FOR || st.k == S_WHILE || st.k == S_DO) {
            Best b; pick(st, around, b);
            if (b.hot) { emit(b); return; }
            return;
        }
        for (auto& c : st.sub) find(c, around);
    }
    struct Best { int hot = 0; std::string text; uint32_t b = 0, e = 0; std::string what; };
    void pick(const Stmt& st, std::vector<const Stmt*>& around, Best& best) {
        if (st.k == S_FOR || st.k == S_WHILE) { Best c; if (T_count(st) <= opt.max_toks && cut(st, around, c) && c.hot > best.hot) best = c; }
        const bool lp = st.k == S_FOR || st.k == S_WHILE || st.k == S_DO;
        if (lp) around.push_back(&st);
        std::vector<Best> parts;
        for (auto& c : st.sub) { if (c.k == S_FOR || c.k == S_WHILE || c.k == S_DO) { Best q; pick(c, around, q); if (q.hot) parts.push_back(q); } else collect(c, around, parts); }
        if (lp) around.pop_back();
        int sum_ = 0; for (auto& p : parts) sum_ += p.hot;
        if (sum_ > best.hot) {       // several loops side by side: all of them
            if (parts.size() == 1) best = parts[0];
            else { Best m; m.hot = sum_; m.b = parts.front().b; m.e = parts.back().e; uint32_t at = m.b; for (auto& p : parts) { m.text += gap(at, p.b) + p.text; at = p.e; m.what += (m.what.empty() ? "" : "; ") + p.what; } best = m; }
        }
    }
    void collect(const Stmt& st, std::vector<const Stmt*>& around, std::vector<Best>& parts) { for (auto& c : st.sub) { if (c.k == S_FOR || c.k == S_WHILE || c.k == S_DO) { Best q; pick(c, around, q); if (q.hot) parts.push_back(q); } else collect(c, around, parts); } }
    std::string gap(uint32_t b, uint32_t e) const { return b < e ? std::string(s.substr(T[b].off, T[e].off - T[b].off)) : std::string(); }
    static uint32_t T_count(const Stmt& s) { return s.e - s.b; }
    void emit(const Best& b) { cuts.push_back({T[b.b].off, (size_t)T[b.e - 1].off + T[b.e - 1].len, b.text}); if (report) report->push_back(fn + ": " + b.what); }

    bool clean_body(const Stmt& s) const {          // nothing that may not stand there twice
        if (s.k == S_ODD || s.k == S_LABEL || (s.k == S_DECL && s.stat)) return false;
        for (auto& c : s.sub) if (!clean_body(c)) return false;
        return true;
    }
    static int deepest(const Stmt& s) { int d = 0; for (auto& c : s.sub) d = std::max(d, deepest(c)); return d + (s.k == S_FOR || s.k == S_WHILE || s.k == S_DO); }

    // ---- writing the new loop ----
    std::map<std::pair<uint32_t, uint32_t>, std::string> reps; std::map<uint32_t, std::string> names_; std::map<uint32_t, int> alias;       // (begin, end) -> text; a token -> its new name; a token -> the expression it stands for
    std::string render(uint32_t b, uint32_t e) const {
        std::string r; uint32_t from = b;
        auto flush = [&](uint32_t to) { if (from < to) { r += s.substr(T[from].off, T[to - 1].off + T[to - 1].len - T[from].off); r += ' '; } };
        for (uint32_t i = b; i < e;) {
            auto it = reps.upper_bound({i, e});           // the longest replacement that starts here and ends in time
            if (it != reps.begin() && (--it)->first.first == i) { flush(i); r += " " + it->second + " "; i = from = it->first.second; continue; }
            auto f = names_.find(i); if (f != names_.end()) { flush(i); r += f->second + " "; from = ++i; continue; }
            auto al = alias.find(i); if (al != alias.end()) { flush(i); r += "(" + render(N[al->second].b, N[al->second].e) + ") "; from = ++i; continue; }
            i++;
        }
        flush(e); return r;
    }
    std::string rnode(int x) const { return render(N[x].b, N[x].e); }
    void put(uint32_t b, uint32_t e, const std::string& t) { reps[{b, e}] = t; }
    bool boolean(int x) const { const Node& q = N[x]; return q.k == N_LOGIC || (q.k == N_UN && is(q.op, "!")) || (q.k == N_BIN && (prec(q.op) == 5 || prec(q.op) == 6)); }
    Kind kind_of(int x) const {
        const Node& q = N[x]; long v; Kind k;
        if (q.k == N_ID) return q.sym >= 0 && !V[q.sym].bad ? V[q.sym].k : K_NONE;
        if (q.k == N_NUM) return number(q.op, v, k) ? k : K_NONE;
        if (q.k == N_CAST) return q.ck;
        if (q.k == N_COND) { const Kind a = kind_of(q.ch[1]), b = kind_of(q.ch[2]); return a == K_NONE || b == K_NONE ? K_NONE : kcommon(kpromote(a), kpromote(b)); }
        if (q.k == N_BIN && prec(q.op) >= 8) { const Kind a = kind_of(q.ch[0]), b = kind_of(q.ch[1]); return a == K_NONE || b == K_NONE ? K_NONE : kcommon(kpromote(a), kpromote(b)); }
        if (q.k == N_UN && !is(q.op, "!")) { const Kind a = kind_of(q.ch[0]); return a == K_NONE ? a : kpromote(a); }
        return K_NONE;
    }
    bool same_type(int a, int b) const {
        if (N[a].k == N_INDEX && N[b].k == N_INDEX) return text(N[N[a].ch[0]].b, N[N[a].ch[0]].e) == text(N[N[b].ch[0]].b, N[N[b].ch[0]].e);
        const Kind x = kind_of(a), y = kind_of(b); return x != K_NONE && kpromote(x) == kpromote(y);
    }
    void reduce(int x) {
        if (x < 0) return;
        const Node q = N[x]; const int t = truth(x);
        if (t >= 0 && !effects(x)) { put(q.b, q.e, t ? "1" : "0"); return; }
        if (q.k == N_LOGIC) {
            const int l = truth(q.ch[0]), r = truth(q.ch[1]); int keep = -1;
            if (l >= 0 && !effects(q.ch[0])) keep = q.ch[1]; else if (r >= 0 && !effects(q.ch[1])) keep = q.ch[0];
            if (keep >= 0) { reduce(keep); const std::string k = rnode(keep); put(q.b, q.e, boolean(keep) ? "(" + k + ")" : "!!(" + k + ")"); return; }
        }
        if (q.k == N_COND) {
            const int c = truth(q.ch[0]);
            if (c >= 0 && !effects(q.ch[0])) {
                const int a = q.ch[c ? 1 : 2]; reduce(a);
                put(q.b, q.e, same_type(q.ch[1], q.ch[2]) ? "(" + rnode(a) + ")" : std::string(c ? "(1 ? " : "(0 ? ") + rnode(q.ch[1]) + " : " + rnode(q.ch[2]) + ")"); return;
            }
        }
        for (int c : q.ch) reduce(c);
    }
    std::string on_break;
    void exits(const Stmt& st) { if (st.k == S_BREAK) { put(st.b, st.e, on_break); used_break = true; } if (st.k == S_FOR || st.k == S_WHILE || st.k == S_DO || st.k == S_SWITCH) return; for (auto& c : st.sub) exits(c); }
    bool used_break = false;
    std::set<uint32_t> named;      // declarations whose names are all replaced
    static bool jumps(const Stmt& s) { if (s.k == S_BREAK || s.k == S_CONTINUE || s.k == S_SWITCH || s.k == S_GOTO || s.k == S_RETURN) return true; for (auto& c : s.sub) if (jumps(c)) return true; return false; }
    bool declares(const Stmt& s) const { if (s.k == S_BLOCK) for (auto& c : s.sub) if (c.k == S_DECL && !named.count(c.b)) return true; return false; }
    // in_: inside an inner loop or switch; list: among statements, where nothing at all and several ones are possible
    void simplify(const Stmt& st, bool in_, bool list) {
        if (st.k == S_BREAK) { if (!in_) { put(st.b, st.e, on_break); used_break = true; } return; }
        if (st.k == S_DECL && named.count(st.b)) { reduce_dec(st); put(st.b, st.e, list ? "" : ";"); return; }
        if (st.k == S_IF) {
            const int t = truth(st.x);
            if (t >= 0) {
                std::string r = list ? "" : ";";
                if (t || st.sub.size() > 1) { const Stmt& c = st.sub[t ? 0 : 1]; r = inside(c, in_, list); if (c.k == S_IF) r = "{ " + r + "}"; }
                if (effects(st.x)) r = "{ " + rnode(N[st.x].ch[0]) + "; " + r + "}";
                put(st.b, st.e, r); return;
            }
        }
        if (st.k == S_FOR && unroll(st, list)) return;
        reduce(st.x); reduce(st.step); reduce_dec(st);
        const bool lp = st.k == S_FOR || st.k == S_WHILE || st.k == S_DO || st.k == S_SWITCH;
        for (auto& c : st.sub) simplify(c, in_ || lp, st.k == S_BLOCK);
    }
    void reduce_dec(const Stmt& st) { for (auto& d : st.dec) reduce(d.second); }
    std::string inside(const Stmt& c, bool in_, bool list) {        // the text of a statement, without its braces where those are not needed
        simplify(c, in_, list || c.k == S_BLOCK);
        return list && c.k == S_BLOCK && !declares(c) ? render(c.b + 1, c.e - 1) : render(c.b, c.e);
    }
    // An inner loop of a few passes is written out, so that the loop around it has no loop in it any more (3 x 3 filters). The code generator would do the same, later.
    bool unroll(const Stmt& st, bool list) {
        const Ctr* c = nullptr; for (auto& q : counters) if (q.b == st.b && q.e == st.e) c = &q;
        if (!c || !c->lo.c.empty() || !c->hi.c.empty() || st.sub[0].k != S_DECL || st.sub[0].dec.size() != 1 || st.step < 0 || N[st.step].k == N_COMMA || jumps(st.sub.back())) return false;
        const long a = c->by > 0 ? c->lo.k : c->hi.k, n_ = (c->hi.k - c->lo.k) / (c->by > 0 ? c->by : -c->by) + 1; if (c->hi.k < c->lo.k || n_ > 5) return false;
        const Stmt body = st.sub.back(); std::string r; const int v = c->var; const long by = c->by; const auto names0 = names_; const auto reps0 = reps;
        for (long q = 0; q < n_; q++) {
            const long x = a + q * by; for (auto& y : N) if (y.k == N_ID && y.sym == v && y.b >= st.b && y.e <= st.e) names_[y.op] = (x < 0 ? "(" : "") + std::to_string(x) + (V[v].k == K_U32 ? "U" : V[v].k == K_I64 ? "L" : V[v].k == K_U64 ? "UL" : "") + (x < 0 ? ")" : "");
            r += inside(body, true, true) + " "; if (r.size() > 3000) { names_ = names0; reps = reps0; return false; }
        }
        names_ = names0; put(st.b, st.e, list ? r : "{ " + r + "}"); return true;
    }
    // `int k = i + j;` that the copy never changes: another name for the sum. Its uses get the sum, so that the later stages see subscripts that are linear in the counters
    struct Fwd { const Stmt* st; int var, x; }; std::vector<Fwd> fwd;
    bool gone_(uint32_t t) const { for (auto& d : dead) if (d.first <= t && t < d.second) return true; return false; }
    std::vector<std::pair<uint32_t, uint32_t>> dead;      // tokens that the copy does not have
    bool still(int x, const Stmt& lp, const Stmt& d, int cnt, int& ops) const {
        const Node& q = N[x]; long v; Kind k;
        if (truth(x) >= 0) return false;
        if (q.k == N_NUM) return number(q.op, v, k);
        if (q.k == N_BIN && prec(q.op) >= 8 && !is(q.op, "/") && !is(q.op, "%")) { ops++; return still(q.ch[0], lp, d, cnt, ops) && still(q.ch[1], lp, d, cnt, ops); }
        if (q.k == N_COND && truth(q.ch[0]) >= 0) return same_type(q.ch[1], q.ch[2]) && !effects(q.ch[0]) && still(q.ch[truth(q.ch[0]) ? 1 : 2], lp, d, cnt, ops);
        if (q.k != N_ID || q.sym < 0 || !tracked(q.sym) || ksize(V[q.sym].k) < 4) return false;
        for (size_t o = 0; o < V.size(); o++) if ((int)o != q.sym && V[o].name == V[q.sym].name && V[o].at >= lp.b && V[o].at < lp.e) return false;      // (means something else further in)
        if (q.sym == cnt || !lset.count(q.sym)) return true;
        for (auto& f : fwd) if (f.var == q.sym) return true;
        for (auto& c : counters) if (c.var == q.sym && c.b <= d.b && d.e <= c.e) return true;
        return false;
    }
    void bury_x(int x) {
        if (x < 0) return;
        const Node& q = N[x]; const int t = truth(x);
        if (t >= 0 && !effects(x)) { dead.push_back({q.b, q.e}); return; }
        if (q.k == N_COND && truth(q.ch[0]) >= 0) { const int o = q.ch[truth(q.ch[0]) ? 2 : 1]; if (same_type(q.ch[1], q.ch[2])) dead.push_back({N[o].b, N[o].e}); }
        for (int c : q.ch) bury_x(c);
    }
    void bury(const Stmt& st) {
        const int t = st.k == S_IF ? truth(st.x) : -1;
        bury_x(st.x); bury_x(st.step); for (auto& d : st.dec) bury_x(d.second);
        for (size_t k = 0; k < st.sub.size(); k++) if (t >= 0 && (int)k != 1 - t) dead.push_back({st.sub[k].b, st.sub[k].e}); else bury(st.sub[k]);      // (sub 0: what a yes runs)
    }
    void forward(const Stmt& lp, const Stmt& st, int cnt) {
        if (st.k == S_DECL && !gone_(st.b)) {
            std::vector<int> ok;
            for (auto& d : st.dec) {
                const int v = d.first; int ops = 0; if (d.second < 0 || !tracked(v) || ksize(V[v].k) < 4 || kind_of(d.second) != V[v].k || !still(d.second, lp, st, cnt, ops) || ops > 4) break;
                bool once = true; for (auto& x : N) if ((x.k == N_ASSIGN || x.k == N_INC) && N[x.ch[0]].k == N_ID && N[x.ch[0]].sym == v && !gone_(x.b)) once = false;
                if (!once) break;
                fwd.push_back({&st, v, d.second}); ok.push_back(v);
                for (auto& x : N) if (x.k == N_ID && x.sym == v) alias[x.op] = d.second;
            }
            if (ok.size() == st.dec.size()) named.insert(st.b);
            else for (int v : ok) for (auto& x : N) if (x.k == N_ID && x.sym == v) alias.erase(x.op);      // (all of a declaration or nothing)
            if (ok.size() != st.dec.size()) fwd.resize(fwd.size() - ok.size());
            return;
        }
        for (auto& c : st.sub) forward(lp, c, cnt);
    }

    // the form that is >= 0 as long as a loop goes on
    bool goes_on(Env& env, int x, Form& h) {
        if (x < 0) return false;
        const Node q = N[x];
        if (q.k == N_LOGIC) return is(q.op, "&&") && (goes_on(env, q.ch[0], h) || goes_on(env, q.ch[1], h));
        if (effects(x)) return false;
        Val a, b; std::string o = "!=";
        if (q.k == N_BIN && (prec(q.op) == 5 || prec(q.op) == 6)) { a = eval(env, q.ch[0]); b = eval(env, q.ch[1]); o = std::string(tx(q.op)); } else { a = eval(env, x); b = num(0); }
        if (!a.ok || !b.ok || o == "==") return false;
        a = promote(a); b = promote(b); const Kind k = kcommon(a.k, b.k); a = to(a, k); b = to(b, k); exact(a); exact(b);
        const Form f = add(a.f, b.f, -1); long d = 0; for (auto& c : f.c) if (Y[c.first].t == Sm::START) { auto w = delta.find(Y[c.first].var); if (w != delta.end()) d += c.second * w->second; }
        if (o == "<" || (o == "!=" && d > 0)) h = add(mul(f, -1), cst(1), -1); else if (o == "<=") h = mul(f, -1); else if (o == ">" || o == "!=") h = add(f, cst(1), -1); else h = f;
        return !h.big;
    }
    static std::string num_text(long v) { return v < 0 ? "(" + std::to_string(v) + "L)" : std::to_string(v) + "L"; }
    std::string form_text(const Form& f) const {
        std::string r; for (auto& c : f.c) { if (!r.empty()) r += " + "; if (c.second != 1) r += num_text(c.second) + " * "; r += "(long)(" + Y[c.first].text + ")"; }
        if (f.k || r.empty()) r += (r.empty() ? "" : " + ") + num_text(f.k);
        return "(" + r + ")";
    }
    std::string range_ok(const std::string& x, Kind k) const { return k == K_U64 ? "(unsigned long)(" + x + ") < (1UL << 60)" : "(unsigned long)(" + x + ") + (1UL << 60) < (1UL << 61)"; }

    bool ban(const std::vector<int>& nodes) { const size_t n0 = banned.size(); for (int x : nodes) banned.insert(x); return banned.size() > n0; }

    bool cut(const Stmt& lp, const std::vector<const Stmt*>& around, Best& out) {
        if (!clean_body(lp) || lp.sub.empty()) return false;
        for (uint32_t i = lp.b; i < lp.e; i++) if (T[i].kind == T_STR && T[i].c0 == '#') return false;
        const Stmt& body = lp.sub.back(); const uint32_t from = lp.k == S_FOR ? lp.sub[0].e : lp.b;
        if (lp.x >= 0 && effects(lp.x)) return false;
        L = &lp; lset = changed(from, lp.e); deciding = false; dec.clear(); banned.clear(); delta.clear(); outer.clear(); inits.clear(); self = Around(); counters.clear(); odd = false; level = depth = in_switch = 0;
        // the loops around it
        for (const Stmt* m : around) {
            Around a; a.var = -1; a.has_init = a.has_h = false; a.step = 0; Env e; int c; Val B; std::string rel;
            if (m->k == S_FOR) { walk(e, m->sub[0]); if (head(*m, e, c, B, rel) && fixed_step(*m, c, a.step)) {
                a.var = c; auto i0 = e.find(c); if (i0 != e.end() && i0->second.ok) { a.init = i0->second.f; a.has_init = true; }
                Env e1; Val v = read(e1, c); if (v.ok) { a.has_h = true; a.h = add(B.f, v.f, -1); } } }
            outer.push_back(a);
        }
        // how much everything moves in one pass
        auto pass = [&](Env& e) { conts.clear(); seen_break = false; level = depth = in_switch = 0; has_loop = loop_in(body); if (lp.x >= 0) { const bool dd = deciding; deciding = false; test(e, lp.x); deciding = dd; } if (walk(e, body)) conts.push_back(e); };
        Env e0; pass(e0); if (odd || conts.empty()) return false;
        Env m = conts[0]; for (size_t q = 1; q < conts.size(); q++) m = merge(m, conts[q]);
        if (lp.step >= 0) eval(m, lp.step);
        for (int v : lset) { if (!tracked(v) || (V[v].at >= from && V[v].at < lp.e)) continue; const Val x = read(m, v); const int y = sym_of(Sm::START, std::string(V[v].name), V[v].k, v, {v}); if (x.ok && x.f.c.size() == 1 && x.f.c.count(y) && x.f.c.at(y) == 1) delta[v] = x.f.k; }
        if (delta.empty()) return false;
        Env ei; if (lp.k == S_FOR) walk(ei, lp.sub[0]);
        for (auto& x : ei) if (x.second.ok) inits[x.first] = x.second.f;
        { Env e; self.has_h = goes_on(e, lp.x, self.h); }
        dec.clear();
        for (int round = 0; round < 8; round++) {
            dec.clear(); guards.clear(); hot = nsize = nexit = 0; plain_calls = true; counters.clear(); deciding = true;
            Env e; pass(e); deciding = false;
            if (!hot || !plain_calls) return false;
            std::vector<int> drop; const int r = plan(lp, body, out, drop);
            if (r >= 0) return r;
            if (!ban(drop)) return false;
        }
        return false;
    }
    std::map<int, Form> inits;

    // 1: written, 0: not worth it, -1: without the questions in drop it may be
    int plan(const Stmt& lp, const Stmt& body, Best& out, std::vector<int>& drop) {
        int cnt = -1; Val B; std::string rel; long by = 0; Env e; bool counted = false;
        if (lp.k == S_FOR && head(lp, e, cnt, B, rel) && fixed_step(lp, cnt, by) && by > 0 && step_only(lp, cnt) && (rel == "<" || rel == "<=")) {
            counted = B.need == 0 && B.ob.empty() && lset.count(cnt); for (auto& c : B.f.c) if (Y[c.first].t != Sm::INV) counted = false;
            const Kind bk = kpromote(B.k), vk = kpromote(V[cnt].k); if (kunsigned(bk) != kunsigned(vk) && !(B.f.c.empty() && B.f.k >= 0)) counted = false;
        }
        std::map<std::map<int, long>, Form> uniq; std::map<std::map<int, long>, std::vector<int>> src;
        for (auto& g : guards) { auto f = uniq.find(g.g.c); if (f == uniq.end()) uniq[g.g.c] = g.g; else f->second.k = std::min(f->second.k, g.g.k); src[g.g.c].push_back(g.node); }
        if (uniq.size() > 10) return 0;
        for (auto& u : uniq) if (u.first.empty() && u.second.k < 0) { drop = src[u.first]; return -1; }
        std::set<int> syms; std::string late, early, still, decl; const std::string id = std::to_string(serial); int nlate = 0, nearly = 0, tmp = 0;
        const std::string S = "__gcS" + id, E = "__gcE" + id, C = "__gcc" + id, X = "__gcX" + id, lab = "__gcb" + id, lo = "__gcl" + id, hi = "__gch" + id;
        std::vector<std::string> tests;
        const int cy = cnt >= 0 ? sym_of(Sm::START, std::string(V[cnt].name), V[cnt].k, cnt, {cnt}) : -1;
        for (auto& u : uniq) {
            if (u.first.empty()) continue;
            const Form& g = u.second; long d = 0; int nst = 0, st = -1;
            for (auto& c : g.c) { syms.insert(c.first); if (Y[c.first].t == Sm::START) { auto q = delta.find(Y[c.first].var); if (q == delta.end()) { drop = src[u.first]; return -1; } d += c.second * q->second; nst++; st = c.first; } }
            if (counted) {
                // everything that moves as so many times the counter: w = w0 + r * (v - v0), and here v0 and w0 are the values in front of the loop
                long a = 0, at0 = 0; Form g0 = g; g0.c.erase(cy); bool ok = true;      // at0: how often v0 itself stands in what does not move
                for (auto& c : g.c) if (Y[c.first].t == Sm::START) { const long dw = delta[Y[c.first].var]; if (dw % by) { ok = false; break; } const long r = dw / by; a += c.second * r; if (c.first != cy) at0 -= c.second * r; }      // (the counter: r = 1, v0 cancels)
                if (!ok) { drop = src[u.first]; return -1; }
                if (at0) g0.c[cy] = at0;
                const std::string t = form_text(g0), A = num_text(a < 0 ? -a : a);
                if (!a) tests.push_back(t + " >= 0");
                else {
                    const std::string q = "__gcg" + id + "_" + std::to_string(tmp++); decl += "long " + q + " = " + t + "; ";
                    if (a > 0) { nlate++; const std::string l = a == 1 ? "-" + q : "(-" + q + " > 0 ? (-" + q + " + " + num_text(a - 1) + ") / " + A + " : -" + q + " / " + A + ")"; decl += "if (" + lo + " < " + l + ") " + lo + " = " + l + "; "; }
                    else { nearly++; if (a != -1) { tests.push_back(t + " >= 0"); } const std::string l = a == -1 ? q : q + " / " + A; decl += "if (" + hi + " > " + l + " + 1) " + hi + " = " + l + " + 1; "; }
                }
            } else {
                if (nst > 1 || d > 0 || (nst && g.c.at(st) != 1 && g.c.at(st) != -1)) { drop = src[u.first]; return -1; }
                if (!nst || d == 0) { tests.push_back(form_text(g) + " >= 0"); continue; }
                const std::string& w = Y[st].text; const bool up = g.c.at(st) == -1, un = kunsigned(Y[st].k); Form g0 = g; g0.c.erase(st); nearly++;
                if (g0.c.empty()) {
                    const long v = up ? g0.k : -g0.k;
                    if (un && v < 0) { if (up) { drop = src[u.first]; return -1; } continue; }
                    early += (early.empty() ? "" : " && ") + w + (up ? " <= " : " >= ") + (v >= kmin(K_I32) && v <= kmax(K_I32) ? std::to_string(v) : num_text(v));
                } else {
                    const std::string q = "__gcg" + id + "_" + std::to_string(tmp++); decl += "long " + q + " = " + (up ? "" : "-") + form_text(g0) + "; ";
                    if (un && !up) decl += "if (" + q + " < 0) " + q + " = 0; ";
                    early += (early.empty() ? "" : " && ") + std::string("(long)") + w + (up ? " <= " : " >= ") + q;
                }
            }
        }
        if (!nlate && !nearly && tests.empty()) return 0;
        // ---- what the compiler has to confirm ----
        std::set<int> vars; std::string ct, rt; std::set<std::string> once;
        auto conf = [&](const std::string& t, Kind k) { if (once.insert(t).second) ct += (ct.empty() ? "" : " && ") + kcheck(t, k); };
        if (counted) { for (auto& c : B.f.c) syms.insert(c.first); if (cy >= 0) syms.insert(cy); conf("(" + text(N[N[lp.x].ch[1]].b, N[N[lp.x].ch[1]].e) + ")", B.k); }
        for (int y : syms) { conf(Y[y].text, Y[y].k); for (int v : Y[y].vars) { vars.insert(v); conf(std::string(V[v].name), V[v].k); } if (ksize(Y[y].k) == 8) rt += (rt.empty() ? "" : " && ") + range_ok(Y[y].text, Y[y].k); }
        // inner counters narrower than int as int: the later stages know those
        std::map<int, std::string> nick; std::string before, after;
        if (counted) for (auto& c : counters) {
            if (ksize(V[c.var].k) >= 4 || nick.count(c.var) || (V[c.var].at >= lp.b && V[c.var].at < lp.e)) continue;
            bool all = true; for (auto& x : N) if ((x.k == N_ASSIGN || x.k == N_INC) && x.b >= lp.b && x.e <= lp.e && N[x.ch[0]].k == N_ID && N[x.ch[0]].sym == c.var) { bool in_one = false; for (auto& d : counters) if (d.var == c.var && x.b >= d.b && x.e <= d.e) in_one = true; all &= in_one; }
            if (!all) continue;
            const std::string nm = "__gcn" + id + "_" + std::to_string(nick.size()); nick[c.var] = nm; vars.insert(c.var); conf(std::string(V[c.var].name), V[c.var].k);
            before += "int " + nm + " = " + std::string(V[c.var].name) + "; "; after += std::string(V[c.var].name) + " = " + nm + "; ";
        }
        if (vars.empty()) return 0;
        ct += " && __builtin_gpucc_vec(" + std::to_string((int)VI_ISREG) + ",0,0,0,0,0"; for (int v : vars) ct += "," + std::string(V[v].name); ct += ")";
        for (auto& t : tests) rt += (rt.empty() ? "" : " && ") + t;
        if (rt.empty()) rt = "1";
        // ---- the texts ----
        const std::string init = lp.k == S_FOR ? text(lp.sub[0].b, lp.sub[0].e) + " " : ""; 
        const std::string cond_ = lp.x >= 0 ? text(N[lp.x].b, N[lp.x].e) : "", step_ = lp.step >= 0 ? text(N[lp.step].b, N[lp.step].e) : "";
        used_break = false; reps.clear(); names_.clear(); alias.clear(); named.clear(); on_break = "goto " + lab + ";";
        std::string first = text(body.b, body.e), t; 
        if (counted && nlate) { exits(body); first = render(body.b, body.e); reps.clear(); }
        const int depth_ = deepest(body); std::string vn;
        if (counted) {
            vn = std::string(V[cnt].name); nick[cnt] = C; on_break = "{ " + vn + " = " + C + "; " + after + "goto " + lab + "; }";
            for (auto& x : N) if (x.k == N_ID && x.b >= lp.b && x.e <= lp.e && x.sym >= 0) { auto k = nick.find(x.sym); if (k != nick.end()) names_[x.op] = k->second; }
        }
        fwd.clear(); alias.clear(); named.clear(); dead.clear(); bury(body); forward(lp, body, counted ? cnt : -1); simplify(body, false, false);
        const std::string clean = render(body.b, body.e), cstep = lp.step >= 0 ? render(N[lp.step].b, N[lp.step].e) : "";
        names_.clear();
        if (counted && hot < 2 && !depth_ && jumps(body)) return 0;       // one question in a loop that may leave early: never a vector loop, often over before the middle (SIBsim4 `greedy`: +5% cycles)
        if (counted) {
            const Kind vk = V[cnt].k, pk = kpromote(vk), ck = kcommon(pk, kpromote(B.k)); const std::string PT = cname(pk), bt = "(" + text(N[N[lp.x].ch[1]].b, N[N[lp.x].ch[1]].e) + ")"; const bool incl = rel == "<=";
            if (B.f.c.empty() && inits.count(cnt) && inits[cnt].c.empty() && B.f.k - inits[cnt].k < (depth_ ? 8 : 16) * by) return 0;
            std::string guard = "if (" + ct + ") { if (" + rt + ") { long " + lo + " = (long)" + vn + ", " + hi + " = (long)" + bt + (incl ? " + 1" : "") + "; " + decl;
            std::string go = hi + " - " + lo + " >= " + std::to_string((depth_ ? 4 : 8) * by) + "L"; if (ksize(vk) < 8 && vk != K_I32) go += " && " + hi + " + " + std::to_string(by) + "L <= " + num_text(kmax(vk)); else if (vk == K_I32 && ksize(ck) == 8) go += " && " + hi + " <= " + num_text(kmax(vk));
            const std::string run = "{ " + PT + " " + C + "; " + before + "for (" + C + " = " + vn + "; " + C + " < " + E + "; " + cstep + ") " + clean + vn + " = " + C + "; " + after + "} ";
            t = "{ " + init + PT + " " + E + " = " + vn + "; ";
            if (!nlate) t += guard + "if (" + go + ") " + E + " = (" + PT + ")" + hi + "; } } " + "if (" + vn + " < " + E + ") " + run + "for (; " + cond_ + "; " + step_ + ") " + first;
            else if (!incl) {
                const std::string TT = cname(ck);
                t += TT + " " + X + " = (" + TT + ")" + bt + ", " + S + " = " + X + "; " + guard + "if (" + go + ") { " + S + " = (" + TT + ")" + lo + "; " + E + " = (" + PT + ")" + hi + "; } } } for (;;) { for (; " + vn + " < " + S + "; " + step_ + ") " + first +
                     " if (!(" + vn + " < " + X + ")) break; " + run + S + " = " + X + "; }";
            } else
                t += "long " + S + " = 0; int " + X + " = 1; " + guard + "if (" + go + ") { " + S + " = " + lo + "; " + X + " = 0; " + E + " = (" + PT + ")" + hi + "; } } } for (;;) { for (; (" + cond_ + ") && (" + X + " || (long)" + vn + " < " + S + "); " + step_ + ") " + first +
                     " if (!(" + cond_ + ")) break; " + run + X + " = 1; }";
        } else {
            if (nsize + nexit < 2) return 0;          // one question, predicted right but once: a copy of the loop gains nothing (uudecode: -3.7% instructions, +8% cycles)
            // the test of the loop itself, as far as the guards do not say it
            std::string rest; if (lp.x >= 0) { Env e2; rest = not_implied(e2, lp.x, uniq); }
            std::string c = early; if (!rest.empty()) c += (c.empty() ? "" : " && ") + ("(" + rest + ")");
            t = "{ " + init + "if (" + ct + ") { if (" + rt + ") { " + decl + "for (; " + c + "; " + cstep + ") " + clean + " } } for (; " + cond_ + "; " + step_ + ") " + first;
        }
        t += used_break ? " " + lab + ": ; }" : " }";
        for (char& c : t) if (c == '\n') c = ' ';
        serial++; out.text = t; out.b = lp.b; out.e = lp.e; out.hot = hot;
        out.what = std::string(counted ? "edges" : "groups") + ": " + std::to_string(guards.size()) + " guards, " + std::to_string(hot) + " questions gone, " + (counted ? (nlate ? "three stretches" : "two stretches") : "two loops") + ", depth " + std::to_string(depth_ + 1) + ", " + std::to_string(lp.e - lp.b) + " tokens: " + text(lp.b, std::min(lp.b + 12, lp.e));
        for (char& c : out.what) if (c == '\n') c = ' ';
        if (counted ? !opt.edges : !opt.groups) return 0;
        return 1;
    }
    std::string not_implied(Env& env, int x, const std::map<std::map<int, long>, Form>& uniq) {
        const Node q = N[x];
        if (q.k == N_LOGIC && is(q.op, "&&")) { const std::string a = not_implied(env, q.ch[0], uniq), b = not_implied(env, q.ch[1], uniq); return a.empty() ? b : b.empty() ? a : "(" + a + ") && (" + b + ")"; }
        Form h; if (goes_on(env, x, h)) { auto f = uniq.find(h.c); if (f != uniq.end() && f->second.k <= h.k && !(q.k == N_BIN && is(q.op, "!="))) return ""; }
        return text(q.b, q.e);
    }
};

// Returns the number of loops cut; out is then the new text. toks: the tokens of src, when somebody has them; they come back when nothing changed.
inline int rewrite(sv src, std::string& out, const Options& opt, std::vector<std::string>* report = nullptr, std::vector<Tok>* toks = nullptr) {
    Pass p(src, opt, toks);
    int n = p.run(out, report);
    if (toks) { if (n) toks->clear(); else toks->swap(p.T); }
    std::map<std::string, int> left = std::move(p.left_);
    for (int round = 1; round < 3 && !left.empty(); round++) {          // functions in which one thing was done are read again for the next
        Options o2 = opt; o2.round = round; o2.still = false; o2.only = &left;
        std::string next; Pass q(out, o2, nullptr);
        if (q.run(next, report)) out = std::move(next);
        left = std::move(q.left_);
    }
    return n;
}

}  // namespace gpucc_cut
