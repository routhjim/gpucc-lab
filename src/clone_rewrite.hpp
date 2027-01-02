// clone_rewrite.hpp: one copy of a static function per set of constant arguments (docs/inlining.md).
//
// Host code, runs on the preprocessed text in front of the loop vectoriser. A call `f(d, 8, a, b)` of a static function whose parameter 1 bounds a
// loop becomes a call of a copy of f in which that parameter is the number 8: the loop has a constant trip count there, which the vectoriser and
// the unrolling turn into straight-line code. Everything the pass is not sure about leaves the call as it is.
//
// Functions the source wants in line (always_inline) are templates more often than not: f(.., mls, mode) is called with numbers and enumeration
// constants only, and tests them in its loops. One with a loop is too long for the code generator to put in line, so it gets its copies here, whatever
// the type of the parameter, if a number for it decides a test, in the function or in one that it hands the parameter on to.
#pragma once
#include <algorithm>
#include <cstring>
#include <map>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#include "gpu_vec_rewrite.hpp"     // the tokenizer

namespace gpucc_clone {
using gpucc_vec::Tok;
using gpucc_vec::T_ID; using gpucc_vec::T_NUM; using gpucc_vec::T_PUNCT; using gpucc_vec::T_STR;

struct Options {
    uint32_t max_toks = 200;      // largest body copied
    uint32_t max_sets = 12;       // copies of one function
    uint32_t growth = 50;         // all copies of a file together: 1/growth of its tokens in function bodies ...
    uint32_t floor_toks = 4000;   // ... but at least so many
    bool branches = false;        // also parameters that only control an `if`, `switch` or `?:`
    uint32_t forced_min = 100, forced_max = 8000;   // always_inline functions: smaller ones are put in line anyway
    uint32_t forced_sets = 64, forced_toks = 200000;
};

class Pass {
public:
    Pass(std::string_view src, const Options& o) : s(src), opt(o) {}
    uint64_t forced_spent = 0;    // tokens in copies of always_inline functions, all rounds
    bool more = false;            // a copy passes its number on to another candidate: one more round
    std::vector<Tok> T;
    // returns the number of calls changed
    int run(std::string& out, int round, uint64_t& spent, std::vector<std::string>* report) {
        T.reserve(s.size() / 4);
        gpucc_vec::lex(s, T);
        n = (uint32_t)T.size();
        scan();
        if (fns.empty()) return 0;
        uses();
        bool any = false;
        for (auto& f : fns) if (f.good && called(f)) { analyse(f); any = true; }
        if (!any) return 0;
        return emit(out, round, spent, report);
    }

private:
    struct Param { std::string_view name; bool uns = false, ok = false, loop = false, branch = false, cast = false; uint32_t a = 0, b = 0; };
    struct Call { uint32_t at; std::vector<std::pair<uint32_t, uint32_t>> args; uint32_t close; };
    struct Fn { uint32_t s, name, lp, rp, lb, rb; std::vector<Param> ps; std::vector<Call> calls; bool good = true, forced = false; };
    struct Def { uint32_t lp, rp, lb, rb; };
    std::string_view s; Options opt; uint32_t n = 0;
    std::vector<Fn> fns; std::unordered_map<std::string_view, int> by_name; uint64_t body_toks = 0;
    std::unordered_map<std::string_view, Def> defs;               // every function with a body (for the parameters that are handed on)
    std::unordered_map<std::string_view, uint32_t> enums, seen;   // constants of the enumerations at file scope: where; first place of a name

    std::string_view tx(uint32_t i) const { return s.substr(T[i].off, T[i].len); }
    bool is(uint32_t i, const char* p) const { return i < n && T[i].c0 == p[0] && T[i].kind != T_STR && tx(i) == p; }
    uint32_t close(uint32_t i) const {       // the bracket that belongs to the one at i
        int d = 0;
        for (; i < n; i++) {
            if (T[i].kind != T_PUNCT) continue;
            const char c = T[i].c0;
            if (c == '(' || c == '[' || c == '{') d++;
            else if ((c == ')' || c == ']' || c == '}') && --d == 0) return i;
        }
        return n;
    }
    // static functions with plain parameter lists
    void scan() {
        uint32_t i = 0, from = 0; bool in_ext = false;
        while (i < n) {
            if (is(i, ";")) { from = ++i; continue; }
            if (is(i, "}") && in_ext) { in_ext = false; from = ++i; continue; }
            if (is(i, "(") || is(i, "[")) { i = close(i) + 1; continue; }
            if (!is(i, "{")) { i++; continue; }
            if (i >= from + 2 && i == from + 2 && is(from, "extern") && T[from + 1].kind == T_STR) { in_ext = true; from = ++i; continue; }
            const uint32_t e = close(i);
            if (e >= n) return;
            if (i > from + 2 && is(i - 1, ")")) {
                // `.. name ( params ) {`: the first bracket group of the declaration that is not an attribute
                uint32_t q = from; bool st = false, bad = false, forced = false, bad_f = false;
                while (q < i && !is(q, "(")) {
                    if (is(q, "__attribute__") || is(q, "__attribute")) { if (!fine_attr(q + 1, close(q + 1))) bad = true; if (!forced_attr(q + 1, close(q + 1), forced)) bad_f = true; q = close(q + 1) + 1; continue; }
                    if (is(q, "static")) st = true;
                    if (is(q, "=") || is(q, "typeof") || is(q, "__typeof__") || is(q, "_Alignas") || is(q, "__asm__") || is(q, "asm")) bad = bad_f = true;
                    q++;
                }
                if (q < i && close(q) == i - 1) {
                    body_toks += e - i;
                    if (q > from && T[q - 1].kind == T_ID) defs[tx(q - 1)] = Def{q, i - 1, i, e};
                    if (st && forced && !bad_f && q > from + 1 && T[q - 1].kind == T_ID && e - i >= opt.forced_min && e - i <= opt.forced_max && has_loop(i, e)) {
                        Fn f; f.s = from; f.name = q - 1; f.lp = q; f.rp = i - 1; f.lb = i; f.rb = e; f.forced = true;
                        if (params(f)) { by_name[tx(f.name)] = (int)fns.size(); fns.push_back(std::move(f)); }
                    }
                    if (st && !bad && q > from + 1 && T[q - 1].kind == T_ID && !is(q - 1, "main") && e - i <= opt.max_toks) {
                        Fn f; f.s = from; f.name = q - 1; f.lp = q; f.rp = i - 1; f.lb = i; f.rb = e;
                        if (params(f) && (opt.branches || counted(f))) { by_name[tx(f.name)] = (int)fns.size(); fns.push_back(std::move(f)); }
                    }
                }
            }
            // (a type or an initialiser goes on to its `;`)
            const bool fn = i > from && is(i - 1, ")");
            if (!fn && (is(i - 1, "enum") || (i >= from + 2 && is(i - 2, "enum"))))
                for (uint32_t k = i + 1; k < e; k++) {
                    if (T[k].kind == T_ID) enums.emplace(tx(k), k);
                    while (k < e && !is(k, ",")) k = is(k, "(") || is(k, "[") || is(k, "{") ? close(k) + 1 : k + 1;
                }
            i = e + 1;
            if (fn) from = i;
        }
    }
    // `for (v = number; v < p; ..)` at token i with a parameter p in question: a constant trip count once p is a number
    Param* bound(Fn& f, uint32_t i) {
        uint32_t c = i + 2;
        while (c < f.rb && !is(c, ";") && !is(c, "{")) c++;
        if (c + 4 < f.rb && T[c - 1].kind == T_NUM && is(c - 2, "=") && T[c + 1].kind == T_ID && (is(c + 2, "<") || is(c + 2, "<=")) && T[c + 3].kind == T_ID && is(c + 4, ";") && tx(c + 1) == tx(c - 3)) return param(f, c + 3);
        return nullptr;
    }
    bool counted(Fn& f) {
        bool any = false;
        for (uint32_t i = f.lb; i + 8 < f.rb; i++) if (T[i].c0 == 'f' && is(i, "for") && is(i + 1, "(")) if (Param* p = bound(f, i)) { p->loop = true; any = true; }
        return any;
    }
    bool fine_attr(uint32_t a, uint32_t e) const {
        for (uint32_t i = a + 1; i < e; i++) if (T[i].kind == T_ID && !is(i, "unused") && !is(i, "__unused__") && !is(i, "nothrow") && !is(i, "__nothrow__")) return false;
        return true;             // (always_inline, noinline, section, target, ..: left alone)
    }
    bool forced_attr(uint32_t a, uint32_t e, bool& forced) const {
        for (uint32_t i = a + 1; i < e; i++) {
            if (T[i].kind != T_ID) continue;
            if (is(i, "always_inline") || is(i, "__always_inline__")) forced = true;
            else if (is(i, "no_sanitize") || is(i, "__no_sanitize__")) { if (is(i + 1, "(")) i = close(i + 1); }
            else if (!is(i, "unused") && !is(i, "__unused__") && !is(i, "nothrow") && !is(i, "__nothrow__")) return false;
        }
        return true;
    }
    bool has_loop(uint32_t a, uint32_t e) const {
        for (uint32_t i = a; i < e; i++) if (T[i].kind == T_ID && (is(i, "for") || is(i, "while") || is(i, "goto"))) return true;
        return false;
    }
    // Is `name` part of a condition between tokens a and e, or is it handed to a function in which it is?
    bool tested(std::string_view name, uint32_t a, uint32_t e, int depth) const {
        uint32_t cond = a;                                            // end of the condition we are in
        for (uint32_t i = a; i < e; i++) {
            if (T[i].kind != T_ID) continue;
            if ((is(i, "if") || is(i, "switch") || is(i, "while") || is(i, "for")) && is(i + 1, "(")) { cond = std::max(cond, close(i + 1)); continue; }
            if (tx(i) != name || is(i - 1, ".") || is(i - 1, "->")) continue;
            if (i < cond) return true;
            for (uint32_t k = i + 1; k < e && !is(k, ";") && !is(k, ",") && !is(k, "{"); k++) if (is(k, "?")) return true;
            if (depth == 0 || !(is(i - 1, ",") || is(i - 1, "(")) || !(is(i + 1, ",") || is(i + 1, ")"))) continue;
            uint32_t k = i, arg = 0; int d = 0;                       // the call it is an argument of
            while (k > a) {
                k--;
                if (is(k, ")") || is(k, "]") || is(k, "}")) d++;
                else if (is(k, "(") || is(k, "[") || is(k, "{")) { if (d-- == 0) break; }
                else if (d == 0 && is(k, ",")) arg++;
            }
            if (k <= a || !is(k, "(") || T[k - 1].kind != T_ID) continue;
            auto it = defs.find(tx(k - 1));
            if (it == defs.end()) continue;
            const Def& g = it->second;
            uint32_t at = 0;
            for (uint32_t x = g.lp + 1; x <= g.rp; x++) {
                if (x < g.rp && (is(x, "(") || is(x, "["))) { x = close(x); continue; }
                if (x < g.rp && !is(x, ",")) continue;
                if (at++ == arg) { if (T[x - 1].kind == T_ID && tested(tx(x - 1), g.lb, g.rb, depth - 1)) return true; break; }
            }
        }
        return false;
    }
    bool params(Fn& f) {
        uint32_t a = f.lp + 1; bool any = false;
        if (a >= f.rp) return false;
        for (uint32_t i = a; i <= f.rp; i++) {
            if (i < f.rp && (is(i, "(") || is(i, "["))) { i = close(i); continue; }
            if (i < f.rp && is(i, "...")) return false;
            if (i < f.rp && !is(i, ",")) continue;
            Param p; p.a = a; p.b = i;
            uint32_t b = i; int words = 0; bool plain = b > a + 1 && T[b - 1].kind == T_ID;
            bool is_int = false;
            for (uint32_t k = a; k + 1 < b && plain; k++) {
                if (is(k, "int")) { is_int = true; words++; } else if (is(k, "unsigned")) { p.uns = true; words++; } else if (!is(k, "const") && !is(k, "signed")) plain = false;
            }
            p.ok = plain && words > 0 && (is_int || p.uns) && !is(b - 1, "int") && !is(b - 1, "unsigned") && !is(b - 1, "const");
            if (b > a && T[b - 1].kind == T_ID) p.name = tx(b - 1);
            if (f.forced) {                                           // of any type: the number is written as ((type)5)
                p.ok = b > a + 1; p.cast = true;
                for (uint32_t k = a; k < b; k++) if (T[k].kind != T_ID || is(k, "volatile") || is(k, "_Atomic") || is(k, "register") || is(k, "struct") || is(k, "union") || is(k, "__attribute__")) p.ok = false;
            }
            any |= p.ok;
            f.ps.push_back(p); a = i + 1;
        }
        return any;
    }
    Param* param(Fn& f, uint32_t i) { for (auto& p : f.ps) if (p.ok && p.name == tx(i)) return &p; return nullptr; }
    static bool operator_word(std::string_view w) { return w == "return" || w == "case" || w == "else" || w == "do" || w == "sizeof"; }
    bool assign_op(uint32_t i) const {
        static const char* const as[] = {"=", "+=", "-=", "++", "--", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="};
        for (auto* x : as) if (is(i, x)) return true;
        return false;
    }
    void analyse(Fn& f) {
        if (f.forced) for (auto& p : f.ps) if (p.ok) p.branch = tested(p.name, f.lb, f.rb, 3);
        for (uint32_t i = f.lb; i < f.rb && f.good; i++) {
            if (T[i].kind == T_STR) continue;
            if (T[i].c0 == '#') { f.good = false; break; }           // (a pragma needs its own line)
            if (T[i].kind != T_ID) { if (is(i, "&&") && i + 1 < f.rb && T[i + 1].kind == T_ID && !(T[i - 1].kind == T_ID || T[i - 1].kind == T_NUM || is(i - 1, ")") || is(i - 1, "]") || is(i - 1, "}"))) f.good = false; continue; }
            const std::string_view w = tx(i);
            static const char* const no[] = {"static", "asm", "__asm__", "__asm", "__func__", "__FUNCTION__", "__PRETTY_FUNCTION__", "_Generic", "typeof", "__typeof__", "__typeof", "__auto_type",
                                             "struct", "union", "enum", "extern", "__label__", "_Pragma", "__builtin_gpucc_vec", "_Static_assert", "__builtin_choose_expr", "__builtin_types_compatible_p"};
            for (auto* x : no) if (w == x) {
                if ((w == "struct" || w == "union" || w == "enum") && i + 1 < f.rb && T[i + 1].kind == T_ID && !is(i + 2, "{")) break;       // (a use of the type, no definition)
                f.good = false; break;
            }
            if (w == tx(f.name)) f.good = false;                     // recursive, or the name is used for something else
            if (w == "for" || w == "while" || w == "if" || w == "switch") {
                const uint32_t e = close(i + 1);
                if (opt.branches) for (uint32_t k = i + 2; k < e; k++) if (T[k].kind == T_ID) if (Param* p = param(f, k)) p->branch = true;
                continue;
            }
            Param* p = param(f, i);
            if (!p) continue;
            if (is(i - 1, ".") || is(i - 1, "->")) continue;         // a member of that name
            bool bad = assign_op(i + 1) || is(i + 1, "[") || is(i + 1, "(") || is(i - 1, "++") || is(i - 1, "--");
            if (T[i - 1].kind == T_ID && !operator_word(tx(i - 1))) bad = true;                            // a declaration, `goto`
            if (is(i + 1, ":") && (is(i - 1, ";") || is(i - 1, "{") || is(i - 1, "}"))) bad = true;        // a label
            if (is(i - 1, "&") || is(i - 1, "*")) {                  // `&p`, `T *p;`: binary only behind a value
                const uint32_t k = i - 2;
                if (is(i - 1, "&") && !(T[k].kind == T_NUM || (T[k].kind == T_ID && !operator_word(tx(k))) || is(k, "]") || (is(k, ")")))) bad = true;
                if (is(i - 1, "*") && (is(k, ";") || is(k, "{") || is(k, "}"))) bad = true;
            }
            uint32_t a = i, b = i;                                    // `(p) = ..`, `&(p)`
            while (is(a - 1, "(") && is(b + 1, ")")) { a--; b++; }
            if (a != i && (assign_op(b + 1) || (is(a - 1, "&") && !(T[a - 2].kind == T_NUM || T[a - 2].kind == T_ID || is(a - 2, ")") || is(a - 2, "]"))) || is(a - 1, "++") || is(a - 1, "--"))) bad = true;
            if (bad) p->ok = false;
        }
    }
    bool called(const Fn& f) {                                  // with a number for one of the parameters in question
        long v;
        if (f.forced) { for (auto& c : f.calls) for (size_t p = 0; p < f.ps.size(); p++) if (f.ps[p].ok && fixed(f, c.args[p].first, c.args[p].second)) return true; return false; }
        for (auto& c : f.calls) for (size_t p = 0; p < f.ps.size(); p++) if (f.ps[p].ok && constant(c.args[p].first, c.args[p].second, v) && ((f.ps[p].loop && v >= 2) || opt.branches)) return true;
        return false;
    }
    // every place a candidate's name stands at: a call, or something that forbids the copies
    void uses() {
        uint32_t first[256] = {};                                     // the lengths of the names by first character: few tokens reach the table
        for (auto& f : fns) first[(uint8_t)T[f.name].c0] |= 1u << (T[f.name].len & 31u);
        for (uint32_t i = 0; i < n; i++) {
            if (!(first[(uint8_t)T[i].c0] >> (T[i].len & 31u) & 1u) || T[i].kind != T_ID) continue;
            auto it = by_name.find(tx(i));
            if (it == by_name.end()) continue;
            Fn& f = fns[it->second];
            if (i == f.name || (i > 0 && (is(i - 1, ".") || is(i - 1, "->")))) continue;
            // (`(*name)(..)` declares a pointer that hides the function)
            if (!is(i + 1, "(")) { if (i > 0 && (is(i - 1, "*") || (T[i - 1].kind == T_ID && !operator_word(tx(i - 1))))) f.good = false; continue; }
            if (i > 0 && ((T[i - 1].kind == T_ID && !operator_word(tx(i - 1))) || is(i - 1, "*"))) {
                // a prototype at file scope in front of the definition is fine; elsewhere a declaration hides the function
                if (i < f.s && is(close(i + 1) + 1, ";") && !is(i - 1, "*")) continue;
                if (!is(i - 1, "*")) f.good = false;
                continue;
            }
            if (i < f.rb) continue;                                   // (the copy stands behind the definition)
            Call c; c.at = i; c.close = close(i + 1);
            uint32_t a = i + 2;
            for (uint32_t k = a; k <= c.close && k < n; k++) {
                if (k < c.close && (is(k, "(") || is(k, "[") || is(k, "{"))) { k = close(k); continue; }
                if (k == c.close || is(k, ",")) { c.args.push_back({a, k}); a = k + 1; }
            }
            if (c.args.size() == f.ps.size()) f.calls.push_back(std::move(c));
        }
    }
    // a decimal literal of type int, perhaps negative, perhaps in parentheses
    bool constant(uint32_t a, uint32_t b, long& v) const {
        while (b > a + 2 && is(a, "(") && close(a) == b - 1) { a++; b--; }
        bool neg = false;
        if (b == a + 2 && is(a, "-")) { neg = true; a++; }
        if (b != a + 1 || T[a].kind != T_NUM || T[a].len > 9) return false;
        const std::string_view w = tx(a);
        if (w.size() > 1 && w[0] == '0') return false;
        v = 0;
        for (char c : w) { if (c < '0' || c > '9') return false; v = v * 10 + (c - '0'); }
        if (neg) v = -v;
        return true;
    }
    // the same, or an enumeration constant, perhaps with casts in front; every name in it is known where f is defined
    bool fixed(const Fn& f, uint32_t a, uint32_t b) {
        long v;
        while (true) {
            while (b > a + 2 && is(a, "(") && close(a) == b - 1) { a++; b--; }
            if (b <= a + 3 || !is(a, "(")) break;
            const uint32_t e = close(a);
            for (uint32_t k = a + 1; k < e; k++) {
                static const char* const in[] = {"unsigned", "int", "long", "short", "char", "signed", "const"};
                bool built_in = false;
                if (T[k].kind != T_ID) return false;
                for (auto* x : in) built_in |= is(k, x);
                if (!built_in && (first_place(tx(k)) >= f.s || !is(k - 1, "("))) return false;
            }
            a = e + 1;
        }
        if (constant(a, b, v)) return true;
        if (b != a + 1 || T[a].kind != T_ID) return false;
        auto it = enums.find(tx(a));
        return it != enums.end() && it->second < f.s && only_enum(tx(a), it->second);
    }
    uint32_t first_place(std::string_view w) {
        auto it = seen.find(w);
        if (it != seen.end()) return it->second;
        uint32_t i = 0;
        while (i < n && !(T[i].kind == T_ID && tx(i) == w)) i++;
        return seen[w] = i;
    }
    std::unordered_map<std::string_view, bool> pure;
    bool only_enum(std::string_view w, uint32_t decl) {               // no variable, parameter or member has that name as well
        auto it = pure.find(w);
        if (it != pure.end()) return it->second;
        bool ok = true;
        for (uint32_t i = 1; i < n && ok; i++) {
            if (i == decl || T[i].kind != T_ID || tx(i) != w) continue;
            if ((T[i - 1].kind == T_ID && !operator_word(tx(i - 1))) || is(i - 1, "*") || is(i - 1, ".") || is(i - 1, "->") || is(i + 1, "=") || is(i + 1, "[") || is(i + 1, "(") || (is(i - 1, ",") && is(i + 1, ";"))) ok = false;
        }
        return pure[w] = ok;
    }
    void copy(std::string& o, uint32_t a, uint32_t b) const {        // tokens on one line, so that the lines behind keep their numbers
        for (uint32_t i = a; i < b; i++) { o += tx(i); o += ' '; }
    }
    int emit(std::string& out, int round, uint64_t& spent, std::vector<std::string>* report) {
        struct Edit { size_t b, e; std::string text; };
        std::vector<Edit> edits;
        const uint64_t budget = std::max<uint64_t>(opt.floor_toks, body_toks / opt.growth);
        int changed = 0;
        for (auto& f : fns) {
            if (!f.good || f.calls.empty()) continue;
            std::map<std::vector<std::pair<int, std::string>>, std::vector<const Call*>> sets;      // parameter, and what stands in its place
            for (auto& c : f.calls) {
                std::vector<std::pair<int, std::string>> key; bool worth = false;
                for (size_t p = 0; p < f.ps.size(); p++) {
                    long v;
                    if (f.forced) {
                        if (!f.ps[p].ok || !fixed(f, c.args[p].first, c.args[p].second)) continue;
                        std::string x = "((";
                        for (uint32_t i = f.ps[p].a; i + 1 < f.ps[p].b; i++) if (!is(i, "const")) { if (x.size() > 2) x += ' '; x += tx(i); }
                        x += ')';
                        for (uint32_t i = c.args[p].first; i < c.args[p].second; i++) { if (T[i].kind == T_ID && T[i - 1].kind == T_ID) x += ' '; x += tx(i); }
                        key.push_back({(int)p, x + ")"});
                        worth |= f.ps[p].branch;
                        continue;
                    }
                    if (!f.ps[p].ok || !constant(c.args[p].first, c.args[p].second, v) || (f.ps[p].uns && v < 0)) continue;
                    key.push_back({(int)p, (v < 0 ? "(" + std::to_string(v) + ")" : std::to_string(v)) + (f.ps[p].uns ? "u" : "")});
                    worth |= (f.ps[p].loop && v >= 2) || (opt.branches && f.ps[p].branch);
                }
                if (worth) sets[key].push_back(&c);
            }
            if (sets.empty() || sets.size() > (f.forced ? opt.forced_sets : opt.max_sets)) continue;
            const uint64_t cost = (uint64_t)sets.size() * (f.rb - f.lb);
            if (f.forced ? forced_spent + cost > opt.forced_toks : spent + cost > budget) continue;
            (f.forced ? forced_spent : spent) += cost;
            std::string copies; int k = 0;
            for (auto& st : sets) {
                const std::string nm = "__gvK" + std::to_string(round) + "_" + std::to_string(k++) + "_" + std::string(tx(f.name));
                std::vector<bool> gone(f.ps.size(), false);
                for (auto& c : st.first) gone[c.first] = true;
                auto list = [&](std::string& o, auto&& piece) { bool first = true; for (size_t p = 0; p < f.ps.size(); p++) if (!gone[p]) { if (!first) o += ", "; first = false; piece(p); } return !first; };
                auto number = [&](uint32_t i) {                       // token i, if it is a parameter that is gone: its number
                    bool put = false;
                    if (T[i].kind == T_ID && !is(i - 1, ".") && !is(i - 1, "->"))
                        for (auto& c : st.first) if (f.ps[c.first].name == tx(i)) { copies += c.second; put = true; }
                    return put;
                };
                copies += ' '; copy(copies, f.s, f.name); copies += nm + "( ";
                // (in the lengths of the other parameters as well, `int a[n]`; not in the parameter list of a function pointer, whose names are its own)
                if (!list(copies, [&](size_t p) {
                    int in = 0, call = 0;
                    for (uint32_t i = f.ps[p].a; i < f.ps[p].b; i++) {
                        if (is(i, "(")) call++; else if (is(i, ")")) call--; else if (is(i, "[")) in++; else if (is(i, "]")) in--;
                        if (!(in > 0 && call == 0 && number(i))) copies += tx(i);
                        copies += ' ';
                    }
                })) copies += "void ";
                copies += ") ";
                for (uint32_t i = f.lb; i <= f.rb; i++) {
                    if (!number(i)) copies += tx(i);
                    if (T[i].kind == T_ID && is(i + 1, "(") && by_name.count(tx(i))) more = true;
                    copies += ' ';
                }
                for (auto* c : st.second) {
                    std::string t = nm + "(";
                    list(t, [&](size_t p) { t += s.substr(T[c->args[p].first].off, T[c->args[p].second - 1].off + T[c->args[p].second - 1].len - T[c->args[p].first].off); });
                    edits.push_back({T[c->at].off, T[c->close].off + 1u, t + ")"});
                    changed++;
                }
                if (report) {
                    std::string r = std::string(tx(f.name)) + ": copy for";
                    for (auto& c : st.first) r += " " + std::string(f.ps[c.first].name) + "=" + c.second;
                    report->push_back(r + ", " + std::to_string(st.second.size()) + " call(s), " + std::to_string(f.rb - f.lb) + " tokens");
                }
            }
            edits.push_back({T[f.rb].off + 1u, T[f.rb].off + 1u, copies});
        }
        if (!changed) return 0;
        std::stable_sort(edits.begin(), edits.end(), [](const Edit& a, const Edit& b) { return a.b < b.b; });
        // (a call inside the arguments of another changed call is part of that one's text: it stays as it was, the next round finds it)
        size_t at = 0; out.clear(); out.reserve(s.size() + 65536);
        for (auto& e : edits) { if (e.b < at) { changed--; continue; } out.append(s.substr(at, e.b - at)); out += e.text; at = e.e; }
        out.append(s.substr(at));
        return changed;
    }
};

// Copies make new constant arguments (a copy passes its number on): three rounds.
// `toks` gets the tokens of src when nothing changed: the vectoriser goes on with them.
inline int rewrite(std::string_view src, std::string& out, const Options& opt, std::vector<std::string>* report = nullptr, std::vector<Tok>* toks = nullptr) {
    if (toks) toks->clear();                                 // (tokens of another text would give wrong places to whoever comes next)
    if (src.find("for") == std::string_view::npos && !opt.branches && src.find("always_inline") == std::string_view::npos) return 0;
    std::string cur, next; int total = 0; uint64_t spent = 0, forced = 0;
    for (int r = 0; r < 3; r++) {
        Pass p(r ? std::string_view(cur) : src, opt);
        p.forced_spent = forced;
        const int c = p.run(next, r, spent, report);
        forced = p.forced_spent;
        if (!c) { if (!r && toks) toks->swap(p.T); break; }
        total += c; cur.swap(next);
        if (!p.more) break;
    }
    if (total) out.swap(cur);
    return total;
}
}  // namespace gpucc_clone
