// gpu_const_array.hpp: a local array of numbers that is only read is built once, not by every call (docs/straightline.md, "Tables in functions").
//
//     int next(int s) { int m[] = {7, 0, 1, 16, ..}; return m[s]; }      ->      static const int m[] = ..
//
// Host code on the preprocessed text, in front of the other rewrites. The initialiser holds numbers only, every use of the name is an element with all its
// subscripts (never `m`, `&m[i]`, `m[i]++`, `m[i] = ..`), and one subscript is not a constant: otherwise the elements live in registers as they are.
// Small arrays stay too: loops over them are written out, and their elements are then constants.
#pragma once

namespace gpucc_carr {
using gpucc_vec::Tok; using gpucc_vec::T_ID; using gpucc_vec::T_NUM; using gpucc_vec::T_PUNCT; using gpucc_vec::T_STR;
constexpr int MIN_ELEMENTS = 9;

struct Pass {
    std::string_view s; std::vector<Tok> T;
    std::string_view tx(uint32_t i) const { return i < T.size() ? s.substr(T[i].off, T[i].len) : std::string_view(); }
    bool is(uint32_t i, std::string_view p) const { return i < T.size() && T[i].c0 == p[0] && tx(i) == p; }
    uint32_t close(uint32_t i) const {      // the bracket that closes the one at i, or the end
        int d = 0;
        for (uint32_t j = i; j < T.size(); j++) { if (T[j].kind != T_PUNCT) continue; const char c = T[j].c0; if (c == '(' || c == '[' || c == '{') d++; else if ((c == ')' || c == ']' || c == '}') && --d == 0) return j; }
        return (uint32_t)T.size();
    }
    static bool basic(std::string_view v) { for (const char* k : {"const", "unsigned", "signed", "char", "short", "int", "long", "float", "double"}) if (v == k) return true; return false; }
    static bool word(std::string_view v) {  // words that stand in front of an expression, or are no name of a type
        for (const char* k : {"return", "case", "else", "do", "goto", "sizeof", "static", "extern", "struct", "union", "enum", "typedef", "register", "volatile", "auto", "if", "while", "for", "switch", "_Atomic", "__thread", "_Thread_local", "restrict", "__restrict", "__extension__"}) if (v == k) return true;
        return false;
    }
    static bool assigns(std::string_view v) { return v == "++" || v == "--" || (!v.empty() && v.back() == '=' && v != "==" && v != "!=" && v != "<=" && v != ">="); }

    // `=` at e of a declaration that begins at b (behind `{`, `;` or `}`), in the block that ends at end
    bool table(uint32_t b, uint32_t e, uint32_t end) const {
        uint32_t n = e, dims = 0;
        while (n > b && is(n - 1, "]")) {
            uint32_t j = n - 1;
            while (j > b && !is(j, "[")) { if (j < n - 1 && T[j].kind != T_NUM) return false; j--; }
            n = j; dims++;
        }
        if (!dims || n < b + 2 || T[n - 1].kind != T_ID) return false;
        n--;
        const std::string_view nm = tx(n);
        bool any = false;                                                        // the type: words of C, or one name
        for (uint32_t j = b; j < n; j++) { if (T[j].kind != T_ID || word(tx(j))) return false; if (tx(j) == "const") continue; if (!basic(tx(j)) && (any || (j + 1 < n && !is(j + 1, "const")))) return false; any = true; }
        if (!any) return false;
        const uint32_t x = close(e + 1);
        if (x >= end || !is(x + 1, ";")) return false;
        int el = 0;
        for (uint32_t j = e + 1; j <= x; j++) {
            if (T[j].kind == T_NUM) { el++; continue; }
            if (T[j].kind != T_PUNCT || !(is(j, "{") || is(j, "}") || is(j, ",") || is(j, "-") || is(j, "+") || is(j, "*") || is(j, "/") || is(j, "(") || is(j, ")"))) return false;
        }
        if (el < MIN_ELEMENTS) return false;
        bool varies = false;
        for (uint32_t j = x + 2; j < end; j++) {
            if (T[j].kind != T_ID) continue;
            const std::string_view v = tx(j);
            if (v == "asm" || v == "__asm__" || v == "__asm" || v == "typeof" || v == "__typeof__" || v == "__typeof" || v == "__auto_type" || v == "_Generic") return false;
            if (v != nm || is(j - 1, ".") || is(j - 1, "->")) continue;
            if (is(j - 1, "(") && is(j - 2, "sizeof") && is(j + 1, ")")) continue;
            if (T[j - 1].kind == T_ID && !word(tx(j - 1))) return false;         // (declared again)
            if (is(j - 1, "&")) { const bool two = T[j - 2].kind == T_NUM || is(j - 2, "]") || (T[j - 2].kind == T_ID && !word(tx(j - 2))); if (!two) return false; }
            if (is(j - 1, "++") || is(j - 1, "--") || (is(j - 1, "*") && !(T[j - 2].kind == T_NUM || T[j - 2].kind == T_ID || is(j - 2, "]") || is(j - 2, ")")))) return false;
            uint32_t q = j + 1, d = 0;
            for (; d < dims && is(q, "["); d++) { const uint32_t c = close(q); for (uint32_t k = q + 1; k < c; k++) varies |= T[k].kind == T_ID; q = c + 1; }
            if (d != dims || is(q, "[") || is(q, ".") || is(q, "->") || assigns(tx(q))) return false;
            // (`(m[i])++`, `&(m[i])`: a parenthesis around the element alone)
            uint32_t a = j; while (is(a - 1, "(") && is(q, ")")) { a--; q++; if (assigns(tx(q)) || is(a - 1, "&") || is(a - 1, "++") || is(a - 1, "--")) return false; }
        }
        return varies;
    }
    int run(std::string& out) {
        int n = 0; size_t at = 0; std::vector<uint32_t> blocks; bool fn = false;
        for (uint32_t i = 0; i < T.size(); i++) {
            if (T[i].kind != T_PUNCT) continue;
            if (T[i].c0 == '{') { if (blocks.empty()) fn = i > 0 && is(i - 1, ")"); blocks.push_back(i); continue; }
            if (T[i].c0 == '}') { if (!blocks.empty()) blocks.pop_back(); continue; }
            if (!fn || blocks.empty() || !is(i, "=") || !is(i - 1, "]") || !is(i + 1, "{")) continue;
            uint32_t b = i; while (b > blocks.back() + 1 && !is(b - 1, ";") && !is(b - 1, "}") && T[b - 1].kind != T_STR) b--;
            if (table(b, i, close(blocks.back()))) {
                out.append(s.substr(at, T[b].off - at)); out += "static const "; at = T[b].off;
                for (uint32_t j = b; j < i; j++) if (is(j, "const")) { out.append(s.substr(at, T[j].off - at)); at = T[j].off + T[j].len; }
                n++;
            }
            i = close(i + 1);
        }
        if (n) out.append(s.substr(at));
        return n;
    }
};
// Returns the number of arrays; out is then the new text. toks: as for gpucc_cut::rewrite
inline int rewrite(std::string_view src, std::string& out, std::vector<Tok>* toks) {
    bool any = false;                                        // `] = {` somewhere
    for (size_t p = src.find('{'); p != std::string_view::npos && !any; p = src.find('{', p + 1)) {
        size_t q = p; auto back = [&]() { while (q > 0 && (src[q - 1] == ' ' || src[q - 1] == '\n' || src[q - 1] == '\t')) q--; return q > 0 ? src[--q] : ' '; };
        any = back() == '=' && back() == ']';
    }
    if (!any) return 0;
    Pass p; p.s = src;
    if (toks && !toks->empty()) p.T.swap(*toks); else { p.T.reserve(src.size() / 3 + 16); gpucc_vec::lex(src, p.T); }
    out.clear();
    const int n = p.run(out);
    if (toks) { if (n) toks->clear(); else toks->swap(p.T); }
    return n;
}
}  // namespace gpucc_carr
