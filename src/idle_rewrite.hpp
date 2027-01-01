// -fidle-cores, host side: find calls that can run at the same time on idle cores (docs/idle-cores.md).
//
// Plain host C++ with no GPU or gpucc dependency (preprocessed text in, text out), called by the front end between
// the preprocessor and the vectoriser. It parses every function of the translation unit and proves for some of
// them that they WRITE NOTHING outside their own frame. Two or more unconditional calls to such functions in
// neighbouring statements may then overlap. A recursive function
//
//     int sum(node *t) { if (!t) return 0; int l = sum(t->left); int r = sum(t->right); return l + r + t->v; }
//
// becomes three: __ic_p_sum, the original body calling itself; __ic_d_sum, which offers the first of the two calls to
// other cores and does the second itself, down to a given depth; and sum, which asks the run-time library
// (runtime/gpucc_idle.c) for that depth and takes the plain one when there is none. Statements that use a result
// run after all calls, in their original order, so floating-point results do not change.
//
// What the proof refuses: any store through a pointer or to a global, `&` of a local, static / extern / volatile /
// _Atomic / thread-local data, asm, statement expressions, calls to anything unknown or through a pointer (so
// I/O, exit, setjmp, malloc, assert), variadic and old-style definitions, weak or aliased functions. A construct this
// parser does not know refuses the whole function. Everything not proven is left exactly as it was.
#pragma once
#include <cstdint>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace gpucc_ic {

typedef std::string_view sv;
enum { T_ID, T_NUM, T_PUNCT, T_STR, T_HASH, T_END };
struct Tok { uint32_t off, len; int kind; };

inline void lex(sv s, std::vector<Tok>& out) {
    static const std::vector<char> id = [] { std::vector<char> t(256); for (int c = 0; c < 256; c++) t[c] = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c == '$' || (c >= '0' && c <= '9') || c >= 128; return t; }();
    const char* const idt = id.data(); auto idc = [idt](unsigned char c) { return idt[c] != 0; };
    auto dig = [](unsigned char c) { return c >= '0' && c <= '9'; };
    size_t n = s.size(), i = 0; out.reserve(out.size() + n / 4);
    while (i < n) {
        unsigned char c = (unsigned char)s[i]; size_t b = i; int k = T_PUNCT;
        if (c == ' ' || (c >= 9 && c <= 13) || c == 0) { i++; continue; }
        if (c == '#') { while (i < n && s[i] != '\n') i++; k = T_HASH; }
        else if (dig(c) || (c == '.' && i + 1 < n && dig((unsigned char)s[i + 1]))) {
            for (i++; i < n; i++) { char p = s[i - 1]; if ((s[i] == '+' || s[i] == '-') && (p == 'e' || p == 'E' || p == 'p' || p == 'P')) continue; if (!idc((unsigned char)s[i]) && s[i] != '.') break; }
            k = T_NUM;
        } else if (idc(c)) {
            while (i < n && idc((unsigned char)s[i])) i++;
            k = T_ID;
            if (i < n && (s[i] == '"' || s[i] == '\'') && i - b <= 2 && (c == 'L' || c == 'u' || c == 'U')) goto lit;
        } else if (c == '"' || c == '\'') {
        lit: char q = s[i]; for (i++; i < n && s[i] != q && s[i] != '\n'; i++) if (s[i] == '\\') i++;
            if (i < n) i++;
            k = T_STR;
        } else {
            // the second character decides: most operators are one long
            size_t l = 1; const char d = i + 1 < n ? s[i + 1] : 0, e = i + 2 < n ? s[i + 2] : 0;
            if (d == '=') l = strchr("<>=!+-*/%&|^", c) ? 2 : 1;
            else if (d == (char)c) { if (c == '<' || c == '>') l = e == '=' ? 3 : 2; else if (c == '.') l = e == '.' ? 3 : 1; else if (c == '+' || c == '-' || c == '&' || c == '|' || c == '#') l = 2; }
            else if (c == '-' && d == '>') l = 2;
            i += l;
        }
        if (i > n) i = n;
        if (k == T_HASH && s.substr(b, i - b).find("pragma") == sv::npos) continue;   // a line marker
        out.push_back({(uint32_t)b, (uint32_t)(i - b), k});
    }
}

struct Bad { std::string why; int tok; };      // thrown where the parser or the proof gives up

enum NK : uint8_t { N_ID, N_CONST, N_CALL, N_INDEX, N_MEMBER, N_ARROW, N_DEREF, N_ADDR, N_UNARY, N_BIN, N_LOGIC, N_COND, N_ASSIGN, N_INCDEC, N_COMMA, N_CAST, N_SIZEOF };
struct Node { NK k; int b, e, op = -1, sym = -1; std::vector<int> ch; };   // tokens [b, e); op: operator or name token; sym: local variable

struct TypeInfo { int ptr = 0, dims = 0; bool func = false, cons = false, agg = false, isvoid = false; };
struct Var { sv name; int tok = -1; std::string type; TypeInfo t; bool param = false, addr = false, bad = false, stat = false; };

enum SK : uint8_t { S_BLOCK, S_EXPR, S_DECL, S_RETURN, S_OTHER, S_EMPTY };
struct Decl { int var; int init; };            // init: node or -1
struct Stmt { SK k; int b = 0, e = 0; std::vector<Stmt> sub; int expr = -1; std::vector<Decl> decls; std::vector<int> exprs; };

struct Specs { int b = 0, e = 0; bool td = false, stat = false, ext = false, inl = false, vol = false, thr = false, body = false, any = false; std::string text; TypeInfo t; std::string attrs; };
struct Declarator { int name = -1, e = 0, ptr = 0, dims = 0; bool func = false, complex = false, topconst = false; int pb = 0, pe = 0; std::string attrs; };

struct Write { int par; int node; struct Func* f; };      // `par->member`, node: the N_ARROW in f
class Unit;
struct Func {
    Unit* u = nullptr;
    std::string name, ret, params, args;       // return type; parameter list text; "a, b" to call with
    std::vector<std::pair<std::string, std::string>> par;   // type, name
    int b = 0, e = 0, open = 0;                // tokens [b, e), body from open
    bool stat = false, inl = false, retok = true;   // retok: `ret` is a type a variable can be declared with
    std::string refuse;                        // why it is not proven to write nothing
    std::string sig;                           // why it cannot be called from generated code; refuse is then the same
    std::string wrefuse;                       // why it is not even proven to write only members of what its parameters point to
    std::vector<Write> wr;                     // those members
    std::vector<int> ro;                       // reads of memory: N_ARROW nodes; anything else makes wrefuse
    std::string effect;                        // something in the body that alone rules the proof out
    std::string parse_err;                     // why its body was not understood
    std::vector<Var> vars; std::vector<Node> n; Stmt body;
    std::set<Func*> calls; std::vector<std::pair<int, Func*>> sites;   // sites: call nodes
    bool pure = false, heavy = false, loop = false, split = false;   // split: gets the three versions
    std::vector<struct Run> runs; std::vector<struct Loop> loops;
};
struct Loop { const Stmt* s; const Stmt* call; int q; Func* g; int qarg; std::vector<std::string> guard; };   // walks a list, q the pointer
struct Cand { int node; Func* g; };
struct Item { const Stmt* s; int di; int lhs; int rhs; std::vector<Cand> c; bool defer; };   // one assignment, declaration or return
struct Run { int b, e; std::vector<Item> it; int total = 0; int cond = -1, arm = 0; };   // cond: `x = cond ? a : b`, only when arm 1 (a) or 2 (b) is chosen

class Unit {
public:
    Unit(sv s) : S(s) { lex(S, T); T.push_back({(uint32_t)S.size(), 0, T_END}); }
    void read(); void local_proof(); static void settle(std::vector<Unit*>& us); int go(std::string& out, bool report);
    int once(std::string& out, std::vector<std::string>* rep); bool readers = false; const std::set<sv>* want = nullptr;   // want: the only functions to be parsed. onecall_rewrite.hpp; readers: strlen() and its kind are known to only read

private:
    sv S; std::vector<Tok> T;
    std::unordered_map<sv, TypeInfo> tds; std::unordered_set<sv> vol, hot_types; std::unordered_map<sv, int> first;   // first: where a file-scope name is first declared
    std::unordered_map<sv, bool> globals;      // file-scope variables; true: a plain scalar or pointer
    std::unordered_map<std::string, Func*> by; const std::unordered_map<std::string, Func*>* ext = nullptr;   // ext: functions of the other files of this compilation
    std::unordered_set<std::string> weak;
    std::vector<std::map<sv, int>> sc; Func* cur = nullptr;
    std::vector<Func> store; std::unordered_set<sv> statics; mutable std::unordered_map<std::string, std::string> defs; mutable std::unordered_map<const Unit*, bool> same;   // defs: the text of every structure and typedef
    std::set<std::string> twice; bool strict = true; std::vector<std::string> said_;
    friend struct Hoist; friend struct Screen; friend int once_all(const std::vector<sv>&, std::vector<std::string>&, std::vector<std::vector<std::string>>*, bool);
    friend int rewrite_all(const std::vector<sv>&, std::vector<std::string>&, std::vector<std::vector<std::string>>*, bool, bool);

    Func* find(sv x) const {
        std::string n(x); auto d = by.find(n); if (d != by.end()) return d->second;
        if (!ext || statics.count(x)) return nullptr;
        auto e = ext->find(n); return e != ext->end() && e->second && same_types(*e->second->u) ? e->second : nullptr;
    }
    bool same_types(const Unit& o) const {     // no structure or typedef means something else in the other file
        auto c = same.find(&o); if (c != same.end()) return c->second;
        bool ok = true; for (auto& d : defs) { auto e = o.defs.find(d.first); if (e != o.defs.end() && e->second != d.second) ok = false; }
        return same[&o] = ok;
    }
    sv tx(int i) const { return S.substr(T[i].off, T[i].len); }
    bool is(int i, const char* s) const { return (T[i].kind == T_PUNCT || T[i].kind == T_ID) && tx(i) == s; }
    [[noreturn]] void bad(int i, std::string w) const { throw Bad{std::move(w), i}; }
    std::string text(int b, int e) const { return b < e ? std::string(S.substr(T[b].off, T[e - 1].off + T[e - 1].len - T[b].off)) : std::string(); }
    void need(int& i, const char* s) const { if (!is(i, s)) bad(i, "a construct the parser does not know (at `" + std::string(tx(i).substr(0, 30)) + "`)"); i++; }
    int match(int i) const {                   // the token after the bracket that closes T[i]
        int d = 0;
        for (; T[i].kind != T_END; i++) if (T[i].kind == T_PUNCT) { char c = S[T[i].off]; if (c == '(' || c == '[' || c == '{') d++; else if ((c == ')' || c == ']' || c == '}') && --d == 0) return i + 1; }
        bad(i, "unbalanced brackets");
    }
    static bool in(sv x, std::initializer_list<const char*> l) { for (auto s : l) if (x == s) return true; return false; }
    static bool qual(sv x) { return in(x, {"const", "__const", "__const__", "restrict", "__restrict", "__restrict__", "register", "auto"}); }
    static bool isvol(sv x) { return in(x, {"volatile", "__volatile", "__volatile__", "_Atomic", "__thread", "_Thread_local", "thread_local"}); }
    static bool base(sv x) { return in(x, {"void", "char", "short", "int", "long", "float", "double", "signed", "unsigned", "_Bool", "__signed__", "__signed", "__int128", "_Float128", "__float128", "__builtin_va_list", "_Complex", "__complex__"}); }
    static bool keyword(sv x) {
        return qual(x) || isvol(x) || base(x) || in(x, {"static", "extern", "typedef", "inline", "__inline", "__inline__", "struct", "union", "enum", "if", "else", "for", "while", "do", "switch", "case", "default", "return",
            "break", "continue", "goto", "sizeof", "_Alignof", "__alignof__", "_Alignas", "_Noreturn", "_Static_assert", "_Generic", "asm", "__asm__", "__asm", "typeof", "__typeof__", "__typeof", "__attribute__", "__attribute", "__extension__", "__auto_type"});
    }
    int local(sv x) const { for (size_t k = sc.size(); k-- > 0;) { auto f = sc[k].find(x); if (f != sc[k].end()) return f->second; } return -1; }
    bool type_start(int i) const {
        if (T[i].kind != T_ID) return false;
        sv x = tx(i);
        if (qual(x) || isvol(x) || base(x) || in(x, {"static", "extern", "typedef", "inline", "__inline", "__inline__", "struct", "union", "enum", "typeof", "__typeof__", "__typeof", "__extension__", "__attribute__", "_Alignas", "_Noreturn", "__auto_type"})) return true;
        return tds.count(x) && local(x) < 0;
    }
    void attr(int& i, std::string& a) const { while (is(i, "__attribute__") || is(i, "__attribute") || is(i, "__asm__") || is(i, "asm") || is(i, "__asm")) { int e = match(i + 1); a += text(i, e); a += ' '; i = e; } }

    // ---- declarations ----
    Specs specs(int& i) const {
        Specs s; s.b = i; bool named = false; std::string pre;
        for (;; ) {
            if (T[i].kind == T_HASH) { i++; continue; }
            if (T[i].kind != T_ID) break;
            sv x = tx(i);
            if (x == "typedef") s.td = true;
            else if (x == "static") s.stat = true;
            else if (x == "extern") s.ext = true;
            else if (in(x, {"inline", "__inline", "__inline__"})) s.inl = true;
            else if (isvol(x)) { s.vol = true; if (x != "volatile" && x != "__volatile__" && x != "__volatile") s.thr = true; if (x == "_Atomic" && is(i + 1, "(")) { i = match(i + 1); named = s.any = true; continue; } }
            else if (in(x, {"const", "__const", "__const__"})) { s.t.cons = true; }
            else if (qual(x) || x == "__extension__") {}
            else if (x == "_Noreturn") s.attrs += "noreturn ";
            else if (in(x, {"__attribute__", "__attribute"})) { attr(i, s.attrs); continue; }
            else if (x == "_Alignas") { i = match(i + 1); s.attrs += "alignas "; continue; }
            else if (in(x, {"typeof", "__typeof__", "__typeof"})) { int e = match(i + 1); s.text += text(i, e) + " "; s.vol = true; i = e; named = s.any = true; continue; }
            else if (x == "__auto_type") { s.vol = true; named = true; }
            else if (in(x, {"struct", "union", "enum"})) {
                int b = i++; attr(i, s.attrs);
                if (T[i].kind == T_ID) i++;
                std::string t = text(b, i);
                if (is(i, "{")) { s.body = true; if (i > b + 1 && T[i - 1].kind == T_ID && sc.empty()) defs[t] = joined(i, match(i)); if (S[T[b].off] != 'e') members(i, S[T[b].off] == 'u'); i = match(i); }
                attr(i, s.attrs); s.text += t + " "; if (x != "enum") s.t.agg = true; named = s.any = true; continue;
            }
            else if (base(x)) { s.text += std::string(x) + " "; if (x == "void") s.t.isvoid = true; named = true; }
            else if (!named) {
                auto f = tds.find(x); if (f == tds.end() || local(x) >= 0) break;
                const TypeInfo& t = f->second; s.t.ptr += t.ptr; s.t.dims += t.dims; s.t.func |= t.func; s.t.cons |= t.cons; s.t.agg |= t.agg; s.t.isvoid |= t.isvoid && !t.ptr;
                s.text += std::string(x) + " "; named = true;
            }
            else break;
            s.any = true; i++;
        }
        s.e = i; return s;
    }
    std::string joined(int b, int e) const { std::string x; for (int k = b; k < e; k++) { x += tx(k); x += ' '; } return x; }
    // What is known of a member name, over all structures of the file: an array everywhere, a scalar (or pointer, or array of those)
    // everywhere, a bit-field or member of a union somewhere.
    struct Member { bool array = true, flat = true, scalar = true, lone = true, odd = false; };   // lone: never an array; flat: no pointer in its type
    mutable std::unordered_map<sv, Member> mem;
    void members(int i, bool uni) const {
        int e = match(i) - 1; i++;
        while (i < e) {
            if (T[i].kind == T_HASH || is(i, ";")) { i++; continue; }
            int at = i;
            try {
                Specs s = specs(i); if (!s.any) bad(i, "unknown");
                while (!is(i, ";")) {
                    Declarator d = declarator(i); bool bits = is(i, ":"); if (bits) while (!is(i, ",") && !is(i, ";")) i++;
                    if (d.name >= 0) { Member& m = mem.try_emplace(tx(d.name)).first->second; int ptr = s.t.ptr + d.ptr, dims = s.t.dims + d.dims; m.array &= dims > 0 && !d.complex && !(d.ptr && s.t.dims); m.flat &= ptr == 0; m.lone &= dims == 0; m.scalar &= (ptr > 0 || !s.t.agg) && !s.body; m.odd |= bits || uni || d.complex; }
                    if (is(i, ",")) i++; else if (!is(i, ";")) bad(i, "unknown");
                }
            } catch (const Bad&) { for (i = at; i < e && !is(i, ";"); i = is(i, "{") || is(i, "(") ? match(i) : i + 1) if (T[i].kind == T_ID) { Member& m = mem.try_emplace(tx(i)).first->second; m.array = m.scalar = m.lone = false; m.odd = true; } }
        }
    }
    bool array_member(int name) const { auto m = mem.find(tx(name)); return m != mem.end() && m->second.array && !m->second.odd; }
    Declarator declarator(int& i) const {
        Declarator d; std::string at;
        for (;; i++) {
            if (is(i, "*")) { d.ptr++; d.topconst = false; }
            else if (T[i].kind == T_ID && in(tx(i), {"const", "__const", "__const__"})) d.topconst = true;
            else if (T[i].kind == T_ID && qual(tx(i))) {}
            else if (T[i].kind == T_ID && isvol(tx(i))) d.attrs += "volatile ";
            else if (is(i, "__attribute__")) { attr(i, d.attrs); i--; }
            else break;
        }
        if (is(i, "(") && !type_start(i + 1) && !is(i + 1, ")")) {          // (*f)(...), (*a)[4], or a name in parentheses
            int e = match(i), j = i + 1; Declarator in_ = declarator(j); d.name = in_.name; d.complex = true;
            if (j == e - 1 && !in_.ptr && !in_.complex) { d.complex = false; d.func = in_.func; d.dims = in_.dims; d.pb = in_.pb; d.pe = in_.pe; }
            i = e;
        } else if (T[i].kind == T_ID && !keyword(tx(i))) d.name = i++;
        for (;;) {
            if (is(i, "[")) { d.dims++; i = match(i); }
            else if (is(i, "(") && !d.func) { d.func = true; d.pb = i + 1; i = match(i); d.pe = i - 1; }
            else break;
        }
        attr(i, d.attrs); d.e = i; return d;
    }
    static std::string stars(int n) { return std::string((size_t)n, '*'); }
    // the declared type as text for a variable of our own; "const" stays only where it qualifies what is pointed to
    static std::string vtype(const Specs& s, const Declarator& d) { return (s.t.cons && d.ptr ? "const " : "") + s.text + stars(d.ptr); }

    void taint();
    void file_scope();
    void function(const Specs& s, const Declarator& d, int open, bool old);

    // ---- expressions ----
    int mk(NK k, int b, int e, int op, std::vector<int> ch) { cur->n.push_back({k, b, e, op, -1, std::move(ch)}); return (int)cur->n.size() - 1; }
    int expr(int& i) { int b = i, l = assign(i); while (is(i, ",")) { int o = i++; int r = assign(i); l = mk(N_COMMA, b, i, o, {l, r}); } return l; }
    int assign(int& i) {
        int b = i, l = cond(i);
        if (T[i].kind == T_PUNCT && in(tx(i), {"=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="})) { int o = i++; int r = assign(i); return mk(N_ASSIGN, b, i, o, {l, r}); }
        return l;
    }
    int cond(int& i) {
        int b = i, c = binary(i, 0);
        if (is(i, "?")) { int o = i++; if (is(i, ":")) bad(i, "`?:` without a middle operand"); int x = expr(i); need(i, ":"); int y = cond(i); return mk(N_COND, b, i, o, {c, x, y}); }
        return c;
    }
    int prec(int i) const {
        if (T[i].kind != T_PUNCT) return -1;
        static const std::initializer_list<const char*> lv[] = {{"||"}, {"&&"}, {"|"}, {"^"}, {"&"}, {"==", "!="}, {"<", ">", "<=", ">="}, {"<<", ">>"}, {"+", "-"}, {"*", "/", "%"}};
        for (int k = 0; k < 10; k++) if (in(tx(i), lv[k])) return k;
        return -1;
    }
    int binary(int& i, int lo) {
        int b = i, l = unary(i);
        for (int p; (p = prec(i)) >= lo && p >= 0;) { int o = i++; int r = binary(i, p + 1); l = mk(p < 2 ? N_LOGIC : N_BIN, b, i, o, {l, r}); }
        return l;
    }
    void type_name(int& i) { Specs s = specs(i); if (s.body || s.vol) bad(i, "a type this pass does not handle"); int j = i; Declarator d = declarator(j); if (d.name >= 0) bad(i, "a type this pass does not handle"); i = j; }
    int unary(int& i) {
        int b = i; sv x = tx(i);
        if (T[i].kind == T_PUNCT) {
            if (x == "++" || x == "--") { i++; int c = unary(i); return mk(N_INCDEC, b, i, b, {c}); }
            if (x == "&&") bad(i, "address of a label");
            if (x == "&") { i++; int c = unary(i); return mk(N_ADDR, b, i, b, {c}); }
            if (x == "*") { i++; int c = unary(i); return mk(N_DEREF, b, i, b, {c}); }
            if (x == "+" || x == "-" || x == "!" || x == "~") { i++; int c = unary(i); return mk(N_UNARY, b, i, b, {c}); }
            if (x == "(" && type_start(i + 1)) { i++; type_name(i); need(i, ")"); if (is(i, "{")) bad(i, "a compound literal"); int c = unary(i); return mk(N_CAST, b, i, b, {c}); }
        } else if (T[i].kind == T_ID) {
            if (in(x, {"sizeof", "_Alignof", "__alignof__"})) { i++; if (is(i, "(") && type_start(i + 1)) i = match(i); else { int c = unary(i); (void)c; } return mk(N_SIZEOF, b, i, b, {}); }
            if (x == "__extension__") { i++; return unary(i); }
        }
        return postfix(i);
    }
    int postfix(int& i) {
        int b = i, l;
        if (is(i, "(")) { i++; if (is(i, "{")) bad(i, "a statement expression"); l = expr(i); need(i, ")"); cur->n[l].b = b; cur->n[l].e = i; }   // the node covers its parentheses
        else if (T[i].kind == T_NUM) { l = mk(N_CONST, b, ++i, b, {}); }
        else if (T[i].kind == T_STR) { while (T[i].kind == T_STR) i++; l = mk(N_CONST, b, i, b, {}); }
        else if (T[i].kind == T_ID && !keyword(tx(i))) { l = mk(N_ID, b, i + 1, b, {}); cur->n[l].sym = local(tx(i)); i++; }
        else bad(i, "a construct the parser does not know (at `" + std::string(tx(i).substr(0, 30)) + "`)");
        for (;;) {
            if (is(i, "[")) { int o = i++; int x = expr(i); need(i, "]"); l = mk(N_INDEX, b, i, o, {l, x}); }
            else if (is(i, "(")) { int o = i++; std::vector<int> c{l}; while (!is(i, ")")) { c.push_back(assign(i)); if (!is(i, ")")) need(i, ","); } i++; l = mk(N_CALL, b, i, o, c); }
            else if (is(i, ".") || is(i, "->")) { NK k = is(i, ".") ? N_MEMBER : N_ARROW; i++; if (T[i].kind != T_ID) bad(i, "a construct the parser does not know"); int o = i++; l = mk(k, b, i, o, {l}); }
            else if (is(i, "++") || is(i, "--")) { int o = i++; l = mk(N_INCDEC, b, i, o, {l}); }
            else return l;
        }
    }

    // ---- statements ----
    int new_var(const Specs& s, const Declarator& d, bool param) {
        Var v; v.name = tx(d.name); v.tok = d.name; v.type = vtype(s, d); v.t = s.t; v.t.ptr += d.ptr; v.t.dims += d.dims; v.t.func |= d.func; v.param = param;
        v.t.agg = s.t.agg && !v.t.ptr; v.t.isvoid = false; v.t.cons = d.ptr ? d.topconst : s.t.cons;
        v.bad = s.vol || d.complex || d.func || d.attrs.size() || s.attrs.size() || s.body;
        cur->vars.push_back(v); return (int)cur->vars.size() - 1;
    }
    Stmt decl(int& i) {
        Stmt st; st.k = S_DECL; st.b = i; Specs s = specs(i);
        auto eff = [&](const char* w) { if (cur->effect.empty()) cur->effect = w; };
        if (s.vol) eff("volatile, atomic or typeof in a declaration");
        if (s.stat) eff("a static local variable");
        if (s.ext || s.td || s.thr) bad(st.b, "a local extern or typedef");
        if (s.body) bad(st.b, "a type defined inside the function");
        while (!is(i, ";")) {
            Declarator d = declarator(i); if (d.name < 0) bad(i, "a declaration the parser does not know");
            if (d.attrs.size()) eff("an attribute on a local variable");
            int v = new_var(s, d, false), init = -1; bool vla = false; cur->vars[v].stat = s.stat;
            for (int j = d.name + 1; j < d.e; j++) if (T[j].kind == T_ID && local(tx(j)) >= 0) vla = true;
            if (vla) bad(d.name, "an array of variable length");
            sc.back()[tx(d.name)] = v;
            if (is(i, "=")) { i++; if (is(i, "{")) { init = -2; braces(i, st); } else { init = assign(i); st.exprs.push_back(init); } }
            st.decls.push_back({v, init});
            if (!is(i, ";")) need(i, ",");
        }
        i++; st.e = i; return st;
    }
    void braces(int& i, Stmt& st) {            // an initializer list: only its expressions matter
        need(i, "{");
        while (!is(i, "}")) {
            if (is(i, ".")) { i += 2; need(i, "="); } else if (is(i, "[")) { i = match(i); need(i, "="); }
            if (is(i, "{")) braces(i, st); else st.exprs.push_back(assign(i));
            if (!is(i, "}")) need(i, ",");
        }
        i++;
    }
    Stmt stmt(int& i) {
        while (T[i].kind == T_HASH) i++;
        Stmt st; st.b = i; st.k = S_OTHER; sv x = tx(i);
        if (is(i, "{")) {
            st.k = S_BLOCK; i++; sc.emplace_back();
            for (;;) { while (T[i].kind == T_HASH) i++; if (is(i, "}")) break; if (T[i].kind == T_END) bad(i, "unbalanced brackets"); st.sub.push_back(stmt(i)); }
            sc.pop_back(); i++;
        } else if (is(i, ";")) { st.k = S_EMPTY; i++; }
        else if (T[i].kind == T_ID && is(i + 1, ":") && !in(x, {"default"})) { i += 2; st.sub.push_back(stmt(i)); }
        else if (x == "case") { i++; st.exprs.push_back(cond(i)); if (is(i, "...")) { i++; st.exprs.push_back(cond(i)); } need(i, ":"); st.sub.push_back(stmt(i)); }
        else if (x == "default") { i++; need(i, ":"); st.sub.push_back(stmt(i)); }
        else if (type_start(i) && !(T[i].kind == T_ID && x == "__extension__")) return decl(i);
        else if (x == "return") { i++; st.k = S_RETURN; if (!is(i, ";")) { st.expr = expr(i); st.exprs.push_back(st.expr); } need(i, ";"); }
        else if (x == "if" || x == "while" || x == "switch") {
            if (x == "while") cur->loop = true;
            i++; need(i, "("); st.exprs.push_back(expr(i)); need(i, ")"); st.sub.push_back(stmt(i));
            int j = i; while (T[j].kind == T_HASH) j++;
            if (x == "if" && is(j, "else")) { i = j + 1; st.sub.push_back(stmt(i)); }
        } else if (x == "do") { i++; st.sub.push_back(stmt(i)); while (T[i].kind == T_HASH) i++; need(i, "while"); need(i, "("); if (!(is(i + 1, ")") && tx(i) == "0")) cur->loop = true;   // `do ... while (0)` of a macro is none
            st.exprs.push_back(expr(i)); need(i, ")"); need(i, ";"); }
        else if (x == "for") {
            cur->loop = true; i++; need(i, "("); sc.emplace_back();
            if (type_start(i)) st.sub.push_back(decl(i)); else { if (!is(i, ";")) st.exprs.push_back(expr(i)); need(i, ";"); }
            if (!is(i, ";")) st.exprs.push_back(expr(i));
            need(i, ";"); if (!is(i, ")")) st.exprs.push_back(expr(i));
            need(i, ")"); st.sub.push_back(stmt(i)); sc.pop_back();
        } else if (x == "break" || x == "continue") { i++; need(i, ";"); }
        else if (x == "goto") { i++; if (T[i].kind != T_ID) bad(i, "a computed goto"); i++; need(i, ";"); }
        else if (in(x, {"asm", "__asm__", "__asm"})) { if (cur->effect.empty()) cur->effect = "inline assembly"; while (!is(i, ";")) i = is(i, "(") ? match(i) : i + 1; i++; }
        else { st.k = S_EXPR; st.expr = expr(i); st.exprs.push_back(st.expr); need(i, ";"); }
        st.e = i; return st;
    }

    // ---- the proof ----
    static bool libm(sv x) {                   // no memory written but errno and the FP flags, which the run-time library carries over
        return in(x, {"sqrt", "sqrtf", "fabs", "fabsf", "abs", "labs", "llabs", "floor", "floorf", "ceil", "ceilf", "sin", "sinf", "cos", "cosf", "tan", "tanf", "atan", "atanf", "atan2", "atan2f",
            "exp", "expf", "log", "logf", "log10", "pow", "powf", "fmod", "fmodf", "fmin", "fmax", "__builtin_expect", "__builtin_fabs", "__builtin_sqrt", "__builtin_abs"});
    }
    int local_array(const Func& f, int n) const { int v = f.n[n].sym; return v >= 0 && f.vars[v].t.dims && !f.vars[v].t.ptr && !f.vars[v].param ? v : -1; }   // indexed more than once: no pointers in between
    int root(const Func& f, int n) const {     // the local variable an lvalue lies in, -1 when it is not inside one
        const Node& x = f.n[n];
        if (x.k == N_ID) return x.sym;
        if (x.k == N_MEMBER) return root(f, x.ch[0]);
        if (x.k == N_INDEX && (f.n[x.ch[0]].k == N_MEMBER || f.n[x.ch[0]].k == N_INDEX)) { int m = x.ch[0], deep = 0; while (f.n[m].k == N_INDEX) { m = f.n[m].ch[0]; deep++; } return f.n[m].k == N_MEMBER ? (array_member(f.n[m].op) && (!deep || mem.at(tx(f.n[m].op)).flat) ? root(f, m) : -1) : f.n[m].k == N_ID ? local_array(f, m) : -1; }
        if (x.k == N_INDEX && f.n[x.ch[0]].k == N_ID) { int v = f.n[x.ch[0]].sym; if (v >= 0 && f.vars[v].t.dims && !f.vars[v].param) return v; }
        return -1;
    }
    int inside(const Func& f, int n) const {   // the local variable an object may lie in; errs towards naming one
        const Node& x = f.n[n];
        if (x.k == N_ID) return x.sym;
        if (x.k == N_INDEX && f.n[x.ch[0]].k == N_ID) { int v = f.n[x.ch[0]].sym; return v >= 0 && f.vars[v].t.dims && !f.vars[v].param ? v : -1; }
        if (x.k == N_MEMBER || x.k == N_INDEX) return inside(f, x.ch[0]);
        if (x.k == N_ARROW || x.k == N_DEREF) return -1;
        for (int c : x.ch) { int v = inside(f, c); if (v >= 0) return v; }
        return -1;
    }
    std::string q(int b, int e) const { std::string s; for (int i = b; i < e; i++) { if (i > b && T[i].off > T[i - 1].off + T[i - 1].len) s += ' '; s += tx(i); } return "`" + (s.size() > 50 ? s.substr(0, 47) + "..." : s) + "`"; }
    // A member that is reached by one `->` from parameter p, which the function never changes: the N_ARROW node, else -1.
    int param_member(const Func& f, int n, int& p) const {
        int deep = 0; while (f.n[n].k == N_INDEX) { n = f.n[n].ch[0]; deep++; }
        if (f.n[n].k != N_ARROW || (deep && !array_member(f.n[n].op)) || (deep > 1 && !mem.at(tx(f.n[n].op)).flat)) return -1;
        int b = f.n[n].ch[0]; while (f.n[b].k == N_CAST) b = f.n[b].ch[0];
        if (f.n[b].k != N_ID || f.n[b].sym < 0 || !f.vars[f.n[b].sym].param || f.vars[f.n[b].sym].stat || f.vars[f.n[b].sym].addr) return -1;
        p = f.n[b].sym; for (const Node& x : f.n) if ((x.k == N_ASSIGN || x.k == N_INCDEC) && root(f, x.ch[0]) == p) return -1;
        return n;
    }
    // The second, weaker proof, for the body of a loop over a list: f writes nothing but members of what its parameters
    // point to, and every read of memory is of a named member, so that the two can be told apart. Throws like prove().
    void prove_members(Func& f) {
        prove(f, true); std::vector<char> ok(f.n.size(), 0), idx(f.n.size(), 0);
        for (const Node& x : f.n) if (x.k == N_ASSIGN && is(x.op, "=")) { int p, m = param_member(f, x.ch[0], p); if (m >= 0) ok[m] = 1; }   // written, not read
        for (const Node& x : f.n) if (x.k == N_INDEX) idx[x.ch[0]] = 1;
        const std::string what = "reads memory other than named members: ";
        for (size_t k = 0; k < f.n.size(); k++) {
            const Node& x = f.n[k];
            if (x.k == N_DEREF || x.k == N_ADDR) bad(x.b, what + q(x.b, x.e));
            if (x.k == N_ARROW && !ok[k]) {
                auto m = mem.find(tx(x.op)); if (m == mem.end() || m->second.odd || !m->second.scalar) bad(x.b, "reads a member this pass does not handle: " + q(x.b, x.e));
                if (!idx[k] && !m->second.lone) bad(x.b, "uses the address of an array member: " + q(x.b, x.e));
                f.ro.push_back((int)k);
            }
            if (x.k == N_INDEX) {
                int b = x.ch[0], deep = 1; while (f.n[b].k == N_INDEX) { b = f.n[b].ch[0]; deep++; }
                if (f.n[b].k == N_ARROW) { if (!array_member(f.n[b].op) || (deep > 1 && !mem.at(tx(f.n[b].op)).flat)) bad(x.b, what + q(x.b, x.e)); }
                else if (root(f, (int)k) < 0) bad(x.b, what + q(x.b, x.e));
            }
            if (x.k == N_ID && x.sym < 0) { auto g = globals.find(tx(x.op)); if (g != globals.end() && !g->second) bad(x.b, "reads the global structure or array " + q(x.b, x.e)); }
        }
    }
    void prove(Func& f, bool members_ok = false) {   // throws when f may write or do anything the caller can see; calls are checked later
        f.calls.clear(); f.sites.clear(); f.wr.clear(); f.ro.clear();
        for (int i = f.b; i < f.e; i++) if (T[i].kind == T_ID && isvol(tx(i))) bad(i, "something declared " + std::string(tx(i)));
        for (int i = f.b; i < f.e; i++) if (T[i].kind == T_ID && !keyword(tx(i)) && vol.count(tx(i))) bad(i, "uses `" + std::string(tx(i)) + "`, which is declared volatile, atomic or thread-local somewhere");
        for (int i = f.b; i < f.e; i++) if (is(i, "__func__") || is(i, "__FUNCTION__") || is(i, "__PRETTY_FUNCTION__")) bad(i, "uses __func__");
        for (size_t k = 0; k < f.n.size(); k++) {
            const Node& x = f.n[k];
            if (x.k == N_ASSIGN || x.k == N_INCDEC) {
                int v = root(f, x.ch[0]);
                if (int p, m; v < 0 && members_ok && (m = param_member(f, x.ch[0], p)) >= 0 && !mem.at(tx(f.n[m].op)).odd && mem.at(tx(f.n[m].op)).scalar) { f.wr.push_back({p, m, &f}); continue; }
                if (v < 0) bad(x.b, (f.n[x.ch[0]].k == N_ID ? "writes the global " : "writes through a pointer: ") + q(x.b, x.e));
            } else if (x.k == N_ADDR && inside(f, x.ch[0]) >= 0) bad(x.b, "takes the address of a local variable: " + q(x.b, x.e));
            else if (x.k == N_CALL) {
                const Node& c = f.n[x.ch[0]];
                if (c.k != N_ID || c.sym >= 0) bad(x.b, "calls through a pointer: " + q(x.b, x.e));
                if (Func* g = find(tx(c.op))) { f.calls.insert(g); f.sites.push_back({(int)k, g}); }
                else if (!libm(tx(c.op)) && !(readers && in(tx(c.op), {"strlen", "strcmp", "strncmp", "memcmp", "strcasecmp", "strncasecmp"}) && !globals.count(tx(c.op)))) bad(x.b, "calls " + std::string(tx(c.op)) + ", which is not defined in this file" + (ext ? " or this compilation" : ""));
            } else if (x.k == N_ID && x.sym >= 0 && f.vars[x.sym].bad) bad(x.b, "a variable of a kind this pass does not handle: " + q(x.b, x.e));
        }
        for (const Var& v : f.vars) if (v.t.dims && !v.param) escape(f, (int)(&v - f.vars.data()));
    }
    void escape(const Func& f, int v) const {  // a local array may only be indexed: its address stays in the function
        std::vector<char> ok(f.n.size(), 0);
        for (const Node& x : f.n) if (x.k == N_INDEX && f.n[x.ch[0]].k == N_ID) ok[x.ch[0]] = 1;
        for (size_t k = 0; k < f.n.size(); k++) if (f.n[k].k == N_ID && f.n[k].sym == v && !ok[k]) bad(f.n[k].b, "the address of the local array `" + std::string(f.vars[v].name) + "` is used");
    }

    // ---- runs of statements whose calls may overlap ----
    bool quiet(const Func& f, int n) const {   // evaluating n writes nothing and calls only proven functions
        const Node& x = f.n[n];
        if (x.k == N_ASSIGN || x.k == N_INCDEC) return false;
        if (x.k == N_ID && ((x.sym >= 0 && f.vars[x.sym].bad) || vol.count(tx(x.op)))) return false;
        if ((x.k == N_MEMBER || x.k == N_ARROW) && vol.count(tx(x.op))) return false;
        if (x.k == N_CALL) { const Node& c = f.n[x.ch[0]]; if (c.k != N_ID || c.sym >= 0) return false; Func* g = find(tx(c.op)); if (g ? !g->pure : !libm(tx(c.op))) return false; }
        for (int c : x.ch) if (!quiet(f, c)) return false;
        return true;
    }
    void reads(const Func& f, int n, const std::set<int>& skip, std::set<int>& r) const {
        if (skip.count(n)) return;
        if (f.n[n].k == N_ID && f.n[n].sym >= 0) r.insert(f.n[n].sym);
        for (int c : f.n[n].ch) reads(f, c, skip, r);
    }
    void cands(const Func& f, int n, std::vector<Cand>& c) const {   // unconditional outermost calls worth handing over, in order
        const Node& x = f.n[n];
        if (x.k == N_COND) { cands(f, x.ch[0], c); return; }
        if (x.k == N_LOGIC) { cands(f, x.ch[0], c); return; }
        if (x.k == N_CALL && f.n[x.ch[0]].k == N_ID) { auto d = by.find(std::string(tx(f.n[x.ch[0]].op))); if (d != by.end() && d->second->pure && d->second->heavy && takes(f, *d->second, (int)x.ch.size() - 1)) { c.push_back({n, d->second}); return; } }
        for (int k : x.ch) cands(f, k, c);
    }
    bool takes(const Func& f, const Func& g, int nargs) const {
        if ((int)g.par.size() != nargs) return false;
        if (&f == &g) return true;
        auto p = first.find(sv(g.name)); return p != first.end() && p->second < f.b;
    }
    bool plain_var(const Func& f, int v) const { const Var& x = f.vars[v]; return !x.bad && !x.addr && !x.t.dims && !x.t.func && !x.t.cons && !x.stat; }
    bool items(const Func& f, const Stmt& s, std::vector<Item>& out) const {      // one simple statement as assignments; false: it ends a run
        if (s.k == S_EXPR) {
            const Node& x = f.n[s.expr]; if (x.k != N_ASSIGN || is(x.b, "(")) return false;
            const Node& l = f.n[x.ch[0]]; if (l.k != N_ID || l.sym < 0 || is(l.b, "(") || !plain_var(f, l.sym) || !quiet(f, x.ch[1])) return false;
            out.push_back({&s, -1, l.sym, x.ch[1], {}, false}); return true;
        }
        if (s.k == S_RETURN) { if (s.expr < 0 || !f.retok || !quiet(f, s.expr)) return false; out.push_back({&s, -1, -1, s.expr, {}, false}); return true; }
        if (s.k == S_DECL) {
            for (size_t k = 0; k < s.decls.size(); k++) { const Decl& d = s.decls[k]; if (!plain_var(f, d.var) || d.init == -2 || (d.init >= 0 && !quiet(f, d.init))) return false; }
            for (size_t k = 0; k < s.decls.size(); k++) out.push_back({&s, (int)k, s.decls[k].var, s.decls[k].init, {}, false});
            return true;
        }
        return false;
    }
    void find_runs(Func& f, const Stmt& s) {
        if (s.k == S_BLOCK)
            for (size_t i = 0; i < s.sub.size();) { size_t e = try_run(f, s.sub.data(), s.sub.size(), i); i = e > i ? e : i + 1; }
        else for (const Stmt& c : s.sub) if (c.k == S_EXPR || c.k == S_RETURN) try_run(f, &c, 1, 0);   // `if (x) return f(a) + f(b);`
        for (const Stmt& c : s.sub) if (c.k == S_BLOCK || c.k == S_OTHER) find_runs(f, c);
    }
    size_t try_run(Func& f, const Stmt* sub, size_t nsub, size_t at) {
        std::vector<Item> it; std::set<int> dw, dr, hoisted; size_t end = at, total = 0; std::vector<Item> best; size_t best_end = at;
        for (size_t i = at; i < nsub; i++) {
            const Stmt& s = sub[i]; if (s.k == S_EMPTY && !it.empty()) { end = i + 1; continue; }
            std::vector<Item> add; if (!items(f, s, add)) break;
            bool stop = false;
            for (Item& x : add) {
                if (x.rhs >= 0) cands(f, x.rhs, x.c);
                if (it.empty() && x.c.empty()) { stop = true; break; }           // a run starts with a call
                std::set<int> now, rest, skip;                                    // read before the other calls / after them
                for (const Cand& c : x.c) { skip.insert(c.node); for (size_t k = 1; k < f.n[c.node].ch.size(); k++) reads(f, f.n[c.node].ch[k], {}, now); }
                if (x.rhs >= 0) reads(f, x.rhs, skip, rest);
                if (x.lhs >= 0 && x.di < 0 && !is(f.n[x.s->expr].op, "=")) rest.insert(x.lhs);
                auto meets = [](const std::set<int>& a, const std::set<int>& b) { for (int v : a) if (b.count(v)) return true; return false; };
                if (x.di >= 0) {                                                  // the declaration moves in front of the run: its name must not mean something else there
                    for (int t = sub[at].b; t < f.vars[x.lhs].tok; t++) if (T[t].kind == T_ID && tx(t) == f.vars[x.lhs].name) stop = true;
                    if (stop) break;
                }
                x.defer = !x.c.empty();
                if (x.c.empty()) { std::set<int> w; if (x.lhs >= 0) w.insert(x.lhs); if (meets(rest, dw) || meets(w, dr) || meets(w, dw)) x.defer = true; }
                else if (meets(now, dw)) { stop = true; break; }                  // needs the result of an earlier call
                if (x.s->k == S_RETURN || (x.lhs >= 0 && f.vars[x.lhs].t.agg)) x.defer = true;   // a structure may hold an array an earlier call is reading
                if (x.defer) { dr.insert(rest.begin(), rest.end()); if (x.lhs >= 0) dw.insert(x.lhs); }
                total += x.c.size(); it.push_back(x);
            }
            if (stop) { if (add.size() > 1 && s.k == S_DECL) while (!it.empty() && it.back().s == &s) { total -= it.back().c.size(); it.pop_back(); } break; }   // a declaration is taken whole or not at all
            end = i + 1;
            if (!add.empty()) { bool any = false; for (const Item& x : it) if (x.s == &s && !x.c.empty()) any = true; if (any && total >= 2) { best = it; best_end = end; } }
            if (s.k == S_RETURN) break;
        }
        if (best.empty()) {                    // `return c ? f(a) + f(b) : x;`: the calls overlap when their arm is chosen
            std::vector<Item> one; const Stmt& s = sub[at]; if ((s.k != S_EXPR && s.k != S_RETURN) || !items(f, s, one)) return at;
            const Node& n = f.n[one[0].rhs]; if (n.k != N_COND) return at;
            std::vector<Cand> c0, c[2]; cands(f, n.ch[0], c0); cands(f, n.ch[1], c[0]); cands(f, n.ch[2], c[1]);
            int a = c[0].size() >= c[1].size() ? 0 : 1; if (!c0.empty() || c[a].size() < 2) return at;
            one[0].c = c[a]; one[0].defer = true; Run r; r.b = s.b; r.e = s.e; r.it = one; r.total = (int)c[a].size(); r.cond = n.ch[0]; r.arm = a + 1; f.runs.push_back(r); return at + 1;
        }
        Run r; r.b = sub[at].b; r.e = sub[best_end - 1].e; r.it = best; for (const Item& x : best) r.total += (int)x.c.size();
        f.runs.push_back(r); return best_end;
    }

    // ---- loops over a list: `while (q) { f(q, ...); q = q->next; }` ----
    std::map<std::pair<const Func*, int>, std::string> whynot;
    // The place of a member as text the compiler can evaluate: `((T)0)->m`, T from the declarations in f.
    std::string place(const Func& f, int n) const {
        const Node& x = f.n[n];
        if (x.k == N_ID && x.sym >= 0) return "((" + f.vars[x.sym].type + ")0)";
        if (x.k == N_CAST) return "((" + text(x.op + 1, match(x.op) - 1) + ")0)";
        if (x.k == N_ARROW) return "((__typeof__(" + place(f, x.ch[0]) + "))0)->" + std::string(tx(x.op));
        if (x.k == N_INDEX) return "(" + place(f, x.ch[0]) + ")[0]";
        if (x.k == N_MEMBER) return "(" + place(f, x.ch[0]) + ")." + std::string(tx(x.op));
        bad(x.b, "reads through a pointer this pass cannot name: " + q(x.b, x.e));
    }
    std::string element(const Func& f, int n) const {              // the scalar inside, when the member is an array
        std::string s = place(f, n);
        for (bool more = true; more;) { more = false; for (size_t k = 0; k < f.n.size(); k++) if (f.n[k].k == N_INDEX && f.n[k].ch[0] == n) { n = (int)k; s = "(" + s + ")[0]"; more = true; break; } }
        return s;
    }
    typedef std::vector<std::pair<const Func*, int>> Places;
    // Members written and read by g and all it calls, when parameter `arg` of g is the list element (-1: none is). Throws
    // when anything else may be written.
    static void effects(const Func& g, int arg, std::set<std::pair<const Func*, int>>& seen, Places& w, Places& rd) {
        if (!seen.insert({&g, arg}).second) return;
        const Unit& u = *g.u;
        for (const Write& x : g.wr) { if (x.par != arg) u.bad(0, g.name + " writes a member of something that is not the list element"); w.push_back({&g, x.node}); }
        for (int n : g.ro) { int p; if (arg >= 0 && u.param_member(g, n, p) >= 0 && p == arg) continue; rd.push_back({&g, n}); }   // its own element: no other call writes that one
        for (auto& c : g.sites) {
            const Node& x = g.n[c.first]; int to = -1; bool kept = true;
            for (const Node& y : g.n) if ((y.k == N_ASSIGN || y.k == N_INCDEC) && arg >= 0 && u.root(g, y.ch[0]) == arg) kept = false;
            for (size_t k = 1; k < x.ch.size() && kept; k++) { int a = x.ch[k]; while (g.n[a].k == N_CAST) a = g.n[a].ch[0]; if (arg >= 0 && g.n[a].k == N_ID && g.n[a].sym == arg && to < 0) to = (int)k - 1; }
            effects(*c.second, to, seen, w, rd);
        }
    }
    bool null_test(const Func& f, int n, int& q) const {
        const Node& x = f.n[n]; auto id = [&](int k) { return f.n[k].k == N_ID && f.n[k].sym >= 0 ? f.n[k].sym : -1; };
        auto zero = [&](int k) { while (f.n[k].k == N_CAST) k = f.n[k].ch[0]; return f.n[k].k == N_CONST && tx(f.n[k].op) == "0"; };
        if (x.k == N_ID) return (q = id(n)) >= 0;
        if (x.k != N_BIN || !is(x.op, "!=")) return false;
        q = zero(x.ch[1]) ? id(x.ch[0]) : zero(x.ch[0]) ? id(x.ch[1]) : -1; return q >= 0;
    }
    bool advance(const Func& f, int n, int q, int& next) const {   // q = q->next
        const Node& x = f.n[n]; if (x.k != N_ASSIGN || !is(x.op, "=") || f.n[x.ch[0]].k != N_ID || f.n[x.ch[0]].sym != q) return false;
        const Node& a = f.n[x.ch[1]]; if (a.k != N_ARROW) return false;
        int b = a.ch[0]; while (f.n[b].k == N_CAST) b = f.n[b].ch[0];
        next = x.ch[1]; auto m = mem.find(tx(a.op)); return f.n[b].k == N_ID && f.n[b].sym == q && m != mem.end() && !m->second.odd && m->second.scalar && m->second.lone;
    }
    void find_loops(Func& f, const Stmt& s) {
        if (s.k == S_OTHER && (is(s.b, "while") || is(s.b, "for"))) try_loop(f, s);
        for (const Stmt& c : s.sub) if (c.k == S_BLOCK || c.k == S_OTHER) find_loops(f, c);
    }
    void try_loop(Func& f, const Stmt& s) {
        const Stmt& body = s.sub.back(); std::vector<const Stmt*> st;
        if (body.k == S_BLOCK) { for (const Stmt& c : body.sub) if (c.k != S_EMPTY) st.push_back(&c); } else st.push_back(&body);
        const Stmt* call = nullptr;
        for (const Stmt* c : st) if (c->k == S_EXPR && f.n[c->expr].k == N_CALL && !is(c->b, "(")) { if (call) return; call = c; }
        if (!call) return;
        const Node& cn = f.n[call->expr]; if (f.n[cn.ch[0]].k != N_ID || f.n[cn.ch[0]].sym >= 0) return;
        Func* g = find(tx(f.n[cn.ch[0]].op)); if (!g) return;
        try {
            if (!strict) bad(s.b, "-fno-strict-aliasing");
            int q = -1, next = -1, cond = -1, upd = -1;
            if (is(s.b, "while")) cond = s.exprs[0];
            else {                                                 // the expression between the semicolons, and the one after them
                int s1 = -1, s2 = -1, d = 0; for (int k = s.b + 2, e = match(s.b + 1) - 1; k < e; k++) { if (is(k, "(") || is(k, "[") || is(k, "{")) d++; else if (is(k, ")") || is(k, "]") || is(k, "}")) d--; else if (!d && is(k, ";")) (s1 < 0 ? s1 : s2) = k; }
                if (s.sub.size() > 1) bad(s.b, "a declaration in the loop header");
                for (int k : s.exprs) { if (f.n[k].b > s1 && f.n[k].e <= s2) cond = k; if (f.n[k].b > s2) upd = k; }
            }
            if (cond < 0 || !null_test(f, cond, q)) bad(s.b, "the loop does not end at a null pointer only");
            if (!plain_var(f, q)) bad(s.b, "the list pointer is not a plain local variable");
            bool past = false; std::set<int> set{q};
            for (const Stmt* c : st) {
                if (c == call) { if (past) bad(c->b, "the list pointer moves before the call"); continue; }
                if (c->k == S_EXPR && !past && advance(f, c->expr, q, next)) { past = true; continue; }
                const Node* x = c->k == S_EXPR ? &f.n[c->expr] : nullptr;      // a counter
                if (!x || (x->k != N_INCDEC && !(x->k == N_ASSIGN && f.n[x->ch[1]].k == N_CONST)) || f.n[x->ch[0]].k != N_ID || f.n[x->ch[0]].sym < 0 || !plain_var(f, f.n[x->ch[0]].sym) || f.n[x->ch[0]].sym == q) bad(c->b, "another statement in the loop: " + this->q(c->b, c->e));
                set.insert(f.n[x->ch[0]].sym);
            }
            if (upd >= 0 && (past || !advance(f, upd, q, next))) bad(s.b, "the loop does not step from one list element to the next");
            if (next < 0) bad(s.b, "the loop does not step from one list element to the next");
            if (g->u != this || !g->sig.empty() || !takes(f, *g, (int)cn.ch.size() - 1)) bad(s.b, g->name + " is not declared with these arguments in this file before " + f.name);
            if (!g->wrefuse.empty()) bad(s.b, g->name + ": " + g->wrefuse);
            int arg = -1;
            for (size_t k = 1; k < cn.ch.size(); k++) {
                const Node& a = f.n[cn.ch[k]];
                if (a.k == N_ID && a.sym == q) { if (arg >= 0) bad(a.b, "passes the list element twice"); arg = (int)k - 1; }
                else if (a.k != N_CONST && !(a.k == N_ID && a.sym >= 0 && !set.count(a.sym) && plain_var(f, a.sym))) bad(a.b, "an argument that is not a plain local variable or a constant: " + this->q(a.b, a.e));
            }
            if (arg < 0) bad(s.b, "does not pass the list element");
            Places w, rd; std::set<std::pair<const Func*, int>> seen; effects(*g, arg, seen, w, rd);
            if (w.empty()) bad(s.b, "the call does nothing that is seen");
            rd.push_back({&f, next}); std::set<std::string> gd;
            // Tests for the compiler: a written member and a read one lie at different places of their structures, or hold
            // different scalar types of which the written one is floating point (then they cannot be the same object).
            for (auto& a : w) {
                const Unit& ua = *a.first->u; std::string pw = ua.place(*a.first, a.second), ew = ua.element(*a.first, a.second);
                if (&ua != this && !known(pw)) bad(s.b, "a type of another file");
                for (auto& b : rd) {
                    const Unit& ub = *b.first->u; std::string pr = ub.place(*b.first, b.second), er = ub.element(*b.first, b.second);
                    if (&ub != this && !known(pr)) bad(s.b, "a type of another file");
                    std::string t = "((unsigned long)&" + pr + " + sizeof(" + pr + ") <= (unsigned long)&" + pw + " || (unsigned long)&" + pw + " + sizeof(" + pw + ") <= (unsigned long)&" + pr + " || (sizeof(" + er + ") > 1 && (";
                    for (const char* ty : {"double", "float"}) t += std::string(ty[0] == 'd' ? "" : " || ") + "(__builtin_types_compatible_p(__typeof__(" + ew + "), " + ty + ") && !__builtin_types_compatible_p(__typeof__(" + er + "), " + ty + "))";
                    gd.insert(t + ")))");
                }
            }
            f.loops.push_back({&s, call, q, g, arg, std::vector<std::string>(gd.begin(), gd.end())});
        } catch (const Bad& x) { whynot[{&f, call->expr}] = x.why; }
    }
    bool known(const std::string& t) const {   // every name in the text means something in this file too
        std::vector<Tok> k; lex(t, k);
        for (const Tok& i : k) if (i.kind == T_ID) { sv x = sv(t).substr(i.off, i.len); if (!keyword(x) && !tds.count(x) && !mem.count(x) && !defs.count("struct " + std::string(x))) return false; }
        return true;
    }

    // ---- output ----
    enum Mode { M_KEEP, M_PLAIN, M_DEPTH };
    std::unordered_set<std::string> made; int nsite = 0;
    static std::string P(const Func& g) { return "__ic_p_" + g.name; }
    static std::string D(const Func& g) { return "__ic_d_" + g.name; }
    static std::string J(const Func& g) { return "struct __ic_j_" + g.name; }
    std::string with_depth(const Func& g) const { return g.par.empty() ? "int __ic_n" : g.params + ", int __ic_n"; }
    // tokens [b, e) with calls renamed for the mode, candidate calls replaced, runs expanded
    std::string render(const Func& f, int b, int e, Mode m, const std::map<int, std::pair<int, std::string>>& rep, const std::string& depth) const {
        std::string o; int last = b; auto upto = [&](int i) { if (last < i) o += S.substr(T[last].off, T[i].off - T[last].off); last = i; };
        std::map<int, const Node*> call; if (m != M_KEEP) for (const Node& x : f.n) if (x.k == N_CALL && x.b >= b && x.e <= e && f.n[x.ch[0]].k == N_ID && f.n[x.ch[0]].sym < 0) { auto d = by.find(std::string(tx(f.n[x.ch[0]].op))); if (d != by.end() && d->second->split) call[f.n[x.ch[0]].op] = &x; }
        std::map<int, bool> close;             // ")" tokens that need the depth argument in front (value: there are other arguments)
        for (int i = b; i < e; i++) {
            auto r = rep.find(i);
            if (r != rep.end()) { upto(i); o += r->second.second; i = r->second.first - 1; last = r->second.first; if (last < e) o += " "; continue; }
            auto c = call.find(i);
            if (c != call.end()) { const Func& g = *by.at(std::string(tx(i))); bool d = m == M_DEPTH; upto(i); o += d ? D(g) : P(g); last = i + 1; if (d) close[c->second->e - 1 - trailing(f, *c->second)] = c->second->ch.size() > 1; }
            auto cl = close.find(i); if (cl != close.end()) { upto(i); o += (cl->second ? ", " : "") + depth; }
        }
        if (last < e) o += S.substr(T[last].off, T[e - 1].off + T[e - 1].len - T[last].off);
        return o;
    }
    int trailing(const Func&, const Node& x) const { int k = 0, i = x.b; while (is(i, "(") && match(i) == x.e - k) { i++; k++; } return k; }    // parentheses around the whole call
    std::string body(Func& f, Mode m, std::string& before);
    std::string run(Func& f, const Run& r, Mode m, std::string& before);
    std::string loop(Func& f, const Loop& l, std::string& before);
    void job(const Func& g, std::string& o) {  // what is needed to hand g over: argument block, prototypes, runner
        if (!made.insert("j" + g.name).second) return;
        if (g.split) protos(g, o);
        o += J(g) + " { struct gpucc_ic_job h; " + g.ret + " r; int n;";
        for (size_t k = 0; k < g.par.size(); k++) o += " " + g.par[k].first + " a" + std::to_string(k) + ";";
        o += " };\nstatic void __ic_r_" + g.name + "(void *p) { " + J(g) + " *j = (" + J(g) + " *)p; j->r = " + (g.split ? D(g) : g.name) + "(";
        for (size_t k = 0; k < g.par.size(); k++) o += (k ? ", j->a" : "j->a") + std::to_string(k);
        o += (g.split ? (g.par.empty() ? "j->n" : ", j->n") : "") + std::string("); }\n");
    }
    void protos(const Func& g, std::string& o) {
        if (!made.insert("p" + g.name).second) return;
        o += "static " + g.ret + " " + P(g) + "(" + (g.par.empty() ? "void" : g.params) + ");\nstatic " + g.ret + " " + D(g) + "(" + with_depth(g) + ");\n";
    }
};

// Names that must not appear in a proven function: file-scope objects and structure members declared with volatile / _Atomic /
// __thread, the type names and tags made of those, and whatever is declared with such a type. By name, over the whole
// file: errs towards refusing. (What a function declares itself is checked where it is parsed.)
inline void Unit::taint() {
    std::vector<char> infn(T.size(), 0); for (const Func& f : store) for (int i = f.b; i < f.e; i++) infn[i] = 1;
    for (bool more = true; more;) {
        more = false; std::vector<std::pair<int, bool>> st; int b = 0; bool carry = false;   // st: per open brace the start of the text before it (-1: not a structure), and whether a member is tainted
        for (int i = 0; i < (int)T.size(); i++) {
            if (infn[i]) { b = i + 1; carry = false; continue; }
            if (T[i].kind != T_END && !is(i, ";") && !is(i, "{") && !is(i, "}")) continue;
            bool hot = carry, agg = false, td = false; int depth = 0; carry = false;
            for (int j = b; j < i; j++) if (T[j].kind == T_ID) {
                sv x = tx(j); hot |= isvol(x) || hot_types.count(x); agg |= x == "struct" || x == "union"; td |= x == "typedef";
                if (in(x, {"typeof", "__typeof__", "__typeof"})) for (int k = b; k < i; k++) hot |= T[k].kind == T_ID && vol.count(tx(k));
            }
            if (hot) {
                for (int j = b; j < i; j++) {
                    if (is(j, "(")) { if (!is(j + 1, "*")) depth++; } else if (is(j, ")")) { if (depth) depth--; }   // names of parameters mean nothing outside
                    if (T[j].kind != T_ID || depth || keyword(tx(j))) continue;
                    vol.insert(tx(j));
                    if ((td || (j > 0 && (is(j - 1, "struct") || is(j - 1, "union")))) && hot_types.insert(tx(j)).second) more = true;
                }
                if (!st.empty()) st.back().second = true;
            }
            if (is(i, "{")) st.push_back({agg && i > b && T[i - 1].kind == T_ID ? b : -1, false});
            else if (is(i, "}") && !st.empty()) {
                auto [sb, h] = st.back(); st.pop_back();
                if (h && sb >= 0) {                    // a structure with such a member: its tag, and what is declared after the brace
                    carry = true;
                    for (int j = sb; j < i && !is(j, "{"); j++) {
                        if (T[j].kind == T_ID && j > 0 && (is(j - 1, "struct") || is(j - 1, "union"))) { vol.insert(tx(j)); if (hot_types.insert(tx(j)).second) more = true; }
                        if (is(j, "typedef")) { int e = i + 1; for (; T[e].kind != T_END && !is(e, ";"); e++) if (T[e].kind == T_ID && !keyword(tx(e))) { vol.insert(tx(e)); if (hot_types.insert(tx(e)).second) more = true; } }
                    }
                }
            }
            b = i + 1;
        }
    }
    for (Func& f : store) for (Var& v : f.vars) { std::vector<Tok> t; lex(v.type, t); for (const Tok& k : t) if (hot_types.count(sv(v.type).substr(k.off, k.len))) v.bad = true; }
}

inline void Unit::file_scope() {
    sc.clear();
    for (int i = 0; T[i].kind != T_END;) {
        if (T[i].kind == T_HASH) { if (tx(i).find("weak") != sv::npos) { std::vector<Tok> t; lex(tx(i).substr(1), t); for (auto& k : t) weak.insert(std::string(tx(i).substr(1).substr(k.off, k.len))); } i++; continue; }
        if (is(i, ";")) { i++; continue; }
        int at = i;
        try {
            if (is(i, "asm") || is(i, "__asm__") || is(i, "__asm")) { i = match(i + 1); continue; }
            if (is(i, "_Static_assert")) { i = match(i + 1); continue; }
            Specs s = specs(i); bool done = false;
            if (!s.any && !is(i, "*") && T[i].kind != T_ID) bad(i, "unknown");
            while (!done) {
                if (is(i, ";")) { i++; break; }
                Declarator d = declarator(i);
                if (d.name < 0) bad(i, "unknown");
                sv nm = tx(d.name); first.emplace(nm, at);
                std::string a = s.attrs + d.attrs; if (a.find("weak") != std::string::npos || a.find("alias") != std::string::npos || a.find("ifunc") != std::string::npos) weak.insert(std::string(nm));
                if (s.td) { TypeInfo t = s.t; t.ptr += d.ptr; t.dims += d.dims; t.func |= d.func || d.complex; t.agg = s.t.agg && !d.ptr; t.cons = d.ptr ? d.topconst : s.t.cons; tds[nm] = t; }
                if (!d.func && !s.td) { bool plain = !s.t.dims && !d.dims && !d.complex && !(s.t.agg && !s.t.ptr && !d.ptr); auto g = globals.emplace(nm, plain); g.first->second &= plain; }
                if (d.func && s.stat) statics.insert(nm);
                if (s.td) defs["typedef " + std::string(nm)] = joined(at, i);
                bool old = d.func && !s.td && type_start(i);
                if (d.func && !s.td && (is(i, "{") || old)) {
                    if (old) while (!is(i, "{") && T[i].kind != T_END) i++;
                    int open = i; i = match(i); s.b = at; function(s, d, open, old); done = true; break;
                }
                if (is(i, "=")) while (!is(i, ",") && !is(i, ";")) { if (T[i].kind == T_END) bad(i, "unknown"); i = (is(i, "(") || is(i, "{") || is(i, "[")) ? match(i) : i + 1; }
                if (is(i, ",")) i++; else if (!is(i, ";")) bad(i, "unknown");
            }
        } catch (const Bad&) {                 // not understood: skip to the end of the declaration
            i = at;
            try {
                for (bool par = false;; ) { if (T[i].kind == T_END) break; if (is(i, ";")) { i++; break; } if (is(i, "{")) { i = match(i); if (par) break; continue; } par = false; if (is(i, "(")) { i = match(i); par = true; continue; } if (is(i, "[")) { i = match(i); continue; } i++; }
            } catch (const Bad&) { while (T[i].kind != T_END) i++; }
        }
    }
}

inline void Unit::function(const Specs& s, const Declarator& d, int open, bool old) {
    store.emplace_back(); Func& f = store.back();
    f.name = std::string(tx(d.name)); f.b = s.b; f.open = open; f.e = match(open); f.stat = s.stat; f.inl = s.inl;
    f.retok = !(d.complex || s.t.func || s.t.dims || s.vol || s.body);
    f.ret = vtype(s, d); f.params = text(d.pb, d.pe);
    std::string a = s.attrs + d.attrs;
    f.u = this;
    if (want && !want->count(tx(d.name))) { f.parse_err = f.refuse = f.sig = "not looked at"; return; }
    if (old) f.refuse = "an old-style definition";
    else if (d.complex || s.t.func || s.t.dims) f.refuse = "a return type this pass does not handle";
    else if (s.vol || s.body) f.refuse = "a return type this pass does not handle";
    else if (s.t.cons && !d.ptr) f.refuse = "a return type this pass does not handle";
    else if (s.inl && !s.stat) f.refuse = "inline without static";
    for (const char* w : {"weak", "alias", "ifunc", "noreturn", "constructor", "destructor", "section", "naked", "target", "regparm", "ms_abi", "interrupt", "cleanup", "alignas", "asm"}) if (a.find(w) != std::string::npos && f.refuse.empty()) f.refuse = std::string("attribute ") + w;
    const bool nothing = s.t.isvoid && !d.ptr;
    cur = &f; sc.assign(1, {});
    try {
        int i = d.pb;
        if (!(is(i, "void") && i + 1 == d.pe))
            while (i < d.pe) {
                if (is(i, "...")) bad(i, "a variable number of arguments");
                Specs ps = specs(i); Declarator pd = declarator(i);
                if (old) { f.par.clear(); break; }
                if (pd.name < 0 || !ps.any) bad(i, "a parameter this pass does not handle");
                int v = new_var(ps, pd, true); sc.back()[tx(pd.name)] = v; Var& x = f.vars[v];
                if ((ps.t.dims || pd.dims > 1 || x.bad) && f.refuse.empty()) f.refuse = "a parameter this pass does not handle: `" + std::string(x.name) + "`";
                Declarator t = pd; std::string ty = vtype(ps, pd); if (pd.dims) ty = (ps.t.cons && !pd.ptr ? "const " : "") + ty + "*";
                f.par.push_back({ty, std::string(x.name)});
                if (i < d.pe) need(i, ",");
            }
        for (size_t k = 0; k < f.par.size(); k++) f.args += (k ? ", " : "") + f.par[k].second;
        if (old) bad(open, "an old-style definition");
        int j = open; f.body = stmt(j);
        for (const Node& x : f.n) if (x.k == N_ADDR) { int v = inside(f, x.ch[0]); if (v >= 0) f.vars[v].addr = true; }
    } catch (const Bad& x) { f.parse_err = x.why; }
    f.sig = f.refuse; if (nothing && f.refuse.empty()) f.refuse = "returns nothing";
    sc.clear(); cur = nullptr;
}

inline std::string Unit::run(Func& f, const Run& r, Mode m, std::string& before) {
    std::string o, A, B, L, dn = m == M_DEPTH ? "__ic_n - 1" : "__ic_n", plain; int k = 0; std::string joins;
    for (const Item& x : r.it) if (x.di >= 0) o += f.vars[x.lhs].type + " " + std::string(f.vars[x.lhs].name) + "; ";
    for (const Item& x : r.it) {
        std::map<int, std::pair<int, std::string>> rep;
        if (r.cond >= 0) rep[f.n[r.cond].b] = {f.n[r.cond].e, r.arm == 1 ? "1" : "0"};   // the other arm stays for the type of the result
        for (const Cand& c : x.c) {
            const Node& n = f.n[c.node]; const Func& g = *c.g; k++; std::string id = std::to_string(k); bool lastc = k == r.total;
            job(g, before);
            auto arg = [&](size_t a) { return render(f, f.n[n.ch[a + 1]].b, f.n[n.ch[a + 1]].e, m == M_KEEP ? M_KEEP : M_PLAIN, {}, dn); };
            if (lastc) {
                A += g.ret + " __ic_t = " + (g.split ? D(g) : g.name) + "("; for (size_t a = 0; a < g.par.size(); a++) A += (a ? ", " : "") + arg(a);
                A += (g.split ? (g.par.empty() ? "" : ", ") + dn : "") + std::string("); "); rep[n.b] = {n.e, "__ic_t"};
            } else {
                o += J(g) + " __ic_j" + id + "; "; A += "__ic_j" + id + ".h.f = __ic_r_" + g.name + "; __ic_j" + id + ".n = " + dn + "; ";
                for (size_t a = 0; a < g.par.size(); a++) A += "__ic_j" + id + ".a" + std::to_string(a) + " = " + arg(a) + "; ";
                A += "gpucc_ic_push(&__ic_j" + id + ".h); "; joins = "gpucc_ic_join(&__ic_j" + id + ".h); " + joins; rep[n.b] = {n.e, "__ic_j" + id + ".r"};
            }
        }
        if (x.rhs < 0) continue;               // a declaration without a value
        auto stm = [&](const std::map<int, std::pair<int, std::string>>& rp, Mode mm) {
            std::string v = render(f, f.n[x.rhs].b, f.n[x.rhs].e, mm, rp, dn);
            if (x.s->k == S_RETURN) return "return " + v + "; ";
            return std::string(f.vars[x.lhs].name) + " " + (x.di >= 0 ? "=" : std::string(tx(f.n[x.s->expr].op))) + " " + v + "; ";
        };
        std::string t = stm(rep, m == M_KEEP ? M_KEEP : M_PLAIN);
        if (x.s->k == S_RETURN && m == M_KEEP) t = "{ " + f.ret + " __ic_v = " + t.substr(7) + "gpucc_ic_leave(&@S); return __ic_v; } ";
        (x.defer ? B : A) += t; plain += stm({}, M_KEEP);
    }
    auto wrap = [&](const std::string& t, Mode mm) { if (r.cond < 0) return t; return std::string(r.arm == 1 ? "{ if (" : "{ if (!(") + render(f, f.n[r.cond].b, f.n[r.cond].e, mm, {}, dn) + (r.arm == 1 ? ") " : ")) ") + t + " else { " + render(f, r.b, r.e, mm, {}, dn) + " } }"; };
    if (m == M_DEPTH) return wrap("{ " + o + A + joins + B + "}", M_DEPTH);
    std::string site = "__ic_s" + std::to_string(nsite++); before += "static struct gpucc_ic_site " + site + ";\n";
    bool ret = r.it.back().s->k == S_RETURN; size_t p; while ((p = B.find("@S")) != std::string::npos) B.replace(p, 2, site);
    std::string hoist; for (const Item& x : r.it) if (x.di >= 0) hoist += f.vars[x.lhs].type + " " + std::string(f.vars[x.lhs].name) + "; ";
    return hoist + wrap("{ int __ic_n; if (" + site + ".skip > 0) { " + site + ".skip--; __ic_n = 0; } else __ic_n = gpucc_ic_enter(&" + site + "); if (__ic_n <= 0) { " + plain + "} else { " + o.substr(hoist.size()) + A + joins + B +
           (ret ? "" : "gpucc_ic_leave(&" + site + "); ") + "} }", M_KEEP);
}

// The loop collects 1024 elements at a time; __ic_l_N halves that array, offering the first half and doing the second.
// A list that ends has no element twice, and the calls do not change the links.
inline std::string Unit::loop(Func& f, const Loop& l, std::string& before) {
    const Func& g = *l.g; const Node& cn = f.n[l.call->expr]; std::string id = std::to_string(nsite++), c = "struct __ic_c_" + id, b = "struct __ic_b_" + id, call = g.name + "(", set;
    const std::string qt = g.par[l.qarg].first;
    before += c + " { int none;"; for (size_t k = 0; k < g.par.size(); k++) if ((int)k != l.qarg) before += " " + g.par[k].first + " a" + std::to_string(k) + ";";
    for (size_t k = 0; k < g.par.size(); k++) { bool e = (int)k == l.qarg; call += (k ? ", " : "") + (e ? std::string("q[i]") : "c->a" + std::to_string(k)); if (!e) set += " __ic_c.a" + std::to_string(k) + " = " + text(f.n[cn.ch[k + 1]].b, f.n[cn.ch[k + 1]].e) + ";"; }
    before += " };\n" + b + " { struct gpucc_ic_job h; " + c + " *c; " + qt + " *q; long n; int d; };\nstatic void __ic_x_" + id + "(void *p);\n"
        "static void __ic_l_" + id + "(" + c + " *c, " + qt + " *q, long n, int d) { if (d <= 0 || n < 2) { long i; for (i = 0; i < n; i++) " + call + "); return; } { " + b + " j; j.h.f = __ic_x_" + id +
        "; j.c = c; j.q = q; j.n = n / 2; j.d = d - 1; gpucc_ic_push(&j.h); __ic_l_" + id + "(c, q + n / 2, n - n / 2, d - 1); gpucc_ic_join(&j.h); } }\n"
        "static void __ic_x_" + id + "(void *p) { " + b + " *j = (" + b + " *)p; __ic_l_" + id + "(j->c, j->q, j->n, j->d); }\nstatic struct gpucc_ic_site __ic_s" + id + ";\n";
    std::string gd; for (auto& t : l.guard) gd += " && " + t;
    const std::string s = "__ic_s" + id, flush = "__ic_l_" + id + "(&__ic_c, __ic_q, __ic_m, __ic_n);";
    std::string coll = render(f, l.s->b, l.s->e, M_KEEP, {{l.call->b, {l.call->e, "{ __ic_q[__ic_m] = " + std::string(f.vars[l.q].name) + "; if (++__ic_m == 1024) { " + flush + " __ic_m = 0; } }"}}}, "");
    return "{ int __ic_n = 0; if (1" + gd + ") { if (" + s + ".skip > 0) " + s + ".skip--; else __ic_n = gpucc_ic_enter(&" + s + "); } if (__ic_n <= 0) { " + text(l.s->b, l.s->e) + " } else { " + c + " __ic_c; " + qt +
        " __ic_q[1024]; long __ic_m = 0; __ic_c.none = 0;" + set + " " + coll + " " + flush + " gpucc_ic_leave(&" + s + "); } }";
}

inline std::string Unit::body(Func& f, Mode m, std::string& before) {
    std::map<int, std::pair<int, std::string>> rep;
    if (m == M_KEEP) for (const Loop& l : f.loops) rep[l.s->b] = {l.s->e, loop(f, l, before)};
    if (m != M_PLAIN) for (const Run& r : f.runs) {
        std::string t = run(f, r, m, before);
        if (m == M_DEPTH) { std::string h; for (const Item& x : r.it) if (x.di >= 0) h += f.vars[x.lhs].type + " " + std::string(f.vars[x.lhs].name) + "; "; if (!h.empty()) t = h + "{ " + t.substr(2 + h.size()); }   // declarations stay visible after the run
        rep[r.b] = {r.e, t};
    }
    if (m != M_KEEP) for (const Func* c : f.calls) if (c->split && c->u == this) protos(*c, before);
    return render(f, f.open, f.e, m, rep, "__ic_n - 1");
}

inline void Unit::read() {
    store.reserve(T.size() / 4 + 16);          // Func* stay valid
    file_scope(); taint();
    for (Func& f : store) { if (by.count(f.name)) twice.insert(f.name); by[f.name] = &f; }
}
inline void Unit::local_proof() {
    for (Func& f : store) {
        std::string w = f.sig;
        if (w.empty() && !f.parse_err.empty()) w = f.parse_err;
        if (w.empty() && twice.count(f.name)) w = "defined twice";
        if (w.empty() && weak.count(f.name)) w = "weak or aliased";
        if (w.empty()) w = f.effect;
        f.wrefuse = w; if (!w.empty()) f.refuse = w;
        if (w.empty()) {
            try { prove_members(f); } catch (const Bad& x) { f.wrefuse = x.why; }
            auto wr = f.wr; auto ro = f.ro;
            try { prove(f); } catch (const Bad& x) { f.refuse = x.why; }
            f.wr = wr; f.ro = ro;
        }
        f.pure = f.refuse.empty();
    }
}
// Proven until shown otherwise: a function that calls an unproven one is unproven, until nothing changes.
inline void Unit::settle(std::vector<Unit*>& us) {
    auto each = [&](auto fn) { bool m = false; for (Unit* u : us) for (Func& f : u->store) m |= fn(f); return m; };
    while (each([](Func& f) { if (f.pure) for (Func* c : f.calls) if (!c->pure) { f.pure = false; f.refuse = "calls " + c->name + ", which is not proven"; return true; } return false; })) {}
    while (each([](Func& f) { if (f.wrefuse.empty()) for (Func* c : f.calls) if (!c->wrefuse.empty()) { f.wrefuse = "calls " + c->name + ": " + c->wrefuse; return true; } return false; })) {}
    each([](Func& f) { f.heavy = f.pure && (f.loop || f.calls.count(&f)); return false; });
    while (each([](Func& f) { if (f.pure && !f.heavy) for (Func* c : f.calls) if (c->heavy) return f.heavy = true; return false; })) {}
}

inline int Unit::go(std::string& out, bool report) {
    std::vector<std::string>* rep = report ? &said_ : nullptr;
    int found = 0;
    for (Func& f : store) if (f.parse_err.empty()) { find_runs(f, f.body); f.split = f.pure && !f.runs.empty(); if (!f.split) find_loops(f, f.body); found += !f.runs.empty() || !f.loops.empty(); }
    if (rep) for (Func& f : store) {
        std::set<int> taken; std::set<std::string> said;
        for (const Run& r : f.runs) { std::string l = "in " + f.name + ": at the same time:"; for (const Item& x : r.it) for (const Cand& c : x.c) { l += " " + q(f.n[c.node].b, f.n[c.node].e); taken.insert(c.node); } rep->push_back(l); }
        for (const Loop& l : f.loops) rep->push_back("in " + f.name + ": iterations at the same time: " + q(l.call->b, l.call->e - 1));
        if (!f.parse_err.empty()) rep->push_back("in " + f.name + ": nothing looked at: " + f.parse_err);
        for (size_t k = 0; k < f.n.size(); k++) {
            const Node& x = f.n[k]; if (x.k != N_CALL || taken.count((int)k) || f.n[x.ch[0]].k != N_ID || f.n[x.ch[0]].sym >= 0) continue;
            Func* d = find(tx(f.n[x.ch[0]].op)); if (!d) continue;
            bool inloop = false; for (const Loop& l : f.loops) inloop |= l.call->expr == (int)k;
            if (inloop) continue;
            const Func& g = *d; std::string l = "in " + f.name + ": " + g.name + " not taken: ";
            if (!g.pure) l += g.name + ": " + g.refuse; else if (!g.heavy) l += "too small (no loop, no recursion)";
            else if (!takes(f, g, (int)x.ch.size() - 1)) l += "not declared with these arguments before " + f.name; else l += "no second independent call beside it";
            auto w = whynot.find({&f, (int)k}); if (w != whynot.end()) l += "; the loop around it: " + w->second;
            if (said.insert(l).second) rep->push_back(l);
        }
    }
    if (!found) return 0;
    out = "struct gpucc_ic_job { void (*f)(void *); long w[9]; }; struct gpucc_ic_site { long skip, w[7]; };\n"
          "extern int gpucc_ic_enter(struct gpucc_ic_site *); extern void gpucc_ic_leave(struct gpucc_ic_site *);\n"
          "extern void gpucc_ic_push(struct gpucc_ic_job *); extern void gpucc_ic_join(struct gpucc_ic_job *);\n";
    size_t at = 0;
    for (Func& f : store) {
        if (f.runs.empty() && f.loops.empty()) continue;
        out += S.substr(at, T[f.b].off - at); std::string before, t;
        if (!f.split) t = std::string(S.substr(T[f.b].off, T[f.open].off - T[f.b].off)) + body(f, M_KEEP, before);
        else {
            protos(f, before); std::string pl = body(f, M_PLAIN, before), dp = body(f, M_DEPTH, before), ps = f.par.empty() ? "void" : f.params, com = f.par.empty() ? "" : ", ";
            t = "static " + f.ret + " " + P(f) + "(" + ps + ") " + pl + "\nstatic " + f.ret + " " + D(f) + "(" + with_depth(f) + ") { if (__ic_n <= 0) return " + P(f) + "(" + f.args + "); " + dp + " }\n" +
                "static struct gpucc_ic_site __ic_s_" + f.name + ";\n" + std::string(S.substr(T[f.b].off, T[f.open].off - T[f.b].off)) + "{ int __ic_n; if (__ic_s_" + f.name + ".skip > 0) { __ic_s_" + f.name + ".skip--; return " + P(f) + "(" + f.args +
                "); } __ic_n = gpucc_ic_enter(&__ic_s_" + f.name + "); if (__ic_n <= 0) return " + P(f) + "(" + f.args + "); { " + f.ret + " __ic_v = " + D(f) + "(" + f.args + com + "__ic_n); gpucc_ic_leave(&__ic_s_" + f.name + "); return __ic_v; } }";
        }
        out += before + t; at = T[f.e - 1].off + T[f.e - 1].len;
    }
    out += S.substr(at); return found;
}

// All files of one compilation. linked: they are linked into one program by this same command, so a function that is
// not found in its own file is the one of that name in another. strict: accesses through different types do not overlap.
// An empty output text: that file stays as it is.
inline int rewrite_all(const std::vector<sv>& src, std::vector<std::string>& out, std::vector<std::vector<std::string>>* report, bool linked, bool strict) {
    std::vector<Unit> u; std::vector<Unit*> p; std::unordered_map<std::string, Func*> ext; int n = 0; u.reserve(src.size());
    for (sv s : src) { u.emplace_back(s); u.back().strict = strict; }
    for (Unit& x : u) { x.read(); p.push_back(&x); }
    if (linked && u.size() > 1) for (Unit& x : u) for (Func& f : x.store) if (!f.stat) { auto e = ext.emplace(f.name, &f); if (!e.second) e.first->second = nullptr; }
    if (!ext.empty()) for (Unit& x : u) x.ext = &ext;
    for (Unit& x : u) x.local_proof();
    Unit::settle(p); out.assign(src.size(), std::string()); if (report) report->assign(src.size(), {});
    for (size_t i = 0; i < u.size(); i++) { n += u[i].go(out[i], report != nullptr); if (report) (*report)[i] = u[i].said_; }
    return n;
}

}  // namespace gpucc_ic
