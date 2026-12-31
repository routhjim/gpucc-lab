// Small pointers chosen by the compiler: which structures of a whole program can have 4-byte pointer members,
// and which should. docs/ptr32.md has the full story.
//
// Plain host C++ with no GPU or gpucc dependency: the preprocessed text of every file goes in, edits come out
// (the internal attribute `gpucc_ptr32` behind the `*` of a member). The code generator does the rest.
//
// A structure is taken only when every use of its layout is in the text: the rules refuse, they do not guess.
//   - Any text this parser does not understand: nothing in the program is taken.
//   - Values of type void * and char * are followed as groups: every variable, member, parameter and result of
//     such a type is a node, and an assignment joins two nodes (no flow order, no contexts). What was a structure
//     pointer when it entered a group, what it leaves as, and whether the bytes behind it are looked at are
//     properties of the group.
//   - Memory that is written as one structure and read as another is outside of C (effective types); the
//     optimizer relies on the same rule, and -fno-strict-aliasing turns this selection off.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace gpucc_p32 {

struct Edit { uint32_t at, del; std::string ins; };
struct Result {
    bool taken = false;
    bool unit4 = false;                      // pointers into the middle of blocks: the form with 4-byte units
    std::vector<std::vector<Edit>> edits;    // per file, by position
    std::vector<std::string> report;
};

enum K : uint8_t { VOID, INT, FLT, PTR, ARR, FUN, REC };
struct Rec;
struct Node;
struct Info;
struct Ty {
    K k = INT; uint8_t size = 4; bool chr = false, vol = false, proto = false, var = false;
    const Ty* b = nullptr; int64_t n = 0; Rec* r = nullptr; std::vector<const Ty*> par;
    bool own = false;                        // PTR: a member's own copy of a type name: the member can be rewritten
    uint32_t star = 0; int tu = 0;           // PTR: text offset behind the `*` it was written with (0: none)
    mutable Info* cp = nullptr;              // PTR: its cell class, once asked for
};
using T = const Ty*;

struct Field {
    std::string name; T t = nullptr; bool bit = false;
    uint32_t sb = 0, se = 0;                 // the type name in front of it, when that is all there is
    std::pair<int, uint32_t> def{0, 0};      // where the `*` of that type name stands
    Node* node = nullptr; int iv = 0;        // what the program knows it by (from its name, once)
};
// One structure of the program, whatever file it is seen in; or (cell) one class of places in memory that hold pointers: the `*`s
// of the text that must all be stored in 4 bytes or all in 8, because pointers to such places are assigned to each other.
struct Info {
    Info* up = nullptr; bool cell = false, sized = false; T ty = nullptr; std::vector<std::pair<int, uint32_t>> at;   // cell: joined into another; an example; its `*`s
    std::string name, text;
    std::set<std::string> no;                // reasons against it
    const char* last = nullptr;              // the one given last
    bool visible = false;                    // refused because code outside sees it: goes on to what it points to
    bool heap = false, arith = false, embedded = false, taken = false;
};
struct Rec {
    Info* i = nullptr; bool uni = false, def = false; std::vector<Field> f; int tu = 0;
};
struct Node {                                // a group of void * / char * values (union-find)
    Node* up = nullptr;
    std::set<Info*> in, out;                 // structure pointers converted into it / made from it
    bool fresh = false, other = false, bytes = false, out_other = false, arith = false;
    bool diff = false;                       // the distance of two such pointers is taken: a number of bytes
    bool var_cell = false, unsized = false;  // (the same for a pointer to pointers); filled or copied by a size that names no such pointer
    bool var_other = false;                  // not only results of calls became a pointer to something that is no structure
};
inline Node* root(Node* n) { while (n->up) { if (n->up->up) n->up = n->up->up; n = n->up; } return n; }

struct Fail { std::string why; uint32_t at; };

struct Tok { uint32_t o, n; uint8_t k; int32_t id; };    // id: number of an identifier, the same in all files. k: 0 identifier, 1 number, 2 punctuator, 3 string, 4 character, 5 end

struct Sym { enum { VAR, TYPEDEF, ECONST, FN } k = VAR; T t = nullptr; bool aut = false; Node* node = nullptr; std::string key; int iv = 0; struct Fn* fn = nullptr; };   // iv: its number among the integers that are followed

// A set that is nearly always empty or has one or two members: no memory of its own up to four.
template <class V> struct Few {
    uint32_t n = 0; V a[4]; std::vector<V> more;
    void add(V x) { for (uint32_t i = 0; i < n && i < 4; i++) if (a[i] == x) return; if (n < 4) a[n++] = x; else if (std::find(more.begin(), more.end(), x) == more.end()) { more.push_back(x); n++; } }
    void add(const Few& o) { for (uint32_t i = 0; i < o.n && i < 4; i++) add(o.a[i]); for (V x : o.more) add(x); }
    template <class F> void each(F f) const { for (uint32_t i = 0; i < n && i < 4; i++) f(a[i]); for (V x : more) f(x); }
    void clear() { n = 0; more.clear(); }
    bool empty() const { return n == 0; }
};
struct Ex {
    T t = nullptr; Node* node = nullptr;     // node: for values of a raw pointer type
    Info* fr = nullptr; const std::string* fn = nullptr;   // the member this lvalue is
    Sym* sym = nullptr;                      // the function or variable named
    bool null = false, addr_auto = false, fresh = false, lv = false;
    Few<Info*> sz;                           // sizeof these is in it
    Few<Info*> ad; Few<Node*> an;            // addresses of these, as an integer
    Few<int> iv;                             // and the values of these integers
    int own = 0;                             // the integer this lvalue is
    bool lit = false;                        // a constant
};

struct Fn {                                  // one function of the program
    int kind = -1; bool def = false, addr = false; std::string name; T t = nullptr; std::vector<Node*> par; Node* ret = nullptr; std::vector<int> ipar; int iret = 0;
    struct Call { std::vector<T> a; std::vector<Node*> n; std::vector<char> null; std::vector<Ex> e; };
    std::vector<Call> calls; std::vector<T> decls;
};

class Program {
public:
    // Text of all files; names for the messages.
    Result run(const std::vector<std::string_view>& text, const std::vector<std::string>& names) {
        Result R; R.edits.resize(text.size());
        for (size_t i = 0; i < text.size(); i++) {      // words that end it wherever they stand in code: before anything is parsed
            static const char* const W[] = {"_Generic", "vector_size"};
            for (const char* w : W) if (text[i].find(w) != text[i].npos) { R.report.push_back("nothing taken: " + names[i] + " uses " + w); return R; }
        }
        for (size_t i = 0; i < text.size(); i++) {
            tu = (int)i; s = text[i];
            try { file(); }
            catch (const Fail& e) {
                uint32_t line = 1; for (uint32_t q = 0; q < e.at && q < s.size(); q++) line += s[q] == '\n';
                R.report.push_back("nothing taken: " + names[i] + ", line " + std::to_string(line) + " of the preprocessed text: " + e.why);
                return R;
            }
        }
        if (!stop.empty()) { R.report.push_back("nothing taken: " + stop); return R; }
        solve();
        choose(R);
        return R;
    }

private:
    std::string encl; int enclk = 0;         // the structure whose members are being read
    int tu = 0; std::string_view s; std::vector<Tok> tk; uint32_t p = 0;
    std::deque<Ty> tys; std::deque<Rec> recs; std::deque<Info> infos; std::deque<Node> nodes; std::deque<Sym> syms;
    std::map<std::string, Info*> by_name; std::map<std::string, Fn> fns;
    std::map<std::string, Node*> gnodes; std::set<std::string> gdef; std::map<std::string, std::vector<T>> gdecl;
    std::vector<Rec*> defs; std::string stop;
    // Scopes: what each name means now, and what it meant before each inner scope changed it.
    std::deque<std::string> own_names; std::vector<Sym*> now; std::vector<Sym*> glob;
    std::vector<std::pair<int32_t, Sym*>> undo; std::vector<size_t> marks;
    std::vector<std::unordered_map<std::string, Rec*>> tags;
    Fn* cur = nullptr; std::string curkey; int anon = 0;
    T t_void, t_int, t_flt, t_char, t_voidp, t_charp;
    Node *mem = nullptr, *ind = nullptr;     // raw values behind pointers to raw values; arguments of calls through pointers
    std::vector<std::vector<int>> flow{1};   // integers: where each value goes
    std::vector<std::set<Info*>> holds{1};   // and the sizes put into it directly
    std::vector<std::vector<Info*>> holds_ad{1}; std::vector<std::vector<Node*>> holds_an{1};   // addresses put into it
    std::set<int> to_ptr;                    // integers that become a pointer
    std::set<int> shown;                     // integers whose value matters beyond the size of memory
    std::map<std::string, int> giv;
    std::set<int> scal_arith;                // sizes of scalars whose pointers are stepped

    // ---- small things ----
    [[noreturn]] void fail(const std::string& w) { throw Fail{w, tk.empty() ? 0u : tk[std::min<size_t>(p, tk.size() - 1)].o}; }
    std::string_view txt(uint32_t i) const { return s.substr(tk[i].o, tk[i].n); }
    std::string_view cs() const { return txt(p); }
    bool is(const char* w) const { return tk[p].k != 5 && tk[p].k != 3 && tk[p].k != 4 && cs() == w; }
    bool isat(uint32_t q, const char* w) const { return q < tk.size() && tk[q].k != 5 && txt(q) == w; }
    bool eat(const char* w) { if (is(w)) { p++; return true; } return false; }
    void need(const char* w) { if (!eat(w)) fail(std::string("`") + w + "` expected before `" + std::string(cs().substr(0, 24)) + "`"); }
    T mk(Ty t) { tys.push_back(std::move(t)); return &tys.back(); }
    T ptr(T b) { Ty t; t.k = PTR; t.size = 8; t.b = b; return mk(t); }
    Node* nn() { nodes.emplace_back(); return &nodes.back(); }
    static bool raw(T t) { return t && t->k == PTR && (t->b->k == VOID || t->b->chr); }
    static T strip(T t) { while (t && t->k == ARR) t = t->b; return t; }
    static Info* inf(T t) { return t && t->k == REC ? t->r->i : nullptr; }
    static Info* pto(T t) { return t && t->k == PTR ? inf(strip(t->b)) : nullptr; }
    static Info* ri(Info* i) { while (i && i->up) i = i->up; return i; }
    // The class of the place that holds a pointer of type t.
    std::map<std::pair<int, uint32_t>, Info*> cell_at;
    Info* cell(T t) {
        if (t->cp) return ri(t->cp);
        Info** slot = t->star ? &cell_at[{t->tu, t->star}] : nullptr;
        if (slot && *slot) return ri(t->cp = *slot);
        infos.emplace_back(); Info* i = &infos.back(); i->cell = true; i->ty = t; t->cp = i;
        if (slot) { *slot = i; i->at.push_back({t->tu, t->star}); } else if (!t->own) i->no.insert("a pointer type that is not written out");
        return i;
    }
    void join_cells(Info* a, Info* b) {
        a = ri(a); b = ri(b); if (a == b) return;
        a->no.insert(b->no.begin(), b->no.end()); a->at.insert(a->at.end(), b->at.begin(), b->at.end()); a->heap |= b->heap; a->sized |= b->sized; b->up = a;
    }
    // x and y are the types of one place in memory / of one value: what they lead to is the same.
    void same_place(T x, T y, int d = 0) {
        x = strip(x); y = strip(y); if (!x || !y || x == y || d > 8) return;
        if (x->k == PTR && y->k == PTR) { if (cell(x) == cell(y) && d) return; join_cells(cell(x), cell(y)); same_value(x, y, d + 1); }
        else same_value(x, y, d + 1);
    }
    void same_value(T x, T y, int d = 0) {
        if (!x || !y || x == y || d > 8 || x->k != y->k) return;
        if (x->k == PTR) same_place(x->b, y->b, d + 1);
        else if (x->k == FUN) { same_value(x->b, y->b, d + 1); if (x->proto && y->proto) for (size_t i = 0; i < x->par.size() && i < y->par.size(); i++) same_value(x->par[i], y->par[i], d + 1); }
    }
    // Everything a value of this type leads to holds its pointers in 8 bytes.
    void pin(T t, const char* why, int d = 0) {
        if (!t || d > 8) return;
        if (t->k == ARR) { pin(t->b, why, d + 1); return; }
        if (t->k == PTR) { T b = strip(t->b); if (b->k == PTR) refuse(cell(b), why); pin(b, why, d + 1); }
        else if (t->k == FUN) { pin(t->b, why, d + 1); for (T q : t->par) pin(q, why, d + 1); }
    }
    static Info* deep(T t) { while (t && (t->k == PTR || t->k == ARR)) t = t->b; return inf(t); }
    // The reasons are for the report: a structure refused for eight already needs no ninth.
    static bool enough(const Info* i, bool vis) { return !i || (i->no.size() >= 8 && (!vis || i->visible)); }
    void refuse(Info* i, const char* why, bool vis = false) {
        i = ri(i); if (enough(i, vis) || (i->last == why && !vis)) return;
        i->last = why; i->no.insert(why); if (vis) i->visible = true;
    }
    void refuse(Info* i, const std::string& why, bool vis = false) { i = ri(i); if (!enough(i, vis)) { i->no.insert(why); if (vis) i->visible = true; } }
    void refuse_sig(T t, const std::string& why, bool vis, int d = 0) {
        if (!t || d > 6) return;
        if (t->k == REC) refuse(inf(t), why, vis);
        else if (t->k == PTR || t->k == ARR) { if (d == 0 || t->k == PTR) pin(t, "seen by code that is not here"); refuse_sig(t->b, why, vis, d + 1); }
        else if (t->k == FUN) { refuse_sig(t->b, why, vis, d + 1); for (T q : t->par) refuse_sig(q, why, vis, d + 1); }
    }
    Node* join(Node* a, Node* b) {
        if (!a) return b; if (!b) return a;
        a = root(a); b = root(b); if (a == b) return a;
        if (a->in.size() + a->out.size() < b->in.size() + b->out.size()) std::swap(a, b);
        a->in.insert(b->in.begin(), b->in.end()); a->out.insert(b->out.begin(), b->out.end());
        a->fresh |= b->fresh; a->other |= b->other; a->bytes |= b->bytes; a->out_other |= b->out_other; a->arith |= b->arith; a->var_other |= b->var_other; a->var_cell |= b->var_cell; a->unsized |= b->unsized; a->diff |= b->diff;
        b->up = a; return a;
    }
    // Are two types the same as far as layouts go? (structures by name across files)
    static bool same(T a, T b, int d = 0) {
        if (a == b) return true; if (!a || !b || d > 12) return !a == !b;
        if (a->k != b->k) return false;
        switch (a->k) {
            case REC: return a->r->i == b->r->i;
            case PTR: return same(a->b, b->b, d + 1);
            case ARR: return same(a->b, b->b, d + 1);
            case FUN: {
                if (!same(a->b, b->b, d + 1)) return false;
                if (!a->proto || !b->proto) return true;
                if (a->par.size() != b->par.size()) return false;
                for (size_t i = 0; i < a->par.size(); i++) if (!same(a->par[i], b->par[i], d + 1)) return false;
                return true;
            }
            case INT: return a->size == b->size; default: return a->size == b->size;
        }
    }
    static std::string str(T t, int d = 0) {
        if (!t || d > 8) return "?";
        switch (t->k) {
            case VOID: return "void"; case INT: return "i" + std::to_string(t->size); case FLT: return "f" + std::to_string(t->size);
            case PTR: return str(t->b, d + 1) + "*"; case ARR: return str(t->b, d + 1) + "[" + std::to_string(t->n) + "]";
            case FUN: { std::string r = str(t->b, d + 1) + "("; for (T q : t->par) r += str(q, d + 1) + ","; return r + ")"; }
            case REC: return "struct " + t->r->i->name;
        }
        return "?";
    }

    // ---- lexer ----
    void quoted(size_t b, size_t& i) {       // a string or character constant from b on, its quote at i
        const char c = s[i]; const size_t n = s.size(); i++;
        while (i < n && s[i] != c) { if (s[i] == '\\') i++; i++; }
        i = std::min(i + 1, n); tk.push_back({(uint32_t)b, (uint32_t)(i - b), (uint8_t)(c == '"' ? 3 : 4), -1});
    }
    void lex() {
        if (tu >= 0 && s.find("gpucc_ptr32") != s.npos) stop = "the program marks pointers itself";
        tk.clear(); p = 0; tk.reserve(s.size() / 4);
        static const std::vector<uint8_t> cc = [] {      // 1 = letter, _ or $; 2 = digit; 4 = white space
            std::vector<uint8_t> t(256, 0);
            for (int c = 0; c < 256; c++) t[(size_t)c] = isalpha(c) || c == '_' || c == '$' ? 1 : isdigit(c) ? 2 : c <= ' ' ? 4 : 0;
            return t;
        }();
        const unsigned char* q = (const unsigned char*)s.data(); const size_t n = s.size(); size_t i = 0;
        auto ch = [&](size_t k) -> unsigned char { return k < n ? q[k] : 0; };
        while (i < n) {
            const unsigned char c = q[i]; const uint8_t k = cc[c]; const size_t b = i;
            if (k == 4) { i++; continue; }
            if (k == 1) {
                uint32_t h = 2166136261u;
                while (i < n && (cc[q[i]] & 3)) { h = (h ^ q[i]) * 16777619u; i++; }
                if (i < n && (q[i] == '"' || q[i] == '\'') && (i - b == 1 || (i - b == 2 && c == 'u'))) { quoted(b, i); continue; }
                tk.push_back({(uint32_t)b, (uint32_t)(i - b), 0, id_of(s.substr(b, i - b), h)}); continue;
            }
            if (k == 2 || (c == '.' && (cc[ch(i + 1)] & 2))) {
                i++; while (i < n && ((cc[q[i]] & 3) || q[i] == '.' || ((q[i] == '+' || q[i] == '-') && strchr("eEpP", q[i - 1])))) i++;
                tk.push_back({(uint32_t)b, (uint32_t)(i - b), 1, -1}); continue;
            }
            if (c == '"' || c == '\'') { quoted(b, i); continue; }
            if (c == '#') { while (i < n && q[i] != '\n') i++; continue; }
            const unsigned char d = ch(i + 1); size_t l = 1;
            switch (c) {
                case '<': case '>': l = d == c ? (ch(i + 2) == '=' ? 3 : 2) : d == '=' ? 2 : 1; break;
                case '.': l = d == '.' && ch(i + 2) == '.' ? 3 : 1; break;
                case '-': l = d == '>' || d == '-' || d == '=' ? 2 : 1; break;
                case '+': case '&': case '|': l = d == c || d == '=' ? 2 : 1; break;
                case '=': case '!': case '*': case '/': case '%': case '^': l = d == '=' ? 2 : 1; break;
                default: break;
            }
            i += l; tk.push_back({(uint32_t)b, (uint32_t)l, 2, -1});
        }
        tk.push_back({(uint32_t)n, 0, 5, -1});
    }

    // ---- scopes ----
    std::vector<int32_t> slot; std::vector<std::string_view> id_name; std::vector<uint32_t> id_hash;     // names to numbers: open addressing
    int32_t id_of(std::string_view n, uint32_t h) {
        if (id_name.size() * 2 >= slot.size()) {
            slot.assign(slot.empty() ? 8192 : slot.size() * 2, -1);
            for (size_t v = 0; v < id_name.size(); v++) { size_t k = id_hash[v] & (slot.size() - 1); while (slot[k] >= 0) k = (k + 1) & (slot.size() - 1); slot[k] = (int32_t)v; }
        }
        size_t k = h & (slot.size() - 1);
        for (; slot[k] >= 0; k = (k + 1) & (slot.size() - 1)) if (id_hash[(size_t)slot[k]] == h && id_name[(size_t)slot[k]] == n) return slot[k];
        const int32_t v = (int32_t)id_name.size(); slot[k] = v; id_name.push_back(n); id_hash.push_back(h); now.push_back(nullptr); glob.push_back(nullptr); return v;
    }
    int32_t id_new(const std::string& n) {
        uint32_t h = 2166136261u; for (unsigned char c : n) h = (h ^ c) * 16777619u;
        const size_t had = id_name.size(); const int32_t v = id_of(n, h);
        if (id_name.size() != had) { own_names.push_back(n); id_name[(size_t)v] = own_names.back(); }
        return v;
    }
    Sym* find(const std::string& n) { return now[(size_t)id_new(n)]; }
    Sym* at(uint32_t q) const { return tk[q].k == 0 ? now[(size_t)tk[q].id] : nullptr; }      // what the name at token q means
    Sym* put(const std::string& n, Sym y) {
        syms.push_back(std::move(y)); const size_t i = (size_t)id_new(n);
        undo.push_back({(int32_t)i, now[i]}); now[i] = &syms.back(); if (marks.size() <= 1) glob[i] = now[i];
        return &syms.back();
    }
    void put_global(const std::string& n, Sym* y) {      // a function declared inside another: known from here on in the file
        const size_t i = (size_t)id_new(n); if (now[i] == glob[i]) now[i] = y; glob[i] = y; file_names.push_back((int32_t)i);
    }
    std::vector<int32_t> file_names;
    Sym* global_sym(const std::string& n) { return glob[(size_t)id_new(n)]; }
    size_t depth() const { return marks.size(); }
    void open() { marks.push_back(undo.size()); tags.emplace_back(); }
    void close() {
        for (size_t k = undo.size(); k-- > marks.back();) { const size_t i = (size_t)undo[k].first; now[i] = undo[k].second ? undo[k].second : marks.size() > 1 ? glob[i] : nullptr; }
        undo.resize(marks.back()); marks.pop_back(); tags.pop_back();
    }

    // ---- types ----
    void skip_parens() { need("("); int d = 1; while (d) { if (tk[p].k == 5) fail("unbalanced parentheses"); if (is("(")) d++; else if (is(")")) d--; p++; } }
    bool attrs(Rec* r = nullptr) {           // attributes; those that fix a layout are noted at r
        bool any = false;
        for (;;) {
            if (is("__attribute__") || is("__attribute")) {
                uint32_t b = ++p; skip_parens(); any = true;
                for (uint32_t q = b; q < p; q++) if (tk[q].k == 0) {
                    std::string_view w = txt(q);
                    if (w.find("packed") != w.npos || w.find("aligned") != w.npos || w.find("ms_struct") != w.npos || w.find("scalar_storage") != w.npos || w.find("gpucc_ptr32") != w.npos) { if (r) refuse(r->i, "a requested layout (attribute)"); layout_attr = true; }
                    if (w.find("vector_size") != w.npos) fail("vector types");
                }
            } else if (is("__extension__") || is("_Noreturn") || is("__inline") || is("__inline__") || is("inline")) { p++; any = true; }
            else if (is("_Alignas")) { p++; skip_parens(); if (r) refuse(r->i, "a requested layout (_Alignas)"); layout_attr = true; any = true; }
            else if ((is("__asm__") || is("asm") || is("__asm")) && isat(p + 1, "(")) { p++; skip_parens(); any = true; }
            else return any;
        }
    }
    bool layout_attr = false;

    std::vector<uint8_t> word;               // by identifier: 1 = no word of a type, 2 = one
    bool type_start(uint32_t q) {
        if (tk[q].k != 0) return false;
        static const std::set<std::string_view> W = {"void", "char", "short", "int", "long", "float", "double", "signed", "unsigned", "_Bool", "struct", "union", "enum", "const", "volatile",
            "restrict", "__restrict", "__restrict__", "static", "extern", "typedef", "register", "auto", "inline", "__inline", "__inline__", "_Noreturn", "__const", "__volatile__", "__signed__", "__signed",
            "__attribute__", "__extension__", "typeof", "__typeof__", "__typeof", "_Atomic", "_Thread_local", "__thread", "_Alignas", "_Complex", "__complex__", "_Float128", "__float128", "_Float64", "_Float32",
            "_Float64x", "_Float32x", "_Float16", "__int128", "__builtin_va_list", "__auto_type", "__int128_t", "__uint128_t"};
        Sym* y = at(q);
        if (y) return y->k == Sym::TYPEDEF;
        const size_t id = (size_t)tk[q].id;
        if (id >= word.size()) word.resize(id_name.size() + 1024, 0);
        if (!word[id]) word[id] = W.count(txt(q)) ? 2 : 1;
        return word[id] == 2 && !(txt(q) == "__extension__" && !type_start(q + 1));
    }
    struct Spec { T t = nullptr; bool td = false, st = false, ex = false, vol = false, inl = false, only_name = false; uint32_t b = 0, e = 0; Rec* fresh = nullptr; };

    Spec specs() {
        Spec S; S.b = tk[p].o; int lng = 0, shrt = 0, uns = 0; bool chr = false, any = false, fl = false, dbl = false, cplx = false; int words = 0; int names = 0;
        for (;;) {
            if (tk[p].k != 0) break;
            std::string_view w = cs(); bool counted = true;
            if (w == "typedef") S.td = true;
            else if (w == "static") S.st = true;
            else if (w == "extern") S.ex = true;
            else if (w == "register" || w == "auto") {}
            else if (w == "inline" || w == "__inline" || w == "__inline__") S.inl = true;
            else if (w == "const" || w == "__const" || w == "restrict" || w == "__restrict" || w == "__restrict__") {}
            else if (w == "volatile" || w == "__volatile__" || w == "_Atomic") { S.vol = true; if (w == "_Atomic" && isat(p + 1, "(")) fail("_Atomic(type)"); }
            else if (w == "_Thread_local" || w == "__thread") stop = "the program has thread-local variables";
            else if (w == "__attribute__" || w == "__extension__" || w == "_Noreturn" || w == "_Alignas") { attrs(); continue; }
            else if (w == "void") { S.t = t_void; any = true; }
            else if (w == "char") { chr = any = true; }
            else if (w == "_Bool") { Ty t; t.size = 1; S.t = mk(t); any = true; }
            else if (w == "short") { shrt = 1; any = true; }
            else if (w == "int") any = true;
            else if (w == "long") { lng++; any = true; }
            else if (w == "signed" || w == "__signed__" || w == "__signed") any = true;
            else if (w == "unsigned") { uns = 1; any = true; }
            else if (w == "float" || w == "_Float32" || w == "_Float16") { fl = any = true; }
            else if (w == "double" || w == "_Float64" || w == "_Float32x") { dbl = any = true; }
            else if (w == "_Float128" || w == "__float128" || w == "_Float64x" || w == "__int128" || w == "__int128_t" || w == "__uint128_t") { Ty t; t.k = FLT; t.size = 16; S.t = mk(t); any = true; }
            else if (w == "_Complex" || w == "__complex__") cplx = any = true;
            else if (w == "__builtin_va_list") { Ty t; t.k = INT; t.size = 8; Ty a; a.k = ARR; a.b = mk(t); a.n = 3; S.t = mk(a); any = true; }
            else if (w == "typeof" || w == "__typeof__" || w == "__typeof") {
                p++; need("("); if (type_start(p)) S.t = type_name(); else S.t = expr().t; need(")"); any = true; words++; continue;
            }
            else if (w == "struct" || w == "union") { S.t = record(S); any = true; words++; continue; }
            else if (w == "enum") { enumeration(); S.t = t_int; any = true; words++; continue; }
            else {
                Sym* y = any ? nullptr : at(p);
                if (!y || y->k != Sym::TYPEDEF) break;
                S.t = y->t; any = true; names++;
            }
            if (counted) words++;
            p++;
        }
        S.e = tk[p].o;
        if (!S.t) {
            Ty t;
            if (chr) { t.size = 1; t.chr = true; } else if (fl) { t.k = FLT; t.size = 4; } else if (dbl) { t.k = FLT; t.size = lng ? 16 : 8; }
            else if (shrt) t.size = 2; else if (lng) t.size = 8;
            (void)uns;
            if (cplx) { t.k = FLT; t.size = (uint8_t)(t.size * 2); }
            S.t = mk(t);
        }
        S.only_name = words == 1 && names == 1;
        if (S.vol) { Ty t = *S.t; t.vol = true; if (t.k == REC) refuse(t.r->i, "volatile or atomic"); S.t = mk(t); }
        return S;
    }

    Info* info(const std::string& n) { auto& x = by_name[n]; if (!x) { infos.emplace_back(); x = &infos.back(); x->name = n; } return x; }

    T record(Spec& S) {
        bool uni = is("union"); p++;
        recs.emplace_back(); Rec tmp; tmp.uni = uni; bool la = layout_attr; layout_attr = false; attrs(); bool lay = layout_attr; layout_attr = la;
        std::string tag; if (tk[p].k == 0) { tag = std::string(cs()); p++; }
        attrs();
        Rec* r = nullptr;
        if (!tag.empty()) {
            if (is("{") || is(";")) { auto it = tags.back().find(tag); if (it != tags.back().end()) r = it->second; }
            else for (size_t i = tags.size(); i-- > 0 && !r;) { auto it = tags[i].find(tag); if (it != tags[i].end()) r = it->second; }
        }
        if (!r) {
            r = &recs.back(); r->uni = uni; r->tu = tu;
            if (tag.empty()) { r->i = info(encl.empty() ? "(unnamed " + std::to_string(tu) + "." + std::to_string(anon++) + ")" : "(" + encl + "." + std::to_string(enclk++) + ")"); S.fresh = r; }
            else {
                bool local = tags.size() > 1;
                r->i = info(local ? tag + " (in " + curkey + "." + std::to_string(anon++) + ")" : tag); tags.back()[tag] = r;
            }
        }
        if (lay) refuse(r->i, "a requested layout (attribute)");
        if (is("{")) {
            if (r->def) fail("a structure defined twice");
            body(r); la = layout_attr; layout_attr = false; attrs(r); layout_attr = la;
        }
        Ty t; t.k = REC; t.r = r; t.size = 0; return mk(t);
    }
    void body(Rec* r) {
        need("{"); r->def = true; defs.push_back(r);
        std::string e0 = r->i->name; int k0 = 0; std::swap(encl, e0); std::swap(enclk, k0);   // names of what is defined inside
        while (!eat("}")) {
            if (eat(";")) continue;
            if (is("_Static_assert")) { p++; skip_parens(); need(";"); continue; }
            layout_attr = false; Spec S = specs();
            if (is(";")) {                   // an unnamed member, or a tag declared here
                if (S.t->k == REC && S.fresh == S.t->r) { Field f; f.t = S.t; r->f.push_back(f); inner(S.t->r); }
                p++; continue;
            }
            for (int nd = 0;; nd++) {
                Field f; Decl D = declarator(S.t);
                f.name = D.name; f.t = D.t;
                if (eat(":")) { cond(); f.bit = true; }
                attrs(r);
                if (S.vol && D.t->k != PTR) refuse(r->i, "a volatile or atomic member");
                if (D.vol) refuse(r->i, "a volatile or atomic member");
                if (!D.star && S.only_name && nd == 0 && is(";") && S.t->k == PTR && D.t->k == PTR) { f.sb = S.b; f.se = S.e; Ty q = *D.t; f.def = {q.tu, q.star}; q.star = 0; q.cp = nullptr; q.own = true; f.t = mk(q); }
                if (S.fresh && strip(D.t)->k == REC) inner(S.fresh);
                if (Info* e = inf(strip(D.t))) { e->embedded = true; if (r->uni) refuse(e, "in a union"); }
                r->f.push_back(f);
                if (!eat(",")) break;
                attrs();
            }
            if (layout_attr) refuse(r->i, "a requested layout (attribute)");
            need(";");
        }
        std::swap(encl, e0); std::swap(enclk, k0);
        std::string x = r->uni ? "union{" : "struct{"; for (auto& f : r->f) x += str(f.t) + " " + f.name + (f.bit ? ":" : "") + ";";
        if (r->i->text.empty()) r->i->text = x; else if (r->i->text != x) refuse(r->i, "different definitions in different files");
    }
    void inner(Rec* r) { refuse(r->i, "defined inside another structure"); }
    void enumeration() {
        p++; attrs(); if (tk[p].k == 0) p++;
        if (eat("{")) {
            while (!eat("}")) { if (tk[p].k != 0) fail("enumerator"); Sym y; y.k = Sym::ECONST; y.t = t_int; put(std::string(cs()), y); p++; attrs(); if (eat("=")) cond(); eat(","); }
            attrs();
        }
    }

    struct Decl { std::string name; T t = nullptr; uint32_t star = 0; bool vol = false; std::vector<std::string> pn; bool kr = false; };
    Decl declarator(T base, bool abstract = false) {
        Decl D; attrs(); uint32_t star = 0; bool vol = false;
        while (is("*")) {
            star = tk[p].o + 1; p++; { Ty q; q.k = PTR; q.size = 8; q.b = base; q.star = star; q.tu = tu; base = mk(q); } vol = false;
            for (;;) {
                if (is("const") || is("restrict") || is("__restrict") || is("__restrict__") || is("__const")) p++;
                else if (is("volatile") || is("__volatile__") || is("_Atomic")) { vol = true; p++; }
                else if (!attrs()) break;
            }
            if (vol) refuse(cell(base), "volatile or atomic");
        }
        if (is("(") && !(type_start(p + 1) || isat(p + 1, ")")) ) {      // ( declarator )
            uint32_t in = ++p; int d = 1; while (d) { if (tk[p].k == 5) fail("declarator"); if (is("(")) d++; else if (is(")")) d--; p++; }
            Decl O; T t = suffix(base, O); uint32_t after = p;
            p = in; Decl I = declarator(t, abstract); need(")"); p = after;
            if (!I.star) { I.star = star; I.vol = vol; }
            if (I.pn.empty()) { I.pn = O.pn; I.kr = O.kr; }
            return I;
        }
        (void)abstract;
        if (tk[p].k == 0) { D.name = std::string(cs()); p++; }      // (behind a complete type, a typedef's name is a new name)
        D.t = suffix(base, D); D.star = star; D.vol = vol; attrs();
        return D;
    }
    int64_t cval = -1;
    T suffix(T base, Decl& D) {
        attrs();
        if (eat("[")) {
            while (is("static") || is("const") || is("restrict") || is("__restrict") || is("volatile")) p++;
            int64_t n = 0; if (!is("]")) { n = cexpr(); }
            need("]"); T e = suffix(base, D); Ty a; a.k = ARR; a.b = e; a.n = n; return mk(a);
        }
        if (is("(")) {
            p++; Ty f; f.k = FUN; f.size = 8;
            std::vector<std::string> pn; bool kr = false;
            if (eat(")")) {}
            else if (tk[p].k == 0 && !type_start(p)) { kr = true; do { pn.push_back(std::string(cs())); p++; } while (eat(",")); need(")"); }
            else {
                f.proto = true; open();
                do {
                    if (eat("...")) { f.var = true; break; }
                    Spec S = specs(); Decl P = declarator(S.t, true); T t = P.t;
                    if (t->k == VOID && P.name.empty() && f.par.empty() && is(")")) break;
                    if (t->k == ARR) t = ptr(t->b); else if (t->k == FUN) t = ptr(t);
                    f.par.push_back(t); pn.push_back(P.name);
                } while (eat(","));
                close(); need(")");
            }
            if (D.pn.empty()) { D.pn = pn; D.kr = kr; }
            T r = suffix(base, D); f.b = r; return mk(f);
        }
        return base;
    }
    T type_name() { Spec S = specs(); return declarator(S.t, true).t; }
    // An array length: its value when it is a plain number or a product / sum of such, else 1 (only the profit estimate reads it).
    int64_t cexpr() {
        uint32_t b = p; cond();
        if (p == b + 1 && tk[b].k == 1) return strtoll(std::string(txt(b)).c_str(), nullptr, 0);
        return 1;
    }

    // ---- sizes ----
    // A structure that shrinks changes its sizeof. That is harmless as long as the number only says how much memory to get, copy,
    // clear or step over. Integers are followed (directed, no flow order); printing one, comparing it with a constant, using it as
    // a subscript, making it floating point or passing it out of the program shows the size.
    int newint() { flow.emplace_back(); holds.emplace_back(); holds_ad.emplace_back(); holds_an.emplace_back(); return (int)flow.size() - 1; }
    int any_int = 0;
    int anyint() { if (!any_int) any_int = newint(); return any_int; }      // through a pointer: one integer for all of memory
    int memint(const std::string& k) { int& x = giv[k]; if (!x) x = newint(); return x; }
    void into(int v, const Ex& e) {
        e.sz.each([&](Info* i) { holds[(size_t)v].insert(i); });
        e.ad.each([&](Info* i) { holds_ad[(size_t)v].push_back(i); });
        e.an.each([&](Node* n) { holds_an[(size_t)v].push_back(n); });
        e.iv.each([&](int q) { if (q != v && (flow[(size_t)q].empty() || flow[(size_t)q].back() != v)) flow[(size_t)q].push_back(v); });
    }
    void pointed(const Ex& e) {              // an integer becomes a pointer: what it was the address of is read through that
        e.ad.each([&](Info* i) { refuse(i, "its address is computed with as an integer"); });
        e.an.each([&](Node* n) { root(n)->bytes = true; });
        e.iv.each([&](int q) { to_ptr.insert(q); });
    }
    void show(const Ex& e, const char* why) { e.sz.each([&](Info* i) { refuse(i, why); }); e.iv.each([&](int q) { shown.insert(q); }); }
    static void mix(Ex& o, const Ex& a) { o.ad.add(a.ad); o.an.add(a.an); o.sz.add(a.sz); o.iv.add(a.iv); }

    // ---- values ----
    void keep(T t, const char* why) { t = strip(t); if (t && t->k == PTR) refuse(cell(t), why); }
    static bool has_ptr(T t) { t = strip(t); return t && t->k == PTR; }
    Ex val(Ex e) {                           // an lvalue used as a value: arrays and functions decay
        if (!e.t) fail("a value without a type");
        if (e.own) { e.iv.clear(); e.iv.add(e.own); e.own = 0; }
        if (e.t->k == ARR) {
            T b = e.t->b; Node* n = e.node; e.t = ptr(b); e.lv = false; e.addr_auto = e.sym && e.sym->aut;
            if (raw(e.t)) { e.node = nn(); e.node->other = true; } else e.node = nullptr;
            if (raw(b) && n) join(n, mem);
            e.fr = nullptr; e.fn = nullptr;
        } else if (e.t->k == FUN) {
            if (e.sym && e.sym->k == Sym::FN) taken_addr(e.sym);
            e.t = ptr(e.t); e.lv = false; e.sym = nullptr;
        }
        return e;
    }
    void taken_addr(Sym* y) { fns[y->key].addr = true; }
    Node* node(Ex& e) { if (!e.node) { e.node = nn(); e.node->other = true; } return root(e.node); }

    Ex conv(Ex e, T to, bool cast = false) {   // e becomes a value of type `to`
        if (e.t && e.t->k == REC && to->k == REC) { if (!same(e.t, to)) { refuse(inf(e.t), "copied as another type"); refuse(inf(to), "copied as another type"); } Ex r; r.t = to; return r; }
        e = val(e); Ex r; r.t = to; r.null = e.null; r.addr_auto = e.addr_auto; r.fresh = e.fresh; r.sz = e.sz; r.iv = e.iv; r.lit = e.lit; r.sym = nullptr;
        if (to->k == FLT) show(e, "its size becomes a floating-point number");
        if (to->k != PTR) {
            (void)cast; r.ad = e.ad; r.an = e.an;
            if (e.t->k == PTR && to->k == INT && to->size == 8) {   // (in 4 bytes an address of the program does not survive)
                if (raw(e.t)) r.an.add(node(e)); else if (Info* i = pto(e.t)) r.ad.add(i); else if (T b = strip(e.t->b); b->k == PTR) r.ad.add(cell(b));
            }
            return r;
        }
        if (e.t->k != PTR && !e.null) { show(e, "its size becomes a pointer"); pointed(e); }
        r.sz.clear(); r.iv.clear();
        const bool rt = raw(to);
        if (e.t->k != PTR) {
            if (e.null) { if (rt) r.node = nn(); return r; }
            if (rt) { r.node = nn(); r.node->other = true; return r; }
            pin(to, "a pointer made from an integer"); if (Info* i = deep(to)) refuse(i, "a pointer made from an integer");
            return r;
        }
        const bool rf = raw(e.t);
        if (e.null) { if (rt) r.node = nn(); return r; }
        T A = strip(e.t->b), B = strip(to->b);
        if (rf && rt) { r.node = node(e); return r; }
        if (rf) {
            Node* n = node(e);
            if (B->k == REC) { n->out.insert(inf(B)); if (e.fresh) inf(B)->heap = true; }
            else if (B->k == PTR) { Info* c = cell(B); n->out.insert(c); if (e.fresh) { c->heap = true; for_size(e, c); } else n->var_cell = true; }
            else { n->out_other = true; if (!e.fresh) n->var_other = true; }
            return r;
        }
        if (rt) {
            r.node = nn();
            if (A->k == REC) r.node->in.insert(inf(A));
            else if (A->k == PTR) r.node->in.insert(cell(A));
            else r.node->other = true;
            return r;
        }
        if (same(e.t, to)) { same_value(e.t, to); return r; }
        pin(e.t, "cast to another pointer type"); pin(to, "cast from another pointer type");
        if (A->k == REC && B->k == REC) { if (inf(A) != inf(B)) { if (!enough(inf(A), false)) refuse(inf(A), "cast to or from struct " + inf(B)->name); if (!enough(inf(B), false)) refuse(inf(B), "cast to or from struct " + inf(A)->name); } return r; }
        if (A->k == FUN && B->k == FUN) { refuse_sig(A, "a function pointer cast to another type", false); refuse_sig(B, "a function pointer cast to another type", false); return r; }
        if (Info* i = deep(e.t)) refuse(i, "cast to another pointer type");
        if (Info* i = deep(to)) refuse(i, "cast from another pointer type");
        return r;
    }
    void for_size(const Ex&, Info*) {}

    void store(Ex& l, Ex e) {                // l = e
        T to = l.t;
        if (to->k == ARR) return;
        Ex v = conv(e, to);
        if (to->k == INT) { if (l.own) into(l.own, v); else if (l.t->size >= 1) into(anyint(), v); }   // through a pointer: one integer for all of memory
        if (raw(to)) { Node* n = l.node ? l.node : (l.node = mem); join(n, v.node); }
        if (v.addr_auto && has_ptr(to) && !(l.sym && l.sym->aut && !l.fr)) keep(l.t, "address of a local");
    }
    void deref_raw(Ex& e) { if (raw(e.t)) node(e)->bytes = true; }

    Ex index(Ex a, Ex i) {
        { Ex q = val(i); if (q.t->k != PTR && (!q.sz.empty() || !q.iv.empty())) show(q, "its size is a subscript"); }
        if (a.t->k == ARR) {                 // a member array indexed: still the member
            Ex r = a; r.t = a.t->b; r.lv = true; if (r.t->k == INT && !r.t->chr) r.own = anyint(); if (!raw(r.t) && r.t->k != ARR) r.node = nullptr; else if (raw(r.t) && !r.node) r.node = mem; r.addr_auto = false; return r;
        }
        a = val(a); i = val(i); if (a.t->k != PTR && i.t->k == PTR) std::swap(a, i);
        if (a.t->k != PTR) fail("subscript of something that is no pointer");
        step(a); return star(a);
    }
    void step(Ex& a) {                       // pointer arithmetic
        if (a.t->k != PTR) return;
        if (raw(a.t)) node(a)->arith = true;
        else if (Info* i = pto(a.t)) i->arith = true; else scal_arith.insert(a.t->b->size);
    }
    Ex star(Ex a) {
        a = val(a); if (a.t->k != PTR) fail("`*` of something that is no pointer");
        if (raw(a.t)) deref_raw(a);
        Ex r; r.t = a.t->b; r.lv = true; if (raw(strip(r.t))) r.node = mem; if (r.t->k == INT && !r.t->chr) r.own = anyint(); return r;
    }
    Ex member(Ex a, bool arrow) {
        T t = a.t; bool aut = !arrow && a.sym && a.sym->aut;
        if (arrow) { a = val(a); t = a.t; if (t->k != PTR) fail("`->` of something that is no pointer"); t = t->b; if (a.null) refuse(inf(t), "offsets computed by hand"); }
        if (t->k != REC) fail("a member of something that is no structure");
        if (tk[p].k != 0) fail("member name"); std::string n(cs()); p++;
        Ex r; if (!member_in(t->r, n, r)) fail("no member " + n + " in struct " + t->r->i->name);
        r.lv = true; if (aut) r.sym = a.sym; return r;
    }
    bool member_in(Rec* r, const std::string& n, Ex& e) {
        for (Field& f : r->f) {
            if (f.name.empty() && f.t->k == REC) { if (member_in(f.t->r, n, e)) return true; continue; }
            if (f.name != n) continue;
            e.t = f.t; e.fr = r->i; e.fn = &f.name;
            if (f.t->k == INT) { if (!f.iv) f.iv = memint("M:" + r->i->name + "." + n); e.own = f.iv; }
            if (raw(strip(f.t))) { if (!f.node) { auto& g = gnodes["M:" + r->i->name + "." + n]; if (!g) g = nn(); f.node = g; } e.node = f.node; }
            return true;
        }
        return false;
    }

    // ---- calls ----
    static int ext_kind(const std::string& f) {   // functions of the C library that do not care what they are given: 1 allocate, 2 release or fill, 3 copy, 4 print, 5 sort, 6 start a thread
        static const std::map<std::string, int> M = {{"malloc", 1}, {"calloc", 1}, {"realloc", 1}, {"valloc", 1}, {"memalign", 1}, {"aligned_alloc", 1}, {"free", 2}, {"memset", 2}, {"cfree", 2},
            {"memcpy", 3}, {"memmove", 3}, {"printf", 4}, {"fprintf", 4}, {"sprintf", 4}, {"snprintf", 4}, {"qsort", 5}, {"pthread_create", 6}, {"thrd_create", 6}};
        auto it = M.find(f); return it == M.end() ? 0 : it->second;
    }
    Ex call(Ex f, const std::string& name) {
        std::vector<Ex> a; if (!is(")")) do a.push_back(assign()); while (eat(","));
        need(")");
        Ex r; T ft = nullptr; Fn* F = nullptr;
        if (f.sym && f.sym->k == Sym::FN) { if (!f.sym->fn) f.sym->fn = &fns[f.sym->key]; F = f.sym->fn; ft = f.sym->t; }
        else if (!f.t) {                     // not declared: int f()
            Ty t; t.k = FUN; t.size = 8; t.b = t_int; ft = mk(t); Sym y; y.k = Sym::FN; y.t = ft; y.key = name; syms.push_back(y); put_global(name, &syms.back()); F = &fns[name]; F->name = name;
        } else { f = val(f); ft = f.t; while (ft && ft->k == PTR) ft = ft->b; if (!ft || ft->k != FUN) fail("a call of something that is no function"); }
        if (F && F->kind < 0) F->kind = ext_kind(F->name);
        const int ek = F ? F->kind : 0;
        Fn::Call C;
        for (size_t i = 0; i < a.size(); i++) {
            Ex v = a[i]; T own = v.t;
            { Ex q = v.t && v.t->k == REC ? v : val(v); if (q.t->k == INT && (ek == 4 || (ek == 0 && F == nullptr))) show(q, ek == 4 ? "its size is printed" : "its size is passed through a function pointer"); }
            if (ek == 3 && i < 2) {          // memcpy: both sides must be the same structure
                Ex o = a[1 - i]; Info *x = pto(val(v).t), *y = pto(val(o).t);
                if (x && x != y) refuse(x, "copied to or from memory of another type");
                Ex q = val(v), w = val(o);
                if (raw(q.t) && raw(w.t)) join(node(q), node(w));
                else if (raw(q.t) && !w.null) node(q)->bytes = true;      // to or from a typed object
            }
            if (ft->proto && i < ft->par.size()) v = conv(v, ft->par[i]);
            else { v = val(v); if (i >= ft->par.size() && ft->proto && ek != 4) { pin(v.t, "passed in a variable argument list"); if (Info* q = deep(v.t)) refuse(q, "passed in a variable argument list"); } }
            (void)own;
            if (ek == 5 && i == 0) {         // qsort: the elements arrive at functions called through a pointer
                Ex q = conv(a[i], t_voidp); join(node(q), ind);
            }
            if (ek == 6 && i + 1 == a.size()) { Ex q = conv(a[i], t_voidp); if (!q.null) join(node(q), ind); }   // the start function gets it (its address is taken: its parameter is in ind)
            if (F && F->name == "memset" && i == 0 && a.size() > 1 && !a[1].null) {   // null is the only pointer whose bytes are the same in both forms
                Ex q = val(a[0]); if (raw(q.t)) node(q)->bytes = true; else { pin(q.t, "filled with bytes that are not zero"); refuse(deep(q.t), "filled with bytes that are not zero"); }
            }
            if (F && (ek == 2 || ek == 3 || ek == 5) && F->name != "free" && F->name != "cfree" && i < (ek == 3 ? 2u : 1u) && a.size() > 2) {
                bool named = false; val(a[2]).sz.each([&](Info* q) { if (ri(q)->cell) named = true; }); if (ek == 5 && !named && a.size() > 2) named = false;
                Ex q = val(a[i]);
                if (!named) { if (raw(q.t)) node(q)->unsized = true; else if (q.t->k == PTR) if (T b = strip(q.t->b); b->k == PTR) refuse(cell(b), "filled, copied or sorted by a size that does not name the pointer"); }
            }
            C.a.push_back(v.t); C.null.push_back(v.null);
            Node* n = nullptr;
            if (raw(v.t) && !v.null) {
                n = node(v);
                if (!F) join(n, ind);
            }
            C.n.push_back(n); C.e.push_back(v);
        }
        r.t = ft->b;
        if (r.t->k == INT && F && !ek) { if (!F->iret) F->iret = newint(); r.iv.add(F->iret); }
        if (raw(r.t)) {
            if (ek == 1) { r.node = nn(); r.node->fresh = true; r.fresh = true; if (F->name == "realloc" && !a.empty() && C.n[0]) join(r.node, C.n[0]); }
            else if (F) { if (!F->ret) F->ret = nn(); r.node = F->ret; r.fresh = true; }     // whether it is new memory is known when the function is
            else r.node = ind;
        }
        if (F) {
            const std::string& w = F->name;
            if (w == "sbrk" || w == "brk" || w == "dlopen") stop = "the program calls " + w + "()";
            F->calls.push_back(std::move(C));
        }
        return r;
    }

    // ---- expressions ----
    Ex primary() {
        Ex e; const Tok& k = tk[p];
        if (k.k == 1) { std::string_view w = cs(); p++; e.t = (w.find('.') != w.npos || ((w.find('e') != w.npos || w.find('E') != w.npos) && w.substr(0, 2) != "0x" && w.substr(0, 2) != "0X")) ? t_flt : t_int; e.null = w == "0" || w == "0L" || w == "0UL"; e.lit = true; return e; }
        if (k.k == 4) { p++; e.t = t_int; e.lit = true; return e; }
        if (k.k == 3) { while (tk[p].k == 3) p++; Ty a; a.k = ARR; a.b = t_char; a.n = 1; e.t = mk(a); e.node = nn(); e.node->other = true; return e; }
        if (is("(")) {
            p++;
            if (is("{")) { open(); p++; Ex last; last.t = t_void; while (!eat("}")) last = stmt(true); close(); need(")"); return last; }
            e = expr(); need(")"); return e;
        }
        if (k.k != 0) fail("an expression expected before `" + std::string(cs().substr(0, 24)) + "`");
        if (Sym* y = at(p); y && y->k != Sym::TYPEDEF) {
            p++; e.t = y->t; e.sym = y; e.lv = y->k == Sym::VAR; e.node = y->node;
            if (y->k == Sym::ECONST) { e.sym = nullptr; e.lit = true; }
            if (y->k == Sym::VAR && y->t->k == INT) { if (!y->iv) y->iv = y->key.empty() ? newint() : memint(y->key); e.own = y->iv; }
            return e;
        }
        std::string n(cs());
        if (n == "__extension__") { p++; return unary(); }
        if (n == "__func__" || n == "__FUNCTION__" || n == "__PRETTY_FUNCTION__") { p++; e.t = t_charp; e.node = nn(); e.node->other = true; return e; }
        if (n == "_Generic") fail("_Generic");
        if (n.compare(0, 10, "__builtin_") == 0) return builtin(n);
        if (n.compare(0, 7, "__sync_") == 0 || n.compare(0, 9, "__atomic_") == 0) fail("atomic built-in functions");
        if (at(p)) fail("a type name in an expression");
        p++; if (!is("(")) fail("`" + n + "` is not declared");
        p++; return call(e, n);
    }
    Ex builtin(const std::string& n) {
        p++; need("("); Ex r; r.t = t_int;
        if (n == "__builtin_offsetof") { T t = type_name(); refuse_sig(t, "offsetof", false); need(","); int d = 1; while (d) { if (is("(")) d++; else if (is(")")) d--; if (tk[p].k == 5) fail("offsetof"); p++; } return r; }
        if (n == "__builtin_va_arg") { assign(); need(","); T t = type_name(); need(")"); pin(t, "read from a variable argument list"); if (Info* i = deep(t)) refuse(i, "read from a variable argument list"); r.t = t; if (raw(t)) { r.node = nn(); r.node->other = true; } return r; }
        if (n == "__builtin_types_compatible_p") { type_name(); need(","); type_name(); need(")"); return r; }
        if (n == "__builtin_choose_expr") fail(n);
        if (n == "__builtin_expect") { Ex e = assign(); need(","); assign(); need(")"); return val(e); }
        std::string base = n.substr(10);
        if (base.compare(0, 2, "__") == 0 && base.size() > 6 && base.compare(base.size() - 4, 4, "_chk") == 0) base = base.substr(2, base.size() - 6);
        if (ext_kind(base)) {                // memcpy and friends under their other name
            Sym* y = find("\1" + base);
            if (!y) { Ty t; t.k = FUN; t.size = 8; t.b = ext_kind(base) == 4 ? t_int : t_voidp; Sym z; z.k = Sym::FN; z.t = mk(t); z.key = "\1" + base; fns[z.key].name = base; syms.push_back(z); y = &syms.back(); put_global("\1" + base, y); }
            Ex f; f.t = y->t; f.sym = y; return call(f, base);
        }
        if (!is(")")) do { Ex e = val(assign()); pin(e.t, "passed to a built-in function"); if (Info* i = deep(e.t)) refuse(i, "passed to " + n, true); if (raw(e.t)) { Node* q = node(e); q->bytes = true; } } while (eat(","));
        need(")");
        if (base == "alloca" || base == "frame_address" || base == "return_address" || base.compare(0, 3, "str") == 0 || base.compare(0, 3, "mem") == 0) { if (base != "strlen" && base != "strcmp" && base != "strncmp" && base != "memcmp") { r.t = t_charp; r.node = nn(); r.node->other = true; } }
        else if (base.compare(0, 3, "inf") == 0 || base.compare(0, 4, "huge") == 0 || base.compare(0, 3, "nan") == 0 || base.compare(0, 4, "fabs") == 0) r.t = t_flt;
        return r;
    }
    Ex postfix() {
        Ex e;
        if (is("(") && type_start(p + 1)) {  // compound literal (casts are handled in unary)
            p++; T t = type_name(); need(")"); e.t = t; e.lv = true; Sym y; y.t = t; y.aut = true; syms.push_back(y); e.sym = &syms.back(); init(t, depth() <= 1, nullptr);
        } else e = primary();
        for (;;) {
            if (eat("[")) { Ex i = expr(); need("]"); e = index(e, i); }
            else if (eat("(")) e = call(e, "");
            else if (eat(".")) e = member(e, false);
            else if (eat("->")) e = member(e, true);
            else if (is("++") || is("--")) { p++; Ex v = val(e); step(v); v.lv = false; e = v; e.fr = nullptr; }
            else return e;
        }
    }
    bool cast_ahead() { return is("(") && type_start(p + 1); }
    Ex unary() {
        if (is("++") || is("--")) { p++; Ex e = unary(); Ex v = val(e); step(v); v.lv = false; v.fr = nullptr; return v; }
        if (eat("&")) {
            Ex e = unary_or_cast(); Ex r;
            if (e.t && e.t->k == FUN) return val(e);
            if (has_ptr(e.t)) { if (e.t->k == PTR && e.sym && e.sym->aut && !e.fr) keep(e.t, "address of a local pointer"); if (raw(strip(e.t)) && e.node) join(e.node, mem); }
            r.t = ptr(e.t); r.addr_auto = e.sym && e.sym->aut;
            if (e.own) { flow[(size_t)e.own].push_back(anyint()); flow[(size_t)anyint()].push_back(e.own); }
            if (raw(r.t)) { r.node = nn(); r.node->other = true; if (e.t->chr && !e.sym && !e.fr) {} }
            if (e.fr && e.t->k != REC && strip(e.t)->k != REC) {}   // the address of a plain member: a pointer to that member's type
            return r;
        }
        if (eat("*")) { Ex e = unary_or_cast(); if (e.t && e.t->k == FUN) return e; Ex v = val(e); if (v.t->k == PTR && v.t->b->k == FUN) { Ex r = v; r.t = v.t; return r; } return star(v); }
        if (is("-") || is("+") || is("~") || is("!")) { bool minus = is("-"); p++; Ex e = val(unary_or_cast()); Ex r; r.t = e.t->k == FLT ? t_flt : t_int; r.sz = e.sz; r.iv = e.iv; r.ad = e.ad; r.an = e.an; r.lit = e.lit; (void)minus; return r; }
        if (is("sizeof") || is("_Alignof") || is("__alignof__") || is("__alignof")) {
            bool so = is("sizeof"), named = false; p++; T t;
            if (is("(") && type_start(p + 1)) { p++; t = type_name(); named = true; need(")"); if (is("{")) fail("sizeof of a compound literal"); }
            else { quiet++; t = unary().t; quiet--; }
            Ex r; Ty u; u.size = 8; r.t = mk(u); if (Info* i = inf(strip(t))) { if (so) r.sz.add(i); else refuse(i, "its alignment is asked for"); }
            else if (T b = strip(t); b && b->k == PTR) { if (b->star || b->own) { Info* c = cell(b); c->sized = true; r.sz.add(c); if (named && cur) ptr_sizes.push_back(b); } else if (cur) ptr_sizes.push_back(b); if (!so) keep(b, "its alignment is asked for"); }
            return r;
        }
        if (is("&&") && tk[p + 1].k == 0) fail("addresses of labels");
        return postfix();
    }
    int quiet = 0;
    std::vector<T> ptr_sizes;                // pointer types named in a sizeof
    Ex unary_or_cast() {
        if (cast_ahead()) {
            uint32_t b = p; p++; T t = type_name(); need(")");
            if (is("{")) { p = b; return postfix(); }
            Ex e = unary_or_cast();
            if (t->k == VOID) { Ex r; r.t = t; return r; }
            return conv(e, t, true);
        }
        return unary();
    }
    static int prec(std::string_view w) {
        const char a = w[0], b = w.size() > 1 ? w[1] : 0;
        if (w.size() > 2) return 0;
        switch (a) {
            case '*': case '/': case '%': return b ? 0 : 10;
            case '+': case '-': return b ? 0 : 9;
            case '<': case '>': return b == a ? 8 : 7;
            case '=': case '!': return b == '=' ? 6 : 0;
            case '&': return b == '&' ? 2 : b ? 0 : 5;
            case '^': return b ? 0 : 4;
            case '|': return b == '|' ? 1 : b ? 0 : 3;
            default: return 0;
        }
    }
    Ex binary(int min) {
        Ex l = unary_or_cast();
        for (;;) {
            int q = tk[p].k == 2 ? prec(cs()) : 0; if (!q || q < min) return l;
            std::string_view op = cs(); p++; Ex r = binary(q + 1); Ex a = val(l), b = val(r); Ex o; o.t = t_int;
            o.lit = a.lit && b.lit;
            if (q == 6 || q == 7) { if (a.lit && !a.null) show(b, "its size is compared"); if (b.lit && !b.null) show(a, "its size is compared"); if (!a.sz.empty() && !b.sz.empty()) { show(a, "its size is compared"); show(b, "its size is compared"); } }
            else if (q > 2) { mix(o, a); mix(o, b); }
            if ((q == 6 || q == 7) && a.t->k == PTR && b.t->k == PTR && !a.null && !b.null) { if (same(a.t, b.t)) same_value(a.t, b.t); }
            if (q == 6 || q == 7) {}
            else if (q == 9) {
                if (a.t->k == PTR && b.t->k != PTR) { step(a); a.lv = false; a.null = false; a.fr = nullptr; a.sz.clear(); a.iv.clear(); l = a; continue; }
                if (b.t->k == PTR && a.t->k != PTR) { step(b); b.lv = false; b.null = false; b.fr = nullptr; b.sz.clear(); b.iv.clear(); l = b; continue; }
                if (a.t->k == PTR && raw(a.t)) { node(a)->arith = true; if (b.t->k == PTR && op == "-") { node(a)->diff = true; if (raw(b.t)) node(b)->diff = true; } }
            }
            if (q >= 9 && (a.t->k == FLT || b.t->k == FLT)) { o.t = t_flt; show(o, "its size becomes a floating-point number"); }
            else if (q >= 3 && a.t->k == INT && b.t->k == INT && q != 6 && q != 7) o.t = a.t->size >= b.t->size ? a.t : b.t;
            l = o;
        }
    }
    Ex cond() {
        Ex c = binary(1); if (!eat("?")) return c;
        val(c); Ex a; if (is(":")) a = c; else a = expr(); need(":"); Ex b = cond();
        a = a.t && a.t->k == REC ? a : val(a); b = b.t && b.t->k == REC ? b : val(b);
        if (a.t->k == VOID || b.t->k == VOID) { Ex r; r.t = t_void; return r; }
        if (a.t->k == PTR && b.t->k == PTR && !a.null && !b.null) {
            if (raw(a.t) || !raw(b.t)) { Ex x = conv(b, a.t); if (raw(a.t)) a.node = join(node(a), node(x)); }
            else { Ex x = conv(a, b.t); b.node = join(node(b), node(x)); a = b; }
        } else if ((a.null || a.t->k != PTR) && b.t->k == PTR) a = b;
        else if (a.t->k != PTR) { mix(a, b); a.lit = a.lit && b.lit; }
        a.lv = false; a.fr = nullptr; a.null = false; a.sym = nullptr; return a;
    }
    Ex assign() {
        Ex l = cond(); if (tk[p].k != 2) return l;
        if (is("=")) { p++; Ex r = assign(); if (!l.t) fail("assignment"); if (l.t->k == REC) { conv(r, l.t); Ex o; o.t = l.t; return o; } store(l, r); Ex o = l; o.lv = false; o.fr = nullptr; o.null = false; o.sym = nullptr; return o; }
        static const std::set<std::string_view> A = {"+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="};
        if (A.count(cs())) { p++; Ex r = val(assign()); if (l.own) into(l.own, r); else if (l.t->k == FLT) show(r, "its size becomes a floating-point number"); Ex v = val(l); if (v.t->k == PTR) step(v); v.lv = false; v.fr = nullptr; return v; }
        return l;
    }
    Ex expr() { Ex e = assign(); while (eat(",")) { if (e.t && e.t->k != REC && e.t->k != VOID) val(e); e = assign(); } return e; }

    // ---- initializers ----
    void init(T t, bool st, Ex* into) {
        if (is("{")) {
            p++;
            if (t->k == ARR) {
                while (!eat("}")) { if (is("[")) { p++; cond(); if (eat("...")) cond(); need("]"); if (is(".") || is("[")) fail("nested designators"); eat("="); } Ex e; if (into) { e = *into; e.t = t->b; e.own = t->b->k == INT ? anyint() : 0; } init(t->b, st, into ? &e : nullptr); if (!eat(",")) { need("}"); break; } }
            } else if (t->k == REC) {
                size_t k = 0; Rec* r = t->r;
                while (!eat("}")) {
                    if (is(".") || (tk[p].k == 0 && isat(p + 1, ":"))) {
                        eat("."); std::string n(cs()); p++; if (is(".") || is("[")) fail("nested designators"); if (!eat("=")) need(":");
                        size_t j = 0; while (j < r->f.size() && r->f[j].name != n) j++;
                        if (j == r->f.size()) { Ex q; if (!member_in(r, n, q)) fail("initializer of an unknown member"); init(q.t, st, &q); if (!eat(",")) { need("}"); break; } continue; }
                        k = j;
                    }
                    while (k < r->f.size() && r->f[k].bit && r->f[k].name.empty()) k++;
                    if (k >= r->f.size()) fail("too many initializers");
                    Ex q; if (r->f[k].name.empty()) { q.t = r->f[k].t; } else member_in(r, r->f[k].name, q);
                    init(q.t, st, &q); k++; if (r->uni) k = r->f.size();
                    if (!eat(",")) { need("}"); break; }
                }
            } else { init(t, st, into); eat(","); need("}"); }
            return;
        }
        if ((t->k == ARR && tk[p].k == 3)) { while (tk[p].k == 3) p++; return; }
        uint32_t b = p; Ex e = assign();
        if (t->k == REC && e.t && e.t->k == REC) { conv(e, t); return; }
        if (t->k == REC || t->k == ARR) { p = b; fail("an initializer without its braces"); }
        Ex l; if (into) l = *into; l.t = t; if (raw(t) && !l.node) l.node = nn();
        if (st && t->k == PTR && !e.null) keep(t, "static initializer");
        store(l, e);
    }

    // ---- statements ----
    void local_decl() {
        layout_attr = false; Spec S = specs(); name_fresh(S);
        if (eat(";")) return;
        do {
            Decl D = declarator(S.t); if (D.name.empty()) fail("a declaration without a name");
            if (S.td) { Sym y; y.k = Sym::TYPEDEF; y.t = D.t; put(D.name, y); typedef_name(S, D); continue; }
            if (D.t->k == FUN) { declare_fn(D, S); continue; }
            Sym y; y.t = D.t; y.aut = !S.st && !S.ex;
            if (S.ex) { y.key = "G:" + D.name; global(y, D.name, false); }
            else if (raw(strip(D.t))) y.node = nn();
            if (D.t->k == INT) y.iv = y.key.empty() ? newint() : memint(y.key);
            Sym* z = put(D.name, y);
            if (eat("=")) { Ex e; e.t = D.t; e.node = z->node; e.sym = z; e.own = z->iv; init(D.t, S.st, &e); }
        } while (eat(","));
        need(";");
    }
    Ex stmt(bool value = false) {
        Ex none; none.t = t_void;
        while (tk[p].k == 0 && isat(p + 1, ":") && !is("default") && !is("case")) { p += 2; attrs(); if (is("}")) return none; }
        if (is("__attribute__") && !type_start(p + 1)) { uint32_t b = p; attrs(); if (eat(";")) return none; p = b; }
        if (eat(";")) return none;
        if (is("{")) { open(); p++; while (!eat("}")) stmt(); close(); return none; }
        if (tk[p].k == 0) {
            std::string_view w = cs();
            if (w == "if") { p++; need("("); cnd(); need(")"); stmt(); if (eat("else")) stmt(); return none; }
            if (w == "while") { p++; need("("); cnd(); need(")"); stmt(); return none; }
            if (w == "do") { p++; stmt(); need("while"); need("("); cnd(); need(")"); need(";"); return none; }
            if (w == "for") {
                p++; need("("); open();
                if (type_start(p)) local_decl(); else if (!eat(";")) { any(); need(";"); }
                if (!is(";")) cnd(); need(";"); if (!is(")")) any(); need(")"); stmt(); close(); return none;
            }
            if (w == "switch") { p++; need("("); show(val(expr()), "its size is compared"); need(")"); stmt(); return none; }
            if (w == "case") { p++; cond(); if (eat("...")) cond(); need(":"); if (!is("}")) stmt(); return none; }
            if (w == "default") { p++; need(":"); if (!is("}")) stmt(); return none; }
            if (w == "break" || w == "continue") { p++; need(";"); return none; }
            if (w == "goto") { p++; if (is("*")) fail("computed goto"); p++; need(";"); return none; }
            if (w == "return") {
                p++; if (eat(";")) return none;
                Ex e = expr(); need(";"); T rt = cur->t->b;
                if (rt->k == VOID) return none;
                if (rt->k == REC) { conv(e, rt); return none; }
                Ex v = conv(e, rt); if (rt->k == INT) { if (cur->name == "main") show(v, "its size is the exit status"); if (!cur->iret) cur->iret = newint(); into(cur->iret, v); }
                if (raw(rt)) { if (!cur->ret) cur->ret = nn(); join(cur->ret, v.node); }
                return none;
            }
            if (w == "asm" || w == "__asm__" || w == "__asm") fail("inline assembly");
            if (type_start(p)) { local_decl(); return none; }
        }
        Ex e = expr(); need(";"); (void)value; return e;
    }
    void any() { Ex e = expr(); if (e.t && e.t->k != REC && e.t->k != VOID) val(e); }
    void cnd() { val(expr()); }

    // ---- file scope ----
    void name_fresh(Spec&) {}
    void typedef_name(Spec& S, Decl& D) {    // typedef struct { .. } name: the name of the structure in all files
        if (!S.fresh || D.t->k != REC || D.t->r != S.fresh || depth() > 1) return;
        Rec* r = S.fresh; Info* o = r->i; if (o->name[0] != '(') return;
        Info* n = info(D.name + " (typedef)");
        if (n->text.empty()) n->text = o->text; else if (n->text != o->text) refuse(n, "different definitions in different files");
        n->no.insert(o->no.begin(), o->no.end()); r->i = n;
    }
    void global(Sym& y, const std::string&, bool def) {
        gdecl[y.key].push_back(y.t); if (def) gdef.insert(y.key);
        if (raw(strip(y.t))) { auto& g = gnodes[y.key]; if (!g) g = nn(); y.node = g; }
    }
    Sym* declare_fn(Decl& D, Spec& S) {
        Sym* o = global_sym(D.name);
        Sym y; y.k = Sym::FN; y.t = D.t; y.key = o && o->k == Sym::FN ? o->key : (S.st ? std::to_string(tu) + ":" + D.name : D.name);
        if (o && o->k == Sym::FN && !D.t->proto && o->t->proto) y.t = o->t;
        Fn& F = fns[y.key]; F.name = D.name; F.decls.push_back(D.t);
        syms.push_back(y); put_global(D.name, &syms.back()); return &syms.back();
    }
    void function(Decl& D, Spec& S) {
        T ft = D.t; std::vector<T> pt = ft->par;
        open();
        if (D.kr || (!ft->proto && !D.pn.empty())) {
            std::map<std::string, T> kt;
            while (!is("{")) { Spec Q = specs(); do { Decl P = declarator(Q.t); T t = P.t; if (t->k == ARR) t = ptr(t->b); else if (t->k == FUN) t = ptr(t); kt[P.name] = t; } while (eat(",")); need(";"); }
            pt.clear(); for (auto& n : D.pn) pt.push_back(kt.count(n) ? kt[n] : t_int);
            Ty q = *ft; q.par = pt; ft = mk(q);
        }
        // Text of an inline function in a header is in every file: one definition is enough.
        D.t = ft; Sym* y = declare_fn(D, S); Fn& F = fns[y->key];
        if (F.def && !S.st) { if (!same(F.t, ft)) { refuse_sig(F.t, "a function defined twice", false); refuse_sig(ft, "a function defined twice", false); } }
        if (!F.def) { F.def = true; F.t = ft; F.par.assign(pt.size(), nullptr); }
        F.par.resize(std::max(F.par.size(), pt.size()));
        if (F.name == "malloc" || F.name == "free" || F.name == "realloc" || F.name == "calloc") stop = "the program has its own " + F.name + "()";
        if (F.name == "main") for (T q : pt) pin(q, "comes from outside");
        cur = &F; curkey = y->key;
        for (size_t i = 0; i < pt.size(); i++) {
            if (i >= D.pn.size() || D.pn[i].empty()) continue;
            Sym q; q.t = pt[i]; q.aut = true; if (raw(pt[i])) { if (!F.par[i]) F.par[i] = nn(); q.node = F.par[i]; } if (pt[i]->k == INT) { if (F.ipar.size() <= i) F.ipar.resize(i + 1); if (!F.ipar[i]) F.ipar[i] = newint(); q.iv = F.ipar[i]; } put(D.pn[i], q);
        }
        need("{"); while (!eat("}")) stmt();
        close(); cur = nullptr; curkey.clear();
    }
    void file() {
        lex(); encl.clear(); enclk = 0; marks.clear(); undo.clear(); tags.clear(); file_names.clear(); std::fill(now.begin(), now.end(), nullptr); std::fill(glob.begin(), glob.end(), nullptr); open(); anon = 0; cur = nullptr;
        if (!mem) {
            Ty v; v.k = VOID; v.size = 1; t_void = mk(v); Ty i; t_int = mk(i); Ty f; f.k = FLT; f.size = 8; t_flt = mk(f);
            Ty c; c.size = 1; c.chr = true; t_char = mk(c); t_voidp = ptr(t_void); t_charp = ptr(t_char); mem = nn(); ind = nn();
        }
        while (tk[p].k != 5) {
            if (eat(";")) continue;
            if (is("asm") || is("__asm__") || is("__asm")) fail("assembly at file level");
            if (is("_Static_assert")) { p++; skip_parens(); need(";"); continue; }
            layout_attr = false; Spec S = specs();
            if (eat(";")) continue;
            bool done = false;
            do {
                Decl D = declarator(S.t); if (D.name.empty()) fail("a declaration without a name before `" + std::string(cs().substr(0, 24)) + "`");
                if (S.td) { Sym y; y.k = Sym::TYPEDEF; y.t = D.t; put(D.name, y); typedef_name(S, D); continue; }
                if (D.t->k == FUN) {
                    if (is("{") || (D.kr && !is(";") && !is(","))) { function(D, S); done = true; break; }
                    declare_fn(D, S); continue;
                }
                Sym y; y.t = D.t; y.key = (S.st ? std::to_string(tu) + ":" : "G:") + D.name;
                Sym* o = global_sym(D.name);
                if (o && o->k == Sym::VAR) y.key = o->key;
                global(y, D.name, !S.ex || is("=")); Sym* z = put(D.name, y);
                if (eat("=")) { Ex e; e.t = D.t; e.node = z->node; e.sym = z; if (D.t->k == INT) e.own = z->iv = memint(z->key); init(D.t, true, &e); }
            } while (eat(","));
            if (!done) need(";");
        }
        close();
    }

    // ---- the whole program ----
    void solve() {
        for (auto& [key, F] : fns) {
            const int ek = ext_kind(F.name);
            for (T d : F.decls) {
                if (F.def && !same(d, F.t)) { refuse_sig(d, "a function declared differently in different files", false); refuse_sig(F.t, "a function declared differently in different files", false); }
                else if (F.def) same_value(d, F.t); else if (d != F.decls[0]) same_value(d, F.decls[0]);
                if (!F.def && !ek && (F.addr || !F.calls.empty())) refuse_sig(d, "used by " + F.name + "(), which is not in the program", true);
            }
            if (F.def) {
                if (F.addr) { for (Node*& n : F.par) if (n) join(n, ind); if (F.ret) join(F.ret, ind); }
                for (auto& C : F.calls) for (size_t i = 0; i < C.a.size(); i++) {
                    if (i >= F.t->par.size()) { show(C.e[i], "its size is passed in a variable argument list"); pin(C.a[i], "passed in a variable argument list"); if (Info* q = deep(C.a[i])) refuse(q, "passed in a variable argument list"); if (C.n[i]) root(C.n[i])->bytes = true; continue; }
                    T w = F.t->par[i];
                    if (i < F.ipar.size() && F.ipar[i]) into(F.ipar[i], C.e[i]);
                    if (C.null[i]) continue;
                    if (raw(w) && C.n[i]) { if (!F.par[i]) F.par[i] = nn(); join(F.par[i], C.n[i]); }
                    else if (same(w, C.a[i])) same_value(w, C.a[i]);
                    else { pin(w, "passed to a function that takes another type"); pin(C.a[i], "passed to a function that takes another type"); refuse(deep(w), "passed to a function that takes another type"); refuse(deep(C.a[i]), "passed to a function that takes another type"); }
                }
                continue;
            }
            if (F.addr) { refuse_sig(F.decls.empty() ? nullptr : F.decls[0], "used by " + F.name + "(), which is not in the program", true); root(ind)->bytes = true; }
            if (F.ret && ek != 1) root(F.ret)->other = true;
            if (ek == 1 || ek == 2 || ek == 4 || ek == 5 || ek == 3 || ek == 6) continue;
            for (auto& C : F.calls) for (size_t i = 0; i < C.a.size(); i++) {
                show(C.e[i], "its size is passed out of the program");
                pin(C.a[i], "passed out of the program"); if (Info* q = deep(C.a[i])) refuse(q, "passed to " + F.name + "(), which is not in the program", true);
                if (C.n[i]) root(C.n[i])->bytes = true;
            }
        }
        for (auto& [key, v] : gdecl) {
            if (!gdef.count(key)) for (T t : v) { keep(t, "an external variable that is not in the program"); refuse_sig(t, "an external variable that is not in the program", true); if (raw(strip(t))) root(gnodes[key])->other = true; }
            for (T t : v) if (!same(t, v[0])) { refuse_sig(t, "a variable declared differently in different files", false); refuse_sig(v[0], "a variable declared differently in different files", false); keep(t, "declared differently"); keep(v[0], "declared differently"); } else same_place(t, v[0]);
        }
        // Sizes: from every structure along the integers to one that is shown. Backwards from those is shorter.
        std::vector<std::vector<int>> from(flow.size());
        for (size_t v = 0; v < flow.size(); v++) for (int w : flow[v]) from[(size_t)w].push_back((int)v);
        std::vector<int> todo(shown.begin(), shown.end());
        while (!todo.empty()) {
            int v = todo.back(); todo.pop_back();
            for (Info* i : holds[(size_t)v]) refuse(i, "its size is printed, compared or passed on");
            for (int w : from[(size_t)v]) if (shown.insert(w).second) todo.push_back(w);
        }
        // Addresses, the same way: from the integers that become pointers back to what was put in.
        todo.assign(to_ptr.begin(), to_ptr.end());
        while (!todo.empty()) {
            int v = todo.back(); todo.pop_back();
            for (Info* i : holds_ad[(size_t)v]) refuse(i, "its address is computed with as an integer");
            for (Node* n : holds_an[(size_t)v]) root(n)->bytes = true;
            for (int w : from[(size_t)v]) if (to_ptr.insert(w).second) todo.push_back(w);
        }
        // A structure defined in several files: its members are the same places.
        { std::map<Info*, Rec*> first; for (Rec* r : defs) { Rec*& o = first[r->i]; if (!o) o = r; else for (size_t k = 0; k < r->f.size() && k < o->f.size(); k++) same_place(r->f[k].t, o->f[k].t); } }
        // sizeof(T *): the size of every such pointer in an array or of none.
        for (T t : ptr_sizes) for (auto& [at, c0] : cell_at) {
            Info* c = ri(c0); if (!c->heap) continue;
            if (same(t, c->ty)) { if (t->star || t->own) join_cells(c, cell(t)); else refuse(c, "a sizeof that cannot follow"); }
            else if (raw(t)) refuse(c, "sizeof(void *) may stand for it");
        }
        // The groups of raw pointers.
        for (Node& n : nodes) {
            if (n.up) continue;
            std::set<Info*> I, O, cells; bool rec = false;
            for (Info* i : n.in) { i = ri(i); I.insert(i); if (i->cell) cells.insert(i); else rec = true; }
            for (Info* i : n.out) { i = ri(i); O.insert(i); if (i->cell) cells.insert(i); else rec = true; }
            if (cells.size() > 1) {                          // several kinds of pointer arrays in one group: one kind, or none shrinks
                bool one = true; T t0 = (*cells.begin())->ty; for (Info* c : cells) one &= same(c->ty, t0);
                if (one && !I.empty()) { Info* c0 = *cells.begin(); for (Info* c : cells) join_cells(c0, c); for (auto* S : {&I, &O}) { std::set<Info*> q; for (Info* i : *S) q.insert(ri(i)); S->swap(q); } }
                else if (!I.empty() || n.var_cell) for (Info* c : cells) refuse(c, "memory used for several kinds of pointers");
            }
            if (n.bytes || n.out_other) for (Info* c : cells) refuse(deep(c->ty), "pointers to it are read as something else");
            if (n.unsized) for (Info* c : cells) refuse(c, "filled, copied or sorted by a size that does not name the pointer");
            if (n.var_cell && rec) for (Info* i : O) refuse(i, "made from memory that is also used as another type");
            for (Info* i : I) {
                if (n.bytes) refuse(i, "its bytes are read through a void * or char *");
                if (n.out_other) refuse(i, "goes through a void * to another type");
                if (n.diff) refuse(i, "distances in it are taken in bytes");
            }
            bool foreign = false;
            if (!I.empty()) for (Info* i : O) if (!I.count(i)) foreign = true;
            if (foreign) { for (Info* i : I) refuse(i, "goes through a void * to another structure"); for (Info* i : O) refuse(i, "comes from a void * that held another structure"); }
            for (Info* i : O) {
                if (n.bytes) refuse(i, "made from memory whose bytes are used");
                if (n.other) refuse(i, "made from memory of unknown origin");
                if (n.var_other) refuse(i, "made from memory that is also used as another type");
                if (n.fresh) i->heap = true;
                if (n.arith) i->arith = true;
            }
        }
        // What a refused structure drags along.
        for (bool ch = true; ch;) {
            ch = false;
            for (Rec* r : defs) for (Field& f : r->f) {
                T t = strip(f.t); Info* e = inf(t);
                if (e && r->i->heap && !e->heap) { e->heap = true; ch = true; }
                if (e && !r->i->no.empty() && e->no.empty()) { refuse(e, "part of struct " + r->i->name + ", which is refused"); ch = true; }
                if (r->i->visible) { Info* d = t->k == PTR ? deep(t) : e; if (d && !d->visible) { refuse(d, "reached from struct " + r->i->name + ", which code outside sees", true); ch = true; } }
            }
        }
    }

    struct Sz { int64_t s, a; };
    Sz size(T t, bool small, int d = 0) {
        if (d > 12 || !t) return {8, 8};
        if (t->k == ARR) { Sz e = size(t->b, small, d + 1); return {e.s * (t->n > 0 ? t->n : 0), e.a}; }
        if (t->k == REC) return size(t->r, small, d + 1);
        if (t->k == PTR || t->k == FUN) return {8, 8};
        return {t->size ? t->size : 1, t->size ? t->size : 1};
    }
    Sz size(Rec* r, bool small, int d = 0) {
        int64_t o = 0, al = 1, mx = 0;
        for (Field& f : r->f) {
            Sz z = size(f.t, small, d);
            if (small && r->i->taken && has_ptr(f.t) && markable(r, f)) { z.a = 4; z.s /= 2; }
            if (r->uni) mx = std::max(mx, z.s); else { o = (o + z.a - 1) / z.a * z.a + z.s; }
            al = std::max(al, z.a);
        }
        o = std::max(o, mx); return {(o + al - 1) / al * al, al};
    }
    bool markable(Rec* r, const Field& f) { (void)r; return !f.name.empty() && !f.bit && has_ptr(f.t) && cell(strip(f.t))->no.empty(); }

    void choose(Result& R) {
        std::map<Info*, Rec*> one; for (Rec* r : defs) if (!one.count(r->i)) one[r->i] = r;
        std::vector<std::pair<Info*, Rec*>> L;
        for (Rec* r : defs) if (one[r->i] == r && !r->uni) { bool any = false; for (Field& f : r->f) any |= has_ptr(f.t); if (any) L.push_back({r->i, r}); }
        // A structure that is not taken keeps its members wide, and with each the whole class; that can make others not worth it.
        auto widen = [&](Rec* r) { bool ch = false; for (Field& f : r->f) if (has_ptr(f.t)) { Info* c = cell(strip(f.t)); if (c->no.empty()) { c->no.insert("a member of struct " + r->i->name + ", which is not taken"); ch = true; } } return ch; };
        for (Rec* r : defs) if (r->uni) widen(r);
        for (bool ch = true; ch;) {
            ch = false;
            for (auto& [i, r] : L) {
                if (!i->no.empty()) { i->taken = false; continue; }
                int64_t np = 0; for (Field& f : r->f) if (markable(r, f)) np += size(f.t, false).s;
                const int64_t old = size(r, false).s;
                if (!i->heap) i->no.insert("never allocated on the heap");
                else if (np * 4 < old) i->no.insert("few pointers (" + std::to_string(np) + " of " + std::to_string(old) + " bytes)");
                i->taken = i->no.empty();
            }
            for (auto& [i, r] : L) if (i->taken && size(r, true).s >= size(r, false).s) { i->taken = false; i->no.insert("not smaller"); }
            for (Rec* r : defs) if (!r->i->taken) ch |= widen(r);
        }
        // Worth it only for linked data: a taken structure that leads to itself through pointers that shrink.
        bool linked = false;
        for (auto& [i, r] : L) if (i->taken && !linked) {
            std::set<Info*> seen; std::vector<Info*> w{i};
            while (!w.empty() && !linked) {
                Info* x = w.back(); w.pop_back(); if (!one.count(x)) continue;
                for (Field& f : one[x]->f) {
                    Info* d = deep(f.t);
                    if (!d && raw(strip(f.t))) {     // void *: what the program makes of it
                        auto g = gnodes.find("M:" + x->name + "." + f.name);
                        if (g != gnodes.end()) { Node* n = root(g->second); if (n->out.count(i) && markable(one[x], f)) linked = true; for (Info* o : n->out) if (seen.insert(o).second) w.push_back(o); }
                    }
                    if (!d) continue; if (d == i && (x == i ? markable(one[x], f) : true)) linked = true; if (seen.insert(d).second) w.push_back(d); }
            }
        }
        for (auto& [i, r] : L) {
            std::string l = "struct " + i->name + ": ";
            if (i->taken && !linked) { i->taken = false; i->no.insert("no linked data in this program"); }
            if (i->taken) {
                l += "taken, " + std::to_string(size(r, false).s) + " -> " + std::to_string(size(r, true).s) + " bytes";
                std::string k; for (Field& f : r->f) if (has_ptr(f.t) && !markable(r, f)) { const Info* c = cell(strip(f.t)); k += (k.empty() ? "" : ", ") + f.name + (c->no.empty() ? "" : ": " + *c->no.begin()); }
                if (!k.empty()) l += " (stay 8 bytes: " + k + ")";
            } else if (i->visible && !i->heap) continue;     // the C library's
            else if (i->name[0] == '(' || i->name.compare(0, 2, "__") == 0) continue;
            else { l += "not taken: "; bool c = false; for (auto& x : i->no) { l += (c ? "; " : "") + x; c = true; } }
            R.report.push_back(l);
        }
        if (!linked) return;
        R.taken = true;
        // The classes to write in 4 bytes: those with a member of a taken structure, and pointer arrays on the heap.
        std::set<Info*> small;
        for (Rec* r : defs) if (r->i->taken) for (Field& f : r->f) if (markable(r, f)) small.insert(cell(strip(f.t)));
        for (auto& [at, c0] : cell_at) { Info* c = ri(c0); if (c->no.empty() && c->heap) small.insert(c); }
        std::set<std::pair<int, uint32_t>> stars;
        for (Info* c : small) for (auto& at : c->at) if (stars.insert(at).second) R.edits[(size_t)at.first].push_back({at.second, 0, " __attribute__((gpucc_ptr32)) "});
        auto units = [&](T t) {
            T q = strip(t)->b; Info* d = inf(strip(q));
            if (d) { if (one.count(d) && size(one[d], true).s % 16 && (d->arith || d->embedded)) R.unit4 = true; }
            else if (q->k != FUN && scal_arith.count(q->k == PTR ? 8 : q->size)) R.unit4 = true;
        };
        for (Info* c : small) units(c->ty);
        for (Rec* r : defs) if (r->i->taken) for (Field& f : r->f) if (markable(r, f)) {
            if (strip(f.t)->own && !type_is_small(r->tu, f, stars)) { std::string n(text_of(r->tu, f.sb, f.se)); R.edits[r->tu].push_back({f.sb, f.se - f.sb, "__typeof__(*(" + n + ")0) * __attribute__((gpucc_ptr32)) "}); }
        }
        for (auto& e : R.edits) std::sort(e.begin(), e.end(), [](const Edit& a, const Edit& b) { return a.at < b.at; });
        R.report.push_back(std::string("form: ") + (R.unit4 ? "4-byte units (pointers into the middle of blocks)" : "16-byte units"));
    }
    // A member declared with a type name whose own `*` is written small already.
    bool type_is_small(int, const Field& f, const std::set<std::pair<int, uint32_t>>& stars) { return stars.count(f.def) != 0; }
    std::string_view text_of(int t, uint32_t b, uint32_t e) { return (*all)[(size_t)t].substr(b, e - b); }
public:
    const std::vector<std::string_view>* all = nullptr;
};

inline Result select(const std::vector<std::string_view>& text, const std::vector<std::string>& names) {
    Program P; P.all = &text; return P.run(text, names);
}

} // namespace gpucc_p32
