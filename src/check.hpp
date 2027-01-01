// Is this valid C? A parser with types over the preprocessed text, on the host (docs/diagnostics.md).
//
// Two rules: source that gcc 16 refuses is refused, and source that it takes never is. So every check asks "is this certainly
// wrong". What is not understood has the type UNK, as has everything made from it, and no check fires on that; where the syntax
// itself is not understood, the declaration is left out (Pass). Both are counted (Result::gave_up).
//
// Plain C++ without GPU or gpucc dependency. File scope is read first, function bodies then by several threads; a body sees the
// names of file scope as they stood in front of it. A header set shared by many files is read once (Unit) and is then read-only.
#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace gpucc_chk {

enum Relax : uint32_t { RELAX_INT = 1, RELAX_CONV = 2, RELAX_PTR = 4, RELAX_RET = 8, RELAX_ALL = 15 };       // implicit int; pointer and integer; pointers of other types; return with and without a value
struct Options {
    int steps = 5;                  // how much is checked: 1 syntax, 2 and members and calls, ... (docs/diagnostics.md)
    uint32_t relax = 0;             // what is only a warning: RELAX_*; -std=gnu89 and its like, -fpermissive: all of them
    bool limits = false;            // also say what is valid C and not done in gpucc
    bool c23 = false;               // -std=gnu23 is given: () means (void)
    bool short_enums = false;       // -fshort-enums
    int threads = 0;                // 0: as many as useful
    uint32_t max_errors = 10;       // per file
};
struct Diag { uint32_t at; std::string msg; };     // at: position in the text

// ---- memory: freed as a whole ----
struct Arena {
    std::vector<std::unique_ptr<char[]>> blk; size_t left = 0; char* p = nullptr;
    void* get(size_t n) {
        n = (n + 7) & ~size_t(7);
        if (n > left) { const size_t b = n > 65536 ? n : 65536; blk.emplace_back(new char[b]); p = blk.back().get(); left = b; }
        void* r = p; p += n; left -= n; return r;
    }
    template <class T> T* make() { return new (get(sizeof(T))) T(); }
    template <class T> T* arr(size_t n) { T* a = (T*)get(sizeof(T) * (n ? n : 1)); for (size_t i = 0; i < n; i++) new (a + i) T(); return a; }
};

// ---- tokens ----
enum Tk : uint8_t {
    END, ID, NUM, CHR, STR,
    LP, RP, LB, RB, LC, RC, DOT, ARROW, INC, DEC, AMP, STAR, PLUS, MINUS, TILDE, BANG, SLASH, PCT, SHL, SHR, LT, GT, LE, GE, EQ, NE, CARET, PIPE,
    ANDAND, OROR, QUEST, COLON, SEMI, ELLIPSIS, ASSIGN, AMUL, ADIV, AMOD, AADD, ASUB, ASHL, ASHR, AAND, AXOR, AOR, COMMA, BAD,
    // keywords
    K_AUTO, K_BOOL, K_BREAK, K_CASE, K_CHAR, K_COMPLEX, K_CONST, K_CONTINUE, K_DEFAULT, K_DO, K_DOUBLE, K_ELSE, K_ENUM, K_EXTERN, K_FLOAT, K_FOR, K_GOTO, K_IF,
    K_INLINE, K_INT, K_LONG, K_REGISTER, K_RESTRICT, K_RETURN, K_SHORT, K_SIGNED, K_SIZEOF, K_STATIC, K_STRUCT, K_SWITCH, K_TYPEDEF, K_UNION, K_UNSIGNED, K_VOID,
    K_VOLATILE, K_WHILE, K_ATTR, K_EXT, K_ASM, K_TYPEOF, K_ALIGNOF, K_ALIGNAS, K_SASSERT, K_NORETURN, K_THREAD, K_GENERIC, K_AUTOTYPE, K_INT128, K_ATOMIC, K_LABEL,
    K_FLT32, K_FLT64, K_FLT16, K_FLT128, K_FLT80, K_DEC, K_BITINT, K_SEG, K_REAL, K_VALIST, K_I128, K_U128, K_CONSTEXPR, K_NULLPTR, K_TRUE, K_FALSE,
};
struct Kw { const char* s; uint8_t k; bool soft; };     // soft: a keyword only where the program has not declared the name (C23 words)
inline const Kw KWS[] = {
    {"auto", K_AUTO, 0}, {"_Bool", K_BOOL, 0}, {"break", K_BREAK, 0}, {"case", K_CASE, 0}, {"char", K_CHAR, 0}, {"_Complex", K_COMPLEX, 0}, {"__complex__", K_COMPLEX, 0}, {"__complex", K_COMPLEX, 0},
    {"const", K_CONST, 0}, {"__const", K_CONST, 0}, {"__const__", K_CONST, 0}, {"continue", K_CONTINUE, 0}, {"default", K_DEFAULT, 0}, {"do", K_DO, 0}, {"double", K_DOUBLE, 0}, {"else", K_ELSE, 0},
    {"enum", K_ENUM, 0}, {"extern", K_EXTERN, 0}, {"float", K_FLOAT, 0}, {"for", K_FOR, 0}, {"goto", K_GOTO, 0}, {"if", K_IF, 0}, {"inline", K_INLINE, 0}, {"__inline", K_INLINE, 0}, {"__inline__", K_INLINE, 0},
    {"int", K_INT, 0}, {"long", K_LONG, 0}, {"register", K_REGISTER, 0}, {"restrict", K_RESTRICT, 1}, {"__restrict", K_RESTRICT, 0}, {"__restrict__", K_RESTRICT, 0}, {"return", K_RETURN, 0},
    {"short", K_SHORT, 0}, {"signed", K_SIGNED, 0}, {"__signed", K_SIGNED, 0}, {"__signed__", K_SIGNED, 0}, {"sizeof", K_SIZEOF, 0}, {"static", K_STATIC, 0}, {"struct", K_STRUCT, 0}, {"switch", K_SWITCH, 0},
    {"typedef", K_TYPEDEF, 0}, {"union", K_UNION, 0}, {"unsigned", K_UNSIGNED, 0}, {"void", K_VOID, 0}, {"volatile", K_VOLATILE, 0}, {"__volatile", K_VOLATILE, 0}, {"__volatile__", K_VOLATILE, 0}, {"while", K_WHILE, 0},
    {"__attribute__", K_ATTR, 0}, {"__attribute", K_ATTR, 0}, {"__extension__", K_EXT, 0}, {"asm", K_ASM, 1}, {"__asm", K_ASM, 0}, {"__asm__", K_ASM, 0}, {"typeof", K_TYPEOF, 1}, {"__typeof", K_TYPEOF, 0},
    {"__typeof__", K_TYPEOF, 0}, {"typeof_unqual", K_TYPEOF, 1}, {"__typeof_unqual", K_TYPEOF, 0}, {"__typeof_unqual__", K_TYPEOF, 0}, {"__alignof", K_ALIGNOF, 0}, {"__alignof__", K_ALIGNOF, 0}, {"_Alignof", K_ALIGNOF, 0},
    {"alignof", K_ALIGNOF, 1}, {"_Alignas", K_ALIGNAS, 0}, {"alignas", K_ALIGNAS, 1}, {"_Static_assert", K_SASSERT, 0}, {"static_assert", K_SASSERT, 1}, {"_Noreturn", K_NORETURN, 0}, {"__thread", K_THREAD, 0},
    {"_Thread_local", K_THREAD, 0}, {"thread_local", K_THREAD, 1}, {"_Generic", K_GENERIC, 0}, {"__auto_type", K_AUTOTYPE, 0}, {"__int128", K_INT128, 0}, {"_Atomic", K_ATOMIC, 0}, {"__label__", K_LABEL, 0},
    {"_Float32", K_FLT32, 1}, {"_Float64", K_FLT64, 1}, {"_Float32x", K_FLT64, 1}, {"_Float64x", K_FLT80, 1}, {"__float80", K_FLT80, 1}, {"_Float128", K_FLT128, 1}, {"__float128", K_FLT128, 1}, {"__ibm128", K_FLT128, 0},
    {"_Float16", K_FLT16, 1}, {"__bf16", K_FLT16, 0}, {"_Decimal32", K_DEC, 0}, {"_Decimal64", K_DEC, 0}, {"_Decimal128", K_DEC, 0}, {"_Decimal64x", K_DEC, 0}, {"_BitInt", K_BITINT, 0}, {"__seg_gs", K_SEG, 0}, {"__seg_fs", K_SEG, 0},
    {"__real__", K_REAL, 0}, {"__real", K_REAL, 0}, {"__imag__", K_REAL, 0}, {"__imag", K_REAL, 0}, {"__builtin_va_list", K_VALIST, 0}, {"__int128_t", K_I128, 1}, {"__uint128_t", K_U128, 1},
    {"constexpr", K_CONSTEXPR, 1}, {"nullptr", K_NULLPTR, 1}, {"true", K_TRUE, 1}, {"false", K_FALSE, 1}, {"bool", K_BOOL, 1},
};
struct Tok { uint32_t off, len; uint32_t v; uint8_t k; };      // v: number of a name; for a bracket its partner (0: none)

// Names and their numbers. Those of a shared header set come first and stay as they are.
struct Names {
    const Names* base = nullptr; uint32_t n0 = 0;
    std::vector<std::string_view> name; std::vector<uint32_t> tab; uint32_t mask = 0;
    static uint32_t hash(const char* s, uint32_t n) { uint32_t h = 2166136261u; for (uint32_t i = 0; i < n; i++) h = (h ^ (unsigned char)s[i]) * 16777619u; return h ^ (h >> 15); }
    void init(const Names* b, size_t text) {
        base = b; n0 = b ? b->size() : 0; uint32_t cap = 1024; while (cap < text / 24 && cap < (1u << 20)) cap <<= 1;
        tab.assign(cap, 0); mask = cap - 1;
    }
    uint32_t size() const { return n0 + (uint32_t)name.size(); }
    uint32_t find(const char* s, uint32_t n, uint32_t h) const {      // number + 1, or 0
        for (uint32_t i = h & mask; tab[i]; i = (i + 1) & mask) { const std::string_view& x = name[tab[i] - 1]; if (x.size() == n && memcmp(x.data(), s, n) == 0) return n0 + tab[i]; }
        return 0;
    }
    uint32_t get(const char* s, uint32_t n) {
        const uint32_t h = hash(s, n);
        if (base) if (uint32_t r = base->find(s, n, h)) return r - 1;
        if (uint32_t r = find(s, n, h)) return r - 1;
        name.push_back(std::string_view(s, n));
        if (name.size() * 2 > mask) { mask = mask * 2 + 1; tab.assign(mask + 1, 0); for (uint32_t k = 0; k < name.size(); k++) put(k); } else put((uint32_t)name.size() - 1);
        return size() - 1;
    }
    std::string_view str(uint32_t id) const { return id < n0 ? base->str(id) : name[id - n0]; }
private:
    void put(uint32_t k) { uint32_t i = hash(name[k].data(), (uint32_t)name[k].size()) & mask; while (tab[i]) i = (i + 1) & mask; tab[i] = k + 1; }
};

// ---- types ----
enum K : uint8_t { UNK, VOID, INT, FLT, CPX, PTR, ARR, FUN, REC, VEC, NUL };
enum Q : uint8_t { Q_CONST = 1, Q_VOL = 2, Q_RESTR = 4, Q_ATOMIC = 8 };
struct Rec; struct Sym;
struct Ty;
using T = const Ty*;
struct Ty {
    K k = UNK; uint8_t q = 0, sz = 0, rank = 0; bool uns = false, plain = false;      // INT: rank 0 _Bool, 1 char, 2 short, 3 int, 4 long, 5 long long, 6 __int128; plain: char without sign
    bool proto = false, var = false;                                                  // FUN
    bool vla = false;                                                                 // ARR: the length is certainly variable
    bool al = false;                                                                  // has another alignment than its kind
    int64_t n = 0;                                                                    // ARR: length, -1 not given, -2 not known (or variable)
    T b = nullptr; Rec* r = nullptr;                                                  // INT: r is its enum
    T* par = nullptr; uint32_t np = 0;
};
struct Field { uint32_t id; T t; bool bit; int16_t w = -1; };        // w: width of a bit-field, -1 not known            // id NONE: no name; its members count as members of the structure around it
static constexpr uint32_t NONE = UINT32_MAX;
struct Rec { uint32_t tag = NONE; uint8_t kind = 0; bool def = false, odd = false, any = false, packed = false, lay = false, neg = false, vague = false; std::vector<Field> f; uint32_t at = 0; };     // neg: an enum with a negative enumerator; vague: one whose values are not all known or do not fit int. kind: 0 struct, 1 union, 2 enum; odd: not all members are known; any: transparent_union, takes values of its members;
                                                          // lay: sizes can be computed (no alignment by request)
struct Sym {
    enum Kind : uint8_t { VAR, TYPEDEF, ECONST, FN, TAG } k = VAR; uint8_t sto = 0; bool defd = false, global = false, reg = false, vknown = false, inl = false, cexpr = false;
    uint32_t id = 0, pos = 0; T t = nullptr; Rec* r = nullptr; int64_t v = 0; Sym* prev = nullptr; uint32_t depth = 0;      // prev: the declaration in front of this one
};
enum Sto : uint8_t { S_NONE, S_TYPEDEF, S_EXTERN, S_STATIC, S_AUTO, S_REGISTER };

inline Ty mk(K k, uint8_t sz = 0, uint8_t rank = 0, bool uns = false, bool plain = false) { Ty t; t.k = k; t.sz = sz; t.rank = rank; t.uns = uns; t.plain = plain; return t; }
inline const Ty T_UNK = mk(UNK), T_VOID = mk(VOID), T_BOOL = mk(INT, 1, 0, true), T_CHAR = mk(INT, 1, 1, false, true), T_SCHAR = mk(INT, 1, 1), T_UCHAR = mk(INT, 1, 1, true), T_SHORT = mk(INT, 2, 2), T_USHORT = mk(INT, 2, 2, true),
    T_INT = mk(INT, 4, 3), T_UINT = mk(INT, 4, 3, true), T_LONG = mk(INT, 8, 4), T_ULONG = mk(INT, 8, 4, true), T_LLONG = mk(INT, 8, 5), T_ULLONG = mk(INT, 8, 5, true), T_I128 = mk(INT, 16, 6), T_U128 = mk(INT, 16, 6, true),
    T_F16 = mk(FLT, 2, 0), T_FLOAT = mk(FLT, 4, 1), T_DOUBLE = mk(FLT, 8, 2), T_LDBL = mk(FLT, 16, 3), T_F128 = mk(FLT, 16, 4), T_CPLX = mk(CPX), T_NULLPTR = mk(NUL, 8);

struct Ex {
    T t = &T_UNK; bool lv = false, bit = false, known = false, notc = false, str = false, obj = false; int64_t v = 0; uint32_t at = 0;      // known: a constant, v; notc: certainly no constant; obj: names an object that is not const; at: first token
    Sym* s = nullptr; int16_t bw = -1;      // bw: bits of a bit-field, -1 not known
};

struct Syn {};                     // a syntax error, already reported: on to the next declaration
struct Pass { std::string why; };  // not understood: on to the next declaration, without an error

struct Entry { Sym* s; bool tag; };
struct Body { uint32_t at, end; std::vector<Sym*> par; T fn; uint32_t name; };       // at: the `{`; par: names of the parameter list (also tags, enumerators)

// ---- one text: a file, or a header set shared by files ----
struct Unit {
    std::string_view s; const Unit* base = nullptr;
    std::vector<Tok> tok; Names names; std::vector<Sym*> ord, tag;        // what a name is at file scope (the last declaration)
    std::vector<Body> bodies; std::unordered_map<const Rec*, Rec*> done;  // structures of the base that are defined here
    Arena mem; std::vector<Diag> err; bool broken = false, pack = false;  // pack: there is a #pragma pack; broken: brackets do not match; bodies were read in place
    std::map<std::string, uint32_t> gave_up; uint32_t ntok = 0; std::vector<std::pair<uint32_t, uint32_t>> arms;       // arms: see Parser::generic
    std::map<std::string, uint32_t> unknown;                              // names that are not declared, and where each is used first: the back end reports them
    Sym* find_ord(uint32_t id) const { for (const Unit* u = this; u; u = u->base) if (id < u->ord.size() && u->ord[id]) return u->ord[id]; return nullptr; }
    Sym* find_tag(uint32_t id) const { for (const Unit* u = this; u; u = u->base) if (id < u->tag.size() && u->tag[id]) return u->tag[id]; return nullptr; }
};

// ---- lexer ----
struct CharTab { uint8_t c[256]; CharTab() { for (int i = 0; i < 256; i++) c[i] = (i >= 'a' && i <= 'z') || (i >= 'A' && i <= 'Z') || i == '_' || i == '$' || i >= 128 ? 1 : (i >= '0' && i <= '9') ? 2 : (i == ' ' || (i >= 9 && i <= 13)) ? 4 : 0; } };
inline const CharTab CT;
inline std::string quoted(std::string_view s) { std::string r = "'"; for (char c : s.substr(0, 60)) r += (unsigned char)c < 32 ? ' ' : c; if (s.size() > 60) r += "..."; return r + "'"; }

struct Lexer {
    Unit& u; const char* s; uint32_t n; bool limits, ucn = false;
    explicit Lexer(Unit& x, bool lim = false) : u(x), s(x.s.data()), n((uint32_t)x.s.size()), limits(lim) {}
    void error(uint32_t at, std::string m) { if (u.err.size() < 50) u.err.push_back({at, std::move(m)}); u.broken = true; }
    void run() {
        u.names.init(u.base ? &u.base->names : nullptr, n); if (u.base) u.pack = u.base->pack;
        if (!u.base) for (const Kw& k : KWS) u.names.get(k.s, (uint32_t)strlen(k.s));       // the keywords have the first numbers
        const uint32_t nkw = sizeof KWS / sizeof KWS[0];
        std::vector<Tok>& t = u.tok; t.reserve(n / 4 + 16);
        t.push_back({0, 0, 0, BAD});       // number 0 is no token: `v` of a bracket without a partner
        std::vector<uint32_t> st; uint32_t i = 0;
        bool bol = true, said = false;
        while (i < n) {
            const unsigned char c = (unsigned char)s[i]; const uint8_t cl = CT.c[c];
            if (cl == 4) { if (c == '\n') bol = true; i++; continue; }
            if (c == 0) { i++; continue; }
            const uint32_t b = i;
            if (cl == 1) {
                do i++; while (i < n && (CT.c[(unsigned char)s[i]] & 3));
                if (i < n && (s[i] == '"' || s[i] == '\'') && i - b <= 2) {       // L"..." u"..." U'...' u8"..."
                    const std::string_view p(s + b, i - b);
                    if (p == "L" || p == "u" || p == "U" || p == "u8") {
                        literal(b, i, bol); bol = false; continue; }
                }
                const uint32_t id = u.names.get(s + b, i - b);
                if (i - b == 7 && s[b] == '_' && memcmp(s + b, "_Pragma", 7) == 0) { pragma_op(i); continue; }
                t.push_back({b, i - b, id, id < nkw ? KWS[id].k : (uint8_t)ID}); bol = false; continue;
            }
            if (cl == 2 || (c == '.' && i + 1 < n && CT.c[(unsigned char)s[i + 1]] == 2)) {
                for (i++; i < n; i++) {
                    const char d = s[i];
                    if ((d == '+' || d == '-') && strchr("eEpP", s[i - 1])) continue;
                    if (d == '\'' && i + 1 < n && (CT.c[(unsigned char)s[i + 1]] & 3)) continue;       // 1'000
                    if (!(CT.c[(unsigned char)d] & 3) && d != '.') break;
                }
                t.push_back({b, i - b, 0, NUM}); bol = false; continue;
            }
            if (c == '"' || c == '\'') { literal(b, i, bol); bol = false; continue; }
            if (c == '/' && i + 1 < n && s[i + 1] == '/') { while (i < n && s[i] != '\n') i++; continue; }
            if (c == '/' && i + 1 < n && s[i + 1] == '*') { const size_t e = u.s.find("*/", i + 2); i = e == u.s.npos ? n : (uint32_t)e + 2; continue; }
            if (c == '#' && (bol || directive(i))) {
                { uint32_t e = i; while (e < n && s[e] != '\n') e++; if (std::string_view(s + i, e - i).find("pack") != std::string_view::npos) u.pack = true; }
                while (i < n && s[i] != '\n') i += s[i] == '\\' && i + 1 < n ? 2 : 1; continue; }
            if (c == '\\' && i + 1 < n && (s[i + 1] == '\n' || s[i + 1] == '\r')) { i += 2; continue; }
            bol = false;
            uint8_t k = BAD; uint32_t l = 1;
            const char d = i + 1 < n ? s[i + 1] : 0, e = i + 2 < n ? s[i + 2] : 0;
            switch (c) {
                case '(': k = LP; break; case ')': k = RP; break; case '[': k = LB; break; case ']': k = RB; break; case '{': k = LC; break; case '}': k = RC; break;
                case ';': k = SEMI; break; case ',': k = COMMA; break; case '?': k = QUEST; break; case '~': k = TILDE; break;
                case ':': if (d == '>') k = RB, l = 2; else k = COLON; break;
                case '.': if (d == '.' && e == '.') k = ELLIPSIS, l = 3; else k = DOT; break;
                case '+': if (d == '+') k = INC, l = 2; else if (d == '=') k = AADD, l = 2; else k = PLUS; break;
                case '-': if (d == '-') k = DEC, l = 2; else if (d == '=') k = ASUB, l = 2; else if (d == '>') k = ARROW, l = 2; else k = MINUS; break;
                case '*': if (d == '=') k = AMUL, l = 2; else k = STAR; break;
                case '/': if (d == '=') k = ADIV, l = 2; else k = SLASH; break;
                case '%': if (d == '=') k = AMOD, l = 2; else if (d == '>') k = RC, l = 2; else k = PCT; break;
                case '^': if (d == '=') k = AXOR, l = 2; else k = CARET; break;
                case '!': if (d == '=') k = NE, l = 2; else k = BANG; break;
                case '=': if (d == '=') k = EQ, l = 2; else k = ASSIGN; break;
                case '&': if (d == '&') k = ANDAND, l = 2; else if (d == '=') k = AAND, l = 2; else k = AMP; break;
                case '|': if (d == '|') k = OROR, l = 2; else if (d == '=') k = AOR, l = 2; else k = PIPE; break;
                case '<': if (d == '<') { if (e == '=') k = ASHL, l = 3; else k = SHL, l = 2; } else if (d == '=') k = LE, l = 2; else if (d == ':') k = LB, l = 2; else if (d == '%') k = LC, l = 2; else k = LT; break;
                case '>': if (d == '>') { if (e == '=') k = ASHR, l = 3; else k = SHR, l = 2; } else if (d == '=') k = GE, l = 2; else k = GT; break;
                default: break;
            }
            const uint32_t me = (uint32_t)t.size();
            uint32_t v = 0;
            if (k == LP || k == LB || k == LC) st.push_back(me);
            else if (k == RP || k == RB || k == RC) {
                if (st.empty() || t[st.back()].k != k - 1) u.broken = true;
                else { v = st.back(); t[v].v = me; st.pop_back(); }
            }
            t.push_back({b, l, v, k}); i += l;
        }
        if (!st.empty()) u.broken = true;
        t.push_back({n, 0, 0, END}); u.ntok = (uint32_t)t.size();
    }
    bool directive(uint32_t i) const { i++; while (i < n && (s[i] == ' ' || s[i] == '\t')) i++; return i + 6 <= n && memcmp(s + i, "pragma", 6) == 0; }
    void pragma_op(uint32_t& i) {       // _Pragma("...")
        uint32_t j = i; while (j < n && CT.c[(unsigned char)s[j]] == 4) j++;
        if (j >= n || s[j] != '(') return;
        for (j++; j < n && s[j] != ')' && s[j] != '\n'; j++) if (s[j] == '"') { for (j++; j < n && s[j] != '"' && s[j] != '\n'; j++) if (s[j] == '\\') j++; }
        if (j < n && s[j] == ')') { if (std::string_view(s + i, j - i).find("pack") != std::string_view::npos) u.pack = true; i = j + 1; }
    }
    void literal(uint32_t b, uint32_t& i, bool) {
        const char q = s[i]; const uint32_t o = i; i++;
        while (i < n && s[i] != q && s[i] != '\n') i += s[i] == '\\' && i + 1 < n ? 2 : 1;
        if (i > n) i = n;
        if (limits && i + 1 < n && s[i] == '\n' && i > o + 2 && s[i - 1] == '\\' && s[i - 2] == '\\') { error(b, "gpucc does not join lines where two backslashes stand at the end of a line in a string (a limit of gpucc, no error of the program)"); u.tok.push_back({b, i - b, 0, (uint8_t)(q == '"' ? STR : CHR)}); return; }
        if (i >= n || s[i] != q) { error(b, std::string("the closing ") + q + " of this " + (q == '"' ? "string" : "character constant") + " is missing"); u.tok.push_back({b, i - b, 0, (uint8_t)(q == '"' ? STR : CHR)}); return; }
        i++;
        if (limits) for (uint32_t k = o + 1; k + 1 < i; k++) if (s[k] == '\\') { if ((s[k + 1] == 'u' || s[k + 1] == 'U') && !ucn) { ucn = true; u.err.push_back({b, std::string("gpucc does not know this \\") + s[k + 1] + "... (a limit of gpucc, no error of the program)"}); } k++; }
        if (q == '\'' && i - o == 2) error(b, "a character constant without a character");
        u.tok.push_back({b, i - b, 0, (uint8_t)(q == '"' ? STR : CHR)});
    }
};

// What a number literal is. false: it is none
struct NumVal { T t = &T_INT; bool known = false; int64_t v = 0; };
inline bool number(std::string_view raw, NumVal& r) {
    std::string tmp; std::string_view s = raw;
    if (raw.find('\'') != raw.npos) { for (char c : raw) if (c != '\'') tmp += c; s = tmp; }
    size_t i = 0; int base = 10;
    if (s.size() > 1 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) base = 16, i = 2; else if (s.size() > 1 && s[0] == '0' && (s[1] == 'b' || s[1] == 'B')) base = 2, i = 2;
    auto dig = [&](char c) { return c >= '0' && c <= '9' ? c - '0' : base == 16 && ((c | 32) >= 'a' && (c | 32) <= 'f') ? (c | 32) - 'a' + 10 : -1; };
    const size_t b = i; unsigned __int128 v = 0; bool over = false, big = false; size_t nd = 0;
    for (; i < s.size() && dig(s[i]) >= 0; i++, nd++) { big |= dig(s[i]) >= 8; v = v * (unsigned)base + (unsigned)dig(s[i]); over |= (v >> 64) != 0; if (over) v &= ~0ull; }
    const bool flt = i < s.size() && (s[i] == '.' || (base == 10 && (s[i] | 32) == 'e') || (base == 16 && (s[i] | 32) == 'p'));
    std::string suf;
    if (flt) {
        if (base == 2) return false;
        if (s[i] == '.') for (i++; i < s.size() && dig(s[i]) >= 0; i++) nd++;
        if (!nd) return false;
        const bool ex = i < s.size() && (s[i] | 32) == (base == 16 ? 'p' : 'e');
        if (base == 16 && !ex) return false;
        if (ex) { i++; if (i < s.size() && (s[i] == '+' || s[i] == '-')) i++; const size_t e = i; while (i < s.size() && s[i] >= '0' && s[i] <= '9') i++; if (i == e) return false; }
        for (; i < s.size(); i++) suf += (char)(s[i] | 32);
        bool im = false; for (size_t p; (p = suf.find_first_of("ij")) != suf.npos;) { if (im) return false; im = true; suf.erase(p, 1); }
        r.t = suf.empty() || suf == "d" || suf == "f64" || suf == "f32x" ? &T_DOUBLE : suf == "f" || suf == "f32" ? &T_FLOAT : suf == "l" || suf == "w" || suf == "f64x" ? &T_LDBL : suf == "q" || suf == "f128" ? &T_F128 : suf == "f16" || suf == "bf16" ? &T_F16 : suf == "df" || suf == "dd" || suf == "dl" || suf == "d64x" ? &T_UNK : nullptr;
        if (im && r.t) r.t = &T_CPLX;
        return r.t != nullptr;
    }
    if (!nd) return false;
    if (base == 10 && s[b] == '0' && nd > 1) { if (big) return false; v = 0; over = false; for (size_t q = b; q < b + nd; q++) { v = v * 8 + (unsigned)(s[q] - '0'); over |= (v >> 64) != 0; } base = 8; }
    if (base == 2) { for (size_t q = b; q < b + nd; q++) if (s[q] > '1') return false; }
    for (; i < s.size(); i++) suf += (char)(s[i] == 'L' || s[i] == 'l' ? 'l' : (s[i] | 32));
    bool im = false; for (size_t p; (p = suf.find_first_of("ij")) != suf.npos;) { if (im) return false; im = true; suf.erase(p, 1); }
    bool un = false; int l = 0;
    if (suf == "wb" || suf == "uwb" || suf == "wbu") { r.t = &T_UNK; return true; }
    if (suf == "u") un = true; else if (suf == "l") l = 1; else if (suf == "ll") l = 2; else if (suf == "ul" || suf == "lu") un = true, l = 1; else if (suf == "ull" || suf == "llu") un = true, l = 2; else if (!suf.empty()) return false;
    if (im) { r.t = &T_CPLX; return true; }
    if (over) { r.t = &T_UNK; return true; }
    const uint64_t x = (uint64_t)v; const bool any = base != 10;       // other bases also take the unsigned types
    if (!l && !un && x <= 0x7fffffffu) r.t = &T_INT;
    else if (!l && (un || any) && x <= 0xffffffffu) r.t = &T_UINT;
    else if (l < 2 && !un && x <= 0x7fffffffffffffffull) r.t = &T_LONG;
    else if (l < 2 && (un || any)) r.t = &T_ULONG;
    else if (l == 2 && !un && x <= 0x7fffffffffffffffull) r.t = &T_LLONG;
    else if (l == 2) r.t = &T_ULLONG;
    else r.t = &T_I128;
    r.known = r.t->sz <= 8; r.v = (int64_t)x; return true;
}

// ---- parser ----
class Parser {
public:
    Parser(Unit& unit, const Options& opt, Arena& arena, std::vector<Diag>& errors) : u(unit), o(opt), mem(arena), err(errors), t(unit.tok.data()) {
        loc.assign(u.names.size(), nullptr); ltag.assign(u.names.size(), nullptr);
    }
    std::map<std::string, uint32_t> gave_up, unknown; std::vector<std::pair<uint32_t, uint32_t>> arms;

    void file() {       // declarations at file scope; bodies are noted, or read at once when brackets do not match
        u.ord.assign(u.names.size(), nullptr); u.tag.assign(u.names.size(), nullptr);
        glimit = UINT32_MAX; go(1);
        while (k != END) {
            const uint32_t b = i;
            try { external(); }
            catch (const Syn&) { if (u.broken) return; recover(b); }
            catch (const Pass& p) { gave_up[p.why]++; if (u.broken) { u.err.clear(); return; } recover(b); }
            unwind(0);
        }
        if (on(3)) for (Sym* y : u.ord) if (y && y->k == Sym::VAR && y->t && y->sto != S_EXTERN && y->pos && y->t->k == REC && !real(y->t->r)->def) { bool ext = false; for (const Sym* z = y; z; z = z->prev) ext |= z->sto == S_EXTERN; if (!ext) error(t[y->pos].off, nm(y->id) + " has the type " + qn(y->t) + ", which is not defined in this file"); }
        if (u.broken && err.empty() && u.err.empty()) error(i > 1 ? t[i - 1].off : 0, "the brackets in this file do not match");
    }
    void body(const Body& b) {
        glimit = b.at; go(b.at);
        try { function(b.par, b.fn, b.name); }
        catch (const Syn&) {} catch (const Pass& p) { gave_up[p.why]++; }
        unwind(0); fs.clear();
    }

private:
    Unit& u; const Options& o; Arena& mem; std::vector<Diag>& err; const Tok* t;
    uint32_t i = 0; uint8_t k = END; uint32_t glimit = UINT32_MAX;
    std::vector<Sym*> loc, ltag; struct Undo { uint32_t id; bool tag; Sym* old; Sym* s; }; std::vector<Undo> undo; uint32_t depth = 0;
    struct Case { int64_t a, b; };
    struct Switch { T t; std::vector<Case> c; bool def = false; };
    struct Fn { std::vector<Switch> sws; T ret = nullptr; int loop = 0, sw = 0, hdr = 0; bool local_labels = false; std::unordered_map<uint32_t, uint32_t> labels; std::vector<std::pair<uint32_t, uint32_t>> gotos; uint32_t name = NONE; };
    std::vector<Fn> fs;

    // -- errors --
    void error(uint32_t at, std::string m) { err.push_back({at, std::move(m)}); }
    [[noreturn]] void syn(const std::string& m) { syn_at(i, m); }
    [[noreturn]] void syn_at(uint32_t q, const std::string& m) {
        // a reserved word this parser does not know may be an extension: not an error
        for (uint32_t j = q > 2 ? q - 1 : 1; j <= q && t[j].k != END; j++) if (is_reserved(j)) throw Pass{"an unknown reserved word: " + tx(j)};
        error(t[q].k == END && q > 1 ? t[q - 1].off + t[q - 1].len - 1 : t[q].off, m); throw Syn{};
    }
    void soft(const char* why) { gave_up[why]++; }
    std::string tx(uint32_t q) const { return t[q].k == END ? std::string("the end of the file") : quoted(u.s.substr(t[q].off, t[q].len)); }
    std::string nm(uint32_t id) const { return "'" + std::string(u.names.str(id)) + "'"; }
    // `;` is missing: say so behind what should have ended there
    void need(uint8_t want, const char* what) {
        if (k == want) { go(i + 1); return; }
        missing(what);
    }
    [[noreturn]] void missing(const std::string& what) {
        if (k == END && !fs.empty()) syn("the file ends inside the function" + (fs[0].name != NONE ? " " + nm(fs[0].name) : std::string()) + ": a '}' is missing");
        syn_prev(what + " expected before " + tx(i));
    }
    [[noreturn]] void syn_prev(const std::string& m) {       // at the end of the token in front, where the missing one belongs
        for (uint32_t j = i > 2 ? i - 1 : 1; j <= i && t[j].k != END; j++) if (is_reserved(j)) throw Pass{"an unknown reserved word: " + tx(j)};
        error(i > 1 ? t[i - 1].off + t[i - 1].len - 1 : t[i].off, m); throw Syn{};
    }
    void recover(uint32_t b) {       // behind the declaration that begins at b (the brackets match): its `;`, or its body
        uint32_t j = b; bool br = false;
        for (; t[j].k != END; j++) {
            const uint8_t c = t[j].k;
            if (c == LC) { j = t[j].v; br = true; const uint8_t a = t[j + 1].k; if (a != SEMI && a != COMMA && a != ID && a != STAR && a != ASSIGN && a != K_ATTR && a != LB) { j++; break; } if (a == ID && j + 1 > i) { j++; break; } continue; }
            if (c == LP || c == LB) { j = t[j].v; continue; }
            if (c == SEMI) { j++; break; }
            if (c == RC) { j++; break; }
        }
        (void)br; if (j <= b) j = b + 1;
        fs.clear(); go(j);
    }

    // -- tokens --
    void go(uint32_t j) { i = j; k = kind(j); }
    void adv() { go(i + 1); }
    uint8_t kind(uint32_t j) const { const Tok& x = t[j]; return x.k > BAD && KWS[x.v].soft && find(x.v) ? (uint8_t)ID : x.k; }
    bool name_at(uint32_t j) const { return t[j].k == ID || (t[j].k > BAD && KWS[t[j].v].soft); }
    bool eat(uint8_t w) { if (k != w) return false; adv(); return true; }
    bool to_partner() { if (!t[i].v) return false; go(t[i].v); return true; }       // from an opening bracket to its partner

    // -- names --
    Sym* find(uint32_t id) const { if (Sym* s = loc[id]) return s; return visible(u.find_ord(id)); }
    Sym* find_tag(uint32_t id) const { if (Sym* s = ltag[id]) return s; return visible(u.find_tag(id)); }
    Sym* visible(Sym* s) const { while (s && s->pos > glimit) s = s->prev; return s; }       // (the base's positions are another text's: set to 0 when it is finished)
    Sym* declare(Sym s0, bool tag = false) {
        Sym* s = mem.make<Sym>(); *s = s0; s->depth = depth; s->pos = i;
        if (!depth) { std::vector<Sym*>& g = tag ? u.tag : u.ord; s->global = true; s->prev = tag ? u.find_tag(s->id) : u.find_ord(s->id); g[s->id] = s; return s; }
        put(s, tag); return s;
    }
    void put(Sym* s, bool tag) { Sym*& p = tag ? ltag[s->id] : loc[s->id]; undo.push_back({s->id, tag, p, s}); p = s; }
    std::vector<size_t> marks;
    void open() { marks.push_back(undo.size()); depth++; }
    void close() { const size_t m = marks.back(); marks.pop_back(); depth--; while (undo.size() > m) { const Undo& x = undo.back(); (x.tag ? ltag : loc)[x.id] = x.old; undo.pop_back(); } }
    void unwind(uint32_t d) { while (depth > d) close(); }

    // -- types --
    T ptr(T b) { Ty* p = mem.make<Ty>(); p->k = PTR; p->sz = 8; p->b = b; return p; }
    T arr(T b, int64_t n) { Ty* p = mem.make<Ty>(); p->k = ARR; p->b = b; p->n = n; return p; }
    T qual(T b, uint8_t q) {
        if (b->k == ARR && q) { T e = qual(b->b, q); if (e == b->b) return b; Ty* p = mem.make<Ty>(); *p = *b; p->b = e; return p; }
        if (!q || (b->q | q) == b->q || b->k == UNK) return b; Ty* p = mem.make<Ty>(); *p = *b; p->q |= q; return p;
    }
    T unq(T b) { if (!b->q) return b; Ty* p = mem.make<Ty>(); *p = *b; p->q = 0; return p; }
    T rec(Rec* r) { Ty* p = mem.make<Ty>(); if (r->kind == 2) { *p = T_UINT; p->r = r; } else { p->k = REC; p->r = r; } return p; }
    const Rec* real(const Rec* r) const { if (r && !r->def && !u.done.empty()) { auto it = u.done.find(r); if (it != u.done.end()) return it->second; } return r; }
    static bool type_word(uint8_t c) {
        switch (c) {
            case K_BOOL: case K_CHAR: case K_COMPLEX: case K_DOUBLE: case K_FLOAT: case K_INT: case K_LONG: case K_SHORT: case K_SIGNED: case K_UNSIGNED: case K_VOID: case K_INT128:
            case K_FLT32: case K_FLT64: case K_FLT16: case K_FLT128: case K_FLT80: case K_DEC: case K_BITINT: case K_VALIST: case K_I128: case K_U128: case K_AUTOTYPE: case K_STRUCT: case K_UNION: case K_ENUM: case K_TYPEOF: return true;
            default: return false;
        }
    }
    static bool spec_word(uint8_t c) {       // may begin a declaration and is no type
        switch (c) {
            case K_AUTO: case K_CONST: case K_EXTERN: case K_INLINE: case K_REGISTER: case K_RESTRICT: case K_STATIC: case K_TYPEDEF: case K_VOLATILE: case K_ALIGNAS: case K_NORETURN: case K_THREAD: case K_ATOMIC: case K_SEG: case K_CONSTEXPR: return true;
            default: return false;
        }
    }
    bool is_typedef(uint32_t j) const { if (t[j].k != ID && !(t[j].k > BAD && KWS[t[j].v].soft)) return false; const Sym* s = find(t[j].v); return s && s->k == Sym::TYPEDEF; }
    // a type begins at token j (in parentheses, sizeof, casts)
    bool type_at(uint32_t j) const {
        uint8_t c = kind(j); while (c == K_EXT) c = kind(++j);
        if (type_word(c) || c == K_ATTR) return true;
        if (spec_word(c)) return c == K_CONST || c == K_VOLATILE || c == K_RESTRICT || c == K_ATOMIC || c == K_ALIGNAS || c == K_SEG || c == K_STATIC || c == K_REGISTER || c == K_CONSTEXPR || c == K_THREAD;
        return c == ID && is_typedef(j);
    }

    // -- attributes, asm --
    struct Attr { bool packed = false, aligned = false, vec = false, mode = false, other_type = false, unused_ = false; };
    bool c23_attr() const { return k == LB && t[i + 1].k == LB && (t[i + 2].k == RB || t[i + 2].k == ID || t[i + 2].k > BAD); }       // [[...]]
    void attrs(Attr& a) {
        for (;;) {
            if (k == K_ATTR) {
                adv(); if (k != LP) missing("'('"); const uint32_t p = i;
                adv(); if (k != LP) missing("'('"); const uint32_t w = i; attr_words(i + 1, a); adv();
                for (;; adv()) {       // word, word(...), nothing between two commas
                    if (k != COMMA && k != RP) { if (k != ID && k < K_AUTO) missing("')'"); adv(); if (k == LP) skip_brackets(i); }
                    if (k != COMMA) break;
                }
                if (k != RP) missing("',' or ')'");
                if (t[w].v && t[w].v != i) missing("')'");
                adv(); need(RP, "')'"); (void)p;
            } else if (c23_attr()) { const uint32_t p = i; attr_words(i + 2, a); skip_brackets(p); }
            else return;
        }
    }
    void attr_words(uint32_t j, Attr& a) {
        int d = 0;
        for (; t[j].k != END && t[j].k != SEMI && d >= 0; j++) {
            const uint8_t c = t[j].k; if (c == LP || c == LB) d++; else if (c == RP || c == RB) d--;
            if (d || c != ID) continue;
            std::string_view w = u.names.str(t[j].v); if (w.size() > 4 && w[0] == '_' && w[1] == '_') w = w.substr(2, w.size() - 4);
            if (w == "packed") a.packed = true; else if (w == "aligned" || w == "warn_if_not_aligned") a.aligned = true; else if (w == "vector_size" || w == "ext_vector_type") a.vec = true;
            else if (w == "mode") a.mode = true; else if (w == "transparent_union" || w == "ms_struct" || w == "gcc_struct" || w == "scalar_storage_order" || w == "hardbool") a.other_type = true;
        }
    }
    void skip_brackets(uint32_t p) {       // to behind the bracket that closes the one at p
        if (t[p].v) { go(t[p].v + 1); return; }
        int d = 0; uint32_t j = p;
        for (;; j++) {
            const uint8_t c = t[j].k;
            if (c == LP || c == LB) d++; else if (c == RP || c == RB) { if (--d == 0) { go(j + 1); return; } }
            if (c == END || c == SEMI || c == LC || c == RC) { go(j); missing(t[p].k == LP ? "')'" : "']'"); }
        }
    }
    void strings(const char* what) { if (k != STR) missing(what); while (k == STR) adv(); }
    void asm_string() {       // "..." or, since gcc 15, a constant expression in parentheses
        if (k == LP) { adv(); cond(); need(RP, "')'"); return; }
        strings("a string");
    }
    void asm_stmt() {         // behind `asm`
        while (k == K_VOLATILE || k == K_GOTO || k == K_INLINE || k == K_CONST) adv();
        need(LP, "'('"); asm_string();
        for (int part = 0; k == COLON; part++) {
            adv();
            if (k == COLON || k == RP) continue;
            if (part > 3) syn("unexpected " + tx(i) + " in asm");
            for (;;) {
                if (part < 2) {
                    if (eat(LB)) { if (!name_at(i) && k < K_AUTO) missing("a name"); adv(); need(RB, "']'"); }
                    asm_string(); need(LP, "'('"); expr(); need(RP, "')'");
                } else if (part == 2) asm_string();
                else { if (!name_at(i)) missing("a label"); label_use(t[i].v, i); adv(); }
                if (!eat(COMMA)) break;
            }
        }
        need(RP, "')'");
    }

    // -- declaration specifiers --
    struct Spec { T t = nullptr; uint8_t sto = S_NONE, q = 0; bool any = false, type = false, autot = false, inl = false, thread = false, cexpr = false, tagdef = false, tagged = false; Attr a; uint32_t at = 0; };
    enum Where : uint8_t { AT_FILE, AT_BLOCK, AT_MEMBER, AT_PARAM, AT_TYPE };
    Spec specs(Where w) {
        Spec s; s.at = i; int nshort = 0, nlong = 0, nsign = 0, nuns = 0, base = 0; bool cplx = false;      // base: word of the basic type
        auto two = [&]() { if (s.tagdef) missing("';'"); syn("two types in one declaration: " + tx(i) + " does not go with what stands in front of it"); };
        for (;; s.any = true) {
            switch (k) {
                case K_TYPEDEF: case K_EXTERN: case K_STATIC: case K_AUTO: case K_REGISTER: {
                    const uint8_t n = k == K_TYPEDEF ? S_TYPEDEF : k == K_EXTERN ? S_EXTERN : k == K_STATIC ? S_STATIC : k == K_AUTO ? S_AUTO : S_REGISTER;
                    if (w == AT_MEMBER) syn(tx(i) + " does not belong in a structure");
                    if ((w == AT_PARAM || w == AT_TYPE) && n != S_REGISTER && n != S_AUTO && n != S_STATIC) syn(tx(i) + " does not belong here");
                    if (s.sto && !(s.sto == S_AUTO || n == S_AUTO)) syn(tx(i) + " does not go with the storage class in front of it");
                    if (n == S_AUTO && s.sto) { adv(); continue; }
                    s.sto = n; adv(); continue;
                }
                case K_INLINE: case K_NORETURN: s.inl = true; adv(); continue;
                case K_THREAD: s.thread = true; adv(); continue;
                case K_CONSTEXPR: s.q |= Q_CONST; s.cexpr = true; adv(); continue;
                case K_CONST: s.q |= Q_CONST; adv(); continue;
                case K_VOLATILE: s.q |= Q_VOL; adv(); continue;
                case K_RESTRICT:       // (in C89 a name like any other)
                    if (KWS[t[i].v].soft && s.type && (t[i + 1].k == LP || t[i + 1].k == COMMA || t[i + 1].k == SEMI || t[i + 1].k == ASSIGN)) break;
                    s.q |= Q_RESTR; adv(); continue;
                case K_SEG: case K_EXT: adv(); continue;
                case K_ATTR: attrs(s.a); continue;
                case LB: if (c23_attr() && (w != AT_TYPE || !s.any)) { attrs(s.a); continue; } break;
                case K_ALIGNAS: { adv(); need(LP, "'('"); if (type_at(i)) type_name(); else cond(); need(RP, "')'"); s.a.aligned = true; continue; }
                case K_ATOMIC:
                    if (t[i + 1].k == LP) { if (s.type) two(); adv(); adv(); T x = type_name(); need(RP, "')'"); s.t = qual(x, Q_ATOMIC); s.type = true; continue; }
                    s.q |= Q_ATOMIC; adv(); continue;
                case K_SHORT: if (s.t || nlong || nshort) two(); nshort++; s.type = true; adv(); continue;
                case K_LONG: if (s.t || nshort || nlong == 2 || (base && base != K_INT && base != K_DOUBLE) || (base == K_DOUBLE && nlong)) two(); nlong++; s.type = true; adv(); continue;
                case K_SIGNED: if (s.t || nuns || nsign || base == K_DOUBLE || base == K_FLOAT || base == K_VOID || base == K_BOOL) two(); nsign++; s.type = true; adv(); continue;
                case K_UNSIGNED: if (s.t || nsign || nuns || base == K_DOUBLE || base == K_FLOAT || base == K_VOID || base == K_BOOL) two(); nuns++; s.type = true; adv(); continue;
                case K_COMPLEX: if (s.t) two(); cplx = true; s.type = true; adv(); continue;
                case K_BOOL: case K_CHAR: case K_DOUBLE: case K_FLOAT: case K_INT: case K_VOID: case K_INT128:
                case K_FLT32: case K_FLT64: case K_FLT16: case K_FLT128: case K_FLT80: case K_DEC:
                    if (KWS[t[i].v].soft && (s.t || base || nshort || nlong || nsign || nuns)) break;
                    if (s.t || base || (nshort && k != K_INT) || (nlong && k != K_INT && !(k == K_DOUBLE && nlong == 1)) || ((nsign || nuns) && k != K_CHAR && k != K_INT && k != K_INT128)) two();
                    base = k; s.type = true; adv(); continue;
                case K_BITINT: if (s.t || base) two(); adv(); need(LP, "'('"); cond(); need(RP, "')'"); base = K_BITINT; s.type = true; continue;
                case K_VALIST: case K_I128: case K_U128:
                    if (s.type) { if (k != K_VALIST) break; two(); }
                    s.t = k == K_I128 ? &T_I128 : k == K_U128 ? &T_U128 : &T_UNK; s.type = true; adv(); continue;
                case K_AUTOTYPE: if (s.type) two(); s.autot = s.type = true; s.t = &T_UNK; adv(); continue;
                case K_TYPEOF: {
                    if (KWS[t[i].v].soft && s.type) break;
                    if (s.type) two();
                    const std::string_view w0 = u.names.str(t[i].v); adv(); need(LP, "'('"); T x = type_at(i) ? type_name() : raw_type(expr()); need(RP, "')'");
                    s.t = w0.find("unqual") != w0.npos ? unq(x) : x; s.type = true; continue;
                }
                case K_STRUCT: case K_UNION: case K_ENUM: if (s.type) two(); s.t = tag_spec(s); s.type = true; continue;
                case ID: {
                    if (s.type || s.autot) break;
                    const Sym* y = find(t[i].v);
                    if (y && y->k == Sym::TYPEDEF) { s.t = y->t; s.type = true; adv(); continue; }
                    // a name that is no type where one has to stand, for what follows is a name as well
                    if (y && !(w == AT_FILE)) break;
                    if (y && y->k != Sym::TYPEDEF && !name_at(i + 1)) break;
                    if (w != AT_TYPE && (name_at(i + 1) || (t[i + 1].k == STAR && (w == AT_MEMBER || w == AT_PARAM || s.any)))) {
                        if (is_reserved(i)) throw Pass{"an unknown reserved word: " + tx(is_reserved(i) ? i : i + 1)};
                        syn("unknown type name " + tx(i));
                    }
                    if (w == AT_MEMBER) syn("unknown type name " + tx(i));
                    break;
                }
                default: break;
            }
            break;
        }
        if (!s.t && s.type) {
            if (cplx) s.t = &T_CPLX;
            else switch (base) {
                case K_VOID: s.t = &T_VOID; break; case K_BOOL: s.t = &T_BOOL; break;
                case K_CHAR: s.t = nuns ? &T_UCHAR : nsign ? &T_SCHAR : &T_CHAR; break;
                case K_FLOAT: case K_FLT32: s.t = &T_FLOAT; break; case K_DOUBLE: s.t = nlong ? &T_LDBL : &T_DOUBLE; break;
                case K_FLT64: s.t = &T_DOUBLE; break; case K_FLT16: s.t = &T_F16; break; case K_FLT80: s.t = &T_LDBL; break; case K_FLT128: s.t = &T_F128; break;
                case K_INT128: s.t = nuns ? &T_U128 : &T_I128; break; case K_DEC: case K_BITINT: s.t = &T_UNK; soft("a type without arithmetic here (_BitInt, _Decimal)"); break;
                default: s.t = nshort ? (nuns ? &T_USHORT : &T_SHORT) : nlong == 2 ? (nuns ? &T_ULLONG : &T_LLONG) : nlong ? (nuns ? &T_ULONG : &T_LONG) : nuns ? &T_UINT : &T_INT; break;
            }
        }
        if (s.t) { s.t = odd_type(qual(s.t, s.q), s.a); }
        return s;
    }
    // a word kept for compilers that this one does not know
    bool is_reserved(uint32_t j) const { return t[j].k == ID && t[j].len > 2 && u.s[t[j].off] == '_' && u.s[t[j].off + 1] == '_' && !find(t[j].v) && u.names.str(t[j].v).substr(0, 10) != "__builtin_"; }
    T odd_type(T x, const Attr& a) { if (a.other_type && x->k == REC) return &T_UNK; if (a.vec || a.mode) { soft("attribute vector_size or mode"); return &T_UNK; } if (a.aligned || a.packed) { Ty* p = mem.make<Ty>(); *p = *x; p->al = true; return p; } return x; }

    T tag_spec(Spec& s) {
        const uint8_t w = k; const uint8_t kd = w == K_STRUCT ? 0 : w == K_UNION ? 1 : 2; adv(); Attr a; attrs(a);
        uint32_t id = NONE, idt = i; if (name_at(i)) { id = t[i].v; adv(); }
        T under = nullptr;
        if (kd == 2 && k == COLON && (t[i + 1].k > BAD || t[i + 1].k == ID) && (type_at(i + 1))) { adv(); Spec b = specs(AT_TYPE); under = b.t; }
        s.tagged = true;
        if (k != LC) {
            if (id == NONE) missing(kd == 2 ? "a name or '{'" : "a name or '{'");
            Sym* y = find_tag(id);
            if (y && k == SEMI && y->depth < depth && !s.any) y = nullptr;       // `struct s;` in a block: a new one
            if (on(3) && y && y->r->kind != kd && y->depth == depth) error(t[idt].off, nm(id) + " is already the name of another kind of structure or enumeration");
            if (!y) { Sym n; n.k = Sym::TAG; n.id = id; n.r = mem.make<Rec>(); n.r->tag = id; n.r->kind = kd; n.r->at = t[idt].off; if (under) n.r->def = n.r->packed = true; y = declare(n, true); }
            return y->r->kind == 2 && (!y->r->def || under || real(y->r)->vague || real(y->r)->packed) ? &T_UNK : rec(y->r);
        }
        // a definition
        s.tagdef = true;
        Rec* r = nullptr; const Rec* old = nullptr;
        if (id != NONE) {
            Sym* y = find_tag(id);
            if (y && y->depth == depth && y->r->kind == kd && !real(y->r)->def) {
                if (!depth && u.base && u.base->find_tag(id) && u.base->find_tag(id)->r == y->r) { r = mem.make<Rec>(); r->tag = id; r->kind = kd; u.done[y->r] = r; Sym n; n.k = Sym::TAG; n.id = id; n.r = r; declare(n, true); }
                else r = y->r;
            } else {
                if (on(3) && y && y->depth == depth && y->r->kind != kd) error(t[idt].off, nm(id) + " is already the name of another kind of structure or enumeration");
                if (y && y->depth == depth && y->r->kind == kd && kd != 2) old = real(y->r);
                Sym n; n.k = Sym::TAG; n.id = id; n.r = mem.make<Rec>(); n.r->tag = id; n.r->kind = kd; declare(n, true); r = n.r; }
        } else { r = mem.make<Rec>(); r->kind = kd; }
        recs.push_back(r); r->at = t[idt].off;
        adv();
        if (kd == 2) {
            int64_t next = 0; bool known = true; std::vector<Sym*> all;
            while (k != RC) {
                if (!name_at(i)) missing("a name of the enumeration");
                const uint32_t q = i; Sym n; n.k = Sym::ECONST; n.id = t[i].v; adv(); Attr x; attrs(x);
                if (eat(ASSIGN)) { Ex e = cond(); known = e.known; next = e.v; if (on(3) && (e.t->k == FLT || e.t->k == PTR || e.t->k == ARR || e.t->k == REC || varies(e))) error(t[e.at].off, "the value of " + nm(n.id) + " has to be an integer constant"); }
                n.t = known && next >= INT32_MIN && next <= INT32_MAX ? &T_INT : known && next >= 0 && next <= (int64_t)UINT32_MAX && !under ? &T_UNK : &T_UNK; n.v = next; n.vknown = known;
                if (!known || next < INT32_MIN || next > INT32_MAX) r->vague = true; else if (next < 0) r->neg = true;
                if (on(3)) { const Sym* y = depth ? loc[n.id] : u.find_ord(n.id); if (y && (!depth || y->depth == depth) && !(y->k == Sym::ECONST && id != NONE && (!y->vknown || !known || y->v == n.v))) error(t[q].off, y->k == Sym::ECONST ? "a second value " + nm(n.id) + " of an enumeration" : nm(n.id) + " is already " + word(y) + " here"); }
                all.push_back(declare(n)); next++;
                if (!eat(COMMA)) { if (k != RC) missing("',' or '}'"); }
            }
            if (r->vague || under) for (Sym* y : all) if (y) y->t = &T_UNK;      // (then all of them have the type of the enumeration)
        } else {
            std::vector<Field> f; const bool hb = hidden_bits; hidden_bits = false;
            while (k != RC) member(f);
            r->f = std::move(f); hidden = hidden_bits; hidden_bits = hb;
        }
        adv(); attrs(a); r->def = true; r->any = a.other_type; r->packed = a.packed; r->lay = !a.aligned && !a.other_type && !u.pack;
        if (kd != 2) same_members(r);
        if (on(3) && old) {       // (the same once more is allowed since C23)
            bool other = old->f.size() != r->f.size(); for (size_t x = 0; !other && x < r->f.size(); x++) other = old->f[x].id != r->f[x].id || differ(old->f[x].t, r->f[x].t);
            if (other) error(t[idt].off, "a second, different definition of " + qn(rec(r)));
        }
        if (kd == 2 && (o.short_enums || under || a.mode)) r->packed = true;      // (of an enum: not the usual `int` or `unsigned`)
        return kd == 2 && (r->packed || a.mode || under || r->vague) ? (under ? under : &T_UNK) : rec(r);
    }
    std::deque<Rec*> recs; bool hidden_bits = false, hidden = false;       // bit-fields without a name (they are not in the list)
    void same_members(Rec* r) {       // at the end of a structure: two members of one name
        if (hidden) r->lay = false; hidden = false;
        if (!on(3)) return;
        std::vector<uint32_t> n; bool sure = true; names_of(r, n, sure); std::sort(n.begin(), n.end());
        if (!r->kind) for (size_t x = 0; x + 1 < r->f.size(); x++) if (r->f[x].t->k == ARR && r->f[x].t->n == -1) error(t[i > 1 ? i - 1 : i].off, "the member " + nm(r->f[x].id) + " has no length and is not the last one");
        for (size_t x = 1; x < n.size(); x++) if (n[x] == n[x - 1] && (x < 2 || n[x] != n[x - 2])) error(t[i > 1 ? i - 1 : i].off, "two members " + nm(n[x]) + " in one " + (r->kind ? "union" : "structure"));
    }
    void names_of(const Rec* r, std::vector<uint32_t>& n, bool& sure) const { r = real(r); for (const Field& f : r->f) if (f.id != NONE) n.push_back(f.id); else if (f.t->k == REC) names_of(f.t->r, n, sure); }
    // Certainly no object of this type can exist here: void, a function, a structure that is not defined, an array of these
    void complete(T x, uint32_t at, const std::string& what, bool member_ = false) {
        T e = x; while (e->k == ARR) e = e->b;
        if (e->k == VOID) error(t[at].off, what + " cannot have the type " + qn(x));
        else if (e->k == FUN && (member_ || e != x)) error(t[at].off, what + " cannot be " + (e != x ? "an array of functions" : "a function"));
        else if (e->k == REC && !real(e->r)->def) error(t[at].off, what + " has the type " + qn(e) + ", which is not defined here");
    }
    // Certainly two different types. Qualifiers of the outermost level do not count
    bool differ(T a, T b, bool sign = true) const {
        if (a->k == UNK || b->k == UNK || a->k == VEC || b->k == VEC || a == b) return false;
        if (a->k != b->k) return true;
        switch (a->k) {
            case INT: if (a->r || b->r) return a->r && b->r ? false : a->sz != b->sz && a->sz && b->sz; if (!sign && a->sz == b->sz && a->rank == b->rank && a->rank) return false; return a->rank != b->rank || a->uns != b->uns || a->plain != b->plain;
            case FLT: return a->rank != b->rank;
            case PTR: return ((a->b->q ^ b->b->q) & (Q_CONST | Q_VOL) && a->b->k != ARR && a->b->k != FUN && a->b->k != UNK && b->b->k != UNK) || differ(a->b, b->b);
            case ARR: return (a->n >= 0 && b->n >= 0 && a->n != b->n) || differ(a->b, b->b);
            case FUN: {
                if (differ(a->b, b->b)) return true;
                if (!a->proto || !b->proto) return false;
                if (a->np != b->np || a->var != b->var) return true;
                for (uint32_t x = 0; x < a->np; x++) if (differ(a->par[x], b->par[x])) return true;
                return false;
            }
            case REC: return !same_rec(a->r, b->r);
            default: return false;
        }
    }
    // Size and alignment; false: not known
    bool layout(T x, int64_t& size, int64_t& align) const {
        if (x->al) return false;
        switch (x->k) {
            case INT: case FLT: case PTR: size = align = x->sz; return x->sz != 0 && !(x->r && (x->r->packed || !x->r->def));
            case ARR: { if (x->n < 0) return false; int64_t s; if (!layout(x->b, s, align)) return false; if (s && x->n > (int64_t(1) << 40) / s) return false; size = s * x->n; return true; }
            case REC: {
                const Rec* r = real(x->r); if (!r->def || r->odd || !r->lay) return false;
                int64_t bits = 0, al = 1, most = 0;
                for (const Field& f : r->f) {
                    int64_t s, a; if (f.t->k == ARR && f.t->n == -1) { int64_t d; if (!layout(f.t->b, d, a)) return false; s = 0; } else if (!layout(f.t, s, a)) return false;
                    if (f.bit) { if (r->packed || f.w < 0) return false; if (r->kind) { most = std::max(most, int64_t(f.w)); } else { if (bits / (s * 8) != (bits + f.w - 1) / (s * 8)) bits = (bits + s * 8 - 1) / (s * 8) * (s * 8); bits += f.w; } al = std::max(al, a); continue; }
                    if (r->packed) a = 1;
                    al = std::max(al, a); if (r->kind) most = std::max(most, s * 8); else { bits = (bits + a * 8 - 1) / (a * 8) * (a * 8) + s * 8; if (bits > int64_t(1) << 50) return false; }
                }
                if (r->kind) bits = most; align = al; size = (bits + al * 8 - 1) / (al * 8) * al; return true;
            }
            default: return false;
        }
    }
    void member(std::vector<Field>& f) {
        if (eat(SEMI)) return;
        if (k == K_SASSERT) { static_assertion(); return; }
        Spec s = specs(AT_MEMBER);
        if (!s.any) { if (k == END) missing("'}'"); syn("unexpected " + tx(i) + " in a structure"); }
        if (!s.type) { if (k == ID && !is_reserved(i)) syn("a type is missing in front of " + tx(i)); throw Pass{"a member without a type"}; }
        if (k == SEMI || k == RC) { if (s.t->k == REC) f.push_back({NONE, s.t, false}); else if (s.t->k == UNK) f.push_back({NONE, &T_UNK, false}); if (k == SEMI) adv(); return; }
        for (;;) {
            Attr a = s.a; attrs(a); Decl d; d.t = s.t;
            if (k != COLON) { declarator(d, false); }
            bool bit = false; int16_t width = -1;
            if (eat(COLON)) {
                const uint32_t w = i; Ex e = cond(); bit = true; if (e.known) width = (int16_t)std::min<int64_t>(e.v, 1000);
                if (on(3) && d.t->k != UNK) {
                    if (d.t->k != INT) error(t[w].off, "a bit-field needs an integer type, not " + qn(d.t));
                    else if (e.known && e.v < 0) error(t[w].off, "a bit-field with a negative width");
                    else if (e.known && !e.v && d.id != NONE) error(t[w].off, "the bit-field " + nm(d.id) + " has the width 0");
                    else if (e.known && d.t->sz && !d.t->r && e.v > (d.t->rank ? d.t->sz * 8 : 1)) error(t[w].off, "the bit-field " + (d.id != NONE ? nm(d.id) + " " : std::string()) + "is wider than its type " + qn(d.t));
                }
            } else if (on(3)) complete(d.t, d.at ? d.at : i, "the member " + (d.id != NONE ? nm(d.id) : std::string("without a name")), true);
            Attr b; attrs(b); f.push_back({d.id, odd_type(d.t, b), bit, width});
            if (bit && d.id == NONE) hidden_bits = true;
            if (d.id == NONE) f.pop_back();
            if (!eat(COMMA)) break;
        }
        if (k == RC) return;       // (gcc only warns)
        need(SEMI, "';'");
    }

    // -- declarators --
    struct Decl { uint32_t id = NONE, at = 0; T t = nullptr; bool first = false, kr = false, paren = false; std::vector<Sym*> par; std::vector<uint32_t> names; bool fn = false; };
    // d.t: the type in front; afterwards that of the name. abs: the name may be missing (parameters, type names)
    void declarator(Decl& d, bool abs) {
        for (;;) {
            if (k == STAR || k == CARET) {
                if (k == CARET) break;
                adv(); uint8_t q = 0; Attr a;
                for (;; adv()) { if (k == K_CONST) q |= Q_CONST; else if (k == K_VOLATILE) q |= Q_VOL; else if (k == K_RESTRICT) q |= Q_RESTR; else if (k == K_ATOMIC) q |= Q_ATOMIC; else if (k != K_SEG) { if (k == K_ATTR) { attrs(a); i--; continue; } break; } }
                d.t = qual(ptr(d.t), q); continue;
            }
            if (k == K_ATTR) { Attr a; attrs(a); d.t = odd_type(d.t, a); continue; }
            break;
        }
        Ty* hole = nullptr; Ty* outer = nullptr;
        if (name_at(i) && !(abs && is_typedef(i) && d.id == NONE && false)) { d.id = t[i].v; d.at = i; adv(); }
        else if (k == LP && !(abs && (t[i + 1].k == RP || t[i + 1].k == ELLIPSIS || (type_at(i + 1) && t[i + 1].k != K_ATTR)))) {
            adv(); hole = mem.make<Ty>(); outer = hole; T save = d.t; d.t = hole; declarator(d, abs); need(RP, "')'"); T inner = d.t; d.t = save; d.paren = true;
            suffixes(d, abs); *outer = *d.t; d.t = inner == hole ? d.t : inner; return;
        } else if (!abs) { if (k == SEMI || k == ASSIGN || k == COMMA || k == RP || k == END || k == LC || k == RC) missing("a name"); syn("a name expected before " + tx(i)); }
        suffixes(d, abs);
    }
    void suffixes(Decl& d, bool abs) {
        Attr a0; if (c23_attr()) attrs(a0);
        if (k == LB) {
            d.first = true; adv(); int64_t n = -1; bool varying = false; while (k == K_STATIC || k == K_CONST || k == K_VOLATILE || k == K_RESTRICT || k == K_ATOMIC || k == K_ATTR) { if (k == K_ATTR) { Attr a; attrs(a); } else adv(); }
            if (k == STAR && t[i + 1].k == RB) { adv(); n = -2; }
            else if (k != RB) { Ex e = assign(); n = e.known ? e.v : -2; varying = varies(e); if (e.known && e.v < 0) { if (on(3) && e.t->k == INT && !e.t->uns) error(t[e.at].off, "an array of " + std::to_string(e.v) + " elements"); n = -2; } if (on(3) && (e.t->k == PTR || e.t->k == FLT || e.t->k == REC)) error(t[e.at].off, "the length of an array has to be an integer, not " + qn(e.t)); }
            need(RB, "']'"); suffixes(d, abs); if (on(3) && d.t->k == FUN) error(t[i].off, "an array of functions"); { const bool in = d.t->k == ARR && d.t->vla; Ty* y = mem.make<Ty>(); y->k = ARR; y->b = d.t; y->n = n; y->vla = varying || in; d.t = y; } return;
        }
        if (k == LP) {
            const bool mine = !d.first; d.first = true; adv(); Ty* f = mem.make<Ty>(); f->k = FUN; std::vector<T> p;
            open(); std::vector<Sym*> names; bool kr = false; std::vector<uint32_t> ids; const size_t m = undo.size();
            params(f, p, kr, ids); for (size_t x = m; x < undo.size(); x++) names.push_back(undo[x].s);
            close(); f->np = (uint32_t)p.size(); f->par = mem.arr<T>(p.size()); std::copy(p.begin(), p.end(), f->par);
            if (mine) { d.par = std::move(names); d.names = std::move(ids); d.kr = kr; d.fn = true; }
            need(RP, "')'"); const uint32_t at = i; suffixes(d, abs); if (on(3) && (d.t->k == ARR || d.t->k == FUN)) error(t[at].off, d.t->k == ARR ? "a function cannot return an array" : "a function cannot return a function"); f->b = d.t; d.t = f; return;
        }
    }
    void params(Ty* f, std::vector<T>& p, bool& kr, std::vector<uint32_t>& ids) {
        if (k == RP) { f->proto = o.c23; return; }                                   // ()
        if (k == K_VOID && t[i + 1].k == RP) { adv(); f->proto = true; return; }
        if (k == ELLIPSIS) { adv(); f->proto = f->var = true; return; }
        if (k == ID && !is_typedef(i) && (t[i + 1].k == COMMA || t[i + 1].k == RP)) {       // f(a, b)
            kr = true;
            for (;;) { if (!name_at(i)) missing("a parameter name"); ids.push_back(t[i].v); adv(); if (!eat(COMMA)) break; }
            return;
        }
        f->proto = true;
        for (;;) {
            if (k == ELLIPSIS) { adv(); f->var = true; return; }
            Spec s = specs(AT_PARAM);
            if (!s.any) missing("a parameter");
            Decl d; d.t = s.t ? s.t : &T_INT; if (k != COMMA && k != RP && k != SEMI) declarator(d, true); Attr a; attrs(a); d.t = odd_type(d.t, a);
            T x = d.t; if (x->k == ARR) x = ptr(x->b); else if (x->k == FUN) x = ptr(x);
            if (on(3) && x->k == VOID) error(t[s.at].off, "a parameter cannot have the type 'void'");
            if (on(3) && d.id != NONE && loc[d.id] && loc[d.id]->depth == depth) error(t[d.at].off, "two parameters " + nm(d.id));
            if (d.id != NONE) { Sym n; n.id = d.id; n.t = x; n.sto = s.sto; n.reg = s.sto == S_REGISTER; declare(n); }
            if (k == SEMI) { adv(); if (k == RP) return; continue; }                  // int n; int a[n]
            p.push_back(x);
            if (!eat(COMMA)) return;
        }
    }
    T type_name(uint8_t* sto = nullptr) {
        const uint32_t at = i; Spec s = specs(AT_TYPE); if (s.sto) { if (sto) *sto = s.sto; else syn_at(at, tx(at) + " does not belong here"); }
        if (!s.any || (!s.type && !s.q)) { if (s.any && k != RP && k != COMMA) missing("a type"); if (!s.type) { soft("a type name without a type"); } }
        Decl d; d.t = s.t ? s.t : &T_UNK; if (k != RP && k != COMMA) declarator(d, true);
        if (d.id != NONE) syn_at(d.at, "a type without a name expected, not " + tx(d.at));
        return d.t;
    }
    void static_assertion() {
        const uint32_t at = i; adv(); need(LP, "'('"); Ex e = cond(); std::string m; if (eat(COMMA)) { const uint32_t w = i; strings("a string"); m = ": " + std::string(u.s.substr(t[w].off, std::min<uint32_t>(t[w].len, 200))); } need(RP, "')'"); need(SEMI, "';'");
        if (on(3) && e.known && !e.v) error(t[at].off, "this static assertion is false" + m);
        else if (on(3) && varies(e)) error(t[at].off, "a static assertion needs a constant" + m);
    }

    // -- declarations --
    void external() {
        if (eat(SEMI)) return;
        if (k == K_ASM) { adv(); asm_stmt(); need(SEMI, "';'"); return; }
        if (k == K_EXT && kind(i + 1) == K_ASM) { adv(); return; }
        if (k == K_SASSERT) { static_assertion(); return; }
        if (k == LC || k == RC || (k < ID) || (k > ID && k <= BAD && k != STAR && k != LP && k != LB)) syn("unexpected " + tx(i) + " outside of a function");
        declaration(AT_FILE);
    }
    // One declaration, or a definition of a function
    bool fixed = false;       // an initial value that has to be a constant is read
    void declaration(Where w) {
        Spec s = specs(w);
        if (k == SEMI) { if (!s.any) syn("unexpected ';'"); adv(); return; }
        if (!s.any && k != ID && k != STAR && k != LP) {
            if (k > BAD) syn("unexpected " + tx(i) + (w == AT_FILE ? " outside of a function" : ""));
            syn("a declaration expected before " + tx(i));
        }
        if (!s.any && k == ID && t[i + 1].k != LP && t[i + 1].k != SEMI && t[i + 1].k != ASSIGN && t[i + 1].k != COMMA && t[i + 1].k != LB) { if (t[i + 1].k == STAR) syn("unknown type name " + tx(i)); syn("unexpected " + tx(i + 1) + " after " + tx(i)); }
        if (s.tagged && !s.sto && !s.q && k != STAR && k != LP && k != K_ATTR && !name_at(i)) { if (s.tagdef) missing("';'"); missing("a name or ';'"); }
        for (bool first = true;; first = false) {
            Attr a; attrs(a); Decl d; d.t = s.t ? s.t : &T_INT; declarator(d, false);
            bool named = false; if (k == K_ASM) { adv(); need(LP, "'('"); asm_string(); need(RP, "')'"); named = true; }
            Attr b; attrs(b); d.t = odd_type(odd_type(d.t, a), b); if (k == K_ASM) { adv(); need(LP, "'('"); asm_string(); need(RP, "')'"); attrs(b); }
            (void)named;
            if (first && d.t->k == FUN && s.sto != S_TYPEDEF && (k == LC || (k != SEMI && k != COMMA && k != ASSIGN && decl_start()))) { definition(s, d, w); return; }
            if (!first && k == LC) missing("';'");
            if (s.autot || (!s.type && s.sto == S_AUTO)) d.t = &T_UNK;
            else if (on(5) && !s.type && !(o.relax & RELAX_INT)) error(t[d.at].off, nm(d.id) + " has no type");
            Sym* y = add(s, d);
            if (k == ASSIGN) {
                if (on(3)) {
                    if (s.sto == S_TYPEDEF) error(t[i].off, "a typedef cannot have an initial value"); else if (d.t->k == FUN) error(t[i].off, "a function cannot have an initial value");
                    else if (s.sto == S_EXTERN && w != AT_FILE) error(t[i].off, "'extern' in a block and an initial value do not go together");
                    else if (y && !depth) { if (y->defd) error(t[d.at].off, "a second initial value for " + nm(d.id)); y->defd = true; }
                    if (d.t->k == ARR || d.t->k == REC) complete(d.t, d.at, nm(d.id));
                }
                if (on(4) && d.t->k == ARR && d.t->vla && !(k == ASSIGN && t[i + 1].k == LC && t[i + 2].k == RC)) error(t[d.at].off, nm(d.id) + " has a variable length and cannot have an initial value");
                fixed = !depth || s.sto == S_STATIC; adv(); Ex e = init(d.t); fixed = false; if (s.autot && y) y->t = raw_type(e);
                if (!s.autot && y && y->t->k == ARR && y->t->n == -1) y->t = arr(y->t->b, e.known ? e.v : -2);
            }
            if (!eat(COMMA)) break;
        }
        if (k != SEMI) after_declarator(w);
        adv();
    }
    [[noreturn]] void after_declarator(Where) { missing(k == ID || k == NUM || k == STR || k == CHR || k > BAD || k == RC || k == END ? "';'" : "'=', ',' or ';'"); }
    bool decl_start() const { return type_word(k) || (spec_word(k)) || (k == ID && is_typedef(i)) || k == K_EXT; }
    static const char* word(const Sym* y) { return y->k == Sym::TYPEDEF ? "a type" : y->k == Sym::ECONST ? "a value of an enumeration" : y->k == Sym::FN ? "a function" : "a variable"; }
    // A name of this scope is declared again: is that certainly wrong?
    void again(const Sym* y, const Sym& n, uint32_t at, const Decl& d) {
        const std::string w = nm(n.id);
        if (y->k != n.k) { error(t[at].off, w + " is already " + word(y) + " here"); return; }
        if (n.k == Sym::TYPEDEF) { if (differ(y->t, n.t) || (y->t->q ^ n.t->q) & (Q_CONST | Q_VOL)) error(t[at].off, "the type " + w + " was something else before: " + qn(y->t) + ", now " + qn(n.t)); return; }
        if (n.k == Sym::VAR && depth && n.sto != S_EXTERN) { error(t[at].off, w + " is declared twice in this block"); return; }
        // (two pointers as results are let through: `char *alloca();` of old programs)
        if (differ(y->t, n.t)) { if ((d.kr || (n.k == Sym::FN && (!y->t->proto || !n.t->proto))) && !(n.k == Sym::FN && n.t->k == FUN && y->t->k == FUN && differ(y->t->b, n.t->b) && !(y->t->b->k == PTR && n.t->b->k == PTR))) return; error(t[at].off, w + " was declared with another type before: " + (n.k == Sym::FN ? "the function differs in its result or parameters" : qn(y->t) + ", now " + qn(n.t))); return; }
        if (n.sto == S_STATIC && y->sto != S_STATIC && !y->inl && !n.inl) error(t[at].off, w + " is static here and was not before");
    }
    Sym* add(const Spec& s, const Decl& d) {
        Sym n; n.k = s.sto == S_TYPEDEF ? Sym::TYPEDEF : d.t->k == FUN ? Sym::FN : Sym::VAR; n.id = d.id; n.sto = s.sto; n.reg = s.sto == S_REGISTER; n.inl = s.inl; n.cexpr = s.cexpr;
        n.t = d.t; if (d.id == NONE) return nullptr;
        if (on(3)) {
            const Sym* y = depth ? loc[d.id] : u.find_ord(d.id); if (y && depth && y->depth != depth) y = nullptr;
            if (y) again(y, n, d.at, d);
            if (n.k == Sym::VAR && depth && s.sto != S_EXTERN) complete(n.t, d.at, nm(n.id));
            else if (n.k == Sym::VAR && n.t->k == VOID && !(s.sto == S_EXTERN)) error(t[d.at].off, nm(n.id) + " cannot have the type 'void'");
            if (on(4) && n.k == Sym::VAR && n.t->k == ARR && n.t->vla && (!depth || s.sto == S_STATIC || s.sto == S_EXTERN)) error(t[d.at].off, nm(d.id) + " lives as long as the program, its length cannot be variable");
            if (depth && s.sto == S_EXTERN && n.k == Sym::VAR) if (const Sym* g = visible(u.find_ord(d.id))) if (g->k == Sym::VAR && differ(g->t, n.t)) error(t[d.at].off, nm(d.id) + " was declared with another type before: " + qn(g->t) + ", now " + qn(n.t));
            if (n.k == Sym::VAR && !depth && s.sto == S_AUTO && s.type) error(t[d.at].off, "'auto' outside of a function");
        }
        // An array without a length, or a function without parameters, keeps what an earlier declaration said
        if (const Sym* y = n.k != Sym::TYPEDEF ? find(d.id) : nullptr) if (y->t && y->k == n.k && (y->depth == depth || s.sto == S_EXTERN || n.k == Sym::FN)) {
            if (y->t->k == ARR && n.t->k == ARR && n.t->n == -1) n.t = y->t; else if (y->t->k == FUN && !n.t->proto && y->t->proto) n.t = y->t;
            if (y->depth == depth) { n.defd = y->defd; n.inl |= y->inl; if (n.sto != S_STATIC && y->sto == S_STATIC) n.sto = S_STATIC; }
        }
        return declare(n);
    }
    void definition(const Spec& s, Decl& d, Where w) {
        if (!s.type) soft("a function without a type: int");
        Sym* y = add(s, d);
        if (on(3) && y) {
            if (y->defd && !y->inl) error(t[d.at].off, "a second definition of the function " + nm(d.id));
            y->defd = true;
            if (d.t->b->k == REC && !real(d.t->b->r)->def) error(t[d.at].off, nm(d.id) + " returns " + qn(d.t->b) + ", which is not defined here");
            if (!d.kr) for (const Sym* p : d.par) if (p->k == Sym::VAR && p->t->k == REC && !real(p->t->r)->def) error(t[p->pos].off, "the parameter " + nm(p->id) + " has the type " + qn(p->t) + ", which is not defined here");
        }
        if (on(5) && !s.type && !(o.relax & RELAX_INT)) error(t[d.at].off, nm(d.id) + " has no type for its result: 'int' has to be written");
        if (k != LC) {       // int f(a, b) int a; char *b; {
            if (!d.kr && !(d.names.empty() && !d.t->proto)) missing("';' or '{'");
            d.par.clear(); open(); const size_t m = undo.size();
            while (k != LC) {
                if (k == END || !decl_start()) missing("';' or '{'");
                Spec ps = specs(AT_PARAM);
                for (;;) {
                    Decl p; p.t = ps.t ? ps.t : &T_INT; if (k == SEMI) break; declarator(p, false); Attr a; attrs(a); T x = p.t; if (x->k == ARR) x = ptr(x->b); else if (x->k == FUN) x = ptr(x);
                    if (std::find(d.names.begin(), d.names.end(), p.id) == d.names.end()) { if (k == LC || k == ASSIGN) missing("';'"); syn_at(p.at, tx(p.at) + " is not in the list of parameters"); }
                    Sym n; n.id = p.id; n.t = x; declare(n); if (!eat(COMMA)) break;
                }
                need(SEMI, "';'");
            }
            for (size_t x = m; x < undo.size(); x++) d.par.push_back(undo[x].s);
            close();
        }
        if (d.kr) for (uint32_t id : d.names) { bool have = false; for (Sym* p : d.par) have |= p->id == id; if (!have) { if (on(5) && !(o.relax & RELAX_INT)) error(t[d.at].off, "the parameter " + nm(id) + " has no type"); Sym* n = mem.make<Sym>(); n->id = id; n->t = &T_INT; d.par.push_back(n); } }
        if (w == AT_FILE && !u.broken) { u.bodies.push_back({i, t[i].v, d.par, d.t, d.id}); go(t[i].v + 1); return; }
        const uint32_t dd = depth; function(d.par, d.t, d.id); unwind(dd);
    }
    void function(const std::vector<Sym*>& par, T fn, uint32_t name) {       // at the `{`
        fs.emplace_back(); fs.back().ret = fn->b; fs.back().name = name; open();
        for (Sym* p : par) { Sym* s = mem.make<Sym>(); *s = *p; s->depth = depth; put(s, p->k == Sym::TAG); }
        block(false);
        Fn& f = fs.back();
        bool local = false; for (const Fn& x : fs) local |= x.local_labels;
        if (!local && fs.size() == 1) for (auto& g : f.gotos) if (!f.labels.count(g.first)) error(t[g.second].off, "the label " + nm(g.first) + " is used and not defined in this function");
        if (fs.size() > 1) { fs[0].local_labels = true; }       // (a nested function may jump out)
        close(); fs.pop_back();
    }

    // -- initialisers --
    static bool chars(T x) { return x->k == ARR && ((x->b->k == INT && x->b->rank >= 1 && x->b->rank <= 4) || x->b->k == UNK); }       // may be set from a string
    Ex init(T x) {       // the result has the length of an array: known, v
        if (on(4) && k == LC && t[i + 1].k == LC && o.relax != RELAX_ALL && (x->k == INT || x->k == FLT || x->k == PTR)) error(t[i + 1].off, "two braces around the initial value of a single " + qn(unq(x)));
        if (k == LC) return braces(x);
        Ex e = assign(), r = e;
        if (x->k == ARR) {
            r.known = e.str && e.v >= 0; r.v = e.v;
            if (on(4) && e.t->k != UNK && e.t->k != VEC && (e.s || e.t->k != ARR || (e.str && !chars(x)))) error(t[e.at].off, "the array " + qn(x) + " cannot be set from " + (e.str ? std::string("this string") : qn(e.t)));
        } else { gives(x, e, "the initial value"); constant(e); }
        return r;
    }
    void constant(const Ex& e) { if (on(4) && fixed && varies(e)) error(t[e.at].off, "the initial value of a static object has to be a constant"); }
    // One place in the object that is being set: the n-th element or member of x
    struct At { T x; int64_t n; };
    static constexpr int64_t MANY = INT64_MAX;
    int64_t parts(T x) const {       // how many a structure or array has; -1: not known
        if (x->k == ARR) return x->n >= 0 ? x->n : MANY;
        if (x->k != REC) return 1;
        const Rec* r = real(x->r); return !r->def || r->odd ? -1 : r->kind ? std::min<int64_t>(1, (int64_t)r->f.size()) : (int64_t)r->f.size();
    }
    T part(const At& a) const { return a.x->k == ARR ? a.x->b : a.x->k == REC ? real(a.x->r)->f[(size_t)a.n].t : a.x; }
    bool way(const Rec* r, uint32_t id, std::vector<size_t>& w) const {       // to a member, through structures without a name
        r = real(r); for (size_t f = 0; f < r->f.size(); f++) { w.push_back(f); if (r->f[f].id == id || (r->f[f].id == NONE && r->f[f].t->k == REC && way(r->f[f].t->r, id, w))) return true; w.pop_back(); } return false;
    }
    Ex braces(T x) {
        const uint32_t at = i; adv(); Ex r; r.at = at; std::vector<At> p{{x, 0}}; bool sure = x->k != UNK && x->k != VEC && parts(x) >= 0, len = x->k == ARR, full = false; int64_t top = 0; int items = 0; const bool flat = x->k == ARR && (x->b->k == INT || x->b->k == FLT || x->b->k == PTR);
        auto next = [&]() { while (p.size() > 1 && p.back().n + 1 >= (p.back().x->k == REC && real(p.back().x->r)->kind ? 0 : parts(p.back().x))) p.pop_back(); p.back().n++; if (p.size() == 1 && real_union(x)) p.back().n = MANY - 1; };
        while (k != RC) {
            bool des = false; if (items++) next();
            if (k == ID && t[i + 1].k == COLON) { des = true; member_way(x, p, sure); adv(); }       // x: 1
            else if (k == DOT || k == LB) {
                des = true; bool first = true;
                while (k == DOT || k == LB) {
                    T c = first ? x : sure ? part(p.back()) : &T_UNK;
                    if (eat(DOT)) { if (!name_at(i)) missing("the name of a member"); if (!first && sure) p.push_back({c, 0}); member_way(c, p, sure, first); }
                    else {
                        adv(); Ex a = cond(); if (eat(ELLIPSIS)) a = cond(); need(RB, "']'");
                        if (!first && sure) p.push_back({c, 0});
                        if (first) { p.assign(1, {x, 0}); }
                        if (on(4) && c->k == ARR && a.known && a.t->k == INT && ((a.v < 0 && !a.t->uns) || (c->n >= 0 && a.v >= c->n))) error(t[a.at].off, "the subscript " + std::to_string(a.v) + " lies outside of the array " + qn(c));
                        if (c->k == ARR && a.known && a.v >= 0) p.back().n = a.v; else { sure = false; if (first) len = false; }
                        if (on(2) && c->k == REC) error(t[i - 1].off, "a subscript for a member of " + qn(c));
                    }
                    first = false;
                }
                eat(ASSIGN);
            }
            (void)des;
            full = sure && p[0].n >= parts(x);       // one too many: gcc warns
            T c = sure && !full ? part(p.back()) : &T_UNK;
            if (p[0].n < MANY - 1 && p[0].n + 1 > top) top = p[0].n + 1;
            if (k == LC) braces(c);
            else {
                Ex e = assign();
                if (items == 1 && !des && e.str && chars(x) && k != COMMA) { top = e.v; len = e.v >= 0; c = &T_UNK; }
                // a value for the first member of what stands here
                while ((c->k == REC || c->k == ARR) && e.t->k != UNK && !(c->k == REC && e.t->k == REC && same_rec(c->r, e.t->r)) && !(chars(c) && e.str) && !(c->k == REC && c->r->any) && !(c->k == ARR && e.t->k == ARR)) {
                    if (parts(c) <= 0) { sure = false; c = &T_UNK; break; }
                    p.push_back({c, 0}); c = part(p.back());
                }
                if ((c->k == REC || c->k == ARR) && e.t->k == UNK) { sure = false; c = &T_UNK; }
                if (c->k != ARR && !(x->k == ARR && items == 1 && e.str && chars(x))) { gives(c, e, "the initial value"); constant(e); }
            }
            if (!eat(COMMA)) { if (k != RC) missing(k == SEMI || k == END ? "'}'" : "',' or '}'"); }
        }
        adv(); r.known = len && (sure || flat); r.v = top; return r;
    }
    bool real_union(T x) const { return x->k == REC && real(x->r)->kind == 1; }
    void member_way(T c, std::vector<At>& p, bool& sure, bool first = true) {       // at the name of a member of c
        const uint32_t id = t[i].v, at = i; adv();
        if (first) p.assign(1, {p[0].x, 0});
        if (c->k == REC) {
            std::vector<size_t> w; if (way(c->r, id, w)) { if (!real(c->r)->def) { sure = false; return; } T y = c; for (size_t q = 0; q < w.size(); q++) { if (q) p.push_back({y, 0}); p.back().n = (int64_t)w[q]; y = real(y->r)->f[w[q]].t; } return; }
            member_or_error(c, id, at);
        } else if (on(2) && c->k != UNK && c->k != VEC) error(t[at].off, "a member " + nm(id) + " for " + qn(c) + ", which is no structure");
        sure = false;
    }

    // -- statements --
    void label_use(uint32_t id, uint32_t at) { if (!fs.empty()) fs.back().gotos.push_back({id, at}); }
    void block(bool scope = true) {       // at the `{`
        if (scope) open(); const uint32_t at = i; adv();
        while (k != RC) { if (k == END) { (void)at; missing("'}'"); } item(); }
        adv(); if (scope) close();
    }
    bool starts_decl() const {
        if (type_word(k) || spec_word(k) || k == K_SASSERT) return true;
        if (k == K_EXT) { uint32_t j = i; while (t[j].k == K_EXT) j++; return type_word(kind(j)) || spec_word(kind(j)) || is_typedef(j); }
        if (k != ID) return false;
        if (is_typedef(i)) return t[i + 1].k != COLON;
        return false;
    }
    void item() {
        if (k == K_LABEL) { while (k == K_LABEL) { adv(); for (;;) { if (!name_at(i)) missing("a label"); adv(); if (!eat(COMMA)) break; } need(SEMI, "';'"); } fs[0].local_labels = true; return; }
        if (c23_attr()) { Attr a; attrs(a); }
        if (k == K_ATTR) { Attr a; const uint32_t b = i; attrs(a); if (k == SEMI || k > BAD || k == ID) { if (starts_decl()) { go(b); declaration(AT_BLOCK); return; } } }
        if (k == K_SASSERT) { static_assertion(); return; }
        if (starts_decl()) { declaration(AT_BLOCK); return; }
        if (k == ID && t[i + 1].k == ID && !find(t[i].v) && t[i + 2].k != COLON) { if (is_reserved(i) || is_reserved(i + 1)) throw Pass{"an unknown reserved word: " + tx(is_reserved(i) ? i : i + 1)}; syn("unknown type name " + tx(i)); }
        statement();
    }
    void a_case(Switch& w, const Ex& a, const Ex& b, uint32_t at) {
        for (const Ex* e : {&a, &b}) {
            if (e->t->k == FLT || e->t->k == PTR || e->t->k == ARR) { error(t[e->at].off, "a case needs an integer, not " + qn(e->t)); return; }
            if (!e->known && e->s && e->s->k == Sym::VAR && !e->s->cexpr) { error(t[e->at].off, "a case needs a constant, and " + nm(e->s->id) + " is a variable"); return; }
        }
        if (!a.known || !b.known || w.t->k != INT || w.t->r || w.t->sz > 8) return;
        const Case c{fit(a.v, w.t), fit(b.v, w.t)}; if (c.a > c.b || (w.t->uns && w.t->sz == 8 && (c.a < 0 || c.b < 0) && c.a != c.b)) return;
        if (w.c.size() > 64 && w.c.back().b < c.a) { bool up = true; for (size_t x = 1; x < w.c.size() && up; x++) up = w.c[x - 1].b < w.c[x].a; if (up) { w.c.push_back(c); return; } }       // (in order, as large tables are)
        for (const Case& x : w.c) if (c.a <= x.b && x.a <= c.b) { error(t[at].off, "the case " + std::to_string(std::max(c.a, x.a)) + " stands twice in this switch"); return; }
        w.c.push_back(c);
    }
    Ex paren_cond(const char* what) { if (k != LP) missing(std::string("'(' after ") + what); adv(); if (k == RP) syn("an expression expected before ')'"); Ex e = expr(); value(e, "a condition"); need(RP, "')'"); return e; }
    void statement() {
        for (;;) {       // labels
            if (name_at(i) && t[i + 1].k == COLON && k != K_DEFAULT) {
                Fn& f = fs.back(); const uint32_t id = t[i].v;
                if (!f.labels.emplace(id, i).second && !fs[0].local_labels) error(t[i].off, "the label " + nm(id) + " stands twice in this function");
                adv(); adv(); Attr a; if (k == K_ATTR || k == LB) attrs(a);
            } else if (k == K_CASE || k == K_DEFAULT) {
                const uint32_t at = i; const bool cs = k == K_CASE; if (!fs.back().sw) { error(t[at].off, std::string("'") + (cs ? "case" : "default") + "' outside of a switch"); }
                adv();
                if (!cs) { if (on(3) && fs.back().sws.size()) { if (fs.back().sws.back().def) error(t[at].off, "a second 'default' in this switch"); fs.back().sws.back().def = true; } }
                else { Ex a = cond(), b = a; if (eat(ELLIPSIS)) b = cond(); if (on(3) && fs.back().sws.size()) a_case(fs.back().sws.back(), a, b, at); }
                need(COLON, "':'"); Attr a; if (k == K_ATTR) attrs(a);
            } else break;
            if (k == RC) return;                                  // a label at the end of a block
            if (starts_decl() && !(name_at(i) && t[i + 1].k == COLON)) { declaration(AT_BLOCK); return; }       // a declaration behind a label
        }
        if (k == K_ATTR || (c23_attr())) { Attr a; attrs(a); }
        Fn& f = fs.back();
        const size_t fi = fs.size() - 1; (void)f;
        switch (k) {
            case LC: block(); return;
            case SEMI: adv(); return;
            case K_IF: open(); adv(); paren_cond("'if'"); sub("'if'"); if (k == K_ELSE) { adv(); sub("'else'"); } close(); return;
            case K_ELSE: syn("'else' without an 'if' in front of it");
            case K_WHILE: open(); adv(); fs[fi].hdr++; paren_cond("'while'"); fs[fi].hdr--; fs[fi].loop++; sub("'while'"); fs[fi].loop--; close(); return;
            case K_DO:
                open(); adv(); fs[fi].loop++; sub("'do'"); fs[fi].loop--; if (k != K_WHILE) missing("'while'"); adv(); fs[fi].hdr++; paren_cond("'while'"); fs[fi].hdr--; close();
                need(SEMI, "';'"); return;
            case K_FOR: {
                open(); adv(); if (k != LP) missing("'(' after 'for'"); adv(); fs[fi].hdr++;
                if (k == SEMI) adv(); else if (starts_decl()) declaration(AT_BLOCK);
                else { if (k == ID && t[i + 1].k == ID && !find(t[i].v)) syn("unknown type name " + tx(i)); expr(); need(SEMI, "';'"); }
                if (k != SEMI) { Ex e = expr(); value(e, "a condition"); } need(SEMI, "';'"); if (k != RP) expr(); need(RP, "')'"); fs[fi].hdr--; fs[fi].loop++; sub("'for'"); fs[fi].loop--; close(); return;
            }
            case K_SWITCH: { open(); adv(); fs[fi].hdr++; const Ex e = paren_cond("'switch'"); fs[fi].hdr--; if (on(3) && (e.t->k == PTR || e.t->k == FLT || e.t->k == ARR)) error(t[e.at].off, "a switch needs an integer, not " + qn(e.t)); fs[fi].sw++; fs[fi].sws.push_back({promote(e.t), {}, false}); sub("'switch'"); fs[fi].sws.pop_back(); fs[fi].sw--; close(); return; }
            case K_BREAK: { const uint32_t at = i; if (!f.loop && !f.sw && !f.hdr) error(t[at].off, "'break' outside of a loop or switch"); adv(); need(SEMI, "';'"); return; }
            case K_CONTINUE: { const uint32_t at = i; if (!f.loop && !f.hdr) error(t[at].off, "'continue' outside of a loop"); adv(); need(SEMI, "';'"); return; }
            case K_RETURN: adv(); if (k != SEMI) { if (k == LC) syn("an expression expected before '{'"); Ex e = expr(); const T rt = fs[fi].ret; if (rt && rt->k != VOID) gives(rt, e, "the value of return");
                else if (rt && on(5) && e.t->k != VOID && e.t->k != UNK && !(o.relax & RELAX_RET)) error(t[e.at].off, "a value is returned from a function without a result"); }
                else if (on(5) && fs[fi].ret && fs[fi].ret->k != VOID && fs[fi].ret->k != UNK && !(o.relax & RELAX_RET)) error(t[i].off, "return without a value in a function with the result " + qn(fs[fi].ret)); need(SEMI, "';'"); return;
            case K_GOTO: adv(); if (eat(STAR)) expr(); else { if (!name_at(i)) missing("a label"); label_use(t[i].v, i); adv(); } need(SEMI, "';'"); return;
            case K_ASM: adv(); asm_stmt(); need(SEMI, "';'"); return;
            case RC: case END: missing("a statement");
            default: break;
        }
        expr(); need(SEMI, "';'");
    }
    void sub(const char* what) {       // the statement that belongs to if, for ...
        if (k == RC) syn("a statement expected before '}'");
        if (starts_decl() && !(name_at(i) && t[i + 1].k == COLON)) syn(std::string("a declaration cannot be the statement of ") + what);
        statement();
    }

    // -- names of types for messages --
    std::string tn(T x) const {
        std::string q = std::string(x->q & Q_CONST ? "const " : "") + (x->q & Q_VOL ? "volatile " : "");
        switch (x->k) {
            case VOID: return q + "void";
            case INT: {
                if (x->r) return q + "enum" + (x->r->tag != NONE ? " " + std::string(u.names.str(x->r->tag)) : std::string());
                static const char* const N[] = {"bool", "char", "short", "int", "long", "long long", "__int128"};
                return q + (x->rank == 1 ? (x->plain ? "" : x->uns ? "unsigned " : "signed ") : x->uns && x->rank ? "unsigned " : "") + N[x->rank < 7 ? x->rank : 3];
            }
            case FLT: return q + (x->rank == 1 ? "float" : x->rank == 2 ? "double" : x->rank == 0 ? "_Float16" : x->rank == 3 ? "long double" : "__float128");
            case CPX: return q + "_Complex";
            case REC: return q + (x->r->kind ? "union" : "struct") + (x->r->tag != NONE ? " " + std::string(u.names.str(x->r->tag)) : std::string(" without a name"));
            case PTR: { const std::string b = tn(x->b); const std::string t1 = b + (b.back() == '*' ? "*" : " *"); return x->q & Q_CONST ? t1 + " const" : t1; }
            case ARR: { const std::string n = x->n >= 0 ? "[" + std::to_string(x->n) + "]" : std::string("[]"); std::string b = tn(x->b); const size_t at = x->b->k == ARR ? b.find('[') : b.npos; return at == b.npos ? b + n : b.substr(0, at) + n + b.substr(at); }
            case FUN: return "a function returning " + tn(x->b);
            default: return q + "?";
        }
    }
    std::string qn(T x) const { return "'" + tn(x) + "'"; }

    // -- what is certainly wrong with values --
    bool on(int step) const { return o.steps >= step; }
    uint32_t last_end() const { return i; }
    // e is used for its value (not as a whole structure): what kind of thing is it?
    void value(const Ex& e, const char* what) {
        if (!on(2)) return;
        if (e.t->k == VOID) error(t[e.at].off, std::string("a value of type void is used as ") + what);
        else if (e.t->k == REC) error(t[e.at].off, "a value of type " + qn(e.t) + " cannot be " + what);
    }
    bool same_rec(const Rec* a, const Rec* b) const { a = real(a); b = real(b); return a == b || (a->kind == b->kind && a->tag == b->tag) || a->tag == NONE || b->tag == NONE || (a->kind == b->kind && lfs(a->tag, b->tag)); }       // (two without a name: not certain)
    // `struct dirent` and `struct dirent64`: with 64-bit file offsets the C library renames its functions by macros (readdir64) where a compiler is not gcc
    bool lfs(uint32_t a, uint32_t b) const { std::string_view x = u.names.str(a), y = u.names.str(b); if (x.size() > y.size()) std::swap(x, y); return y.size() == x.size() + 2 && y.substr(0, x.size()) == x && y.substr(x.size()) == "64"; }
    // Reading e gives a value that is certainly no constant
    // Library functions that gcc computes when it can: a call may be a constant. Whether it is one, the evaluator of the back end decides.
    static bool computed(std::string_view n) {
        static const std::unordered_set<std::string_view> S = {"abs", "labs", "llabs", "imaxabs", "ffs", "ffsl", "ffsll", "strlen", "strnlen", "strcmp", "strncmp", "strcasecmp", "strncasecmp", "memcmp", "bcmp", "strchr", "strrchr", "strstr",
            "index", "rindex", "strpbrk", "strspn", "strcspn", "memchr", "isdigit", "isascii", "toascii"};
        static const std::unordered_set<std::string_view> M = {"fabs", "copysign", "sqrt", "cbrt", "floor", "ceil", "trunc", "round", "roundeven", "rint", "nearbyint", "lround", "llround", "lrint", "llrint", "fmin", "fmax", "fdim", "fmod", "remainder", "drem",
            "fma", "hypot", "pow", "pow10", "exp", "exp2", "exp10", "expm1", "log", "log2", "log10", "log1p", "logb", "ilogb", "ldexp", "scalbn", "scalbln", "scalb", "significand", "nextafter", "nexttoward", "nan", "sin", "cos", "tan", "asin", "acos", "atan", "atan2",
            "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "erf", "erfc", "tgamma", "lgamma", "gamma", "j0", "j1", "jn", "y0", "y1", "yn", "finite", "isinf", "isnan", "signbit"};      // (also with f or l behind it)
        return S.count(n) || M.count(n) || (n.size() > 1 && (n.back() == 'f' || n.back() == 'l') && M.count(n.substr(0, n.size() - 1)));
    }
    static bool varies(const Ex& e) { return e.notc || (e.obj && e.lv && !e.known && (e.t->k == INT || e.t->k == FLT || e.t->k == PTR)); }
    // e is written to (or its address is taken)
    void written(const Ex& e, const std::string& what, bool step = true) {
        if (!on(4) || e.t->k == UNK || e.t->k == VEC) return;
        if (e.t->k == ARR || e.t->k == FUN) { error(t[e.at].off, what + ": " + (e.t->k == ARR ? "an array" : "a function") + " cannot be changed as a whole"); return; }
        if (!e.lv) { error(t[e.at].off, what + ": this is a value and no object"); return; }
        if (e.t->q & Q_CONST) { error(t[e.at].off, what + ": " + (e.s ? nm(e.s->id) : std::string("the object")) + " is const"); return; }
        if (step && e.t->k == REC && fixed_member(e.t->r, 0)) error(t[e.at].off, what + ": " + qn(e.t) + " has a member that is const");
    }
    bool fixed_member(const Rec* r, int d) const { r = real(r); if (d < 8) for (const Field& f : r->f) { T x = f.t; while (x->k == ARR) x = x->b; if (x->q & Q_CONST || (x->k == REC && fixed_member(x->r, d + 1))) return true; } return false; }
    // Conversion without a cast, step 5
    void converts(T to, const Ex& e, const std::string& what) {
        const T x = decay(e);
        if ((to->k == PTR && x->k == FLT) || (to->k == FLT && x->k == PTR)) { if (on(4)) error(t[e.at].off, what + " needs " + qn(to) + ", not " + qn(x)); return; }
        if (!on(5)) return;
        if (to->k == PTR && x->k == INT) { if (!(o.relax & RELAX_CONV) && ((e.known && e.v) || varies(e))) error(t[e.at].off, what + " needs " + qn(to) + ", not " + qn(x) + " (a cast is missing?)"); return; }
        if (to->k == INT && to->rank && x->k == PTR) { if (!(o.relax & RELAX_CONV)) error(t[e.at].off, what + " needs " + qn(to) + ", not " + qn(x) + " (a cast is missing?)"); return; }
        if (to->k == PTR && x->k == PTR && !(o.relax & RELAX_PTR) && to->b->k != VOID && x->b->k != VOID && differ(to->b, x->b, false)) error(t[e.at].off, what + " needs " + qn(to) + ", not " + qn(x));
    }
    // A value goes into an object of type `to`: what: "argument 2 of 'f'"
    void gives(T to, const Ex& e, const std::string& what) {
        if (!on(2) || to->k == UNK || to->k == VEC || e.t->k == UNK || e.t->k == VEC) return;
        if (e.t->k == VOID) { if (to->k != VOID) error(t[e.at].off, what + ": a value of type void is used"); return; }
        if (to->k == REC) { if (e.t->k != REC ? !to->r->any : !same_rec(to->r, e.t->r) && !to->r->any) error(t[e.at].off, what + " needs " + qn(to) + ", not " + qn(e.t)); return; }
        if (e.t->k == REC) { if (arith(to) || to->k == PTR) error(t[e.at].off, what + " needs " + qn(to) + ", not " + qn(e.t)); return; }
        converts(to, e, what);
    }

    // -- expressions --
    static int prec(uint8_t c) {
        switch (c) {
            case STAR: case SLASH: case PCT: return 10; case PLUS: case MINUS: return 9; case SHL: case SHR: return 8; case LT: case GT: case LE: case GE: return 7; case EQ: case NE: return 6;
            case AMP: return 5; case CARET: return 4; case PIPE: return 3; case ANDAND: return 2; case OROR: return 1; default: return 0;
        }
    }
    Ex expr() { Ex e = assign(); while (k == COMMA) { adv(); e = assign(); e.lv = false; e.known = false; e.str = false; e.s = nullptr; e.obj = false; } return e; }
    Ex assign() {
        Ex a = cond();
        if (k < ASSIGN || k > AOR) return a;
        const uint8_t op = k; adv(); Ex b = assign();
        written(a, "an assignment"); if (op == ASSIGN) { if (a.t->k != ARR && a.t->k != FUN) gives(a.t, b, "the assignment"); } else { fits(op == ASHL ? SHL : op == ASHR ? SHR : op == AMUL ? STAR : op == ADIV ? SLASH : op == AMOD ? PCT : op == AADD ? PLUS : op == ASUB ? MINUS : op == AAND ? AMP : op == AXOR ? CARET : PIPE, a, b, t[a.at].off, true); value(a, "an operand"); value(b, "an operand"); }
        Ex r; r.at = a.at; r.t = a.bit ? decay(a) : raw_type(a); r.notc = true; return r;
    }
    Ex cond() {
        Ex c = binary(1); if (k != QUEST) return c;
        value(c, "a condition"); adv(); Ex a; const bool mid = k != COLON; if (mid) a = expr(); else a = c;
        need(COLON, "':'"); Ex b = cond(); Ex r; r.at = c.at; r.notc = varies(c);
        const T x = decay(a), y = decay(b);
        r.t = x->k == UNK || y->k == UNK ? &T_UNK : arith(x) && arith(y) ? usual(x, y) : x->k == PTR && y->k == PTR ? (x->b->k == VOID ? x : y->b->k == VOID ? y : x) : x->k == PTR ? x : y->k == PTR ? y : x;
        if (x->k == VOID || y->k == VOID) r.t = &T_VOID;
        if (x->k == PTR && y->k == PTR && (x->b->k == VOID || y->b->k == VOID)) r.t = &T_UNK;       // (a null pointer constant takes the other type)
        if (on(4) && ((x->k == REC) != (y->k == REC)) && x->k != UNK && y->k != UNK && x->k != VEC && y->k != VEC && x->k != VOID && y->k != VOID) error(t[c.at].off, "the two values of '?:' do not go together: " + qn(x) + " and " + qn(y));
        else if (on(4) && ((x->k == PTR && (y->k == FLT || y->k == CPX)) || (y->k == PTR && (x->k == FLT || x->k == CPX)))) error(t[c.at].off, "the two values of '?:' do not go together: " + qn(x) + " and " + qn(y));
        else if (on(5)) {
            const bool np = x->k == PTR && y->k == INT && ((b.known && b.v) || varies(b)), pn = y->k == PTR && x->k == INT && ((a.known && a.v) || varies(a));
            if (((np || pn) && !(o.relax & RELAX_CONV)) || (x->k == PTR && y->k == PTR && !(o.relax & RELAX_PTR) && x->b->k != VOID && y->b->k != VOID && differ(x->b, y->b, false))) error(t[c.at].off, "the two values of '?:' do not go together: " + qn(x) + " and " + qn(y));
        }
        if (c.known) { const Ex& w = c.v ? a : b; if (w.known && r.t->k == INT) { r.known = true; r.v = fit(w.v, r.t); } }
        return r;
    }
    static bool arith(T x) { return x->k == INT || x->k == FLT || x->k == CPX; }
    static T promote(T x) { if (x->k != INT) return x; if (x->rank < 3) return &T_INT; if (x->r && x->r->neg && x->rank == 3) return &T_INT; if (x->q || x->r) return basic(x); return x; }
    static T basic(T x) { switch (x->rank) { case 3: return x->uns ? &T_UINT : &T_INT; case 4: return x->uns ? &T_ULONG : &T_LONG; case 5: return x->uns ? &T_ULLONG : &T_LLONG; case 6: return x->uns ? &T_U128 : &T_I128; default: return x; } }
    static T usual(T a, T b) {
        if (a->k == UNK || b->k == UNK) return &T_UNK;
        if (a->k == CPX || b->k == CPX) return &T_CPLX;
        if (a->k == FLT || b->k == FLT) { if (a->k != FLT) return b; if (b->k != FLT) return a; return a->rank >= b->rank ? a : b; }
        a = promote(a); b = promote(b); if (a->k != INT || b->k != INT) return &T_UNK;
        if (a->uns == b->uns) return a->rank >= b->rank ? a : b;
        T un = a->uns ? a : b, si = a->uns ? b : a; if (un->rank >= si->rank) return un; if (si->sz > un->sz) return si;
        switch (si->rank) { case 4: return &T_ULONG; case 5: return &T_ULLONG; default: return &T_UNK; }
    }
    static int64_t fit(int64_t v, T x) {       // v as a value of type x
        if (x->k != INT || x->sz >= 8) return v; if (x->rank == 0) return v != 0;
        const int b = x->sz * 8; const uint64_t m = (1ull << b) - 1; uint64_t w = (uint64_t)v & m; if (!x->uns && (w >> (b - 1))) w |= ~m; return (int64_t)w;
    }
    T raw_type(const Ex& e) const { return e.t; }
    // (a bit-field that `int` holds is an operand of type int; the types gcc gives to wide ones have no name)
    T decay(const Ex& e) { if (e.bit && e.t->k == INT && e.t->rank >= 3) return e.t->rank > 3 || e.bw < 0 ? &T_UNK : e.bw < 32 ? &T_INT : e.t; if (e.t->k == ARR) return ptr(e.t->b); if (e.t->k == FUN) return ptr(e.t); return e.t; }
    Ex binary(int p) {
        Ex a = cast();
        for (;;) {
            const int q = prec(k); if (!q || q < p) return a;
            const uint8_t op = k; const uint32_t at = t[i].off; adv(); Ex b = binary(q + 1); a = bin(op, a, b, at);
        }
    }
    // Do the types of the operands go with the operator?
    void fits(uint8_t op, const Ex& a, const Ex& b, uint32_t at, bool into = false) {
        if (!on(4)) return;
        const T x = decay(a), y = decay(b); if (x->k == UNK || y->k == UNK || x->k == VEC || y->k == VEC || x->k == VOID || y->k == VOID || x->k == REC || y->k == REC) return;
        bool ok = true;
        switch (op) {
            case STAR: case SLASH: ok = arith(x) && arith(y); break;
            case PLUS: ok = (arith(x) && arith(y)) || (x->k == PTR && y->k == INT) || (x->k == INT && y->k == PTR && !into); break;
            case MINUS: ok = (arith(x) && arith(y)) || (x->k == PTR && y->k == INT) || (x->k == PTR && y->k == PTR && !into && !differ(x->b, y->b)); break;
            case PCT: case SHL: case SHR: case AMP: case PIPE: case CARET: ok = x->k == INT && y->k == INT; break;
            case LT: case GT: case LE: case GE: case EQ: case NE: ok = !(x->k == PTR && (y->k == FLT || y->k == CPX)) && !(y->k == PTR && (x->k == FLT || x->k == CPX)); break;
            default: break;
        }
        static const char* const N[] = {"&", "*", "+", "-", "", "", "/", "%", "<<", ">>", "<", ">", "<=", ">=", "==", "!=", "^", "|"};
        if (!ok) error(at, std::string("'") + N[op - AMP] + "' cannot be used on " + qn(x) + " and " + qn(y));
    }
    Ex bin(uint8_t op, const Ex& a, const Ex& b, uint32_t opat) {
        value(a, "an operand"); value(b, "an operand"); fits(op, a, b, opat);
        Ex r; r.at = a.at; r.notc = op == ANDAND || op == OROR ? varies(a) : varies(a) || varies(b); const T x = decay(a), y = decay(b);
        if (op == ANDAND || op == OROR || (op >= LT && op <= NE)) {
            r.t = x->k == VEC || y->k == VEC || ((x->k == UNK || y->k == UNK) && op != ANDAND && op != OROR) ? &T_UNK : &T_INT;
            if (op == ANDAND && ((a.known && !a.v) || (b.known && !b.v && a.known))) { r.known = true; r.v = 0; return r; }
            if (op == OROR && a.known && a.v) { r.known = true; r.v = 1; return r; }
        } else if (op == SHL || op == SHR) r.t = x->k == INT ? promote(x) : &T_UNK;
        else if (x->k == PTR && y->k == INT && (op == PLUS || op == MINUS)) r.t = x;
        else if (y->k == PTR && x->k == INT && op == PLUS) r.t = y;
        else if (x->k == PTR && y->k == PTR && op == MINUS) r.t = &T_LONG;
        else r.t = arith(x) && arith(y) ? usual(x, y) : &T_UNK;
        if (!a.known || !b.known || x->k != INT || y->k != INT) return r;
        const T c = op == SHL || op == SHR ? promote(x) : usual(x, y); if (c->k != INT || c->sz > 8) return r;
        const int64_t m = fit(a.v, c), n = op == SHL || op == SHR ? b.v : fit(b.v, c); const uint64_t um = (uint64_t)m, un = (uint64_t)n; const bool us = c->uns; int64_t v = 0;
        switch (op) {
            case STAR: v = (int64_t)(um * un); break; case PLUS: v = (int64_t)(um + un); break; case MINUS: v = (int64_t)(um - un); break;
            case SLASH: case PCT: if (!n || (!us && n == -1 && m == INT64_MIN)) return r; v = us ? (int64_t)(op == SLASH ? um / un : um % un) : op == SLASH ? m / n : m % n; break;
            case SHL: if (n < 0 || n >= c->sz * 8) return r; v = (int64_t)(um << n); break;
            case SHR: if (n < 0 || n >= c->sz * 8) return r; v = us ? (int64_t)(um >> n) : m >> n; break;
            case AMP: v = m & n; break; case PIPE: v = m | n; break; case CARET: v = m ^ n; break;
            case LT: v = us ? um < un : m < n; break; case GT: v = us ? um > un : m > n; break; case LE: v = us ? um <= un : m <= n; break; case GE: v = us ? um >= un : m >= n; break;
            case EQ: v = m == n; break; case NE: v = m != n; break; case ANDAND: v = a.v && b.v; break; case OROR: v = a.v || b.v; break;
            default: return r;
        }
        r.known = true; r.v = fit(v, r.t); return r;
    }
    Ex cast() {
        if (k == LP && type_at(i + 1)) {
            const uint32_t at = i; adv(); const uint32_t w = i; uint8_t sto = S_NONE; T x = type_name(&sto); need(RP, "')'");
            if (sto && k != LC) syn_at(w, tx(w) + " does not belong in a cast");
            if (k == LC) { Ex r; r.at = at; Ex e = init(x); r.t = x->k == ARR && x->n == -1 ? arr(x->b, e.known ? e.v : -2) : x; r.lv = true; return postfix(r); }
            Ex e = cast(); if (x->k != VOID && x->k != REC) { if (on(2) && e.t->k == VOID) error(t[at].off, "a value of type void cannot be cast to " + qn(x)); else if (on(2) && e.t->k == REC && x->k != UNK && x->k != VEC) error(t[at].off, "a value of type " + qn(e.t) + " cannot be cast to " + qn(x)); }
            if (on(4)) {
                const T y = decay(e);
                if (x->k == ARR || x->k == FUN) error(t[at].off, std::string("a cast to ") + (x->k == ARR ? "an array" : "a function"));
                else if (x->k == REC && !x->r->kind && y->k != UNK && y->k != REC) error(t[at].off, "a value of type " + qn(y) + " cannot be cast to " + qn(x));
                else if ((x->k == PTR && y->k == FLT) || (x->k == FLT && y->k == PTR)) error(t[at].off, "a value of type " + qn(y) + " cannot be cast to " + qn(x));
            }
            Ex r; r.at = at; r.notc = varies(e) && x->k != PTR; r.t = unq(x); if (e.known && x->k == INT && x->sz && x->sz <= 8 && e.t->k == INT) { r.known = true; r.v = fit(e.v, x); } return r;
        }
        return unary();
    }
    Ex unary() {
        const uint32_t at = i; Ex r; r.at = at;
        switch (k) {
            case INC: case DEC: { adv(); Ex e = unary(); value(e, "an operand of ++ or --"); if (e.t->k != REC && e.t->k != VOID) written(e, "++ or --"); r.t = e.bit ? decay(e) : e.t; r.notc = true; return r; }
            case AMP: {
                adv(); Ex e = cast();
                if (on(4) && e.t->k != UNK && e.t->k != VEC) {
                    if (!e.lv && e.t->k != FUN && e.t->k != ARR) error(t[at].off, "'&' needs an object, and this is a value");
                    else if (e.bit) error(t[at].off, "a bit-field has no address"); else if (e.s && e.s->reg && e.s->k == Sym::VAR) error(t[at].off, nm(e.s->id) + " is a register variable and has no address");
                }
                r.t = e.t->k == UNK ? &T_UNK : ptr(e.t); return r; }
            case ANDAND: { adv(); if (!name_at(i)) missing("a label"); label_use(t[i].v, i); adv(); r.t = ptr(&T_VOID); return r; }
            case STAR: { adv(); Ex e = cast(); const T x = decay(e); if (on(2) && x->k != PTR && x->k != UNK && x->k != VEC) error(t[at].off, "'*' needs a pointer, not " + qn(x)); r.t = x->k == PTR ? x->b : &T_UNK; r.lv = true; if (r.t->k == FUN) r.lv = false; return r; }
            case PLUS: case MINUS: case TILDE: { const uint8_t op = k; adv(); Ex e = cast(); value(e, "an operand"); if (on(4) && ((decay(e)->k == PTR) || (op == TILDE && e.t->k == FLT))) error(t[at].off, std::string("'") + (op == PLUS ? "+" : op == MINUS ? "-" : "~") + "' cannot be used on " + qn(e.t)); r.notc = varies(e); r.t = decay(e)->k == INT || e.t->k == FLT || e.t->k == CPX ? promote(decay(e)) : &T_UNK; if (e.known && r.t->k == INT) { r.known = true; r.v = fit(op == PLUS ? e.v : op == MINUS ? (int64_t)(0 - (uint64_t)e.v) : ~e.v, r.t); } return r; }
            case BANG: { adv(); Ex e = cast(); value(e, "an operand"); r.notc = varies(e); r.t = e.t->k == VEC || e.t->k == UNK ? &T_UNK : &T_INT; if (e.known) { r.known = true; r.v = !e.v; } return r; }
            case K_EXT: adv(); return cast();
            case K_REAL: adv(); cast(); return r;
            case K_SIZEOF: case K_ALIGNOF: {
                adv(); T x; r.t = &T_ULONG;
                if (k == LP && type_at(i + 1)) { adv(); x = type_name(); need(RP, "')'"); if (k == LC) { Ex c; c.at = at; c.t = x; init(x); c.lv = true; x = postfix(c).t; } }
                else { Ex e = unary(); x = e.t; if (e.bit && on(3)) error(t[at].off, "the size of a bit-field cannot be asked for"); }
                if (t[at].k == K_SIZEOF) { const int64_t n = size_of(x); if (n >= 0) { r.known = true; r.v = n; } if (on(3) && x->k != VOID && x->k != FUN) complete(x, at, "the operand of sizeof"); }
                return r;
            }
            default: return postfix(primary());
        }
    }
    int64_t size_of(T x) const { int64_t n, a; if (x->al) { Ty y = *x; y.al = false; return y.k == REC ? -1 : size_of(&y); } return layout(x, n, a) ? n : -1; }
    const Field* member_of(const Rec* r, uint32_t id, bool& sure) const {
        r = real(r); if (!r->def || r->odd) { sure = false; return nullptr; }
        for (const Field& f : r->f) if (f.id == id) return &f;
        for (const Field& f : r->f) if (f.id == NONE) { if (f.t->k != REC) { sure = false; continue; } if (const Field* g = member_of(f.t->r, id, sure)) return g; }
        return nullptr;
    }
    void args(std::vector<Ex>& a) {       // behind the `(`
        while (k != RP) { a.push_back(assign()); if (!eat(COMMA)) break; if (k == RP) syn("an argument expected before ')'"); }
        if (k != RP) missing(k == SEMI || k == RC || k == LC || k == END ? "')'" : "',' or ')'"); adv();
    }
    void call(T f, const Ex& e, const std::vector<Ex>& a, uint32_t par) {
        const std::string n = e.s ? nm(e.s->id) : std::string("this function");
        if (f->k != FUN) { error(t[e.at].off, (e.s ? n : "this") + " is called and is no function: its type is " + qn(e.t)); return; }
        if (!f->proto) return;
        if (a.size() < f->np) error(t[par].off, "too few arguments for " + n + ": it takes " + (f->var ? "at least " : "") + std::to_string(f->np) + ", here are " + std::to_string(a.size()));
        else if (a.size() > f->np && !f->var) error(t[a[f->np].at].off, "too many arguments for " + n + ": it takes " + std::to_string(f->np) + ", here are " + std::to_string(a.size()));
        else for (size_t x = 0; x < a.size(); x++) {
            if (x < f->np) gives(f->par[x], a[x], "argument " + std::to_string(x + 1) + " of " + n);
            else if (a[x].t->k == VOID) error(t[a[x].at].off, "argument " + std::to_string(x + 1) + " of " + n + ": a value of type void is used");
        }
    }
    // The member `id` of s (behind the `->` or `.` at token `at`), or null: not there, or not certain
    const Field* member_or_error(T s, uint32_t id, uint32_t at) {
        bool sure = true; const Field* f = member_of(s->r, id, sure); if (f || !on(2)) return f;
        const Rec* r = real(s->r);
        if (!r->def) error(t[at].off, qn(unq(s)) + " is not defined here, its members are not known"); else if (sure) error(t[at].off, qn(unq(s)) + " has no member " + nm(id));
        return nullptr;
    }
    Ex postfix(Ex e) {
        for (;;) {
            switch (k) {
                case LB: { adv(); Ex x = expr(); need(RB, "']'"); const T a = decay(e), b = decay(x);
                    if (on(2)) {
                        if (a->k != UNK && a->k != VEC && b->k != UNK && a->k != PTR && b->k != PTR) error(t[e.at].off, "a subscript on " + qn(e.t) + ", which is no array or pointer");
                        else if ((a->k == PTR && b->k != INT && b->k != UNK) || (b->k == PTR && a->k != INT && a->k != UNK && a->k != VEC)) error(t[x.at].off, "a subscript has to be an integer, not " + qn(a->k == PTR ? x.t : e.t));
                    }
                    Ex r; r.at = e.at; r.t = a->k == PTR ? a->b : a->k == INT && b->k == PTR ? b->b : &T_UNK; r.lv = true; r.obj = e.t->k == ARR && e.obj; e = r; break; }
                case LP: {
                    const uint32_t par = i; adv(); std::vector<Ex> a; args(a); Ex r; r.at = e.at; T f = e.t; if (f->k == PTR) f = f->b;
                    if (on(2) && e.t->k != UNK && f->k != UNK) call(f, e, a, par); r.t = f->k == FUN ? unq(f->b) : &T_UNK; r.notc = !(t[par - 1].k == ID && computed(u.names.str(t[par - 1].v))); e = r; break; }
                case DOT: case ARROW: {
                    const bool arrow = k == ARROW; const uint32_t op = i; adv(); if (!name_at(i)) missing("the name of a member"); const uint32_t id = t[i].v; adv();
                    T s = e.t; if (arrow) { s = decay(e); if (s->k == PTR) s = s->b; else if (s->k != UNK) { if (on(2)) error(t[op].off, s->k == REC ? "'->' on a structure: '.' belongs here" : "'->' needs a pointer to a structure, not " + qn(e.t)); s = &T_UNK; }
                        if (on(2) && s->k != REC && s->k != UNK) error(t[op].off, "'->' needs a pointer to a structure, not " + qn(e.t)); }
                    else if (on(2) && s->k != REC && s->k != UNK && s->k != VEC) error(t[op].off, s->k == PTR && s->b->k == REC ? "'.' on a pointer: '->' belongs here" : "'.' needs a structure, not " + qn(e.t));
                    Ex r; r.at = e.at; r.lv = arrow || e.lv; r.obj = !arrow && e.obj && e.lv; if (s->k == REC) { if (const Field* f = member_or_error(s, id, i - 1)) { r.t = qual(f->t, s->q); r.bit = f->bit; r.bw = f->w; } } e = r; break;
                }
                case INC: case DEC: { value(e, "an operand of ++ or --"); if (e.t->k != REC && e.t->k != VOID) written(e, "++ or --"); adv(); e.lv = false; e.s = nullptr; e.notc = true; e.known = false; break; }
                default: return e;
            }
        }
    }
    Ex primary() {
        Ex r; r.at = i;
        switch (k) {
            case NUM: { NumVal v; if (!number(u.s.substr(t[i].off, t[i].len), v)) error(t[i].off, tx(i) + " is not a number"); else { r.t = v.t; r.known = v.known; r.v = v.v; } adv(); return r; }
            case CHR: { const std::string_view c = u.s.substr(t[i].off, t[i].len); if (c[0] == '\'') { r.t = &T_INT; if (c.size() == 3 && (unsigned char)c[1] < 128) { r.known = true; r.v = c[1]; } } adv(); return r; }
            case STR: {
                int64_t n = 1; bool wide = false; for (; k == STR; adv()) { const std::string_view c = u.s.substr(t[i].off, t[i].len); if (c[0] != '"') { if (c[0] != 'u' || c[1] != '8') wide = true; } const int64_t l = str_len(c); n = n < 0 || l < 0 ? -1 : n + l; }
                r.str = true; r.v = wide ? -1 : n; r.t = wide ? &T_UNK : arr(&T_CHAR, n < 0 ? -2 : n); r.lv = true; return r;
            }
            case LP: {
                adv();
                if (k == LC) { if (fs.empty()) { throw Pass{"a statement expression outside of a function"}; } r.t = stmt_expr(); need(RP, "')'"); r.notc = false; return r; }
                if (k == RP) syn("an expression expected before ')'");
                Ex e = expr(); need(RP, "')'"); e.at = r.at; return e;
            }
            case K_GENERIC: return generic();
            case K_TRUE: case K_FALSE: r.t = &T_UNK; r.known = true; r.v = k == K_TRUE; adv(); return r;
            case K_NULLPTR: r.t = &T_UNK; adv(); return r;
            case ID: break;
            default: if (k == END || k == RC) missing("an expression"); syn("an expression expected before " + tx(i));
        }
        const uint32_t id = t[i].v, at = i; Sym* s = find(id);
        if (s) {
            adv(); if (s->k == Sym::TYPEDEF) syn_at(at, "an expression expected, not the type " + tx(at));
            r.s = s; r.t = s->t ? s->t : &T_UNK; if (s->k == Sym::ECONST) { r.known = s->vknown; r.v = s->v; } else { r.lv = s->k == Sym::VAR; r.obj = r.lv && !s->cexpr && !(r.t->q & Q_CONST) && !(r.t->k == ARR && r.t->b->q & Q_CONST); }
            return r;
        }
        const std::string_view w = u.names.str(id);
        if (w.size() > 10 && w.substr(0, 10) == "__builtin_") { adv(); return builtin(w.substr(10), at); }
        { auto x = unknown.emplace(std::string(w), t[at].off); if (!x.second && t[at].off < x.first->second) x.first->second = t[at].off; }
        adv(); return r;                 // not declared: the back end says so
    }
    static int64_t str_len(std::string_view c) {       // characters between the quotes; -1 not known
        size_t q = c.find('"'); int64_t n = 0; if (q == c.npos) return -1;
        for (q++; q + 1 < c.size(); q++, n++) if (c[q] == '\\') {
            q++; if (c[q] == 'x') { while (q + 2 < c.size() && isxdigit((unsigned char)c[q + 1])) q++; } else if (c[q] >= '0' && c[q] <= '7') { for (int d = 0; d < 2 && q + 2 < c.size() && c[q + 1] >= '0' && c[q + 1] <= '7'; d++) q++; } else if (c[q] == 'u' || c[q] == 'U' || c[q] == 'N' || c[q] == '\n') return -1;
        }
        return n;
    }
    T stmt_expr() {       // at the `{`; its type is that of its last statement
        open(); adv(); T last = &T_VOID;
        while (k != RC) {
            if (k == END) missing("'}'");
            last = starts_decl() || k == LC || k == K_ASM || (k >= K_BREAK && k <= K_WHILE && (k == K_IF || k == K_WHILE || k == K_FOR || k == K_DO || k == K_SWITCH || k == K_RETURN || k == K_GOTO || k == K_BREAK || k == K_CONTINUE)) ? &T_VOID : &T_UNK;
            if (last->k == UNK && (k == ID || (k < K_AUTO && k != SEMI) || k == K_EXT || k == K_SIZEOF || k == K_GENERIC || k == K_REAL) && !(name_at(i) && t[i + 1].k == COLON) && !(k == ID && t[i + 1].k == ID) && !c23_attr()) { Ex e = expr(); last = e.t; need(SEMI, "';'"); continue; }
            item();
        }
        adv(); close(); return last;
    }
    // Is the type known to the last detail? An enum of this program is int or unsigned; with a definition out of sight it is not known which.
    static bool exact(T x, int d = 0) {
        if (d > 12) return false;
        switch (x->k) {
            case VOID: return true;
            case INT: return !x->r || (x->r->def && !x->r->packed && !x->r->vague && x->sz == 4);
            case FLT: return true;
            case PTR: return exact(x->b, d + 1);
            case ARR: return x->n != -2 && !x->vla && exact(x->b, d + 1);
            case REC: return !x->r->any;
            case FUN: { if (!x->proto || !exact(x->b, d + 1)) return false; for (uint32_t p = 0; p < x->np; p++) if (!exact(x->par[p], d + 1)) return false; return true; }
            default: return false;
        }
    }
    // Two exact types: 1 compatible, 0 not, -1 not certain
    int agree(T a, T b, bool quals, int d = 0) const {
        if (d > 12) return -1;
        if (quals && ((a->q ^ b->q) & (Q_CONST | Q_VOL)) && a->k != ARR) return 0;
        if (a->k != b->k) return 0;
        switch (a->k) {
            case INT: {
                if (a->r && b->r) { const Rec *x = real(a->r), *y = real(b->r); return x == y ? 1 : x->neg != y->neg ? 0 : 0; }
                if (a->r || b->r) { const T e = a->r ? a : b, o = a->r ? b : a; return o->rank == 3 && o->uns == !real(e->r)->neg; }
                return a->rank == b->rank && a->uns == b->uns && a->plain == b->plain;
            }
            case FLT: return a->rank == b->rank;
            case PTR: return agree(a->b, b->b, true, d + 1);
            case ARR: { const int c = agree(a->b, b->b, true, d + 1); return c == 1 && a->n >= 0 && b->n >= 0 && a->n != b->n ? 0 : c; }
            case FUN: {
                if (a->np != b->np || a->var != b->var) return 0;
                int c = agree(a->b, b->b, false, d + 1); for (uint32_t x = 0; x < a->np && c; x++) { const int e = agree(a->par[x], b->par[x], false, d + 1); if (e != 1) c = e; }
                return c;
            }
            case REC: { const Rec *x = real(a->r), *y = real(b->r); return x == y ? 1 : x->kind == y->kind && x->tag == y->tag && x->tag != NONE ? -1 : 0; }
            default: return 1;
        }
    }
    // _Generic: which value it is, is decided here, for the types of the later stages have neither qualifiers nor `long long` beside `long`, nor `char`
    // beside `signed char`. Everything but that value is made blank in the text (arms: pieces of it); undecided ones stay as they are.
    Ex generic() {
        Ex r; r.at = i; const uint32_t a0 = t[i].off; adv(); const uint32_t a1 = t[i].off + 1; need(LP, "'('");
        T c; if (type_at(i)) { c = type_name(); } else { const Ex e = assign(); c = e.bit ? &T_UNK : unq(decay(e)); }
        if (k != COMMA) missing("','");
        bool sure = exact(c), hit = false; Ex best, other; uint32_t b0 = 0, b1 = 0, o0 = 0, o1 = 0; bool has_other = false;
        while (eat(COMMA)) {
            bool def = false; int m = 0;
            if (k == K_DEFAULT) { adv(); def = true; } else { if (!type_at(i)) { if (k == ID) syn("unknown type name " + tx(i)); missing("a type"); } const T x = type_name(); m = !sure ? -1 : !exact(x) ? (x->k != UNK && x->k != VEC && x->k != c->k ? 0 : -1) : agree(c, x, true); }
            need(COLON, "':'"); const uint32_t v0 = t[i].off; const Ex e = assign(); const uint32_t v1 = t[i].off;
            if (def) { other = e; o0 = v0; o1 = v1; has_other = true; }
            else if (m < 0) { if (!hit) sure = false; }
            else if (m && !hit) { hit = true; best = e; b0 = v0; b1 = v1; }
        }
        const uint32_t end = t[i].off; need(RP, "')'");
        if (!hit && has_other) { best = other; b0 = o0; b1 = o1; }
        if (on(3) && sure && !hit && !has_other) error(a0, "none of the types of this _Generic is " + qn(c) + ", and there is no default");
        if (!sure || (!hit && !has_other)) return r;
        arms.push_back({a0, a1 - 1}); arms.push_back({a1, b0}); arms.push_back({b1, end});
        best.at = r.at; best.str = false; return best;
    }
    static constexpr uint32_t NO = UINT32_MAX - 1, YES = UINT32_MAX;
    Ex builtin(std::string_view w, uint32_t at) {
        Ex r; r.at = at; if (k != LP) return r;
        adv();
        if (w == "offsetof") {
            if (!type_at(i)) { if (k == ID) syn("unknown type name " + tx(i)); missing("a type"); }
            T x = type_name(); need(COMMA, "','"); if (!name_at(i)) missing("the name of a member");
            auto step = [&]() { const Field* f = nullptr; if (x->k == REC) f = member_or_error(x, t[i].v, i); else if (on(2) && x->k != UNK) error(t[i].off, "a member of " + qn(x) + ", which is no structure"); x = f ? f->t : &T_UNK; adv(); };
            step();
            while (k != RP) { if (eat(DOT) || eat(ARROW)) { if (!name_at(i)) missing("the name of a member"); step(); } else if (eat(LB)) { expr(); need(RB, "']'"); x = x->k == ARR ? x->b : &T_UNK; } else missing("')'"); }
            adv(); r.t = &T_ULONG; return r;
        }
        if (w == "types_compatible_p") {       // decided here for the same reason as _Generic; an answer stands in arms as { place, NO or YES }
            const uint32_t a0 = t[at].off; const T x = type_name(); need(COMMA, "','"); const T y = type_name(); const uint32_t end = t[i].off + 1; need(RP, "')'");
            r.t = &T_INT; const int c = exact(x) && exact(y) ? agree(unq(x), unq(y), false) : -1; if (c < 0) return r;
            arms.push_back({a0, end}); arms.push_back({a0, c ? YES : NO}); r.known = true; r.v = c; return r;
        }
        std::vector<Ex> a; const bool choose = w == "choose_expr", va = w == "va_arg";
        const bool types = w == "va_arg" || w == "types_compatible_p" || w == "has_attribute" || w == "convertvector" || w == "bit_cast" || w == "tgmath" || w == "object_size" || w == "gpucc_mm" || w == "gpucc_vec" || w == "classify_type";
        while (k != RP) {
            if (types && type_at(i)) { T x = type_name(); if (va) r.t = x; a.emplace_back(); } else a.push_back(assign());
            if (!eat(COMMA)) break;
        }
        if (k != RP) missing(k == SEMI || k == RC || k == LC || k == END ? "')'" : "',' or ')'"); adv();
        if (choose && a.size() == 3 && a[0].known) { r = a[0].v ? a[1] : a[2]; r.at = at; return r; }
        if ((w == "expect" || w == "expect_with_probability") && !a.empty()) { r.t = &T_LONG; return r; }
        if (w == "constant_p") r.t = &T_INT;
        return r;
    }
};

// ---- a set of files ----
struct Result { std::vector<std::map<std::string, uint32_t>> unknown; std::vector<std::vector<Diag>> files; std::vector<std::vector<std::pair<uint32_t, uint32_t>>> arms;      // arms: pieces of the text to make blank
    std::map<std::string, uint32_t> gave_up; uint64_t tokens = 0; double ms = 0; };

inline void finish(std::vector<Diag>& out, const Options& o) {
    std::stable_sort(out.begin(), out.end(), [](const Diag& a, const Diag& b) { return a.at < b.at; });
    out.erase(std::unique(out.begin(), out.end(), [](const Diag& a, const Diag& b) { return a.at == b.at; }), out.end());
    auto limit = [](const Diag& d) { return d.msg.find("(a limit of gpucc") != d.msg.npos; };      // the rest may only follow from it
    if (std::any_of(out.begin(), out.end(), limit)) out.erase(std::remove_if(out.begin(), out.end(), [&](const Diag& d) { return !limit(d); }), out.end());
    std::unordered_set<std::string> once; out.erase(std::remove_if(out.begin(), out.end(), [&](const Diag& d) { return d.msg.find("is not defined here") != d.msg.npos && !once.insert(d.msg).second; }), out.end());
    if (out.size() > o.max_errors) out.resize(o.max_errors);
}
template <class F> void parallel(size_t n, int nt, F f) {       // f(item, thread)
    std::atomic<size_t> next{0}; auto run = [&](int w) { for (size_t j; (j = next.fetch_add(1)) < n;) f(j, w); };
    if ((size_t)nt > n) nt = (int)n;
    std::vector<std::thread> th; for (int w = 1; w < nt; w++) th.emplace_back(run, w);
    if (n) run(0); for (auto& x : th) x.join();
}

// base[f]: the header set file f goes on from, or null. keep: the units are needed afterwards, for other files go on from them.
inline Result check(const std::vector<std::string_view>& text, const std::vector<const Unit*>& base, const Options& o, std::vector<std::unique_ptr<Unit>>& units, bool keep = false) {
    const auto t0 = std::chrono::steady_clock::now();
    Result R; const size_t n = text.size(); R.files.resize(n); R.arms.resize(n); R.unknown.resize(n); units.clear(); for (size_t f = 0; f < n; f++) { units.push_back(std::make_unique<Unit>()); units[f]->s = text[f]; units[f]->base = f < base.size() ? base[f] : nullptr; }
    int nt = o.threads; if (nt <= 0) { nt = (int)std::thread::hardware_concurrency() / 2; nt = nt < 1 ? 1 : nt > 16 ? 16 : nt; }
    auto first = [](std::map<std::string, uint32_t>& to, const std::map<std::string, uint32_t>& from) { for (auto& g : from) { auto r = to.insert(g); if (!r.second && g.second < r.first->second) r.first->second = g.second; } };
    auto read = [&](size_t f) {
        Unit& x = *units[f]; Lexer(x, o.limits).run(); std::vector<Diag> e; Parser p(x, o, x.mem, e); p.file();
        for (auto& d : x.err) e.push_back(d); x.err = std::move(e); for (auto& g : p.gave_up) x.gave_up[g.first] += g.second; x.arms = std::move(p.arms); first(x.unknown, p.unknown);
    };
    auto sum = [&](size_t f) {       // (positions are only good inside one text: names of a header set are in front of everything)
        Unit& x = *units[f]; R.files[f] = x.err; finish(R.files[f], o); for (auto* v : {&x.ord, &x.tag}) for (Sym* y : *v) for (; y && y->pos; y = y->prev) y->pos = 0;
    };
    if (!keep && n >= (size_t)nt) {       // many files: one thread reads a whole file and lets it go
        std::mutex m;
        parallel(n, nt, [&](size_t f, int) {
            read(f); Unit& x = *units[f]; { Arena mem; std::vector<Diag> e; Parser p(x, o, mem, e); for (const Body& b : x.bodies) p.body(b); x.err.insert(x.err.end(), e.begin(), e.end()); for (auto& g : p.gave_up) x.gave_up[g.first] += g.second; x.arms.insert(x.arms.end(), p.arms.begin(), p.arms.end()); R.arms[f] = std::move(x.arms); first(x.unknown, p.unknown); R.unknown[f] = std::move(x.unknown); }
            R.files[f] = x.err; finish(R.files[f], o); { std::lock_guard<std::mutex> l(m); R.tokens += x.ntok; for (auto& g : x.gave_up) R.gave_up[g.first] += g.second; } units[f].reset();
        });
    } else {
        parallel(n, nt, [&](size_t f, int) { read(f); });
        // bodies, in shares of about 20,000 tokens
        struct Share { size_t f, b, e; std::vector<Diag> err; std::map<std::string, uint32_t> gave; Arena mem; std::vector<std::pair<uint32_t, uint32_t>> arms; std::map<std::string, uint32_t> unknown; }; std::vector<Share> sh;
        for (size_t f = 0; f < n; f++) { const auto& B = units[f]->bodies; for (size_t b = 0; b < B.size();) { size_t e = b; uint32_t m = 0; while (e < B.size() && m < 20000) { m += B[e].end - B[e].at; e++; } sh.push_back({f, b, e, {}, {}, {}, {}, {}}); b = e; } }
        parallel(sh.size(), nt, [&](size_t j, int) { Share& x = sh[j]; Unit& y = *units[x.f]; Parser p(y, o, x.mem, x.err); for (size_t b = x.b; b < x.e; b++) p.body(y.bodies[b]); x.gave = std::move(p.gave_up); x.arms = std::move(p.arms); x.unknown = std::move(p.unknown); });
        for (Share& x : sh) { auto& e = units[x.f]->err; e.insert(e.end(), x.err.begin(), x.err.end()); for (auto& g : x.gave) units[x.f]->gave_up[g.first] += g.second; first(units[x.f]->unknown, x.unknown); auto& a = units[x.f]->arms; a.insert(a.end(), x.arms.begin(), x.arms.end()); }
        for (size_t f = 0; f < n; f++) { sum(f); R.arms[f] = units[f]->arms; R.unknown[f] = units[f]->unknown; R.tokens += units[f]->ntok; for (auto& g : units[f]->gave_up) R.gave_up[g.first] += g.second; }
    }
    R.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); return R;
}

}  // namespace gpucc_chk
