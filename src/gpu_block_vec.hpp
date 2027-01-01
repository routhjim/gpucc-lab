// gpu_block_vec.hpp: straight-line code in vectors (docs/straightline.md).
//
// Included by gpu_vec_rewrite.hpp behind the Rewriter, whose scopes and types it uses. Host code, text to text.
//
// The statements at the start of a function are evaluated symbolically as far as they are understood: loops with a constant count are written out,
// elements of local arrays are values, small static functions are followed into. What comes out is a graph of 32-bit operations between loads and results.
// Results are long sums and neighbouring stores. From them groups of four values of the same form are followed back, operand by operand, until they are four
// neighbouring loads, a constant, or a group that exists already (perhaps in another order: a shuffle). If everything the results need can be had that way, and
// it is cheaper, the statements are replaced. All arithmetic is modulo 2^32, as the instructions do it; a sum may be added up in any order then.
#pragma once
#include <array>

namespace gpucc_vec {

class BlockVec {
public:
    explicit BlockVec(const Rewriter& rw) : r(rw) {}
    enum Op : uint8_t { CONST, LEAF, LOAD, ADD, SUB, MUL, AND, OR, XOR, SHL, SHR, SAR, S8, U8, S16, U16, SX, ZX };      // (S8..U16: the low bits, extended again; SX, ZX: to 64 bits)
    struct Nd { Op op; int a = -1, b = -1; uint64_t c = 0; bool w = false; std::string text; };                          // w: 64 bits; c: constant, shift count, address number
    struct Ptr { int arr = -1; std::string base; std::map<std::string, long> t; long off = 0; Kind k = K_NONE; };        // arr: a local array; off in elements, t in bytes per unit
    struct Val { int n = -1; bool is_ptr = false; Ptr p; Kind k = K_NONE; };
    struct Var { enum { SCAL, PTR, ARR } what = SCAL; Kind k = K_NONE; int n = -1; Ptr p; int arr = -1; bool outer = false, changed = false; std::string decl; };
    struct Arr { Kind k; std::vector<long> dim; std::vector<int> el; };
    struct Addr { Ptr p; Kind k; };
    struct Store { int addr, n; };
    typedef BlockFn Fn;

    // The function body { .. } at tokens q .. fend. On success: `out` replaces it, `what` says what was done.
    bool run(uint32_t q, uint32_t fend, const std::unordered_map<std::string_view, Fn>& helpers, std::string& out, std::string& what) {
        fns = &helpers; body_e = fend;
        env.emplace_back();
        uint32_t p = q + 1;
        while (p < fend && !is(p, "}")) {
            const State keep = state();
            uint32_t s = p;
            if (!stmt(p) || steps > 60000) { back(keep); p = s; break; }
            if (env.size() != 1) return false;
            end = p;
        }
        if (getenv("GPUCC_BLOCK_TRACE")) fprintf(stderr, "block: stops at `%s`, %zu nodes, %zu arrays\n", r.text(p, std::min(p + 12, fend)).c_str(), N.size(), arrs.size());
        // (without a small array that disappears the loop vectoriser does as well, in wider vectors)
        if (!end || N.size() < 24 || arrs.empty()) return false;
        return finish(q, end, fend, out, what);
    }

private:
    const Rewriter& r;
    const std::unordered_map<std::string_view, Fn>* fns = nullptr;
    std::vector<Nd> N; std::map<std::array<uint64_t, 4>, int> same; std::map<std::string, int> leaf_no;
    std::vector<Arr> arrs; std::vector<Addr> addrs; std::vector<Store> stores;
    std::vector<std::map<std::string, Var, std::less<>>> env;
    std::set<std::string> guards;              // conditions on types, asked of the compiler proper
    uint32_t end = 0, body_e = 0; int depth = 0; long steps = 0; bool returned = false; Val ret;
    struct State { std::vector<std::map<std::string, Var, std::less<>>> env; std::vector<Arr> arrs; size_t ns; };
    State state() const { return {env, arrs, stores.size()}; }
    void back(const State& s) { env = s.env; arrs = s.arrs; stores.resize(s.ns); }

    bool is(uint32_t i, const char* p) const { return r.is(i, p); }
    std::string_view tx(uint32_t i) const { return r.tx(i); }
    bool id(uint32_t i) const { return r.is_name(i); }
    uint32_t close(uint32_t i) const { return r.match_close(i); }

    // ---- nodes ----
    int mk(Op op, int a, int b = -1, uint64_t c = 0, bool w = false) {
        auto K = [&](int x) { return x >= 0 && N[x].op == CONST; };
        const uint64_t m = w ? ~0ull : 0xffffffffull;
        if (op == CONST) c &= m;
        else if (K(a) && (b < 0 || K(b))) {
            const uint64_t x = N[a].c, y = b >= 0 ? N[b].c : 0; uint64_t v = 0;
            switch (op) {
                case ADD: v = x + y; break; case SUB: v = x - y; break; case MUL: v = x * y; break; case AND: v = x & y; break; case OR: v = x | y; break; case XOR: v = x ^ y; break;
                case SHL: v = x << c; break; case SHR: v = x >> c; break; case SAR: v = w ? (uint64_t)((int64_t)x >> c) : (uint64_t)(int64_t)((int32_t)(uint32_t)x >> c); break;
                case S8: v = (uint64_t)(int64_t)(int8_t)x; break; case U8: v = (uint8_t)x; break; case S16: v = (uint64_t)(int64_t)(int16_t)x; break; case U16: v = (uint16_t)x; break;
                case SX: v = (uint64_t)(int64_t)(int32_t)(uint32_t)x; break; case ZX: v = (uint32_t)x; break; default: break;
            }
            return mk(CONST, -1, -1, v, w);
        }
        else {
            if ((op == ADD || op == MUL || op == AND || op == OR || op == XOR) && K(a)) std::swap(a, b);
            const uint64_t y = K(b) ? N[b].c : 1;
            if (K(b) && y == 0 && (op == ADD || op == SUB || op == OR || op == XOR)) return a;
            if (K(b) && y == 0 && (op == MUL || op == AND)) return b;
            if (K(b) && y == 1 && op == MUL) return a;
            if (c == 0 && (op == SHL || op == SHR || op == SAR)) return a;
        }
        const std::array<uint64_t, 4> key{(uint64_t)op | (uint64_t)w << 8, (uint64_t)(uint32_t)a, (uint64_t)(uint32_t)b, c};
        auto it = same.find(key);
        if (it != same.end()) return it->second;
        Nd n; n.op = op; n.a = a; n.b = b; n.c = c; n.w = w; N.push_back(n);
        return same[key] = (int)N.size() - 1;
    }
    int cst(uint64_t v, bool w = false) { return mk(CONST, -1, -1, v, w); }
    int leaf(const std::string& name, Kind k) {        // the value a variable has in front of the statements, as int or long
        auto it = leaf_no.find(name);
        if (it != leaf_no.end()) return it->second;
        Nd n; n.op = LEAF; n.w = ksize(k) == 8; n.text = name; n.c = N.size(); N.push_back(n);
        return leaf_no[name] = (int)N.size() - 1;
    }
    static Kind prom(Kind k) { return ksize(k) < 4 ? K_I32 : k; }
    // value n of kind `from` (int or wider) as kind `to`, kept as int or wider
    int conv(int n, Kind from, Kind to) {
        if (!kint(from) || !kint(to) || n < 0) return -1;
        const bool fw = ksize(from) == 8, tw = ksize(to) == 8;
        if (fw && !tw) { if (N[n].op == CONST) n = cst(N[n].c); else if (N[n].op == SX || N[n].op == ZX) n = N[n].a; else return -1; }
        if (!fw && tw) return mk(kunsigned(from) ? ZX : SX, n, -1, 0, true);
        if (fw) return n;
        switch (ksize(to)) { case 1: return mk(kunsigned(to) ? U8 : S8, n); case 2: return mk(kunsigned(to) ? U16 : S16, n); default: return n; }
    }

    // ---- variables ----
    Var* var(std::string_view name) {
        for (size_t i = env.size(); i-- > 0;) { auto it = env[i].find(name); if (it != env[i].end()) return &it->second; if (i && env[i].count("\x01")) return nullptr; }   // (a function called: the caller's names are hidden)
        if (env.size() > 1) for (auto& e : env) if (e.count("\x01")) return nullptr;
        const Sym* s = r.find(name);
        if (!s || !s->param || s->vol || s->is_typedef || s->dims > 1 || (s->dims && s->ptr) || r.addr_taken.count(name) || (s->ptr != 0 && s->ptr != 1) || !kint(s->k) || s->path) return nullptr;
        Var v; v.outer = true; v.k = s->k;
        const std::string nm(name);
        const bool ptr = s->ptr || s->dims;              // (`T a[16]` is a pointer)
        guards.insert(ptr ? type_is(nm + "[0]", s->k) : type_is(nm, s->k));
        if (ptr) { v.what = Var::PTR; v.p.base = nm; v.p.k = s->k; } else v.n = ksize(s->k) < 4 ? conv(leaf(nm, K_I32), K_I32, s->k) : leaf(nm, s->k);
        return &(env[0][nm] = v);
    }
    static std::string type_is(const std::string& x, Kind k) { return "__builtin_types_compatible_p(__typeof__(" + x + "), " + cname(k) + ")"; }

    // ---- addresses ----
    bool linear(int n, long f, Ptr& p) {               // f elements of p.k per unit
        const Nd& d = N[n];
        switch (d.op) {
            case CONST: p.off += f * (long)(d.w ? (int64_t)d.c : (int64_t)(int32_t)(uint32_t)d.c); return true;
            case LEAF: p.t[d.text] += f * ksize(p.k); if (!p.t[d.text]) p.t.erase(d.text); return p.arr < 0 && d.w;
            case SX: if (N[d.a].op != LEAF) return false; p.t["(long)(int)" + N[d.a].text] += f * ksize(p.k); return p.arr < 0;
            case ADD: return d.w && linear(d.a, f, p) && linear(d.b, f, p);
            case SUB: return d.w && linear(d.a, f, p) && linear(d.b, -f, p);
            case MUL: return d.w && N[d.b].op == CONST && linear(d.a, f * (long)N[d.b].c, p);
            case SHL: return d.w && d.c < 8 && linear(d.a, f * (1L << d.c), p);
            default: return false;
        }
    }
    bool step(Ptr& p, const Val& v, long sign) {
        if (v.is_ptr || v.n < 0 || !kint(v.k)) return false;
        return linear(conv(v.n, v.k, kunsigned(v.k) && ksize(v.k) == 8 ? K_U64 : K_I64), sign, p);
    }
    int addr_of(const Ptr& p) {
        for (size_t i = 0; i < addrs.size(); i++) if (addrs[i].k == p.k && addrs[i].p.off == p.off && addrs[i].p.base == p.base && addrs[i].p.t == p.t) return (int)i;
        addrs.push_back({p, p.k}); return (int)addrs.size() - 1;
    }
    static bool kin(const Ptr& a, const Ptr& b) { return a.base == b.base && a.t == b.t && a.k == b.k; }
    Val load(const Ptr& p) {
        Val v; v.k = p.k;
        if (p.arr >= 0) { Arr& a = arrs[p.arr]; if (p.off < 0 || p.off >= (long)a.el.size() || a.el[p.off] < 0) return Val(); v.n = a.el[p.off]; v.k = a.k; return v; }
        if (!kint(p.k) || ksize(p.k) > 4) return Val();
        const int a = addr_of(p);
        for (size_t i = stores.size(); i-- > 0;) {
            if (stores[i].addr == a) { v.n = stores[i].n; return v; }
            if (!kin(addrs[stores[i].addr].p, p)) return Val();                                       // (it might be what was stored there)
        }
        v.n = mk(LOAD, -1, -1, a);
        return v;
    }
    bool store(const Ptr& p, Val v) {
        if (v.is_ptr || v.n < 0) return false;
        const Kind k = p.arr >= 0 ? arrs[p.arr].k : p.k;
        v.n = conv(v.n, prom(v.k), k);
        if (v.n < 0) return false;
        if (p.arr >= 0) { Arr& a = arrs[p.arr]; if (p.off < 0 || p.off >= (long)a.el.size()) return false; a.el[p.off] = v.n; return true; }
        if (depth_cond || !kint(k) || ksize(k) > 4) return false;
        const int a = addr_of(p);
        for (auto& s : stores) if (s.addr == a) { s.n = v.n; return true; }
        for (auto& s : stores) if (!kin(addrs[s.addr].p, p)) return false;                            // (two places that might be one)
        stores.push_back({a, v.n}); return true;
    }
    int depth_cond = 0;

    // ---- expressions ----
    struct LV { int what = 0; Var* v = nullptr; Ptr p; };   // 1 a variable, 2 a place
    Val rv(const LV& l) { if (l.what == 1) { Val x; if (l.v->what == Var::SCAL) { x.n = l.v->n; x.k = l.v->k; } else { x.is_ptr = true; x.p = l.v->p; x.k = l.v->p.k; if (l.v->what == Var::ARR) return Val(); } return x; } return l.what == 2 ? load(l.p) : Val(); }
    bool set(const LV& l, const Val& v) {
        if (l.what == 2) return store(l.p, v);
        if (l.what != 1) return false;
        if (l.v->what == Var::PTR) { if (!v.is_ptr || v.p.k != l.v->p.k) return false; l.v->p = v.p; l.v->changed = true; return true; }
        if (l.v->what != Var::SCAL || v.is_ptr) return false;
        const int n = conv(v.n, prom(v.k), l.v->k); if (n < 0) return false;
        l.v->n = n; l.v->changed = true; return true;
    }
    // name, name[..][..], *p, (lvalue)
    bool lvalue(uint32_t& p, LV& l) {
        if (is(p, "(")) { uint32_t q = p + 1; if (!lvalue(q, l) || !is(q, ")")) return false; p = q + 1; return subs(p, l); }
        if (is(p, "*")) { uint32_t q = p + 1; Val v; if (!unary(q, v) || !v.is_ptr) return false; if (v.p.arr >= 0 && arrs[v.p.arr].dim.size() > 1) return false; l.what = 2; l.p = v.p; p = q; return true; }
        if (!id(p)) return false;
        Var* v = var(tx(p)); if (!v) return false;
        l.what = 1; l.v = v; p++;
        return subs(p, l);
    }
    bool subs(uint32_t& p, LV& l) {
        if (!is(p, "[")) return !is(p, ".") && !is(p, "->") && !is(p, "(");
        if (l.what != 1 || l.v->what == Var::SCAL) return false;
        Ptr at = l.v->p; std::vector<long> dim;
        if (l.v->what == Var::ARR) { at = Ptr(); at.arr = l.v->arr; at.k = arrs[at.arr].k; dim = arrs[at.arr].dim; } else dim = {0};
        for (size_t d = 0; d < dim.size(); d++) {
            if (!is(p, "[")) return false;
            uint32_t q = p + 1; Val v;
            if (!expr(q, v) || !is(q, "]")) return false;
            long f = 1; for (size_t e = d + 1; e < dim.size(); e++) f *= dim[e];
            if (at.arr >= 0 && dim[d]) { if (v.n < 0 || N[v.n].op != CONST || (long)(int32_t)N[v.n].c < 0 || (long)(int32_t)N[v.n].c >= dim[d]) return false; }
            if (!step(at, v, f)) return false;
            p = q + 1;
        }
        l.what = 2; l.p = at;
        return !is(p, "[") && !is(p, ".") && !is(p, "->");
    }
    bool type_at(uint32_t p, uint32_t& e, Sym& s) const {
        if (!r.is_id(p)) return false;
        if (id(p)) { const Sym* t = r.find(tx(p)); if (!t || !t->is_typedef) return false; for (auto& m : env) if (m.find(tx(p)) != m.end()) return false; }
        bool td = false, ex = false; uint32_t q = p;
        if (!r.specs(q, s, td, ex) || td || ex || r.last_static || s.vol || q == p) return false;
        e = q; return true;
    }
    bool primary(uint32_t& p, Val& v) {
        if (++steps > 60000) return false;
        if (r.T[p].kind == T_NUM) {
            const std::string t(tx(p)); size_t n = 0; while (n < t.size() && (isxdigit((unsigned char)t[n]) || t[n] == 'x' || t[n] == 'X')) n++;
            std::string suf = t.substr(n); for (char& c : suf) c = (char)tolower(c);
            if (t.find('.') != std::string::npos || (suf != "" && suf != "u" && suf != "l" && suf != "ul" && suf != "lu")) return false;
            if (t[0] != '0' && t.find_first_of("eE") != std::string::npos) return false;
            const uint64_t x = strtoull(t.c_str(), nullptr, 0); const bool u = suf.find('u') != std::string::npos, lg = suf.find('l') != std::string::npos;
            if (x > 0xffffffffull || (lg && x > 0x7fffffffull)) return false;
            if (!u && !lg && x > 0x7fffffffull) { if (t[0] != '0') return false; v.k = K_U32; } else v.k = lg ? (u ? K_U64 : K_I64) : u ? K_U32 : K_I32;
            v.n = cst(x, ksize(v.k) == 8); p++; return true;
        }
        if (is(p, "(")) { uint32_t q = p + 1; if (!expr(q, v) || !is(q, ")")) return false; p = q + 1; if (is(p, "[")) { p -= 0; return false; } return !is(p, ".") && !is(p, "->"); }
        if (id(p) && is(p + 1, "(")) return call(p, v);
        LV l; const uint32_t s = p;
        if (!lvalue(p, l)) return false;
        if (l.what == 1 && l.v->what == Var::ARR) { v = Val(); v.is_ptr = true; v.p.arr = l.v->arr; v.p.k = arrs[l.v->arr].k; v.k = v.p.k; (void)s; return true; }
        v = rv(l);
        if (!v.is_ptr && v.n < 0) return false;
        if (!v.is_ptr) v.k = prom(v.k);
        return !is(p, "++") && !is(p, "--");
    }
    bool unary(uint32_t& p, Val& v) {
        if (is(p, "-") || is(p, "~") || is(p, "+")) {
            const char c = r.T[p].c0; uint32_t q = p + 1;
            if (!unary(q, v) || v.is_ptr) return false;
            const bool w = ksize(v.k) == 8;
            if (c == '-') v.n = mk(SUB, cst(0, w), v.n, 0, w); else if (c == '~') v.n = mk(XOR, v.n, cst(~0ull, w), 0, w);
            p = q; return true;
        }
        if (is(p, "(")) {
            uint32_t e; Sym s;
            if (type_at(p + 1, e, s)) {
                if (!is(e, ")") || s.ptr || s.dims || !kint(s.k)) return false;
                uint32_t q = e + 1;
                if (!unary(q, v) || v.is_ptr) return false;
                guards.insert("__builtin_types_compatible_p(" + r.text(p + 1, e) + ", " + cname(s.k) + ")");
                v.n = conv(v.n, v.k, s.k); v.k = prom(s.k); p = q; return v.n >= 0;
            }
        }
        if (is(p, "sizeof") && is(p + 1, "(")) {        // sizeof (type)
            uint32_t e; Sym s;
            if (!type_at(p + 2, e, s) || !is(e, ")") || s.ptr || s.dims || !kint(s.k)) return false;
            guards.insert("__builtin_types_compatible_p(" + r.text(p + 2, e) + ", " + cname(s.k) + ")");
            v.n = cst((uint64_t)ksize(s.k), true); v.k = K_U64; p = e + 1; return true;
        }
        if (is(p, "*")) { LV l; if (!lvalue(p, l)) return false; v = rv(l); if (v.n < 0 || v.is_ptr) return false; v.k = prom(v.k); return true; }
        return primary(p, v);
    }
    int prec(uint32_t p) const {
        static const std::pair<const char*, int> t[] = {{"*", 10}, {"+", 9}, {"-", 9}, {"<<", 8}, {">>", 8}, {"<", 7}, {">", 7}, {"<=", 7}, {">=", 7}, {"==", 6}, {"!=", 6}, {"&", 5}, {"^", 4}, {"|", 3}};
        if (r.T[p].kind != T_PUNCT) return 0;
        for (auto& x : t) if (is(p, x.first)) return x.second;
        return 0;
    }
    bool binary(uint32_t& p, Val& a, int min) {
        if (!unary(p, a)) return false;
        for (int k; (k = prec(p)) >= min && k > 0;) {
            const std::string op(tx(p)); uint32_t q = p + 1; Val b;
            if (!binary(q, b, k + 1)) return false;
            p = q;
            if (a.is_ptr || b.is_ptr) {
                if (op == "+" && b.is_ptr && !a.is_ptr) std::swap(a, b);
                if (b.is_ptr || (op != "+" && op != "-") || (a.p.arr >= 0 && arrs[a.p.arr].dim.size() > 1)) return false;
                if (!step(a.p, b, op == "+" ? 1 : -1)) return false;
                continue;
            }
            const bool sh = op == "<<" || op == ">>";
            Kind c = sh ? a.k : ksize(a.k) == 8 || ksize(b.k) == 8 ? ((ksize(a.k) == 8 && kunsigned(a.k)) || (ksize(b.k) == 8 && kunsigned(b.k)) ? K_U64 : K_I64) : kunsigned(a.k) || kunsigned(b.k) ? K_U32 : K_I32;
            const bool w = ksize(c) == 8, u = kunsigned(c);
            if (sh) {
                if (N[b.n].op != CONST || N[b.n].c >= (w ? 64u : 32u)) return false;
                a.n = mk(op == "<<" ? SHL : u ? SHR : SAR, a.n, -1, N[b.n].c, w); continue;
            }
            const int x = conv(a.n, a.k, c), y = conv(b.n, b.k, c);
            if (x < 0 || y < 0) return false;
            a.k = c;
            if (k == 7 || k == 6) {                                                                 // comparisons of numbers only: they decide loops
                if (N[x].op != CONST || N[y].op != CONST) return false;
                const int64_t sx = w ? (int64_t)N[x].c : (int64_t)(int32_t)N[x].c, sy = w ? (int64_t)N[y].c : (int64_t)(int32_t)N[y].c; const uint64_t ux = N[x].c, uy = N[y].c;
                const bool t = op == "<" ? (u ? ux < uy : sx < sy) : op == ">" ? (u ? ux > uy : sx > sy) : op == "<=" ? (u ? ux <= uy : sx <= sy) : op == ">=" ? (u ? ux >= uy : sx >= sy) : op == "==" ? ux == uy : ux != uy;
                a.n = cst(t); a.k = K_I32; continue;
            }
            a.n = mk(op == "+" ? ADD : op == "-" ? SUB : op == "*" ? MUL : op == "&" ? AND : op == "|" ? OR : XOR, x, y, 0, w);
        }
        return true;
    }
    bool expr(uint32_t& p, Val& v) { return binary(p, v, 1) && !is(p, "?") && !is(p, "&&") && !is(p, "||") && !is(p, "/") && !is(p, "%") && (v.is_ptr || v.n >= 0); }

    // a small static function: its statements, then `return e;`
    bool call(uint32_t& p, Val& v, bool value = true) {
        auto it = fns->find(tx(p));
        for (auto& m : env) if (m.find(tx(p)) != m.end()) return false;
        if (it == fns->end() || depth > 3) return false;
        if (const Sym* h = r.find(tx(p))) if (h->local || h->param) return false;                   // (a variable of that name)
        const Fn f = it->second; Sym rt; bool td = false, ex = false; uint32_t te = f.s;
        if (!r.specs(te, rt, td, ex) || (value && (rt.ptr || rt.dims || rt.vol || !kint(rt.k)))) return false;
        if (!value) while (is(te, "*")) te++;
        r.skip_attrs(te); if (te + 1 != f.lp) return false;                                          // `T name (`
        const uint32_t rp = close(p + 1);
        std::vector<Val> args; uint32_t q = p + 2;
        while (q < rp) { Val a; if (!expr(q, a)) return false; args.push_back(a); if (q < rp) { if (!is(q, ",")) return false; q++; } }
        std::map<std::string, Var, std::less<>> m; m["\x01"] = Var();
        size_t n = 0;
        for (uint32_t s = f.lp + 1; s < f.rp; n++) {
            uint32_t e; Sym t;
            if (n >= args.size() || !type_at(s, e, t) || t.dims || t.ptr || !kint(t.k)) return false;
            int ptr = 0; while (is(e, "*") || is(e, "const") || is(e, "restrict") || is(e, "__restrict")) { ptr += is(e, "*"); e++; }
            if (!id(e) || !(is(e + 1, ",") || e + 1 == f.rp) || ptr > 1) return false;
            Var x; x.k = t.k;
            if (ptr) { if (!args[n].is_ptr || args[n].p.k != t.k || (args[n].p.arr >= 0 && arrs[args[n].p.arr].dim.size() > 1)) return false; x.what = Var::PTR; x.p = args[n].p; }
            else { if (args[n].is_ptr) return false; x.n = conv(args[n].n, args[n].k, t.k); if (x.n < 0) return false; }
            m[std::string(tx(e))] = x; s = e + 1 < f.rp ? e + 2 : f.rp;
        }
        if (n != args.size()) return false;
        env.push_back(std::move(m)); depth++; const bool was = returned; returned = false; ret = Val();
        bool ok = true; uint32_t s = f.lb + 1;
        while (ok && s < f.rb && !returned) ok = stmt(s);
        ok = ok && returned == value && s == f.rb;
        returned = was; depth--; if (!ok) return false;
        env.pop_back(); v = ret; p = rp + 1;
        if (!value) return true;
        if (v.is_ptr || v.n < 0) return false;
        v.n = conv(v.n, prom(v.k), rt.k); v.k = prom(rt.k);
        return v.n >= 0;
    }

    // ---- statements ----
    bool assign(uint32_t& p) {                          // an expression statement without its `;`
        if (is(p, "++") || is(p, "--")) { const bool up = is(p, "++"); p++; LV l; if (!lvalue(p, l)) return false; return bump(l, up); }
        LV l; if (!lvalue(p, l)) return false;
        if (is(p, "++") || is(p, "--")) { const bool up = is(p, "++"); p++; return bump(l, up); }
        const std::string op(tx(p));
        static const char* const ops[] = {"=", "+=", "-=", "*=", "&=", "|=", "^=", "<<=", ">>="};
        if (std::find(std::begin(ops), std::end(ops), op) == std::end(ops)) return false;
        uint32_t q = p + 1; Val v;
        if (!expr(q, v)) return false;
        p = q;
        if (op == "=") return set(l, v);
        Val a = rv(l);
        if (a.is_ptr) { if ((op != "+=" && op != "-=") || !step(a.p, v, op == "+=" ? 1 : -1)) return false; return set(l, a); }
        if (a.n < 0 || v.is_ptr) return false;
        a.k = prom(a.k);
        const Kind c = op.size() == 3 ? a.k : kunsigned(a.k) || kunsigned(v.k) ? K_U32 : K_I32;
        if (ksize(a.k) != 4 || ksize(v.k) != 4) return false;
        if (op.size() == 3) { if (N[v.n].op != CONST || N[v.n].c > 31) return false; a.n = mk(op == "<<=" ? SHL : kunsigned(a.k) ? SHR : SAR, a.n, -1, N[v.n].c); }
        else a.n = mk(op == "+=" ? ADD : op == "-=" ? SUB : op == "*=" ? MUL : op == "&=" ? AND : op == "|=" ? OR : XOR, a.n, v.n);
        a.k = c; return set(l, a);
    }
    bool bump(const LV& l, bool up) {
        Val a = rv(l);
        if (a.is_ptr) { a.p.off += up ? 1 : -1; return set(l, a); }
        if (a.n < 0 || ksize(a.k) > 4) return false;
        a.k = prom(a.k); a.n = mk(up ? ADD : SUB, a.n, cst(1)); return set(l, a);
    }
    bool decl(uint32_t& p) {
        uint32_t q; Sym s; const uint32_t s0 = p;
        if (!type_at(p, q, s) || s.ptr || s.dims || !kint(s.k)) return false;
        const std::string spec = r.text(s0, q);
        guards.insert("__builtin_types_compatible_p(" + spec + ", " + cname(s.k) + ")");
        for (;;) {
            bool ptr = false; if (is(q, "*")) { ptr = true; q++; while (is(q, "const") || is(q, "restrict")) q++; }
            if (!id(q)) return false;
            const std::string nm(tx(q)); Var v; v.k = s.k; v.decl = spec;
            if (env.back().count(nm) || (env.size() == 1 && r.addr_taken.count(nm))) return false;
            q++;
            if (is(q, "[")) {
                if (ptr) return false;
                Arr a; a.k = s.k; long n = 1;
                while (is(q, "[")) { Val d; uint32_t e = q + 1; if (!expr(e, d) || !is(e, "]") || d.is_ptr || N[d.n].op != CONST || N[d.n].c == 0 || N[d.n].c > 256) return false; a.dim.push_back((long)N[d.n].c); n *= (long)N[d.n].c; q = e + 1; }
                if (n > 256 || is(q, "=")) return false;
                a.el.assign((size_t)n, -1); arrs.push_back(a); v.what = Var::ARR; v.arr = (int)arrs.size() - 1;
            } else if (is(q, "=")) {
                uint32_t e = q + 1; Val x; if (!expr(e, x)) return false;
                if (ptr) { if (!x.is_ptr || x.p.k != s.k || (x.p.arr >= 0 && arrs[x.p.arr].dim.size() > 1)) return false; v.what = Var::PTR; v.p = x.p; }
                else { if (x.is_ptr) return false; v.n = conv(x.n, x.k, s.k); if (v.n < 0) return false; }
                q = e;
            } else if (ptr) { v.what = Var::PTR; v.p.k = s.k; v.p.base = "?"; }
            env.back()[nm] = v;
            if (is(q, ",")) { q++; continue; }
            if (!is(q, ";")) return false;
            p = q + 1; return true;
        }
    }
    bool stmt(uint32_t& p) {
        if (++steps > 60000 || N.size() > 6000) return false;
        if (is(p, ";")) { p++; return true; }
        if (is(p, "{")) {
            const uint32_t e = close(p); env.emplace_back(); p++;
            while (p < e && !returned) if (!stmt(p)) return false;
            if (returned && p != e) return false;
            env.pop_back(); p = e + 1; return true;
        }
        if (is(p, "return")) { if (!depth) return false; uint32_t q = p + 1; if (!expr(q, ret) || !is(q, ";")) return false; returned = true; p = q + 1; return true; }
        if (is(p, "do")) {                              // do { .. } while (0)
            uint32_t q = p + 1; if (!is(q, "{") || !stmt(q)) return false;
            if (!is(q, "while") || !is(q + 1, "(") || !is(q + 2, "0") || !is(q + 3, ")") || !is(q + 4, ";")) return false;
            p = q + 5; return true;
        }
        if (is(p, "for") && is(p + 1, "(")) {
            const uint32_t rp = close(p + 1), fe = r.skip_stmt(p); uint32_t q = p + 2;
            env.emplace_back();
            if (is(q, ";")) q++;
            else { uint32_t e; Sym s; if (type_at(q, e, s)) { if (!decl(q)) return false; } else { if (!assign(q) || !is(q, ";")) return false; q++; } }
            uint32_t c0 = q, c1 = q; while (c1 < rp && !is(c1, ";")) c1++;
            for (int it = 0;; it++) {
                uint32_t c = c0; Val t;
                if (it > 16 || !expr(c, t) || c != c1 || t.is_ptr || N[t.n].op != CONST) return false;
                if (!N[t.n].c) break;
                uint32_t b = rp + 1; if (!stmt(b) || b != fe || returned) return false;
                c = c1 + 1;
                while (c < rp) { if (!assign(c)) return false; if (c < rp) { if (!is(c, ",")) return false; c++; } }
            }
            env.pop_back(); p = fe; rows(); return true;
        }
        if (r.T[p].kind == T_ID && !id(p)) { uint32_t e; Sym s; return type_at(p, e, s) && decl(p); }   // (every other keyword ends the block)
        if (id(p) && is(p + 1, ":")) return false;
        { uint32_t e; Sym s; if (type_at(p, e, s)) return decl(p); }
        if (id(p) && is(p + 1, "(")) { Val v; if (!call(p, v, false) || !is(p, ";")) return false; p++; return true; }      // (a function without a value)
        if (!assign(p) || !is(p, ";")) return false;
        p++; return true;
    }

    // ---- groups of four ----
    typedef std::array<int, 4> Four;
    // Values that stand in a row, or at equal distances, in a local array behind a loop: rows to transpose, see across()
    std::map<int, std::vector<Four>> hint; std::set<Four> hinted;
    void rows() {
        for (auto& a : arrs) {
            const int n = (int)a.el.size();
            if (n < 8 || n > 64) continue;
            for (int d : {1, 4, 8}) for (int b = 0; b + 3 * d < n; b++) {
                if (d == 1 && b % 4) continue;
                Four f; bool ok = true; for (int i = 0; i < 4; i++) { f[i] = a.el[b + i * d]; ok &= f[i] >= 0 && N[f[i]].op != CONST; }
                if (ok && hinted.size() < 4000 && hinted.insert(f).second) for (int x : f) hint[x].push_back(f);
            }
        }
    }
    // n with the same low 16 bits, without the extensions in between: those of a sum, product or left shift depend on the low bits of its operands alone
    std::map<int, int> low_of;
    int low(int n) {
        auto it = low_of.find(n); if (it != low_of.end()) return it->second;
        const Nd h = N[n]; int x = n;
        if (h.w) x = n;
        else if (h.op == S16 || h.op == U16) x = low(h.a);
        else if (h.op >= ADD && h.op <= XOR) { const int a = low(h.a), b = low(h.b); x = mk(h.op, a, b); }
        else if (h.op == SHL) { const int a = low(h.a); x = mk(SHL, a, -1, h.c); }
        return low_of[n] = x;
    }
    void add_hint(const Four& f) { if (std::set<int>(f.begin(), f.end()).size() == 4 && hinted.size() < 4000 && hinted.insert(f).second) for (int x : f) hint[x].push_back(f); }
    int load_at(const Ptr& p0, long off) const {       // the load of that place, if the statements have one
        for (size_t i = 0; i < addrs.size(); i++) if (kin(addrs[i].p, p0) && addrs[i].p.off == off) { auto it = same.find({(uint64_t)LOAD, (uint64_t)(uint32_t)-1, (uint64_t)(uint32_t)-1, (uint64_t)i}); return it == same.end() ? -1 : it->second; }
        return -1;
    }
    int two(int a, int b, int imm) {                   // lanes imm of a, a, b, b
        const Four x{V[a].n[imm & 3], V[a].n[imm >> 2 & 3], V[b].n[imm >> 4 & 3], V[b].n[imm >> 6 & 3]};
        auto it = made.find(x); if (it != made.end()) return it->second;
        VN v; v.what = VN::TWO; v.a = a; v.b = b; v.imm = imm; v.n = x; return vn(v);
    }
    // f as a column: f[i] is lane j of row i, for four rows that can be had
    int across(const Four& f, int d) {
        if (std::set<int>(f.begin(), f.end()).size() != 4 || d > 24) return -1;
        bool ld = true; for (int x : f) ld &= N[x].op == LOAD;
        for (int j = 0; j < 4; j++) {
            std::array<Four, 4> R; bool ok = true;
            if (ld) for (int i = 0; i < 4 && ok; i++) { const Ptr& q = addrs[N[f[i]].c].p; for (int k = 0; k < 4 && ok; k++) ok = (R[i][k] = load_at(q, q.off - j + k)) >= 0; }
            else {
                // rows from arrays: the same kind of row for all four, so the n-th hint of each that has it in lane j
                std::array<std::vector<Four>, 4> c;
                for (int i = 0; i < 4; i++) { auto it = hint.find(f[i]); if (it != hint.end()) for (auto& h : it->second) if (h[j] == f[i]) c[i].push_back(h); ok &= !c[i].empty(); }
                if (!ok) continue;
                ok = false;
                for (size_t n = 0; n < c[0].size() && !ok; n++) {
                    for (int i = 0; i < 4; i++) R[i] = c[i][std::min(n, c[i].size() - 1)];
                    std::set<int> u; for (auto& x : R) u.insert(x.begin(), x.end());
                    ok = u.size() == 16;
                    for (int i = 0; i < 4 && ok; i++) ok = build(R[i], d + 1) >= 0;
                }
            }
            if (!ok) continue;
            int v[4]; for (int i = 0; i < 4 && ok; i++) ok = (v[i] = build(R[i], d + 1)) >= 0;
            if (!ok) continue;
            const int hi = j < 2 ? 0x44 : 0xEE, a = two(v[0], v[1], hi), b = two(v[2], v[3], hi);
            return two(a, b, j & 1 ? 0xDD : 0x88);
        }
        return -1;
    }
    struct VN { enum What { LOADV, KONST, BIN, SHIFT, PERM, EXT16, MIX, TWO, WORDS, EVEN, ODD } what; int op = 0, a = -1, b = -1, imm = 0; Kind k = K_NONE; Four n; int reg = -1, uses = 0; };
    std::vector<VN> V; std::map<Four, int> made; std::set<Four> no; int vcost = 0;
    int vn(const VN& v) { V.push_back(v); made.emplace(v.n, (int)V.size() - 1); return (int)V.size() - 1; }
    int perm(int of, const Four& want) {               // want picked out of the lanes of V[of]
        int imm = 0; for (int i = 0; i < 4; i++) { int j = 0; while (j < 4 && V[of].n[j] != want[i]) j++; if (j == 4) return -1; imm |= j << 2 * i; }
        if (imm == 0xE4) return of;
        VN v; v.what = VN::PERM; v.a = of; v.imm = imm; v.n = want; return vn(v);
    }
    int build(const Four& f, int d) {
        auto it = made.find(f);
        if (it != made.end()) return it->second;
        if (no.count(f) || d > 60 || V.size() > 400) return -1;
        const size_t mark = V.size(); const auto keep = made;
        const int x = build1(f, d);
        if (x < 0) { V.resize(mark); made = keep; no.insert(f); }
        return x;
    }
    // both operands of four operations: from one group when they are at most four different values
    bool pair(const Four& l, const Four& rr, int d, int& a, int& b) {
        std::set<int> u(l.begin(), l.end()); u.insert(rr.begin(), rr.end());
        if (u.size() == 4) {
            Four s; std::copy(u.begin(), u.end(), s.begin());
            order(s);
            const int x = build(s, d + 1);
            if (x >= 0) { a = perm(x, l); b = perm(x, rr); if (a >= 0 && b >= 0) return true; }
        }
        a = build(l, d + 1); if (a < 0) return false;
        b = build(rr, d + 1); return b >= 0;
    }
    void order(Four& s) const { bool ld = true; for (int x : s) ld &= N[x].op == LOAD; if (ld) std::sort(s.begin(), s.end(), [&](int p, int q) { const Ptr &a = addrs[N[p].c].p, &b = addrs[N[q].c].p; return a.off != b.off ? a.off < b.off : p < q; }); else std::sort(s.begin(), s.end()); }
    int build1(const Four& f, int d) {
        for (auto& m : made) { bool all = true; for (int x : f) all &= std::find(m.first.begin(), m.first.end(), x) != m.first.end(); if (all) return perm(m.second, f); }
        bool konst = true, eq = true; for (int x : f) { konst &= N[x].op == CONST; eq &= x == f[0]; if (N[x].w) return -1; }
        if (konst && eq) { VN v; v.what = VN::KONST; v.imm = (int)(uint32_t)N[f[0]].c; v.n = f; return vn(v); }
        if (eq) return -1;
        bool same_op = true; for (int x : f) same_op &= N[x].op == N[f[0]].op;
        const Nd h = N[f[0]];
        if (same_op && h.op == LOAD) {
            const Addr& a0 = addrs[h.c]; bool run = true;
            for (int i = 0; i < 4; i++) { const Addr& a = addrs[N[f[i]].c]; run &= kin(a.p, a0.p) && a.p.off == a0.p.off + i; }
            if (run) { VN v; v.what = VN::LOADV; v.op = (int)h.c; v.k = a0.k; v.n = f; return vn(v); }
            // every second byte, the others being read too: eight bytes as four pairs
            bool pairs = a0.k == K_U8; int other = 0;
            for (int i = 0; i < 4; i++) { const Addr& a = addrs[N[f[i]].c]; pairs &= kin(a.p, a0.p) && a.p.off == a0.p.off + 2 * i; }
            if (pairs) for (int o : {1, -1}) { bool all = true; for (int i = 0; i < 4; i++) all &= load_at(a0.p, a0.p.off + 2 * i + o) >= 0; if (all) { other = o; break; } }
            if (pairs && other) {
                const int first = other > 0 ? f[0] : load_at(a0.p, a0.p.off - 1); const Four key{-2, first, -2, -2};
                auto it = made.find(key); int w = it == made.end() ? -1 : it->second;
                if (w < 0) { VN v; v.what = VN::WORDS; v.op = (int)N[first].c; v.n = key; w = vn(v); }
                VN v; v.what = other > 0 ? VN::EVEN : VN::ODD; v.a = w; v.n = f; return vn(v);
            }
        } else if (same_op && h.op >= ADD && h.op <= XOR) {
            Four l, rr; for (int i = 0; i < 4; i++) { l[i] = N[f[i]].a; rr[i] = N[f[i]].b; }
            int a, b; if (pair(l, rr, d, a, b)) { VN v; v.what = VN::BIN; v.op = h.op; v.a = a; v.b = b; v.n = f; return vn(v); }
            if (h.op != SUB) {                           // the operands the other way round, where that gives four of a kind
                for (int i = 1; i < 4; i++) if (N[l[i]].op != N[l[0]].op && N[rr[i]].op == N[l[0]].op) std::swap(l[i], rr[i]);
                if (pair(l, rr, d, a, b)) { VN v; v.what = VN::BIN; v.op = h.op; v.a = a; v.b = b; v.n = f; return vn(v); }
            }
        } else if (same_op && (h.op == SHL || h.op == SHR || h.op == SAR || h.op == S16 || h.op == U16)) {
            bool cnt = true; Four l; for (int i = 0; i < 4; i++) { cnt &= N[f[i]].c == h.c; l[i] = N[f[i]].a; }
            if (cnt) { const int a = build(l, d + 1); if (a >= 0) { VN v; v.what = h.op == S16 || h.op == U16 ? VN::EXT16 : VN::SHIFT; v.op = h.op; v.a = a; v.imm = (int)h.c; v.n = f; return vn(v); } }
        } else {
            bool mix = true; int mask = 0; Four l, rr;
            for (int i = 0; i < 4; i++) { const Nd& n = N[f[i]]; mix &= n.op == ADD || n.op == SUB; if (n.op == SUB) mask |= 1 << i; l[i] = n.a; rr[i] = n.b; }
            if (mix) {
                // (a sum's operands may have been put the other way round than those of the difference next to it)
                for (int i = 0; i < 4; i++) if (N[f[i]].op == ADD) for (int j = 0; j < 4; j++) if (N[f[j]].op == SUB && l[i] == N[f[j]].b && rr[i] == N[f[j]].a) { std::swap(l[i], rr[i]); break; }
                int a, b; if (pair(l, rr, d, a, b)) { VN v; v.what = VN::MIX; v.a = a; v.b = b; v.imm = mask; v.n = f; return vn(v); }
            }
        }
        // the same four in the order of their making (or of their addresses)
        Four s = f; order(s);
        if (s != f && std::set<int>(f.begin(), f.end()).size() == 4) { const int x = build(s, d + 1); if (x >= 0) return perm(x, f); }
        return across(f, d);
    }

    // ---- results ----
    struct Sum { int root; std::vector<int> v; };       // the groups whose lanes add up to N[root]
    std::vector<Sum> sums; std::map<int, int> sum_of;
    struct Put { int addr, v; Kind k; };
    std::vector<Put> puts;
    void terms(int n, std::vector<int>& t, int lim) const { if (N[n].op == ADD && !N[n].w && (int)t.size() < lim) { terms(N[n].a, t, lim); terms(N[n].b, t, lim); } else t.push_back(n); }
    bool sum(int n) {
        if (sum_of.count(n)) return true;
        std::vector<int> t; terms(n, t, 256);
        if (t.size() < 4 || t.size() % 4 || t.size() > 128) { if (t.size() > 2 && getenv("GPUCC_BLOCK_TRACE")) fprintf(stderr, "block: a sum of %zu\n", t.size()); return false; }
        // a group is four terms of one form: neighbours in the source, or the same place in four equal stretches
        for (int way = 0; way < 2; way++) {
            const size_t g = t.size() / 4, mark = V.size(); const auto keep = made; Sum s; s.root = n; bool ok = true;
            for (size_t i = 0; i < g && ok; i++) { Four f; for (size_t j = 0; j < 4; j++) f[j] = way ? t[4 * i + j] : t[g * j + i]; const int v = build(f, 0); ok = v >= 0; if (ok) s.v.push_back(v); else if (getenv("GPUCC_BLOCK_TRACE")) fprintf(stderr, "block: no group for a sum of %zu, way %d:%s\n", t.size(), way, show(f).c_str()); }
            if (ok) { sums.push_back(s); sum_of[n] = (int)sums.size() - 1; return true; }
            V.resize(mark); made = keep; no.clear();
        }
        return false;
    }
    // a result as C text over unsigned temporaries: small arithmetic around sums
    bool text_of(int n, std::string& o, int d) {
        const Nd h = N[n];
        if (d > 12) return false;
        if (h.op == CONST && !h.w) { o = std::to_string(h.c) + "u"; return true; }
        if (h.op == LEAF && !h.w) { o = "(unsigned)" + h.text; return true; }
        if (h.w || h.op == LOAD) return false;
        if (sum(n)) { o = "__gvB" + std::to_string(sum_of[n]); return true; }
        std::string a, b;
        if (!text_of(h.a, a, d + 1) || (h.b >= 0 && !text_of(h.b, b, d + 1))) return false;
        const std::string c = std::to_string(h.c);
        switch (h.op) {
            case ADD: o = "(" + a + " + " + b + ")"; break; case SUB: o = "(" + a + " - " + b + ")"; break; case MUL: o = "(" + a + " * " + b + ")"; break;
            case AND: o = "(" + a + " & " + b + ")"; break; case OR: o = "(" + a + " | " + b + ")"; break; case XOR: o = "(" + a + " ^ " + b + ")"; break;
            case SHL: o = "(" + a + " << " + c + ")"; break; case SHR: o = "(" + a + " >> " + c + ")"; break; case SAR: o = "((unsigned)((int)" + a + " >> " + c + "))"; break;
            case S8: o = "((unsigned)(int)(signed char)" + a + ")"; break; case U8: o = "((unsigned)(unsigned char)" + a + ")"; break;
            case S16: o = "((unsigned)(int)(short)" + a + ")"; break; case U16: o = "((unsigned)(unsigned short)" + a + ")"; break;
            default: return false;
        }
        return true;
    }
    std::string place(const Ptr& p) const {
        std::string s = "((char*)" + p.base;
        for (auto& t : p.t) s += " + " + t.first + " * " + std::to_string(t.second);
        const long b = p.off * ksize(p.k); if (b) s += (b < 0 ? " - " : " + ") + std::to_string(b < 0 ? -b : b);
        return s + ")";
    }
    bool used_behind(const std::string& nm) const { for (uint32_t i = end; i < body_e; i++) if (r.T[i].kind == T_ID && tx(i) == nm) return true; return false; }

    std::string show(const Four& f) const { static const char* const nm[] = {"const", "leaf", "load", "+", "-", "*", "&", "|", "^", "<<", ">>", "sar", "s8", "u8", "s16", "u16", "sx", "zx"}; std::string o; for (int x : f) { o += std::string(" ") + nm[N[x].op]; if (N[x].a >= 0) o += std::string("(") + nm[N[N[x].a].op] + (N[x].b >= 0 ? std::string(",") + nm[N[N[x].b].op] : "") + ")"; } return o; }
    bool finish(uint32_t q, uint32_t e, uint32_t fend, std::string& out, std::string& what) {
        // results in memory: groups of four neighbours, all of them
        std::vector<Store> st = stores;
        if (st.size() % 4) return false;
        std::sort(st.begin(), st.end(), [&](const Store& a, const Store& b) { return addrs[a.addr].p.off < addrs[b.addr].p.off; });
        if (!st.empty() && ksize(addrs[st[0].addr].k) == 2) {
            for (auto& x : st) x.n = low(x.n);
            const std::set<Four> h = hinted; for (auto& f : h) { Four g; for (int i = 0; i < 4; i++) g[i] = low(f[i]); add_hint(g); }
        }
        // (what goes to equal places of four groups may be of one form where neighbours are not)
        for (size_t b = 0; b + 16 <= st.size(); b += 16) for (size_t j = 0; j < 4; j++) add_hint({st[b + j].n, st[b + 4 + j].n, st[b + 8 + j].n, st[b + 12 + j].n});
        for (size_t i = 0; i < st.size(); i += 4) {
            Four f; for (size_t j = 0; j < 4; j++) { f[j] = st[i + j].n; if (addrs[st[i + j].addr].p.off != addrs[st[i].addr].p.off + (long)j) return false; }
            const Kind k = addrs[st[i].addr].k;
            if (ksize(k) < 2) return false;
            const int v = build(f, 0); if (v < 0) { if (getenv("GPUCC_BLOCK_TRACE")) fprintf(stderr, "block: no group for the stores at %ld: %s\n", addrs[st[i].addr].p.off, show(f).c_str()); return false; }
            puts.push_back({st[i].addr, v, k});
        }
        // variables the rest of the function reads
        std::string set1, set2, decls; int no_out = 0;
        for (auto& x : env[0]) {
            const Var& v = x.second;
            if ((v.outer && !v.changed) || !used_behind(x.first)) { if (!v.outer && used_behind(x.first)) return false; continue; }
            if (v.what == Var::ARR) return false;
            if (v.what == Var::PTR) { if (v.p.arr >= 0 || v.p.base == "?") return false; const std::string T = "__typeof__(" + x.first + ")"; if (!v.outer) return false; set1 += T + " __gvO" + std::to_string(no_out) + " = (" + T + ")" + place(v.p) + "; "; }
            else {
                std::string t;
                if (v.n < 0) { if (!v.outer) decls += v.decl + " " + x.first + "; "; continue; }
                if (ksize(v.k) == 8 || !text_of(v.n, t, 0)) return false;
                set1 += "unsigned __gvO" + std::to_string(no_out) + " = " + t + "; ";
            }
            if (!v.outer) decls += v.decl + " " + x.first + "; ";
            set2 += x.first + " = (__typeof__(" + x.first + "))__gvO" + std::to_string(no_out++) + "; ";
        }
        if (sums.empty() && puts.empty()) return false;
        // what it costs: every operation once, loads and stores included
        std::set<int> seen; std::vector<int> todo; int ops = 0;
        for (auto& s : sums) todo.push_back(s.root);
        for (auto& s : st) { todo.push_back(s.n); ops++; }
        while (!todo.empty()) { const int n = todo.back(); todo.pop_back(); if (n < 0 || N[n].op == CONST || N[n].op == LEAF || !seen.insert(n).second) continue; ops++; todo.push_back(N[n].a); todo.push_back(N[n].b); }
        std::vector<bool> live(V.size(), false);
        for (auto& s : sums) for (int v : s.v) live[v] = true;
        for (auto& p : puts) live[p.v] = true;
        for (size_t i = V.size(); i-- > 0;) if (live[i]) { if (V[i].a >= 0) live[V[i].a] = true; if (V[i].b >= 0) live[V[i].b] = true; }
        int cost = 0;
        for (size_t i = 0; i < V.size(); i++) if (live[i]) cost += V[i].what == VN::MIX ? 3 : V[i].what == VN::KONST ? 1 : V[i].what == VN::EXT16 || V[i].what == VN::EVEN ? 2 : V[i].what == VN::BIN && V[i].op == MUL ? 2 : 1;
        for (auto& s : sums) cost += (int)s.v.size() + 5;
        for (auto& p : puts) cost += ksize(p.k) == 2 ? 4 : 1;
        if (getenv("GPUCC_BLOCK_TRACE")) fprintf(stderr, "block: %d operations, %d as vectors\n", ops, cost);
        if (cost * 3 > ops * 2) return false;
        // ---- text ----
        // the groups of a sum are added one after the other: operations like the others
        std::vector<int> total(sums.size());
        for (size_t x = 0; x < sums.size(); x++) {
            int a = sums[x].v[0];
            for (size_t k = 1; k < sums[x].v.size(); k++) { VN v; v.what = VN::BIN; v.op = ADD; v.a = a; v.b = sums[x].v[k]; v.n = Four{-3, (int)x, (int)k, 0}; a = vn(v); live.push_back(true); }
            total[x] = a;
        }
        const int nv = (int)V.size();
        std::vector<int> left(nv, 0), order_; std::vector<char> done(nv, 0), last(nv, 0);
        for (int x = 0; x < nv; x++) if (live[x]) { if (V[x].a >= 0) left[V[x].a]++; if (V[x].b >= 0 && V[x].b != V[x].a) left[V[x].b]++; }
        for (int v : total) last[v] = 1;
        for (auto& x : puts) last[x.v] = 1;
        // the order: of what is ready, the operation that frees most registers; then the one whose operands were made last
        int n_live = 0; for (int x = 0; x < nv; x++) n_live += live[x];
        std::vector<int> when(nv, 0);
        while ((int)order_.size() < n_live) {
            int best = -1, score = -1000000;
            for (int x = 0; x < nv; x++) {
                if (!live[x] || done[x]) continue;
                const int a = V[x].a, b = V[x].b;
                if ((a >= 0 && !done[a]) || (b >= 0 && !done[b])) continue;
                int frees = -1; if (a >= 0 && left[a] == 1 && !last[a]) frees++; if (b >= 0 && b != a && left[b] == 1 && !last[b]) frees++;
                if (V[x].what == VN::KONST) frees = -3;
                const int c = frees * 10000 + (a < 0 ? -5000 : std::max(when[a], b >= 0 ? when[b] : 0)) * 4 - x / 64;
                if (c > score) { score = c; best = x; }
            }
            // (a load or constant is taken for the first operation, in the order of their making, that waits for it)
            if (V[best].a < 0) for (int x = 0; x < nv; x++) if (live[x] && !done[x] && V[x].a >= 0) {
                int w = -1; for (int y : {V[x].a, V[x].b}) if (y >= 0 && !done[y] && V[y].a < 0) { w = y; } else if (y >= 0 && !done[y]) { w = -1; break; }
                if (w >= 0) { best = w; break; }
            }
            done[best] = 1; when[best] = (int)order_.size(); order_.push_back(best);
            if (V[best].a >= 0) left[V[best].a]--;
            if (V[best].b >= 0 && V[best].b != V[best].a) left[V[best].b]--;
        }
        std::vector<std::vector<int>> uses(nv);            // by place in the order, the last first
        for (int k = n_live; k-- > 0;) { const VN& v = V[order_[k]]; if (v.a >= 0) uses[v.a].push_back(k); if (v.b >= 0 && v.b != v.a) uses[v.b].push_back(k); }
        for (int v : total) uses[v].insert(uses[v].begin(), n_live + 1);
        for (auto& x : puts) uses[x.v].insert(uses[x.v].begin(), n_live);
        int owner[16], slots = 0, moves = 0; for (int& x : owner) x = -1;
        std::vector<int> slot(nv, -1);
        std::string o; auto ins = [&](int in, int d, int a, int b, int imm, const std::string& x = std::string()) { Rewriter::ins(o, in, 0, d, a, b, imm, x); };
        auto at = [&](int k) { return "(__gvS + " + std::to_string(16 * k) + ")"; };
        // (XMM0 stays free: a broadcast goes through it, and so do short steps)
        auto get = [&](int keep1, int keep2) -> int {
            int far = -1;
            for (int x = 1; x < 16; x++) { if (owner[x] < 0) return x; if (owner[x] == keep1 || owner[x] == keep2) continue; if (far < 0 || uses[owner[x]].back() > uses[owner[far]].back()) far = x; }
            const int v = owner[far];
            if (slot[v] < 0 && V[v].what != VN::KONST) { slot[v] = slots++; ins(VI_VMOVDQU_ST, 0, far, 0, 0, at(slot[v])); moves++; }
            V[v].reg = -1; owner[far] = -1; return far;
        };
        auto broadcast = [&](int v) { ins(VI_BCAST, V[v].reg, 0, 0, VK_U32, "(" + std::to_string((uint32_t)V[v].imm) + "u)"); };
        auto need = [&](int v, int other) { if (v < 0) return 0; if (V[v].reg < 0) { const int x = get(v, other); owner[x] = v; V[v].reg = x; if (V[v].what == VN::KONST) broadcast(v); else ins(VI_VMOVDQU_LD, x, 0, 0, 0, at(slot[v])); moves++; } return V[v].reg; };
        auto used = [&](int v) { if (v < 0) return; uses[v].pop_back(); if (uses[v].empty()) { owner[V[v].reg] = -1; } };
        for (int k = 0; k < n_live; k++) {
            VN& v = V[order_[k]];
            if (v.what == VN::KONST && v.reg >= 0) continue;
            need(v.a, v.b); need(v.b, v.a);
            const int a = v.a >= 0 ? V[v.a].reg : 0, b = v.b >= 0 ? V[v.b].reg : 0;
            used(v.a); if (v.b != v.a) used(v.b);           // (an operand that ends here gives its register to the result: every form below reads before it writes, or works in XMM0)
            const int d = get(v.a, v.b); owner[d] = order_[k]; v.reg = d;
            switch (v.what) {
                case VN::KONST: broadcast(order_[k]); break;
                case VN::LOADV: ins(v.k == K_U8 ? VI_VPMOVZXBD : v.k == K_I8 ? VI_VPMOVSXBD : v.k == K_U16 ? VI_VPMOVZXWD : v.k == K_I16 ? VI_VPMOVSXWD : VI_VMOVDQU_LD, d, 0, 0, 0, place(addrs[v.op].p)); break;
                case VN::BIN: ins(v.op == ADD ? VI_VPADDD : v.op == SUB ? VI_VPSUBD : v.op == MUL ? VI_VPMULLD : v.op == AND ? VI_VPAND : v.op == OR ? VI_VPOR : VI_VPXOR, d, a, b, 0); break;
                case VN::SHIFT: ins(v.op == SHL ? VI_VPSLLD_I : v.op == SHR ? VI_VPSRLD_I : VI_VPSRAD_I, d, a, 0, v.imm); break;
                case VN::EXT16: ins(VI_VPSLLD_I, d, a, 0, 16); ins(v.op == S16 ? VI_VPSRAD_I : VI_VPSRLD_I, d, d, 0, 16); break;
                case VN::PERM: ins(VI_VPSHUFD, d, 0, a, v.imm); break;
                case VN::TWO: ins(VI_VSHUFPS, d, a, b, v.imm); break;
                case VN::WORDS: ins(VI_VPMOVZXBW, d, 0, 0, 0, place(addrs[v.op].p)); break;
                case VN::EVEN: ins(VI_VPSLLD_I, d, a, 0, 16); ins(VI_VPSRLD_I, d, d, 0, 16); break;
                case VN::ODD: ins(VI_VPSRLD_I, d, a, 0, 16); break;
                case VN::MIX: ins(VI_VPSUBD, 0, a, b, 0); ins(VI_VPADDD, d, a, b, 0); ins(VI_VPBLENDD, d, d, 0, v.imm); break;
            }
        }
        for (auto& x : puts) {                             // (behind every load)
            const int a = need(x.v, -1);
            if (ksize(x.k) == 4) ins(VI_VMOVDQU_ST, 0, a, 0, 0, place(addrs[x.addr].p));
            else { ins(VI_VPSLLD_I, 0, a, 0, 16); ins(VI_VPSRAD_I, 0, 0, 0, 16); ins(VI_VPACKSSDW, 0, 0, 0, 0); ins(VI_VMOVQ_ST, 0, 0, 0, 0, place(addrs[x.addr].p)); }
            used(x.v);
        }
        for (size_t x = 0; x < sums.size(); x++) {
            const int a = need(total[x], -1), t = get(total[x], -1);
            ins(VI_VPSHUFD, 0, 0, a, 0xEE); ins(VI_VPADDD, t, a, 0, 0); ins(VI_VPSHUFD, 0, 0, t, 0x55); ins(VI_VPADDD, t, t, 0, 0);
            o += "unsigned __gvB" + std::to_string(x) + " = __builtin_gpucc_vec(" + std::to_string((int)VI_OUT) + ",0,0," + std::to_string(t) + ",0," + std::to_string((int)VK_U32) + "); ";
            used(total[x]);
        }
        if ((cost + moves) * 3 > ops * 2) return false;
        if (slots) o = "char __gvS[" + std::to_string(16 * slots) + "]; " + o;
        std::string g; for (auto& x : guards) g += (g.empty() ? "" : " && ") + x;
        const std::string all = r.text(q, fend + 1), rest = r.text(e, fend);
        out = "{ if (" + (g.empty() ? "1" : g) + ") { " + decls + "{ " + o + set1 + set2 + "} " + rest + " } else " + all + " }";
        what = "straight-line code: " + std::to_string(ops) + " operations as " + std::to_string(cost) + " on vectors of 4 (" + std::to_string(moves) + " moves), " + std::to_string(sums.size()) + " sum(s), " + std::to_string(puts.size()) + " group(s) of stores";
        return true;
    }
};

inline bool Rewriter::block(uint32_t q, uint32_t fend, std::string& out, std::string& what) {
    BlockVec b(*this);
    return b.run(q, fend, block_fn, out, what);
}
}  // namespace gpucc_vec
