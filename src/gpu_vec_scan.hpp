// gpu_vec_scan.hpp: loops that run until an element ends them (docs/vectorize.md, "Loops that end at an element").
//
//     while (i < n && a[i] == b[i]) i++;                      for (..; i < n; i++) if (p[i] == ' ' || p[i] == '\t') break;
//     while (*p && *p != '"') p++;                            while (ip > anchor && match > low && ip[-1] == match[-1]) { ip--; match--; len++; }
//
// In front of the loop goes code that runs ahead to the first element that ends it, 32 bytes at a time; the loop stays as it was written and finds itself there.
// So nothing has to be understood but: which variables step by one, what bounds them, and which elements the condition reads.
//
// Most such loops end after a few elements. So the loop itself takes the first steps, with nothing added but a count, and only if it is still
// running then are bounds, pointers and vectors set up.
//
// Reading ahead: the source reads an element only if all before it let the loop go on. A vector is read only where it stays inside the page of the element in front of it,
// which was read; across the end of a page it goes element by element.
//
// Loops with one element, one comparison and a bound are left to src/gpu_ir_search.cuh, which does the same on the finished registers.
#pragma once

namespace gpucc_vec {

struct Rewriter::Scan {
    using Step = ScanStep; using Leaf = ScanLeaf;
    struct Elem { std::string text; Kind k; int dir; };
    std::vector<Step> steps; std::vector<Leaf> leaves; std::vector<Elem> elems;
    std::vector<std::string> counts, guards;
};

// Splits the condition [a, b) into terms that all have to hold.
inline bool Rewriter::scan_terms(Scan& sc, uint32_t a, uint32_t b, bool neg, int depth) {
    while (b > a + 1 && is(a, "(") && match_close(a) == b - 1) { a++; b--; }
    if (a >= b || depth > 12) return false;
    if (is(a, "!") && is(a + 1, "(") && match_close(a + 1) == b - 1) return scan_terms(sc, a + 2, b - 1, !neg, depth + 1);
    uint32_t or_at = 0, and_at = 0, bit_at = 0;
    for (uint32_t t = a; t < b; t = skip_group(t)) { if (is(t, "?") || is(t, ",")) return false; if (is(t, "||") && !or_at) or_at = t; if (is(t, "&&") && !and_at) and_at = t; if (is(t, "&") && t > a && !bit_at) bit_at = t; }
    const uint32_t at = or_at ? (neg ? or_at : 0) : neg ? 0 : and_at;
    if (at) return scan_terms(sc, a, at, neg, depth + 1) && scan_terms(sc, at + 1, b, neg, depth + 1);
    // `(p > start) & (q > low)`
    if (!neg && !or_at && !and_at && bit_at && is(a, "(") && match_close(a) == bit_at - 1 && is(bit_at + 1, "(") && match_close(bit_at + 1) == b - 1) {
        auto rel = [&](uint32_t x, uint32_t e) { for (uint32_t t = x; t < e; t = skip_group(t)) if (is(t, "<") || is(t, ">") || is(t, "<=") || is(t, ">=") || is(t, "==") || is(t, "!=")) return true; return false; };
        if (rel(a + 1, bit_at - 1) && rel(bit_at + 2, b - 1)) return scan_terms(sc, a, bit_at, neg, depth + 1) && scan_terms(sc, bit_at + 1, b, neg, depth + 1);
    }
    sc.leaves.push_back({a, b, neg});
    return sc.leaves.size() <= 12;
}
// `v++`, `--v`, `v += 1`, ..: tokens [a, b)
inline bool Rewriter::scan_step(Scan& sc, uint32_t a, uint32_t b, bool pre) {
    uint32_t v = a; int dir = 0;
    if (b == a + 2 && (is(a, "++") || is(a, "--"))) { v = a + 1; dir = is(a, "++") ? 1 : -1; }
    else if (b == a + 2 && (is(a + 1, "++") || is(a + 1, "--"))) dir = is(a + 1, "++") ? 1 : -1;
    else if (b == a + 3 && (is(a + 1, "+=") || is(a + 1, "-=")) && is(a + 2, "1")) dir = is(a + 1, "+=") ? 1 : -1;
    if (!dir || !is_name(v)) return false;
    const Sym* y = find(tx(v));
    if (!y || !y->local || y->vol || y->is_typedef || y->path || addr_taken.count(tx(v)) || y->k == K_NONE) return false;
    const bool ptr = y->ptr == 1 && y->dims == 0;
    if (!ptr && (y->ptr || y->dims || !kint(y->k) || ksize(y->k) < 4)) return false;
    for (auto& s : sc.steps) if (s.name == tx(v)) return false;
    Scan::Step s; s.name = std::string(tx(v)); s.dir = dir; s.ptr = ptr; s.k = y->k; s.pre = pre;
    sc.steps.push_back(s);
    return true;
}
inline const ScanStep* Rewriter::scan_of(const Scan& sc, uint32_t t) const {
    if (T[t].kind != T_ID || (t > 0 && (is(t - 1, ".") || is(t - 1, "->")))) return nullptr;
    for (auto& s : sc.steps) if (tx(t) == s.name) return &s;
    return nullptr;
}
// [a, b): names that do not change, numbers, + - * and parentheses
inline bool Rewriter::scan_still(const Scan& sc, uint32_t a, uint32_t b, bool& sgn) const {
    if (a >= b) return false;
    for (uint32_t t = a; t < b; t++) {
        if (T[t].kind == T_NUM) { for (char c : tx(t)) if (c == 'u' || c == 'U' || c == '.') sgn = false; continue; }
        if (is(t, "+") || is(t, "-") || is(t, "*") || is(t, "(") || is(t, ")")) continue;
        if (T[t].kind != T_ID || scan_of(sc, t) || keyword(tx(t)) || is(t + 1, "(")) return false;
        const Sym* y = find(tx(t));
        if (!y || y->vol || y->is_typedef || y->k == K_NONE || y->path) return false;
        if (y->ptr + y->dims == 0 && (!kint(y->k) || kunsigned(y->k))) sgn = false;
        if (is(t + 1, ".") || is(t + 1, "->") || is(t + 1, "[")) return false;
    }
    return true;
}
// A term without elements: `i < n`, `p != end`, `n`. Adds how many steps it allows.
inline bool Rewriter::scan_bound(Scan& sc, const ScanLeaf& l) {
    uint32_t op = 0;
    for (uint32_t t = l.a; t < l.b; t = skip_group(t)) if (is(t, "<") || is(t, ">") || is(t, "<=") || is(t, ">=") || is(t, "!=") || is(t, "==")) { if (op) return false; op = t; }
    std::string rel = op ? std::string(tx(op)) : "!="; std::string other = "0";
    uint32_t va = l.a, vb = op ? op : l.b, ea = op ? op + 1 : 0, eb = l.b;
    auto strip = [&](uint32_t& a, uint32_t& b) { while (b > a + 1 && is(a, "(") && match_close(a) == b - 1) { a++; b--; } };
    strip(va, vb); if (op) strip(ea, eb);
    auto flip = [](const std::string& r) { return r == "<" ? ">" : r == ">" ? "<" : r == "<=" ? ">=" : r == ">=" ? "<=" : r; };
    auto moving = [&](uint32_t a, uint32_t b) -> const Scan::Step* {
        if (b == a + 1) return scan_of(sc, a);
        if (b == a + 2 && (is(a, "++") || is(a, "--"))) { const Scan::Step* s = scan_of(sc, a + 1); return s && s->pre ? s : nullptr; }
        return nullptr;
    };
    const Scan::Step* v = moving(va, vb);
    if (!v && op) { v = moving(ea, eb); if (v) { std::swap(va, ea); std::swap(vb, eb); rel = flip(rel); } }
    if (!v) return false;
    if (l.neg) rel = rel == "<" ? ">=" : rel == ">=" ? "<" : rel == ">" ? "<=" : rel == "<=" ? ">" : rel == "==" ? "!=" : "==";
    bool sgn = true;
    if (op) { if (!scan_still(sc, ea, eb, sgn)) return false; other = text(ea, eb); }
    if (v->ptr) {       // the other side must be a pointer to the same: its first name is one
        if (!op) return false;
        const Sym* y = T[ea].kind == T_ID ? find(tx(ea)) : nullptr;
        if (!y || y->ptr + y->dims != 1 || y->k != v->k) return false;
        for (uint32_t t = ea + 1; t < eb; t++) if (T[t].kind == T_ID) { const Sym* z = find(tx(t)); if (!z || z->ptr + z->dims) return false; }
    } else {
        for (uint32_t t = ea; t < eb; t++) if (T[t].kind == T_ID) { const Sym* z = find(tx(t)); if (!z || z->ptr + z->dims) return false; }
        if (kunsigned(v->k) || !sgn) { sc.guards.push_back("(long)(" + v->name + ") >= 0"); if (op) sc.guards.push_back("(long)(" + other + ") >= 0"); }
    }
    const bool up = v->dir > 0;
    if (!(rel == "!=" || (up && (rel == "<" || rel == "<=")) || (!up && (rel == ">" || rel == ">=")))) return false;
    const std::string A = up ? other : v->name, B = up ? v->name : other;
    std::string c = v->ptr ? "(long)((" + A + ") - (" + B + "))" : "((long)(" + A + ") - (long)(" + B + "))";
    const int more = (rel == "<=" || rel == ">=" ? 1 : 0) - (v->pre ? 1 : 0);
    if (more) c += more > 0 ? " + 1" : " - 1";
    sc.counts.push_back(c);
    return true;
}
// A term with elements: its text, with `__gvE<k>` for the k-th element. False: something in it is not understood.
inline bool Rewriter::scan_looks(Scan& sc, const ScanLeaf& l, std::string& out, bool& any) {
    any = false;
    for (uint32_t t = l.a; t < l.b;) {
        uint32_t e0 = t, e1 = 0; const Scan::Step* s = nullptr; Kind k = K_NONE;
        const bool operand = t > l.a && ((T[t - 1].kind == T_ID && !keyword(tx(t - 1))) || T[t - 1].kind == T_NUM || T[t - 1].kind == T_STR || is(t - 1, ")") || is(t - 1, "]"));
        if (is(t, "*") && !operand) {                           // `*p`, `*(p + 2)`
            uint32_t p = t + 1, q = t + 2;
            if (is(p, "(")) { q = match_close(p) + 1; p++; }
            if (q > l.b || !(s = scan_of(sc, p)) || !s->ptr || s->pre) return false;
            bool sgn = true;
            if (q > t + 2) { if (!(is(p + 1, ")") || ((is(p + 1, "+") || is(p + 1, "-")) && scan_still(sc, p + 2, q - 1, sgn)))) return false; }
            k = s->k; e1 = q;
        } else if (is_name(t) && is(t + 1, "[")) {
            e1 = match_close(t + 1) + 1;
            if (e1 > l.b || is(e1, "[") || is(e1, ".") || is(e1, "->") || is(e1, "(")) return false;
            const Scan::Step* b = scan_of(sc, t);
            const Sym* y = find(tx(t));
            if (!y || y->vol || y->is_typedef || y->k == K_NONE || y->ptr + y->dims != 1) return false;
            k = y->k;
            bool sgn = true;
            if (b) { if (b->pre || !scan_still(sc, t + 2, e1 - 1, sgn)) return false; s = b; }
            else {
                for (uint32_t j = t + 2; j < e1 - 1; j++) if (const Scan::Step* x = scan_of(sc, j)) {      // `a[i]`, `a[i + k - 1]`: a term of its own
                    if (s || x->ptr || !(is(j - 1, "[") || is(j - 1, "+")) || !(is(j + 1, "]") || is(j + 1, "+") || is(j + 1, "-"))) return false;
                    s = x;
                } else if (!(is(j, "+") || is(j, "-") || T[j].kind == T_NUM || (T[j].kind == T_ID && !keyword(tx(j)) && scan_still(sc, j, j + 1, sgn) && find(tx(j))->ptr + find(tx(j))->dims == 0 && kint(find(tx(j))->k)))) return false;
                if (!s) return false;
                // (unsigned 32-bit arithmetic may wrap inside the subscript)
                if (e1 - t > 4) { if (!sgn || kunsigned(s->k)) return false; }
            }
        }
        if (e1) {
            if (is(e1, "++") || is(e1, "--") || is(e1, "=")) return false;
            std::string x = text(e0, e1);
            if (s->pre) { x.clear(); for (uint32_t j = e0; j < e1; j++) x += scan_of(sc, j) == s ? "(" + s->name + (s->dir > 0 ? " + 1)" : " - 1)") : std::string(tx(j)) + " "; }
            int at = -1;
            for (size_t i = 0; i < sc.elems.size(); i++) if (sc.elems[i].text == x) at = (int)i;
            if (at < 0) { at = (int)sc.elems.size(); sc.elems.push_back({x, k, s->dir}); }
            out += " __gvE" + std::to_string(at) + "[__gvJ] "; any = true;
            t = e1; continue;
        }
        if (scan_of(sc, t) || is(t, "++") || is(t, "--") || is(t, "?") || is(t, "=") || (T[t].kind == T_PUNCT && T[t].len > 1 && T[t].c0 != '<' && T[t].c0 != '>' && s_last(t) == '=' && !is(t, "==") && !is(t, "!=")) || is(t, "<<=") || is(t, ">>=")) return false;
        if (T[t].kind == T_STR && T[t].c0 != '\'') return false;
        if (is_name(t)) { const Sym* y = find(tx(t)); if (!y || (!y->is_typedef && (is(t + 1, "(") || y->vol || y->ptr || y->dims))) return false; if (is(t + 1, ".") || is(t + 1, "->")) return false; }
        out += std::string(tx(t)) + " "; t++;
    }
    return true;
}

// The loop at token i (`for` or `while`). True: `out` replaces the tokens [i, end).
inline bool Rewriter::scan(uint32_t i, uint32_t fend, std::string& out, uint32_t& end, std::string& what) {
    if (!opt.scan || !is(i + 1, "(")) return false;
    const bool isfor = is(i, "for");
    const uint32_t lp = i + 1, rp = match_close(lp);
    end = skip_stmt(i);
    if (rp >= fend || end > fend) return false;
    Scan sc;
    scopes.emplace_back();
    struct Pop { Rewriter* r; ~Pop() { r->scopes.pop_back(); } } pop{this};
    uint32_t c0 = lp + 1, c1 = rp, s2 = rp; std::string init;
    std::vector<std::pair<uint32_t, uint32_t>> steps;
    auto list = [&](uint32_t a, uint32_t b) { for (uint32_t t = a, x = a; t <= b; t = t < b ? skip_group(t) : t + 1) if (t == b || is(t, ",")) { if (t > x) steps.push_back({x, t}); x = t + 1; } };
    if (isfor) {
        uint32_t s1 = lp + 1; while (s1 < rp && !is(s1, ";")) s1 = skip_group(s1);
        s2 = s1 + 1; while (s2 < rp && !is(s2, ";")) s2 = skip_group(s2);
        if (s2 >= rp) return false;
        init = text(lp + 1, s1); c0 = s1 + 1; c1 = s2;
        uint32_t q = lp + 1; Sym b; bool td = false, ex = false;
        if (q < s1 && is_id(q) && specs(q, b, td, ex)) { uint32_t d = lp + 1; if (td || ex || !decl(d, true)) return false; }
        list(s2 + 1, rp);
    }
    // ---- the body: nothing but steps and one `if (..)` that leaves ----
    uint32_t b0 = rp + 1, b1 = end, e0 = 0, e1 = 0;
    if (is(b0, "{")) { b0++; b1--; }
    for (uint32_t t = b0; t < b1;) {
        const uint32_t n = skip_stmt(t);
        if (is(t, ";")) { t = n; continue; }
        if (is(t, "if") && is(t + 1, "(")) {
            if (e0 || (!isfor && !steps.empty())) return false;
            const uint32_t q = match_close(t + 1);
            e0 = t + 2; e1 = q;
            uint32_t x = q + 1;                                // the arm ends in a jump
            if (is(skip_stmt(x), "else") && skip_stmt(x) < n) return false;
            if (is(x, "{")) { uint32_t last = x; for (x++; x < n - 1; x = skip_stmt(x)) last = x; x = last; }
            if (!(is(x, "break") || is(x, "return") || is(x, "goto"))) return false;
        } else { if (!is(n - 1, ";")) return false; list(t, n - 1); }
        t = n;
    }
    // `while (++len != limit)`
    for (uint32_t t = c0; t < c1; t++) if ((is(t, "++") || is(t, "--")) && is_name(t + 1)) { if (isfor || !steps.empty() || !(t == c0 || (is(t - 1, "(")) ) || !scan_step(sc, t, t + 2, true)) return false; break; }
    for (auto& x : steps) if (!scan_step(sc, x.first, x.second, false)) return false;
    if (sc.steps.empty() || sc.steps.size() > 5) return false;
    if (c1 > c0 && !scan_terms(sc, c0, c1, false, 0)) return false;
    if (e0 && !scan_terms(sc, e0, e1, true, 0)) return false;
    // ---- the terms ----
    std::string small; std::vector<std::pair<uint32_t, uint32_t>> at; std::vector<bool> neg; int looks = 0;
    for (auto& l : sc.leaves) {
        bool any = false; std::string t;
        bool moves = false; for (uint32_t x = l.a; x < l.b; x++) if (is(x, "*") || is(x, "[")) moves = true;
        if (!moves || !scan_looks(sc, l, t, any) || !any) { if (any || !scan_bound(sc, l)) return false; continue; }
        const uint32_t b = (uint32_t)small.size();
        small += "(" + t + ")\n"; at.push_back({b, (uint32_t)small.size()}); neg.push_back(l.neg); looks++;
    }
    if (!looks || sc.elems.empty() || sc.elems.size() > 4) return false;
    for (auto& e : sc.elems) if (e.dir != sc.elems[0].dir || ksize(e.k) != ksize(sc.elems[0].k)) return false;
    const bool up = sc.elems[0].dir > 0;
    byte_lane = ksize(sc.elems[0].k);
    if (looks == 1 && sc.elems.size() == 1 && !sc.counts.empty() && small.find("&&") == std::string::npos && small.find("||") == std::string::npos && (byte_lane >= 4 || small.find("==") != std::string::npos || small.find("!=") != std::string::npos)) return false;
    // ---- the condition over the elements `__gvEk[__gvJ]`, as a tree ----
    const std::string id = std::to_string(loop_id);
    static const std::vector<std::string> en = [] { std::vector<std::string> v; for (int x = 0; x < 4; x++) v.push_back("__gvE" + std::to_string(x)); return v; }();
    for (size_t x = 0; x < sc.elems.size(); x++) { Sym y; y.k = sc.elems[x].k; y.ptr = 1; y.local = true; scopes.back()[en[x]] = y; }
    N.clear(); refs.clear(); irefs.clear(); temps.clear(); stmts.clear(); scal_names.clear(); idx_names.clear(); cast_checks.clear(); path_via.clear(); row_ptrs.clear(); must.clear(); must_store.clear();
    fail = false; in_idx = false; in_cond = false; why.clear(); uses_counter = false; loop_down = false; line_par.clear();
    std::vector<Tok> st; lex(small, st);
    const std::string_view s_all = s; T.swap(st); s = small;
    struct Back { Rewriter* r; std::vector<Tok>* t; std::string_view v; ~Back() { r->T.swap(*t); r->s = v; } } back{this, &st, s_all};
    var = "__gvJ"; var_k = K_I64; lim = (uint32_t)T.size(); pos = 0;
    std::vector<int> conds;
    for (size_t x = 0; x < at.size(); x++) {
        const int n = ternary();
        if (n < 0 || fail) return false;
        conds.push_back(neg[x] ? mk(Node::LNOT, n, -1, N[n].t0) : n);
        for (auto& m : N) if (m.op == Node::REF && m.cond_ctx && !must.count(m.ref)) return false;      // (`a[i] == x || b[i] == y`: b[i] may never have been read)
        if (neg[x] && !is_mask(N[n].op)) N[conds.back()].a = against_zero(Node::NE, n);
    }
    if (pos != lim || !irefs.empty()) return false;
    byte_temp.clear(); byte_guard.clear();
    const bool narrow = byte_lane <= 2;
    int n_ne = 0;
    for (int& c : conds) {
        if (narrow) c = byte_mask(c);
        else { c = tymask(c); if (c >= 0 && !fail && ksize(N[c].k) != byte_lane) c = -1; }
        if (c < 0 || fail) return false;
        if (!narrow && N[c].op == Node::LNOT && kint(N[c].k) && (N[N[c].a].op == Node::EQ || N[N[c].a].op == Node::NE)) { c = N[c].a; N[c].op = N[c].op == Node::EQ ? Node::NE : Node::EQ; }
        n_ne += N[c].op == Node::NE && kint(N[c].k);
    }
    const bool leave = n_ne == (int)conds.size();              // collect the lanes that end the loop (any), or those that go on (all)
    if (leave) for (int c : conds) N[c].op = Node::EQ;
    // ---- the vector ----
    inv_slot.clear(); spill_decls.clear(); neg_reg = -1; inv_reg.clear(); load_reg.clear(); wide_reg.clear(); ref_uses.clear(); held.clear(); pre.clear(); body.clear(); post.clear(); ones_reg = -1;
    free_regs = 0xFFFFu; temp_regs = 0; cur_copy = 0; lap_off = -1; no_j = false; halve = false; counter_reg = -1;
    const int V = 32 / byte_lane;
    vf = V; wide = true; byte_base = up ? 0 : -(V - 1);
    pname = "__gvP" + id + "_"; jname = up ? "__gvJ" + id : "(-__gvJ" + id + ")";
    for (auto& r : refs) { r.group = r.name.back() - '0'; if (r.off) { byte_base = 0; return false; } }
    for (int c : conds) count_refs(c);
    int acc = -1;
    for (int c : conds) {
        const R m = gen(c);
        if (fail) break;
        if (acc < 0) { acc = m.r; if (!m.owned) { acc = alloc(false); ins(body, VI_VMOVAPS, 1, acc, 0, m.r, 0); } }
        else { ins(body, leave ? VI_VPOR : VI_VPAND, 1, acc, acc, m.r, 0); release(m.r, m.owned); }
    }
    byte_base = 0;
    if (fail) return false;
    // ---- the text ----
    const std::string J = "__gvJ" + id, C = "__gvC" + id, L = "__gvL" + id, Q = "__gvQ" + id, W = "__gvW" + id;
    std::string one = small;                                   // the condition for one element
    for (size_t p = 0; (p = one.find("[__gvJ]", p)) != std::string::npos;) { const std::string r = std::string(1, one[p - 1]) + (up ? "[" : "[-") + J + "]"; one.replace(p - 1, 8, r); p += r.size(); }
    for (size_t p = 0; (p = one.find("__gvE", p)) != std::string::npos;) { one.replace(p, 5, pname); p += pname.size(); }
    std::string go;
    { size_t b = 0; for (size_t x = 0; x < at.size(); x++) { const size_t e = one.find('\n', b); go += std::string(x ? " && " : "") + (neg[x] ? "!" : "") + one.substr(b, e - b); b = e + 1; } }
    std::string g, decls, l;
    for (auto& s1 : sc.steps) l += "," + s1.name;
    g = "__builtin_gpucc_vec(" + std::to_string((int)VI_ISREG) + ",0,0,0,0,0" + l + ")";
    for (auto& e : sc.elems) g += " && " + kcheck(e.text, e.k);
    for (auto& nm : scal_names) g += " && " + kcheck(nm, find(nm)->k);
    for (auto& c : cast_checks) g += " && " + c;
    for (auto& s1 : sc.steps) if (!s1.ptr) g += " && " + kcheck(s1.name, s1.k);
    for (auto& x : sc.guards) g += " && " + x;
    const std::string z = std::to_string(byte_lane);
    bool pre = false; for (auto& s1 : sc.steps) pre |= s1.pre;
    const int FIRST = 6, ahead = pre ? FIRST : 0;             // (`while (++v != n)`: the condition steps itself, the first elements are looked at by number)
    decls = "long " + J + " = 0, " + C + " = " + (sc.counts.empty() ? "0x7fffffffffffL" : sc.counts[0]) + "; ";
    for (size_t x = 1; x < sc.counts.size(); x++) decls += "if (" + sc.counts[x] + " < " + C + ") " + C + " = " + sc.counts[x] + "; ";
    std::string ptrs, room;
    for (size_t x = 0; x < sc.elems.size(); x++) {
        const std::string p = pname + std::to_string(x);
        ptrs += "const " + std::string(cname(sc.elems[x].k)) + "* " + p + " = (const " + cname(sc.elems[x].k) + "*)&(" + sc.elems[x].text + "); ";
        // how many elements from this one on lie in the page of the one before
        const std::string q = up ? "(4095 - (((long)(" + p + " + " + J + ") - 1) & 4095)) / " + z : "(((long)(" + p + " - " + J + ") + " + z + ") & 4095) / " + z;
        room += (x ? "__gvN = " + q + "; if (__gvN < " + L + ") " + L + " = __gvN; " : "long " + L + " = " + q + ", __gvN; ");
    }
    std::string ask;
    for (auto& x : byte_guard) ask += " && " + x;
    const std::string vs = std::to_string(V);
    std::string mm; ins(mm, VI_VPMOVMSKB, 1, 0, 0, acc, 0); mm = mm.substr(0, mm.find(';'));
    std::string t = decls + "if (" + C + " >= " + std::to_string(V + ahead) + ask + ") { " + ptrs + (ahead ? "while (" + J + " < " + std::to_string(ahead) + " && " + go + ") " + J + "++; " : std::string()) + "if (" + J + " == " + std::to_string(ahead) + ") { " + spill_decls + this->pre +
        "unsigned " + W + " = 0; " + C + " -= " + vs + "; for (;;) { " + room + L + " += " + J + " - " + vs + "; if (" + L + " > " + C + ") " + L + " = " + C + "; while (" + J + " <= " + L + ") { " + body + W + " = " + mm + (leave ? "" : " ^ 0xffffffffu") + "; if (" + W + ") break; " + J + " += " + vs + "; } " +
        "if (" + W + ") { " + J + " += " + (up ? "__builtin_ctz(" : "__builtin_clz(") + W + ")" + (byte_lane > 1 ? " / " + z : std::string()) + "; break; } if (" + J + " > " + C + ") break; " +
        "long " + Q + " = " + J + " + " + vs + "; while (" + J + " < " + Q + " && " + go + ") " + J + "++; if (" + J + " < " + Q + ") break; } ";
    ins(t, VI_VZEROUPPER, 0, 0, 0, 0, 0);
    t += "} ";
    for (auto& s1 : sc.steps) t += s1.name + (s1.dir > 0 ? " += " : " -= ") + J + "; ";
    t += "} ";
    T.swap(st); s = s_all;                                      // (the source's own tokens again, for the loop as it was)
    const std::string rest = isfor ? "for (; " + text(c0, c1) + "; " + text(s2 + 1, rp) + ") " + text(rp + 1, end) : text(i, end);
    std::string first;
    const std::string F = "__gvK" + id;
    if (!pre) {
        first = "int " + F + " = " + std::to_string(FIRST) + "; while (" + F + (c1 > c0 ? " && (" + text(c0, c1) + ")" : std::string()) + (e0 ? " && !(" + text(e0, e1) + ")" : std::string()) + ") { " + F + "--; ";
        for (auto& x : steps) first += text(x.first, x.second) + "; ";
        first += "} ";
    }
    T.swap(st); s = small;
    out = "{ " + (init.empty() ? std::string() : init + "; ") + first;
    if (pre) out += "if (" + g + ") { " + t + "} " + rest + " }";
    else if (e0) out += "if (!" + F + " && " + g + ") { " + t + "} " + rest + " }";
    else out += "if (!" + F + ") { if (" + g + ") { " + t + "} " + rest + " } }";       // (ended already: nothing is left to do)
    what = "loop that ends at an element: looks ahead " + vs + " elements at a time, " + std::to_string(sc.elems.size()) + " element(s) per step";
    loop_id++;
    return true;
}

}  // namespace gpucc_vec
