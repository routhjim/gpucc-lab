// gpu_vec_word.hpp: loops over bytes and words computed in lanes of 16 bits, 16 elements per vector (docs/vectorize.md, "Lanes of 16 bits").
//
// C computes `(5 * a[i] + b[i] + 16) >> 5` over bytes in `int`. Where every value that a shift, a clip or a product looks at fits 16 bits, lanes of
// 16 bits give the same result with half the instructions, and a sum of products is vpmaddwd. Whether they fit is found by interval arithmetic from
// the types of the elements; factors that are only known at run time (the weights of an interpolation) are tested in front of the vectors.
//
// Members of Rewriter (gpu_vec_rewrite.hpp); nothing here knows about the GPU.
#pragma once

namespace gpucc_vec {

inline Rewriter::Range Rewriter::range(int n) const {
    Range none;
    if (n < 0) return none;
    const Node& nd = N[n];
    if (!kint(nd.k) || ksize(nd.k) > 4) return none;
    auto full = [](Kind k) -> Range {
        static const long lo[] = {-128, 0, -32768, 0, -2147483648L, 0}, hi[] = {127, 255, 32767, 65535, 2147483647L, 4294967295L};
        Range r; r.ok = true; r.lo = lo[k]; r.hi = hi[k]; return r;
    };
    const Range all = full(nd.k);
    // the value as computed without a limit; outside the type it wraps (or the source is undefined): then anything is possible
    auto fit = [&](__int128 lo, __int128 hi) { Range r = all; if (lo >= all.lo && hi <= all.hi) { r.lo = (long)lo; r.hi = (long)hi; } return r; };
    auto ones = [](long v) { long m = 1; while (m <= v) m <<= 1; return m - 1; };      // the smallest 2^k - 1 that is not below v
    Range a, b;
    switch (nd.op) {
        case Node::LIT: return fit(nd.ival > 0xFFFFFFFFull ? (__int128)1 << 40 : (__int128)nd.ival, nd.ival > 0xFFFFFFFFull ? (__int128)1 << 40 : (__int128)nd.ival);
        case Node::REF: case Node::SCAL: return all;
        case Node::TEMP: { auto it = temp_range.find(nd.ref); return it != temp_range.end() && it->second.ok ? it->second : all; }
        case Node::CLIP: { Range r; r.ok = true; r.lo = 0; r.hi = 255; return r; }
        case Node::AVG: return full(K_U8);
        case Node::CONV: case Node::CAST:
            a = range(nd.a);
            if (!a.ok) return none;
            if (!a.sym.empty()) return ksize(nd.k) == 4 ? a : all;
            return fit(a.lo, a.hi);
        case Node::NEG: a = range(nd.a); return a.ok && a.sym.empty() ? fit(-(__int128)a.hi, -(__int128)a.lo) : all;
        case Node::BNOT: a = range(nd.a); return a.ok && a.sym.empty() && !kunsigned(nd.k) ? fit(-1 - a.hi, -1 - a.lo) : all;
        case Node::ABS: {
            a = range(nd.a);
            if (!a.ok || !a.sym.empty()) return all;
            return fit(a.lo > 0 ? a.lo : a.hi < 0 ? -a.hi : 0, std::max(-a.lo, a.hi));
        }
        case Node::COND: {
            a = range(nd.a); b = range(nd.b);
            return a.ok && b.ok && a.sym.empty() && b.sym.empty() ? fit(std::min(a.lo, b.lo), std::max(a.hi, b.hi)) : all;
        }
        case Node::MUL: {
            // a factor known at run time: the other one must not be negative
            for (int s = 0; s < 2; s++) {
                const int c = s ? nd.a : nd.b, x = s ? nd.b : nd.a;
                if (word_on && N[c].inv && N[c].k == K_I32 && nd.k == K_I32 && !N[x].inv && range(c).in(-2147483648L, 2147483647L) && !range(c).in(-65535, 65535)) {
                    a = range(x);
                    if (!a.in(0, 65535)) return all;
                    Range r; r.ok = true; r.sym[ntext(c)] = a.hi; return r;
                }
            }
            a = range(nd.a); b = range(nd.b);
            if (!a.ok || !b.ok || !a.sym.empty() || !b.sym.empty()) return all;
            const __int128 p[4] = {(__int128)a.lo * b.lo, (__int128)a.lo * b.hi, (__int128)a.hi * b.lo, (__int128)a.hi * b.hi};
            __int128 lo = *std::min_element(p, p + 4), hi = *std::max_element(p, p + 4);
            if (twin(nd.a, nd.b) && lo < 0) lo = 0;
            return fit(lo, hi);
        }
        case Node::ADD: case Node::SUB: {
            a = range(nd.a); b = range(nd.b);
            if (!a.ok || !b.ok) return all;
            if (a.sym.empty() && b.sym.empty()) return nd.op == Node::ADD ? fit((__int128)a.lo + b.lo, (__int128)a.hi + b.hi) : fit((__int128)a.lo - b.hi, (__int128)a.hi - b.lo);
            // (whoever uses a bound with factors in it has the whole of it tested, see fits16())
            if (nd.op == Node::SUB || a.lo < 0 || b.lo < 0 || a.hi > 65535 || b.hi > 65535) return all;
            a.lo += b.lo; a.hi += b.hi;
            for (auto& s : b.sym) a.sym[s.first] += s.second;
            return a;
        }
        case Node::AND: case Node::OR: case Node::XOR: {
            a = range(nd.a); b = range(nd.b);
            if (!a.ok || !b.ok || !a.sym.empty() || !b.sym.empty()) return all;
            if (a.lo == a.hi && b.lo == b.hi && !kunsigned(nd.k)) { const long v = nd.op == Node::AND ? (a.lo & b.lo) : nd.op == Node::OR ? (a.lo | b.lo) : (a.lo ^ b.lo); return fit(v, v); }
            if (nd.op == Node::AND) {
                if (a.lo >= 0 && b.lo >= 0) return fit(0, std::min(a.hi, b.hi));
                if (kunsigned(nd.k)) return all;
                return a.lo >= 0 ? fit(0, a.hi) : b.lo >= 0 ? fit(0, b.hi) : all;
            }
            return a.lo >= 0 && b.lo >= 0 ? fit(0, ones(std::max(a.hi, b.hi))) : all;
        }
        case Node::SHL: {
            a = range(nd.a); b = range(nd.b);
            if (!a.ok || !a.sym.empty() || b.lo != b.hi || !b.in(0, 31)) return all;
            return fit((__int128)a.lo * (1L << b.lo), (__int128)a.hi * (1L << b.lo));
        }
        case Node::SHR: {
            a = range(nd.a); b = range(nd.b);
            if (!a.ok) return all;
            if (!a.sym.empty()) { if (a.lo < 0 || !b.in(0, 31) || b.lo != b.hi) return all; Range r; r.ok = true; r.lo = 0; r.hi = 65535 >> b.lo; return r; }   // (fits16() has asked)
            if (b.in(0, 31) && b.lo == b.hi) return fit(a.lo >> b.lo, a.hi >> b.lo);
            return fit(std::min(a.lo, 0L), std::max(a.hi, 0L));
        }
        default: return all;
    }
}

// The same expression, spelled twice (no side effects in here, and nothing is stored while an expression is evaluated).
inline bool Rewriter::twin(int a, int b) const {
    if (a == b) return true;
    if (a < 0 || b < 0) return false;
    const Node &x = N[a], &y = N[b];
    if (x.op != y.op || x.k != y.k || x.inv != y.inv || x.ref != y.ref || x.ival != y.ival || x.name != y.name || x.assign || y.assign) return false;
    if (x.inv && x.op != Node::CONV) return ntext(a) == ntext(b);
    return twin(x.a, y.a) && twin(x.b, y.b) && twin(x.c, y.c);
}

// n is max(0, min(x, 255)) in one of its spellings, already typed: x, else -1.
//   x < 0 ? 0 : x > 255 ? 255 : x    and the like with the comparisons turned round or in the other order
//   (x & ~255) ? (-x) >> 31 & 255 : x
inline int Rewriter::clip_of(int n) const {
    auto bare = [&](int e) { while (e >= 0 && (N[e].op == Node::CONV || N[e].op == Node::CAST) && ksize(N[e].k) == 4 && N[N[e].a].k == N[e].k) e = N[e].a; return e; };
    auto value = [&](int e, long& v) { const Range r = e < 0 || !computes_const(e) ? Range() : range(e); v = r.lo; return r.ok && r.sym.empty() && r.lo == r.hi; };
    if (N[n].op != Node::COND || N[n].k != K_I32 || N[n].assign) return -1;
    int x = -1; long v;
    {
        const int c = bare(N[n].c);
        if (c >= 0 && N[c].op == Node::NE && value(N[c].b, v) && v == 0) {
            const int m = bare(N[c].a);
            if (m < 0 || N[m].op != Node::AND || N[m].k != K_I32) return -1;
            x = value(N[m].b, v) && v == -256 ? N[m].a : -1;
            const int s = bare(N[n].a);
            x = bare(x);
            if (x < 0 || N[x].k != K_I32 || !twin(x, bare(N[n].b)) || s < 0 || N[s].op != Node::AND || !value(N[s].b, v) || v != 255) return -1;
            const int h = bare(N[s].a);
            if (h < 0 || N[h].op != Node::SHR || N[h].k != K_I32 || !value(N[h].b, v) || v != 31) return -1;
            const int g = bare(N[h].a);
            // (-x for the smallest int is that int again where signed overflow wraps: then the source gives 255)
            if (g < 0 || N[g].op != Node::NEG || !twin(x, bare(N[g].a)) || (gpucc_target_cfg_ref().fe_off & FE_NO_WIDE_INDEX)) return -1;
            return x;
        }
    }
    // comparisons with constants: follow the line of the integers through them, [lo, hi] is where x can be
    bool good = true; int cmps = 0;
    auto walk = [&](auto&& self, int e, long lo, long hi) -> void {
        if (!good || lo > hi) return;
        e = bare(e);
        if (N[e].op == Node::COND && N[e].k == K_I32 && !N[e].assign) {
            const int c = N[e].c;
            if (c < 0 || !is_cmp(N[c].op) || N[c].k != K_I32 || ++cmps > 4) { good = false; return; }
            Node::Op op = N[c].op; int l = N[c].a; long k;
            if (!value(N[c].b, k)) {
                if (!value(l, k)) { good = false; return; }
                l = N[c].b; op = op == Node::LT ? Node::GT : op == Node::GT ? Node::LT : op == Node::LE ? Node::GE : op == Node::GE ? Node::LE : op;
            }
            if (op == Node::EQ || op == Node::NE) { good = false; return; }
            l = bare(l);
            if (x < 0) x = l; else if (!twin(x, l)) { good = false; return; }
            const long t_lo = op == Node::GT ? k + 1 : op == Node::GE ? k : lo, t_hi = op == Node::LT ? k - 1 : op == Node::LE ? k : hi;
            const long f_lo = op == Node::LT ? k : op == Node::LE ? k + 1 : lo, f_hi = op == Node::GT ? k : op == Node::GE ? k - 1 : hi;
            self(self, N[e].a, std::max(lo, t_lo), std::min(hi, t_hi));
            self(self, N[e].b, std::max(lo, f_lo), std::min(hi, f_hi));
            return;
        }
        long k;
        if (value(e, k)) { if (!((k == 0 && hi <= 0) || (k == 255 && lo >= 255) || (lo == hi && k == lo && k >= 0 && k <= 255))) good = false; return; }
        if (x < 0 || !twin(x, e) || lo < 0 || hi > 255) good = false;
    };
    walk(walk, n, -2147483648L, 2147483647L);
    return good && x >= 0 && N[x].k == K_I32 && !N[x].inv ? x : -1;
}

// Only literals below n.
inline bool Rewriter::computes_const(int n) const {
    if (n < 0) return true;
    if (N[n].op == Node::LIT) return true;
    if (N[n].op == Node::REF || N[n].op == Node::SCAL || N[n].op == Node::TEMP || N[n].op == Node::LOOPVAR || N[n].op == Node::MASK) return false;
    return computes_const(N[n].a) && computes_const(N[n].b) && computes_const(N[n].c);
}

// ---------- calls of one-line functions ----------
inline int Rewriter::copy_tree(int n) {
    if (n < 0) return -1;
    if (N.size() > 600) return bad("call");
    Node c = N[n];
    c.a = copy_tree(c.a); c.b = copy_tree(c.b); c.c = copy_tree(c.c);
    N.push_back(c);
    return (int)N.size() - 1;
}
// `f(e)` at the parenthesis, f a static function of this file that is nothing but `{ return <expression in its parameters>; }`: that expression.
inline int Rewriter::inline_call(const std::string& name, uint32_t t0) {
    auto fi = line_fn.find(name);
    const Sym* fs = find(name);
    if (fi == line_fn.end() || (fs && (fs->local || fs->is_typedef)) || in_idx || nest_mode || !line_par.empty()) return bad("call");
    const BlockFn f = fi->second;
    auto type_at = [&](uint32_t& p, Kind& k) -> bool {
        const uint32_t p0 = p; Sym b; bool td = false, ex = false; std::string ty_;
        if (!specs(p, b, td, ex) || td || ex || b.ptr || b.dims || b.vol || !kint(b.k)) return false;
        for (uint32_t t = p0; t < p;) {
            const uint32_t was = t; skip_attrs(t);
            if (t != was) continue;
            if (!is(t, "static") && !is(t, "inline") && !is(t, "__inline") && !is(t, "__inline__") && !is(t, "const") && !is(t, "register")) ty_ += std::string(tx(t)) + " ";
            t++;
        }
        k = b.k; cast_checks.insert(kcheck(ty_, k, true));
        return true;
    };
    std::vector<std::pair<std::string, int>> par;
    std::vector<Kind> pk; Kind rk = K_NONE;
    uint32_t p = f.s;
    if (!type_at(p, rk) || p + 1 != f.lp) return bad("call");
    for (p = f.lp + 1; p < f.rp; p++) {
        Kind k;
        if (!type_at(p, k) || ksize(k) != 4 || !is_name(p) || !(p + 1 == f.rp || is(p + 1, ","))) return bad("call");
        par.push_back({std::string(tx(p)), -1}); pk.push_back(k);
        p++;
    }
    if (par.empty() || par.size() > 4) return bad("call");
    pos++;
    for (size_t x = 0; x < par.size(); x++) {
        const int e = ternary(); if (e < 0) return -1;
        // (a value that is the same in every step is written as text: that would be the text of the function)
        std::vector<int> todo{e}; bool moves = false;
        while (!todo.empty()) { const int q = todo.back(); todo.pop_back(); if (q < 0) continue; moves |= N[q].op == Node::REF || N[q].op == Node::TEMP || N[q].op == Node::LOOPVAR; todo.push_back(N[q].a); todo.push_back(N[q].b); todo.push_back(N[q].c); }
        if (!moves || is_mask(N[e].op)) return bad("call");
        const int c = mk(Node::CAST, e, -1, t0); N[c].k = pk[x];
        par[x].second = c;
        if (!eat(x + 1 < par.size() ? "," : ")")) return bad("call");
    }
    const uint32_t pos0 = pos, lim0 = lim;
    pos = f.lb + 2; lim = f.rb - 1;
    line_par.swap(par);
    const int e = ternary();
    const bool all = pos == lim;
    line_par.clear();
    pos = pos0; lim = lim0;
    if (e < 0) return -1;
    if (!all || is_mask(N[e].op)) return bad("call");
    const int r = mk(Node::CAST, e, -1, t0); N[r].k = rk;
    return r;
}

// ---------- lanes of 16 bits ----------
// The value of n fits a lane: 1 as a signed, 2 as an unsigned number of 16 bits, 0: not known. Factors known at run time: 2 with a test (word_guard).
inline int Rewriter::fits16(int n) {
    const Range r = range(n);
    if (!r.ok) return 0;
    if (r.sym.empty()) return r.lo >= -32768 && r.hi <= 32767 ? 1 : r.lo >= 0 && r.hi <= 65535 ? 2 : 0;
    if (r.lo < 0 || r.hi > 65535 || r.sym.size() > 6) return 0;
    std::string neg, sum; long all = -1; bool same = true;
    for (auto& s : r.sym) { if (s.second <= 0) return 0; if (all < 0) all = s.second; same &= all == s.second; }
    for (auto& s : r.sym) {
        neg += (neg.empty() ? "(" : " | (") + s.first + ")";
        sum += (sum.empty() ? "(long)(" : " + (long)(") + s.first + ")" + (same ? std::string() : " * " + std::to_string(s.second));
    }
    word_guard.insert("(" + neg + ") >= 0 && " + sum + " <= " + std::to_string((65535 - r.hi) / (same ? all : 1)));
    return 2;
}
// n in lanes of 16 bits: a tree whose low 16 bits are those of n in every lane; -1: not possible.
inline int Rewriter::word_tree(int n) {
    if (n < 0 || !kint(N[n].k) || ksize(N[n].k) > 4) return -1;
    auto add = [&](Node m) { N.push_back(m); return (int)N.size() - 1; };
    if (N[n].inv) { Node c; c.op = Node::CONV; c.a = n; c.k = K_I16; c.inv = true; return add(c); }
    const Node nd = N[n];
    Node m = nd; m.k = K_I16; m.wide_mul = false;
    switch (nd.op) {
        case Node::REF: {
            if (refs[nd.ref].col || ksize(nd.k) > 2) return -1;
            if (ksize(nd.k) == 2) return refs[nd.ref].two ? -1 : n;
            Node c; c.op = Node::CONV; c.a = n; c.k = K_I16; return add(c);
        }
        case Node::TEMP: return temp_range.count(nd.ref) ? add(m) : -1;
        case Node::CONV: case Node::CAST: return ksize(nd.k) >= 2 ? word_tree(nd.a) : -1;
        case Node::MUL: case Node::ADD: case Node::SUB: case Node::AND: case Node::OR: case Node::XOR: {
            if (ksize(nd.k) < 4) return -1;
            m.a = word_tree(nd.a); m.b = m.a < 0 ? -1 : word_tree(nd.b);
            return m.a < 0 || m.b < 0 ? -1 : add(m);
        }
        case Node::NEG: case Node::BNOT: m.a = word_tree(nd.a); return m.a < 0 ? -1 : add(m);
        case Node::CLIP: if (fits16(nd.a) != 1) return -1; m.a = word_tree(nd.a); return m.a < 0 ? -1 : add(m);
        case Node::SHL: case Node::SHR: {
            const Node& c = N[nd.b];
            if (c.op == Node::LIT && c.ival > 15) return -1;
            if (nd.op == Node::SHR) { const int f = fits16(nd.a); if (!f) return -1; m.k = f == 2 ? K_U16 : K_I16; }
            m.a = word_tree(nd.a);
            return m.a < 0 ? -1 : add(m);
        }
        default: return -1;
    }
}
// Every statement in lanes of 16 bits? Then stmts holds the new trees (the caller has a copy of the old ones) and words what belongs to them.
inline bool Rewriter::word_stmts() {
    word_on = true;              // (only here is every bound that rests on a factor also tested)
    words.assign(stmts.size(), Word()); temp_range.clear(); word_guard.clear();
    bool gain = false;
    std::map<int, int> sets;
    for (auto& st : stmts) if (st.k == Stmt::TEMPSET) sets[st.temp]++;
    for (size_t x = 0; x < stmts.size(); x++) {
        Stmt& st = stmts[x]; Word& w = words[x];
        if (st.cond >= 0 || st.cond_store || st.val < 0 || N[st.val].inv) return false;
        if (st.k == Stmt::TEMPSET) {
            const Temp& t = temps[st.temp];
            if (t.outer || t.mask || !kint(t.k) || ksize(t.k) != 4 || sets[st.temp] != 1) return false;
            Range r = range(st.val);
            if (!r.ok || !r.sym.empty()) return false;
            if (kunsigned(t.k) && r.lo < 0) { r.lo = 0; r.hi = 4294967295L; }
            if (!kunsigned(t.k) && r.hi > 2147483647L) { r.lo = -2147483648L; r.hi = 2147483647L; }
            st.val = word_tree(st.val);
            if (st.val < 0) return false;
            temp_range[st.temp] = r;
        } else if (st.k == Stmt::STORE) {
            const Kind ek = refs[st.ref].sym.k;
            if (!kint(ek) || ksize(ek) > 2 || refs[st.ref].col || refs[st.ref].two) return false;
            w.byte = range(st.val).in(0, 255);
            st.val = word_tree(st.val);
            if (st.val < 0) return false;
            st.lane = ksize(ek) == 2 ? ek : K_I16;
            gain = true;
        } else if (st.k == Stmt::REDUCE) {
            if ((st.op != '+' && st.op != '-') || ksize(st.lane) != 4 || !kint(st.lane)) return false;
            std::vector<std::pair<int, bool>> todo{{st.val, false}};
            while (!todo.empty()) {
                auto [n, neg] = todo.back(); todo.pop_back();
                while ((N[n].op == Node::CONV || N[n].op == Node::CAST) && ksize(N[n].k) == 4 && ksize(N[N[n].a].k) == 4) n = N[n].a;
                if (N[n].inv) return false;
                if (N[n].op == Node::ADD || N[n].op == Node::SUB) {
                    // (a difference that fits is one term: nothing is gained by taking it apart)
                    const bool sub = N[n].op == Node::SUB;
                    if (fits16(n) != 1) { todo.push_back({N[n].b, neg != sub}); todo.push_back({N[n].a, neg}); continue; }
                }
                Word::Term t; t.neg = neg;
                // vpmaddwd multiplies signed words; the sum of two products is only too large when all four are -32768, and then right modulo 2^32, which is all that counts
                if (N[n].op == Node::MUL && fits16(N[n].a) == 1 && fits16(N[n].b) == 1) {
                    const int a = N[n].a, b = N[n].b;
                    t.a = word_tree(a); t.b = twin(a, b) ? t.a : word_tree(b);
                    if (t.a < 0 || t.b < 0) return false;
                    gain = true;
                } else { if (fits16(n) != 1) return false; t.a = word_tree(n); if (t.a < 0) return false; }
                w.terms.push_back(t);
                if (w.terms.size() > 8) return false;
            }
        } else return false;
    }
    return gain;
}
// The loop in lanes of 16 bits, in vec. Called when everything about the loop is settled and 8 elements in lanes of 32 bits are the alternative: that is
// written too, as the other path, when factors have to be tested at run time.
inline bool Rewriter::word_loop(bool keep_last, std::string& vec, int& unroll) {
    if (!opt.word || keep_last || vf != 8 || sad_mode || avg_mode || slim_mode || uses_counter || (const_trip >= 0 && const_trip < 8)) return false;
    const std::vector<Stmt> stmts0 = stmts;
    const int fixed0 = fixed, this_loop = loop_id; const bool wide0 = wide;
    bool ok = word_stmts(), stores = false;
    word_on = false;
    if (ok) {
        for (auto& st : stmts) stores |= st.k == Stmt::STORE;
        word_mode = true;
        if (fixed0) {
            vf = const_trip >= 16 && const_trip % 16 < 8 ? 16 : 8;
            fixed = (int)(const_trip / vf); wide = word_wide = vf == 16;
            ok = generate(1, false, vec);
        } else {
            vf = 16; wide = word_wide = true; halve = true; quarter = stores;
            for (auto& st : stmts) quarter &= st.k != Stmt::REDUCE;      // (half a register: a sum would add up what stands in the other half)
            unroll = stores ? 1 : 2;
            ok = generate(unroll, false, vec);
            vf = 8; wide = false; halve = false;
            unroll = 2;
        }
        fail = false; why.clear();
    }
    if (ok && word_guard.empty()) return true;
    const std::string words16 = vec, pre16 = part_pre, core16 = part_core;
    stmts = stmts0; fixed = fixed0; vf = 8; wide = wide0; word_mode = false; loop_id = this_loop;
    if (!ok) { quarter = false; vec.clear(); word_guard.clear(); return false; }
    std::string test, other;
    for (auto& g : word_guard) test += (test.empty() ? "" : " && ") + g;
    bool have = false;
    for (int u = fixed ? 1 : stores ? 2 : 4; u >= 1 && !have; u >>= 1) { loop_id = this_loop; have = generate(u, false, other); }
    fail = false; why.clear(); loop_id = this_loop + 1; unroll = 2;
    vec = "if (" + test + ") { " + words16 + "} " + (have ? "else { " + other + "} " : std::string());
    word_both = true; word_test = test; part_pre = pre16; part_core = core16;
    return true;
}
// The loop over the rows once more, for rows that touch nothing another one writes: constants and factors stay in registers for all of them (YMM8 and up, which
// nothing but the vector loop uses), and one vzeroupper behind the last. In front of the loop as it was, which becomes the `else`. "": nothing to gain.
inline std::string Rewriter::row_loop(const std::string& flag, uint32_t o, uint32_t rp, const std::string& steps, const std::string& init, const std::string& types, const std::string& decls, const std::string& rest) {
    if (!opt.word || part_core.empty() || types.empty()) return "";
    for (auto& r : refs) if (!kint(r.sym.k)) return "";
    std::string core = part_core, zero;
    for (size_t p = core.find(LAP_TEST); p != std::string::npos; p = core.find(LAP_TEST, p)) core.replace(p, strlen(LAP_TEST), "1");      // (never in place)
    if (wide || word_wide || part_core.find("__builtin_gpucc_vec(") != std::string::npos) ins(zero, VI_VZEROUPPER, 0, 0, 0, 0, 0);
    return "if ((" + flag + " & 2)" + (word_both ? " && " + word_test : std::string()) + ") { " + part_pre + text(o, rp + 1) + " { { " + init + "; if (" + types + ") { " + decls + core + "} " + rest + " } " + steps + " } " + zero + "} else ";
}
inline void Rewriter::word_store(const Stmt& st, const Word& w) {
    const Kind ek = refs[st.ref].sym.k;
    const bool clip = N[st.val].op == Node::CLIP;
    R v = gen(clip ? N[st.val].a : st.val);
    if (fail) return;
    const int t = v.owned ? v.r : alloc(false);
    int from = v.r;
    if (!clip && !w.byte) { const R m = invariant("255", K_I16); ins(body, VI_VPAND, L(K_I16), t, v.r, m.r, 0); release(m.r, m.owned); from = t; }
    if (vf == 16) {
        const int u = alloc(false);
        ins(body, VI_VEXTRACTI128, 1, u, from, 0, 1);
        ins(body, VI_VPACKUSWB, 0, t, from, u, 0);
        release(u, true);
        ins(body, VI_VMOVDQU_ST, 0, 0, t, 0, 0, addr(st.ref));
    } else { ins(body, VI_VPACKUSWB, 0, t, from, from, 0); ins(body, vf == 4 ? VI_VMOVD_ST : VI_VMOVQ_ST, 0, 0, t, 0, 0, addr(st.ref)); }
    (void)ek;
    release(t, true);
}
inline void Rewriter::word_sum(const Word& w, int acc) {
    for (auto& t : w.terms) {
        R a = gen(t.a);
        if (fail) return;
        R b{-1, false};
        const bool mem = t.b >= 0 && t.b != t.a && foldable(t.b, K_I16);
        if (t.b < 0) b = invariant("1", K_I16);
        else if (t.b != t.a && !mem) b = gen(t.b);
        if (fail) return;
        const int r = a.owned ? a.r : b.owned ? b.r : alloc(false);
        if (mem) ins(body, VI_VPMADDWD, L(K_I16), r, a.r, 0, 0, addr(N[t.b].ref));
        else ins(body, VI_VPMADDWD, L(K_I16), r, a.r, t.b == t.a ? a.r : b.r, 0);
        if (a.owned && b.owned) release(b.r, true);
        // (16 bytes of products: the upper half of the register is zero)
        ins(body, t.neg ? VI_VPSUBD : VI_VPADDD, word_wide ? 1 : 0, acc, acc, r, 0);
        release(r, true);
    }
}

}  // namespace gpucc_vec
