// gpu_vec_bytes.hpp: loops that look at bytes or words and count, test or change them, in lanes of the element's own size (docs/vectorize.md, "Byte loops").
//
//     for (..) if (p[i] == '\n') c++;      for (..) bad |= a[i] != b[i];      for (..) if (!ok(x[i])) flag = 1;
//     for (..) { char c = s[i]; d[i] = c >= 'A' && c <= 'Z' ? c + 32 : c; }        for (..) sum += p[i];
//
// C computes all of it in int. A comparison gives the same answer in lanes of 8 bits if both sides fit them, which interval arithmetic shows (a side that is only known at
// run time is asked in front of the vectors), and what is stored depends on the low bits only. A count needs no lanes of its own width: the masks are added up as bytes
// and vpsadbw turns them into 64-bit sums. 32 elements a vector, four vectors a pass, then one each of 32, 16 and 8 bytes: short loops are the rule here.
//
// Loops over wider elements come here when loop() refused them: `long c` counting ints, `r |= x[i] == t`, a flag set under a condition.
//
// Members of Rewriter (gpu_vec_rewrite.hpp); nothing here knows about the GPU.
#pragma once

namespace gpucc_vec {

inline Rewriter::Val Rewriter::val_full(Kind k) {
    Val v; v.k = k;
    static const long lo[] = {-128, 0, -32768, 0, -2147483648L, 0, (long)(1ul << 63), 0};
    static const long hi[] = {127, 255, 32767, 65535, 2147483647L, 4294967295L, 0x7FFFFFFFFFFFFFFFL, 0x7FFFFFFFFFFFFFFFL};      // (u64: more than that, and never taken for small)
    if (kint(k)) { v.lo = lo[k]; v.hi = hi[k]; }
    return v;
}
// the value lo .. hi as C computes it in type k: anything once it may wrap
inline Rewriter::Val Rewriter::val_fit(Kind k, __int128 lo, __int128 hi) {
    Val v = val_full(k);
    if (kint(k) && lo >= v.lo && hi <= v.hi) { v.lo = (long)lo; v.hi = (long)hi; }
    return v;
}
inline bool Rewriter::val_inv(int n) const {
    if (n < 0) return true;
    const Node& x = N[n];
    if (x.op == Node::LIT || x.op == Node::SCAL) return true;
    if (!(x.op == Node::CAST || x.op == Node::NEG || x.op == Node::BNOT || (x.op >= Node::ADD && x.op <= Node::SHR))) return false;
    return x.op != Node::DIV && val_inv(x.a) && val_inv(x.b);
}
// C's type of a value and what it can be; K_NONE: nothing known, no lanes for it. The tree is as parsed (ty() has not seen it).
inline Rewriter::Val Rewriter::val_of(int n) const {
    const Val none;
    if (n < 0) return none;
    const Node& x = N[n];
    if (is_mask(x.op)) { Val v; v.k = K_I32; v.lo = 0; v.hi = 1; return v; }
    auto small = [](__int128 m) { __int128 o = 1; while (o <= m) o <<= 1; return o - 1; };          // the smallest 2^k - 1 that is not below m
    switch (x.op) {
        case Node::LIT:
            if (!kint(x.k)) return none;
            return x.ival > 0x7FFFFFFFFFFFFFFFull ? val_full(x.k) : val_fit(x.k, (long)x.ival, (long)x.ival);
        case Node::SCAL: case Node::REF: return kint(x.k) ? val_full(x.k) : none;
        case Node::TEMP: { auto it = byte_temp.find(x.ref); return it == byte_temp.end() ? none : it->second; }
        case Node::CAST: { const Val a = val_of(x.a); return kint(a.k) && kint(x.k) && !(a.k == K_U64 && a.hi == val_full(K_U64).hi) ? val_fit(x.k, a.lo, a.hi) : kint(a.k) && kint(x.k) ? val_full(x.k) : none; }
        case Node::NEG: case Node::BNOT: {
            const Val a = val_of(x.a);
            if (!kint(a.k)) return none;
            const Kind k = kpromote(a.k);
            if (x.op == Node::NEG) return val_fit(k, -(__int128)a.hi, -(__int128)a.lo);
            return kunsigned(k) ? val_full(k) : val_fit(k, -1 - (__int128)a.hi, -1 - (__int128)a.lo);
        }
        case Node::SHL: case Node::SHR: {
            const Val a = val_of(x.a);
            if (!kint(a.k) || N[x.b].op != Node::LIT) return none;
            const Kind k = kpromote(a.k);
            if (N[x.b].ival >= (uint64_t)ksize(k) * 8) return none;
            const int c = (int)N[x.b].ival;
            if (a.k == K_U64 && a.hi == val_full(K_U64).hi) return val_full(k);
            if (x.op == Node::SHR) return val_fit(k, a.lo >> c, a.hi >> c);
            return a.lo >= 0 && c < 32 ? val_fit(k, (__int128)a.lo << c, (__int128)a.hi << c) : val_full(k);
        }
        case Node::ADD: case Node::SUB: case Node::MUL: case Node::AND: case Node::OR: case Node::XOR: {
            Val a = val_of(x.a), b = val_of(x.b);
            if (!kint(a.k) || !kint(b.k)) return none;
            const Kind k = kcommon(a.k, b.k);
            a = val_fit(k, a.lo, a.hi); b = val_fit(k, b.lo, b.hi);
            if (x.op == Node::ADD) return val_fit(k, (__int128)a.lo + b.lo, (__int128)a.hi + b.hi);
            if (x.op == Node::SUB) return val_fit(k, (__int128)a.lo - b.hi, (__int128)a.hi - b.lo);
            if (x.op == Node::MUL) {
                const __int128 p[4] = {(__int128)a.lo * b.lo, (__int128)a.lo * b.hi, (__int128)a.hi * b.lo, (__int128)a.hi * b.hi};
                return val_fit(k, *std::min_element(p, p + 4), *std::max_element(p, p + 4));
            }
            if (k == K_U64 && (a.hi == val_full(k).hi || b.hi == val_full(k).hi) && !(x.op == Node::AND && std::min(a.hi, b.hi) < val_full(k).hi)) return val_full(k);
            if (x.op == Node::AND && (a.lo >= 0 || b.lo >= 0)) return val_fit(k, 0, a.lo >= 0 && b.lo >= 0 ? std::min(a.hi, b.hi) : a.lo >= 0 ? a.hi : b.hi);
            if (a.lo >= 0 && b.lo >= 0) return val_fit(k, 0, small(std::max(a.hi, b.hi)));
            const __int128 m = small(std::max({(__int128)a.hi, (__int128)b.hi, -1 - (__int128)a.lo, -1 - (__int128)b.lo}));
            return val_fit(k, -1 - m, m);
        }
        case Node::COND: {
            // (a variable or element without a partner keeps its value: made up by if_else(), converted to the target by the store)
            const Val a = val_of(x.a), b = val_of(x.b);
            if (x.assign && N[x.a].op == Node::TEMP && !byte_temp.count(N[x.a].ref)) return b;
            if (x.assign && N[x.b].op == Node::TEMP && !byte_temp.count(N[x.b].ref)) return a;
            if (!kint(a.k) || !kint(b.k) || x.negated) return none;
            const Kind k = kcommon(a.k, b.k);
            const Val c = val_fit(k, a.lo, a.hi), d = val_fit(k, b.lo, b.hi);
            return val_fit(k, std::min(c.lo, d.lo), std::max(c.hi, d.hi));
        }
        default: return none;
    }
}
inline int Rewriter::byte_node(Node::Op op, int a, int b, Kind k) { Node n; n.op = op; n.a = a; n.b = b; n.k = k; return node(n); }
inline int Rewriter::byte_lit(long v, Kind k) { Node n; n.op = Node::LIT; n.inv = true; n.k = k; n.ival = (uint64_t)v & (byte_lane == 1 ? 0xFFu : 0xFFFFu); return node(n); }

// The low bits of the value n in lanes of byte_lane bytes; -1: needs more than them.
inline int Rewriter::byte_low(int n) {
    const Kind u = byte_lane == 1 ? K_U8 : K_U16;
    if (n < 0) return -1;
    const Node x = N[n];
    if (val_inv(n)) {
        if (x.op == Node::LIT) return kint(x.k) ? byte_lit((long)x.ival, u) : -1;
        if (!kint(val_of(n).k) || x.t1 <= x.t0) return -1;
        Node s; s.op = Node::SCAL; s.inv = true; s.k = u; s.t0 = x.t0; s.t1 = x.t1;
        return node(s);
    }
    if (is_mask(x.op)) { const int m = byte_mask(n); return m < 0 ? -1 : byte_node(Node::AND, m, byte_lit(1, u), u); }
    switch (x.op) {
        case Node::REF: {
            const Ref& r = refs[x.ref];
            if (!kint(r.sym.k) || ksize(r.sym.k) != byte_lane) return -1;
            refs[x.ref].loaded = true;
            Node c = x; c.k = u; return node(c);
        }
        case Node::TEMP: { Node c = x; c.k = u; return node(c); }
        case Node::CAST: return kint(x.k) && ksize(x.k) >= byte_lane && kint(val_of(x.a).k) ? byte_low(x.a) : -1;
        case Node::NEG: case Node::BNOT: { if (!kint(val_of(x.a).k)) return -1; const int a = byte_low(x.a); return a < 0 ? -1 : byte_node(x.op, a, -1, u); }
        case Node::MUL: if (byte_lane == 1) return -1;       // fall through
        case Node::ADD: case Node::SUB: case Node::AND: case Node::OR: case Node::XOR: {
            if (!kint(val_of(n).k)) return -1;
            const int a = byte_low(x.a), b = a < 0 ? -1 : byte_low(x.b);
            return b < 0 ? -1 : byte_node(x.op, a, b, u);
        }
        case Node::SHL: case Node::SHR: {
            if (N[x.b].op != Node::LIT || N[x.b].ival >= (uint64_t)byte_lane * 8) return -1;
            const Val v = val_of(x.a);
            if (!kint(v.k) || (x.op == Node::SHR && !(v.lo >= 0 && v.hi < 1L << (8 * byte_lane)))) return -1;
            const int a = byte_low(x.a), c = (int)N[x.b].ival;
            if (a < 0) return -1;
            Node l; l.op = Node::LIT; l.inv = true; l.k = K_I32; l.ival = (uint64_t)c;
            const int s = byte_node(x.op, a, node(l), u);                                      // (bytes: shifted in pairs, then the neighbour's bits go)
            return byte_lane == 2 ? s : byte_node(Node::AND, s, byte_lit(x.op == Node::SHL ? 0xFF << c : 0xFF >> c, u), u);
        }
        case Node::COND: {
            const bool ka = x.assign && N[x.a].op == Node::TEMP && !byte_temp.count(N[x.a].ref), kb = x.assign && N[x.b].op == Node::TEMP && !byte_temp.count(N[x.b].ref);
            if (x.negated || (x.assign && ksize(x.to) < byte_lane) || (!ka && !kint(val_of(x.a).k)) || (!kb && !kint(val_of(x.b).k))) return -1;
            Node c; c.op = Node::COND; c.k = u; c.assign = x.assign; c.to = x.to;
            if ((c.a = byte_low(x.a)) < 0 || (c.b = byte_low(x.b)) < 0 || (c.c = byte_mask(x.c)) < 0) return -1;
            return node(c);
        }
        default: return -1;
    }
}
// The condition n as a mask in the same lanes.
inline int Rewriter::byte_mask(int n) {
    const Kind u = byte_lane == 1 ? K_U8 : K_U16, s = byte_lane == 1 ? K_I8 : K_I16;
    const long M = 1L << (8 * byte_lane), H = M / 2;
    if (n < 0) return -1;
    const Node x = N[n];
    if (x.op == Node::MASK) { Node c = x; c.k = u; return node(c); }
    if (x.op == Node::LNOT) {
        const int a = byte_mask(x.a);
        if (a < 0) return -1;
        if (N[a].op == Node::EQ || N[a].op == Node::NE) { N[a].op = N[a].op == Node::EQ ? Node::NE : Node::EQ; return a; }
        return byte_node(Node::LNOT, a, -1, u);
    }
    if (x.op == Node::LAND || x.op == Node::LOR) { const int a = byte_mask(x.a), b = a < 0 ? -1 : byte_mask(x.b); return b < 0 ? -1 : byte_node(x.op, a, b, u); }
    if (!is_cmp(x.op)) {
        const Val v = val_of(n);
        if (!kint(v.k) || val_inv(n) || !((v.lo >= 0 && v.hi < M) || (v.lo >= -H && v.hi < H))) return -1;
        const int a = byte_low(n);
        return a < 0 ? -1 : byte_node(Node::NE, a, byte_lit(0, u), u);
    }
    int a = x.a, b = x.b; Node::Op op = x.op;
    if (val_inv(a)) {
        if (val_inv(b)) return -1;
        std::swap(a, b);
        op = op == Node::LT ? Node::GT : op == Node::GT ? Node::LT : op == Node::LE ? Node::GE : op == Node::GE ? Node::LE : op;
    }
    const Val va = val_of(a), vb = val_of(b);
    if (!kint(va.k) || !kint(vb.k)) return -1;
    const Kind k = kcommon(va.k, vb.k);
    const bool order = op != Node::EQ && op != Node::NE;
    // `(unsigned)(c - 'a') < 26`: what is below 'a' is a huge number there and wraps to the upper end of a byte here; the same as long as that end is above the bound
    if (order && kunsigned(k) && ksize(k) >= 4 && N[b].op == Node::LIT && N[b].ival < (uint64_t)M) {
        int d = a; __int128 lo = 0, hi = -1;
        while (N[d].op == Node::CAST && ksize(N[d].k) >= 4) d = N[d].a;
        if (N[d].op == Node::ADD || N[d].op == Node::SUB) {
            Val p = val_of(N[d].a), q = val_of(N[d].b);
            if (kint(p.k) && kint(q.k) && std::max({std::abs(p.lo), std::abs(p.hi), std::abs(q.lo), std::abs(q.hi)}) < 65536 && (ksize(kcommon(p.k, q.k)) >= ksize(k) || !kunsigned(kcommon(p.k, q.k)))) {
                lo = N[d].op == Node::ADD ? (__int128)p.lo + q.lo : (__int128)p.lo - q.hi; hi = N[d].op == Node::ADD ? (__int128)p.hi + q.hi : (__int128)p.hi - q.lo;
            }
        }
        const long K = (long)N[b].ival + (op == Node::LE || op == Node::GT ? 1 : 0);       // a < K, or not
        if (lo < 0 && hi >= lo && hi < M && K >= 1 && K < M && K <= M + (long)lo) {
            const int l = byte_low(d);
            if (l < 0) return -1;
            const bool below = op == Node::LT || op == Node::LE;
            if (byte_lane == 2) return byte_node(below ? Node::LT : Node::GE, byte_node(Node::XOR, l, byte_lit(H, u), u), byte_lit(K ^ H, s), s);
            return byte_node(below ? Node::LE : Node::GT, l, byte_lit(K - 1, u), u);
        }
    }
    const Val A = val_fit(k, va.lo, va.hi);
    Val B = val_fit(k, vb.lo, vb.hi);
    if (k == K_U64 && va.k == K_U64) return -1;
    const bool ask = vb.lo != vb.hi && val_inv(b);          // an invariant: it may be asked at run time whether it fits
    auto fits = [&](long lo, long hi) {                            // are both sides inside [lo, hi]?
        if (A.lo < lo || A.hi > hi) return false;
        if (B.lo >= lo && B.hi <= hi) return true;
        if (!ask || (lo < 0 && kunsigned(vb.k) && ksize(vb.k) == 8)) return false;
        const std::string t = "(long)(" + ntext(b) + ")";
        byte_guard.insert(t + " >= " + std::to_string(lo)); byte_guard.insert(t + " <= " + std::to_string(hi));
        return true;
    };
    Kind in = K_NONE;
    if (!order && (__int128)std::max(A.hi, B.hi) - std::min(A.lo, B.lo) < M) in = u;     // equal low bits are equal values
    else if (fits(0, M - 1)) in = u;
    else if (fits(-H, H - 1)) in = s;
    if (in == K_NONE) return -1;
    int l = byte_low(a), r = l < 0 ? -1 : byte_low(b);
    if (r < 0) return -1;
    if (!order) return byte_node(op, l, r, u);
    if (in == K_U16) { l = byte_node(Node::XOR, l, byte_lit(H, u), u); r = N[r].op == Node::LIT ? byte_lit((long)N[r].ival ^ H, u) : byte_node(Node::XOR, r, byte_lit(H, u), u); in = s; }
    return byte_node(op, l, r, in);
}

// `c) flag = value;` behind `if (`, braces allowed, no else; the value the same in every step: after the loop the flag has it if the condition was true once.
inline bool Rewriter::set_flag() {
    const int c = ternary();
    if (c < 0 || !eat(")")) return false;
    const bool braces = eat("{");
    if (!is_name(pos) || !is(pos + 1, "=")) return false;
    const std::string name(tx(pos));
    const uint32_t at = pos;
    const Sym* sy = find(name);
    if (!sy || sy->ptr || sy->dims || sy->vol || sy->is_typedef || !kint(sy->k) || !sy->local || addr_taken.count(name) || temp_of(name) >= 0 || name == var) return false;
    pos += 2;
    const int e = ternary();
    if (e < 0 || !eat(";") || (braces && !eat("}")) || is(pos, "else")) return false;
    std::vector<int> todo{e};
    while (!todo.empty()) {                                   // (an element would be read where the source does not)
        const Node& x = N[todo.back()]; todo.pop_back();
        if (!(x.op == Node::LIT || (x.op == Node::SCAL && x.ref < 0 && x.name != name) || x.op == Node::NEG || x.op == Node::CAST) || !kint(x.k == K_NONE ? K_I32 : x.k)) return false;
        if (x.a >= 0) todo.push_back(x.a);
    }
    Stmt st; st.k = Stmt::REDUCE; st.acc = name; st.op = 'S'; st.val = e; st.cond = c; st.acc_toks.push_back(at);
    stmts.push_back(st); set_flags = true;
    return true;
}

// What each statement does, in lanes of byte_lane bytes (narrow), or with the conditions in the lanes their operands have (not narrow).
inline bool Rewriter::byte_stmts(bool narrow) {
    byte_temp.clear(); byte_guard.clear();
    std::map<std::string, char> op_of; std::map<std::string, int> n_of;
    int mask_lane = 0;
    auto mask = [&](int c) -> int {
        if (narrow) return byte_mask(c);
        c = tymask(c);
        if (c < 0 || fail) return -1;
        if (mask_lane && mask_lane != ksize(N[c].k)) return -1;
        mask_lane = ksize(N[c].k);
        return c;
    };
    for (auto& st : stmts) {
        if (st.k == Stmt::TEMPSET && temps[st.temp].mask) { if ((st.val = mask(st.val)) < 0) return false; temps[st.temp].k = N[st.val].k; continue; }
        if (st.k == Stmt::TEMPSET) {
            const Kind tk = temps[st.temp].k;
            if (!narrow) {
                const int v = ty(st.val);
                if (v < 0 || is_mask(N[v].op) || ksize(tk) < 4 || (st.val = conv(v, tk)) < 0) return false;
                if (mask_lane && mask_lane != ksize(tk)) return false;
                mask_lane = ksize(tk); continue;
            }
            const Val v = val_of(st.val);
            if (!kint(tk) || ksize(tk) < byte_lane || !kint(v.k) || (v.k == K_U64 && v.hi == val_full(K_U64).hi)) return false;
            if ((st.val = byte_low(st.val)) < 0) return false;
            byte_temp[st.temp] = val_fit(tk, v.lo, v.hi);
            continue;
        }
        if (st.k == Stmt::STORE) {
            const Ref& r = refs[st.ref];
            if (!narrow || !kint(r.sym.k) || ksize(r.sym.k) != byte_lane || !kint(val_of(st.val).k)) return false;
            if (st.cond_store && !must_store.count(st.ref)) return false;
            if ((st.val = byte_low(st.val)) < 0) return false;
            st.lane = r.sym.k;
            continue;
        }
        if (st.k != Stmt::REDUCE || !kint(acc_kind(st.acc)) || st.op == 'M' || st.op == 'm') return false;
        const char o = st.op == '-' ? '+' : st.op;
        if (char& had = op_of[st.acc]; had && had != o) return false; else had = o;
        if (++n_of[st.acc] > 1 && o == 'S') return false;
        st.bval = -1; st.bneg = false;
        // `c += x == y ? 1 : 0`
        if (o == '+' && st.cond < 0 && N[st.val].op == Node::COND && !N[st.val].assign && N[N[st.val].b].op == Node::LIT && N[N[st.val].b].ival == 0 && val_inv(N[st.val].a)) { st.cond = N[st.val].c; st.val = N[st.val].a; }
        if (st.cond < 0 && (o == '+' || o == '|' || o == '&') && is_mask(N[st.val].op)) { st.cond = st.val; st.val = -1; }
        if (st.cond >= 0 && (st.val < 0 || val_inv(st.val)) && (o == '+' || o == 'S' || o == '|' || st.val < 0)) {
            if (st.val >= 0 && !kint(val_of(st.val).k)) return false;
            if (st.val >= 0 && !(N[st.val].op == Node::LIT && N[st.val].ival == 1)) st.bval = st.val;
            if ((st.cond = mask(st.cond)) < 0) return false;
            st.val = -1;
            st.bk = o == '+' ? Stmt::B_COUNT : o == '&' ? Stmt::B_ALL : Stmt::B_ANY;
            // "some lane differs" is "not every lane is equal", which needs no inversion in the loop; and the other way round
            if (st.bk != Stmt::B_COUNT && N[st.cond].op == Node::NE && kint(N[st.cond].k)) { N[st.cond].op = Node::EQ; st.bk = st.bk == Stmt::B_ANY ? Stmt::B_ALL : Stmt::B_ANY; st.bneg = true; }
            continue;
        }
        if (!narrow || st.val < 0) return false;
        const Val v = val_of(st.val);
        const long M = 1L << (8 * byte_lane);
        const bool us = kint(v.k) && v.lo >= 0 && v.hi < M, ss = kint(v.k) && v.lo >= -M / 2 && v.hi < M / 2;
        if (!us && !ss) return false;
        if (o == '+') {
            if (byte_lane != 1 || (!us && st.cond >= 0)) return false;
            st.bk = us ? Stmt::B_SUM : Stmt::B_SSUM;
        } else if (o == '|' || o == '^' || o == '&') {
            if (st.cond >= 0) return false;
            st.bk = Stmt::B_BITS; st.lane = us ? (byte_lane == 1 ? K_U8 : K_U16) : (byte_lane == 1 ? K_I8 : K_I16);
        } else return false;
        if (st.cond >= 0 && (st.cond = byte_mask(st.cond)) < 0) return false;
        if ((st.val = byte_low(st.val)) < 0) return false;
    }
    if (!narrow) byte_lane = mask_lane;
    return byte_lane > 0;
}
// The statements once for `n` vectors side by side, appended to `body`.
inline bool Rewriter::byte_pass(int n) {
    const int w = wide ? 1 : 0;
    // (8 bytes were loaded into 16: what was computed for the upper ones does not count)
    auto cut = [&](int r) { if (vf * byte_lane == 8) ins(body, VI_VMOVQ_LD, 0, r, 0, r, 0); };
    std::vector<int> pend(stmts.size(), -1);
    for (cur_copy = 0; cur_copy < n && !fail; cur_copy++) {
        for (auto& t : temps) t.reg = -1;
        for (size_t x = 0; x < stmts.size() && !fail; x++) {
            Stmt& st = stmts[x];
            if (st.k != Stmt::REDUCE) { std::map<std::string, std::vector<int>> none; if (!gen_stmt(st, none)) return false; continue; }
            load_reg.clear(); wide_reg.clear(); ref_uses.clear();
            count_refs(st.val); count_refs(st.cond);
            const int ar = st.breg;
            if (st.bk == Stmt::B_COUNT) {
                R m = gen(st.cond);
                if (fail) return false;
                int& p = pend[x];
                if (p < 0) { p = m.owned ? m.r : alloc(false); ins(body, VI_VPSUBB, w, p, byte_zero, m.r, 0); }       // (-1 in every byte of a lane that counts)
                else { ins(body, VI_VPSUBB, w, p, p, m.r, 0); release(m.r, m.owned); }
                if (cur_copy == n - 1) { cut(p); ins(body, VI_VPSADBW, w, p, p, byte_zero, 0); ins(body, VI_VPADDQ, 1, ar, ar, p, 0); release(p, true); }
            } else if (st.bk == Stmt::B_ANY || st.bk == Stmt::B_ALL) {
                R m = gen(st.cond);
                if (fail) return false;
                int r = m.r;
                if (!w && (st.bk == Stmt::B_ALL || vf * byte_lane == 8)) {                                                   // (the lanes this vector does not have)
                    if (!m.owned) r = alloc(false);
                    if (st.bk == Stmt::B_ALL) ins(body, VI_VPOR, 1, r, m.r, byte_high, 0); else ins(body, VI_VMOVQ_LD, 0, r, 0, m.r, 0);
                }
                ins(body, st.bk == Stmt::B_ANY ? VI_VPOR : VI_VPAND, 1, ar, ar, r, 0);
                release(r, m.owned || r != m.r);
            } else {
                const Kind k = N[st.val].k;
                const int in = st.op == '|' ? VI_VPOR : st.op == '^' ? VI_VPXOR : VI_VPAND;
                if (st.cond < 0 && foldable(st.val, k) && (st.bk == Stmt::B_SUM || (st.bk == Stmt::B_BITS && w))) {
                    if (st.bk == Stmt::B_BITS) ins(body, in, 1, ar, ar, 0, 0, addr(N[st.val].ref));
                    else { const int t = alloc(false); ins(body, VI_VPSADBW, w, t, byte_zero, 0, 0, addr(N[st.val].ref)); ins(body, VI_VPADDQ, 1, ar, ar, t, 0); release(t, true); }
                } else {
                    R v = gen(st.val);
                    if (fail) return false;
                    int r = v.owned ? v.r : alloc(false);
                    if (st.cond >= 0) { R m = gen(st.cond); ins(body, VI_VPAND, w, r, v.r, m.r, 0); release(m.r, m.owned); v.r = r; }
                    if (st.bk == Stmt::B_BITS) {
                        if (st.op != '&' && vf * byte_lane == 8) { ins(body, VI_VMOVQ_LD, 0, r, 0, v.r, 0); v.r = r; }
                        if (st.op == '&' && !w) { ins(body, VI_VPOR, 1, r, v.r, byte_high, 0); v.r = r; }
                        ins(body, in, 1, ar, ar, v.r, 0);
                    } else {
                        if (st.bk == Stmt::B_SSUM) { const R b = invariant("128", K_U8); ins(body, VI_VPXOR, w, r, v.r, b.r, 0); release(b.r, b.owned); v.r = r; }
                        if (vf * byte_lane == 8) { ins(body, VI_VMOVQ_LD, 0, r, 0, v.r, 0); v.r = r; }
                        ins(body, VI_VPSADBW, w, r, v.r, byte_zero, 0);
                        ins(body, VI_VPADDQ, 1, ar, ar, r, 0);
                    }
                    release(r, true);
                }
            }
            for (auto& lr : load_reg) release(lr.second, true);
            load_reg.clear(); wide_reg.clear();
        }
        for (auto& t : temps) if (t.reg >= 0) { release(t.reg, true); t.reg = -1; }
    }
    cur_copy = 0;
    return !fail;
}
inline bool Rewriter::byte_gen(bool keep_last, int copies, int low, std::string& out) {
    fail = false; why.clear();
    inv_slot.clear(); spill_decls.clear(); neg_reg = -1; neg_fn.clear();
    inv_reg.clear(); load_reg.clear(); ref_uses.clear(); pre.clear(); body.clear(); post.clear(); ones_reg = -1; nan_reg = -1; exact_mm = false;
    free_regs = 0xFFFFu; temp_regs = 0; byte_zero = byte_high = -1; lap_off = -1; no_j = false; held.clear();
    const std::string id = std::to_string(loop_id);
    jname = "__gvJ" + id; pname = "__gvP" + id + "_";
    bool sad = false, all = false;
    for (auto& st : stmts) if (st.k == Stmt::REDUCE) {
        sad |= st.bk == Stmt::B_COUNT || st.bk == Stmt::B_SUM || st.bk == Stmt::B_SSUM;
        const bool ones = st.bk == Stmt::B_ALL || (st.bk == Stmt::B_BITS && st.op == '&');
        all |= ones;
        st.breg = alloc(true);
        ins(pre, ones ? VI_VPCMPEQD : VI_VPXOR, 1, st.breg, st.breg, st.breg, 0);
    }
    if (sad) { byte_zero = alloc(true); ins(pre, VI_VPXOR, 1, byte_zero, byte_zero, byte_zero, 0); }
    if (fail) return false;
    const int V = 32 / byte_lane;                              // elements of a whole vector
    const long trip = const_trip >= 0 ? const_trip - (keep_last ? 1 : 0) : -1;
    halve = true;                                              // (the shorter vectors use the invariants of the whole ones)
    struct Off { Rewriter* r; ~Off() { r->halve = false; r->lap_off = -1; r->no_j = false; } } off{this};
    // For a vector of n elements. Of a shorter one the upper part is zero, which a sum and an OR do not see; an AND has to be told.
    auto pass = [&](int n, int c, std::string& o) {
        vf = n; wide = n == V; body.clear();
        if (all && !wide) {
            byte_high = alloc(false);
            ins(body, VI_VPCMPEQD, 0, byte_high, byte_high, byte_high, 0);                                             // the lanes there are (the rest is zero) ..
            if (n * byte_lane == 8) ins(body, VI_VMOVQ_LD, 0, byte_high, 0, byte_high, 0);
            const int t = alloc(false);
            ins(body, VI_VPCMPEQD, 1, t, t, t, 0); ins(body, VI_VPXOR, 1, byte_high, byte_high, t, 0);                 // .. and the others
            release(t, true);
        }
        const bool ok = byte_pass(c);
        if (byte_high >= 0) { release(byte_high, true); byte_high = -1; }
        o.swap(body); body.clear();
        return ok && !fail;
    };
    const int step = V * copies;
    std::string t4, t1, half, quart, core;
    if (trip >= 0 && trip <= 8L * V) {
        no_j = true;
        long at = 0;
        while (trip - at >= V) { const int c = (int)std::min<long>((trip - at) / V, copies); std::string one;
            // (the copies count from the start of this group)
            lap_off = -1; byte_base = at; if (!pass(V, c, one)) { byte_base = 0; return false; } core += one; at += (long)c * V; }
        for (int n : {V / 2, V / 4}) if (n >= low && trip - at >= n) { std::string one; byte_base = at; if (!pass(n, 1, one)) { byte_base = 0; return false; } core += one; at += n; }
        byte_base = 0;
        if (at == 0) return false;
        byte_done = at;
        core += var + " += " + std::to_string(at) + "; ";
    } else {
        byte_done = -1;
        if (!pass(V, copies, t4) || (copies > 1 && !pass(V, 1, t1)) || (V / 2 >= low && !pass(V / 2, 1, half)) || (V / 4 >= low && !pass(V / 4, 1, quart))) return false;
        const std::string C = "__gvC" + id, M = "__gvM" + id, K = keep_last ? " - 1" : "";
        core = "long " + jname + " = 0, " + M + " = " + C + " - " + std::to_string(step + (keep_last ? 1 : 0)) + "; while (" + jname + " <= " + M + ") { " + t4 + jname + " += " + std::to_string(step) + "; } ";
        if (copies > 1) core += M + " += " + std::to_string(step - V) + "; while (" + jname + " <= " + M + ") { " + t1 + jname + " += " + std::to_string(V) + "; } ";
        if (!half.empty()) core += "if (" + jname + " + " + std::to_string(V / 2) + " <= " + C + K + ") { " + half + jname + " += " + std::to_string(V / 2) + "; } ";
        if (!quart.empty()) core += "if (" + jname + " + " + std::to_string(V / 4) + " <= " + C + K + ") { " + quart + jname + " += " + std::to_string(V / 4) + "; } ";
        core += var + " += " + jname + "; ";
    }
    // ---- after the loop ----
    temp_regs = 0;
    for (auto& ir : inv_reg) release(ir.second, true);
    if (ones_reg >= 0) release(ones_reg, true);
    if (byte_zero >= 0) release(byte_zero, true);
    const std::string done = byte_done >= 0 ? std::to_string(byte_done) : jname;
    int nx = 0;
    for (auto& st : stmts) if (st.k == Stmt::REDUCE) {
        const int r = st.breg, t = alloc(true), u = alloc(true);
        if (fail) return false;
        const int in = sad && (st.bk == Stmt::B_COUNT || st.bk == Stmt::B_SUM || st.bk == Stmt::B_SSUM) ? VI_VPADDQ :
                       st.bk == Stmt::B_ANY ? VI_VPOR : st.bk == Stmt::B_ALL ? VI_VPAND : st.op == '|' ? VI_VPOR : st.op == '^' ? VI_VPXOR : VI_VPAND;
        ins(post, VI_VEXTRACTI128, 1, t, r, 0, 1); ins(post, in, 0, t, t, r, 0);
        ins(post, VI_VPSHUFD, 0, u, 0, t, 0xEE); ins(post, in, 0, t, t, u, 0);
        const std::string got = "__builtin_gpucc_vec(" + std::to_string((int)VI_OUT) + ",0,0," + std::to_string(t) + ",0," + std::to_string((int)VK_I64) + ")";
        const std::string val = st.bval >= 0 ? "(" + ntext(st.bval) + ")" : std::string("1");
        if (st.bk == Stmt::B_COUNT) {
            post += st.acc + " " + std::string(1, st.op) + "= " + (st.bval >= 0 ? val + " * " : std::string()) + "(" + got + (byte_lane > 1 ? " >> " + std::to_string(byte_lane == 2 ? 1 : byte_lane == 4 ? 2 : 3) : std::string()) + "); ";
        } else if (st.bk == Stmt::B_SUM || st.bk == Stmt::B_SSUM) {
            post += st.acc + " " + std::string(1, st.op) + "= (" + got + (st.bk == Stmt::B_SSUM ? " - 128 * (long)(" + done + ")" : std::string()) + "); ";
        } else if (st.bk == Stmt::B_ANY || st.bk == Stmt::B_ALL) {
            const std::string c = got + (st.bk == Stmt::B_ANY ? (st.bneg ? " == 0" : " != 0") : (st.bneg ? " != -1" : " == -1"));
            if (st.op == 'S') post += "if (" + c + ") " + st.acc + " = " + val + "; ";
            else if (st.bval >= 0) post += "if (" + c + ") " + st.acc + " |= " + val + "; ";
            else post += st.acc + " " + std::string(1, st.op) + "= (" + c + "); ";
        } else {
            const std::string v = "__gvX" + id + "_" + std::to_string(nx++), o = " " + std::string(1, st.op) + "= ", sh = v + " >> ";
            post += "long " + v + " = " + got + "; " + v + o + sh + "32; " + v + o + sh + "16; " + (byte_lane == 1 ? v + o + sh + "8; " : std::string()) + st.acc + o + "(" + cname(st.lane) + ")" + v + "; ";
        }
        release(t, true); release(u, true); release(r, true);
    }
    part_pre.clear(); part_core.clear();
    out = spill_decls + pre + core + post;
    ins(out, VI_VZEROUPPER, 0, 0, 0, 0, 0);
    loop_id++;
    return true;
}
// narrow: every element has 1 or 2 bytes and the work is done in lanes of that size. Otherwise after everything else failed: only counts and flags.
inline bool Rewriter::byte_loop(bool keep_last, std::string& vec, bool narrow) {
    byte_on = false;
    avg_mode = slim_mode = word_mode = word_both = quarter = sad_mode = two_mode = false;      // (left from the loop before, `word_mode` made stores of 8 bytes of 32)
    if (!opt.bytes || uses_counter || refs.empty()) return false;
    const std::string why0 = why;
    if (var.compare(0, 5, "__gvr") == 0) { if (keep_last) return false; for (auto& ir : irefs) if (ir.stored) return false; }      // (the upward copy of a downward loop, as in loop())
    byte_lane = narrow ? ksize(refs[0].sym.k) : 0;
    for (auto& r : refs) if (r.col || r.two || (narrow && (!kint(r.sym.k) || ksize(r.sym.k) != byte_lane || byte_lane > 2))) return false;
    bool looks = false, stores = false;
    for (auto& n : N) { looks |= is_mask(n.op); if (n.op == Node::SQRT || n.op == Node::DIV) return false; }
    for (auto& st : stmts) { looks |= st.k == Stmt::REDUCE; stores |= st.k == Stmt::STORE; if (st.k == Stmt::ISTORE) return false; if (!narrow && st.k == Stmt::STORE) return false; }
    if (!looks) return false;                                  // (plain arithmetic: loop() knows more about that)
    if (const_trip >= 0 && const_trip <= 3) return false;
    if (const_trip >= 0 && const_trip <= (long)UNR_MAX_TRIP) for (auto& r : refs) if (r.sym.dims > 0 && !r.sym.param && r.sym.ptr == 0 && r.sym.local) return false;
    for (auto& n : N) if (n.op == Node::REF && n.cond_ctx && !must.count(n.ref)) return false;
    const auto N0 = N; const auto stmts0 = stmts; const auto temps0 = temps; const auto refs0 = refs;
    const int vf0 = vf, fixed0 = fixed, id0 = loop_id; const bool wide0 = wide;
    auto back = [&]() { N = N0; stmts = stmts0; temps = temps0; refs = refs0; vf = vf0; fixed = fixed0; wide = wide0; loop_id = id0; fail = false; why = why0; halve = false; vec.clear(); return false; };
    if (!byte_stmts(narrow) || fail) return back();
    int low = 8 / byte_lane;
    if (low < 2) low = 2;
    if (!narrow) { bool small = false; for (auto& r : refs) small |= ksize(r.sym.k) < byte_lane; low = small && byte_lane == 8 ? 4 : 16 / byte_lane; }      // (elements that are widened are not read two at a time)
    if (!byte_guard.empty() && (!narrow || var.compare(0, 5, "__gvr") == 0)) return back();      // (a downward loop counts on the vectors having run)
    // the same pointer at another constant offset: the test at run time says `no more elements than the distance`
    for (size_t d = 0; d < refs.size(); d++) if (refs[d].stored) for (size_t r = 0; r < refs.size(); r++)
        if (r != d && refs[r].group == refs[d].group && std::abs(refs[r].off - refs[d].off) < (const_trip >= 0 ? const_trip : 64)) return back();
    bool ok = false;
    for (int c = opt.unroll > 0 ? opt.unroll : stores ? 2 : 4; c >= 1 && !ok; c >>= 1) { loop_id = id0; ok = byte_gen(keep_last, c, low, vec); if (const_trip >= 0 && byte_done == 0) break; }
    if (!ok) return back();
    fail = false; why.clear();
    std::string test;
    for (auto& g : byte_guard) test += (test.empty() ? "" : " && ") + g;
    if (!test.empty()) vec = "if (" + test + ") { " + vec + "} ";
    vf = low; wide = false; fixed = 0; lap = false; byte_on = true;
    if (const_trip >= 0 && byte_done == const_trip && test.empty()) fixed = (int)(const_trip / low);
    if (fixed && (long)fixed * vf != const_trip) fixed = 0;
    return true;
}

}  // namespace gpucc_vec
