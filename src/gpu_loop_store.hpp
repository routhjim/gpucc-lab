// gpu_loop_store.hpp: a place in memory that a loop adds to, in a local while the loop runs (docs/rangecut.md, "A place in new memory"). Part of class Pass (gpu_range_cut.hpp).
//
//     d = calloc(..); ..  for (l = a; l <= b; l++) *d = x[l] * y[l] + *d;     ->     { l = a; if (l <= b) { float t = *d; for (l = a; l <= b; l++) t = x[l] * y[l] + t; *d = t; } }
//
// Every pass would wait for the store of the one before. In general x may lie where d points. It cannot when d points into memory that malloc or calloc gave this
// call and the address has gone nowhere yet: then only names made from that pointer lead there, and nobody else (no call, no other thread) can look.
//
// New memory: pointers of the function whose address is never taken, grouped by the assignments between them. A group is new when everything assigned to its members is an
// allocation, a null pointer, or a member plus a number. Arrays of the function (one dimension) are members too, new by themselves. Anything else that is done with the value (stored, passed on, cast to a number) lets it out from there on;
// inside a loop around ours also when it stands behind. Names the parser did not see as names (initialisers in braces, odd statements) end the matter.
//
// The loop: innermost, left at its end or by `break` only, not entered from elsewhere; the place is read and written by a statement every pass runs first of all, or stored by one in front of the loop (so it exists), and
// its address does not change; no other name of the group stands in the loop.

struct Group { std::vector<int> up; std::vector<char> foreign; std::vector<std::vector<uint32_t>> out; bool made = false, any = false, back = false; } G_;
int root(int v) { while (G_.up[v] != v) v = G_.up[v] = G_.up[G_.up[v]]; return v; }
void join(int a, int b) { a = root(a); b = root(b); if (a == b) return; G_.up[b] = a; G_.foreign[a] |= G_.foreign[b]; G_.out[a].insert(G_.out[a].end(), G_.out[b].begin(), G_.out[b].end()); }
bool pointer(int v) const { return v >= 0 && V[v].to != K_NONE && !V[v].param && !taken.count(v); }
bool allocates(int x) const { return N[x].k == N_CALL && N[N[x].ch[0]].k == N_ID && N[N[x].ch[0]].sym < 0 && in(tx(N[N[x].ch[0]].b), {"malloc", "calloc", "aligned_alloc"}) && !fns.count(tx(N[N[x].ch[0]].b)); }
// The members whose value is part of the value of x (in f); what becomes of them inside x is noted.
void flow(int x, std::set<int>& f) {
    const Node q = N[x]; std::set<int> a, b;
    auto lets = [&](const std::set<int>& o) { for (int v : o) G_.out[root(v)].push_back(q.b); };
    switch (q.k) {
        case N_ID: if (pointer(q.sym)) f.insert(q.sym); return;
        case N_NUM: case N_STR: case N_SIZE: return;
        case N_INDEX: case N_DEREF: case N_MEMBER: for (size_t c = 0; c < q.ch.size(); c++) flow(q.ch[c], a); return;          // a load (or a store): what lies there
        case N_LOGIC: for (int c : q.ch) flow(c, a); return;
        case N_UN: flow(q.ch[0], a); if (!is(q.op, "!")) lets(a); return;
        case N_BIN: flow(q.ch[0], a); flow(q.ch[1], b); if (prec(q.op) == 5 || prec(q.op) == 6 || (is(q.op, "-") && !a.empty() && !b.empty())) return;
            f.insert(a.begin(), a.end()); f.insert(b.begin(), b.end()); return;
        case N_ADDR: { const Node& c = N[q.ch[0]]; if (c.k == N_INDEX) { flow(c.ch[0], f); flow(c.ch[1], a); } else if (c.k == N_DEREF) flow(c.ch[0], f); else { flow(q.ch[0], a); lets(a); } return; }
        case N_CAST: case N_INC: flow(q.ch[0], f); return;
        case N_COND: flow(q.ch[0], a); flow(q.ch[1], f); flow(q.ch[2], f); return;
        case N_COMMA: flow(q.ch[0], a); flow(q.ch[1], f); return;
        case N_ASSIGN: {
            flow(q.ch[1], a); const Node& l = N[q.ch[0]];
            if (l.k == N_ID && pointer(l.sym)) { f.insert(l.sym); if (is(q.op, "=")) gives(l.sym, q.ch[1], a); else lets(a); return; }
            flow(q.ch[0], b); lets(a); f.insert(a.begin(), a.end()); return;
        }
        case N_CALL: {
            const Node& c = N[q.ch[0]]; const sv name = c.k == N_ID && c.sym < 0 ? tx(c.b) : sv();
            for (int y : q.ch) flow(y, a);
            if (!name.empty() && !fns.count(name) && in(name, {"free", "printf", "fprintf", "fread", "fwrite", "memset", "memcmp", "puts", "fputs", "strlen"})) { if (name == "memset") f = a; return; }
            lets(a); f.insert(a.begin(), a.end()); return;
        }
    }
}
// v = x, where the members in a are part of x
void gives(int v, int x, const std::set<int>& a) { if (!fresh_value(x)) G_.foreign[root(v)] = 1; for (int o : a) join(v, o); }
bool fresh_value(int x) const {
    const Node& q = N[x]; long v; Kind k;
    switch (q.k) {
        case N_NUM: return number(q.op, v, k) && v == 0;
        case N_ID: return pointer(q.sym);
        case N_CAST: return q.ck == K_NONE && fresh_value(q.ch[0]);
        case N_CALL: return allocates(x);
        case N_ASSIGN: return is(q.op, "=") && N[q.ch[0]].k == N_ID && pointer(N[q.ch[0]].sym);          // (looked at by itself)
        case N_INC: return N[q.ch[0]].k == N_ID && pointer(N[q.ch[0]].sym);
        case N_BIN: return (is(q.op, "+") || is(q.op, "-")) && N[q.ch[0]].k != N_NUM && fresh_value(q.ch[0]) && !mentions(q.ch[1]);
        case N_ADDR: return N[q.ch[0]].k == N_INDEX ? fresh_value(N[q.ch[0]].ch[0]) && !mentions(N[q.ch[0]].ch[1]) : N[q.ch[0]].k == N_DEREF && fresh_value(N[q.ch[0]].ch[0]);
        default: return false;
    }
}
bool mentions(int x) const { if (N[x].k == N_ID && N[x].sym >= 0 && V[N[x].sym].to != K_NONE) return true; for (int c : N[x].ch) if (mentions(c)) return true; return false; }
void groups_of(const Stmt& st) {
    std::set<int> a;
    if (st.k == S_LABEL) G_.back = true;
    if (st.x >= 0) flow(st.x, a);          // (what `return` gives away nobody here sees any more)
    if (st.step >= 0) flow(st.step, a);
    for (auto& d : st.dec) if (d.second >= 0) { std::set<int> f; flow(d.second, f); if (pointer(d.first)) gives(d.first, d.second, f); else for (int v : f) G_.out[root(v)].push_back(N[d.second].b); }
    for (auto& c : st.sub) groups_of(c);
}
bool groups(const Stmt& body) {
    if (G_.made) return G_.any;
    const size_t m = V.size();
    G_ = Group(); G_.made = true; G_.up.resize(m); G_.foreign.assign(m, 0); G_.out.assign(m, {});
    for (size_t v = 0; v < m; v++) G_.up[v] = (int)v;
    bool call = false;
    for (uint32_t i = body.b; i < body.e; i++) if (T[i].kind == T_ID) { if (is(i, "malloc") || is(i, "calloc") || is(i, "aligned_alloc")) call = true; if (tx(i).find("setjmp") != sv::npos) return false; }
    for (auto& v : V) call |= v.array;
    if (!call) return false;
    groups_of(body);
    // every token with the name of a member must be one the parser saw
    std::unordered_map<sv, int> seen; for (size_t v = 0; v < m; v++) if (pointer((int)v)) seen[V[v].name] = 0;
    std::vector<char> skip(body.e - body.b, 0), got(body.e - body.b, 0);
    for (auto& x : N) if (x.b >= body.b && x.e <= body.e) { if (x.k == N_SIZE) std::fill(skip.begin() + (x.b - body.b), skip.begin() + (x.e - body.b), 1); else if (x.k == N_ID) { uint32_t t = x.b; while (punct(t, '(')) t++; got[t - body.b] = 1; } else if (x.k == N_MEMBER) got[x.op + 1 - body.b] = 1; }
    for (auto& v : V) if (v.at >= body.b && v.at < body.e) got[v.at - body.b] = 1;
    std::set<sv> lost; for (uint32_t i = body.b; i < body.e; i++) if (T[i].kind == T_ID && !skip[i - body.b] && !got[i - body.b] && seen.count(tx(i))) lost.insert(tx(i));
    for (size_t v = 0; v < m; v++) if (pointer((int)v)) { if (lost.count(V[v].name)) G_.foreign[root((int)v)] = 1; else G_.any = true; }
    return G_.any;
}
// Unchanging in the loop: locals that are not written (w) and operations on them. Members are allowed.
bool stays(int x, const Stmt& lp, const std::set<int>& w, int& mem) const {
    const Node& q = N[x]; long v; Kind k;
    if (q.k == N_NUM) return number(q.op, v, k);
    if (q.k == N_ID) {
        if (q.sym < 0 || (V[q.sym].at >= lp.b && V[q.sym].at < lp.e) || w.count(q.sym)) return false;
        if (pointer(q.sym)) { if (mem >= 0 && mem != q.sym) return false; mem = q.sym; return true; }
        return tracked(q.sym);
    }
    if (q.k == N_BIN && (is(q.op, "+") || is(q.op, "-") || is(q.op, "*"))) return stays(q.ch[0], lp, w, mem) && stays(q.ch[1], lp, w, mem);
    return (q.k == N_UN && is(q.op, "-")) ? stays(q.ch[0], lp, w, mem) : q.k == N_CAST && kint(q.ck) ? stays(q.ch[0], lp, w, mem) && mem < 0 : false;
}
bool plain_names(int x) const { const Node& q = N[x]; if (q.k == N_ID) return q.sym >= 0 && !taken.count(q.sym) && (tracked(q.sym) || V[q.sym].to != K_NONE); if (q.k == N_INDEX || q.k == N_DEREF || q.k == N_MEMBER || q.k == N_CALL || q.k == N_SIZE) return false; for (int c : q.ch) if (!plain_names(c)) return false; return true; }
static bool leaves_fn(const Stmt& s) { if (s.k == S_RETURN || s.k == S_GOTO || s.k == S_LABEL || s.k == S_ODD) return true; for (auto& c : s.sub) if (leaves_fn(c)) return true; return false; }
void members_in(int x, std::vector<int>& o) const { if (N[x].k == N_ID && pointer(N[x].sym)) o.push_back(x); for (int c : N[x].ch) members_in(c, o); }
void exprs(const Stmt& st, std::vector<int>& o) const { if (st.x >= 0) o.push_back(st.x); if (st.step >= 0) o.push_back(st.step); for (auto& d : st.dec) if (d.second >= 0) o.push_back(d.second); for (auto& c : st.sub) exprs(c, o); }
void occurs(int x, const std::string& t, std::vector<int>& o) const { if ((N[x].k == N_INDEX || N[x].k == N_DEREF) && squeeze_ids(N[x].b, N[x].e) == t) { o.push_back(x); return; } for (int c : N[x].ch) occurs(c, t, o); }

// The place t (node l) was read or written by a statement in front of the loop that always runs before it: so it exists, whatever the loop's own conditions say.
bool there(const std::vector<const Stmt*>& before, const std::string& t, int l) const {
    std::set<int> nm; names(l, nm);
    for (size_t k = before.size(), c = 0; k-- > 0 && c < 6; c++) {
        const Stmt& q = *before[k];
        if (entered(q, false) || jumps(q) || q.k == S_RETURN) return false;
        for (int v : changed(q.b, q.e)) if (nm.count(v)) return false;
        if (q.k == S_EXPR) { int x = q.x; std::vector<int> o; if (N[x].k == N_ASSIGN) { occurs(N[x].ch[0], t, o); } if (!o.empty()) return true; }
    }
    return false;
}
bool store_out(const Stmt& lp, const std::vector<const Stmt*>& around, const std::vector<const Stmt*>& before) {
    const Stmt& body = lp.sub.back();
    if (loop_in(body) || T_count(lp) > opt.max_toks || lp.x < 0 || effects(lp.x) || !plain_names(lp.x) || entered(lp, false) || leaves_fn(body)) return false;
    const std::set<int> w0 = changed(lp.b, lp.e);
    std::vector<const Stmt*> top; if (body.k == S_BLOCK) for (auto& c : body.sub) top.push_back(&c); else top.push_back(&body);
    std::vector<int> all; exprs(lp, all);
    struct Cand { int x; const Stmt* p; bool sure; }; std::vector<Cand> cands; bool every = true;
    for (const Stmt* p : top) {
        if (jumps(*p)) every = false;          // from here on not every pass
        if (p->k == S_EXPR && N[p->x].k == N_ASSIGN) cands.push_back({p->x, p, every});
        else { std::vector<int> in_; exprs(*p, in_); for (int x : in_) if (N[x].k == N_ASSIGN) cands.push_back({x, p, false}); }
    }
    for (const Cand& cand : cands) {
        const Stmt* p = cand.p;
        const Node& as = N[cand.x]; const Node& l = N[as.ch[0]];
        if (l.k != N_INDEX && l.k != N_DEREF) continue;
        // `v = address;` in front of it in the loop, always the same
        std::set<int> w = w0; int set_ = -1; uint32_t set_at = 0;
        std::vector<int> ms; members_in(as.ch[0], ms);
        if (cand.sure) for (const Stmt* q : top) {
            if (q == p) break;
            if (q->k != S_EXPR || N[q->x].k != N_ASSIGN || !is(N[q->x].op, "=") || N[N[q->x].ch[0]].k != N_ID) continue;
            const int v = N[N[q->x].ch[0]].sym; int mem = -1, n = 0;
            if (!pointer(v) || (V[v].at >= lp.b && V[v].at < lp.e) || !stays(N[q->x].ch[1], lp, w0, mem) || mem < 0) continue;
            for (auto& x : N) if ((x.k == N_ASSIGN || x.k == N_INC) && x.b >= lp.b && x.e <= lp.e && N[x.ch[0]].k == N_ID && N[x.ch[0]].sym == v) { if (n == 0 || x.b != q->b) n++; }
            bool early = false; for (auto& x : N) if (x.k == N_ID && x.sym == v && x.b >= lp.b && x.b < q->b) early = true;
            if (n == 1 && !early) { w.erase(v); set_ = q->x; set_at = q->b; }
        }
        int mem = -1, m2 = -1;
        if (l.k == N_DEREF ? !stays(l.ch[0], lp, w, mem) : !(stays(l.ch[0], lp, w, mem) && stays(l.ch[1], lp, w, m2) && m2 < 0)) continue;
        if (mem < 0) continue;
        const std::string t = squeeze_ids(l.b, l.e);
        std::vector<int> oc; for (int x : all) occurs(x, t, oc);
        bool reads = !is(as.op, "="); { std::vector<int> r; occurs(as.ch[1], t, r); reads |= !r.empty(); }
        if (!reads || (!cand.sure && !there(before, t, as.ch[0]))) continue;
        if (!groups(*fn_body)) return false;
        const int g = root(mem); if (G_.foreign[g]) continue;
        bool ok = true;
        for (uint32_t at : G_.out[g]) { if (at < lp.e || G_.back) ok = false; for (auto* a : around) if (at >= a->b && at < a->e) ok = false; }
        for (int x : all) { std::vector<int> m; members_in(x, m); for (int y : m) if (root(N[y].sym) == g) { bool in_ = set_ >= 0 && N[y].b >= N[set_].b && N[y].e <= N[set_].e; for (int o : oc) in_ |= N[y].b >= N[o].b && N[y].e <= N[o].e; ok &= in_; } }
        if (!ok) continue;
        const std::string id = "__gpucc_sum" + std::to_string(opt.round) + "_" + std::to_string(nstill++), cond = squeeze_ids(N[lp.x].b, N[lp.x].e);
        std::string pre = "{ ", first;
        if (lp.k == S_FOR) {
            const Stmt& in_ = lp.sub[0]; if (in_.k == S_DECL) { for (auto& d : in_.dec) if (d.second >= 0 && !plain_names(d.second)) return false; } else if (in_.x >= 0 && !plain_names(in_.x)) return false;
            pre += squeeze_ids(in_.b, in_.e) + " ";
        }
        if (set_ >= 0) first = squeeze_ids(N[set_].b, N[set_].e) + "; ";
        if (lp.k != S_DO) pre += "if (" + cond + ") ";
        pre += "{ " + first + ctype(V[mem].to) + " " + id + " = " + t + "; ";
        cuts.push_back({T[lp.b].off, T[lp.b].off, pre});
        if (lp.k == S_FOR && lp.sub[0].k != S_DECL && lp.sub[0].x >= 0 && !again(lp.sub[0].x)) cuts.push_back({T[lp.sub[0].b].off, (size_t)T[lp.sub[0].e - 1].off, ""});
        for (int o : oc) { std::string r = id; for (size_t c = T[N[o].b].off, e = T[N[o].e - 1].off; c < e; c++) if (s[c] == '\n') r += '\n'; cuts.push_back({T[N[o].b].off, (size_t)T[N[o].e - 1].off + T[N[o].e - 1].len, r}); }
        const size_t end = (size_t)T[lp.e - 1].off + T[lp.e - 1].len; cuts.push_back({end, end, " " + t + " = " + id + "; } }"});
        if (report) report->push_back(fn + ": " + t + " in a local while the loop runs");
        (void)set_at; return true;
    }
    return false;
}
const Stmt* fn_body = nullptr;
// `i = a, j = b`: the same when done twice
bool again(int x) const {
    std::set<int> set_, used; bool ok = true;
    auto one = [&](auto&& me, int y) -> void { const Node& q = N[y]; if (q.k == N_COMMA) { me(me, q.ch[0]); me(me, q.ch[1]); return; } if (q.k != N_ASSIGN || !is(q.op, "=") || N[q.ch[0]].k != N_ID || effects(q.ch[1])) { ok = false; return; } set_.insert(N[q.ch[0]].sym); names(q.ch[1], used); };
    one(one, x); for (int v : set_) if (used.count(v)) ok = false;
    return ok;
}
bool stores(const Stmt& st, std::vector<const Stmt*>& around, const std::vector<const Stmt*>& before = {}) {
    const bool lp = st.k == S_FOR || st.k == S_WHILE || st.k == S_DO;
    if (lp && !loop_in(st.sub.back())) return store_out(st, around, before);
    if (lp) around.push_back(&st);
    bool r = false; std::vector<const Stmt*> bf; for (auto& c : st.sub) { r |= stores(c, around, bf); if (st.k == S_BLOCK) bf.push_back(&c); }
    if (lp) around.pop_back();
    return r;
}
