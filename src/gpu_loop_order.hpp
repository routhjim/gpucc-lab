// gpu_loop_order.hpp: two loops in the wrong order for memory, where the matrix is flat, a list of rows or a member of a structure
// (docs/vectorize.md, "Loop order at run time").
//
//     for (x = 0; x < s->w; x++) for (y = 0; y < s->h; y++) d->p[y * d->w + x] = 255 - s->p[y * s->w + x];
//
// exchange() needs subscripts of their own for the two counters, because only then the text says that different x are different elements. Here that is measured:
// every reference moves by the same number of bytes, its stride, when the inner counter steps, so its elements in the whole nest are rows of equal length,
// a stride apart (or each where its row pointer says). Call "instance x" all statements of one x, in their order. Instances may be interleaved when no two
// of them touch a common byte that either writes, that is when every stored row
//   - and every other row of any reference are apart, or
//   - start at the same byte and have elements of the same size: then equal bytes mean equal x, and each instance keeps its own order;
// and when no stored row touches what else the nest reads: bounds, factors, pointers, members. All of it is tested before anything is stored. The
// tests: bounding ranges, else the distance of the starts modulo the stride, else (rows through pointers) a walk along both lists, which must be in order of address.
// The nest then runs row by row over plain pointers, with everything that holds still read once, and the text is scanned again for vector loops.
//
// Members of Rewriter (gpu_vec_rewrite.hpp); nothing here knows about the GPU.
#pragma once

namespace gpucc_vec {

inline Kind Rewriter::idx_kind(int e) const {
    const Node& n = N[e];
    switch (n.op) {
        case Node::LOOPVAR: { const Sym* y = find(n.ref == 0 ? var : var2); return y ? y->k : K_NONE; }
        case Node::LIT: case Node::SCAL: return kpromote(n.k);
        case Node::CAST: return n.k;
        case Node::NEG: return kpromote(idx_kind(n.a));
        default: return n.b >= 0 ? kcommon(idx_kind(n.a), idx_kind(n.b)) : K_NONE;
    }
}
// May the subscript e be computed with counters of 64 bits? 0: yes (an overflow would be undefined, or is one of 64 bits, where addresses wrap the same way);
// 1: when its value fits 32 bits without a sign, a test at run time; -1: no.
inline int Rewriter::idx_wraps(int e, bool top) const {
    const Node& n = N[e];
    if (n.op == Node::LOOPVAR || (step_of(e, 0) == 0 && step_of(e, 1) == 0)) return 0;
    const Kind k = idx_kind(e);
    if (k == K_NONE) return -1;
    if (n.op == Node::CAST) return ksize(k) == 8 ? idx_wraps(n.a, false) : -1;
    if (k == K_U32) return top ? 1 : -1;
    if (n.a >= 0 && idx_wraps(n.a, false)) return -1;
    if (n.b >= 0 && idx_wraps(n.b, false)) return -1;
    return 0;
}

inline bool Rewriter::order_nest(uint32_t i, uint32_t fe, const Hdr& ho, const Hdr& hi, Kind kj0, Kind kjb, Kind kk0, Kind kkb, uint32_t fi, int n_loops, NestRep& out) {
    const bool big = std::find(opt.order_big.begin(), opt.order_big.end(), (size_t)tok_off(i)) != opt.order_big.end();
    if (big && !(opt.order & 16)) return false;
    // ---- what is allowed at all ----
    bool column = false, rows = false, flat = false, stores = false;
    for (auto& r : nrefs) {
        if (r.sym.vol || (r.use & 4) || (!r.in_s && (r.use & 2))) return false;       // (4: after the exchange that one would walk down a column)
        if (r.in_s && (r.use & 8)) column = true;
        if (r.row) { rows = true; if (r.cond) return false; }
        if ((r.use & 3) == 3 && (r.use & 32)) flat = true;
        if (r.stored) { stores = true; if (!(r.use & 1) || ((r.use & 2) && !(r.use & 8))) return false; }      // (`x[i + j]`: one element apart, never a row)
    }
    // (the inner counter in front of or behind the inner loop: what the pass before, or this one, left in it)
    for (auto& pt : parts) if (!pt.loop) for (uint32_t q = pt.a; q < pt.b; q++) if (T[q].kind == T_ID && tx(q) == var2) return false;
    if (!column || (!stores && nreds.empty())) return false;
    if ((rows && !(opt.order & 2)) || (flat && !(opt.order & 1)) || (!path_via.empty() && !(opt.order & 4)) || (!nreds.empty() && !(opt.order & 8))) return false;
    for (auto& nt : ntemps) { if (idx_names.count(nt.name)) return false; scal_names.erase(nt.name); }
    for (auto& rd : nreds) if (scal_names.count(rd.name) || idx_names.count(rd.name) || ntemp_of(rd.name) >= 0) return false;
    // ---- the names read ----
    std::set<std::string> names = scal_names; names.insert(idx_names.begin(), idx_names.end());
    std::string g = "1";
    for (auto& nm : names) { const Sym* y = find(nm); if (!y || y->k == K_NONE) return false; g += " && " + kcheck(nm, y->k); }
    for (auto& c : cast_checks) g += " && " + c;
    names.insert(path_via.begin(), path_via.end());
    for (auto& r : nrefs) if (r.sym.ptr == 2 || (r.sym.ptr == 1 && r.sym.dims == 0) || (r.sym.dims > 0 && r.sym.param)) names.insert(r.name);
    std::vector<std::string> in_mem; std::set<std::string> regs;
    for (auto& nm : names) {
        const Sym* y = find(nm);
        if (!y || y->vol || y->is_typedef) return false;
        if (y->local && !addr_taken.count(nm)) regs.insert(nm);
        else if (y->st < 0 || y->ptr) in_mem.push_back(nm);      // (`g` of `g.w` is no value that is read)
    }
    regs.insert(ho.var); regs.insert(hi.var);
    if (ho.declared) regs.erase(ho.var);
    if (hi.declared) regs.erase(hi.var);
    for (auto& nt : ntemps) if (!nt.declared) { regs.insert(nt.name); g += " && " + kcheck(nt.name, nt.k); }
    for (auto& ty_ : ntypes) for (auto& nt : ntemps) if (nt.declared && tx(ty_.second) == nt.name) g += " && " + kcheck(text(ty_.first, ty_.second), nt.k, true);
    for (auto& rd : nreds) { regs.insert(rd.name); g += " && " + kcheck(rd.name, rd.k); }
    if (!regs.empty()) {
        g += " && __builtin_gpucc_vec(" + std::to_string((int)VI_ISREG) + ",0,0,0,0,0";
        for (auto& nm : regs) g += "," + nm;
        g += ")";
    }
    // ---- the distinct references ----
    struct D { const NRef* r; bool stored; int sz; bool by_row; };
    std::vector<D> ds; std::vector<int> d_of(nrefs.size());
    for (size_t x = 0; x < nrefs.size(); x++) {
        size_t q = 0;
        while (q < ds.size() && ds[q].r->text != nrefs[x].text) q++;
        if (q == ds.size()) ds.push_back({&nrefs[x], false, ksize(nrefs[x].sym.k), nrefs[x].row && nrefs[x].first_inner});
        ds[q].stored |= nrefs[x].stored; d_of[x] = (int)q;
    }
    if (ds.size() > 8) return false;
    const std::string id = std::to_string(loop_id++), v = "__gvo" + id;
    auto V = [&](const char* n, int x = -1) { return v + n + (x >= 0 ? std::to_string(x) : std::string()); };
    const std::string J0 = V("J"), JN = V("N"), K0 = V("K"), KN = V("M"), OK = V("Y"), sg = hi.down ? " - " : " + ";
    auto K = [&](const std::string& q) { return K0 + sg + "(" + q + ")"; };
    auto at = [&](int x, const std::string& q) {            // the address where row q of reference x begins
        const D& d = ds[x];
        return d.by_row ? "(char*)&" + nest_subst(d.r->t0, d.r->t1, J0, K(q)) : V("B", x) + " + (" + q + ") * " + V("S", x);
    };
    std::string t = "{ int " + V("X") + " = 0; if (" + g + ") { long " + J0 + " = (long)(" + text(ho.start0, ho.s1) + "), " + JN + " = (long)(" + text(ho.c0 + 2, ho.s2) + ") - " + J0 + (ho.incl ? " + 1; " : "; ");
    auto sign = [&](const std::string& a, const std::string& n, bool down) { return " && " + a + " >= 0 && " + a + (down ? " - " : " + ") + n + " >= 0"; };
    t += "if (" + JN + " >= " + std::to_string(big ? 16 : 32) + " && " + JN + " < 2147483647L" + (kunsigned(kcommon(ho.vs.k, kcommon(kj0, kjb))) ? sign(J0, JN, false) : "") + ") { ";
    t += "long " + K0 + " = (long)(" + text(hi.start0, hi.s1) + "), " + KN + " = " + (hi.down ? K0 + " - (long)(" + text(hi.c0 + 2, hi.s2) + ")" : "(long)(" + text(hi.c0 + 2, hi.s2) + ") - " + K0) + (hi.incl ? " + 1; " : "; ");
    int widest = 1;
    for (auto& d : ds) if (d.r->use & 8) widest = std::max(widest, d.sz);
    t += "if (" + KN + " >= " + (big ? "64" : "4") + " && " + KN + " < 2147483647L" + (kunsigned(kcommon(hi.vs.k, kcommon(kk0, kkb))) ? sign(K0, KN, hi.down) : "") +
         (big ? " && " + KN + " * " + JN + " >= " + std::to_string((1 << 20) / widest) : "");
    // subscripts computed in `unsigned`: no wrapping between the corners of the nest
    std::set<std::string> seen;
    for (auto& r : nrefs) for (auto& u : r.wrap) for (int q = 0; q < 4; q++) {
        const std::string j = "(double)(" + J0 + (q & 1 ? " + " + JN + " - 1)" : ")"), k = "(double)(" + K(q & 2 ? KN + " - 1" : "0") + ")";
        const std::string e = "(" + nest_subst(u.first, u.second, j, k) + ")";
        if (seen.insert(e).second) t += " && " + e + " >= 0.0 && " + e + " < 4294967296.0";
    }
    t += ") { ";
    // ---- where the rows are ----
    std::string tests; int n_tests = 0, n_walks = 0;
    auto need = [&](const std::string& c) { tests += "if (" + OK + " && !(" + c + ")) " + OK + " = 0; "; n_tests++; };
    std::vector<std::string> cells; seen.clear();
    t += "int " + OK + " = 1; ";
    for (int x = 0; x < (int)ds.size(); x++) {
        const D& d = ds[x];
        const std::string B = V("B", x), S = V("S", x), L = V("L", x), H = V("H", x), E = V("E", x), R = V("R", x), W = V("W", x);
        const std::string el = nest_subst(d.r->t0, d.r->t1, J0, K("0"));
        t += "if (!(" + kcheck(el, d.r->sym.k) + (d.r->row ? " && sizeof(" + nest_subst(d.r->t0, row_cell(*d.r), J0, K("0")) + ") == 8" : std::string()) + ")) " + OK + " = 0; ";
        t += "long " + E + " = " + ((d.r->use & 1) ? JN : std::string("1L")) + " * " + std::to_string(d.sz) + "; ";
        if (!d.by_row) {
            t += "char* " + B + " = (char*)&" + el + "; long " + S + " = " + ((d.r->use & 2) ? KN + " > 1 ? (char*)&" + nest_subst(d.r->t0, d.r->t1, J0, K("1")) + " - " + B + " : 0; " : std::string("0; "));
            if (stores) t += "char* " + L + " = " + S + " < 0 ? " + B + " + (" + KN + " - 1) * " + S + " : " + B + "; char* " + H + " = (" + S + " < 0 ? " + B + " : " + B + " + (" + KN + " - 1) * " + S + ") + " + E + "; ";
            if (d.stored && (d.r->use & 2)) need(S + " == 0 || " + S + " >= " + E + " || -" + S + " >= " + E);
        } else if (stores) {
            // R: the list runs downwards; W: it is in order
            const std::string q = V("q"), c = V("c"), p = V("p");
            t += "char* " + L + " = " + at(x, "0L") + "; char* " + H + " = " + at(x, KN + " - 1") + "; int " + R + " = " + H + " < " + L + ", " + W + " = 1; if (" + R + ") { char* " + c + " = " + L + "; " + L + " = " + H + "; " + H + " = " + c + "; } ";
            t += "{ char* " + p + " = " + L + "; for (long " + q + " = 1; " + q + " < " + KN + "; " + q + "++) { long " + V("r") + " = " + R + " ? " + KN + " - 1 - " + q + " : " + q + "; char* " + c + " = " + at(x, V("r")) + "; if (" + c + " < " + p +
                 (d.stored ? " || (" + c + " != " + p + " && " + c + " - " + p + " < " + E + ")" : std::string()) + ") " + W + " = 0; if (" + c + " < " + L + ") " + L + " = " + c + "; if (" + c + " > " + H + ") " + H + " = " + c + "; " + p + " = " + c + "; } } " + H + " = " + H + " + " + E + "; ";
            if (d.stored) need(W);
        }
        if (d.r->row && stores) {
            const uint32_t ce = row_cell(*d.r);
            const std::string a = nest_subst(d.r->t0, ce, J0, K("0")), b = nest_subst(d.r->t0, ce, J0, K(KN + " - 1"));
            if (seen.insert(a).second) {
                const int n = (int)cells.size(); cells.push_back(a);
                t += "char* " + V("c", n) + " = (char*)&" + a + "; char* " + V("d", n) + " = (char*)&" + b + "; if (" + V("d", n) + " < " + V("c", n) + ") { char* " + V("e") + " = " + V("c", n) + "; " + V("c", n) + " = " + V("d", n) + "; " + V("d", n) + " = " + V("e") + "; } " +
                     V("d", n) + " = " + V("d", n) + " + 8; ";
            }
        }
    }
    // ---- the tests ----
    auto step = [&](int x, const std::string& q) { const std::string dn = ds[x].by_row ? V("R", x) : V("S", x) + " < 0"; return at(x, "(" + dn + " ? " + KN + " - 1 - " + q + " : " + q + ")"); };
    for (int w = 0; w < (int)ds.size(); w++) if (ds[w].stored) {
        const std::string Lw = V("L", w), Hw = V("H", w), Ew = V("E", w);
        for (int r = 0; r < (int)ds.size(); r++) {
            if (r == w || (ds[r].stored && r < w)) continue;
            const bool same = (ds[r].r->use & 1) && ds[r].sz == ds[w].sz;      // (every stored one is selected by the outer counter)
            const std::string Lr = V("L", r), Hr = V("H", r), Er = V("E", r);
            n_tests++;
            tests += "if (" + OK + " && " + Hw + " > " + Lr + " && " + Hr + " > " + Lw + ") { ";
            if (!ds[w].by_row && !ds[r].by_row) {
                const std::string a = V("a"), b = V("b"), m = V("m");
                tests += "long " + a + " = " + V("S", w) + " < 0 ? -" + V("S", w) + " : " + V("S", w) + ", " + b + " = " + V("S", r) + " < 0 ? -" + V("S", r) + " : " + V("S", r) + ", " + m + " = " + V("B", r) + " - " + V("B", w) + "; " +
                         "if (" + a + " < " + b + ") { long " + V("e") + " = " + a + "; " + a + " = " + b + "; " + b + " = " + V("e") + "; } if (" + a + " == 0 || (" + b + " != 0 && " + b + " != " + a + ")) " + OK + " = 0; else { " + m + " = " + m + " % " + a + "; if (" + m + " < 0) " + m + " += " + a + "; " +
                         "if (!(" + (same ? "(" + m + " == 0 && " + a + " >= " + Ew + ") || " : std::string()) + "(" + m + " >= " + Ew + " && " + a + " - " + m + " >= " + Er + "))) " + OK + " = 0; } ";
            } else {
                const std::string x = V("x"), y = V("y"), a = V("a"), b = V("b");
                n_walks++;
                tests += (ds[r].by_row ? "if (!" + V("W", r) + ") " + OK + " = 0; else { " : std::string("{ ")) + "long " + x + " = 0, " + y + " = 0; char* " + a + " = " + Lw + "; char* " + b + " = " + Lr + "; for (;;) { " +
                         "if (" + b + " - " + a + " >= " + Ew + ") { " + x + "++; if (" + x + " >= " + KN + ") break; " + a + " = " + step(w, x) + "; } " +
                         "else if (" + a + " - " + b + " >= " + Er + (same ? " || " + a + " == " + b : std::string()) + ") { " + y + "++; if (" + y + " >= " + KN + ") break; " + b + " = " + step(r, y) + "; } else { " + OK + " = 0; break; } } } ";
            }
            tests += "} ";
        }
        auto apart = [&](const std::string& a, const std::string& b) {
            const std::string hull = "(" + Hw + " <= " + a + " || " + b + " <= " + Lw + ")";
            if (!ds[w].by_row) { need(hull); return; }
            n_tests++;
            const std::string q = V("q"), c = V("c");
            tests += "if (" + OK + " && !" + hull + ") { for (long " + q + " = 0; " + q + " < " + KN + "; " + q + "++) { char* " + c + " = " + at(w, q) + "; if (" + c + " + " + Ew + " > " + a + " && " + c + " < " + b + ") { " + OK + " = 0; break; } } } ";
        };
        for (size_t n = 0; n < cells.size(); n++) apart(V("c", (int)n), V("d", (int)n));
        for (auto& nm : in_mem) apart("(char*)&" + nm, "(char*)(&" + nm + " + 1)");
    }
    t += tests + "if (" + OK + ") { " + V("X") + " = 1; ";
    // ---- scalars in memory: read once ----
    std::map<std::string, std::string> held;
    for (auto& nm : in_mem) if (scal_names.count(nm)) { const std::string h = V("h", (int)held.size()); t += std::string(cname(find(nm)->k)) + " " + h + " = " + nm + "; "; held[nm] = h; }
    std::map<uint32_t, std::pair<uint32_t, std::string>> put;          // token -> the end and the text of what takes the place from there on
    for (size_t x = 0; x < nrefs.size(); x++) put[nrefs[x].t0] = {nrefs[x].t1, V("P", d_of[x]) + ((nrefs[x].use & 1) ? "[" + V("t") + "]" : std::string("[0]"))};
    for (auto& ty_ : ntypes) put[ty_.first] = {ty_.second, std::string()};
    bool uses_j = false, uses_k = false;
    for (auto& n : N) if (n.op == Node::LOOPVAR && n.k != K_NONE) (n.ref == 0 ? uses_j : uses_k) = true;
    const bool strips = !ntemps.empty();
    const std::string base = V("b"), Z = V("Z"), tt = V("t");
    auto body = [&](uint32_t a, uint32_t e) {
        std::string o;
        for (uint32_t q = a; q < e;) {
            auto p = put.find(q);
            if (p != put.end()) { o += p->second.second + " "; q = p->second.first; if (!p->second.second.empty()) continue; }
            if (T[q].kind == T_ID && !is(q - 1, ".") && !is(q - 1, "->")) {
                std::string nm(tx(q)); uint32_t z = q + 1;
                while ((is(z, ".") || is(z, "->")) && is_id(z + 1)) { nm += std::string(tx(z)) + std::string(tx(z + 1)); z += 2; }
                auto h = held.find(nm);
                const int x = ntemp_of(nm);
                if (h != held.end()) { o += h->second + " "; q = z; continue; }
                if (x >= 0) { o += V("T", x) + "[" + tt + "] "; q++; continue; }
                if (nm == var) { o += "(" + V("j") + " + " + tt + ") "; q++; continue; }
                if (nm == var2) { o += V("k") + " "; q++; continue; }
            }
            o += std::string(tx(q)) + " "; q++;
        }
        return o;
    };
    auto pointers = [&](uint32_t a, uint32_t e) {
        std::string o; std::set<int> done;
        for (size_t x = 0; x < nrefs.size(); x++) if (nrefs[x].t0 >= a && nrefs[x].t0 < e && done.insert(d_of[x]).second) {
            const std::string ty = cname(nrefs[x].sym.k);
            o += ty + "* " + V("P", d_of[x]) + " = (" + ty + "*)(" + at(d_of[x], (nrefs[x].use & 2) ? V("q") : std::string("0L")) + (strips && (nrefs[x].use & 1) ? " + " + base + " * " + std::to_string(ds[d_of[x]].sz) : std::string()) + "); ";
        }
        return o;
    };
    if (strips) {
        t += "for (long " + base + " = 0; " + base + " < " + JN + "; " + base + " += " + std::to_string(order_strip) + ") { int " + Z + " = " + JN + " - " + base + " < " + std::to_string(order_strip) + " ? (int)(" + JN + " - " + base + ") : " + std::to_string(order_strip) + "; ";
        for (size_t x = 0; x < ntemps.size(); x++) t += std::string(cname(ntemps[x].k)) + " " + V("T", (int)x) + "[" + std::to_string(order_strip) + "]; ";
    } else t += "int " + Z + " = (int)" + JN + "; ";
    if (uses_j) t += "int " + V("j") + " = (int)(" + J0 + (strips ? " + " + base : std::string()) + "); ";
    bool first = true;
    for (auto& pt : parts) {
        t += pt.loop ? "for (long " + V("q") + " = 0; " + V("q") + " < " + KN + "; " + V("q") + "++) { " : std::string("{ ");
        if (pt.loop && uses_k) t += "int " + V("k") + " = (int)(" + K(V("q")) + "); ";
        t += pointers(pt.a, pt.b);
        if (pt.loop && first) { out.inner_rel = t.size(); first = false; }
        t += "for (int " + tt + " = 0; " + tt + " < " + Z + "; " + tt + "++) { " + body(pt.a, pt.b) + "} } ";
    }
    for (size_t x = 0; x < ntemps.size(); x++) if (!ntemps[x].declared) t += ntemps[x].name + " = " + V("T", (int)x) + "[" + Z + " - 1]; ";
    if (strips) t += "} ";
    if (!ho.declared) t += ho.var + " = " + J0 + " + " + JN + "; ";
    if (!hi.declared) t += hi.var + " = " + K(KN) + "; ";
    t += "} } } } if (!" + V("X") + ") { ";
    out.orig_rel = t.size();
    t += text(i, fe) + " } }";
    out.t0 = i; out.t1 = fe; out.text = t; out.inner_for_off = T[fi].off; out.outer = ho.var; out.inner = hi.var; out.order = true; out.big = big;
    out.what = "nest over " + ho.var + ", " + hi.var + ": loops exchanged, " + (rows ? "rows through pointers, " : flat ? "flat, " : "") + (path_via.empty() ? "" : "members, ") + (nreds.empty() ? "" : std::to_string(nreds.size()) + " sum(s), ") +
               (ntemps.empty() ? "" : std::to_string(ntemps.size()) + " scalar(s) as rows, ") + (n_loops > 1 ? std::to_string(n_loops) + " inner loops, " : "") + std::to_string(n_tests) + " test(s), " + std::to_string(n_walks) + " walk(s)" + (big ? ", large ones only" : "");
    return true;
}

}  // namespace gpucc_vec
