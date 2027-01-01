// Calls that only read memory, made once per loop instead of in every turn (docs/aocc.md, "Calls that only read").
//
//     for (i = 0; i < 100; i++) r = sum(root);      for (i = 0; i < strlen(s); i++) n += s[i] == 'x';
//
// Plain host C++, preprocessed text in and out. Parser and proof are those of idle_rewrite.hpp: a proven function writes nothing outside its own
// frame. If the loop writes no memory either and the arguments do not change in it, every call gives the same result. The call is
// not moved: the loop gets a variable and a flag in front of it, and the first call that is reached fills them,
//
//     { int __oc_h0 = 0; int __oc_v0; for (...) r = ((int)(__oc_h0 ? __oc_v0 : (__oc_h0 = 1, __oc_v0 = sum(root)))); }
//
// so nothing has to be known about whether the call is reached, whether it ends, or what else happens before it.
// A function that does not read memory at all (fib(20), pow(x, 3.0)) may be called in a loop that writes memory.
//
// Only worth it for functions with a loop or recursion in them (`heavy`) and the library's. Left alone: loops with any other call than proven
// ones and plain output, with a label, volatile, inline assembly, or a loop that changes no variable (it waits for another thread).
#pragma once
#include "idle_rewrite.hpp"

namespace gpucc_ic {

struct Hoist {
    Unit& u; std::vector<std::string>* rep; std::map<size_t, std::string> before, after; int n = 0;
    struct Lib { const char* name; const char* type; bool reads; };
    static const Lib* lib(sv x) {
        static const Lib t[] = {{"strlen", "unsigned long", true}, {"strcmp", "int", true}, {"strncmp", "int", true}, {"memcmp", "int", true}, {"strcasecmp", "int", true}, {"strncasecmp", "int", true},
            {"sin", "double", false}, {"cos", "double", false}, {"tan", "double", false}, {"atan", "double", false}, {"atan2", "double", false}, {"exp", "double", false}, {"log", "double", false}, {"log10", "double", false},
            {"pow", "double", false}, {"fmod", "double", false}, {"sinf", "float", false}, {"cosf", "float", false}, {"tanf", "float", false}, {"atanf", "float", false}, {"atan2f", "float", false}, {"expf", "float", false},
            {"logf", "float", false}, {"powf", "float", false}, {"fmodf", "float", false}};
        for (const Lib& l : t) if (x == l.name) return &l;
        return nullptr;
    }
    static bool output(sv x) { return Unit::in(x, {"printf", "puts", "putchar"}); }   // writes no memory of the program (`%n` aside)
    std::map<const Func*, int> cst;            // 1: reads no memory, -1: does, 2: being looked at
    bool constant(const Func& g) {
        auto c = cst.find(&g); if (c != cst.end()) return c->second == 1;
        cst[&g] = 2; bool ok = true; const Unit& w = *g.u;
        for (size_t k = 0; k < g.n.size() && ok; k++) {
            const Node& x = g.n[k];
            if (x.k == N_DEREF || x.k == N_ARROW || (x.k == N_INDEX && w.root(g, (int)k) < 0) || (x.k == N_ID && x.sym < 0 && w.globals.count(w.tx(x.op)))) ok = false;
            if (x.k == N_CALL && g.n[x.ch[0]].k == N_ID) { const Func* h = w.find(w.tx(g.n[x.ch[0]].op)); const Lib* l = h ? nullptr : lib(w.tx(g.n[x.ch[0]].op)); if ((h && h != &g && !constant(*h)) || (l && l->reads)) ok = false; }
        }
        cst[&g] = ok ? 1 : -1;
        return ok;
    }
    const Func& f; explicit Hoist(Unit& a, const Func& b, std::vector<std::string>* r) : u(a), rep(r), f(b) {}

    void loops(const Stmt& s, std::set<int>& taken) {
        if (s.k == S_OTHER && (u.is(s.b, "for") || u.is(s.b, "while") || u.is(s.b, "do"))) one(s, taken);
        for (const Stmt& c : s.sub) if (c.k == S_BLOCK || c.k == S_OTHER) loops(c, taken);
    }
    bool labels(const Stmt& s, bool sw) const {
        if (s.k == S_OTHER) {
            if (u.is(s.b, "switch")) sw = true;
            else if (u.is(s.b, "case") || u.is(s.b, "default")) { if (!sw) return true; }
            else if (u.T[s.b].kind == T_ID && u.is(s.b + 1, ":")) return true;
        }
        for (const Stmt& c : s.sub) if (labels(c, sw)) return true;
        return false;
    }
    struct Call { int node; std::string name, type; bool reads; };
    void one(const Stmt& s, std::set<int>& taken) {
        int head = s.b;                        // the first part of a `for` runs once
        if (u.is(s.b, "for")) { int d = 0; for (head = s.b + 2; d || !u.is(head, ";"); head++) { if (u.is(head, "(") || u.is(head, "[") || u.is(head, "{")) d++; else if (u.is(head, ")") || u.is(head, "]") || u.is(head, "}")) d--; } }
        if (u.is(s.b, "do") && u.is(s.e - 2, ")") && u.is(s.e - 3, "0") && u.is(s.e - 4, "(")) return;
        auto inside = [&](const Node& x) { return x.b >= s.b && x.e <= s.e; };
        std::vector<Call> calls; std::set<int> set; bool writes = false, moves = false;
        std::vector<std::pair<int, int>> szof; for (const Node& x : f.n) if (x.k == N_SIZEOF && inside(x)) szof.push_back({x.b, x.e});
        for (size_t k = 0; k < f.n.size(); k++) {
            const Node& x = f.n[k]; if (!inside(x)) continue;
            if (x.k == N_ASSIGN || x.k == N_INCDEC) {
                int v = u.root(f, x.ch[0]);
                if (v < 0) { writes = true; continue; }
                set.insert(v); if (x.b > head) moves = true;
                const Var& q = f.vars[v]; if (q.addr || q.stat || q.t.dims || q.t.agg || q.bad) writes = true;
            }
            if (x.k != N_CALL) continue;
            const Node& c = f.n[x.ch[0]]; if (c.k != N_ID || c.sym >= 0) return;
            sv nm = u.tx(c.op); const Func* g = u.find(nm); const int na = (int)x.ch.size() - 1;
            if (!g && (u.by.count(std::string(nm)) || u.globals.count(nm) || u.vol.count(nm))) return;
            if (g) { if (!g->pure) return; if (g->heavy && !taken.count((int)k) && x.b > head && u.takes(f, *g, na)) calls.push_back({(int)k, g->name, g->ret, !constant(*g)}); }
            else if (const Lib* l = lib(nm)) { if (!taken.count((int)k) && x.b > head && u.first.count(nm)) calls.push_back({(int)k, std::string(nm), l->type, l->reads}); }
            else if (output(nm)) { if (!na || f.n[x.ch[1]].k != (nm == "printf" ? N_CONST : f.n[x.ch[1]].k) || (nm == "printf" && u.text(x.b, x.e).find("%") != std::string::npos && percent_n(u.text(x.b, x.e)))) return; }
            else if (!Unit::libm(nm)) return;
        }
        if (calls.empty()) return;
        if (labels(s, false) || (s.b > 0 && u.T[s.b - 1].kind == T_HASH)) return;
        for (int i = s.b; i < s.e; i++) if (u.T[i].kind == T_HASH || (u.T[i].kind == T_ID && (Unit::isvol(u.tx(i)) || (!Unit::keyword(u.tx(i)) && u.vol.count(u.tx(i)))))) return;
        for (size_t v = 0; v < f.vars.size(); v++) if (f.vars[v].tok >= s.b && f.vars[v].tok < s.e) set.insert((int)v);      // declared in the loop
        std::set<std::string> made; std::string decl;
        for (const Call& c : calls) {
            const Node& x = f.n[c.node]; bool ok = !(c.reads && (writes || !moves));
            for (auto& z : szof) if (x.b >= z.first && x.e <= z.second) ok = false;
            for (const Call& o : calls) if (taken.count(o.node) && f.n[o.node].b <= x.b && x.e <= f.n[o.node].e) ok = false;   // inside one that is taken
            for (size_t k = 1; k < x.ch.size() && ok; k++) ok = steady(x.ch[k], set, writes);
            // the type must mean the same in front of the loop
            std::vector<Tok> t; lex(c.type, t); for (const Tok& q : t) if (q.kind == T_ID) for (const Var& v : f.vars) if (v.name == sv(c.type).substr(q.off, q.len)) ok = false;
            if (!ok) continue;
            if (c.type.find("struct") != std::string::npos || c.type.find("union") != std::string::npos) if (c.type.find('*') == std::string::npos) continue;
            const std::string id = std::to_string(u.nsite++), h = "__oc_h" + id, v = "__oc_v" + id;
            decl += "int " + h + " = 0; " + c.type + " " + v + "; ";
            // later in the text = inner; an outer call at the same place is taken first and bars the inner one
            before[u.T[x.b].off] += "((" + c.type + ")(" + h + " ? " + v + " : (" + h + " = 1, " + v + " = ";
            const Tok& l = u.T[x.e - 1]; after[l.off + l.len] = ")))" + after[l.off + l.len];
            taken.insert(c.node); n++;
            if (rep) rep->push_back("in " + f.name + ": once per loop: " + u.q(x.b, x.e));
        }
        if (decl.empty()) return;
        std::string& b = before[u.T[s.b].off]; b = "{ " + decl + b;
        const Tok& l = u.T[s.e - 1]; after[l.off + l.len] += " }";
    }
    static bool percent_n(const std::string& s) {
        for (size_t i = 0; i + 1 < s.size(); i++) if (s[i] == '%') { size_t k = i + 1; while (k < s.size() && strchr("0123456789.-+ #*hlLqjzt'$", s[k])) k++; if (k < s.size() && s[k] == 'n') return true; i = k; }
        return false;
    }
    bool steady(int k, const std::set<int>& set, bool writes) const {
        const Node& x = f.n[k];
        switch (x.k) {
            case N_ID: if (x.sym >= 0) return !set.count(x.sym) && !f.vars[x.sym].bad && !(writes && (f.vars[x.sym].addr || f.vars[x.sym].stat || f.vars[x.sym].t.agg)); return !writes || !u.globals.count(u.tx(x.op));
            case N_CONST: case N_SIZEOF: return true;
            case N_ASSIGN: case N_INCDEC: case N_CALL: return false;
            case N_MEMBER: case N_ARROW: case N_DEREF: case N_INDEX: if (writes) return false; break;
            default: break;
        }
        for (int c : x.ch) if (!steady(c, set, writes)) return false;
        return true;
    }
};

inline int Unit::once(std::string& out, std::vector<std::string>* rep) {
    int n = 0; std::map<size_t, std::string> ed, ea; 
    for (Func& f : store) {
        if (!f.parse_err.empty() || !f.effect.empty() || !f.body.e) continue;
        Hoist h(*this, f, rep); std::set<int> taken; h.loops(f.body, taken); n += h.n;
        if (h.n) { ed.merge(h.before); ea.merge(h.after); }
    }
    if (!n) return 0;
    for (auto& e : ed) ea[e.first] += e.second;      // what ends at a place comes before what starts there
    out.clear(); size_t at = 0; for (auto& e : ea) { out += S.substr(at, e.first - at); out += e.second; at = e.first; } out += S.substr(at); return n;
}

// A look at the tokens only, for nearly every program has no such call and the parser takes 90 ms per MB: which functions have a loop
// that calls nothing but what may be proven, one of them worth keeping, and which functions those loops call. Errs towards
// parsing too much; a function with a header it cannot name is unknown, and a loop that calls it is left alone.
struct Screen {
    struct Fn { std::set<sv> calls; bool quiet = true, heavy = false, more = false; struct Loop { std::set<sv> calls, same; bool writes; }; std::vector<Loop> loops; };   // same: those with arguments the loop does not assign; writes: a member
    std::map<sv, Fn> fn;
    void read(const Unit& u, std::vector<sv>& has) {
        const auto& T = u.T; const int n = (int)T.size();
        auto ch = [&](int i) { return T[i].kind == T_PUNCT && T[i].len == 1 ? u.S[T[i].off] : '\0'; };
        std::vector<int> mt(n, -1), st;        // the bracket that closes, or opens, this one
        for (int i = 0; i < n; i++) { char c = ch(i); if (c == '(' || c == '{' || c == '[') st.push_back(i); else if ((c == ')' || c == '}' || c == ']') && !st.empty()) { mt[i] = st.back(); mt[st.back()] = i; st.pop_back(); } }
        for (int i = 0; i < n; i++) {
            if (ch(i) != '{' || mt[i] < 0) continue;
            const int e = mt[i]; int p = i - 1; while (p > 0 && T[p].kind == T_HASH) p--;
            if (p < 1 || ch(p) != ')' || mt[p] < 1 || T[mt[p] - 1].kind != T_ID) { i = e; continue; }
            Fn& f = fn[u.tx(mt[p] - 1)]; const sv me = u.tx(mt[p] - 1); has.push_back(me);
            struct Open { int end; std::set<sv> calls, set; bool writes; std::vector<int> at; }; std::vector<Open> open;      // loops around this place; set: names assigned, at: calls
            auto close = [&](Open& o) {
                Fn::Loop l{std::move(o.calls), {}, o.writes};
                for (int c : o.at) { bool ok = mt[c + 1] > 0; for (int k = c + 2; ok && k < mt[c + 1]; k++) if (T[k].kind == T_ID && o.set.count(u.tx(k))) ok = false; if (ok) l.same.insert(u.tx(c)); }
                f.loops.push_back(std::move(l));
            };
            auto assigns = [&](int k) { if (T[k].kind != T_PUNCT) return false; sv o = u.tx(k); return o == "=" || (o.size() > 1 && o.back() == '=' && o != "==" && o != "!=" && o != "<=" && o != ">=") || o == "++" || o == "--"; };
            for (int k = i + 1; k < e; k++) {
                while (!open.empty() && open.back().end < k) { close(open.back()); open.pop_back(); }
                if (T[k].kind == T_PUNCT && T[k].len == 2 && u.S[T[k].off] == '-' && u.S[T[k].off + 1] == '>') {
                    if (assigns(k + 2)) { f.quiet = false; for (auto& l : open) l.writes = true; }
                }
                if (T[k].kind != T_ID) continue;
                sv x = u.tx(k); const bool loop = x == "for" || x == "while" || x == "do";
                if (loop) {
                    int q = k + 1; f.more = true;
                    while (q < e && ch(q) != '{' && ch(q) != ';') q = ch(q) == '(' && mt[q] > 0 ? mt[q] + 1 : q + 1;
                    int end = ch(q) == '{' && mt[q] > 0 ? mt[q] : q;
                    if (x == "do") while (end + 1 < e && ch(end) != ';') end++;
                    open.push_back({end, {}, {}, false, {}});
                } else if (ch(k + 1) == '(' && !Unit::keyword(x)) { f.calls.insert(x); if (x == me) f.more = true; for (auto& o : open) { o.calls.insert(x); o.at.push_back(k); } }
                else if (!open.empty() && (assigns(k + 1) || is2(u, k - 1))) for (auto& o : open) o.set.insert(x);
            }
            for (auto& o : open) close(o);
            i = e;
        }
    }
    static bool is2(const Unit& u, int k) { return u.T[k].kind == T_PUNCT && (u.tx(k) == "++" || u.tx(k) == "--"); }
    static bool known(sv x) { return Hoist::lib(x) || Unit::libm(x); }
    std::set<sv> want() {
        for (bool m = true; m;) { m = false; for (auto& [k, f] : fn) if (f.quiet) for (sv c : f.calls) { auto g = fn.find(c); if (g == fn.end() ? !known(c) : !g->second.quiet) { f.quiet = false; m = true; break; } } }
        for (auto& [k, f] : fn) f.heavy = f.quiet && f.more;
        for (bool m = true; m;) { m = false; for (auto& [k, f] : fn) if (f.quiet && !f.heavy) for (sv c : f.calls) { auto g = fn.find(c); if (g != fn.end() && g->second.heavy) { f.heavy = m = true; break; } } }
        std::set<sv> w; std::vector<sv> todo;
        for (auto& [k, f] : fn) for (auto& [l, same, writes] : f.loops) {
            bool ok = true, some = false;
            for (sv c : l) { auto g = fn.find(c); if (g != fn.end()) { ok &= g->second.quiet; some |= g->second.heavy && same.count(c); } else { ok &= known(c) || Hoist::output(c); auto h = Hoist::lib(c); some |= h && !(writes && h->reads) && same.count(c); } }
            if (ok && some) { w.insert(k); for (sv c : l) todo.push_back(c); }
        }
        while (!todo.empty()) { sv x = todo.back(); todo.pop_back(); auto g = fn.find(x); if (g != fn.end() && w.insert(x).second) for (sv c : g->second.calls) todo.push_back(c); }
        return w;
    }
};

// All files of one compilation, as rewrite_all.
inline int once_all(const std::vector<sv>& src, std::vector<std::string>& out, std::vector<std::vector<std::string>>* report, bool linked) {
    std::vector<Unit> u; std::vector<Unit*> p; std::unordered_map<std::string, Func*> ext; int n = 0; u.reserve(src.size());
    for (sv s : src) { u.emplace_back(s); u.back().readers = true; }
    Screen sn; std::vector<std::vector<sv>> has(u.size()); for (size_t i = 0; i < u.size(); i++) sn.read(u[i], has[i]);
    const std::set<sv> w = sn.want(); out.assign(src.size(), std::string()); if (report) report->assign(src.size(), {});
    if (w.empty()) return 0;
    for (size_t i = 0; i < u.size(); i++) { u[i].want = &w; for (sv f : has[i]) if (w.count(f)) { u[i].read(); p.push_back(&u[i]); break; } }
    if (linked && u.size() > 1) for (Unit& x : u) for (Func& f : x.store) if (!f.stat) { auto e = ext.emplace(f.name, &f); if (!e.second) e.first->second = nullptr; }
    if (!ext.empty()) for (Unit& x : u) x.ext = &ext;
    for (Unit& x : u) x.local_proof();
    Unit::settle(p);
    for (size_t i = 0; i < u.size(); i++) n += u[i].once(out[i], report ? &(*report)[i] : nullptr);
    return n;
}

}  // namespace gpucc_ic
