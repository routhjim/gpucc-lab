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
#include <mutex>
#include <thread>
#include <memory>
#include <atomic>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#include <sys/mman.h>

namespace gpucc_p32 {

struct Edit { uint32_t at, del; std::string ins; };
struct Result {
    bool taken = false;
    bool unit4 = false;                      // pointers into the middle of blocks: the form with 4-byte units
    std::vector<std::vector<Edit>> edits;    // per file, by position
    std::vector<std::string> report;
    std::vector<std::string> may, never;     // one file of a program (`partial`): structures that could be taken as far as it shows (`+`: this file may allocate it), and those that cannot
    std::shared_ptr<void> rest;              // memory of the run: to be let go when there is time
};

enum K : uint8_t { VOID, INT, FLT, PTR, ARR, FUN, REC };
struct Rec;
// Memory of one run: taken from large pieces, never given back one by one, freed as a whole when the compiler has time for it. The many small
// lists and sets cost more to allocate and free than to fill otherwise.
struct Heap {
    std::mutex m; std::vector<void*> piece; static inline std::atomic<Heap*> now{nullptr}; static inline std::atomic<unsigned> runs{0};
    struct Here { char *at = nullptr, *end = nullptr; unsigned run = 0; };
    static Here& here() { static thread_local Here h; return h; }
    static constexpr size_t BIG = 2u << 20;                 // in large pages where there are any: hundreds of MB in small ones are ten thousands of page faults
    void* more(size_t n) {
        n = (n + BIG - 1) & ~(BIG - 1); void* q = aligned_alloc(BIG, n); if (!q) throw std::bad_alloc();
        madvise(q, n, MADV_HUGEPAGE); std::lock_guard<std::mutex> l(m); piece.push_back(q); return q;
    }
    static void* take(size_t n) {
        Here& h = here(); const unsigned r = runs.load(std::memory_order_relaxed);
        if (h.run != r) { h = Here{}; h.run = r; }
        n = (n + 15) & ~(size_t)15;
        if ((size_t)(h.end - h.at) < n) {
            if (n >= BIG / 2) return now.load()->more(n);
            h.at = (char*)now.load()->more(BIG); h.end = h.at + BIG;
        }
        void* q = h.at; h.at += n; return q;
    }
    ~Heap() { for (void* q : piece) free(q); }
};
template <class E> struct Ar {
    using value_type = E; using is_always_equal = std::true_type;
    Ar() {} template <class O> Ar(const Ar<O>&) {}
    E* allocate(size_t n) { return (E*)Heap::take(n * sizeof(E)); }
    void deallocate(E*, size_t) {}
    template <class O> bool operator==(const Ar<O>&) const { return true; }
    template <class O> bool operator!=(const Ar<O>&) const { return false; }
};
template <class E> using Vec = std::vector<E, Ar<E>>;
template <class E> using Deq = std::deque<E, Ar<E>>;
template <class E> using Set = std::set<E, std::less<E>, Ar<E>>;
template <class K, class V> using Map = std::map<K, V, std::less<K>, Ar<std::pair<const K, V>>>;
template <class K, class V> using Umap = std::unordered_map<K, V, std::hash<K>, std::equal_to<K>, Ar<std::pair<const K, V>>>;

struct Node;
struct Info;
struct Ty {
    K k = INT; uint8_t size = 4; bool chr = false, vol = false, proto = false, var = false;
    const Ty* b = nullptr; int64_t n = 0; Rec* r = nullptr; Vec<const Ty*> par;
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
    Info* up = nullptr; bool cell = false, sized = false, want = false; T ty = nullptr; Vec<std::pair<int, uint32_t>> at;   // cell: joined into another; an example; its `*`s
    std::string name, text;
    Set<std::string> no;                // reasons against it
    const char* last = nullptr;              // the one given last
    bool visible = false;                    // refused because code outside sees it: goes on to what it points to
    bool heap = false, arith = false, embedded = false, taken = false;
    bool byval = false;                      // (union) an object of the type exists, or its size is used
    bool made = false;                       // the program takes its size or has a variable of it
    Info* fam = nullptr;                     // structures whose pointers are cast to each other: a common beginning
    Set<std::string> dull;              // reasons why it does not pay (it may still be laid out anew)
};
struct Rec {
    Info* i = nullptr; bool uni = false, def = false; Vec<Field> f; int tu = 0; Vec<Rec*> members;    // members: of a union, those that are structures
};
// A place for values of type void * or char *: a variable, member, parameter, result. `to`: where its values go. Every value comes from
// somewhere: a pointer to a structure (in), a call that allocates (site), or code that is not here (other). Which of them reach
// a node is found at the end; the rest says what is done with the values at this node.
struct Node {
    Vec<Node*> to; Set<Info*> in; uint32_t id = 0; int site = 0; bool other = false;
    Set<Info*> out;                     // structure pointers (and pointers to pointers) made from it
    bool bytes = false, out_other = false, arith = false;
    bool diff = false;                       // the distance of two such pointers is taken: a number of bytes
    bool unsized = false;                    // filled or copied by a size that names no pointer
    bool var_other = false, var_cell = false;   // not only results of calls became a pointer to a plain type / to pointers
    Vec<T> fout; bool ext = false, stored = false;
};
inline Node* root(Node* n) { return n; }

struct Fail { std::string why; uint32_t at; };

struct Tok { uint32_t o, n; uint8_t k; int32_t id; };    // id: number of an identifier, the same in all files. k: 0 identifier, 1 number, 2 punctuator, 3 string, 4 character, 5 end

// Where a raw value of a function comes from, for telling the program's own allocation functions (`wrap`): 1 null, 2 an allocation, 3 the
// result of a function of the program or of a call through a pointer, 4 a variable; rel: the block that was passed in to be resized.
struct Sym; struct Fn;
struct Src { int k = 0; Fn* f = nullptr; std::string key; Sym* v = nullptr; Vec<Src> arg; };
struct Pass { Fn* f = nullptr; std::string key; size_t i = 0; Sym* to = nullptr; bool ret = false; };     // to: copied into another variable; ret: returned by f
struct Sym { Vec<struct Info*> one_of; bool stepped = false;      // the address of single members of these is in it; there is arithmetic on it
    Vec<Src> srcs; Vec<Pass> passes; bool leak = false; int par = -1;
    enum { VAR, TYPEDEF, ECONST, FN } k = VAR; T t = nullptr; bool aut = false; Node* node = nullptr; std::string key; int iv = 0; struct Fn* fn = nullptr; };   // iv: its number among the integers that are followed

// A set that is nearly always empty or has one or two members: no memory of its own up to four, and an empty one costs nothing to copy.
template <class V> struct Few {
    uint32_t n = 0; V a[4]; Vec<V>* more = nullptr;
    Few() {}
    Few(const Few& o) { take(o); }
    Few(Few&& o) noexcept { n = o.n; for (uint32_t i = 0; i < n && i < 4; i++) a[i] = o.a[i]; more = o.more; o.more = nullptr; o.n = 0; }
    Few& operator=(const Few& o) { if (this != &o) { delete more; more = nullptr; take(o); } return *this; }
    Few& operator=(Few&& o) noexcept { if (this != &o) { delete more; n = o.n; for (uint32_t i = 0; i < n && i < 4; i++) a[i] = o.a[i]; more = o.more; o.more = nullptr; o.n = 0; } return *this; }
    ~Few() { delete more; }
    void take(const Few& o) { n = o.n; for (uint32_t i = 0; i < n && i < 4; i++) a[i] = o.a[i]; if (o.more) more = new Vec<V>(*o.more); }
    void add(V x) {
        for (uint32_t i = 0; i < n && i < 4; i++) if (a[i] == x) return;
        if (n < 4) { a[n++] = x; return; }
        if (!more) more = new Vec<V>;
        if (std::find(more->begin(), more->end(), x) == more->end()) { more->push_back(x); n++; }
    }
    void add(const Few& o) { for (uint32_t i = 0; i < o.n && i < 4; i++) add(o.a[i]); if (o.more) for (V x : *o.more) add(x); }
    template <class F> void each(F f) const { for (uint32_t i = 0; i < n && i < 4; i++) f(a[i]); if (more) for (V x : *more) f(x); }
    void clear() { n = 0; delete more; more = nullptr; }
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
    Info* one = nullptr; Sym* oner = nullptr;   // the address of one plain member of it; a variable that may hold such
    Src src;                                 // raw values
    Info* from = nullptr;                    // the structure whose pointer this raw value just was
    Info* cof = nullptr;                     // ... minus the offset of that member in this structure: a pointer to it
    Info *off = nullptr, *off_m = nullptr;   // offsetof: of this structure; the structure its member is
    Few<Info*> tail;                         // offsetof the last member of these is in it
    bool nonlin = false;                     // more than sums and differences
};

struct Fn {                                  // one function of the program
    Fn* up = nullptr;                        // the same function in the program this one was taken into
    Vec<Src> rets; Vec<Sym*> psym; std::string key;
    int kind = -1; bool def = false, addr = false; std::string name; T t = nullptr; Vec<Node*> par; Node* ret = nullptr; Vec<int> ipar; int iret = 0;
    struct Call { Vec<T> a; Vec<Node*> n; Vec<char> null; Vec<Ex> e; };
    Vec<Call> calls; Vec<T> decls;
};

// Elements that keep their address; those of other programs can be seen through it as well.
template <class E> struct Pool {
    Deq<E> own; Vec<E*> v;
    E& emplace_back() { own.emplace_back(); v.push_back(&own.back()); return own.back(); }
    void push_back(E e) { own.push_back(std::move(e)); v.push_back(&own.back()); }
    E& back() { return *v.back(); }
    size_t size() const { return v.size(); }
    void absorb(const Pool& o) { v.insert(v.end(), o.v.begin(), o.v.end()); }
    struct It { E* const* p; E& operator*() const { return **p; } It& operator++() { ++p; return *this; } bool operator!=(const It& o) const { return p != o.p; } };
    It begin() const { return {v.data()}; }
    It end() const { return {v.data() + v.size()}; }
};
struct Toks { const Tok* d = nullptr; size_t n = 0; const Tok& operator[](size_t i) const { return d[i]; } size_t size() const { return n; } bool empty() const { return n == 0; } };

class Program {
public:
    // Text of all files; names for the messages. The files are read by several programs side by side, which are then joined in a fixed order: what
    // comes out does not depend on the number of processors or on which one is done first. A large file is read by several, each of
    // which reads all declarations but only its share of the function bodies.
    static Result run(const std::vector<std::string_view>& text, const std::vector<std::string>& names, int split = 0, bool partial = false) {     // split: every file by so many, for tests
        Result R; R.edits.resize(text.size());
        struct Rest { std::unique_ptr<Heap> heap; std::vector<std::unique_ptr<Program>> P; ~Rest() { P.clear(); } };      // (the programs go first)
        auto rest = std::make_shared<Rest>(); rest->heap = std::make_unique<Heap>(); Heap::now = rest->heap.get(); Heap::runs++; R.rest = rest;
        size_t total = 0; for (auto& t : text) total += t.size();
        for (size_t i = 0; i < text.size(); i++) if (has(text[i], "vector_size")) { R.report.push_back("nothing taken: " + names[i] + " uses vector_size"); return R; }
        struct Unit { size_t a, b; int part, parts; std::unique_ptr<Program> P; std::string why; size_t at = 0; bool bad = false; };
        struct Keep { std::vector<std::unique_ptr<Program>>& to; std::vector<Unit> U; std::vector<std::unique_ptr<Program>> lexed; ~Keep() { for (auto& u : U) if (u.P) to.push_back(std::move(u.P)); for (auto& l : lexed) if (l) to.push_back(std::move(l)); } } keep{rest->P, {}, {}};
        std::vector<Unit>& U = keep.U; const size_t share = std::max<size_t>(total / 6, 150000);
        for (size_t i = 0, sum = 0; i < text.size(); i++) {
            const size_t z = text[i].size();
            if (split > 0) { for (int q = 0; q < split; q++) U.push_back({i, i + 1, q, split, nullptr, "", 0, false}); continue; }
            if (z > share + share / 2 && z > 400000) { const int k = (int)std::min<size_t>(12, (z + share / 2) / share); for (int q = 0; q < k; q++) U.push_back({i, i + 1, q, k, nullptr, "", 0, false}); sum = share; continue; }
            if (U.empty() || U.back().parts > 1 || sum + z > share) { U.push_back({i, i + 1, 0, 1, nullptr, "", 0, false}); sum = z; } else { U.back().b = i + 1; sum += z; }
        }
        auto& lexed = keep.lexed; lexed.resize(text.size());
        const size_t cpus = std::max(1u, std::thread::hardware_concurrency() / 2);
        auto side_by_side = [&](size_t n, auto f) {
            std::atomic<size_t> next{0}; auto work = [&] { for (size_t k; (k = next++) < n;) f(k); };
            std::vector<std::thread> T; for (size_t k = 1; k < std::min(n, cpus); k++) T.emplace_back(work);
            work(); for (auto& t : T) t.join();
        };
        for (auto& u : U) if (u.parts > 1 && !lexed[u.a]) { lexed[u.a] = std::make_unique<Program>(); lexed[u.a]->lex_large(text[u.a], side_by_side); }
        side_by_side(U.size(), [&](size_t k) {
            Unit& u = U[k]; u.P = std::make_unique<Program>(); Program& P = *u.P; P.part = u.part; P.parts = u.parts;
            for (size_t i = u.a; i < u.b && !u.bad; i++) {
                P.tu = (int)i; P.s = text[i];
                try { P.file(lexed[i].get()); } catch (const Fail& e) { u.bad = true; u.why = e.why; u.at = e.at; u.a = i; }
            }
        });
        const Unit* bad = nullptr; for (auto& u : U) if (u.bad && (!bad || u.a < bad->a || (u.a == bad->a && u.at < bad->at))) bad = &u;
        if (bad) {
            uint32_t line = 1; for (size_t q = 0; q < bad->at && q < text[bad->a].size(); q++) line += text[bad->a][q] == '\n';
            R.report.push_back("nothing taken: " + names[bad->a] + ", line " + std::to_string(line) + " of the preprocessed text: " + bad->why);
            return R;
        }
        if (U.empty()) return R;
        Program& P = *U[0].P; P.all = &text;
        // in pairs, then pairs of pairs: always the same ones
        for (size_t d = 1; d < U.size(); d *= 2) side_by_side((U.size() + d - 1) / (2 * d), [&](size_t k) { if (2 * k * d + d < U.size()) U[2 * k * d].P->absorb(std::move(U[2 * k * d + d].P)); });
        if (!P.stop.empty()) { R.report.push_back("nothing taken: " + P.stop); return R; }
        P.known_calls();
        P.partial = partial;
        P.solve();
        if (partial) P.hints(R); else P.choose(R);
        return R;
    }

private:
    // Only some files of the program: a function, a variable or a caller that is not here is unknown, not foreign. What is refused even so would be refused
    // with all files too; what is not may still be.
    bool partial = false;
    int part = 0, parts = 1; size_t bodies = 0;      // which function bodies to read
    static bool has(std::string_view t, const char* w) { return memmem(t.data(), t.size(), w, strlen(w)) != nullptr; }
    Vec<std::unique_ptr<Program>> taken_in;      // owners of what was absorbed
    static Fn* rf(Fn* f) { while (f && f->up) f = f->up; return f; }
    // Everything the other program knows becomes part of this one: what has the same name in both is one thing.
    void absorb(std::unique_ptr<Program> own) {
        Program& b = *own; const int shift = (int)iflow.size() - 1; const int sites = nsites;
        auto I = [&](int& v) { if (v) v += shift; };
        auto few = [&](Few<int>& x) { Few<int> y; x.each([&](int v) { y.add(v ? v + shift : 0); }); x = std::move(y); };
        auto same_int = [&](int x, int y) { flow_int(x, y); flow_int(y, x); };
        for (size_t k = 1; k < b.iflow.size(); k++) {
            for (int& v : b.iflow[k]) I(v);
            iflow.push_back(std::move(b.iflow[k])); holds.push_back(std::move(b.holds[k])); holds_ad.push_back(std::move(b.holds_ad[k])); holds_an.push_back(std::move(b.holds_an[k]));
        }
        for (auto& [k, v] : b.giv) { I(v); int& x = giv[k]; if (x) same_int(x, v); else x = v; }
        if (b.any_int) { I(b.any_int); if (any_int) same_int(any_int, b.any_int); else any_int = b.any_int; }
        for (auto S : {&Program::to_ptr, &Program::shown, &Program::offs}) for (int v : b.*S) (this->*S).insert(v + shift);
        scal_arith.insert(b.scal_arith.begin(), b.scal_arith.end());
        for (Node& n : b.nodes) if (n.site) n.site += sites;
        nsites += b.nsites;
        nodes.absorb(b.nodes); syms.absorb(b.syms); infos.absorb(b.infos);
        // structures by name
        for (auto& [k, i] : b.by_name) {
            Info*& j = by_name[k]; if (!j) { j = i; continue; }
            i->up = j; j->no.insert(i->no.begin(), i->no.end()); j->visible |= i->visible; j->heap |= i->heap; j->arith |= i->arith; j->embedded |= i->embedded; j->byval |= i->byval; j->made |= i->made;
            if (j->text.empty()) j->text = i->text; else if (!i->text.empty() && i->text != j->text) refuse(j, "different definitions in different files");
        }
        for (Rec& x : b.recs) { x.i = ri(x.i); for (Field& f : x.f) I(f.iv); }
        recs.absorb(b.recs);
        defs.insert(defs.end(), b.defs.begin(), b.defs.end());
        for (auto& [k, c] : b.cell_at) { Info*& x = cell_at[k]; if (x) join_cells(x, c); else x = c; }
        // raw pointers that are known by a name, or are one for the whole program
        auto one = [&](Node* x, Node* y) { both(x, y); x->stored |= y->stored; y->stored |= x->stored; };
        for (auto& [k, n] : b.gnodes) { Node*& x = gnodes[k]; if (x) one(x, n); else x = n; }
        b.mem->stored = true; mem->stored = true; one(mem, b.mem); one(va_void, b.va_void); one(va_char, b.va_char);
        gdef.insert(b.gdef.begin(), b.gdef.end()); for (auto& [k, v] : b.gdecl) { auto& x = gdecl[k]; x.insert(x.end(), v.begin(), v.end()); }
        // functions
        for (auto& [k, G] : b.fns) { for (int& v : G.ipar) I(v); I(G.iret); for (auto& c : G.calls) for (Ex& e : c.e) few(e.iv); }
        for (auto it = b.fns.begin(); it != b.fns.end();) {
            if (!it->second.def && !it->second.addr && it->second.calls.empty() && it->second.decls.empty() && !it->second.ret) { ++it; continue; }      // only named in another share of the file
            auto at = fns.find(it->first); if (at == fns.end()) { fns.insert(b.fns.extract(it++)); continue; }
            Fn &F = at->second, &G = it->second; G.up = &F; ++it;
            if (F.def && G.def && !same(F.t, G.t)) { refuse_sig(F.t, "a function defined twice", false); refuse_sig(G.t, "a function defined twice", false); }
            if (!F.def && G.def) { F.def = true; F.t = G.t; }
            F.addr |= G.addr; F.kind = std::max(F.kind, G.kind); if (!G.psym.empty()) F.psym = std::move(G.psym);
            if (F.par.size() < G.par.size()) F.par.resize(G.par.size(), nullptr);
            for (size_t i = 0; i < G.par.size(); i++) if (G.par[i]) { if (F.par[i]) both(F.par[i], G.par[i]); else F.par[i] = G.par[i]; }
            if (F.ipar.size() < G.ipar.size()) F.ipar.resize(G.ipar.size(), 0);
            for (size_t i = 0; i < G.ipar.size(); i++) if (G.ipar[i]) { if (F.ipar[i]) same_int(F.ipar[i], G.ipar[i]); else F.ipar[i] = G.ipar[i]; }
            if (G.ret) { if (F.ret) both(F.ret, G.ret); else F.ret = G.ret; }
            if (G.iret) { if (F.iret) same_int(F.iret, G.iret); else F.iret = G.iret; }
            F.decls.insert(F.decls.end(), G.decls.begin(), G.decls.end()); F.rets.insert(F.rets.end(), G.rets.begin(), G.rets.end());
            for (auto& c : G.calls) F.calls.push_back(std::move(c));
        }
        // calls through pointers
        for (auto& [k, x] : b.inds) { for (int& v : x.ipar) I(v); I(x.iret); }
        for (auto it = b.inds.begin(); it != b.inds.end();) {
            auto at = inds.find(it->first); if (at == inds.end()) { inds.insert(b.inds.extract(it++)); continue; }
            Ind &A = at->second, &B = it->second; ++it;
            for (size_t i = 0; i < B.par.size(); i++) if (i < A.par.size()) { both(A.par[i], B.par[i]); same_int(A.ipar[i], B.ipar[i]); } else { A.par.push_back(B.par[i]); A.ipar.push_back(B.ipar[i]); }
            both(A.ret, B.ret); same_int(A.iret, B.iret);
        }
        loose |= b.loose; f_in.insert(b.f_in.begin(), b.f_in.end()); f_out.insert(b.f_out.begin(), b.f_out.end()); f_same.insert(f_same.end(), b.f_same.begin(), b.f_same.end());
        for (Later& c : b.later) { if (c.ind) c.ind = &inds[c.key]; later.push_back(std::move(c)); }
        for (auto L : {&Program::tots, &Program::firsts}) for (Tot& t : b.*L) { I(t.own); I(t.v.own); few(t.v.iv); (this->*L).push_back(std::move(t)); }
        for (Step& t : b.steps) { few(t.iv); steps.push_back(std::move(t)); }
        casts.insert(casts.end(), b.casts.begin(), b.casts.end()); links.insert(links.end(), b.links.begin(), b.links.end()); one_to.insert(one_to.end(), b.one_to.begin(), b.one_to.end());
        opaque.insert(b.opaque.begin(), b.opaque.end());      // (by ri() when it is used)
        last_of.insert(b.last_of.begin(), b.last_of.end()); behind.insert(behind.end(), b.behind.begin(), b.behind.end()); ptr_sizes.insert(ptr_sizes.end(), b.ptr_sizes.begin(), b.ptr_sizes.end());
        if (stop.empty()) stop = b.stop;
        taken_in.push_back(std::move(own));
    }

    std::string encl; int enclk = 0;         // the structure whose members are being read
    int tu = 0; std::string_view s; Toks tk; uint32_t p = 0;
    Deq<Ty> tys; Pool<Rec> recs; Pool<Info> infos; Pool<Node> nodes; Pool<Sym> syms;
    Map<std::string, Info*> by_name; Map<std::string, Fn> fns;
    Map<std::string, Node*> gnodes; Set<std::string> gdef; Map<std::string, Vec<T>> gdecl;
    Vec<Rec*> defs; std::string stop;
    // Scopes: what each name means now, and what it meant before each inner scope changed it.
    Deq<std::string> own_names; Vec<Sym*> now; Vec<Sym*> glob;
    Vec<std::pair<int32_t, Sym*>> undo; Vec<size_t> marks;
    Vec<Umap<std::string, Rec*>> tags;
    Fn* cur = nullptr; std::string curkey;
    T t_void, t_int, t_flt, t_char, t_voidp, t_charp;
    Node *mem = nullptr;                     // raw values behind pointers to raw values
    Node *va_void = nullptr, *va_char = nullptr;   // raw values in variable argument lists of the program's functions, by their type
    // Calls through pointers reach the functions of that type whose address is taken.
    struct Ind { Vec<Node*> par; Vec<int> ipar; Node* ret = nullptr; int iret = 0; Vec<Fn*> fns; };
    Map<std::string, Ind> inds; bool loose = false;      // loose: some type says nothing about its parameters; then all are one
    // A function that is called through a pointer of another type than its own: the two types count as one.
    Set<T> f_in, f_out;                 // function types that became a void *, or came out of one
    Vec<std::pair<std::string, std::string>> f_same;
    void fcast(T a, T b) { ind(a, a->par.size()); ind(b, b->par.size()); if (ikey(a) != ikey(b)) f_same.push_back({ikey(a), ikey(b)}); }
    void same_calls() {
        if (!f_in.empty() && !f_out.empty()) { T a = *f_in.begin(); for (T t : f_in) fcast(a, t); for (T t : f_out) fcast(a, t); }
        for (auto& [k, l] : f_same) {
            Ind &A = inds[k], &B = inds[l];
            while (A.par.size() < B.par.size()) { A.par.push_back(nn()); A.ipar.push_back(newint()); }
            while (B.par.size() < A.par.size()) { B.par.push_back(nn()); B.ipar.push_back(newint()); }
            for (size_t i = 0; i < A.par.size(); i++) { both(A.par[i], B.par[i]); flow_int(A.ipar[i], B.ipar[i]); flow_int(B.ipar[i], A.ipar[i]); }
            both(A.ret, B.ret); flow_int(A.iret, B.iret); flow_int(B.iret, A.iret);
        }
        for (bool ch = true; ch;) {
            ch = false;
            for (auto& [k, l] : f_same) { auto &a = inds[k].fns, &b = inds[l].fns; for (auto [x, y] : {std::make_pair(&a, &b), std::make_pair(&b, &a)}) for (size_t i = 0; i < x->size(); i++) if (std::find(y->begin(), y->end(), (*x)[i]) == y->end()) { y->push_back((*x)[i]); ch = true; } }
        }
    }
    static std::string ikey(T ft) { while (ft && ft->k == PTR) ft = ft->b; return ft && ft->k == FUN && ft->proto ? str(ft) : "*"; }
    Ind& ind(T ft, size_t n) {
        while (ft && ft->k == PTR) ft = ft->b;
        const std::string key = ikey(ft); if (key == "*") loose = true;
        Ind& I = inds[key]; if (!I.ret) { I.ret = nn(); I.iret = newint(); }
        while (I.par.size() < n) { I.par.push_back(nn()); I.ipar.push_back(newint()); }
        return I;
    }
    Vec<Vec<int>> iflow{1};   // integers: where each value goes
    Vec<Set<Info*>> holds{1};   // and the sizes put into it directly
    Vec<Vec<Info*>> holds_ad{1}; Vec<Vec<Node*>> holds_an{1};   // addresses put into it
    Vec<std::pair<int, Info*>> un_ad; Vec<std::pair<int, Node*>> un_an;
    Set<int> un_int;                    // integers that share a union with a pointer
    Set<int> to_ptr;                    // integers that become a pointer
    Set<int> shown;                     // integers whose value matters beyond the size of memory
    Map<std::string, int> giv;
    Set<int> scal_arith;                // sizes of scalars whose pointers are stepped

    // ---- small things ----
    [[noreturn]] void fail(const std::string& w) { throw Fail{w, tk.empty() ? 0u : tk[std::min<size_t>(p, tk.size() - 1)].o}; }
    std::string_view txt(uint32_t i) const { return s.substr(tk[i].o, tk[i].n); }
    std::string_view cs() const { return txt(p); }
    // (the word is a literal: length and letters are compared in place, this is most of what the parser does)
    template <size_t N> bool spells(const Tok& t, const char (&w)[N]) const { return t.n == N - 1 && s[t.o] == w[0] && memcmp(s.data() + t.o, w, N - 1) == 0; }
    template <size_t N> bool is(const char (&w)[N]) const { const Tok& t = tk[p]; return spells(t, w) && t.k != 5 && t.k != 3 && t.k != 4; }
    template <size_t N> bool isat(uint32_t q, const char (&w)[N]) const { return q < tk.size() && spells(tk[q], w) && tk[q].k != 5; }
    template <size_t N> bool eat(const char (&w)[N]) { if (is(w)) { p++; return true; } return false; }
    template <size_t N> void need(const char (&w)[N]) { if (!eat(w)) fail(std::string("`") + w + "` expected before `" + std::string(cs().substr(0, 24)) + "`"); }
    T mk(Ty t) { tys.push_back(std::move(t)); return &tys.back(); }
    T ptr(T b) { Ty t; t.k = PTR; t.size = 8; t.b = b; return mk(t); }
    Node* nn() { nodes.emplace_back(); return &nodes.back(); }
    static bool raw(T t) { return t && t->k == PTR && (t->b->k == VOID || t->b->chr); }
    static T strip(T t) { while (t && t->k == ARR) t = t->b; return t; }
    static Info* inf(T t) { return t && t->k == REC ? t->r->i : nullptr; }
    static Info* pto(T t) { return t && t->k == PTR ? inf(strip(t->b)) : nullptr; }
    static Info* ri(Info* i) { while (i && i->up) i = i->up; return i; }
    // The class of the place that holds a pointer of type t.
    Map<std::pair<int, uint32_t>, Info*> cell_at;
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
    // Places whose content is also written or read as something else (bytes, another type, another structure): a pointer in them may come from
    // anywhere, and so may the array of pointers it leads to. That array keeps 8 bytes too, not only the place itself.
    Set<Info*> opaque;
    void unknown(Info* i, const char* why) { refuse(i, why); opaque.insert(ri(i)); }
    void pin_opaque() {
        Map<Info*, Vec<Rec*>> of; for (Rec* r : defs) of[ri(r->i)].push_back(r);
        Set<Rec*> seen; Vec<Rec*> w; const char* why = "pointers to it come out of memory that is used as something else";
        for (Info* i : opaque) { i = ri(i); if (i->cell) pin(i->ty, why); else for (Rec* r : of[i]) w.push_back(r); }
        while (!w.empty()) {
            Rec* r = w.back(); w.pop_back(); if (!seen.insert(r).second) continue;
            for (Field& q : r->f) { T t = strip(q.t); while (t && t->k == ARR) t = strip(t->b); if (!t) continue; if (t->k == REC) { for (Rec* e : of[inf(t)]) w.push_back(e); } else pin(t, why); }
        }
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
    // names: a structure this file knows only by its name is one that the code out there does not look into either.
    void refuse_sig(T t, const std::string& why, bool vis, int d = 0, bool names = false) {
        if (!t || d > 6) return;
        if (t->k == REC && names && !t->r->def) return;
        if (t->k == REC) refuse(inf(t), why, vis);
        else if (t->k == PTR || t->k == ARR) { if (d == 0 || t->k == PTR) pin(t, "seen by code that is not here"); refuse_sig(t->b, why, vis, d + 1, names); }
        else if (t->k == FUN) { refuse_sig(t->b, why, vis, d + 1, names); for (T q : t->par) refuse_sig(q, why, vis, d + 1, names); }
    }
    void flow(Node* a, Node* b) { if (a && b && a != b && (a->to.empty() || a->to.back() != b)) a->to.push_back(b); }
    void both(Node* a, Node* b) { flow(a, b); flow(b, a); }
    int nsites = 0;
    Node* new_site() { Node* n = nn(); n->site = ++nsites; return n; }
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
        i = std::min(i + 1, n); tv.push_back({(uint32_t)b, (uint32_t)(i - b), (uint8_t)(c == '"' ? 3 : 4), -1});
    }
    Vec<Tok> tv;                     // while lexing
    void lex() {
        if (has(s, "gpucc_ptr32")) stop = "the program marks pointers itself";
        tv.clear(); tv.reserve(s.size() / 4); lex_part(0, s.size()); tv.push_back({(uint32_t)s.size(), 0, 5, -1}); tk = {tv.data(), tv.size()}; p = 0;
    }
    // A large file in pieces that end with a line: nothing goes on from one line to the next in preprocessed text.
    template <class F> void lex_large(std::string_view text, F side_by_side) {
        s = text; if (has(s, "gpucc_ptr32")) stop = "the program marks pointers itself";
        const size_t k = std::min<size_t>(8, s.size() / 100000 + 1); Vec<size_t> at{0};
        for (size_t i = 1; i < k; i++) { size_t q = s.find('\n', std::max(at.back(), s.size() / k * i)); at.push_back(q == s.npos ? s.size() : q + 1); }
        at.push_back(s.size());
        Vec<std::unique_ptr<Program>> L(k);
        side_by_side(k, [&](size_t i) { L[i] = std::make_unique<Program>(); L[i]->s = s; L[i]->tv.reserve((at[i + 1] - at[i]) / 4 + 16); L[i]->lex_part(at[i], at[i + 1]); });
        Vec<Vec<int32_t>> to(k); Vec<size_t> off{0};
        for (size_t i = 0; i < k; i++) { for (size_t v = 0; v < L[i]->id_name.size(); v++) to[i].push_back(id_of(L[i]->id_name[v], L[i]->id_hash[v])); off.push_back(off.back() + L[i]->tv.size()); }
        const size_t nt = off.back() + 1; Tok* const T = (Tok*)Heap::take(nt * sizeof(Tok));       // (not filled first)
        Vec<Vec<uint32_t>> brace(k);
        side_by_side(k, [&](size_t i) {
            Tok* d = T + off[i];
            for (const Tok& t : L[i]->tv) { *d = t; if (t.id >= 0) d->id = to[i][(size_t)t.id]; else if (t.k == 2 && t.n == 1 && (s[t.o] == '{' || s[t.o] == '}')) brace[i].push_back((uint32_t)(d - T)); d++; }
        });
        T[nt - 1] = {(uint32_t)s.size(), 0, 5, -1};
        // (the braces at the outermost level know their partners: whole function bodies are skipped at once)
        int d = 0; uint32_t open = 0;
        for (auto& b : brace) for (uint32_t i : b) { if (s[T[i].o] == '{') { if (!d++) open = i; } else if (d > 0 && !--d) T[open].id = (int32_t)i; }
        tk = {T, nt}; p = 0;
    }
    void lex_part(size_t i, size_t n) {
        static const std::vector<uint8_t> cc = [] {      // 1 = letter, _ or $; 2 = digit; 4 = white space
            std::vector<uint8_t> t(256, 0);
            for (int c = 0; c < 256; c++) t[(size_t)c] = isalpha(c) || c == '_' || c == '$' ? 1 : isdigit(c) ? 2 : c <= ' ' ? 4 : 0;
            return t;
        }();
        const unsigned char* q = (const unsigned char*)s.data();
        auto ch = [&](size_t k) -> unsigned char { return k < n ? q[k] : 0; };
        while (i < n) {
            const unsigned char c = q[i]; const uint8_t k = cc[c]; const size_t b = i;
            if (k == 4) { i++; continue; }
            if (k == 1) {
                uint32_t h = 2166136261u;
                while (i < n && (cc[q[i]] & 3)) { h = (h ^ q[i]) * 16777619u; i++; }
                if (i < n && (q[i] == '"' || q[i] == '\'') && (i - b == 1 || (i - b == 2 && c == 'u'))) { quoted(b, i); continue; }
                tv.push_back({(uint32_t)b, (uint32_t)(i - b), 0, id_of(s.substr(b, i - b), h)}); continue;
            }
            if (k == 2 || (c == '.' && (cc[ch(i + 1)] & 2))) {
                i++; while (i < n && ((cc[q[i]] & 3) || q[i] == '.' || ((q[i] == '+' || q[i] == '-') && strchr("eEpP", q[i - 1])))) i++;
                tv.push_back({(uint32_t)b, (uint32_t)(i - b), 1, -1}); continue;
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
            i += l; tv.push_back({(uint32_t)b, (uint32_t)l, 2, -1});
        }
    }

    // ---- scopes ----
    Vec<int32_t> slot; Vec<std::string_view> id_name; Vec<uint32_t> id_hash;     // names to numbers: open addressing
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
    Vec<int32_t> file_names;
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

    Vec<uint8_t> word;               // by identifier: 1 = no word of a type, 2 = one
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
    struct Spec { T t = nullptr; bool atom = false, td = false, st = false, ex = false, vol = false, inl = false, only_name = false; uint32_t b = 0, e = 0; Rec* fresh = nullptr; };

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
            else if (w == "volatile" || w == "__volatile__" || w == "_Atomic") { S.vol = true; if (w == "_Atomic") { S.atom = true; if (isat(p + 1, "(")) fail("_Atomic(type)"); } }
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
            if (tag.empty()) { r->i = info(encl.empty() ? "(unnamed " + std::to_string(tu) + "." + std::to_string(tk[p].o) + ")" : "(" + encl + "." + std::to_string(enclk++) + ")"); S.fresh = r; }
            else {
                bool local = tags.size() > 1;
                r->i = info(local ? tag + " (in " + curkey + "." + std::to_string(tk[p].o) + ")" : tag); tags.back()[tag] = r;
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
                if (S.atom) refuse(r->i, "an atomic member");
                if (!D.star && S.only_name && nd == 0 && is(";") && S.t->k == PTR && D.t->k == PTR) { f.sb = S.b; f.se = S.e; Ty q = *D.t; f.def = {q.tu, q.star}; q.star = 0; q.cp = nullptr; q.own = true; f.t = mk(q); }
                if (S.fresh && strip(D.t)->k == REC) inner(S.fresh);
                if (Info* e = inf(strip(D.t))) { e->embedded = true; if (r->uni) r->members.push_back(strip(D.t)->r); else if (strip(D.t)->r->uni) e->byval = true; }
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

    struct Decl { std::string name; T t = nullptr; uint32_t star = 0; bool vol = false; Vec<std::string> pn; bool kr = false; };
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
            Vec<std::string> pn; bool kr = false;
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
    void flow_int(int a, int b) { if (a && b && a != b) iflow[(size_t)a].push_back(b); }
    int newint() { iflow.emplace_back(); holds.emplace_back(); holds_ad.emplace_back(); holds_an.emplace_back(); return (int)iflow.size() - 1; }
    int any_int = 0;
    int anyint() { if (!any_int) any_int = newint(); return any_int; }      // through a pointer: one integer for all of memory
    int memint(const std::string& k) { int& x = giv[k]; if (!x) x = newint(); return x; }
    void into(int v, const Ex& e) {
        e.sz.each([&](Info* i) { holds[(size_t)v].insert(i); });
        e.ad.each([&](Info* i) { holds_ad[(size_t)v].push_back(i); });
        e.an.each([&](Node* n) { holds_an[(size_t)v].push_back(n); });
        e.iv.each([&](int q) { if (q != v && (iflow[(size_t)q].empty() || iflow[(size_t)q].back() != v)) iflow[(size_t)q].push_back(v); });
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
            if (raw(b) && n) both(n, mem);
            e.fr = nullptr; e.fn = nullptr;
        } else if (e.t->k == FUN) {
            if (e.sym && e.sym->k == Sym::FN) taken_addr(e.sym);
            e.t = ptr(e.t); e.lv = false; e.sym = nullptr;
        }
        return e;
    }
    // By key: the name, in front of it the file's number if it is static (or \1 if the compiler has it built in).
    Fn& fn(const std::string& key) {
        Fn& F = fns[key]; if (F.key.empty()) { F.key = key; const size_t c = key.find(':'); F.name = key[0] == '\1' ? key.substr(1) : c == key.npos ? key : key.substr(c + 1); } return F;
    }
    void taken_addr(Sym* y) { fn(y->key).addr = true; }
    Node* node(Ex& e) { if (!e.node) { e.node = nn(); e.node->other = true; } return root(e.node); }

    Ex conv(Ex e, T to, bool cast = false) {   // e becomes a value of type `to`
        if (e.t && e.t->k == REC && to->k == REC) { if (e.t->r->uni) e.t->r->i->byval = true; if (!same(e.t, to)) { refuse(inf(e.t), "copied as another type"); refuse(inf(to), "copied as another type"); } Ex r; r.t = to; return r; }
        e = val(e); Ex r; r.one = e.one; r.oner = e.oner; r.t = to; r.null = e.null; r.addr_auto = e.addr_auto; r.fresh = e.fresh; r.sz = e.sz; r.iv = e.iv; r.lit = e.lit; r.sym = nullptr; r.nonlin = e.nonlin; r.tail = e.tail; r.off = e.off; r.off_m = e.off_m;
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
            if (e.null) { if (rt) { r.node = nn(); r.src.k = 1; } return r; }
            if (rt) { r.node = nn(); r.node->other = true; return r; }
            if (T b = strip(to->b); b->k == FUN && !e.lit) loose = true;
            pin(to, "a pointer made from an integer"); if (Info* i = deep(to)) refuse(i, "a pointer made from an integer");
            return r;
        }
        const bool rf = raw(e.t);
        if (e.null) { if (rt) { r.node = nn(); r.src.k = 1; } return r; }
        T A = strip(e.t->b), B = strip(to->b);
        if (rf && rt) { r.node = node(e); r.src = e.src; r.from = e.from; r.cof = e.cof; return r; }
        if (rf) {
            if (B->k == REC && e.cof && e.cof == inf(B)) { if (e.from) links.push_back({e.from, inf(B)}); return r; }     // container_of
            Node* n = node(e); wleak(e);
            if (B->k == REC) { n->out.insert(inf(B)); if (e.fresh) inf(B)->heap = true; }
            else if (B->k == PTR) { Info* c = cell(B); n->out.insert(c); if (e.fresh) { c->heap = true; for_size(e, c); } else n->var_cell = true; }
            else { n->out_other = true; if (!e.fresh) n->var_other = true; if (B->k == FUN) { f_out.insert(B); n->fout.push_back(B); } }
            return r;
        }
        if (rt) {
            r.node = nn();
            if (A->k == REC) { r.node->in.insert(inf(A)); r.from = inf(A); }
            else if (A->k == PTR) r.node->in.insert(cell(A));
            else r.node->other = true;
            if (A->k == FUN) f_in.insert(A);
            return r;
        }
        if (same(e.t, to)) { same_value(e.t, to); return r; }
        if (A->k == REC && B->k == REC) { casts.push_back({A->r, B->r}); return r; }
        pin(e.t, "cast to another pointer type"); pin(to, "cast from another pointer type");
        if (A->k == FUN && B->k == FUN) { fcast(A, B); refuse_sig(A, "a function pointer cast to another type", false); refuse_sig(B, "a function pointer cast to another type", false); return r; }
        if (Info* i = deep(e.t)) refuse(i, "cast to another pointer type");
        if (Info* i = deep(to)) refuse(i, "cast from another pointer type");
        return r;
    }
    void for_size(const Ex&, Info*) {}
    Vec<std::pair<Rec*, Rec*>> casts;        // pointers to one became pointers to the other
    Vec<std::pair<Info*, Info*>> links;      // a member and what holds it (container_of)

    // Memory statistics: sizes added to or taken from a number that outlives the call (a member, a static variable). What the total is used
    // for (printed, compared, deciding when to collect garbage) does not count as showing a size; any other way out still does.
    static bool kept(const Ex& l) { return l.fr || !(l.sym && l.sym->aut); }
    // A total that is used as an offset (added to a pointer, a subscript), taken modulo something or whose address is taken is none: a file or
    // a message may depend on it. A first value (`total = sizeof(T)`) belongs to the total if there is one. Decided when all uses are known.
    struct Tot { int own; Info* fr; Ex v; };
    Vec<Tot> tots, firsts;
    Set<int> offs;                      // integers used in one of these ways
    void offset(const Ex& e) { e.iv.each([&](int q) { offs.insert(q); }); }
    bool sized(const Ex& l, const Ex& v) { bool any = !v.sz.empty(); v.iv.each([&](int q) { if (q != l.own) any = true; }); return any; }
    void totals() {
        Vec<char> bad(iflow.size(), 0); Vec<Vec<int>> from(iflow.size());
        for (size_t v = 0; v < iflow.size(); v++) for (int w : iflow[v]) from[(size_t)w].push_back((int)v);
        Vec<int> todo; for (int v : offs) { bad[(size_t)v] = 1; todo.push_back(v); }
        while (!todo.empty()) { int v = todo.back(); todo.pop_back(); for (int w : from[(size_t)v]) if (!bad[(size_t)w]) { bad[(size_t)w] = 1; todo.push_back(w); } }
        Set<int> is; for (Tot& t : tots) if (!bad[(size_t)t.own]) is.insert(t.own);
        for (bool ch = true; ch && !is.empty();) {               // a member that is computed from a total by adding is one too
            ch = false; Vec<char> der(iflow.size(), 0); todo.assign(is.begin(), is.end()); for (int v : todo) der[(size_t)v] = 1;
            while (!todo.empty()) { int v = todo.back(); todo.pop_back(); for (int w : iflow[(size_t)v]) if (!der[(size_t)w]) { der[(size_t)w] = 1; todo.push_back(w); } }
            for (Tot& t : firsts) if (!bad[(size_t)t.own] && !is.count(t.own)) { bool d = false; t.v.iv.each([&](int q) { d |= der[(size_t)q]; }); if (d) { is.insert(t.own); ch = true; } }
        }
        for (auto* L : {&tots, &firsts}) for (Tot& t : *L) if (!is.count(t.own) && !(partial && L == &firsts)) into(t.own, t.v);      // (the adding may be in another file)
        for (auto* L : {&tots, &firsts}) for (Tot& t : *L) if (is.count(t.own) && t.fr) kept_in.push_back(t);
    }
    Vec<Tot> kept_in;                // totals that are members
    static bool total(const Ex& l, const Ex& v) { bool self = false; v.iv.each([&](int q) { if (q == l.own) self = true; }); return self && !v.nonlin && kept(l); }
    void keep_int(const Ex& l, const Ex& v) {
        if (kept(l) && !v.nonlin && sized(l, v)) (total(l, v) ? tots : firsts).push_back({l.own, l.fr, v}); else into(l.own, v);
    }
    void store(Ex& l, Ex e) {                // l = e
        T to = l.t;
        if (to->k == ARR) return;
        Ex v = conv(e, to);
        if (to->k == INT) { if (l.own) keep_int(l, v); else if (l.t->size >= 1) into(anyint(), v); }   // through a pointer: one integer for all of memory
        if (raw(to)) { Node* n = l.node ? l.node : (l.node = mem); flow(v.node, n); wstore(l, v); }
        if (to->k == PTR && l.sym && l.sym->aut && !l.fr) { if (v.one) l.sym->one_of.push_back(v.one); if (v.oner && v.oner != l.sym) one_to.push_back({v.oner, l.sym}); }
        if (v.addr_auto && has_ptr(to) && !(l.sym && l.sym->aut && !l.fr)) keep(l.t, "address of a local");
    }
    Vec<std::pair<Sym*, Sym*>> one_to;       // from local variable to local variable
    void deref_raw(Ex& e) { if (raw(e.t)) { node(e)->bytes = true; wleak(e); } }

    Ex index(Ex a, Ex i) {
        { Ex q = val(i); if (q.t->k != PTR) offset(q); if (q.t->k != PTR && (!q.sz.empty() || !q.iv.empty())) show(q, "its size is a subscript"); }
        if (a.t->k == ARR) {                 // a member array indexed: still the member
            Ex r = a; r.t = a.t->b; r.lv = true; if (r.t->k == INT && !r.t->chr) r.own = anyint(); if (!raw(r.t) && r.t->k != ARR) r.node = nullptr; else if (raw(r.t) && !r.node) r.node = mem; r.addr_auto = false; return r;
        }
        a = val(a); i = val(i); if (a.t->k != PTR && i.t->k == PTR) std::swap(a, i);
        if (a.t->k != PTR) fail("subscript of something that is no pointer");
        step(a); return star(a);
    }
    // `(char *)p + n`: fine if n is made of sizes, which are computed anew; a number written out is a layout.
    struct Step { Node* n; Few<int> iv; };
    Vec<Step> steps;
    void by(Ex& p, const Ex& n) { if (raw(p.t) && n.t->k != PTR && !n.null && n.sz.empty()) steps.push_back({node(p), n.iv}); }
    void step(Ex& a) {                       // pointer arithmetic
        if (a.t->k != PTR) return;
        if (raw(a.t)) { node(a)->arith = true; wleak(a); a.src = Src(); }
        else if (a.one) refuse(a.one, "stepping from the address of one member to others");
        else if (a.oner) a.oner->stepped = true;
        if (raw(a.t)) {} else if (Info* i = pto(a.t)) i->arith = true; else scal_arith.insert(a.t->b->size);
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
            if (raw(strip(f.t))) { if (!f.node) { auto& g = gnodes["M:" + r->i->name + "." + n]; if (!g) { g = nn(); g->stored = true; } f.node = g; } e.node = f.node; }
            return true;
        }
        return false;
    }

    // ---- the program's own allocation functions ----
    // Seen in a first run over the text: a function whose result is new memory, null or the block it was given to resize, and
    // which does nothing with blocks but pass them on. In a second run each call of it is an allocation of its own, as with malloc.
    // The variables a value may stand for: one that was given to a function may be what the function returns.
    template <class F> static void each_var(const Src& x, F f) { if (x.k == 4) f(x.v); else for (const Src& a : x.arg) each_var(a, f); }
    void wleak(const Ex& e) { each_var(e.src, [](Sym* v) { v->leak = true; }); }
    void wstore(Ex& l, const Ex& v) { if (l.sym && l.sym->aut && !l.fr && l.lv && raw(l.t) && raw(l.sym->t)) { l.sym->srcs.push_back(v.src); each_var(v.src, [&](Sym* x) { if (x != l.sym) { Pass q; q.to = l.sym; x->passes.push_back(q); } }); } else wleak(v); }
    // c ? a : b: with a null pointer it is the other one; else what happens to the result happens to both, which is not followed.
    void wmerge(Ex& a, const Ex& b) { if (b.src.k == 1) return; if (a.src.k == 1) { a.src = b.src; return; } wleak(a); wleak(b); a.src = Src(); }
    struct Wrap { bool ret = false; int rel = -1; Set<size_t> clean; };
    Map<std::string, Wrap> wrap, wrap_key;      // by function; by type of function
    Map<std::pair<Fn*, size_t>, int> w_clean; Map<Fn*, int> w_ret;     // 1 = taken to be so, 0 = not
    bool wk_clean(const std::string& key, size_t i) { auto it = inds.find(key); if (loose || it == inds.end() || it->second.fns.empty()) return false; for (Fn* g : it->second.fns) if (!wclean(g, i)) return false; return true; }
    bool wk_ret(const std::string& key) { auto it = inds.find(key); if (loose || it == inds.end() || it->second.fns.empty()) return false; for (Fn* g : it->second.fns) if (!w_ret[g]) return false; return true; }
    bool wclean(Fn* g, size_t i) { g = rf(g); const int e = g ? ext_kind(g->name) : 0; if (g && !g->def) return (e == 1 || (e == 2 && (g->name == "free" || g->name == "cfree"))) && i == 0; auto it = w_clean.find({g, i}); return it != w_clean.end() && it->second; }
    // Nobody looks into what v points to, here or in the functions it is given to.
    bool wsym(Sym* v) { Set<Sym*> seen; return wsym(v, seen); }
    bool wsym(Sym* v, Set<Sym*>& seen) {
        if (!seen.insert(v).second) return true;
        if (v->leak) return false;
        for (auto& q : v->passes) if (!(q.to ? wsym(q.to, seen) : q.ret ? w_ret[rf(q.f)] != 0 : q.f ? wclean(q.f, q.i) : wk_clean(q.key, q.i))) return false;
        return true;
    }
    bool wsrc(const Src& x, Fn* F, int& rel, Set<Sym*>& seen) {
        if (x.k == 1) return true;
        if (x.k == 2) return x.arg.empty() || wsrc(x.arg[0], F, rel, seen);
        if (x.k == 3) {
            Fn* const xf = rf(x.f); if (xf ? !w_ret[xf] : !wk_ret(x.key)) return false;
            int q = -1; if (xf) q = wrel[xf]; else for (Fn* g : inds[x.key].fns) q = std::max(q, wrel[g]);
            return q < 0 || (size_t)q >= x.arg.size() || wsrc(x.arg[(size_t)q], F, rel, seen);
        }
        if (x.k != 4 || !x.v->aut) return false;
        if (!seen.insert(x.v).second) return true;
        if (!wsym(x.v)) return false;
        if (x.v->par >= 0) { if (rel >= 0 && rel != x.v->par) return false; rel = x.v->par; }
        else if (x.v->srcs.empty()) return false;
        for (auto& q : x.v->srcs) if (!wsrc(q, F, rel, seen)) return false;
        return true;
    }
    Map<Fn*, int> wrel;
    // A call whose arguments and result go this way or that, depending on whether the function is such an allocation function: known when all files are read.
    struct Later { Fn* f; std::string key; Ind* ind; Node* res; Vec<Node*> n; };
    Vec<Later> later;
    void known_calls() {
        for (auto& [key, F] : fns) if (F.addr) {
            T d = F.def ? F.t : F.decls.empty() ? nullptr : F.decls[0];
            ind(d, d ? d->par.size() : 0).fns.push_back(&F);
        }
        same_calls();
        find_wrappers();
        for (Later& c : later) {
            c.f = rf(c.f);
            const Wrap* W = nullptr;
            if (c.f) { auto it = wrap.find(c.f->key.empty() ? c.f->name : c.f->key); if (it != wrap.end()) W = &it->second; }
            else { auto it = wrap_key.find(c.key); if (it != wrap_key.end()) W = &it->second; }
            if (c.ind) for (size_t i = 0; i < c.n.size(); i++) if (c.n[i] && !(W && W->clean.count(i))) flow(c.n[i], c.ind->par[i]);
            if (!c.res) continue;
            if (W && W->ret) { c.res->site = ++nsites; if (W->rel >= 0 && (size_t)W->rel < c.n.size() && c.n[(size_t)W->rel]) flow(c.n[(size_t)W->rel], c.res); }
            else if (c.f) { if (!c.f->ret) c.f->ret = nn(); both(c.f->ret, c.res); }
            else both(c.ind->ret, c.res);
        }
    }
    void find_wrappers() {
        for (auto& [k, F] : fns) if (F.def) {
            if (F.t->b && raw(F.t->b) && !F.rets.empty()) { w_ret[&F] = 1; wrel[&F] = -1; }
            for (size_t i = 0; i < F.psym.size(); i++) if (F.psym[i] && raw(F.psym[i]->t)) w_clean[{&F, i}] = 1;
        }
        for (bool ch = true; ch;) {
            ch = false;
            for (auto& [k, v] : w_clean) if (v && !(wsym(k.first->psym[k.second]))) { v = 0; ch = true; }
            for (auto& [F, v] : w_ret) if (v) { int rel = -1; Set<Sym*> seen; bool ok = true; for (auto& x : F->rets) ok = ok && wsrc(x, F, rel, seen); if (!ok) { v = 0; ch = true; } else if (wrel[F] != rel) { wrel[F] = rel; ch = true; } }
        }
        for (auto& [F, v] : w_ret) if (v) { Wrap& w = wrap[F->key]; w.ret = true; w.rel = wrel[F]; }
        for (auto& [k, v] : w_clean) if (v) wrap[k.first->key].clean.insert(k.second);
        for (auto& [key, I] : inds) if (!loose && !I.fns.empty()) {
            Wrap w; w.ret = wk_ret(key); for (Fn* g : I.fns) w.rel = std::max(w.rel, wrel.count(g) ? wrel[g] : -1);
            for (size_t i = 0; i < I.par.size(); i++) if (wk_clean(key, i)) w.clean.insert(i);
            if (w.ret || !w.clean.empty()) wrap_key[key] = w;
        }
    }

    // ---- calls ----
    static int ext_kind(const std::string& f) {   // functions of the C library that do not care what they are given: 1 allocate, 2 release or fill, 3 copy, 4 print, 5 sort, 6 start a thread
        static const std::map<std::string, int> M = {{"malloc", 1}, {"calloc", 1}, {"realloc", 1}, {"valloc", 1}, {"memalign", 1}, {"aligned_alloc", 1}, {"free", 2}, {"memset", 2}, {"cfree", 2},
            {"memcpy", 3}, {"memmove", 3}, {"printf", 4}, {"fprintf", 4}, {"sprintf", 4}, {"snprintf", 4}, {"qsort", 5}, {"pthread_create", 6}, {"thrd_create", 6}};
        auto it = M.find(f); return it == M.end() ? 0 : it->second;
    }
    Ex call(Ex f, const std::string& name) {
        Vec<Ex> a; if (!is(")")) do a.push_back(assign()); while (eat(","));
        need(")");
        Ex r; T ft = nullptr; Fn* F = nullptr;
        if (f.sym && f.sym->k == Sym::FN) { if (!f.sym->fn) f.sym->fn = &fn(f.sym->key); F = f.sym->fn; ft = f.sym->t; }
        else if (!f.t) {                     // not declared: int f()
            Ty t; t.k = FUN; t.size = 8; t.b = t_int; ft = mk(t); Sym y; y.k = Sym::FN; y.t = ft; y.key = name; syms.push_back(y); put_global(name, &syms.back()); F = &fns[name]; F->name = name;
        } else { f = val(f); ft = f.t; while (ft && ft->k == PTR) ft = ft->b; if (!ft || ft->k != FUN) fail("a call of something that is no function"); }
        if (F && F->kind < 0) F->kind = ext_kind(F->name);
        const int ek = F ? F->kind : 0;
        Fn::Call C;
        for (size_t i = 0; i < a.size(); i++) {
            Ex v = a[i]; T own = v.t;
            { Ex q = v.t && v.t->k == REC ? v : val(v); if (q.t->k == INT && ek == 4) show(q, "its size is printed"); }
            if (ek == 3 && i < 2) {          // memcpy: both sides must be the same structure
                Ex o = a[1 - i]; Info *x = pto(val(v).t), *y = pto(val(o).t);
                if (x && x != y) unknown(x, "copied to or from memory of another type");
                Ex q = val(v), w = val(o);
                if (raw(q.t) && raw(w.t)) both(node(q), node(w));
                else if (raw(q.t) && !w.null) node(q)->bytes = true;      // to or from a typed object
                if (i == 0 && q.t->k == PTR && w.t->k == PTR) {           // pointers are copied: both places lead to the same, or to something unknown
                    auto elem = [](T t) { t = strip(t->b); while (t && t->k == ARR) t = strip(t->b); return t; };
                    T s = elem(q.t), t = elem(w.t); const bool sp = s && s->k == PTR, tp = t && t->k == PTR;
                    if (sp && tp && same(s, t)) same_place(s, t);
                    else { if (sp) unknown(cell(s), "copied to or from memory of another type"); if (tp) unknown(cell(t), "copied to or from memory of another type"); }
                }
            }
            if (ft->proto && i < ft->par.size()) v = conv(v, ft->par[i]);
            else { v = val(v); if (i >= ft->par.size() && ft->proto && ek != 4) { pin(v.t, "passed in a variable argument list"); if (Info* q = deep(v.t)) refuse(q, "passed in a variable argument list"); } }
            (void)own;
            if (ek == 5 && i == 0 && a.size() > 3) {      // qsort: the elements arrive at the comparison function
                Ex q = conv(a[0], t_voidp); Ind& I = ind(val(a[3]).t, 2); flow(node(q), I.par[0]); flow(node(q), I.par[1]);
            }
            if (ek == 6 && i + 1 == a.size() && i > 0) { Ex q = conv(a[i], t_voidp); Ind& I = ind(val(a[i - 1]).t, 1); if (!q.null) flow(node(q), I.par[0]); }   // the start function gets it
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
                if (ek == 0 && ft->proto && i >= ft->par.size()) { flow(n, v.t->b->k == VOID ? va_void : va_char); wleak(v); }
                else each_var(v.src, [&](Sym* x) { if (F) x->passes.push_back({F, "", i}); else x->passes.push_back({nullptr, ikey(ft), i}); });
            }
            C.n.push_back(n); C.e.push_back(v);
        }
        Ind* I = F ? nullptr : &ind(ft, a.size());
        if (I) for (size_t i = 0; i < a.size(); i++) if (C.a[i] && C.a[i]->k == INT) into(I->ipar[i], C.e[i]);
        r.t = ft->b;
        if (r.t->k == INT && !ek) { if (F && !F->iret) F->iret = newint(); r.iv.add(F ? F->iret : I->iret); }
        if (raw(r.t)) {
            r.fresh = true;                  // (whether it is new memory is known when the function is)
            if (ek == 1) { r.node = new_site(); r.src.k = 2; if (F->name == "realloc" && !a.empty()) { if (C.n[0]) flow(C.n[0], r.node); r.src.arg.push_back(C.e[0].src); if (C.null[0]) r.src.arg[0].k = 1; } }
            else {
                r.src.k = 3; r.src.f = F; if (!F) r.src.key = ikey(ft); for (size_t i = 0; i < a.size(); i++) { r.src.arg.push_back(C.e[i].src); if (C.null[i]) r.src.arg.back().k = 1; }
                r.node = nn();
            }
        }
        if (raw(r.t) && F && (F->name == "memset" || F->name == "memcpy" || F->name == "memmove") && !C.n.empty() && C.n[0]) flow(C.n[0], r.node);      // these return their first argument
        else if (ek != 1 && (I || raw(r.t))) later.push_back({F, F ? std::string() : ikey(ft), I, raw(r.t) ? r.node : nullptr, C.n});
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
            if (y->k == Sym::VAR && y->aut && y->t->k == PTR) e.oner = y;
            if (y->k == Sym::VAR && y->aut && raw(y->t)) { e.src.k = 4; e.src.v = y; }
            if (y->k == Sym::ECONST) { e.sym = nullptr; e.lit = true; }
            if (y->k == Sym::VAR && y->t->k == INT) { if (!y->iv) y->iv = y->key.empty() ? newint() : memint(y->key); e.own = y->iv; }
            return e;
        }
        std::string n(cs());
        if (n == "__extension__") { p++; return unary(); }
        if (n == "__func__" || n == "__FUNCTION__" || n == "__PRETTY_FUNCTION__") { p++; e.t = t_charp; e.node = nn(); e.node->other = true; return e; }
        if (n == "_Generic") {               // (the arms that are not chosen are never run; `const` does not tell types apart here, nor does it matter for layouts)
            p++; need("("); Ex c = val(assign()), r; bool got = false; uint32_t def = 0;
            auto skip = [&] { int d = 0; while (d || (!is(",") && !is(")"))) { if (is("(") || is("[") || is("{")) d++; else if (is(")") || is("]") || is("}")) d--; if (tk[p].k == 5) fail("_Generic"); p++; } };
            while (eat(",")) {
                T t = nullptr; if (is("default")) p++; else t = type_name();
                need(":"); if (!t) def = p;
                if (t && !got && same(t, c.t)) { r = assign(); got = true; } else skip();
            }
            if (!got) { if (!def) fail("_Generic without a matching type"); const uint32_t e = p; p = def; r = assign(); p = e; }
            need(")"); return r;
        }
        if (n.compare(0, 10, "__builtin_") == 0) return builtin(n);
        if (n.compare(0, 7, "__sync_") == 0 || n.compare(0, 9, "__atomic_") == 0) fail("atomic built-in functions");
        if (at(p)) fail("a type name in an expression");
        p++; if (!is("(")) fail("`" + n + "` is not declared");
        p++; return call(e, n);
    }
    Ex builtin(const std::string& n) {
        p++; need("("); Ex r; r.t = t_int;
        if (n == "__builtin_offsetof") {
            T t = type_name(); need(","); Info* i = inf(t); const bool one = tk[p].k == 0 && isat(p + 1, ")");
            if (i && t->r->def && one) {     // the compiler computes it anew: a size like others
                Ex m; const std::string mn(cs()); if (member_in(t->r, mn, m)) {
                    p++; need(")"); r.t = mk([] { Ty u; u.size = 8; return u; }()); r.sz.add(i); r.off = i; r.off_m = inf(m.t);
                    if (t->r->f.back().name == mn && strip(m.t)->k != PTR) { r.tail.add(i); if (Info* q = inf(strip(m.t))) last_of[i] = q; }
                    return r;
                }
            }
            refuse_sig(t, "offsetof", false);
            int d = 1; while (d) { if (is("(")) d++; else if (is(")")) d--; if (tk[p].k == 5) fail("offsetof"); p++; } return r;
        }
        if (n == "__builtin_va_arg") { assign(); need(","); T t = type_name(); need(")"); pin(t, "read from a variable argument list"); if (Info* i = deep(t)) refuse(i, "read from a variable argument list"); r.t = t; if (t->k == PTR && !raw(t)) for (Node* n : {va_void, va_char}) { T b = strip(t->b); if (b->k == REC) n->out.insert(inf(b)); else if (b->k == PTR) { n->out.insert(cell(b)); n->var_cell = true; } else n->out_other = n->var_other = true; } if (raw(t)) r.node = t->b->k == VOID ? va_void : va_char; return r; }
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
            if (has_ptr(e.t)) { if (e.t->k == PTR && e.sym && e.sym->aut && !e.fr) keep(e.t, "address of a local pointer"); if (raw(strip(e.t)) && e.node) { both(e.node, mem); if (e.sym) e.sym->leak = true; } }
            r.t = ptr(e.t); r.addr_auto = e.sym && e.sym->aut; if (e.fr && e.t->k != REC && e.t->k != ARR) r.one = e.fr;
            if (e.own) { offs.insert(e.own); iflow[(size_t)e.own].push_back(anyint()); iflow[(size_t)anyint()].push_back(e.own); }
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
            Ex r; Ty u; u.size = 8; r.t = mk(u); if (Info* i = inf(strip(t))) { if (strip(t)->r->uni) i->byval = true; i->made = true; if (so) r.sz.add(i); else refuse(i, "its alignment is asked for"); }
            else if (T b = strip(t); b && b->k == PTR) { if (b->star || b->own) { Info* c = cell(b); c->sized = true; r.sz.add(c); if (named && cur) ptr_sizes.push_back(b); } else if (cur) ptr_sizes.push_back(b); if (!so) keep(b, "its alignment is asked for"); }
            return r;
        }
        if (is("&&") && tk[p + 1].k == 0) fail("addresses of labels");
        return postfix();
    }
    int quiet = 0;
    Map<Info*, Info*> last_of;          // the structure that is the last member of one whose end was asked for
    Vec<Info*> behind;               // structures that end another one whose end is addressed in bytes
    Vec<T> ptr_sizes;                // pointer types named in a sizeof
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
            else if (q > 2) { if (op == "%" || op == "^") { offset(a); offset(b); } mix(o, a); mix(o, b); o.nonlin = a.nonlin || b.nonlin || q != 9; if (op == "+") { o.tail.add(a.tail); o.tail.add(b.tail); } }
            if ((q == 6 || q == 7) && a.t->k == PTR && b.t->k == PTR && !a.null && !b.null) { if (same(a.t, b.t)) same_value(a.t, b.t); }
            if (q == 6 || q == 7) {}
            else if (q == 9) {
                if (a.t->k == PTR && b.t->k != PTR && raw(a.t) && a.from) {
                    if (op == "-" && b.off && b.off_m && b.off_m == a.from) { Ex c = a; c.lv = false; c.cof = b.off; c.sym = nullptr; l = c; continue; }
                    bool behind = false; b.tail.each([&](Info* i) { if (i == a.from) behind = true; });
                    if (op == "+" && behind) { b.tail.each([&](Info* i) { auto it = last_of.find(i); if (i == a.from && it != last_of.end()) this->behind.push_back(it->second); }); Ex c; c.t = a.t; c.node = new_site(); l = c; continue; }      // the bytes behind the structure: where it ends is computed anew
                }
                if (a.t->k == PTR && b.t->k != PTR) { offset(b); by(a, b); } else if (b.t->k == PTR && a.t->k != PTR) { offset(a); by(b, a); }
                if (a.t->k == PTR && b.t->k != PTR) { step(a); a.from = nullptr; a.lv = false; a.null = false; a.fr = nullptr; a.sz.clear(); a.iv.clear(); l = a; continue; }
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
            if (raw(a.t) || !raw(b.t)) { Ex x = conv(b, a.t); if (raw(a.t)) { Node* z = nn(); flow(node(a), z); flow(node(x), z); wmerge(a, x); a.node = z; } }
            else { Ex x = conv(a, b.t); Node* z = nn(); flow(node(b), z); flow(node(x), z); wmerge(b, x); b.node = z; a = b; }
        } else if ((a.null || a.t->k != PTR) && b.t->k == PTR) a = b;
        else if (a.t->k != PTR) { mix(a, b); a.tail.add(b.tail); a.nonlin |= b.nonlin; a.lit = a.lit && b.lit; }
        a.lv = false; a.fr = nullptr; a.null = false; a.sym = nullptr; return a;
    }
    Ex assign() {
        Ex l = cond(); if (tk[p].k != 2) return l;
        if (is("=")) { p++; Ex r = assign(); if (!l.t) fail("assignment"); if (l.t->k == REC) { conv(r, l.t); Ex o; o.t = l.t; return o; } store(l, r); Ex o = l; o.lv = false; o.fr = nullptr; o.null = false; o.sym = nullptr; return o; }
        static const std::set<std::string_view> A = {"+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="};
        if (A.count(cs())) { const bool add = cs() == "+=", sub = cs() == "-="; const bool mod = cs() == "%=" || cs() == "^="; p++; Ex r = val(assign()); if (mod || (l.t && l.t->k == PTR)) offset(r); if (l.t && l.t->k == PTR) by(l, r); if (mod) offset(val(l)); if (l.own) { if ((add || sub) && kept(l) && !r.nonlin && sized(l, r)) tots.push_back({l.own, l.fr, r}); else into(l.own, r); } else if (l.t->k == FLT) show(r, "its size becomes a floating-point number"); Ex v = val(l); if (v.t->k == PTR) step(v); v.lv = false; v.fr = nullptr; return v; }
        return l;
    }
    Ex expr() { Ex e = assign(); while (eat(",")) { if (e.t && e.t->k != REC && e.t->k != VOID) val(e); e = assign(); } return e; }

    // ---- initializers ----
    // The rest of `.a.b[2] = x` behind `.a`. (A value without a designator behind it would go on in there: not read.)
    void nested(Ex q, bool st) {
        while (is(".") || is("[")) {
            Ex m;
            if (eat(".")) { T t = strip(q.t); if (t->k != REC) fail("a designator of something that is no structure"); std::string n(cs()); p++; if (!member_in(t->r, n, m)) fail("initializer of an unknown member"); }
            else { p++; cond(); if (eat("...")) cond(); need("]"); if (q.t->k != ARR) fail("a designator of something that is no array"); m = q; m.t = q.t->b; m.own = m.t->k == INT ? anyint() : 0; }
            q = m;
        }
        need("="); init(q.t, st, &q);
        if (is(",") && !isat(p + 1, ".") && !isat(p + 1, "[") && !isat(p + 1, "}")) fail("a value behind a nested designator");
    }
    void init(T t, bool st, Ex* into) {
        if (is("{")) {
            p++;
            if (t->k == ARR) {
                while (!eat("}")) { if (is("[")) { p++; cond(); if (eat("...")) cond(); need("]"); if (is(".") || is("[")) { Ex q; if (into) q = *into; q.t = t->b; nested(q, st); if (!eat(",")) { need("}"); break; } continue; } eat("="); } Ex e; if (into) { e = *into; e.t = t->b; e.own = t->b->k == INT ? anyint() : 0; } init(t->b, st, into ? &e : nullptr); if (!eat(",")) { need("}"); break; } }
            } else if (t->k == REC) {
                size_t k = 0; Rec* r = t->r;
                while (!eat("}")) {
                    if (is(".") || (tk[p].k == 0 && isat(p + 1, ":"))) {
                        eat("."); std::string n(cs()); p++;
                        if (is(".") || is("[")) { Ex q; if (!member_in(r, n, q)) fail("initializer of an unknown member"); nested(q, st); if (!eat(",")) { need("}"); break; } continue; }
                        if (!eat("=")) need(":");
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
            if (T u = strip(D.t); u->k == REC) { u->r->i->made = true; if (D.t->k == REC && u->r->uni) u->r->i->byval = true; }
            if (S.ex) { y.key = "G:" + D.name; global(y, D.name, false); }
            else if (raw(strip(D.t))) y.node = nn();
            if (D.t->k == INT) y.iv = y.key.empty() ? newint() : memint(y.key);
            Sym* z = put(D.name, y);
            if (eat("=")) { Ex e; e.t = D.t; e.node = z->node; e.sym = z; e.lv = true; e.own = z->iv; init(D.t, S.st, &e); }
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
                if (raw(rt)) { if (!cur->ret) cur->ret = nn(); flow(v.node, cur->ret); cur->rets.push_back(v.src); each_var(v.src, [&](Sym* x) { Pass q; q.f = cur; q.ret = true; x->passes.push_back(q); }); }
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
    void skip_to_comma() { int d = 0; while (d || (!is(",") && !is(";"))) { if (is("(") || is("[") || is("{")) d++; else if (is(")") || is("]") || is("}")) d--; if (tk[p].k == 5) fail("an initializer without its end"); p++; } }
    void skip_body() {
        if (tk[p].id > (int32_t)p) { p = (uint32_t)tk[p].id + 1; return; }
        int d = 0; do { if (is("{")) d++; else if (is("}")) d--; if (tk[p].k == 5) fail("a function without its end"); p++; } while (d); }
    void name_fresh(Spec&) {}
    void typedef_name(Spec& S, Decl& D) {    // typedef struct { .. } name: the name of the structure in all files
        if (!S.fresh || D.t->k != REC || D.t->r != S.fresh || depth() > 1) return;
        Rec* r = S.fresh; Info* o = r->i; if (o->name[0] != '(') return;
        Info* n = info(D.name + " (typedef)");
        if (n->text.empty()) n->text = o->text; else if (n->text != o->text) refuse(n, "different definitions in different files");
        n->no.insert(o->no.begin(), o->no.end()); r->i = n;
    }
    void global(Sym& y, const std::string&, bool def) {
        if (T u = strip(y.t); u->k == REC && u->r->uni) u->r->i->byval = true;
        if (!part || depth() > 1) { gdecl[y.key].push_back(y.t); if (def) gdef.insert(y.key); }
        if (raw(strip(y.t))) { auto& g = gnodes[y.key]; if (!g) g = nn(); y.node = g; }
    }
    Sym* declare_fn(Decl& D, Spec& S) {
        Sym* o = global_sym(D.name);
        Sym y; y.k = Sym::FN; y.t = D.t; y.key = o && o->k == Sym::FN ? o->key : (S.st ? std::to_string(tu) + ":" + D.name : D.name);
        if (o && o->k == Sym::FN && !D.t->proto && o->t->proto) y.t = o->t;
        if (!part) fn(y.key).decls.push_back(D.t);      // (the other shares of a file only have the functions they define or use)
        syms.push_back(y); put_global(D.name, &syms.back()); return &syms.back();
    }
    void function(Decl& D, Spec& S) {
        T ft = D.t; Vec<T> pt = ft->par;
        open();
        if (D.kr || (!ft->proto && !D.pn.empty())) {
            Map<std::string, T> kt;
            while (!is("{")) { Spec Q = specs(); do { Decl P = declarator(Q.t); T t = P.t; if (t->k == ARR) t = ptr(t->b); else if (t->k == FUN) t = ptr(t); kt[P.name] = t; } while (eat(",")); need(";"); }
            pt.clear(); for (auto& n : D.pn) pt.push_back(kt.count(n) ? kt[n] : t_int);
            Ty q = *ft; q.par = pt; ft = mk(q);
        }
        // Text of an inline function in a header is in every file: one definition is enough.
        D.t = ft; Sym* y = declare_fn(D, S); const bool mine = (int)(bodies++ % (size_t)parts) == part;
        if (!mine && part) { skip_body(); close(); return; }
        Fn& F = fn(y->key);
        if (F.def && !S.st) { if (!same(F.t, ft)) { refuse_sig(F.t, "a function defined twice", false); refuse_sig(ft, "a function defined twice", false); } }
        if (!F.def) { F.def = true; F.t = ft; F.par.assign(pt.size(), nullptr); }
        F.par.resize(std::max(F.par.size(), pt.size()));
        if (F.name == "malloc" || F.name == "free" || F.name == "realloc" || F.name == "calloc") stop = "the program has its own " + F.name + "()";
        if (F.name == "main") for (T q : pt) pin(q, "comes from outside");
        if (!mine) { skip_body(); close(); return; }
        cur = &F; curkey = y->key;
        for (size_t i = 0; i < pt.size(); i++) {
            if (i >= D.pn.size() || D.pn[i].empty()) continue;
            Sym q; q.t = pt[i]; q.aut = true; if (raw(pt[i])) { if (!F.par[i]) F.par[i] = nn(); q.node = F.par[i]; } if (pt[i]->k == INT) { if (F.ipar.size() <= i) F.ipar.resize(i + 1); if (!F.ipar[i]) F.ipar[i] = newint(); q.iv = F.ipar[i]; } { q.par = (int)i; Sym* z = put(D.pn[i], q); if (F.psym.size() <= i) F.psym.resize(i + 1); F.psym[i] = z; }
        }
        need("{"); while (!eat("}")) stmt();
        close(); cur = nullptr; curkey.clear();
    }
    void file(const Program* pre = nullptr) {    // pre: has the tokens
        if (pre) { slot = pre->slot; id_name = pre->id_name; id_hash = pre->id_hash; now.assign(id_name.size(), nullptr); glob.assign(id_name.size(), nullptr); tk = pre->tk; p = 0; if (stop.empty()) stop = pre->stop; bodies = 0; }
        else lex();
        encl.clear(); enclk = 0; marks.clear(); undo.clear(); tags.clear(); file_names.clear(); std::fill(now.begin(), now.end(), nullptr); std::fill(glob.begin(), glob.end(), nullptr); open(); cur = nullptr;
        if (!mem) {
            Ty v; v.k = VOID; v.size = 1; t_void = mk(v); Ty i; t_int = mk(i); Ty f; f.k = FLT; f.size = 8; t_flt = mk(f);
            Ty c; c.size = 1; c.chr = true; t_char = mk(c); t_voidp = ptr(t_void); t_charp = ptr(t_char); mem = nn(); va_void = nn(); va_char = nn();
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
                if (eat("=")) { Ex e; e.t = D.t; e.node = z->node; e.sym = z; if (D.t->k == INT) e.own = z->iv = memint(z->key); if (part) skip_to_comma(); else init(D.t, true, &e); }
            } while (eat(","));
            if (!done) need(";");
        }
        close();
    }

    // ---- the whole program ----
    // ---- structures with a common beginning ----
    static Info* fr(Info* i) { while (i->fam && i->fam != i) i = i->fam; return i; }
    Map<Info*, Set<Info*>> fams; Vec<std::pair<Info*, Info*>> far;
    Vec<Info*> all_fams() { Vec<Info*> v; for (auto& [a, b] : fams) v.push_back(a); return v; }
    void relate(Info* a, Info* b) { if (!a->fam) a->fam = a; if (!b->fam) b->fam = b; a = fr(a); b = fr(b); if (a != b) b->fam = a; }
    static bool leaves(Rec* u, Vec<Rec*>& v, int d = 0) {   // of a union of structures (and unions of structures)
        if (!u->def || d > 4 || u->members.size() != u->f.size() || u->f.empty()) return false;
        for (Rec* m : u->members) { if (!m->uni) v.push_back(m); else if (!leaves(m, v, d + 1)) return false; }
        return true;
    }
    // How many members from the start are the same in both?
    static size_t common(Rec* a, Rec* b) {
        size_t k = 0;
        for (; k < a->f.size() && k < b->f.size(); k++) { const Field &x = a->f[k], &y = b->f[k]; if (x.bit || y.bit || !same(x.t, y.t) || (strip(x.t)->k == REC && strip(x.t)->r->uni)) break; }
        return k;
    }
    // Structures whose pointers are cast to each other, or that are together in a union which is only used through pointers: C lets a program read
    // the common beginning of one through another. The beginning is laid out alike in all: the same members small, the same wide.
    void families() {
        Map<Info*, Rec*> one; for (Rec* r : defs) if (!one.count(r->i)) one[r->i] = r;
        Set<Info*> uf;                  // unions that make a family
        for (auto& [i, u] : one) if (u->uni) {
            Vec<Rec*> v; bool ok = !i->byval && leaves(u, v) && v.size() > 1;
            if (ok) for (Rec* m : v) if (!common(m, v[0])) ok = false;
            if (!ok) continue;
            uf.insert(i); for (Rec* m : v) relate(m->i, v[0]->i); relate(i, v[0]->i);
        }
        for (auto& [i, u] : one) if (u->uni && !uf.count(i)) {      // inside a family's union, or an ordinary one
            bool in = false; for (Info* q : uf) { Vec<Rec*> v; Vec<Rec*> w{one[q]}; while (!w.empty()) { Rec* x = w.back(); w.pop_back(); for (Rec* m : x->members) if (m->uni) { if (m->i == i) in = true; w.push_back(m); } } }
            if (!in || i->byval) for (Rec* m : u->members) unknown(m->i, "in a union");
        }
        for (auto& [a0, b0] : casts) {
            Info *a = a0->i, *b = b0->i; if (a == b || (a->fam && b->fam && fr(a) == fr(b))) continue;
            Rec *x = one.count(a) ? one[a] : nullptr, *y = one.count(b) ? one[b] : nullptr;
            bool ok = x && y && !x->uni && !y->uni;
            const size_t k = ok ? common(x, y) : 0;
            if (ok && k == 0) ok = false;
            if (ok && k < x->f.size() && k < y->f.size()) {       // no union says that they belong together: nothing behind the beginning may look alike either
                Map<int64_t, std::pair<K, int64_t>> at; int64_t o = 0;
                for (size_t q = 0; q < x->f.size(); q++) { Sz z = size(x->f[q].t, false); o = (o + z.a - 1) / z.a * z.a; if (q >= k) at[o] = {strip(x->f[q].t)->k, z.s}; o += z.s; } o = 0;
                for (size_t q = 0; q < y->f.size(); q++) { Sz z = size(y->f[q].t, false); o = (o + z.a - 1) / z.a * z.a; if (q >= k) { auto it = at.find(o); if (it != at.end() && it->second.first == strip(y->f[q].t)->k && it->second.second == z.s) ok = false; } o += z.s; }
            }
            if (ok) relate(a, b); else { if (!enough(a, false)) refuse(a, "cast to or from struct " + b->name); if (!enough(b, false)) refuse(b, "cast to or from struct " + a->name); }
        }
        for (auto& [a, b] : far) if (one.count(a) && one.count(b) && !one[a]->uni && !one[b]->uni && common(one[a], one[b])) relate(a, b);
        for (auto& [i, x] : one) if (i->fam) fams[fr(i)].insert(i);
        for (auto& [a, m] : fams) for (Info* p1 : m) for (Info* p2 : m) if (p1 < p2 && one.count(p1) && one.count(p2) && !one[p1]->uni && !one[p2]->uni) {
            Rec *x = one[p1], *y = one[p2]; const size_t k = common(x, y);
            for (size_t q = 0; q < k; q++) same_place(x->f[q].t, y->f[q].t);
        }
    }

    void solve() {
        for (auto& [key, F] : fns) {
            const int ek = ext_kind(F.name);
            for (T d : F.decls) {
                if (F.def && !same(d, F.t)) { refuse_sig(d, "a function declared differently in different files", false); refuse_sig(F.t, "a function declared differently in different files", false); }
                else if (F.def) same_value(d, F.t); else if (d != F.decls[0]) same_value(d, F.decls[0]);
                if (!F.def && !ek && !partial && (F.addr || !F.calls.empty())) refuse_sig(d, "used by " + F.name + "(), which is not in the program", true);
            }
            if (F.def) {
                const Wrap* W = nullptr; { auto it = wrap.find(key); if (it != wrap.end()) W = &it->second; }
                if (F.addr) {
                    Ind& I = ind(F.t, F.t->par.size());
                    for (size_t i = 0; i < F.par.size() && i < I.par.size(); i++) if (F.par[i]) flow(I.par[i], F.par[i]);
                    for (size_t i = 0; i < F.ipar.size() && i < I.ipar.size(); i++) if (F.ipar[i]) flow_int(I.ipar[i], F.ipar[i]);
                    if (F.ret) flow(F.ret, I.ret); if (F.iret) flow_int(F.iret, I.iret);
                }
                for (auto& C : F.calls) for (size_t i = 0; i < C.a.size(); i++) {
                    if (i >= F.t->par.size()) { show(C.e[i], "its size is passed in a variable argument list"); pin(C.a[i], "passed in a variable argument list"); if (Info* q = deep(C.a[i])) refuse(q, "passed in a variable argument list"); continue; }
                    T w = F.t->par[i];
                    if (i < F.ipar.size() && F.ipar[i]) into(F.ipar[i], C.e[i]);
                    if (C.null[i]) continue;
                    if (raw(w) && C.n[i]) { if (!F.par[i]) F.par[i] = nn(); if (!(W && W->clean.count(i))) flow(C.n[i], F.par[i]); }
                    else if (same(w, C.a[i])) same_value(w, C.a[i]);
                    else { pin(w, "passed to a function that takes another type"); pin(C.a[i], "passed to a function that takes another type"); refuse(deep(w), "passed to a function that takes another type"); refuse(deep(C.a[i]), "passed to a function that takes another type"); }
                }
                continue;
            }
            if (partial && !ek) continue;
            if (F.addr) {
                T d = F.decls.empty() ? nullptr : F.decls[0]; refuse_sig(d, "used by " + F.name + "(), which is not in the program", true);
                Ind& I = ind(d, d ? d->par.size() : 0); for (Node* n : I.par) n->bytes = true; for (int v : I.ipar) shown.insert(v); I.ret->other = true;
            }
            if (F.ret && ek != 1) F.ret->other = true;
            if (ek == 1 || ek == 2 || ek == 4 || ek == 5 || ek == 3 || ek == 6) continue;
            for (auto& C : F.calls) for (size_t i = 0; i < C.a.size(); i++) {
                show(C.e[i], "its size is passed out of the program");
                pin(C.a[i], "passed out of the program"); if (Info* q = deep(C.a[i])) refuse(q, "passed to " + F.name + "(), which is not in the program", true);
                if (C.n[i]) root(C.n[i])->bytes = true;
            }
        }
        for (auto& [key, v] : gdecl) {
            if (!gdef.count(key) && !partial) for (T t : v) { keep(t, "an external variable that is not in the program"); refuse_sig(t, "an external variable that is not in the program", true); if (raw(strip(t))) root(gnodes[key])->other = true; }
            for (T t : v) if (!same(t, v[0])) { refuse_sig(t, "a variable declared differently in different files", false); refuse_sig(v[0], "a variable declared differently in different files", false); keep(t, "declared differently"); keep(v[0], "declared differently"); } else same_place(t, v[0]);
        }
        if (loose) {                         // a type of function that says nothing about its parameters: calls may reach any of them
            Ind* a = nullptr;
            for (auto& [k, I] : inds) { if (!a) { a = &I; continue; } while (a->par.size() < I.par.size()) { a->par.push_back(nn()); a->ipar.push_back(newint()); }
                for (size_t i = 0; i < I.par.size(); i++) { both(a->par[i], I.par[i]); flow_int(a->ipar[i], I.ipar[i]); flow_int(I.ipar[i], a->ipar[i]); } both(a->ret, I.ret); flow_int(a->iret, I.iret); flow_int(I.iret, a->iret); }
        }
        for (auto& [k, I] : inds) if (I.fns.empty() && !partial) { for (Node* n : I.par) n->bytes = true; for (int v : I.ipar) shown.insert(v); I.ret->other = true; }     // none of the program's functions: one of somebody else's
        // Members of a union share their place: pointers of one type lead to the same, and beside anything else what they lead to is unknown.
        for (Rec* u : defs) if (u->uni) {
            bool mixed = false; T first = nullptr;
            for (Field& q : u->f) { T t = strip(q.t); if (t->k != PTR) { mixed = true; continue; } if (!first) first = t; else if (same(first, t)) same_place(first, t); else mixed = true; }
            if (mixed) for (Field& q : u->f) if (T t = strip(q.t); t->k == PTR) pin(t, "in a union beside something else");
        }
        // A pointer and a number in one union: writing one and reading the other is a cast.
        for (Rec* u : defs) if (u->uni) for (Field& q : u->f) if (T pt = strip(q.t); pt->k == PTR) for (Field& f : u->f) if (T it = strip(f.t); it->k == INT && it->size == 8 && !f.bit) {
            if (!f.iv) f.iv = memint("M:" + u->i->name + "." + f.name);
            if (raw(pt)) { if (!q.node) { auto& g = gnodes["M:" + u->i->name + "." + q.name]; if (!g) { g = nn(); g->stored = true; } q.node = g; } un_an.push_back({f.iv, q.node}); }
            else if (Info* i = pto(pt)) un_ad.push_back({f.iv, i});
            else if (T b = strip(pt->b); b->k == PTR) un_ad.push_back({f.iv, cell(b)});
            un_int.insert(f.iv);
        }
        for (bool ch = true; ch;) { ch = false; for (auto& [a, b] : one_to) for (Info* i : a->one_of) if (std::find(b->one_of.begin(), b->one_of.end(), i) == b->one_of.end()) { b->one_of.push_back(i); ch = true; } }
        for (Sym& y : syms) if (y.stepped) for (Info* i : y.one_of) refuse(i, "stepping from the address of one member to others");
        totals();
        // Sizes: from every structure along the integers to one that is shown. Backwards from those is shorter.
        Vec<Vec<int>> from(iflow.size());
        for (size_t v = 0; v < iflow.size(); v++) for (int w : iflow[v]) from[(size_t)w].push_back((int)v);
        Vec<int> todo(shown.begin(), shown.end());
        auto sizes_shown = [&] {
            while (!todo.empty()) {
                int v = todo.back(); todo.pop_back();
                for (Info* i : holds[(size_t)v]) refuse(i, "its size is printed, compared or passed on");
                for (int w : from[(size_t)v]) if (shown.insert(w).second) todo.push_back(w);
            }
        };
        sizes_shown();
        // Addresses, the same way: from the integers that become pointers back to what was put in.
        auto addresses = [&](Set<int> to, bool far) {
            todo.assign(to.begin(), to.end());
            while (!todo.empty()) {
                int v = todo.back(); todo.pop_back();
                for (Info* i : holds_ad[(size_t)v]) refuse(i, "its address is computed with as an integer");
                for (Node* n : holds_an[(size_t)v]) n->bytes = true;
                if (far) for (int w : from[(size_t)v]) if (to.insert(w).second) todo.push_back(w);
            }
        };
        addresses(un_int, false);     // An address written into a union as a number is read as its pointer (only if it is written there directly: a tagged value holds many numbers).
        for (auto& [v, i] : un_ad) holds_ad[(size_t)v].push_back(i);                                // (and a pointer as its number)
        for (auto& [v, n] : un_an) holds_an[(size_t)v].push_back(n);
        addresses(to_ptr, true);
        // A structure defined in several files: its members are the same places.
        { Map<Info*, Rec*> first; for (Rec* r : defs) { Rec*& o = first[r->i]; if (!o) o = r; else for (size_t k = 0; k < r->f.size() && k < o->f.size(); k++) same_place(r->f[k].t, o->f[k].t); } }
        // sizeof(T *): the size of every such pointer in an array or of none.
        for (T t : ptr_sizes) for (auto& [at, c0] : cell_at) {
            Info* c = ri(c0); if (!c->heap) continue;
            if (same(t, c->ty)) { if (t->star || t->own) join_cells(c, cell(t)); else refuse(c, "a sizeof that cannot follow"); }
            else if (raw(t)) refuse(c, "sizeof(void *) may stand for it");
        }
        if (mem) mem->stored = true;
        // Raw pointers: what reaches each node. Rows of bits: structures, the same without a stay in a member in between, places of allocation.
        Vec<Info*> who; Vec<uint64_t> B; size_t wr = 0, ws = 0, W = 0;
        auto set = [](uint64_t* p, size_t b) { p[b / 64] |= 1ull << (b % 64); };
        auto each = [](const uint64_t* p, size_t n, auto f) { for (size_t k = 0; k < n; k++) for (uint64_t v = p[k]; v; v &= v - 1) f(k * 64 + (size_t)__builtin_ctzll(v)); };
        auto any = [](const uint64_t* p, size_t n) { uint64_t v = 0; for (size_t k = 0; k < n; k++) v |= p[k]; return v != 0; };
        auto recs_of = [&](const Node& n) { return &B[n.id * W]; };
        auto near_of = [&](const Node& n) { return &B[n.id * W] + wr; };
        auto sites_of = [&](const Node& n) { return &B[n.id * W] + 2 * wr; };
        {
            Umap<Info*, uint32_t> no; uint32_t id = 0;
            for (Node& n : nodes) { n.id = id++; for (Info* i : n.in) if (no.emplace(ri(i), (uint32_t)who.size()).second) who.push_back(ri(i)); }
            wr = (who.size() + 63) / 64; ws = ((size_t)nsites + 64) / 64; W = 2 * wr + ws + 1;      // (the last word: unknown origin)
            B.assign(nodes.size() * W, 0); Vec<Node*> w; Vec<char> in(nodes.size(), 0);
            for (Node& n : nodes) {
                uint64_t* p = &B[n.id * W];
                for (Info* i : n.in) { const uint32_t b = no[ri(i)]; set(p, b); set(p + wr, b); }
                if (n.site) set(p + 2 * wr, (size_t)n.site);
                p[W - 1] = n.other;
                if (!n.in.empty() || n.site || n.other) { w.push_back(&n); in[n.id] = 1; }
            }
            for (size_t h = 0; h < w.size(); h++) {
                Node* a = w[h]; in[a->id] = 0; const uint64_t* p = &B[a->id * W];
                for (Node* b : a->to) {
                    uint64_t *q = &B[b->id * W], ch = 0;
                    for (size_t k = 0; k < W; k++) { if (b->stored && k >= wr && k < 2 * wr) continue; const uint64_t v = q[k] | p[k]; ch |= v ^ q[k]; q[k] = v; }
                    if (ch && !in[b->id]) { in[b->id] = 1; w.push_back(b); }
                }
                if (h > 65536 && h * 2 > w.size()) { w.erase(w.begin(), w.begin() + (long)h + 1); h = (size_t)-1; }
            }
            for (Node& n : nodes) n.ext = B[n.id * W + W - 1] != 0;
        }
        Vec<uint64_t> cells(wr, 0); for (size_t k = 0; k < who.size(); k++) if (who[k]->cell) set(cells.data(), k);
        // A void * member that holds many kinds of things: what is stored as one structure is not read as another one (the rule of C about types
        // of memory; -fno-strict-aliasing turns the whole selection off). If both begin with the same members they are laid out alike there all the same.
        // Only for a type that the program makes somewhere and that has a source of its own there: a look-alike that is never made is a way to look at another one.
        Set<std::pair<Info*, Info*>> apart; Set<Info*> made; for (Rec* q : defs) if (q->i->made) made.insert(ri(q->i));
        Umap<Info*, uint32_t> bit; for (size_t k = 0; k < who.size(); k++) bit[who[k]] = (uint32_t)k;
        for (Node& n : nodes) if (!n.out.empty()) {
            const uint64_t *R = recs_of(n), *N = near_of(n); Vec<uint64_t> F(wr); for (size_t k = 0; k < wr; k++) F[k] = R[k] & ~N[k];
            if (!any(F.data(), wr)) continue;
            const bool site = any(sites_of(n), ws);
            for (Info* q : n.out) { Info* o = ri(q); if (o->cell || !made.count(o)) continue; auto b = bit.find(o); if (!site && (b == bit.end() || !(R[b->second / 64] >> (b->second % 64) & 1))) continue;
                each(F.data(), wr, [&](size_t k) { Info* i = who[k]; if (i != o && apart.insert({i, o}).second && !i->cell) far.push_back({i, o}); }); }
        }
        families();
        struct Site { bool bytes = false, var_other = false, var_cell = false, unsized = false, rec = false; Set<Info*> out; };
        Vec<Site> S((size_t)nsites + 1);
        for (Node& n : nodes) if (n.bytes || n.var_other || n.var_cell || n.unsized || !n.out.empty()) each(sites_of(n), ws, [&](size_t q) {
            Site& t = S[q]; t.bytes |= n.bytes; t.var_other |= n.var_other; t.var_cell |= n.var_cell; t.unsized |= n.unsized;
            for (Info* i : n.out) { t.out.insert(ri(i)); if (!ri(i)->cell) t.rec = true; }
        });
        for (Node& n : nodes) if (n.ext) for (T t : n.fout) refuse_sig(t, "passed to a function found at run time", true, 0, true);
        auto cells_agree = [&](const Set<Info*>& C, bool must) {      // several kinds of pointer arrays in one piece of memory: one kind, or none shrinks
            Info* c0 = nullptr; bool one = true;
            for (Info* c : C) if (ri(c)->cell) { if (!c0) c0 = ri(c); else one &= same(ri(c)->ty, c0->ty); }
            if (!c0) return;
            for (Info* c : C) if (ri(c)->cell && ri(c) != c0) { if (one) { same_place(c0->ty, ri(c)->ty); join_cells(c0, c); c0 = ri(c0); } else if (must) { unknown(c, "memory used for several kinds of pointers"); unknown(c0, "memory used for several kinds of pointers"); } }
        };
        // Reasons that hold for everything in a node: collected first, given once.
        Vec<uint64_t> byt(wr, 0), oth(wr, 0), dif(wr, 0), uns(wr, 0), R(wr);
        Map<Info*, Vec<uint64_t>> kin;      // of a structure: itself and its family
        for (Node& n : nodes) {
            const uint64_t *p = recs_of(n), *N = near_of(n); const bool some = any(p, wr);
            if (!some && n.out.empty()) continue;
            Set<Info*> O; for (Info* i : n.out) O.insert(ri(i));
            if (some || n.var_cell) {
                bool c = false; for (size_t k = 0; k < wr; k++) c |= (p[k] & cells[k]) != 0;
                for (Info* o : O) c |= o->cell;
                if (c) { Set<Info*> C; for (size_t k = 0; k < wr; k++) R[k] = p[k] & cells[k]; each(R.data(), wr, [&](size_t b) { C.insert(who[b]); }); C.insert(O.begin(), O.end()); cells_agree(C, true); }
            }
            if (some) {
                if (Vec<uint64_t>* x = n.bytes ? &byt : n.out_other ? &oth : n.diff ? &dif : nullptr) for (size_t k = 0; k < wr; k++) (*x)[k] |= p[k];
                if (n.unsized) for (size_t k = 0; k < wr; k++) uns[k] |= p[k] & cells[k];
                if ((n.bytes || n.out_other) && !n.diff) for (size_t k = 0; k < wr; k++) for (uint64_t v = p[k] & cells[k]; v; v &= v - 1) { Info* i = ri(who[k * 64 + (size_t)__builtin_ctzll(v)]); refuse(deep(i->ty), "pointers to it are read as something else"); }
                for (Info* o : O) {
                    o = ri(o); bool also = false;
                    if (o->cell) { for (size_t k = 0; k < wr; k++) for (uint64_t v = p[k] & cells[k]; v; v &= v - 1) also |= ri(who[k * 64 + (size_t)__builtin_ctzll(v)]) == o; }
                    else {
                        auto& K = kin[o]; if (K.empty()) { K.assign(wr, 0); for (size_t k = 0; k < who.size(); k++) if (who[k] == o || (who[k]->fam && o->fam && fr(who[k]) == fr(o))) set(K.data(), k); }
                        for (size_t k = 0; k < wr; k++) also |= (p[k] & K[k]) != 0;
                    }
                    if (also) continue;
                    bool hit = false;
                    each(p, wr, [&](size_t k) { if (!(N[k / 64] >> (k % 64) & 1) && (partial || apart.count({who[k], o}))) return; unknown(who[k], "goes through a void * to another structure"); hit = true; });
                    if (hit) unknown(o, "comes from a void * that held another structure");
                }
            }
            const bool site = !O.empty() && any(sites_of(n), ws);
            for (Info* o : O) { o = ri(o); if (n.ext) unknown(o, "made from memory of unknown origin"); if (site) o->heap = true; if (n.arith) o->arith = true; }
        }
        each(byt.data(), wr, [&](size_t k) { unknown(who[k], "its bytes are read through a void * or char *"); });
        each(oth.data(), wr, [&](size_t k) { unknown(who[k], "goes through a void * to another type"); });
        each(dif.data(), wr, [&](size_t k) { refuse(who[k], "distances in it are taken in bytes"); });
        each(uns.data(), wr, [&](size_t k) { refuse(who[k], "filled, copied or sorted by a size that does not name the pointer"); });
        for (Site& t : S) {
            if (t.var_cell) cells_agree(t.out, true); else cells_agree(t.out, false);
            for (Info* o : t.out) {
                o = ri(o);
                if (t.bytes) unknown(o, "made from memory whose bytes are used");
                if (t.var_other) unknown(o, "made from memory that is also used as another type");
                if (t.var_cell && t.rec) unknown(o, "made from memory that is also used as another type");
                if (t.unsized && o->cell) refuse(o, "filled, copied or sorted by a size that does not name the pointer");
            }
        }
        // A total in a structure whose bytes go somewhere (a file header) is not only a number to look at.
        {
            Set<Info*> Y; each(byt.data(), wr, [&](size_t k) { Y.insert(ri(who[k])); });
            for (Rec* q : defs) if (q->i->visible) Y.insert(ri(q->i));
            for (bool ch = !kept_in.empty(); ch;) { ch = false; for (Rec* q : defs) if (Y.count(ri(q->i))) for (Field& f : q->f) if (strip(f.t)->k == REC && Y.insert(ri(inf(strip(f.t)))).second) ch = true; }
            for (Tot& t : kept_in) if (Y.count(ri(t.fr))) { t.v.sz.each([&](Info* i) { refuse(i, "its size is in a total whose bytes are used"); }); t.v.iv.each([&](int q) { if (shown.insert(q).second) todo.push_back(q); }); }
            sizes_shown();
        }
        {
            Vec<char> size(iflow.size(), 0); Vec<int> w;
            for (size_t v = 0; v < iflow.size(); v++) if (!holds[v].empty()) { size[v] = 1; w.push_back((int)v); }
            while (!w.empty()) { int v = w.back(); w.pop_back(); for (int q : iflow[(size_t)v]) if (!size[(size_t)q]) { size[(size_t)q] = 1; w.push_back(q); } }
            for (Step& t : steps) { bool ok = false; t.iv.each([&](int q) { ok |= size[(size_t)q] || partial; }); if (!ok) each(recs_of(*t.n), wr, [&](size_t k) { refuse(who[k], "stepped by a number of bytes"); }); }
        }
        for (Info* i : behind) refuse(i, "ends a structure whose end is addressed in bytes");
        for (Info* a : all_fams()) { bool h = false; for (Info* b : fams[a]) h |= b->heap; if (h) for (Info* b : fams[a]) b->heap = true; }
        for (auto& [m, h] : links) if (ri(m)->heap) ri(h)->heap = true;
        pin_opaque();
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
            if (small && r->i->no.empty() && has_ptr(f.t) && markable(r, f) && cell(strip(f.t))->want) { z.a = 4; z.s /= 2; }
            if (r->uni) mx = std::max(mx, z.s); else { o = (o + z.a - 1) / z.a * z.a + z.s; }
            al = std::max(al, z.a);
        }
        o = std::max(o, mx); return {(o + al - 1) / al * al, al};
    }
    bool markable(Rec* r, const Field& f) { (void)r; return !f.name.empty() && !f.bit && has_ptr(f.t) && cell(strip(f.t))->no.empty(); }

    // `partial`: names of structures of a shape that pays (mostly pointers, part of something linked, or perhaps so), refused or not.
    void hints(Result& R) {
        Map<Info*, Rec*> one; for (Rec* r : defs) if (!one.count(r->i)) one[r->i] = r;
        for (Rec* r : defs) if (r->uni || !r->i->no.empty()) for (Field& f : r->f) if (has_ptr(f.t)) cell(strip(f.t))->no.insert("a member of something refused");
        // Where can one come from? Out of a raw pointer, by a cast, or inside another one. If that is so in no file, none is on the heap.
        Set<Info*> born; for (Node& n : nodes) for (Info* o : n.out) born.insert(ri(o));
        for (auto& [a, b] : casts) { born.insert(a->i); born.insert(b->i); }
        for (auto& [i, r] : one) if (i->heap) born.insert(i);
        for (bool ch = true; ch;) { ch = false; for (auto& [i, r] : one) if (born.count(i)) for (Field& f : r->f) if (Info* e = inf(strip(f.t))) ch |= born.insert(e).second; }
        for (auto& [i, r] : one) {
            if (r->uni || i->name[0] == '(' || i->name.compare(0, 2, "__") == 0 || i->name.compare(0, 2, "_I") == 0) continue;
            int64_t all = 0, np = 0; for (Field& f : r->f) if (has_ptr(f.t)) { all += size(f.t, false).s; if (markable(r, f)) np += size(f.t, false).s; }
            const int64_t old = size(r, false).s; if (all * 4 <= old) continue;
            bool linked = false; Set<Info*> seen; Vec<Info*> w{i};
            while (!w.empty() && !linked) {
                Info* x = w.back(); w.pop_back(); auto d = one.find(x); if (d == one.end()) { linked = true; break; }      // not defined here: unknown
                for (Field& f : d->second->f) {
                    if (raw(strip(f.t)) && strip(f.t)->b->k == VOID) linked = true;
                    Info* q = deep(f.t); if (!q) continue; if (q == i) linked = true; if (seen.insert(q).second) w.push_back(q);
                }
            }
            if (linked) { if (i->no.empty() && np * 4 > old) R.may.push_back((born.count(i) ? "+" : "") + i->name); else R.never.push_back(i->name); }
            else R.never.push_back(i->name);           // all it leads to is known here, and not itself: nothing starts with it
        }
        std::sort(R.may.begin(), R.may.end()); std::sort(R.never.begin(), R.never.end());
    }

    void choose(Result& R) {
        Map<Info*, Rec*> one; for (Rec* r : defs) if (!one.count(r->i)) one[r->i] = r;
        Vec<std::pair<Info*, Rec*>> L;
        for (Rec* r : defs) if (one[r->i] == r && !r->uni) { bool any = false; for (Field& f : r->f) any |= has_ptr(f.t); if (any) L.push_back({r->i, r}); }
        // Only a structure that is not safe keeps its members wide, and with each the whole class. One where it does not pay is laid out anew if
        // another one needs the class small.
        auto widen = [&](Rec* r) { for (Field& f : r->f) if (has_ptr(f.t)) { Info* c = cell(strip(f.t)); if (c->no.empty()) c->no.insert("a member of " + std::string(r->uni ? "union " : "struct ") + r->i->name + ", which is refused"); } };
        for (Rec* r : defs) if (r->uni || !r->i->no.empty()) widen(r);
        for (bool ch = true; ch;) {
            ch = false; for (auto& x : infos) x.want = false;
            for (auto& [i, r] : L) {
                if (!i->no.empty() || !i->dull.empty()) { i->taken = false; continue; }
                int64_t np = 0; for (Field& f : r->f) if (markable(r, f)) np += size(f.t, false).s;
                const int64_t old = size(r, false).s;
                if (!i->heap) i->dull.insert("never allocated on the heap");
                else if (np * 4 <= old) i->dull.insert("few pointers (" + std::to_string(np) + " of " + std::to_string(old) + " bytes)");
                i->taken = i->dull.empty(); if (!i->taken) { ch = true; continue; }
                for (Field& f : r->f) if (markable(r, f)) cell(strip(f.t))->want = true;
            }
            if (ch) continue;
            for (auto& [i, r] : L) if (i->taken && size(r, true).s >= size(r, false).s) { i->taken = false; i->dull.insert("not smaller"); ch = true; }
        }
        // Worth it only for linked data: a taken structure that leads to itself through pointers that shrink.
        bool linked = false;
        for (auto& [i, r] : L) if (i->taken && !linked) {
            Set<Info*> seen; Vec<Info*> w{i};
            while (!w.empty() && !linked) {
                Info* x = w.back(); w.pop_back(); if (!one.count(x)) continue;
                for (Field& f : one[x]->f) {
                    Info* d = deep(f.t);
                    if (!d && raw(strip(f.t))) {     // void *: what the program makes of it
                        auto g = gnodes.find("M:" + x->name + "." + f.name);
                        if (g != gnodes.end()) { Node* n = root(g->second); Set<Info*> O; for (Info* o : n->out) O.insert(ri(o)); if (O.count(i) && markable(one[x], f)) linked = true; for (Info* o : O) if (seen.insert(o).second) w.push_back(o); }
                    }
                    if (!d) continue; if ((d == i || (d->fam && i->fam && fr(d) == fr(i))) && (x == i ? markable(one[x], f) : true)) linked = true; if (seen.insert(d).second) w.push_back(d); }
            }
        }
        for (auto& [i, r] : L) {
            std::string l = "struct " + i->name + ": ";
            if (i->taken && !linked) { i->taken = false; i->dull.insert("no linked data in this program"); }
            if (i->taken) {
                l += "taken, " + std::to_string(size(r, false).s) + " -> " + std::to_string(size(r, true).s) + " bytes";
                std::string k; for (Field& f : r->f) if (has_ptr(f.t) && !markable(r, f)) { const Info* c = cell(strip(f.t)); k += (k.empty() ? "" : ", ") + f.name + (c->no.empty() ? "" : ": " + *c->no.begin()); }
                if (!k.empty()) l += " (stay 8 bytes: " + k + ")";
            } else if (i->visible && !i->heap) continue;     // the C library's
            else if (i->name[0] == '(' || i->name.compare(0, 2, "__") == 0) continue;
            else { l += "not taken: "; bool c = false; for (auto* X : {&i->no, &i->dull}) for (auto& x : *X) { l += (c ? "; " : "") + x; c = true; } }
            R.report.push_back(l);
        }
        if (!linked) return;
        R.taken = true;
        // The classes to write in 4 bytes: those with a member of a taken structure, and pointer arrays on the heap.
        Set<Info*> small;
        for (Rec* r : defs) if (r->i->taken) for (Field& f : r->f) if (markable(r, f)) small.insert(cell(strip(f.t)));
        for (Info* c : small) c->want = true;
        for (auto& [at, c0] : cell_at) { Info* c = ri(c0); if (c->no.empty() && c->heap) small.insert(c); }
        Set<std::pair<int, uint32_t>> stars;
        for (Info* c : small) for (auto& at : c->at) if (stars.insert(at).second) R.edits[(size_t)at.first].push_back({at.second, 0, " __attribute__((gpucc_ptr32)) "});
        auto units = [&](T t) {
            T q = strip(t)->b; Info* d = inf(strip(q));
            if (d) { if (one.count(d) && size(one[d], true).s % 16 && (d->arith || d->embedded)) R.unit4 = true; }
            else if (q->k != FUN && scal_arith.count(q->k == PTR ? 8 : q->size)) R.unit4 = true;
        };
        for (Info* c : small) units(c->ty);
        for (Rec* r : defs) if (r->i->no.empty()) for (Field& f : r->f) if (markable(r, f) && small.count(cell(strip(f.t)))) {
            if (strip(f.t)->own && !type_is_small(r->tu, f, stars)) { std::string n(text_of(r->tu, f.sb, f.se)); R.edits[r->tu].push_back({f.sb, f.se - f.sb, "__typeof__(*(" + n + ")0) * __attribute__((gpucc_ptr32)) "}); }
        }
        // And the other way round: the type name's own `*` is written small (for an array), this member stays wide.
        for (Rec* r : defs) for (Field& f : r->f) if (T q = strip(f.t); q->k == PTR && q->own && !small.count(cell(q)) && type_is_small(r->tu, f, stars)) {
            std::string n(text_of(r->tu, f.sb, f.se)); R.edits[r->tu].push_back({f.sb, f.se - f.sb, "__typeof__(*(" + n + ")0) * "});
        }
        for (auto& e : R.edits) {            // (a member is in every share of its file: one edit)
            std::sort(e.begin(), e.end(), [](const Edit& a, const Edit& b) { return a.at != b.at ? a.at < b.at : a.del != b.del ? a.del < b.del : a.ins < b.ins; });
            e.erase(std::unique(e.begin(), e.end(), [](const Edit& a, const Edit& b) { return a.at == b.at && a.del == b.del && a.ins == b.ins; }), e.end());
        }
        R.report.push_back(std::string("form: ") + (R.unit4 ? "4-byte units (pointers into the middle of blocks)" : "16-byte units"));
    }
    // A member declared with a type name whose own `*` is written small already.
    bool type_is_small(int, const Field& f, const Set<std::pair<int, uint32_t>>& stars) { return stars.count(f.def) != 0; }
    std::string_view text_of(int t, uint32_t b, uint32_t e) { return (*all)[(size_t)t].substr(b, e - b); }
public:
    const std::vector<std::string_view>* all = nullptr;
};

inline Result select(const std::vector<std::string_view>& text, const std::vector<std::string>& names, int split = 0, bool partial = false) {
    return Program::run(text, names, split, partial);
}

} // namespace gpucc_p32
