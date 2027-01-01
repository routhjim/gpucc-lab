// The link step (docs/link-step.md): what `gpucc -c` notes in an object about how it was made, and reading that back at the link.
// Plain host C++. An object is never made worse by this: a file that is not understood is left alone.
#pragma once
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace gpucc_link {

// (of <elf.h>, whose macros clash with names in gpucc)
struct Ehdr { unsigned char ident[16]; uint16_t type, machine; uint32_t version; uint64_t entry, phoff, e_shoff; uint32_t flags; uint16_t ehsize, phentsize, phnum, e_shentsize, e_shnum, e_shstrndx; };
struct Shdr { uint32_t sh_name, sh_type; uint64_t sh_flags, sh_addr, sh_offset, sh_size; uint32_t sh_link, sh_info; uint64_t sh_addralign, sh_entsize; };
static_assert(sizeof(Ehdr) == 64 && sizeof(Shdr) == 64, "ELF64");
enum : uint32_t { T_PROGBITS = 1, T_NOBITS = 8 }; static constexpr uint64_t F_EXCLUDE = 0x80000000ull;

static constexpr const char* SECTION = ".gpucc.recipe";

inline uint64_t hash(std::string_view s) {          // FNV-1a over words: to notice that a file is another one, not against forgery
    uint64_t h = 14695981039346656037ull ^ s.size(); size_t i = 0;
    for (; i + 8 <= s.size(); i += 8) { uint64_t v; memcpy(&v, s.data() + i, 8); h = (h ^ v) * 1099511628211ull; h ^= h >> 29; }
    for (; i < s.size(); i++) h = (h ^ (unsigned char)s[i]) * 1099511628211ull;
    return h;
}
inline bool read_file(const std::string& p, std::string& out) {
    std::ifstream f(p, std::ios::binary); if (!f) return false;
    out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()); return !f.bad();
}

// Objects are passed on, in libraries too: what they say must not tell who made them and where, and must be the same for a copy of the project in
// another directory. So a path is written from the directory of the object (`../include/x.h`), gpucc's own headers as `@g/x.h`, and only
// what belongs to the system in full. If a path cannot be written like that without naming a home directory there is no recipe.
struct Place {
    std::string dir, own;                            // where the object lies; gpucc's headers; both absolute
    static std::string norm(const std::string& p) { std::string q = std::filesystem::path(p).lexically_normal().string(); while (q.size() > 1 && q.back() == '/') q.pop_back(); return q; }
    static bool below(const std::string& p, const std::string& d) { return d.size() > 1 && p.size() > d.size() && p.compare(0, d.size(), d) == 0 && p[d.size()] == '/'; }
    bool out(const std::string& path, std::string& t) const {
        const std::string a = norm(path); if (a.empty() || a[0] != '/') return false;
        if (below(a, own)) { t = "@g" + a.substr(own.size()); return true; }
        for (const char* d : {"/usr", "/opt", "/lib", "/lib64", "/nix"}) if (below(a, d)) { t = a; return true; }
        t = std::filesystem::path(a).lexically_relative(dir).string(); if (t.empty()) return false;
        size_t up = 0, at = 0; while (t.compare(at, 2, "..") == 0 && (t.size() == at + 2 || t[at + 2] == '/')) { up++; at = std::min(t.size(), at + 3); }
        size_t deep = 0; for (char c : dir) deep += c == '/';                                        // parts of `dir`
        const size_t common = deep > up ? deep - up : 0; const std::string top = dir.substr(1, dir.find('/', 1) == dir.npos ? dir.npos : dir.find('/', 1) - 1);
        return common >= (top == "home" || top == "Users" ? 2u : 1u);                                // else it goes down again from / or /home
    }
    std::string in(const std::string& t) const { return t.compare(0, 3, "@g/") == 0 ? own + t.substr(2) : t[0] == '/' ? t : norm(dir + "/" + t); }
    // An argument: as it is if it names nothing private. Options with an absolute path keep it absolute, `\1` stands before the part that is a path.
    bool arg_out(const std::string& a, bool path, const std::string& home, std::string& t) const {
        size_t k = path ? 0 : a.npos; if (!path) for (const char* o : {"-I", "-isystem", "-iquote", "-include", "-idirafter"}) if (a.compare(0, strlen(o), o) == 0 && a.size() > strlen(o) && a[strlen(o)] == '/') k = strlen(o);
        if (k != a.npos && k < a.size() && a[k] == '/') { std::string q; if (!out(a.substr(k), q)) return false; t = a.substr(0, k) + '\1' + q; return true; }
        t = a; return (home.size() < 2 || a.find(home) == a.npos) && a.find("/home/") == a.npos && a.find("/Users/") == a.npos && a.find("-prefix-map=") == a.npos && (dir.size() < 2 || a.find(dir) == a.npos) && a.find('\1') == a.npos;
    }
    std::string arg_in(const std::string& t) const { const size_t k = t.find('\1'); return k == t.npos ? t : t.substr(0, k) + in(t.substr(k + 1)); }
};

struct Recipe {
    std::string version, dir, src; std::vector<std::string> opts; std::vector<std::string> files;      // files: sorted
    std::vector<std::string> may, never; std::string stop;      // structures small pointers could take as far as this file shows (`+`: it may allocate them), and those that cannot; why the file ends it
    uint64_t sum = 0;                                // of all files: names, sizes, contents
    std::string text() const {                      // one item per line, its value to the end of the line, closed by `end`; no name with a line break gets in
        std::ostringstream o; o << "gpucc-recipe 1\nversion " << version << "\ndir " << dir << "\nsrc " << src << "\n";
        for (auto& x : opts) o << "opt " << x << "\n";
        for (auto& x : may) o << "may " << x << "\n"; for (auto& x : never) o << "never " << x << "\n"; if (!stop.empty()) o << "stop " << stop << "\n";
        const std::string* last = nullptr;           // (a name as the number of letters it shares with the one before, and the rest: most objects read a hundred headers)
        for (auto& f : files) { size_t k = 0; if (last) while (k < f.size() && k < last->size() && f[k] == (*last)[k]) k++; o << k << " " << f.substr(k) << "\n"; last = &f; }
        o << "sum " << std::hex << sum << "\nend\n"; return o.str();
    }
    bool sound() const {
        auto ok = [](const std::string& s) { return s.find('\n') == s.npos && s.find('\0') == s.npos; };
        bool r = ok(version) && ok(dir) && ok(src); for (auto& x : opts) r &= ok(x); for (auto* L : {&may, &never}) for (auto& x : *L) r &= ok(x) && !x.empty(); for (auto& f : files) r &= ok(f) && !f.empty(); return r;
    }
    static bool parse(std::string_view t, Recipe& r) {
        size_t at = 0; bool first = true, done = false, summed = false;
        while (at < t.size() && !done) {
            const size_t e = t.find('\n', at); if (e == t.npos) return false;
            const std::string l(t.substr(at, e - at)); at = e + 1;
            if (first) { if (l != "gpucc-recipe 1") return false; first = false; continue; }
            const size_t s = l.find(' '); const std::string k = l.substr(0, s), v = s == l.npos ? "" : l.substr(s + 1);
            if (k == "version") r.version = v; else if (k == "dir") r.dir = v; else if (k == "src") r.src = v; else if (k == "opt") r.opts.push_back(v); else if (k == "may") r.may.push_back(v); else if (k == "never") r.never.push_back(v); else if (k == "stop") r.stop = v;
            else if (!k.empty() && k.find_first_not_of("0123456789") == k.npos) {
                const size_t n = strtoull(k.c_str(), nullptr, 10); if (n > (r.files.empty() ? 0 : r.files.back().size())) return false;
                r.files.push_back((n ? r.files.back().substr(0, n) : std::string()) + v);
            } else if (k == "sum") { r.sum = strtoull(v.c_str(), nullptr, 16); summed = true;
            } else if (k == "end") done = true; else return false;
        }
        return done && summed && at == t.size() && !r.src.empty();       // (two recipes one after the other, from `ld -r`, are none)
    }
    // The check sum of the files as they are now. `seen`: files read before, by other recipes. False: one cannot be read.
    bool measure(const Place& at, std::map<std::string, uint64_t>& seen, uint64_t& out, std::string& why) const {
        std::string all;
        for (auto& f : files) {
            const std::string p = at.in(f); auto it = seen.find(p);
            if (it == seen.end()) { std::string c; if (!read_file(p, c)) { why = p + " cannot be read"; return false; } it = seen.emplace(p, hash(c)).first; }
            all += f; all += '\0'; all.append((const char*)&it->second, 8);      // (the hash has the size in it)
        }
        out = hash(all); return true;
    }
    bool current(const Place& at, std::map<std::string, uint64_t>& seen, std::string& why) const {
        uint64_t now = 0; if (!measure(at, seen, now, why)) return false;
        if (now != sum) why = "a file that " + src + " was made from has changed";
        return now == sum;
    }
};

// Can anything be taken in a program of these files? No: surely not. Yes: perhaps. A structure must be possible in every file that has it, and one must allocate it.
inline bool born(const std::vector<Recipe>& rs) { for (auto& r : rs) for (auto& x : r.may) if (x[0] == '+') return true; return false; }
inline bool can_gain(const std::vector<Recipe>& rs) {
    std::set<std::string> never, may; for (auto& r : rs) { never.insert(r.never.begin(), r.never.end()); for (auto& x : r.may) if (x[0] == '+') may.insert(x.substr(1)); }
    for (auto& x : may) if (!never.count(x)) return true;
    return false;
}

// The sections of a 64-bit little-endian relocatable object, or false.
inline bool object(std::string_view o, Ehdr& h, std::vector<Shdr>& S) {
    if (o.size() < sizeof h) return false;
    memcpy(&h, o.data(), sizeof h);
    if (memcmp(h.ident, "\177ELF\2\1", 6) || h.type != 1 || h.e_shentsize != sizeof(Shdr)) return false;
    if (h.e_shnum == 0 || h.e_shstrndx >= h.e_shnum || h.e_shoff > o.size() || (o.size() - h.e_shoff) / sizeof(Shdr) < h.e_shnum) return false;
    S.resize(h.e_shnum); memcpy(S.data(), o.data() + h.e_shoff, h.e_shnum * sizeof(Shdr));
    for (auto& s : S) if (s.sh_type != T_NOBITS && (s.sh_offset > o.size() || s.sh_size > o.size() - s.sh_offset)) return false;
    return true;
}
inline std::string_view section_name(std::string_view o, const Ehdr& h, const std::vector<Shdr>& S, size_t i) {
    const Shdr& n = S[h.e_shstrndx]; if (S[i].sh_name >= n.sh_size) return {};
    const char* p = o.data() + n.sh_offset + S[i].sh_name; return {p, strnlen(p, n.sh_size - S[i].sh_name)};
}
// Puts a section behind everything else: the linker leaves it out of what it makes, ar and strip keep it.
inline bool add_section(std::string& o, const std::string& name, std::string_view data) {
    Ehdr h; std::vector<Shdr> S; if (!object(o, h, S) || h.e_shnum >= 0xff00 - 1) return false;
    for (size_t i = 1; i < S.size(); i++) if (section_name(o, h, S, i) == name) return false;
    Shdr& n = S[h.e_shstrndx]; std::string names = o.substr(n.sh_offset, n.sh_size);
    Shdr x{}; x.sh_name = (uint32_t)names.size(); x.sh_type = T_PROGBITS; x.sh_flags = F_EXCLUDE; x.sh_addralign = 1;
    names += name; names += '\0';
    x.sh_offset = o.size(); x.sh_size = data.size(); o.append(data);
    n.sh_offset = o.size(); n.sh_size = names.size(); o += names;
    o.resize((o.size() + 7) & ~(size_t)7, '\0');
    S.push_back(x); h.e_shoff = o.size(); h.e_shnum++;
    o.append((const char*)S.data(), S.size() * sizeof(Shdr)); memcpy(&o[0], &h, sizeof h);
    return true;
}
// The recipe of one object. False: it has none, or none that can be used.
inline bool recipe_of(std::string_view o, Recipe& r) {
    Ehdr h; std::vector<Shdr> S; if (!object(o, h, S)) return false;
    for (size_t i = 1; i < S.size(); i++) if (S[i].sh_type == T_PROGBITS && section_name(o, h, S, i) == SECTION) return Recipe::parse(o.substr(S[i].sh_offset, S[i].sh_size), r);
    return false;
}
// The members of an archive, with their names. False: not one (a thin archive is not read).
inline bool members(std::string_view a, std::vector<std::pair<std::string, std::string_view>>& out) {
    if (a.substr(0, 8) != "!<arch>\n") return false;
    std::string_view longn; size_t at = 8;
    while (at + 60 <= a.size()) {
        const std::string_view h = a.substr(at, 60); if (h.substr(58) != "`\n") return false;
        const size_t n = strtoull(std::string(h.substr(48, 10)).c_str(), nullptr, 10); at += 60; if (n > a.size() - at) return false;
        const std::string_view d = a.substr(at, n); at += n + (n & 1);
        std::string name(h.substr(0, 16)); while (!name.empty() && name.back() == ' ') name.pop_back();
        if (name == "/" || name == "/SYM64/") continue;
        if (name == "//") { longn = d; continue; }
        if (name[0] == '/') { const size_t o = strtoull(name.c_str() + 1, nullptr, 10); if (o >= longn.size()) return false; name = std::string(longn.substr(o, longn.find("/\n", o) - o)); }
        else if (name.back() == '/') name.pop_back();
        out.push_back({name, d});
    }
    return true;
}

} // namespace gpucc_link
