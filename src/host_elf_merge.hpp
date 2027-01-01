#pragma once
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>
#include <unordered_map>
#include <algorithm>

// ============================================================
// Fast In-Memory ELF64 Relocatable Object (.o) Merger
// Merges A (GPU-compiled ELF64 .o containing all pure-C functions,
// .rodata, .data, .bss, custom data sections) + B (Mini-GAS .o
// containing ONLY the ~8% FJ_HAS_ASM inline-asm functions &
// .altinstructions/__ex_table sections) into a single valid ELF64 .o!
// ============================================================

namespace host_elf {

#pragma pack(push, 1)
struct Elf64_Ehdr {
    uint8_t  e_ident[16];
    uint16_t e_type;
    uint16_t e_machine;
    uint32_t e_version;
    uint64_t e_entry;
    uint64_t e_phoff;
    uint64_t e_shoff;
    uint32_t e_flags;
    uint16_t e_ehsize;
    uint16_t e_phentsize;
    uint16_t e_phnum;
    uint16_t e_shentsize;
    uint16_t e_shnum;
    uint16_t e_shstrndx;
};

struct Elf64_Shdr {
    uint32_t sh_name;
    uint32_t sh_type;
    uint64_t sh_flags;
    uint64_t sh_addr;
    uint64_t sh_offset;
    uint64_t sh_size;
    uint32_t sh_link;
    uint32_t sh_info;
    uint64_t sh_addralign;
    uint64_t sh_entsize;
};

struct Elf64_Sym {
    uint32_t st_name;
    uint8_t  st_info;
    uint8_t  st_other;
    uint16_t st_shndx;
    uint64_t st_value;
    uint64_t st_size;
};

struct Elf64_Rela {
    uint64_t r_offset;
    uint64_t r_info;
    int64_t  r_addend;
};
#pragma pack(pop)

static constexpr uint32_t M_SHT_NULL     = 0;
static constexpr uint32_t M_SHT_PROGBITS = 1;
static constexpr uint32_t M_SHT_SYMTAB   = 2;
static constexpr uint32_t M_SHT_STRTAB   = 3;
static constexpr uint32_t M_SHT_RELA     = 4;
static constexpr uint32_t M_SHT_NOBITS   = 8;
static constexpr uint64_t M_SHF_WRITE     = 0x1;
static constexpr uint64_t M_SHF_ALLOC     = 0x2;
static constexpr uint64_t M_SHF_EXECINSTR = 0x4;
static constexpr uint64_t M_SHF_INFO_LINK = 0x40;
static constexpr uint16_t M_SHN_UNDEF     = 0;
static constexpr uint16_t M_SHN_LORESERVE = 0xff00;
static constexpr uint8_t  M_STB_LOCAL   = 0;
static constexpr uint8_t  M_STB_GLOBAL  = 1;
static constexpr uint8_t  M_STB_WEAK    = 2;
static constexpr uint8_t  M_STT_SECTION = 3;

struct ParsedElf {
    const uint8_t* buf = nullptr;
    size_t sz = 0;
    const Elf64_Ehdr* eh = nullptr;
    const Elf64_Shdr* sh = nullptr;
    uint32_t nsh = 0;
    const char* shstr = nullptr;
    size_t shstr_sz = 0;
    int symtab_idx = -1;
    const Elf64_Sym* syms = nullptr;
    uint32_t nsyms = 0;
    const char* strtab = nullptr;
    size_t strtab_sz = 0;

    bool parse(const uint8_t* data, size_t len) {
        buf = data; sz = len;
        if (len < sizeof(Elf64_Ehdr)) return false;
        eh = reinterpret_cast<const Elf64_Ehdr*>(data);
        if (eh->e_ident[0] != 0x7f || eh->e_ident[1] != 'E' || eh->e_ident[2] != 'L' || eh->e_ident[3] != 'F') return false;
        if (eh->e_shoff == 0 || eh->e_shoff + (size_t)eh->e_shnum * sizeof(Elf64_Shdr) > len) return false;
        sh = reinterpret_cast<const Elf64_Shdr*>(data + eh->e_shoff);
        nsh = eh->e_shnum;
        if (eh->e_shstrndx >= nsh) return false;
        shstr = reinterpret_cast<const char*>(data + sh[eh->e_shstrndx].sh_offset);
        shstr_sz = (size_t)sh[eh->e_shstrndx].sh_size;
        for (uint32_t i = 0; i < nsh; i++) {
            if (sh[i].sh_type == M_SHT_SYMTAB) {
                symtab_idx = (int)i;
                syms = reinterpret_cast<const Elf64_Sym*>(data + sh[i].sh_offset);
                nsyms = (uint32_t)(sh[i].sh_size / sizeof(Elf64_Sym));
                if (sh[i].sh_link < nsh) {
                    strtab = reinterpret_cast<const char*>(data + sh[sh[i].sh_link].sh_offset);
                    strtab_sz = (size_t)sh[sh[i].sh_link].sh_size;
                }
                break;
            }
        }
        if (symtab_idx < 0) { strtab = ""; return true; }       // (the assembler writes none for a text without any symbol)
        return strtab != nullptr;
    }

    const char* sec_name(uint32_t i) const {
        if (i >= nsh || sh[i].sh_name >= shstr_sz) return "";
        return shstr + sh[i].sh_name;
    }
    const char* sym_name(uint32_t i) const {
        if (i >= nsyms || syms[i].st_name >= strtab_sz) return "";
        return strtab + syms[i].st_name;
    }
};

struct MergedSec {
    std::string_view name;
    uint32_t sh_type = 0;
    uint64_t sh_flags = 0;
    uint64_t sh_addralign = 1;
    uint64_t sh_entsize = 0;
    uint64_t nobits_size = 0;
    // Zero-copy section slices from A and B (eliminates ~60MB double-memcpy across 457 TUs!)
    const uint8_t* a_ptr = nullptr;
    size_t         a_len = 0;
    size_t         b_pad = 0;
    const uint8_t* b_ptr = nullptr;
    size_t         b_len = 0;
    std::vector<Elf64_Rela> relas;

    size_t total_data_size() const { return a_len + b_pad + b_len; }
};

// Zero-node-alloc flat open-addressing hash map: string_view -> uint32_t (4x faster than std::unordered_map!)
struct FlatSvU32Map {
    struct Slot {
        uint64_t h;
        const char* p;
        uint32_t len;
        uint32_t val;
    };
    std::vector<Slot> tab;
    uint32_t mask = 0;

    static inline uint64_t hash_sv(std::string_view s) {
        uint64_t h = 14695981039346656037ULL;
        for (size_t i = 0; i < s.size(); i++) {
            h ^= (uint8_t)s[i];
            h *= 1099511628211ULL;
        }
        return h ? h : 1ULL;
    }

    void init(size_t expected) {
        uint32_t cap = 32;
        size_t need = expected * 2 + 8;
        while (cap < need) cap <<= 1;
        tab.assign(cap, Slot{0, nullptr, 0, 0});
        mask = cap - 1;
    }

    inline bool find(std::string_view s, uint32_t& out) const {
        uint64_t h = hash_sv(s);
        uint32_t idx = (uint32_t)h & mask;
        while (true) {
            const Slot& sl = tab[idx];
            if (sl.h == 0) return false;
            if (sl.h == h && sl.len == s.size() && memcmp(sl.p, s.data(), sl.len) == 0) {
                out = sl.val;
                return true;
            }
            idx = (idx + 1) & mask;
        }
    }

    inline void set(std::string_view s, uint32_t v) {
        uint64_t h = hash_sv(s);
        uint32_t idx = (uint32_t)h & mask;
        while (true) {
            Slot& sl = tab[idx];
            if (sl.h == 0) {
                sl.h = h; sl.p = s.data(); sl.len = (uint32_t)s.size(); sl.val = v;
                return;
            }
            if (sl.h == h && sl.len == s.size() && memcmp(sl.p, s.data(), sl.len) == 0) {
                sl.val = v;
                return;
            }
            idx = (idx + 1) & mask;
        }
    }
};

static inline uint64_t align_up64(uint64_t v, uint64_t al) {
    if (al <= 1) return v;
    return (v + al - 1) & ~(al - 1);
}

// `.symver f, f@@VERS_1`: the assembler wants f in its own text, where only the file's asm statements are. So these lines are taken out of it and done
// here, on the finished object, as the assembler does: a defined f gets a second name, an undefined one is renamed.
struct SymVer { std::string name, as; };
static inline std::vector<SymVer> take_symvers(std::string& gas) {
    std::vector<SymVer> v; size_t at = 0;
    while ((at = gas.find(".symver", at)) != std::string::npos) {
        size_t b = at; while (b > 0 && (gas[b - 1] == ' ' || gas[b - 1] == '\t')) b--;
        const bool starts = b == 0 || gas[b - 1] == '\n' || gas[b - 1] == ';';
        size_t e = gas.find_first_of("\n;#", at); if (e == std::string::npos) e = gas.size();
        if (!starts || at + 7 >= gas.size() || (gas[at + 7] != ' ' && gas[at + 7] != '\t')) { at = e; continue; }
        std::string f[3]; int n = 0; for (size_t k = at + 7; k < e && n < 3; k++) { const char c = gas[k]; if (c == ',') n++; else if (c != ' ' && c != '\t' && c != '\r') f[n].push_back(c); }
        if (f[0].empty() || f[1].find('@') == std::string::npos || n > 1) { at = e; continue; }      // (with a third operand: left to the assembler)
        v.push_back({f[0], f[1]}); for (size_t k = at; k < e; k++) gas[k] = ' ';
        at = e;
    }
    return v;
}
static inline bool add_symvers(std::vector<uint8_t>& o, const std::vector<SymVer>& v) {
    if (v.empty()) return true;
    ParsedElf E; if (!E.parse(o.data(), o.size())) return false;
    uint32_t st = 0; for (uint32_t i = 1; i < E.nsh; i++) if (E.sh[i].sh_type == M_SHT_SYMTAB) st = i;
    if (!st || E.sh[st].sh_link >= E.nsh) return false;
    const Elf64_Shdr sy = E.sh[st], sr = E.sh[sy.sh_link];
    std::vector<Elf64_Sym> S(E.syms, E.syms + E.nsyms); std::string T((const char*)o.data() + sr.sh_offset, sr.sh_size);
    for (const SymVer& w : v) {
        const size_t a = w.as.find('@'); const bool three = w.as.compare(a, 3, "@@@") == 0;
        for (size_t i = 1; i < S.size(); i++) {
            if (w.name != T.c_str() + S[i].st_name || (S[i].st_info >> 4) == M_STB_LOCAL) continue;
            const bool def = S[i].st_shndx != M_SHN_UNDEF; std::string as = w.as; if (three) as.erase(a, def ? 1 : 2);
            if (!def && as.compare(a, 2, "@@") == 0) { fprintf(stderr, "gpucc: error: .symver %s, %s: a default version of something that is not defined here\n", w.name.c_str(), w.as.c_str()); return false; }
            Elf64_Sym n = S[i]; n.st_name = (uint32_t)T.size(); T += as; T.push_back('\0');
            if (def && !three) S.push_back(n); else S[i] = n;
            break;
        }
    }
    auto put = [&](uint32_t sec, const void* p, size_t n) {
        while (o.size() & 7) o.push_back(0);
        Elf64_Ehdr h; memcpy(&h, o.data(), sizeof h); Elf64_Shdr x; memcpy(&x, o.data() + h.e_shoff + sec * sizeof x, sizeof x);
        x.sh_offset = o.size(); x.sh_size = n; memcpy(o.data() + h.e_shoff + sec * sizeof x, &x, sizeof x);
        o.insert(o.end(), (const uint8_t*)p, (const uint8_t*)p + n);
    };
    const uint32_t str = sy.sh_link; put(st, S.data(), S.size() * sizeof(Elf64_Sym)); put(str, T.data(), T.size());
    return true;
}

static inline bool merge_elf64_objs(
    const uint8_t* a_buf, size_t a_sz,
    const uint8_t* b_buf, size_t b_sz,
    std::vector<uint8_t>& out)
{
    ParsedElf A, B;
    if (!A.parse(a_buf, a_sz) || !B.parse(b_buf, b_sz)) return false;

    std::vector<MergedSec> msecs;
    msecs.reserve(A.nsh + B.nsh);
    // Index 0 = SHT_NULL placeholder
    msecs.push_back(MergedSec{});

    auto is_meta_sec = [](const Elf64_Shdr& s, const char* nm) -> bool {
        if (s.sh_type == M_SHT_NULL || s.sh_type == M_SHT_SYMTAB ||
            s.sh_type == M_SHT_STRTAB || s.sh_type == M_SHT_RELA) return true;
        if (strcmp(nm, ".note.GNU-stack") == 0) return true;
        return false;
    };

    std::vector<uint32_t> map_sec_A(A.nsh, 0);
    std::vector<uint32_t> map_sec_B(B.nsh, 0);
    std::vector<uint64_t> b_delta(B.nsh, 0);

    // Track standard section merged indices for __gpucc_rodata / __gpucc_data / __gpucc_bss
    uint32_t msec_rodata = 0, msec_data = 0, msec_bss = 0;

    // 1. Copy all content sections from A
    for (uint32_t i = 1; i < A.nsh; i++) {
        const char* nm = A.sec_name(i);
        if (is_meta_sec(A.sh[i], nm)) continue;
        uint32_t midx = (uint32_t)msecs.size();
        MergedSec ms;
        ms.name = nm;
        ms.sh_type = A.sh[i].sh_type;
        ms.sh_flags = A.sh[i].sh_flags;
        ms.sh_addralign = A.sh[i].sh_addralign ? A.sh[i].sh_addralign : 1;
        ms.sh_entsize = A.sh[i].sh_entsize;
        if (ms.sh_type == M_SHT_NOBITS) {
            ms.nobits_size = A.sh[i].sh_size;
        } else if (A.sh[i].sh_size > 0) {
            ms.a_ptr = A.buf + A.sh[i].sh_offset;
            ms.a_len = (size_t)A.sh[i].sh_size;
        }
        msecs.push_back(std::move(ms));
        map_sec_A[i] = midx;
        if (strcmp(nm, ".rodata") == 0) msec_rodata = midx;
        else if (strcmp(nm, ".data") == 0) msec_data = midx;
        else if (strcmp(nm, ".bss") == 0) msec_bss = midx;
    }

    // 2. Merge or append content sections from B
    for (uint32_t i = 1; i < B.nsh; i++) {
        const char* nm = B.sec_name(i);
        if (is_meta_sec(B.sh[i], nm)) continue;
        // Skip empty standard sections from B that didn't emit anything
        if (B.sh[i].sh_size == 0 && (strcmp(nm, ".data") == 0 || strcmp(nm, ".bss") == 0)) {
            if (strcmp(nm, ".data") == 0 && msec_data) { map_sec_B[i] = msec_data; b_delta[i] = msecs[msec_data].total_data_size(); continue; }
            if (strcmp(nm, ".bss") == 0 && msec_bss)   { map_sec_B[i] = msec_bss;  b_delta[i] = msecs[msec_bss].nobits_size; continue; }
        }
        uint32_t found = 0;
        for (uint32_t m = 1; m < msecs.size(); m++) {
            if (msecs[m].name == nm && msecs[m].sh_type == B.sh[i].sh_type) {
                found = m;
                break;
            }
        }
        if (found != 0) {
            MergedSec& ms = msecs[found];
            uint64_t bal = B.sh[i].sh_addralign ? B.sh[i].sh_addralign : 1;
            if ((ms.sh_flags & M_SHF_EXECINSTR) && bal < 16) bal = 16;
            if (bal > ms.sh_addralign) ms.sh_addralign = bal;
            ms.sh_flags |= B.sh[i].sh_flags;
            if (ms.sh_type == M_SHT_NOBITS) {
                uint64_t off = align_up64(ms.nobits_size, bal);
                b_delta[i] = off;
                ms.nobits_size = off + B.sh[i].sh_size;
            } else {
                uint64_t off = align_up64(ms.a_len, bal);
                b_delta[i] = off;
                ms.b_pad = (size_t)(off - ms.a_len);
                if (B.sh[i].sh_size > 0) {
                    ms.b_ptr = B.buf + B.sh[i].sh_offset;
                    ms.b_len = (size_t)B.sh[i].sh_size;
                }
            }
            map_sec_B[i] = found;
        } else {
            uint32_t midx = (uint32_t)msecs.size();
            MergedSec ms;
            ms.name = nm;
            ms.sh_type = B.sh[i].sh_type;
            ms.sh_flags = B.sh[i].sh_flags;
            ms.sh_addralign = B.sh[i].sh_addralign ? B.sh[i].sh_addralign : 1;
            ms.sh_entsize = B.sh[i].sh_entsize;
            if (ms.sh_type == M_SHT_NOBITS) {
                ms.nobits_size = B.sh[i].sh_size;
            } else if (B.sh[i].sh_size > 0) {
                ms.b_ptr = B.buf + B.sh[i].sh_offset;
                ms.b_len = (size_t)B.sh[i].sh_size;
            }
            msecs.push_back(std::move(ms));
            map_sec_B[i] = midx;
            b_delta[i] = 0;
        }
    }

    uint32_t num_content_secs = (uint32_t)msecs.size() - 1; // indices 1..num_content_secs

    // 3. Build unified symbol table:
    //    [0] = STN_UNDEF
    //    [1..num_content_secs] = STT_SECTION symbols for msecs[1..num_content_secs]
    //    then all STB_LOCAL symbols
    //    then all STB_GLOBAL / STB_WEAK symbols
    struct OutSym {
        std::string_view name;
        uint8_t  bind;
        uint8_t  type;
        uint8_t  other;
        uint16_t shndx;
        uint64_t value;
        uint64_t size;
    };
    std::vector<OutSym> locals;
    std::vector<OutSym> globals;
    locals.reserve(A.nsyms + B.nsyms);
    globals.reserve(A.nsyms + B.nsyms);

    // Index B defined non-section non-.L symbols by name (flat open-addressing map — ZERO malloc per sym!)
    FlatSvU32Map b_def_by_name;
    b_def_by_name.init(B.nsyms);
    for (uint32_t i = 1; i < B.nsyms; i++) {
        const Elf64_Sym& s = B.syms[i];
        uint8_t stt = s.st_info & 0xf;
        if (stt == M_STT_SECTION || s.st_shndx == M_SHN_UNDEF) continue;
        const char* nm = B.sym_name(i);
        if (!nm[0] || (nm[0] == '.' && nm[1] == 'L')) continue;
        b_def_by_name.set(std::string_view(nm), i);
    }

    // Remap arrays: store (is_global_flag, index_within_locals_or_globals) or direct section sym!
    // Encoding:
    //   0             => STN_UNDEF
    //   1..num_csecs  => STT_SECTION(k)
    //   (1u<<30)|idx  => locals[idx]
    //   (2u<<30)|idx  => globals[idx]
    auto enc_loc = [](uint32_t idx) -> uint32_t { return (1u << 30) | idx; };
    auto enc_glb = [](uint32_t idx) -> uint32_t { return (2u << 30) | idx; };

    std::vector<uint32_t> a_sym_tag(A.nsyms, 0);
    std::vector<uint32_t> b_sym_tag(B.nsyms, 0);
    std::vector<int64_t>  b_sym_addend_delta(B.nsyms, 0);

    FlatSvU32Map a_def_tag;   // name -> tag (for B SHN_UNDEF resolution)
    FlatSvU32Map ext_sym_tag; // name -> tag (dedup external SHN_UNDEF)
    a_def_tag.init(A.nsyms);
    ext_sym_tag.init(A.nsyms + B.nsyms);

    std::vector<uint8_t> b_def_emitted(B.nsyms, 0);

    // 3a. Process all A symbols
    for (uint32_t i = 1; i < A.nsyms; i++) {
        const Elf64_Sym& s = A.syms[i];
        uint8_t bind = s.st_info >> 4;
        uint8_t stt  = s.st_info & 0xf;
        if (stt == M_STT_SECTION) {
            if (s.st_shndx < A.nsh && map_sec_A[s.st_shndx] != 0) {
                a_sym_tag[i] = map_sec_A[s.st_shndx];
            }
            continue;
        }
        const char* nm = A.sym_name(i);
        std::string_view nsv(nm);
        if (s.st_shndx != M_SHN_UNDEF) {
            // Defined in A
            uint16_t msh = (s.st_shndx >= M_SHN_LORESERVE) ? s.st_shndx : (uint16_t)map_sec_A[s.st_shndx];
            OutSym os{nsv, bind, stt, s.st_other, msh, s.st_value, s.st_size};
            uint32_t tag;
            if (bind == M_STB_LOCAL) { tag = enc_loc((uint32_t)locals.size()); locals.push_back(os); }
            else                     { tag = enc_glb((uint32_t)globals.size()); globals.push_back(os); }
            a_sym_tag[i] = tag;
            if (!nsv.empty()) a_def_tag.set(nsv, tag);
        } else {
            // SHN_UNDEF in A -> check if defined in B!
            uint32_t bi = 0;
            if (!nsv.empty() && b_def_by_name.find(nsv, bi)) {
                if (b_def_emitted[bi]) {
                    a_sym_tag[i] = b_sym_tag[bi];
                } else {
                    const Elf64_Sym& bs = B.syms[bi];
                    uint8_t bbind = bs.st_info >> 4;
                    uint8_t bstt  = bs.st_info & 0xf;
                    uint16_t msh = (bs.st_shndx >= M_SHN_LORESERVE) ? bs.st_shndx : (uint16_t)map_sec_B[bs.st_shndx];
                    uint64_t val = bs.st_value + ((bs.st_shndx < B.nsh) ? b_delta[bs.st_shndx] : 0ULL);
                    OutSym os{nsv, bbind, bstt, bs.st_other ? bs.st_other : s.st_other, msh, val, bs.st_size};      // (the visibility is known in A)
                    uint32_t tag;
                    if (bbind == M_STB_LOCAL) { tag = enc_loc((uint32_t)locals.size()); locals.push_back(os); }
                    else                      { tag = enc_glb((uint32_t)globals.size()); globals.push_back(os); }
                    a_sym_tag[i] = tag;
                    b_sym_tag[bi] = tag;
                    b_def_emitted[bi] = 1;
                }
            } else {
                // External undefined symbol
                uint32_t etag = 0;
                if (!nsv.empty() && ext_sym_tag.find(nsv, etag)) {
                    a_sym_tag[i] = etag;
                } else {
                    // External SHN_UNDEF must be STB_GLOBAL/STB_WEAK (never STB_LOCAL!)
                    uint8_t ebind = (bind == M_STB_WEAK) ? M_STB_WEAK : M_STB_GLOBAL;
                    OutSym os{nsv, ebind, (uint8_t)(stt == 6 ? 6 : 0), s.st_other, M_SHN_UNDEF, 0, 0};      // (6: STT_TLS)
                    uint32_t tag = enc_glb((uint32_t)globals.size());
                    globals.push_back(os);
                    a_sym_tag[i] = tag;
                    if (!nsv.empty()) ext_sym_tag.set(nsv, tag);
                }
            }
        }
    }

    // 3b. Process all B symbols
    for (uint32_t i = 1; i < B.nsyms; i++) {
        if (b_def_emitted[i]) continue;
        const Elf64_Sym& bs = B.syms[i];
        uint8_t bbind = bs.st_info >> 4;
        uint8_t bstt  = bs.st_info & 0xf;
        if (bstt == M_STT_SECTION) {
            if (bs.st_shndx < B.nsh && map_sec_B[bs.st_shndx] != 0) {
                b_sym_tag[i] = map_sec_B[bs.st_shndx];
                b_sym_addend_delta[i] = (int64_t)b_delta[bs.st_shndx];
            }
            continue;
        }
        const char* nm = B.sym_name(i);
        std::string_view nsv(nm);
        // Special Mini-GAS section-base symbols -> redirect to merged section symbol!
        if (bs.st_shndx == M_SHN_UNDEF) {
            if (nsv == "__gpucc_rodata" && msec_rodata) { b_sym_tag[i] = msec_rodata; continue; }
            if (nsv == "__gpucc_data"   && msec_data)   { b_sym_tag[i] = msec_data;   continue; }
            if (nsv == "__gpucc_bss"    && msec_bss)    { b_sym_tag[i] = msec_bss;    continue; }
            // Resolve against A's defined symbols FIRST (handles static vars/funcs & fn$L$N!)
            uint32_t ftag = 0;
            if (!nsv.empty() && a_def_tag.find(nsv, ftag)) {
                b_sym_tag[i] = ftag;
                continue;
            }
            if (!nsv.empty() && ext_sym_tag.find(nsv, ftag)) {
                b_sym_tag[i] = ftag;
                continue;
            }
            uint8_t ebind = (bbind == M_STB_WEAK) ? M_STB_WEAK : M_STB_GLOBAL;
            OutSym os{nsv, ebind, (uint8_t)(bstt == 6 ? 6 : 0), bs.st_other, M_SHN_UNDEF, 0, 0};
            uint32_t tag = enc_glb((uint32_t)globals.size());
            globals.push_back(os);
            b_sym_tag[i] = tag;
            if (!nsv.empty()) ext_sym_tag.set(nsv, tag);
        } else {
            // Defined in B (not yet emitted via A upgrade — e.g. .L* local labels, or symbols only in B)
            uint16_t msh = (bs.st_shndx >= M_SHN_LORESERVE) ? bs.st_shndx : (uint16_t)map_sec_B[bs.st_shndx];
            uint64_t val = bs.st_value + ((bs.st_shndx < B.nsh) ? b_delta[bs.st_shndx] : 0ULL);
            OutSym os{nsv, bbind, bstt, bs.st_other, msh, val, bs.st_size};
            uint32_t tag;
            if (bbind == M_STB_LOCAL) { tag = enc_loc((uint32_t)locals.size()); locals.push_back(os); }
            else                      { tag = enc_glb((uint32_t)globals.size()); globals.push_back(os); }
            b_sym_tag[i] = tag;
            b_def_emitted[i] = 1;
        }
    }

    // Resolve final ELF symbol indices
    uint32_t local_base  = 1 + num_content_secs;
    uint32_t first_global = local_base + (uint32_t)locals.size();
    uint32_t total_syms   = first_global + (uint32_t)globals.size();

    auto resolve_tag = [&](uint32_t tag) -> uint32_t {
        uint32_t kind = tag >> 30;
        uint32_t idx  = tag & 0x3FFFFFFFu;
        if (kind == 0) return idx;
        if (kind == 1) return local_base + idx;
        return first_global + idx;
    };

    // 4. Merge relocations from A and B
    for (uint32_t i = 1; i < A.nsh; i++) {
        if (A.sh[i].sh_type != M_SHT_RELA) continue;
        uint32_t target_a = A.sh[i].sh_info;
        if (target_a >= A.nsh || map_sec_A[target_a] == 0) continue;
        MergedSec& ms = msecs[map_sec_A[target_a]];
        uint32_t nr = (uint32_t)(A.sh[i].sh_size / sizeof(Elf64_Rela));
        const Elf64_Rela* rels = reinterpret_cast<const Elf64_Rela*>(A.buf + A.sh[i].sh_offset);
        ms.relas.reserve(ms.relas.size() + nr);
        for (uint32_t r = 0; r < nr; r++) {
            uint32_t osym = (uint32_t)(rels[r].r_info >> 32);
            uint32_t rtype = (uint32_t)(rels[r].r_info & 0xFFFFFFFFULL);
            uint32_t nsym = (osym < A.nsyms) ? resolve_tag(a_sym_tag[osym]) : 0u;
            ms.relas.push_back(Elf64_Rela{rels[r].r_offset, ((uint64_t)nsym << 32) | rtype, rels[r].r_addend});
        }
    }
    for (uint32_t i = 1; i < B.nsh; i++) {
        if (B.sh[i].sh_type != M_SHT_RELA) continue;
        uint32_t target_b = B.sh[i].sh_info;
        if (target_b >= B.nsh || map_sec_B[target_b] == 0) continue;
        MergedSec& ms = msecs[map_sec_B[target_b]];
        uint64_t off_shift = b_delta[target_b];
        uint32_t nr = (uint32_t)(B.sh[i].sh_size / sizeof(Elf64_Rela));
        const Elf64_Rela* rels = reinterpret_cast<const Elf64_Rela*>(B.buf + B.sh[i].sh_offset);
        ms.relas.reserve(ms.relas.size() + nr);
        for (uint32_t r = 0; r < nr; r++) {
            uint32_t osym = (uint32_t)(rels[r].r_info >> 32);
            uint32_t rtype = (uint32_t)(rels[r].r_info & 0xFFFFFFFFULL);
            uint32_t nsym = (osym < B.nsyms) ? resolve_tag(b_sym_tag[osym]) : 0u;
            int64_t  add  = rels[r].r_addend + ((osym < B.nsyms) ? b_sym_addend_delta[osym] : 0LL);
            ms.relas.push_back(Elf64_Rela{rels[r].r_offset + off_shift, ((uint64_t)nsym << 32) | rtype, add});
        }
    }

    // 5. Build .symtab + .strtab + .shstrtab
    std::vector<Elf64_Sym> esyms(total_syms);
    memset(esyms.data(), 0, esyms.size() * sizeof(Elf64_Sym));
    std::string strtab;
    strtab.reserve(total_syms * 18 + 64);
    strtab.push_back('\0');

    for (uint32_t s = 1; s <= num_content_secs; s++) {
        esyms[s].st_info  = M_STT_SECTION;
        esyms[s].st_shndx = (uint16_t)s;
    }
    auto emit_sym = [&](uint32_t idx, const OutSym& os) {
        uint32_t noff = 0;
        if (!os.name.empty()) {
            noff = (uint32_t)strtab.size();
            strtab.append(os.name.data(), os.name.size());
            strtab.push_back('\0');
        }
        esyms[idx].st_name  = noff;
        esyms[idx].st_info  = (uint8_t)((os.bind << 4) | (os.type & 0xf));
        esyms[idx].st_other = os.other;
        esyms[idx].st_shndx = os.shndx;
        esyms[idx].st_value = os.value;
        esyms[idx].st_size  = os.size;
    };
    for (uint32_t i = 0; i < locals.size(); i++)  emit_sym(local_base + i, locals[i]);
    for (uint32_t i = 0; i < globals.size(); i++) emit_sym(first_global + i, globals[i]);

    // Section numbering:
    //   0: SHT_NULL
    //   1..num_content_secs: content sections
    //   symtab_shndx = num_content_secs + 1
    //   strtab_shndx = num_content_secs + 2
    //   shstr_shndx  = num_content_secs + 3
    //   gnustk_shndx = num_content_secs + 4
    //   rela sections: for each content section with !relas.empty()
    uint32_t symtab_shndx = num_content_secs + 1;
    uint32_t strtab_shndx = num_content_secs + 2;
    uint32_t shstr_shndx  = num_content_secs + 3;
    uint32_t gnustk_shndx = num_content_secs + 4;

    std::string shstrtab;
    shstrtab.reserve(num_content_secs * 24 + 128);
    shstrtab.push_back('\0');
    auto add_shstr = [&](std::string_view s) -> uint32_t {
        uint32_t off = (uint32_t)shstrtab.size();
        shstrtab.append(s.data(), s.size());
        shstrtab.push_back('\0');
        return off;
    };
    auto add_rela_shstr = [&](std::string_view s) -> uint32_t {
        uint32_t off = (uint32_t)shstrtab.size();
        shstrtab.append(".rela", 5);
        shstrtab.append(s.data(), s.size());
        shstrtab.push_back('\0');
        return off;
    };

    std::vector<uint32_t> sec_shname(num_content_secs + 1, 0);
    std::vector<uint32_t> rela_shname(num_content_secs + 1, 0);
    uint32_t num_rela_secs = 0;
    for (uint32_t s = 1; s <= num_content_secs; s++) {
        sec_shname[s] = add_shstr(msecs[s].name);
        if (!msecs[s].relas.empty()) {
            rela_shname[s] = add_rela_shstr(msecs[s].name);
            num_rela_secs++;
        }
    }
    uint32_t nm_symtab = add_shstr(".symtab");
    uint32_t nm_strtab = add_shstr(".strtab");
    uint32_t nm_shstr  = add_shstr(".shstrtab");
    uint32_t nm_gnustk = add_shstr(".note.GNU-stack");

    uint32_t total_shdrs = gnustk_shndx + 1 + num_rela_secs;

    // 6. Compute layout & emit binary buffer
    out.clear();
    out.reserve(a_sz + b_sz + 4096);
    out.resize(sizeof(Elf64_Ehdr), 0);

    auto pad_to = [&](uint64_t al) -> uint64_t {
        uint64_t pos = align_up64(out.size(), al);
        if (pos > out.size()) out.resize(pos, 0);
        return pos;
    };
    auto append_raw = [&](const void* ptr, size_t n) {
        if (n == 0) return;
        size_t pos = out.size();
        out.resize(pos + n);
        memcpy(out.data() + pos, ptr, n);
    };

    std::vector<Elf64_Shdr> shdrs(total_shdrs);
    memset(shdrs.data(), 0, shdrs.size() * sizeof(Elf64_Shdr));

    // Content sections
    for (uint32_t s = 1; s <= num_content_secs; s++) {
        const MergedSec& ms = msecs[s];
        shdrs[s].sh_name = sec_shname[s];
        shdrs[s].sh_type = ms.sh_type;
        shdrs[s].sh_flags = ms.sh_flags;
        shdrs[s].sh_addralign = ms.sh_addralign;
        shdrs[s].sh_entsize = ms.sh_entsize;
        if (ms.sh_type == M_SHT_NOBITS) {
            shdrs[s].sh_offset = pad_to(16);
            shdrs[s].sh_size = ms.nobits_size;
        } else {
            uint64_t al = ms.sh_addralign;
            if (al < 16) al = 16;
            if (al > 4096) al = 4096;
            shdrs[s].sh_offset = pad_to(al);
            shdrs[s].sh_size = ms.total_data_size();
            if (ms.a_len) append_raw(ms.a_ptr, ms.a_len);
            if (ms.b_pad) out.resize(out.size() + ms.b_pad, 0);
            if (ms.b_len) append_raw(ms.b_ptr, ms.b_len);
        }
    }

    // .symtab
    shdrs[symtab_shndx].sh_name = nm_symtab;
    shdrs[symtab_shndx].sh_type = M_SHT_SYMTAB;
    shdrs[symtab_shndx].sh_offset = pad_to(16);
    shdrs[symtab_shndx].sh_size = esyms.size() * sizeof(Elf64_Sym);
    shdrs[symtab_shndx].sh_link = strtab_shndx;
    shdrs[symtab_shndx].sh_info = first_global;
    shdrs[symtab_shndx].sh_addralign = 8;
    shdrs[symtab_shndx].sh_entsize = sizeof(Elf64_Sym);
    append_raw(esyms.data(), esyms.size() * sizeof(Elf64_Sym));

    // .strtab
    shdrs[strtab_shndx].sh_name = nm_strtab;
    shdrs[strtab_shndx].sh_type = M_SHT_STRTAB;
    shdrs[strtab_shndx].sh_offset = pad_to(16);
    shdrs[strtab_shndx].sh_size = strtab.size();
    shdrs[strtab_shndx].sh_addralign = 1;
    append_raw(strtab.data(), strtab.size());

    // .shstrtab
    shdrs[shstr_shndx].sh_name = nm_shstr;
    shdrs[shstr_shndx].sh_type = M_SHT_STRTAB;
    shdrs[shstr_shndx].sh_offset = pad_to(16);
    shdrs[shstr_shndx].sh_size = shstrtab.size();
    shdrs[shstr_shndx].sh_addralign = 1;
    append_raw(shstrtab.data(), shstrtab.size());

    // .note.GNU-stack
    shdrs[gnustk_shndx].sh_name = nm_gnustk;
    shdrs[gnustk_shndx].sh_type = M_SHT_PROGBITS;
    shdrs[gnustk_shndx].sh_offset = pad_to(16);
    shdrs[gnustk_shndx].sh_size = 0;
    shdrs[gnustk_shndx].sh_addralign = 1;

    // .rela.* sections
    uint32_t ridx = gnustk_shndx + 1;
    for (uint32_t s = 1; s <= num_content_secs; s++) {
        if (msecs[s].relas.empty()) continue;
        shdrs[ridx].sh_name = rela_shname[s];
        shdrs[ridx].sh_type = M_SHT_RELA;
        shdrs[ridx].sh_flags = M_SHF_INFO_LINK;
        shdrs[ridx].sh_offset = pad_to(16);
        shdrs[ridx].sh_size = msecs[s].relas.size() * sizeof(Elf64_Rela);
        shdrs[ridx].sh_link = symtab_shndx;
        shdrs[ridx].sh_info = s;
        shdrs[ridx].sh_addralign = 8;
        shdrs[ridx].sh_entsize = sizeof(Elf64_Rela);
        append_raw(msecs[s].relas.data(), msecs[s].relas.size() * sizeof(Elf64_Rela));
        ridx++;
    }

    uint64_t shoff = pad_to(16);
    append_raw(shdrs.data(), shdrs.size() * sizeof(Elf64_Shdr));

    // Fill ELF header
    Elf64_Ehdr eh{};
    eh.e_ident[0] = 0x7f; eh.e_ident[1] = 'E'; eh.e_ident[2] = 'L'; eh.e_ident[3] = 'F';
    eh.e_ident[4] = 2; eh.e_ident[5] = 1; eh.e_ident[6] = 1;
    eh.e_type = 1; // ET_REL
    eh.e_machine = 62; // EM_X86_64
    eh.e_version = 1;
    eh.e_shoff = shoff;
    eh.e_ehsize = sizeof(Elf64_Ehdr);
    eh.e_shentsize = sizeof(Elf64_Shdr);
    eh.e_shnum = (uint16_t)total_shdrs;
    eh.e_shstrndx = (uint16_t)shstr_shndx;
    memcpy(out.data(), &eh, sizeof(Elf64_Ehdr));
    return true;
}

// Tidies a relocatable object the GPU wrote, in place (the file keeps its size; the symbol table shrinks):
//  - an undefined symbol that no relocation refers to is dropped. The GPU writer lists every declared
//    function and extern variable, used or not (98 names for <stdio.h>), which made ld print glibc's
//    "the use of `tempnam' is dangerous" for every object and pulled archive members in for nothing;
//  - with `fcommon` (-fcommon), a global variable in .bss becomes a common symbol. The compiler puts
//    exactly the tentative definitions (`int x;` with no initialiser anywhere in the file) there; one
//    with an initialiser, even a zero one, is in .data. The space in .bss stays behind, unused.
// Returns false (object untouched) when the object does not look as expected.
static inline bool tidy_gpu_obj(uint8_t* obj, size_t sz, bool fcommon) {
    if (sz < sizeof(Elf64_Ehdr)) return false;
    Elf64_Ehdr* eh = reinterpret_cast<Elf64_Ehdr*>(obj);
    if (eh->e_ident[0] != 0x7f || eh->e_ident[1] != 'E' || eh->e_ident[2] != 'L' || eh->e_ident[3] != 'F') return false;
    if (eh->e_shoff == 0 || eh->e_shentsize != sizeof(Elf64_Shdr) ||
        eh->e_shoff + (uint64_t)eh->e_shnum * sizeof(Elf64_Shdr) > sz) return false;
    Elf64_Shdr* sh = reinterpret_cast<Elf64_Shdr*>(obj + eh->e_shoff);
    uint32_t nsh = eh->e_shnum, symtab = 0;
    for (uint32_t i = 1; i < nsh; i++) {
        if (sh[i].sh_type != M_SHT_NOBITS && sh[i].sh_offset + sh[i].sh_size > sz) return false;
        if (sh[i].sh_type == M_SHT_SYMTAB) { if (symtab) return false; symtab = i; }
    }
    if (!symtab || sh[symtab].sh_entsize != sizeof(Elf64_Sym)) return false;
    Elf64_Sym* syms = reinterpret_cast<Elf64_Sym*>(obj + sh[symtab].sh_offset);
    uint32_t nsyms = (uint32_t)(sh[symtab].sh_size / sizeof(Elf64_Sym));
    if (nsyms == 0) return false;

    if (fcommon && eh->e_shstrndx < nsh) {
        const Elf64_Shdr& ss = sh[eh->e_shstrndx];
        for (uint32_t i = 1; i < nsh; i++) {
            if (sh[i].sh_type != M_SHT_NOBITS || sh[i].sh_name + 5u > ss.sh_size ||
                memcmp(obj + ss.sh_offset + sh[i].sh_name, ".bss", 5) != 0) continue;
            uint64_t sec_al = sh[i].sh_addralign ? sh[i].sh_addralign : 1;
            for (uint32_t k = 1; k < nsyms; k++) {
                Elf64_Sym& y = syms[k];
                if (y.st_shndx != i || (y.st_info >> 4) != M_STB_GLOBAL || (y.st_info & 15) != 1 /*STT_OBJECT*/ || y.st_size == 0) continue;
                // Its alignment is not recorded: the lowest set bit of its offset is at least that
                // (the offset was aligned for it), and so is the alignment of the section.
                uint64_t al = y.st_value ? (y.st_value & (~y.st_value + 1)) : sec_al;
                if (al > sec_al) al = sec_al;
                y.st_shndx = 0xfff2;   // SHN_COMMON: st_value holds the alignment
                y.st_value = al;
            }
        }
    }

    std::vector<uint8_t> used(nsyms, 0);
    bool any_drop = false;
    for (uint32_t i = 1; i < nsh; i++) {
        if (sh[i].sh_type != M_SHT_RELA) continue;
        if (sh[i].sh_link != symtab || sh[i].sh_entsize != sizeof(Elf64_Rela)) return false;
        const Elf64_Rela* r = reinterpret_cast<const Elf64_Rela*>(obj + sh[i].sh_offset);
        size_t n = (size_t)(sh[i].sh_size / sizeof(Elf64_Rela));
        for (size_t k = 0; k < n; k++) {
            uint64_t si = r[k].r_info >> 32;
            if (si >= nsyms) return false;
            used[si] = 1;
        }
    }
    for (uint32_t k = 1; k < nsyms && !any_drop; k++)
        any_drop = (syms[k].st_shndx == M_SHN_UNDEF && !used[k] && (syms[k].st_info & 15) != M_STT_SECTION);
    if (!any_drop) return true;

    std::vector<uint32_t> map(nsyms, 0);
    uint32_t w = 1, first_global = (uint32_t)sh[symtab].sh_info, new_first_global = 0;
    for (uint32_t k = 1; k < nsyms; k++) {
        if (k == first_global) new_first_global = w;
        if (syms[k].st_shndx == M_SHN_UNDEF && !used[k] && (syms[k].st_info & 15) != M_STT_SECTION) continue;
        map[k] = w;
        if (w != k) syms[w] = syms[k];
        w++;
    }
    if (first_global >= nsyms) new_first_global = w;
    memset(static_cast<void*>(syms + w), 0, (size_t)(nsyms - w) * sizeof(Elf64_Sym));
    sh[symtab].sh_size = (uint64_t)w * sizeof(Elf64_Sym);
    sh[symtab].sh_info = new_first_global;
    for (uint32_t i = 1; i < nsh; i++) {
        if (sh[i].sh_type != M_SHT_RELA) continue;
        Elf64_Rela* r = reinterpret_cast<Elf64_Rela*>(obj + sh[i].sh_offset);
        size_t n = (size_t)(sh[i].sh_size / sizeof(Elf64_Rela));
        for (size_t k = 0; k < n; k++)
            r[k].r_info = ((uint64_t)map[r[k].r_info >> 32] << 32) | (r[k].r_info & 0xffffffffull);
    }
    return true;
}

} // namespace host_elf
