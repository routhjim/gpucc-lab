// gpu_seclayout.cuh: the same source gives the same object file (docs/same-object.md).
//
// The parallel phases take places in .rodata, .data and .bss, symbol numbers and data relocations from atomic counters: who comes first depends on
// timing. The code itself does not. So every place handed out is logged (SecPiece), and in front of the ELF stage the pieces are put into the order in
// which the code refers to them, then the order in which data already placed refers to them; what nothing refers to comes last, by name and content.
// Pieces from the serial phase stay in front in their order. Symbols and data relocations stay where they are and are written in a fixed order.
// A translation unit in which anything does not fit together keeps its layout.
#pragma once

struct LayRef { uint32_t sec, off; };                      // a place: SEC_RODATA, SEC_DATA or SEC_BSS, 0: none of interest
struct LayDRel { uint32_t place_sec, place, tsec, toff; }; // a data relocation: where it stands (env.data offset), what it reaches
struct LaySym { uint64_t name; uint32_t sec, off; uint32_t var; uint32_t pad; };
struct LayAsmRef { uint32_t at, how; LayRef r; };           // a place in the intermediate code of a function with inline assembler; how: LAY_IR, LAY_TEXT or LAY_NAME
enum { LAY_IR = 0, LAY_TEXT = 1, LAY_NAME = 2 };           // at: the operation, or where the eight digits stand in env.asm_text; LAY_NAME: by symbol, nothing to change
struct LayMove { uint32_t off, full, noff; };              // sorted by off
struct LayTu {                                             // what the kernels need for one translation unit; positions in the flat arrays
    uint32_t drel, n_drel, sym, n_sym, cdata, n_cdata;
    uint32_t mv[3], n_mv[3];                               // .rodata, .data, .bss
    uint32_t base[3], nsize[3], tmp[2];
    uint32_t apply;
    uint32_t new_sec; uint8_t sec[MAX_CUSTOM_SECS_TU];     // new_sec: the custom sections change places, sec[old] = new
};

enum { LAY_CUSTOM = 255 };                                 // LayRef.sec: a variable in a custom section, off is its symbol
__device__ __forceinline__ LayRef lay_place(const TuEnv& env, const RelocRec& rr) {
    if (rr.target_kind == REL_RODATA) return {SEC_RODATA, rr.target_id};
    if (rr.target_kind == REL_DATA) return {SEC_DATA, rr.target_id};
    if (rr.target_kind == REL_BSS) return {SEC_BSS, rr.target_id};
    if (rr.target_kind != REL_SYM || rr.target_id >= env.num_syms) return {0u, 0u};
    const SymRec& s = env.syms[rr.target_id];
    if (s.kind != SYM_VAR || !s.is_defined || s.is_alias) return {0u, 0u};
    if (s.section == SEC_RODATA || s.section == SEC_DATA || s.section == SEC_BSS) return {s.section, (uint32_t)s.val};
    if (s.section >= SEC_FIRST_CUSTOM) return {LAY_CUSTOM, rr.target_id};
    return {0u, 0u};
}

#define GPUCC_KERNELS_IN GPUCC_PART_MISC
#include "build_parts.cuh"
// what the relocations of the code reach, one entry per relocation
__global__ void k_lay_text_refs(const TuEnv* __restrict__ d_envs, const FuncJob* __restrict__ d_jobs, uint32_t n_jobs, const RelocRec* __restrict__ d_rel, LayRef* __restrict__ d_out) {
    for (uint32_t j = blockIdx.x; j < n_jobs; j += gridDim.x) {
        const FuncJob& fj = d_jobs[j];
        if (fj.func_flags & (16u | 64u)) continue;
        for (uint32_t k = threadIdx.x; k < fj.reloc_count; k += blockDim.x) d_out[fj.reloc_off + k] = lay_place(d_envs[fj.tu_id], d_rel[fj.reloc_off + k]);
    }
}
// Functions with inline assembler are assembled by the host, from their intermediate code: f(at, how, place) for every place in it.
// In the text of an asm statement a place is LAY_MARK and eight digits (gen_asm_stmt writes it so).
#define LAY_MARK "__gpucc_rodata+0x"
template <typename F> __device__ __forceinline__ void lay_asm_walk(const TuEnv& env, const FuncJob& fj, const IrFuncMeta& fm, const IrOp* d_ir, F f) {
    if ((fj.func_flags & (16u | 64u)) != 64u || env.has_real_asm != 1u) return;
    for (uint32_t k = 0u; k < fm.ir_len; k++) {
        const IrOp& o = d_ir[fm.ir_off + k];
        if (o.op == IR_LEA_RIP_RELOC || o.op == IR_PROF_INC || o.op == IR_MOV_RIP_GOT || o.op == IR_MOV_SYM_32S) {
            RelocRec rr{};
            rr.target_kind = (o.op == IR_LEA_RIP_RELOC || o.op == IR_PROF_INC) ? o.r2 : (uint8_t)REL_SYM; rr.target_id = (uint32_t)o.imm;
            const LayRef t = lay_place(env, rr);
            if (t.sec) f(fm.ir_off + k, rr.target_kind == REL_SYM ? (uint32_t)LAY_NAME : (uint32_t)LAY_IR, t);
        } else if (o.op == IR_INLINE_ASM) {
            const uint32_t a = (uint32_t)o.imm, n = (uint32_t)(o.imm >> 32), m = sizeof(LAY_MARK) - 1u;
            if ((uint64_t)a + n > env.asm_text_cap) continue;
            const char* s = env.asm_text + a; const char* mark = LAY_MARK;
            for (uint32_t i = 0u; i + m + 8u <= n; i++) {
                uint32_t q = 0u; while (q < m && s[i + q] == mark[q]) q++;
                if (q < m) continue;
                uint32_t v = 0u;
                for (q = 0u; q < 8u; q++) { const char c = s[i + m + q]; v = v << 4 | (uint32_t)(c <= '9' ? c - '0' : c - 'a' + 10); }
                f(a + i + m, (uint32_t)LAY_TEXT, LayRef{SEC_RODATA, v}); i += m + 7u;
            }
        }
    }
}
// d_at[j]: first entry of function j; d_out null: count only
__global__ void k_lay_asm_refs(const TuEnv* __restrict__ d_envs, const FuncJob* __restrict__ d_jobs, const IrFuncMeta* __restrict__ d_meta, const IrOp* __restrict__ d_ir, uint32_t n_jobs, uint32_t* d_at, LayAsmRef* d_out) {
    const uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_jobs) return;
    uint32_t n = d_out ? d_at[j] : 0u;
    lay_asm_walk(d_envs[d_jobs[j].tu_id], d_jobs[j], d_meta[j], d_ir, [&](uint32_t at, uint32_t how, LayRef t) { if (d_out) d_out[n] = {at, how, t}; n++; });
    if (!d_out) d_at[j] = n;
}
__global__ void k_lay_gather(const TuEnv* __restrict__ d_envs, uint32_t num_tus, const LayTu* __restrict__ d_lay, LayDRel* __restrict__ d_dr, LaySym* __restrict__ d_sy, LayDRel* __restrict__ d_cd) {
    const uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    const TuEnv& env = d_envs[tu]; const LayTu& L = d_lay[tu];
    for (uint32_t r = threadIdx.x; r < L.n_drel; r += blockDim.x) {
        const RelocRec rr = env.data_relocs[r]; const LayRef t = lay_place(env, rr);
        d_dr[L.drel + r] = {rr.src_sec, rr.offset, t.sec, t.off};
    }
    for (uint32_t i = threadIdx.x; i < L.n_sym; i += blockDim.x) {
        const SymRec& s = env.syms[env.base_syms + i];
        const bool v = s.kind == SYM_VAR && s.is_defined && !s.is_alias && (s.section == SEC_RODATA || s.section == SEC_DATA || s.section == SEC_BSS);
        d_sy[L.sym + i] = {s.name_hash, v ? (uint32_t)s.section : 0u, v ? (uint32_t)s.val : 0u, (uint32_t)s.kind, 0u};
    }
    for (uint32_t i = threadIdx.x; i < L.n_cdata; i += blockDim.x) {
        const CustomDataItem& it = env.cdata_items[i];
        d_cd[L.cdata + i] = {it.sec_idx | (uint32_t)it.pad[0] << 8, it.sym_id, it.data_off == UINT32_MAX ? 0u : (uint32_t)SEC_DATA, it.data_off};
    }
}
__device__ __forceinline__ uint32_t lay_new(const LayTu& L, const LayMove* mv, uint32_t sec, uint32_t off) {
    const uint32_t s = sec - SEC_RODATA;
    if (off < L.base[s]) return off;
    const LayMove* m = mv + L.mv[s]; uint32_t lo = 0u, hi = L.n_mv[s];
    while (hi - lo > 1u) { const uint32_t mid = (lo + hi) >> 1; if (m[mid].off <= off) lo = mid; else hi = mid; }
    return m[lo].noff + (off - m[lo].off);
}
__global__ void k_lay_text_apply(const FuncJob* __restrict__ d_jobs, uint32_t n_jobs, RelocRec* __restrict__ d_rel, const LayRef* __restrict__ d_refs, const LayTu* __restrict__ d_lay, const LayMove* __restrict__ d_mv) {
    for (uint32_t j = blockIdx.x; j < n_jobs; j += gridDim.x) {
        const FuncJob& fj = d_jobs[j];
        if ((fj.func_flags & (16u | 64u)) || !d_lay[fj.tu_id].apply) continue;
        for (uint32_t k = threadIdx.x; k < fj.reloc_count; k += blockDim.x) {
            RelocRec& rr = d_rel[fj.reloc_off + k];
            if (rr.target_kind == REL_SYM) continue;
            const LayRef t = d_refs[fj.reloc_off + k];       // (the old place: two functions that are the same share their relocations)
            if (t.sec) rr.target_id = lay_new(d_lay[fj.tu_id], d_mv, t.sec, t.off);
        }
    }
}
__global__ void k_lay_asm_apply(const TuEnv* __restrict__ d_envs, const FuncJob* __restrict__ d_jobs, uint32_t n_jobs, IrOp* __restrict__ d_ir, const uint32_t* __restrict__ d_at, const LayAsmRef* __restrict__ d_refs, const LayTu* __restrict__ d_lay, const LayMove* __restrict__ d_mv) {
    const uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_jobs || !d_lay[d_jobs[j].tu_id].apply) return;
    const uint32_t tu = d_jobs[j].tu_id;
    for (uint32_t i = d_at[j]; i < d_at[j + 1u]; i++) {
        const LayAsmRef& a = d_refs[i];
        if (a.how == LAY_NAME) continue;
        const uint32_t v = lay_new(d_lay[tu], d_mv, a.r.sec, a.r.off);
        if (a.how == LAY_IR) { IrOp& o = d_ir[a.at]; o.imm = (o.imm & ~0xFFFFFFFFull) | v; }
        else for (uint32_t q = 0u; q < 8u; q++) { const uint32_t h = v >> (28u - 4u * q) & 15u; d_envs[tu].asm_text[a.at + q] = (char)(h < 10u ? '0' + h : 'a' + h - 10u); }
    }
}
// references in the data, symbols, and the bytes: first into d_tmp (zeroed) at their new places ...
__global__ void k_lay_apply(TuEnv* __restrict__ d_envs, uint32_t num_tus, const LayTu* __restrict__ d_lay, const LayMove* __restrict__ d_mv, uint8_t* __restrict__ d_tmp) {
    const uint32_t tu = blockIdx.x, tid = threadIdx.x, bsz = blockDim.x;
    if (tu >= num_tus || !d_lay[tu].apply) return;
    TuEnv& env = d_envs[tu]; const LayTu& L = d_lay[tu];
    for (uint32_t r = tid; r < L.n_drel; r += bsz) {
        RelocRec& rr = env.data_relocs[r];
        rr.offset = lay_new(L, d_mv, SEC_DATA, rr.offset);
        if (rr.target_kind != REL_SYM) { const LayRef t = lay_place(env, rr); if (t.sec) rr.target_id = lay_new(L, d_mv, t.sec, t.off); }
    }
    for (uint32_t i = tid; i < env.num_syms; i += bsz) {
        SymRec& s = env.syms[i];
        if (s.kind == SYM_VAR && s.is_defined && !s.is_alias && (s.section == SEC_RODATA || s.section == SEC_DATA || s.section == SEC_BSS)) s.val = (int64_t)lay_new(L, d_mv, s.section, (uint32_t)s.val);
    }
    if (L.new_sec) {
        const uint32_t nc = env.num_custom_secs;
        for (uint32_t r = tid; r < L.n_drel; r += bsz) { RelocRec& rr = env.data_relocs[r]; if (rr.src_sec >= SEC_FIRST_CUSTOM && rr.src_sec - SEC_FIRST_CUSTOM < nc) rr.src_sec = SEC_FIRST_CUSTOM + L.sec[rr.src_sec - SEC_FIRST_CUSTOM]; }
        for (uint32_t i = tid; i < env.num_syms; i += bsz) { SymRec& s = env.syms[i]; if (s.section >= SEC_FIRST_CUSTOM && s.section - SEC_FIRST_CUSTOM < nc) s.section = SEC_FIRST_CUSTOM + L.sec[s.section - SEC_FIRST_CUSTOM]; }
        for (uint32_t i = tid; i < L.n_cdata; i += bsz) { CustomDataItem& it = env.cdata_items[i]; if (it.sec_idx < nc) it.sec_idx = L.sec[it.sec_idx]; }
    }
    for (uint32_t i = tid; i < L.n_cdata; i += bsz) { CustomDataItem& it = env.cdata_items[i]; if (it.data_off != UINT32_MAX) it.data_off = lay_new(L, d_mv, SEC_DATA, it.data_off); }
    for (uint32_t s = 0u; s < 2u; s++) {
        const uint8_t* src = s ? env.data : env.rodata; uint8_t* dst = d_tmp + L.tmp[s] - L.base[s];
        const LayMove* m = d_mv + L.mv[s];
        for (uint32_t i = 0u; i < L.n_mv[s]; i++) {
            if (m[i].full <= 64u) { if (i % bsz == tid) for (uint32_t b = 0u; b < m[i].full; b++) dst[m[i].noff + b] = src[m[i].off + b]; }
            else for (uint32_t b = tid; b < m[i].full; b += bsz) dst[m[i].noff + b] = src[m[i].off + b];
        }
    }
}
// ... then back
__global__ void k_lay_copy_back(TuEnv* __restrict__ d_envs, uint32_t num_tus, const LayTu* __restrict__ d_lay, const uint8_t* __restrict__ d_tmp, uint32_t* d_sym_ord, uint32_t* d_drel_ord, uint32_t* d_cd_ord) {
    const uint32_t tu = blockIdx.x, tid = threadIdx.x;
    if (tu >= num_tus || !d_lay[tu].apply) return;
    TuEnv& env = d_envs[tu]; const LayTu& L = d_lay[tu];
    for (uint32_t s = 0u; s < 2u; s++) {
        uint8_t* dst = s ? env.data : env.rodata; const uint8_t* src = d_tmp + L.tmp[s] - L.base[s];
        for (uint32_t b = L.base[s] + tid; b < L.nsize[s]; b += blockDim.x) dst[b] = src[b];
    }
    if (tid == 0u) {
        env.rodata_size = L.nsize[0]; env.data_size = L.nsize[1]; env.bss_size = L.nsize[2];
        env.sym_order = d_sym_ord + L.sym; env.drel_order = d_drel_ord + L.drel; env.cdata_order = d_cd_ord + L.cdata;
    }
}

#define GPUCC_KERNELS_IN GPUCC_PART_MISC
#include "build_parts.cuh"

#if GPUCC_PARTS & GPUCC_PART_HOST
// The order of the pieces. Returns false when nothing was done.
struct SecLayout {
    DevBuf &refs, &lay, &dr, &sy, &cd, &mv, &tmp, &ord, &aat, &aref;
    const char* why = "";
    template <typename T> static std::vector<T> down(const T* d, size_t n) { std::vector<T> h(n); if (n) CUDA_CHECK(cudaMemcpy(h.data(), d, sizeof(T) * n, cudaMemcpyDeviceToHost)); return h; }
    template <typename T> static T* up(DevBuf& b, const std::vector<T>& h) { T* d = b.ensure<T>(h.size() + 1); if (!h.empty()) CUDA_CHECK(cudaMemcpy(d, h.data(), sizeof(T) * h.size(), cudaMemcpyHostToDevice)); return d; }

    struct Pc { uint32_t off, full, align, serial, noff; bool seen; uint64_t name; };
    bool run(TuEnv* d_envs, uint32_t num_tus, const FuncJob* d_jobs, uint32_t n_jobs, RelocRec* d_rel, uint32_t n_rel, const IrFuncMeta* d_meta, IrOp* d_ir, const SecPiece* d_pieces, const uint32_t* d_cnt, uint32_t cap) {
        uint32_t n_pc = 0;
        CUDA_CHECK(cudaMemcpy(&n_pc, d_cnt, 4, cudaMemcpyDeviceToHost));
        if (n_pc > cap) { why = "log full"; return false; }
        std::vector<TuEnv> env = down(d_envs, num_tus);
        std::vector<SecPiece> raw = down(d_pieces, n_pc);
        std::vector<FuncJob> jobs = down(d_jobs, n_jobs);
        std::vector<LayTu> L(num_tus); memset(L.data(), 0, sizeof(LayTu) * num_tus);
        uint32_t n_dr = 0, n_sy = 0, n_cd = 0; bool any_asm = false;
        for (uint32_t t = 0; t < num_tus; t++) {
            const TuEnv& e = env[t];
            L[t].drel = n_dr; L[t].n_drel = std::min(e.num_data_relocs, e.max_data_relocs); n_dr += L[t].n_drel;
            const uint32_t ns = std::min(e.num_syms, e.max_syms);
            L[t].sym = n_sy; L[t].n_sym = ns > e.base_syms ? ns - e.base_syms : 0u; n_sy += L[t].n_sym;
            L[t].cdata = n_cd; L[t].n_cdata = std::min(e.num_cdata_items, e.max_cdata_items); n_cd += L[t].n_cdata;
            for (int k = 0; k < 3; k++) L[t].base[k] = e.base[k];
            L[t].apply = e.has_real_asm <= 1u;
            any_asm |= e.has_real_asm == 1u;
        }
        // custom sections first named in function bodies: in the order of the source (the table of all units is one array)
        uint32_t nc_max = 0; for (auto& e : env) if (e.custom_secs && e.num_custom_secs <= e.max_custom_secs) nc_max = std::max(nc_max, e.num_custom_secs);
        std::vector<CustomSecRec> CS; if (nc_max) CS = down(env[0].custom_secs, (size_t)num_tus * MAX_CUSTOM_SECS_TU);
        LayTu* d_lay = up(lay, L);
        LayRef* d_refs = refs.ensure<LayRef>(n_rel + 1u);
        LayDRel* d_dr = dr.ensure<LayDRel>(n_dr + 1u); LaySym* d_sy = sy.ensure<LaySym>(n_sy + 1u); LayDRel* d_cd = cd.ensure<LayDRel>(n_cd + 1u);
        const uint32_t jg = std::min((n_jobs + 3u) / 4u, 65535u);
        if (n_jobs) k_lay_text_refs<<<jg, 128>>>(d_envs, d_jobs, n_jobs, d_rel, d_refs);
        k_lay_gather<<<num_tus, 256>>>(d_envs, num_tus, d_lay, d_dr, d_sy, d_cd);
        const std::vector<LayRef> R = down(d_refs, n_rel); const std::vector<LayDRel> D = down(d_dr, n_dr), C = down(d_cd, n_cd); const std::vector<LaySym> S = down(d_sy, n_sy);

        std::vector<uint32_t> at(n_jobs + 1u, 0u); std::vector<LayAsmRef> A;      // places in functions with inline assembler: A[at[j]] to A[at[j + 1]]
        uint32_t* d_at = nullptr; LayAsmRef* d_aref = nullptr;
        if (any_asm && n_jobs) {
            d_at = aat.ensure<uint32_t>(n_jobs + 1u);
            k_lay_asm_refs<<<(n_jobs + 255u) / 256u, 256>>>(d_envs, d_jobs, d_meta, d_ir, n_jobs, d_at, nullptr);
            at = down(d_at, n_jobs); at.push_back(0u);
            uint32_t n = 0; for (auto& x : at) { const uint32_t c = x; x = n; n += c; }
            CUDA_CHECK(cudaMemcpy(d_at, at.data(), sizeof(uint32_t) * (n_jobs + 1u), cudaMemcpyHostToDevice));
            d_aref = aref.ensure<LayAsmRef>(n + 1u);
            if (n) k_lay_asm_refs<<<(n_jobs + 255u) / 256u, 256>>>(d_envs, d_jobs, d_meta, d_ir, n_jobs, d_at, d_aref);
            A = down(d_aref, n);
        }

        std::vector<std::vector<Pc>> P((size_t)num_tus * 3);
        for (auto& r : raw) { const uint32_t t = r.tag >> 3, s = r.tag >> 1 & 3u; if (t >= num_tus || s > 2u) { why = "log entry"; return false; } P[t * 3 + s].push_back({r.off, r.full, r.align, r.tag & 1u, 0u, false, ~0ull}); }
        std::vector<std::vector<uint32_t>> J(num_tus);
        for (uint32_t j = 0; j < n_jobs; j++) if (jobs[j].tu_id < num_tus && ((!(jobs[j].func_flags & (16u | 64u)) && jobs[j].reloc_count) || at[j + 1] > at[j])) J[jobs[j].tu_id].push_back(j);
        std::vector<uint32_t> used(n_rel, 0);       // by which unit
        std::vector<LayMove> M; std::vector<uint32_t> so(n_sy), dord(n_dr), co(n_cd);
        uint32_t tmp_bytes = 0; bool any = false, new_sec = false;
        for (uint32_t t = 0; t < num_tus; t++) {
            LayTu& l = L[t]; const TuEnv& e = env[t];
            if (!l.apply) continue;
            l.apply = 0;
            const uint32_t size[3] = {e.rodata_size, e.data_size, e.bss_size}, limit[3] = {e.rodata_cap, e.data_cap, 0x7FFFFFFFu};
            bool ok = true;
            for (int s = 0; s < 3; s++) {
                auto& v = P[t * 3 + s];
                std::sort(v.begin(), v.end(), [](const Pc& a, const Pc& b) { return a.off < b.off; });
                uint32_t at = l.base[s];
                for (auto& p : v) { if (p.off < at || p.off - at >= p.align) ok = false; at = p.off + p.full; }       // no hole, no overlap
                if (at != size[s] || size[s] > limit[s]) ok = false;
            }
            if (!ok) { why = "places do not add up"; continue; }
            auto find = [&](uint32_t sec, uint32_t off) -> Pc* {
                auto& v = P[t * 3 + sec - SEC_RODATA];
                auto it = std::upper_bound(v.begin(), v.end(), off, [](uint32_t o, const Pc& p) { return o < p.off; });
                if (it == v.begin()) return nullptr;
                --it; return off - it->off < it->full ? &*it : nullptr;
            };
            std::vector<Pc*> out[3], queue;
            std::vector<uint32_t> rel(l.n_drel);                                                                   // data relocations by place
            for (uint32_t i = 0; i < l.n_drel; i++) { rel[i] = i; const LayDRel& d = D[l.drel + i]; if (d.place >= l.base[1] && !find(SEC_DATA, d.place)) ok = false; }
            std::sort(rel.begin(), rel.end(), [&](uint32_t a, uint32_t b) { const LayDRel &x = D[l.drel + a], &y = D[l.drel + b]; return x.place != y.place ? x.place < y.place : a < b; });
            std::vector<std::pair<uint32_t, uint32_t>> cv(l.n_cdata);                                              // variables in custom sections: symbol, place in .data
            for (uint32_t i = 0; i < l.n_cdata; i++) cv[i] = {C[l.cdata + i].place, C[l.cdata + i].tsec ? C[l.cdata + i].toff : UINT32_MAX};
            std::sort(cv.begin(), cv.end());
            auto cv_at = [&](uint32_t sym) { return std::lower_bound(cv.begin(), cv.end(), std::make_pair(sym, 0u)); };
            auto visit = [&](uint32_t sec, uint32_t off) {
                if (sec == LAY_CUSTOM) { auto it = cv_at(off); if (it == cv.end() || it->first != off || it->second == UINT32_MAX) return; sec = SEC_DATA; off = it->second; }
                if (!sec || off < l.base[sec - SEC_RODATA]) return;
                Pc* p = find(sec, off);
                if (!p) { ok = false; return; }
                if (p->seen) return;
                p->seen = true; out[sec - SEC_RODATA].push_back(p); if (sec == SEC_DATA) queue.push_back(p);
            };
            size_t qh = 0;
            auto follow = [&] {                                                                                    // what the data placed so far refers to
                for (; qh < queue.size(); qh++) {
                    const Pc* p = queue[qh];
                    auto it = std::lower_bound(rel.begin(), rel.end(), p->off, [&](uint32_t a, uint32_t o) { return D[l.drel + a].place < o; });
                    for (; it != rel.end() && D[l.drel + *it].place < p->off + p->full; ++it) visit(D[l.drel + *it].tsec, D[l.drel + *it].toff);
                }
            };
            for (int s = 0; s < 3; s++) for (auto& p : P[t * 3 + s]) if (p.serial) visit(SEC_RODATA + s, p.off);
            for (uint32_t j : J[t]) if (jobs[j].func_flags & 64u) { for (uint32_t i = at[j]; i < at[j + 1]; i++) visit(A[i].r.sec, A[i].r.off); } else for (uint32_t k = 0; k < jobs[j].reloc_count; k++) {
                const uint32_t x = jobs[j].reloc_off + k;
                if (x >= n_rel || (used[x] && used[x] != t + 1u)) { ok = false; break; }
                used[x] = t + 1u; visit(R[x].sec, R[x].off);
            }
            for (uint32_t i : rel) if (D[l.drel + i].place < l.base[1]) visit(D[l.drel + i].tsec, D[l.drel + i].toff);
            follow();
            for (uint32_t i = 0; i < l.n_sym; i++) { const LaySym& y = S[l.sym + i]; if (y.sec && y.off >= l.base[y.sec - SEC_RODATA]) { Pc* p = find(y.sec, y.off); if (p) p->name = std::min(p->name, y.name); else ok = false; } }
            for (auto& c : cv) if (c.second != UINT32_MAX && c.second >= l.base[1] && c.first >= e.base_syms && c.first - e.base_syms < l.n_sym) { Pc* p = find(SEC_DATA, c.second); if (p) p->name = std::min(p->name, S[l.sym + c.first - e.base_syms].name); else ok = false; }
            // what nothing refers to: by name, size, alignment and content
            std::vector<uint8_t> bytes[2];
            for (int s = 1; s != 3 && ok; s = s == 1 ? 0 : s == 0 ? 2 : 3) {
                std::vector<Pc*> rest;
                for (auto& p : P[t * 3 + s]) if (!p.seen) rest.push_back(&p);
                if (rest.empty()) continue;
                if (s < 2) bytes[s] = down((const uint8_t*)(s ? e.data : e.rodata), size[s]);
                std::sort(rest.begin(), rest.end(), [&](const Pc* a, const Pc* b) {
                    if (a->name != b->name) return a->name < b->name;
                    if (a->full != b->full) return a->full < b->full;
                    if (a->align != b->align) return a->align < b->align;
                    const int c = s < 2 ? memcmp(&bytes[s][a->off], &bytes[s][b->off], a->full) : 0;
                    return c ? c < 0 : a->off < b->off;
                });
                for (Pc* p : rest) { visit(SEC_RODATA + s, p->off); follow(); }
            }
            if (!ok) { why = "a reference outside every piece"; continue; }
            for (int s = 0; s < 3; s++) {
                uint64_t at = l.base[s];
                for (Pc* p : out[s]) { at = (at + p->align - 1u) & ~(uint64_t)(p->align - 1u); p->noff = (uint32_t)at; at += p->full; }
                if (out[s].size() != P[t * 3 + s].size() || at > limit[s]) { ok = false; break; }
                l.nsize[s] = (uint32_t)at;
            }
            if (!ok) { why = "does not fit"; continue; }
            for (int s = 0; s < 3; s++) { l.mv[s] = (uint32_t)M.size(); l.n_mv[s] = (uint32_t)P[t * 3 + s].size(); for (auto& p : P[t * 3 + s]) M.push_back({p.off, p.full, p.noff}); }
            for (int s = 0; s < 2; s++) { l.tmp[s] = tmp_bytes; tmp_bytes += l.nsize[s] - l.base[s]; }
            auto place = [&](uint32_t sec, uint32_t off) { if (!sec || off < l.base[sec - SEC_RODATA]) return off; const Pc* p = find(sec, off); return p->noff + (off - p->off); };
            std::vector<std::pair<uint32_t, uint32_t>> sp(l.n_sym);
            for (uint32_t i = 0; i < l.n_sym; i++) { so[l.sym + i] = i; sp[i] = {S[l.sym + i].sec, place(S[l.sym + i].sec, S[l.sym + i].off)};
                if (!S[l.sym + i].sec) { auto it = cv_at(e.base_syms + i); if (it != cv.end() && it->first == e.base_syms + i && it->second != UINT32_MAX) sp[i] = {LAY_CUSTOM, place(SEC_DATA, it->second)}; } }
            std::sort(so.begin() + l.sym, so.begin() + l.sym + l.n_sym, [&](uint32_t a, uint32_t b) {
                const LaySym &x = S[l.sym + a], &y = S[l.sym + b];
                return x.name != y.name ? x.name < y.name : x.var != y.var ? x.var < y.var : sp[a] != sp[b] ? sp[a] < sp[b] : a < b; });
            std::vector<uint32_t> rank(l.n_sym);
            for (uint32_t i = 0; i < l.n_sym; i++) { rank[so[l.sym + i]] = i; so[l.sym + i] += e.base_syms; }
            std::vector<uint32_t> np(l.n_drel);
            for (uint32_t i = 0; i < l.n_drel; i++) { np[i] = place(SEC_DATA, D[l.drel + i].place); dord[l.drel + i] = i; }
            std::sort(dord.begin() + l.drel, dord.begin() + l.drel + l.n_drel, [&](uint32_t a, uint32_t b) { return np[a] != np[b] ? np[a] < np[b] : a < b; });
            auto crank = [&](uint32_t i) { const uint32_t y = C[l.cdata + i].place; return y < e.base_syms ? y : e.base_syms + (y - e.base_syms < l.n_sym ? rank[y - e.base_syms] : y); };
            for (uint32_t i = 0; i < l.n_cdata; i++) co[l.cdata + i] = i;
            std::sort(co.begin() + l.cdata, co.begin() + l.cdata + l.n_cdata, [&](uint32_t a, uint32_t b) { const uint32_t ka = C[l.cdata + a].place_sec >> 8, kb = C[l.cdata + b].place_sec >> 8; if (ka | kb) return ka != kb ? ka < kb : a < b;      // (the order in which constructors run)
                const uint32_t x = crank(a), y = crank(b); return x != y ? x < y : a < b; });
            if (!CS.empty() && e.num_custom_secs <= MAX_CUSTOM_SECS_TU) {
                CustomSecRec* c = &CS[(size_t)t * MAX_CUSTOM_SECS_TU]; const uint32_t nc = e.num_custom_secs;
                std::vector<uint32_t> by(nc); for (uint32_t i = 0; i < nc; i++) by[i] = i;
                std::stable_sort(by.begin(), by.end(), [&](uint32_t a, uint32_t b) {                                // (a name that is not from the source: by its hash)
                    if (!c[a].late || !c[b].late) return c[a].late < c[b].late;
                    const bool x = c[a].name_off >> 31, y = c[b].name_off >> 31;
                    return x != y ? x < y : x ? c[a].name_hash < c[b].name_hash : c[a].name_off < c[b].name_off; });
                std::vector<CustomSecRec> was(c, c + nc);
                for (uint32_t i = 0; i < nc; i++) { l.sec[by[i]] = (uint8_t)i; if (by[i] != i) l.new_sec = 1; c[i] = was[by[i]]; }
                new_sec |= l.new_sec != 0;
            }
            l.apply = 1; any = true;
        }
        if (!any) return false;
        CUDA_CHECK(cudaMemcpy(d_lay, L.data(), sizeof(LayTu) * num_tus, cudaMemcpyHostToDevice));
        if (new_sec) CUDA_CHECK(cudaMemcpy(env[0].custom_secs, CS.data(), sizeof(CustomSecRec) * CS.size(), cudaMemcpyHostToDevice));
        const LayMove* d_mv = up(mv, M);
        std::vector<uint32_t> all(so); all.insert(all.end(), dord.begin(), dord.end()); all.insert(all.end(), co.begin(), co.end());
        uint32_t* d_ord = up(ord, all);
        uint8_t* d_tmp = tmp.ensure<uint8_t>(tmp_bytes + 16u);
        CUDA_CHECK(cudaMemsetAsync(d_tmp, 0, tmp_bytes + 16u));
        if (n_jobs) k_lay_text_apply<<<jg, 128>>>(d_jobs, n_jobs, d_rel, d_refs, d_lay, d_mv);
        if (!A.empty()) k_lay_asm_apply<<<(n_jobs + 255u) / 256u, 256>>>(d_envs, d_jobs, n_jobs, d_ir, d_at, d_aref, d_lay, d_mv);
        k_lay_apply<<<num_tus, 256>>>(d_envs, num_tus, d_lay, d_mv, d_tmp);
        k_lay_copy_back<<<num_tus, 256>>>(d_envs, num_tus, d_lay, d_tmp, d_ord, d_ord + n_sy, d_ord + n_sy + n_dr);
        return true;
    }
};
#endif
