#!/usr/bin/env python3
"""result_cache.py [-j N] [-o out.json] [program ...], then result_cache.py --report out.json: how often do real programs repeat work that a result cache could skip?   (docs/result-cache.md)
For every C program: clang makes one LLVM module of it, the pass below finds functions without side effects (no I/O, allocation, volatile, or writes other
than to their own locals and the result) and two builds are run. Build 1 hashes the arguments and every value the function loads from outside, and
notes for each call where the same inputs stand among the last 256 distinct ones. Build 2 measures the cycles of each call and adds up those of repeated calls.
Classes: A = depends on arguments only, G = also on named globals, P = also on memory reached through pointers.
Needs CLANG_DIR (bin/clang, opt, llvm-link, headers of the same LLVM), RC_CXX (a C++ compiler for the pass), the program list and scratch directory of scripts/llmrw (RC_PROGRAMS, LLMRW_TMP).
Measurement only: nothing of this is part of gpucc."""
import concurrent.futures as cf, getopt, glob, json, os, re, shutil, subprocess, sys, tempfile, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT + "/scripts/llmrw")
import llmrw as L, branchy as B
B.L = L

PASS = r'''
#include "llvm/IR/Module.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Dominators.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Passes/PassPlugin.h"
#include <map>
#include <set>
#include <string>
using namespace llvm;
namespace {
struct Sum { bool bad = false; std::string why; std::set<GlobalVariable*> rg; bool rp = false; uint64_t w = 0, r = 0;
  bool operator==(const Sum& o) const { return bad == o.bad && rg == o.rg && rp == o.rp && w == o.w && r == o.r; } };
struct Base { bool local = false, ptr = false; uint64_t par = 0; std::set<GlobalVariable*> g; };
const std::set<std::string> PureLib = {"sin","cos","tan","asin","acos","atan","atan2","sinh","cosh","tanh","exp","exp2","log","log2","log10","log1p","expm1","pow","sqrt","cbrt","hypot","fabs","floor","ceil","fmod","rint","round","trunc",
  "ldexp","copysign","fmin","fmax","sinf","cosf","tanf","asinf","acosf","atanf","atan2f","expf","logf","log10f","powf","sqrtf","fabsf","floorf","ceilf","fmodf","sqrtl","fabsl","floorl","powl","abs","labs","llabs","toupper","tolower",
  "isalpha","isdigit","isalnum","isspace","isupper","islower","ispunct","isprint","isxdigit","iscntrl","isgraph","ffs","erf","erfc","lgamma","tgamma","__ctype_b_loc","__ctype_tolower_loc","__ctype_toupper_loc","div","ldiv"};
const std::map<std::string, std::string> ReadLib = {{"strlen","s"},{"strcmp","ss"},{"strchr","s"},{"strrchr","s"},{"strstr","ss"},{"strspn","ss"},{"strcspn","ss"},{"strpbrk","ss"},{"strcasecmp","ss"},{"atoi","s"},{"atol","s"},{"atof","s"},
  {"memcmp","mm"},{"bcmp","mm"},{"strncmp","nn"},{"strncasecmp","nn"},{"memchr","m"},{"strcoll","ss"}};
bool NoRet(const Function* F) { if (!F) return false; if (F->doesNotReturn()) return true; StringRef n = F->getName(); if (F->isDeclaration()) return n == "exit" || n == "abort" || n == "_exit" || n == "__assert_fail" || n == "longjmp";
  for (auto& B : *F) if (isa<ReturnInst>(B.getTerminator())) return false; return true; }
Function* callee(const CallBase* C) { return dyn_cast<Function>(C->getCalledOperand()->stripPointerCasts()); }
bool dead(const BasicBlock& B) { if (isa<UnreachableInst>(B.getTerminator())) return true; for (auto& I : B) if (auto* C = dyn_cast<CallBase>(&I)) if (NoRet(callee(C))) return true; return false; }
bool ctypeLoc(const Value* V) { auto* C = dyn_cast<CallBase>(V); auto* F = C ? callee(C) : nullptr; return F && F->getName().starts_with("__ctype_"); }
Base base(const Value* P) { SmallVector<const Value*, 8> o; getUnderlyingObjects(P, o, nullptr, 0); Base b;
  for (auto* v : o) {
    if (isa<AllocaInst>(v)) b.local = true;
    else if (auto* a = dyn_cast<Argument>(v)) { if (a->hasByValAttr() || a->hasStructRetAttr()) b.local = true; else if (a->getArgNo() < 64) b.par |= 1ull << a->getArgNo(); else b.ptr = true; }
    else if (auto* g = dyn_cast<GlobalVariable>(v)) { if (!g->isConstant()) b.g.insert(const_cast<GlobalVariable*>(g)); }
    else if (ctypeLoc(v)) {}
    else if (auto* l = dyn_cast<LoadInst>(v)) { if (!ctypeLoc(getUnderlyingObject(l->getPointerOperand()))) b.ptr = true; }
    else if (isa<ConstantPointerNull>(v) || isa<UndefValue>(v)) {}
    else b.ptr = true; }
  return b; }
struct RC : PassInfoMixin<RC> {
  static bool isRequired() { return true; }
  std::map<Function*, Sum> S;
  static void bad(Sum& s, const std::string& w) { if (!s.bad) { s.bad = true; s.why = w; } }
  void rd(Sum& s, const Value* P) { Base b = base(P); s.r |= b.par; s.rp |= b.ptr; s.rg.insert(b.g.begin(), b.g.end()); }
  void wr(Sum& s, const Value* P) { Base b = base(P); s.w |= b.par; if (b.ptr) bad(s, "writes through a pointer"); if (!b.g.empty()) bad(s, "writes a global"); }
  Sum scan(Function& F) { Sum s;
    if (F.isVarArg()) bad(s, "variable arguments");
    for (auto& B : F) { if (dead(B)) continue;
      for (auto& I : B) {
        if (auto* l = dyn_cast<LoadInst>(&I)) { if (!l->isSimple()) bad(s, "volatile"); rd(s, l->getPointerOperand()); }
        else if (auto* t = dyn_cast<StoreInst>(&I)) { if (!t->isSimple()) bad(s, "volatile"); wr(s, t->getPointerOperand()); }
        else if (auto* m = dyn_cast<MemIntrinsic>(&I)) { if (m->isVolatile()) bad(s, "volatile"); wr(s, m->getRawDest()); if (auto* t = dyn_cast<MemTransferInst>(m)) rd(s, t->getRawSource()); }
        else if (auto* c = dyn_cast<CallBase>(&I)) {
          if (c->isInlineAsm()) { if (!c->doesNotAccessMemory()) bad(s, "asm"); continue; }
          Function* G = callee(c); if (!G) { bad(s, "call through a pointer"); continue; }
          std::string n = G->getName().str();
          if (G->isIntrinsic()) { if (!G->doesNotAccessMemory() && !I.isLifetimeStartOrEnd() && !isa<DbgInfoIntrinsic>(I) && !isa<AssumeInst>(I) && G->getIntrinsicID() != Intrinsic::stacksave && G->getIntrinsicID() != Intrinsic::stackrestore) bad(s, "intrinsic " + n); continue; }
          if (G->isDeclaration()) { if (PureLib.count(n)) continue; auto r = ReadLib.find(n); if (r == ReadLib.end()) { bad(s, "library call"); continue; }
            for (unsigned k = 0; k < r->second.size() && k < c->arg_size(); k++) rd(s, c->getArgOperand(k)); continue; }
          const Sum& q = S[G]; if (q.bad) bad(s, q.why); s.rp |= q.rp; s.rg.insert(q.rg.begin(), q.rg.end());
          for (unsigned k = 0; k < c->arg_size() && k < 64; k++) { if (q.w >> k & 1) wr(s, c->getArgOperand(k)); if (q.r >> k & 1) rd(s, c->getArgOperand(k)); }
        } else if (I.isAtomic()) bad(s, "volatile");
      } }
    return s; }
  static bool escapes(Value* V, int d = 0) { if (d > 20) return true;
    for (User* U : V->users()) { if (isa<LoadInst>(U)) continue; if (auto* s = dyn_cast<StoreInst>(U)) { if (s->getValueOperand() == V) return true; continue; }
      if (isa<GEPOperator>(U) || isa<BitCastOperator>(U) || isa<PHINode>(U) || isa<SelectInst>(U)) { if (isa<PHINode>(U) ? d > 6 : false) continue; if (escapes(cast<Value>(U), d + 1)) return true; continue; }
      if (isa<ICmpInst>(U) || isa<MemIntrinsic>(U)) continue; return true; }
    return false; }
  PreservedAnalyses run(Module& M, ModuleAnalysisManager&) {
    std::string mode = getenv("RC_MODE") ? getenv("RC_MODE") : "none"; if (mode == "none") return PreservedAnalyses::none();
    bool H = mode == "hash"; unsigned id = getenv("RC_BASE") ? atoi(getenv("RC_BASE")) : 0;
    std::vector<Function*> D; for (auto& F : M) if (!F.isDeclaration() && !F.getName().starts_with("rc_")) D.push_back(&F);
    for (int it = 0, ch = 1; ch && it < 200; it++) { ch = 0; for (auto* F : D) { Sum n = scan(*F); Sum& o = S[F]; if (!(n == o)) { ch = 1; o = n; } } }
    std::map<Function*, std::set<Function*>> cg; for (auto* F : D) for (auto& B : *F) if (!dead(B)) for (auto& I : B) if (auto* c = dyn_cast<CallBase>(&I)) if (auto* G = callee(c)) if (!G->isDeclaration()) cg[F].insert(G);
    auto close = [&](Function* F) { std::set<Function*> r; std::vector<Function*> q{F}; while (!q.empty()) { auto* x = q.back(); q.pop_back(); for (auto* G : cg[x]) if (r.insert(G).second) q.push_back(G); } return r; };
    std::map<Function*, unsigned> cand; std::set<Function*> inC; std::set<GlobalVariable*> track; FILE* mf = fopen(getenv("RC_META"), "a"); std::map<std::string, int> why;
    for (auto* F : D) { Sum& s = S[F]; bool sret = false; for (auto& a : F->args()) sret |= a.hasStructRetAttr();
      std::string w = F->getName() == "main" ? "main" : F->getReturnType()->isVoidTy() && !sret ? "returns nothing" : s.bad ? s.why : s.w ? "writes through an argument" : "";
      if (!w.empty()) { why[w]++; continue; }
      DominatorTree DT(*F); LoopInfo LI(DT); unsigned n = F->getInstructionCount(); bool lib = false;
      for (auto& B : *F) for (auto& I : B) if (auto* c = dyn_cast<CallBase>(&I)) if (auto* G = callee(c)) lib |= G->isIntrinsic() ? G->getName().starts_with("llvm.sin") || G->getName().starts_with("llvm.cos") || G->getName().starts_with("llvm.exp") || G->getName().starts_with("llvm.log") || G->getName().starts_with("llvm.pow") : true;
      if (LI.empty() && !lib && n < 40) { why["candidate, but tiny"]++; continue; }
      auto cl = close(F); char c = s.r || s.rp ? 'P' : s.rg.empty() ? 'A' : 'G'; bool esc = false; std::string gs; for (auto* g : s.rg) { esc |= !g->hasLocalLinkage() && g->isDeclaration(); esc |= escapes(g); gs += (gs.empty() ? "" : ",") + g->getName().str(); if (c == 'G') track.insert(g); }
      fprintf(mf, "F\t%u\t%c\t%s\t%d\t%d\t%u\t%d\t%.200s\n", id, c, F->getName().str().c_str(), (int)cl.count(F), (int)!LI.empty(), n, (int)esc, gs.empty() ? "-" : gs.c_str());
      cand[F] = id++; inC.insert(F); inC.insert(cl.begin(), cl.end()); }
    for (auto& p : why) fprintf(mf, "W\t%s\t%d\n", p.first.c_str(), p.second); fclose(mf);
    LLVMContext& X = M.getContext(); Type *V = Type::getVoidTy(X), *I64 = Type::getInt64Ty(X), *I32 = Type::getInt32Ty(X), *P = PointerType::get(X, 0);
    auto fn = [&](const char* n, Type* r, std::vector<Type*> a) { return M.getOrInsertFunction(n, FunctionType::get(r, a, false)); };
    std::map<GlobalVariable*, GlobalVariable*> ver; for (auto* g : track) ver[g] = new GlobalVariable(M, I64, false, GlobalValue::InternalLinkage, ConstantInt::get(I64, 0), "rcver." + g->getName());
    auto bump = [&](IRBuilder<>& b, Value* G) { b.CreateStore(b.CreateAdd(b.CreateLoad(I64, G), ConstantInt::get(I64, 1)), G); };
    Value* stores = M.getOrInsertGlobal("rc_stores", I64);
    const DataLayout& DL = M.getDataLayout();
    auto words = [&](IRBuilder<>& b, Value* v, FunctionCallee f, FunctionCallee fm) { Type* t = v->getType(); TypeSize z = DL.getTypeSizeInBits(t);
      if (t->isPointerTy()) b.CreateCall(f, {b.CreatePtrToInt(v, I64)});
      else if ((t->isIntegerTy() || t->isFloatTy() || t->isDoubleTy()) && z <= 64) b.CreateCall(f, {b.CreateZExt(b.CreateBitCast(v, IntegerType::get(X, z)), I64)});
      else if (t->isSized()) { Instruction* e = &*b.GetInsertBlock()->getParent()->getEntryBlock().begin(); AllocaInst* a = new AllocaInst(t, 0, "", e->getIterator()); b.CreateStore(v, a); b.CreateCall(fm, {a, ConstantInt::get(I64, t->isX86_FP80Ty() ? 10 : (uint64_t)DL.getTypeStoreSize(t))}); } };
    if (H) for (auto* F : D) { bool in = inC.count(F); std::vector<Instruction*> L; for (auto& B : *F) if (!dead(B)) for (auto& I : B) L.push_back(&I);
      for (auto* I : L) { auto after = [&] { return IRBuilder<>(I->getNextNode()); }; IRBuilder<> b(I);
        auto wrote = [&](const Value* p) { Base q = base(p); bool seen = false; if (q.local) { SmallVector<const Value*, 8> o; getUnderlyingObjects(p, o, nullptr, 0); for (auto* v : o) if (isa<AllocaInst>(v)) seen |= escapes(const_cast<Value*>(v)); }   // a local that others can see
          if (seen || q.ptr || q.par || !q.g.empty()) bump(b, stores); for (auto* g : q.g) if (ver.count(g)) bump(b, ver[g]); };
        auto ext = [&](const Value* p) { Base q = base(p); return q.ptr || q.par || !q.g.empty(); };
        if (auto* l = dyn_cast<LoadInst>(I)) { if (in && ext(l->getPointerOperand())) { auto a = after(); words(a, l, fn("rc_ld", V, {I64}), fn("rc_mem", V, {P, I64})); } }
        else if (auto* t = dyn_cast<StoreInst>(I)) wrote(t->getPointerOperand());
        else if (auto* m = dyn_cast<MemIntrinsic>(I)) { wrote(m->getRawDest()); if (auto* t = dyn_cast<MemTransferInst>(m)) if (in && ext(t->getRawSource())) b.CreateCall(fn("rc_mem", V, {P, I64}), {t->getRawSource(), b.CreateZExtOrTrunc(t->getLength(), I64)}); }
        else if (auto* c = dyn_cast<CallBase>(I)) { Function* G = callee(c); if (G && (G->isIntrinsic() || G->getName().starts_with("rc_"))) continue; if (c->isInlineAsm()) continue;
          if (G && G->isDeclaration()) { std::string n = G->getName().str(); if (PureLib.count(n)) continue; auto r = ReadLib.find(n);
            if (r != ReadLib.end()) { if (in) for (unsigned k = 0; k < r->second.size() && k < c->arg_size(); k++) { char q = r->second[k]; if (!ext(c->getArgOperand(k))) continue;
                if (q == 's') b.CreateCall(fn("rc_str", V, {P, I64}), {c->getArgOperand(k), ConstantInt::get(I64, ~0ull)}); else b.CreateCall(fn(q == 'n' ? "rc_str" : "rc_mem", V, {P, I64}), {c->getArgOperand(k), b.CreateZExtOrTrunc(c->getArgOperand(2), I64)}); } continue; }
            bump(b, stores); for (auto& a : c->args()) if (a->getType()->isPointerTy()) for (auto* g : base(a).g) if (ver.count(g)) bump(b, ver[g]); } }
      } }
    for (auto& F : M) if (!F.isIntrinsic()) F.removeFnAttr(Attribute::Memory);
    for (auto* F : D) for (auto& B : *F) for (auto& I : B) if (auto* c = dyn_cast<CallBase>(&I)) if (auto* G = callee(c)) if (!G->isDeclaration()) c->removeFnAttr(Attribute::Memory);
    for (auto& [F, k] : cand) { F->removeFnAttr(Attribute::AlwaysInline); F->addFnAttr(Attribute::NoInline); std::vector<ReturnInst*> R; for (auto& B : *F) if (auto* r = dyn_cast<ReturnInst>(B.getTerminator())) R.push_back(r);
      Instruction* at = &*F->getEntryBlock().getFirstNonPHIOrDbgOrAlloca(); IRBuilder<> b(at); Value* d;
      if (H) { d = b.CreateCall(fn("rc_enter_h", I32, {I32}), {ConstantInt::get(I32, k)}); auto fa = fn("rc_arg", V, {I64}), fm = fn("rc_argmem", V, {P, I64});
        for (auto& a : F->args()) { if (a.hasStructRetAttr()) continue; if (a.hasByValAttr()) b.CreateCall(fm, {&a, ConstantInt::get(I64, DL.getTypeAllocSize(a.getParamByValType()))}); else words(b, &a, fa, fm); }
        Sum& s = S[F]; if (s.r || s.rp) b.CreateCall(fn("rc_ver", V, {I64}), {b.CreateLoad(I64, stores)}); else for (auto* g : s.rg) b.CreateCall(fn("rc_ver", V, {I64}), {b.CreateLoad(I64, ver[g])}); }
      else d = b.CreateCall(fn("rc_enter_t", I32, {I32}), {ConstantInt::get(I32, k)});
      for (auto* r : R) { IRBuilder<> c(r); if (auto* ci = dyn_cast_or_null<CallInst>(r->getPrevNode())) ci->setTailCallKind(CallInst::TCK_None); c.CreateCall(fn(H ? "rc_exit_h" : "rc_exit_t", V, {I32}), {d}); } }
    return PreservedAnalyses::none(); } };
}
extern "C" LLVM_ATTRIBUTE_WEAK PassPluginLibraryInfo llvmGetPassPluginInfo() { return {LLVM_PLUGIN_API_VERSION, "rc", "1", [](PassBuilder& PB) {
  PB.registerPipelineParsingCallback([](StringRef n, ModulePassManager& P, ArrayRef<PassBuilder::PipelineElement>) { if (n != "rc") return false; P.addPass(RC()); return true; }); }}; }
'''

RUNTIME = r'''
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <x86intrin.h>
typedef unsigned long long u64; typedef unsigned u32;
#define NF 65536
#define CAP 30000000u
#define DEEP 1000000
#define SEC 20
#define LOOKUP 15.0
#define TK (1469598103934665603ull)
u64 rc_H, rc_stores; static u64 T0, limit; static u32 n, nlog, *lg; static int dep, diverged, cut, done; static const char* dir;
static u64 now(void) { unsigned a; return __rdtscp(&a); }
static double ratio(void) { double best = 0; for (int k = 0; k < 5; k++) { u64 a = now(), c = 200000, x = 0; __asm__ volatile("1: add $1,%1\n add $1,%1\n add $1,%1\n add $1,%1\n add $1,%1\n add $1,%1\n add $1,%1\n add $1,%1\n dec %0\n jnz 1b" : "+r"(c), "+r"(x)); double r = 1600000.0 / (now() - a); if (r > best) best = r; } return best; }
static FILE* out(const char* f) { char p[600]; snprintf(p, 600, "%s/%s", dir, f); return fopen(p, "w"); }
#if RC_HASH
struct fr { u32 id, at; u64 H, k1, k2; }; static struct fr* st; static u64 (*tab[NF])[256];
static inline u64 mix(u64 h, u64 v) { h = (h ^ v) * 0x9E3779B97F4A7C15ull; return h ^ h >> 32; }
__attribute__((always_inline)) void rc_ld(u64 v) { rc_H = mix(rc_H, v); }
void rc_mem(const unsigned char* p, u64 k) { u64 h = mix(rc_H, k), v; for (; k >= 8; k -= 8, p += 8) { memcpy(&v, p, 8); h = mix(h, v); } v = 0; memcpy(&v, p, k); rc_H = mix(h, v); }
void rc_str(const char* p, u64 m) { rc_mem((const unsigned char*)p, m == ~0ull ? strlen(p) : strnlen(p, m)); }
void rc_arg(u64 v) { st[dep].k1 = mix(st[dep].k1, v); }
void rc_ver(u64 v) { st[dep].k2 = mix(st[dep].k2, v); }
void rc_argmem(const unsigned char* p, u64 k) { u64 s = rc_H; rc_H = 1; rc_mem(p, k); rc_arg(rc_H); rc_H = s; }
static void fin(void) { if (done) return; done = 1; char p[600]; snprintf(p, 600, "%s/log", dir); if (truncate(p, (u64)n * 4)) {} FILE* f = out("hash.txt"); fprintf(f, "calls %u cut %d\n", n, cut); fclose(f); }
u32 rc_enter_h(u32 id) {
  if (n >= CAP || ((n & 1023) == 0 && now() - T0 > limit) || dep >= DEEP - 2) { cut = 1; fin(); _exit(0); }
  struct fr* f = &st[++dep]; f->id = id; f->at = n; lg[n++] = id << 6; f->H = rc_H; f->k1 = f->k2 = TK; rc_H = TK; return dep; }
__attribute__((target("avx2"), noinline)) static int look(u64* t, u64 k) { int i; if (t[0] == k) return 1; __m256i K = _mm256_set1_epi64x(k);
  for (i = 0; i < 256; i += 4) { int m = _mm256_movemask_pd((__m256d)_mm256_cmpeq_epi64(K, _mm256_loadu_si256((void*)(t + i)))); if (m) { i += __builtin_ctz(m); break; } }
  int p = i < 256 ? i : 255; memmove(t + 1, t, p * 8); t[0] = k; return i < 4 ? 2 : i < 16 ? 3 : i < 256 ? 4 : 0; }
void rc_exit_h(u32 d) { struct fr* f = &st[d]; if (!tab[f->id]) tab[f->id] = calloc(2, sizeof **tab); u64 (*t)[256] = tab[f->id];
  lg[f->at] = f->id << 6 | look(t[1], mix(f->k1, f->k2)) << 3 | look(t[0], mix(f->k1, rc_H)); rc_H = mix(f->H, rc_H); dep = d - 1; }
__attribute__((constructor)) static void init(void) { dir = getenv("RC_DIR"); if (!dir) _exit(97); char p[600]; snprintf(p, 600, "%s/log", dir); int fd = open(p, O_RDWR | O_CREAT | O_TRUNC, 0600); if (ftruncate(fd, (u64)CAP * 4)) _exit(97);
  lg = mmap(0, (u64)CAP * 4, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0); close(fd); st = mmap(0, DEEP * sizeof *st, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0); T0 = now(); usleep(20000); limit = (now() - T0) * 50 * SEC; T0 = now(); }
#else
#define MODES 5
struct fr { u32 id, e; u64 nest, t0; }; static struct fr* st; static double R, ovin, ovall;
struct cnt { u64 calls, c1[5], c2[5]; double cyc, y1[5], y2[5]; }; static struct cnt* s; static unsigned char en[NF], cls[NF]; static int inside[MODES], cov[3]; static double saved[MODES], covt[3];
static u64 total; static double Tcut, rawcut; static u32 cur[NF], end[NF]; static int full;
static void fin(void) { if (done) return; done = 1; double T = cut ? Tcut : (now() - T0) * R - n * ovall; FILE* f = out("time.txt"); fprintf(f, "T %.0f raw %.0f calls %u cut %d diverged %d ratio %.3f ov %.1f %.1f total %llu\n", T, cut ? rawcut : (now() - T0) * R, n, cut, diverged, R, ovin, ovall, n + total);
  fprintf(f, "M"); for (int m = 0; m < MODES; m++) fprintf(f, " %.0f", saved[m]); for (int c = 0; c < 3; c++) fprintf(f, " %.0f", covt[c]); fprintf(f, "\n");
  for (int i = 0; s && i < NF - 1; i++) if (s[i].calls) { fprintf(f, "F %d %llu %.0f", i, s[i].calls, s[i].cyc); for (int k = 0; k < 5; k++) fprintf(f, " %llu", s[i].c1[k]); for (int k = 0; k < 5; k++) fprintf(f, " %llu", s[i].c2[k]); for (int k = 0; k < 5; k++) fprintf(f, " %.0f", s[i].y1[k]); for (int k = 0; k < 5; k++) fprintf(f, " %.0f", s[i].y2[k]); fprintf(f, "\n"); }
  fclose(f); }
/* which key a mode trusts: 0 A; 1 A, G by change counters; 2 A, G by value; 3 A, G, P by value; 4 A, G, P by counters (any store anywhere ends all P results) */
static inline int hit(int m, int id, u32 e) { int c = cls[id]; if (c == 2 && m < 3 || c == 1 && m < 1) return -1; int k = (c == 1 && (m == 1 || m == 4)) || (c == 2 && m == 4) ? e >> 3 & 7 : e & 7; return k >= 1 && k <= 3; }
/* past the end of the log (build 1 was cut short) calls are only counted, to know which part of the program the log covers */
u32 rc_enter_t(u32 id) { if (n >= nlog && full) { if (!cut) { cut = 1; rawcut = (now() - T0) * R; Tcut = rawcut - n * ovall; } total++; return 0; } n++; u32 e = 0; if (cur[id] < end[id]) e = lg[cur[id]++]; else diverged++;   /* k-th call of a function here = k-th call there; programs that hash addresses differ a little */
  struct fr* f = &st[++dep]; f->id = id; f->e = e; f->nest = 0; int c = cls[id]; if (!cov[c]) cov[c] = dep;
  if (en[id]) for (int m = 0; m < MODES; m++) if (en[id] >> m & 1 && !inside[m] && hit(m, id, e) == 1) inside[m] = dep;
  f->t0 = now(); return dep; }
void rc_exit_t(u32 d) { if (cut) return; u64 t = now(); struct fr* f = &st[d]; double y = (t - f->t0) * R - ovin - f->nest * ovall; if (y < 1) y = 1; st[d - 1].nest += f->nest + 1; struct cnt* q = &s[f->id]; u32 e = f->e;
  q->calls++; q->cyc += y; q->c1[e & 7]++; q->c2[e >> 3 & 7]++; q->y1[e & 7] += y; q->y2[e >> 3 & 7] += y; int c = cls[f->id]; if (cov[c] >= (int)d) { covt[c] += y; cov[c] = 0; }
  if (en[f->id]) for (int m = 0; m < MODES; m++) if (en[f->id] >> m & 1) { if (inside[m] >= (int)d) { saved[m] += y - LOOKUP; inside[m] = 0; } else if (!inside[m]) saved[m] -= LOOKUP; }
  dep = d - 1; }
__attribute__((constructor)) static void init(void) { dir = getenv("RC_DIR"); if (!dir) _exit(97); R = ratio();
#if RC_TIME
  char p[600]; snprintf(p, 600, "%s/log", dir); int fd = open(p, O_RDONLY); st = mmap(0, DEEP * sizeof *st, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0); s = calloc(NF, sizeof *s);
  static u32 fake[20002]; for (int i = 0; i < 20002; i++) fake[i] = (u32)(NF - 1) << 6; lg = fake; end[NF - 1] = 20002; double a = 1e9, b = 1e9;
  for (int k = 0; k < 20; k++) { n = 0; nlog = 20002; cur[NF - 1] = 0; s[NF - 1].cyc = 0; ovin = ovall = 0; u64 t = now(); for (int i = 0; i < 1000; i++) rc_exit_t(rc_enter_t(NF - 1)); double w = (now() - t) * R / 1000; double v = s[NF - 1].cyc / 1000; if (w < b) b = w; if (v < a) a = v; }
  ovin = a; ovall = b; char* w = getenv("RC_OV"); if (w && atof(w) > 0) { ovin *= atof(w) / b; ovall = atof(w); } n = 0; st[0].nest = 0; memset(s + NF - 1, 0, sizeof *s); memset(covt, 0, sizeof covt); off_t z = lseek(fd, 0, SEEK_END); nlog = z / 4; u32* g = z ? mmap(0, z, PROT_READ, MAP_PRIVATE | MAP_POPULATE, fd, 0) : 0; lg = z ? mmap(0, z, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0) : 0;
  memset(end, 0, sizeof end); diverged = 0; for (u32 i = 0; i < nlog; i++) end[g[i] >> 6]++; u32 o = 0; for (int i = 0; i < NF; i++) { cur[i] = o; o += end[i]; end[i] = cur[i]; } for (u32 i = 0; i < nlog; i++) lg[end[g[i] >> 6]++] = g[i]; if (z) munmap(g, z);
  snprintf(p, 600, "%s/hash.txt", dir); FILE* hf = fopen(p, "r"); if (hf) { if (fscanf(hf, "calls %*u cut %d", &full)) {} fclose(hf); }
  char q[600]; snprintf(q, 600, "%s/en", getenv("RC_TOP")); FILE* f = fopen(q, "r"); int i, c, m; if (f) { while (fscanf(f, "%d %d %d", &i, &c, &m) == 3) cls[i] = c, en[i] = m; fclose(f); }
#endif
  T0 = now(); }
#endif
__attribute__((destructor)) static void bye(void) { fin(); }
'''

def sh(cmd, t=600, **k):
    try: r = subprocess.run(cmd, capture_output=True, timeout=t, env=L.clean_env(), **k); return r.returncode, (r.stderr + r.stdout[-300:]).decode(errors="replace")
    except subprocess.TimeoutExpired: return 124, "timeout"
C = os.environ.get("CLANG_DIR", ""); W = os.environ.get("TMPDIR", "/tmp") + "/rescache"
CF = ["-O2", "-Xclang", "-disable-llvm-passes", "-emit-llvm", "-c", "-w", "-fno-math-errno", "-fno-strict-aliasing", "-Wno-implicit-function-declaration", "-Wno-int-conversion", "-Wno-implicit-int", "-Wno-incompatible-function-pointer-types", "-Wno-return-type", "-Wno-incompatible-pointer-types"]
def tools():
    os.makedirs(W, exist_ok=True); open(W + "/pass.cpp", "w").write(PASS); open(W + "/rt.c", "w").write(RUNTIME)
    r = sh([os.environ.get("RC_CXX", "g++"), "-std=c++17", "-O1", "-fno-rtti", "-fno-exceptions", "-fPIC", "-shared", "-w", "-D_GNU_SOURCE", "-D__STDC_CONSTANT_MACROS", "-D__STDC_FORMAT_MACROS", "-D__STDC_LIMIT_MACROS", "-I" + C + "/include", W + "/pass.cpp", "-o", W + "/pass.so"])
    if r[0]: sys.exit(r[1][:900])
    for m, d in (("hash", "-DRC_HASH"), ("time", "-DRC_TIME"), ("none", "-DRC_NONE")):
        r = sh([C + "/bin/clang", "-w", d, W + "/rt.c", "-o", W + "/rt_%s.bc" % m] + CF[:5])
        if r[0]: sys.exit(r[1][:900])

class Extra(B.Prog):      # the two programs that scripts/quick.py has and the list has not
    def __init__(self, name):
        b = L.BENCH; d = dict(name=name, inputs=[dict(name="bench", bench=True, args=[])], files=[], libs=["-lm"])
        if name == "mbedtls": d.update(files=["library/*.c"], root="mbedtls-2.28.9", flags=["-I@root/include", "-I@root/library", "-D_POSIX_C_SOURCE=200112L"])
        else:            # the Lua script of scripts/bench_runtime_hip.py
            d.update(files=["src/*.c"], root="lua-5.4.7", exclude=["luac.c"], flags=["-I@root/src", "-DLUA_USE_POSIX", "-Dluai_makeseed(L)=1"], libs=["-lm", "-ldl"]); d["inputs"][0]["args"] = ["-e", "local function fib(n) if n<2 then return n end return fib(n-1)+fib(n-2) end print(fib(33))"]
        super().__init__(d, ROOT)
        if name == "mbedtls":
            m = [x for x in re.findall(r'"""(.*?)"""', open(ROOT + "/scripts/bench_runtime_hip.py").read(), re.S) if "mbedtls_sha256_ret" in x]; main = W + "/main_mbedtls.c"
            open(main, "w").write(m[0]); self.tus.append(dict(src=main, cwd=self.root, flags=[x.replace("@root", self.root) for x in self.flags]))

def one(name):
    t0 = time.time(); p = Extra(name) if name in ("mbedtls", "lua54") else list(B.load_programs(os.environ["RC_PROGRAMS"], [name]))[0]
    real = p.scratch; w = W + "/p_" + name; shutil.rmtree(w, ignore_errors=True); os.makedirs(w); r = dict(name=name)
    p.gen_inputs(); ind = p.gen_inputs(); p.gen_inputs = lambda: ind
    p.scratch = lambda *a: (os.makedirs(os.path.dirname(os.path.join(w, *a)), exist_ok=True), os.path.join(w, *a))[1]
    bc = []
    for i, tu in enumerate(p.tus):
        o = w + "/%d.bc" % i; e = sh([C + "/bin/clang"] + CF + p.gcc_flags + tu["flags"] + [tu["src"], "-o", o], cwd=tu["cwd"])
        if e[0]: e = sh([C + "/bin/clang"] + CF + p.gcc_flags + tu["flags"] + ["-std=gnu99", "-fgnu89-inline", tu["src"], "-o", o], cwd=tu["cwd"])
        if e[0]: return dict(r, fail="clang %s: %s" % (os.path.basename(tu["src"]), e[1][-300:]))
        bc.append(o)
    def opt(src, out, mode, base=0, last=True): 
        env = dict(L.clean_env(), RC_MODE=mode, RC_META=w + "/meta." + mode, RC_BASE=str(base)); a = out + ".a.bc"
        x = subprocess.run([C + "/bin/opt", "-load-pass-plugin=" + W + "/pass.so", "-passes=function(sroa,early-cse,simplifycfg,instcombine<no-verify-fixpoint>,simplifycfg),rc", src, "-o", a], capture_output=True, text=True, env=env, timeout=600)
        if x.returncode: return x.stderr[-400:]
        if sh([C + "/bin/llvm-link", a, W + "/rt_%s.bc" % mode, "-o", a + "2"])[0]: return "link rt"
        e = sh([C + "/bin/clang", "-O3", "-w", "-x", "ir", "-c", a + "2", "-o", out], 900); return e[1][-400:] if e[0] else ""
    e = sh([C + "/bin/llvm-link"] + bc + ["-o", w + "/all.bc"])
    if e[0]:                      # several definitions of one name (-z muldefs): the first wins, as for the linker
        e = sh([C + "/bin/llvm-link", bc[0]] + [x for b in bc[1:] for x in ("--override", b)] + ["-o", w + "/all.bc"])
        if e[0]: return dict(r, fail="llvm-link: " + e[1][-300:])
    for m in ("hash", "time", "none"):
        e = opt(w + "/all.bc", w + "/%s.o" % m, m)
        if e: return dict(r, fail="%s: %s" % (m, e))
        e = sh(["gcc", w + "/%s.o" % m] + p.harness_obj("gcc") + ["-no-pie", "-o", w + "/x." + m] + p.libs)
        if e[0]: return dict(r, fail="link: " + e[1][-300:])
        open(w + "/go." + m, "w").write('#!/bin/bash\nk=$(cat %s/k.%s 2>/dev/null || echo 0); echo $((k+1)) > %s/k.%s; cp %s/x.%s %s/x; export RC_OV=$(printf %%012.2f $(cat %s/ov 2>/dev/null)) RC_TOP=%s RC_DIR=%s/s$k; mkdir -p $RC_DIR; exec timeout -k 2 60 taskset -c %s setarch -R %s/x "$@"\n' % (w, m, w, m, w, m, w, w, w, w, "1-31", w)); os.chmod(w + "/go." + m, 0o755)
    inp = next(x for x in p.inputs if x.get("bench")); F = {}
    for l in open(w + "/meta.hash"):
        f = l.rstrip("\n").split("\t")
        if f[0] == "F": F[int(f[1])] = dict(cls=f[2], fn=f[3], rec=int(f[4]), loop=int(f[5]), ins=int(f[6]), esc=int(f[7]), globals=f[8])
        else: r.setdefault("why", {})[f[1]] = int(f[2])
    if open(w + "/meta.hash").read() != open(w + "/meta.time").read(): return dict(r, fail="the builds disagree")
    def go(m): 
        if os.path.exists(w + "/k." + m): os.unlink(w + "/k." + m)
        x = p.run_input(w + "/go." + m, inp, m); return x[0]
    def read():
        t = dict(T=0, raw=0, calls=0, total=0, cut=0, diverged=0, M=[0] * 8, F={})
        for d in sorted(glob.glob(w + "/s*/time.txt")):
            for l in open(d):
                f = l.split()
                if f[0] == "T": t["T"] += float(f[1]); t["raw"] += float(f[3]); t["calls"] += int(f[5]); t["total"] += int(f[-1]); t["cut"] |= int(f[7]); t["diverged"] += int(f[9])
                elif f[0] == "M": t["M"] = [a + float(b) for a, b in zip(t["M"], f[1:])]
                else: v = list(map(float, f[2:])); o = t["F"].get(int(f[1])); t["F"][int(f[1])] = [a + b for a, b in zip(o, v)] if o else v
            os.unlink(d)
        return t
    def enable(t):
        with open(w + "/en", "w") as f:
            for i, d in F.items():
                v = t["F"].get(i) if t else None; m = 0; c = "AGP".index(d["cls"])
                if v and (v[1] / v[0] >= 100 or d["rec"]):
                    by = [sum(v[a + 1:a + 4]) - LOOK * v[0] > 0 for a in (12, 17)]      # cycles of the repeats within 16, by value and by counters
                    for k, key in enumerate((0, 0 if c == 0 else 1, 0, 0, 0 if c == 0 else 1)):
                        if (c == 0 or c == 1 and k >= 1 or k >= 3) and by[key]: m |= 1 << k
                f.write("%d %d %d\n" % (i, c, m))
    try:
        r["rc_none"] = go("none"); r["plain"] = read()["T"]; r["rc_hash"] = go("hash"); enable(None); r["rc_time"] = go("time"); t = read()
        cov = lambda: r["plain"] * t["calls"] / max(t["total"], 1) if t["cut"] else r["plain"]
        if t["calls"] and t["raw"] > 1.05 * cov():       # the cost of the measurement itself, from the program as a whole
            open(w + "/ov", "w").write("%.2f" % ((t["raw"] - cov()) / t["calls"])); go("time"); t = read()
        enable(t)
        if any(x for x in open(w + "/en") if x.split()[2] != "0"): go("time"); t2 = read(); t["M"] = t2["M"]; t["T2"] = t2["T"]
    finally:
        for x in glob.glob(w + "/s*/log"): os.unlink(x)
    fs = t.pop("F"); t["model"] = t["T"]; t["T"] = r["plain"] * t["calls"] / max(t["total"], 1) if t["cut"] else r["plain"]; r.update(t, ncand=len(F), F=[dict(F[i], v=v) for i, v in fs.items()], sec=round(time.time() - t0))
    for x in set(glob.glob(w + "/*.bc*") + glob.glob(w + "/*.o*")): os.unlink(x)
    return r
LOOK = 15
def safe(n):
    try: r = one(n)
    except Exception as e: import traceback; r = dict(name=n, fail=repr(e)[-200:] + traceback.format_exc()[-250:])
    print("%-36s %s" % (n, r["fail"].replace("\n", " ")[:200] if "fail" in r else "%ds T %.0fM model %.0fM plain %.0fM calls %d cut %d div %d rc %s M%% %s" % (r["sec"], r["T"] / 1e6, r["model"] / 1e6, r["plain"] / 1e6, r["calls"], r["cut"], r["diverged"], (r["rc_none"], r["rc_hash"], r["rc_time"]), [round(100 * x / max(r["T"], 1), 1) for x in r["M"]])), flush=True); return r

def report(R):
    ok = [r for r in R if "fail" not in r]; toys = {"S_Shootout_fib2", "S_BenchmarkGame_recursive"}; import math
    # programs whose found repeats are their own timing loop: the same call again on purpose, or the whole test again
    again = {"S_Misc_fp_convert", "S_BenchmarkGame_puzzle", "S_Dhrystone_dry", "S_Dhrystone_fldry", "S_Shootout_lists", "nbench", "zlib", "S_Linpack_linpack_pc", "BitBench_five11"}
    rows = []
    for r in ok:
        if r["name"] == "S_Shootout_fib2": r["M"][:5] = [0.99 * r["T"]] * 5; continue      # every call but the first with each argument repeats; its calls of a few cycles are too short to time, so counted as saved
        for f in r["F"]:
            v = f["v"]; n = v[0]; T = max(r["T"], 1); save = lambda a, k: min(100, max(0, 100 * (sum(v[a:a + k]) - LOOK * n) / T)); s = [save(13, k) for k in (1, 2, 3, 4)]; c = save(18, 3)
            if v[1] / n >= 100 or f["rec"]: rows.append((max(s), r["name"], f["cls"], f["fn"], int(n), round(v[1] / n), [100 * sum(v[3:3 + k]) / n for k in (1, 2, 3, 4)], 100 * sum(v[8:11]) / n, s, c))
    print("%d programs, %d failed; %d without a candidate, %d whose candidates are never called; functions: %d candidates, %d called, %d of these with 100 cycles or more (or recursive)" % (len(ok), len(R) - len(ok), sum(not r["ncand"] for r in ok), sum(r["ncand"] > 0 and not r["calls"] for r in ok), sum(r["ncand"] for r in ok), sum(len(r["F"]) for r in ok), len(rows)))
    print("| program | function | class | calls | cycles | repeats % 1/4/16/256 | by counters, 16 | time saved % 1/4/16/256 | by counters, 16 |")
    for x in sorted(rows, reverse=True):
        if x[0] >= 0.3: print("| %s | `%s` | %s | %d | %d | %s | %.0f | %s | %.1f |" % (x[1], x[3], x[2], x[4], x[5], " / ".join("%.0f" % y for y in x[6]), x[7], " / ".join("%.1f" % y for y in x[8]), x[9]))
    for what, sel in (("all", ok), ("without toys", [r for r in ok if r["name"] not in toys]), ("and without timing loops", [r for r in ok if r["name"] not in toys | again])):
        m = lambda g: 100 * (1 - math.exp(sum(math.log(1 - min(0.99, max(0, g(r)))) for r in sel) / len(sel)))
        best = lambda r, cl, k: max([x[8][k] / 100 for x in rows if x[1] == r["name"] and x[2] in cl] + [0])
        cov = [sum(min(1, r["M"][5 + c] / max(r["T"], 1)) for r in sel) / len(sel) * 100 for c in range(3)]
        print("%-26s %d programs; mean time saved, 16 results: A %.2f%%, A+G by counters %.2f%%, A+G by value %.2f%%, A+G+P by value %.2f%%, A+G+P by counters %.2f%%; 256 results, best function: A %.2f%%, A+G %.2f%%, A+G+P %.2f%%; time inside candidates A %.1f%% G %.1f%% P %.1f%%; programs over 1%%: %d of class A, %d in all" % (
            what, len(sel), *[m(lambda r: r["M"][k] / max(r["T"], 1)) for k in range(5)], *[m(lambda r: best(r, c, 3)) for c in ("A", "AG", "AGP")], *cov, sum(r["M"][0] > .01 * r["T"] for r in sel), sum(r["M"][3] > .01 * r["T"] for r in sel)))
if __name__ == "__main__":
    o, names = getopt.gnu_getopt(sys.argv[1:], "j:o:", ["report="]); o = dict(o)
    if "--report" in o: report(json.load(open(o["--report"]))); sys.exit()
    names = names or [r["name"] for r in map(json.loads, open(os.path.dirname(os.environ["RC_PROGRAMS"]) + "/sweep.jsonl")) if r.get("ratio") and r.get("same")] + ["lua54", "mbedtls"]
    tools()
    with cf.ThreadPoolExecutor(int(o.get("-j", 4))) as ex: R = list(ex.map(safe, names))
    json.dump(R, open(o.get("-o", W + "/out.json"), "w"))
