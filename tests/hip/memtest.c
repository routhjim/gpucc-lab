/* Loaded values tested where they lie (`testb $imm,1(m)`, `cmpl $0,(m)`), extensions of extensions (src/gpu_ir_opt2k.cuh, o2f_ext2 in src/gpu_ir_latefold.cuh),
   and look-alikes: masks over two bytes, values read again, signed compares, volatile objects, the last bytes in front of an unmapped page. */
#define _GNU_SOURCE
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#define NI __attribute__((noinline))
typedef unsigned char u8; typedef signed char s8; typedef unsigned short u16; typedef unsigned u32; typedef unsigned long u64; typedef long s64;
static u64 h = 1469598103934665603ul; static void mix(s64 v) { h = (h ^ (u64)v) * 1099511628211ul; h ^= h >> 29; }
#define MASK(N, T, M) NI static int N(const T *p, s64 i) { if (p[i] & (M)) return 3; return 4; } NI static int N##v(const T *p, s64 i) { return (p[i] & (M)) != 0; } \
  NI static int N##l(const T *p, int n) { int c = 0, i; for (i = 0; i < n; i++) { if (p[i] & (M)) continue; c += i; } return c; }
MASK(w1, u16, 1) MASK(w80, u16, 0x80) MASK(wff, u16, 0xff) MASK(w100, u16, 0x100) MASK(w2000, u16, 0x2000) MASK(w8000, u16, 0x8000) MASK(wff00, u16, 0xff00) MASK(w9001, u16, 0x9001) MASK(wall, u16, 0xffff)
MASK(s2000, short, 0x2000) MASK(s8000, short, 0x8000) MASK(b46, u8, 0x46) MASK(b80, u8, 0x80) MASK(c80, s8, 0x80) MASK(i2000, int, 0x2000) MASK(itop, u32, 0x80000000u)
#define CMP(N, T, K) NI static int N(const T *p, s64 i) { int r = 0; if (p[i]) r |= 1; if (p[i] == (K)) r |= 2; if (p[i] < (K)) r |= 4; if (p[i] > (K)) r |= 8; if ((s64)p[i] > (s64)(K)) r |= 16; if ((u64)p[i] >= (u64)(K)) r |= 32; return r; }
CMP(cu8, u8, 200) CMP(cs8, s8, -5) CMP(cu16, u16, 40000) CMP(cs16, short, -300) CMP(cu32, u32, 2000000000u) CMP(cu32b, u32, 3000000000u) CMP(cs32, int, -7) CMP(cs32p, int, 100000)
NI static u64 again(const u16 *p, s64 i) { u64 v = p[i]; if (v & 0x2000) return v; return v * 3; }                       /* the value is read again */
NI static int vola(volatile u16 *p) { int r = 0; if (*p & 0x2000) r = 1; if (*p & 1) r += 2; return r; }
NI static int spaces(const char *s, const u16 *const *t) { int n = 0; char c; while ((c = *s++) != 0) { if ((*t)[(u8)c] & 0x2000) continue; n++; } return n; }
NI static s64 ext1(const char *p, s64 *o) { char c = p[0]; int i = c; u8 u = (u8)c; u32 w = u; o[0] = i; o[1] = w; o[2] = (s8)w; o[3] = (u16)(short)c; return (u8)(char)p[1] + (s8)(u8)p[2] * 256; }
NI static u64 ext2(u64 x) { u8 a = (u8)(s8)x; s8 b = (s8)(u8)(x >> 8); u16 c = (u16)(short)(x >> 16); int d = (int)(u32)(x >> 24); return a + (u64)(s64)b * 3 + c * 5ul + (u64)(s64)d * 7; }
NI static u64 ext3(s64 x) { short s = (short)x; u8 b = (u8)s; u16 w = (u16)(s8)x; u32 z = (u32)(int)(u16)x; return (u64)(s64)s * 11 + b * 13ul + w * 17ul + z * 19ul; }
NI static int stored(u16 *p, int v) { *p = (u16)v; if (*p & 0x4000) return 1; p[1] = (u16)(v >> 3); return (p[1] & 0x10) != 0 ? 2 : 3; }
NI static int between(u16 *p, u16 *q) { u16 v = *p; *q = 0x2000; if (v & 0x2000) return 5; return 6; }                 /* a store in between may hit it */
struct bits { u32 a : 3, b : 9, c : 1; u16 f; u8 g; u32 n; }; NI static int fields(const struct bits *b) { int r = b->c; if (b->f & 0x200) r += 2; if (b->g & 9) r += 4; if (b->b == 0) r += 8; if (b->n) r += 16; return r; }
int main(void) {
    char *m = mmap(0, 8192, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0), *e = m + 4096; mprotect(e, 4096, PROT_NONE); u32 x = 9; int i, k; s64 o[4];
    static const u64 sp[] = {0, 1, 0x7f, 0x80, 0xff, 0x100, 0x1fff, 0x2000, 0x7fff, 0x8000, 0xffff, 0x10000, 0x7fffffff, 0x80000000ul, 0xffffffff, 200, 0xfb, 40000, 0xfed4, 2000000000ul, 3000000000ul, 0xfffffff9ul, 100000, 0x9001};
    for (k = 0; k < 400; k++) { u64 v = k < 24 ? sp[k] : (x = x * 1103515245u + 12345u, x ^ (x >> 11)); u16 *w = (u16 *)e; u8 *b = (u8 *)e; u32 *d = (u32 *)e; w[-1] = (u16)v;
#define D3(N, p) mix(N(p, -1) * 8 + N##v(p, -1)); mix(N##l((p) - 40, 40))
        D3(w1, w); D3(w80, w); D3(wff, w); D3(w100, w); D3(w2000, w); D3(w8000, w); D3(wff00, w); D3(w9001, w); D3(wall, w); D3(s2000, (short *)w); D3(s8000, (short *)w);
        mix(cu16(w, -1)); mix(cs16((short *)w, -1)); mix((s64)again(w, -1)); mix(vola(w - 1)); b[-1] = (u8)v; D3(b46, b); D3(b80, b); D3(c80, (s8 *)b); mix(cu8(b, -1)); mix(cs8((s8 *)b, -1));
        d[-1] = (u32)v; D3(i2000, (int *)d); D3(itop, d); mix(cu32(d, -1)); mix(cu32b(d, -1)); mix(cs32((int *)d, -1)); mix(cs32p((int *)d, -1));
        for (i = 0; i < 4; i++) e[-4 + i] = (char)(v >> (i * 7)); mix(ext1(e - 3, o)); for (i = 0; i < 4; i++) mix(o[i]); mix((s64)ext2(v * 0x10001)); mix((s64)ext3((s64)(v * 0x1003))); mix(stored(w - 2, (int)v)); w[-1] = (u16)v; mix(between(w - 1, w - 1)); mix(between(w - 1, w - 2));
        { struct bits *t = (struct bits *)e - 1; memcpy(t, &v, 8); t->g = (u8)(v >> 2); t->n = (u32)(v & 1); mix(fields(t)); } }
    { static u16 tab[256]; const u16 *t = tab; tab[32] = tab[9] = 0x2000; tab[200] = 0xdfff; tab[201] = 0x3000; strcpy(m, "a b\tc  \xc8\xc9 dd"); mix(spaces(m, &t)); }
    printf("%016lx\n", h); return 0; }
