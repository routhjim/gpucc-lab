// Lanes of 16 bits and vpmaddwd (src/gpu_vec_word.hpp), with look-alikes whose values do not fit and must come out right all the same.
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#define NI __attribute__((noinline))
typedef uint8_t u8; typedef int8_t s8; typedef uint16_t u16; typedef int16_t s16; typedef uint32_t u32;
static inline __attribute__((always_inline)) u8 clip1(int x) { return ((x & ~255) ? (-x) >> 31 & 255 : x); }
static inline u8 clip2(int x) { return x < 0 ? 0 : x > 255 ? 255 : x; }
static u8 near1(int x) { return x < 0 ? 0 : x > 256 ? 255 : x; }
static u8 near2(int x) { return x < 0 ? 0 : x > 255 ? 254 : x; }
static int twice(int x, int y) { return 2 * x - y; }
// sums of products
NI int dot_s16(const s16 *a, const s16 *b, int n) { int s = 3; for (int i = 0; i < n; i++) s += a[i] * b[i]; return s; }
NI u32 dot_u16(const u16 *a, const u16 *b, int n) { u32 s = 3; for (int i = 0; i < n; i++) s += (u32)a[i] * b[i]; return s; }            // does not fit
NI u32 dot_u15(const u16 *a, const u16 *b, int n) { u32 s = 3; for (int i = 0; i < n; i++) s += (a[i] >> 1) * (b[i] & 0x7FFF); return s; }
NI int dot_s8u8(const s8 *a, const u8 *b, int n) { int s = 3; for (int i = 0; i < n; i++) s += a[i] * b[i]; return s; }
NI int dot_mixed(const s16 *a, const u16 *b, int n) { int s = 3; for (int i = 0; i < n; i++) s += (a[i] >> 3) * (b[i] >> 4); return s; }
NI long dot_long(const s16 *a, const s16 *b, int n) { long s = 3; for (int i = 0; i < n; i++) s += a[i] * b[i]; return s; }                // a sum of 64 bits
NI u32 wrap(const s16 *a, const s16 *b, int n) { u32 s = 0; for (int i = 0; i < n; i++) s -= (u32)(a[i] * b[i]) - b[i]; return s; }
NI int scaled(const s16 *a, short k, int n) { int s = 0; for (int i = 0; i < n; i++) s += a[i] * k; return s; }
NI int scaled_int(const s8 *a, int k, int n) { int s = 0; for (int i = 0; i < n; i++) s += a[i] * k; return s; }                          // k is anything
NI int ssd(const u8 *a, const u8 *b, int n) { int s = 0; for (int i = 0; i < n; i++) { int d = a[i] - b[i]; s += d * d; } return s; }
NI u32 sq16(const s16 *a, const s16 *b, int n) { u32 s = 0; for (int i = 0; i < n; i++) { int d = a[i] - b[i]; s += (u32)d * d; } return s; }   // a difference of 17 bits
NI int cplx(const s16 *a, const s16 *b, const s16 *c, const s16 *d, int n) { int s = 0; for (int i = 0; i < n; i++) s += (a[i] >> 1) * (b[i] >> 1) - (c[i] >> 1) * (d[i] >> 1); return s; }
NI int casts(const s16 *a, const s16 *b, int n) { int s = 0; for (int i = 0; i < n; i++) s += (short)a[i] * (int)(short)b[i]; return s; }
NI int cut(const s16 *a, const s16 *b, int n) { int s = 0; for (int i = 0; i < n; i++) s += (short)(a[i] + b[i]) * 3; return s; }            // the cast cuts
NI unsigned long var16(const u8 *p, long st) { u32 sum = 0, sqr = 0; for (int y = 0; y < 16; y++) { for (int x = 0; x < 16; x++) { sum += p[x]; sqr += p[x] * p[x]; } p += st; } return sum + ((unsigned long)sqr << 32); }
NI int ssd8(const u8 *p, long s1, const u8 *q, long s2) { int s = 0; for (int y = 0; y < 8; y++) { for (int x = 0; x < 8; x++) { int d = p[x] - q[x]; s += d * d; } p += s1; q += s2; } return s; }
#define FIX(N) NI int fix##N(const s16 *a, const s16 *b) { int s = 1; for (int i = 0; i < N; i++) s += a[i] * b[i]; return s; } \
               NI void fst##N(u8 *d, const u8 *a, const u8 *b) { for (int i = 0; i < N; i++) d[i] = (3 * a[i] + 5 * b[i] + 4) >> 3; }
FIX(4) FIX(7) FIX(8) FIX(12) FIX(16) FIX(20) FIX(24) FIX(28) FIX(40) FIX(64) FIX(80) FIX(150)
// stores
#define TAP(p, d) ((p)[x - 2 * d] + (p)[x + 3 * d] - 5 * ((p)[x - d] + (p)[x + 2 * d]) + 20 * ((p)[x] + (p)[x + d]))
NI void filt(u8 *dh, u8 *dv, u8 *dc, const u8 *src, long stride, int w, s16 *buf) {
    const int pad = 0;
    for (int x = -2; x < w + 3; x++) { int v = TAP(src, stride); dv[x] = clip1((v + 16) >> 5); buf[x + 2] = v + pad; }
    for (int x = 0; x < w; x++) dc[x] = clip1((TAP(buf + 2, 1) - 32 * pad + 512) >> 10);
    for (int x = 0; x < w; x++) dh[x] = clip2((TAP(src, 1) + 16) >> 5);
}
NI void blend(u8 *d, const u8 *a, const u8 *b, int f, int g, int n) { for (int i = 0; i < n; i++) d[i] = (a[i] * f + b[i] * g + 128) >> 8; }     // the factors decide
NI void weight(u8 *d, const u8 *s, int scale, int denom, int off, int n) { for (int i = 0; i < n; i++) d[i] = clip1(((s[i] * scale + (1 << (denom - 1))) >> denom) + off); }
NI void wide(u8 *d, const u8 *a, const u8 *b, int n) { for (int i = 0; i < n; i++) d[i] = (a[i] * 257 + b[i]) >> 8; }                             // 65790 does not fit
NI void edge(u8 *d, const u8 *a, int n) { for (int i = 0; i < n; i++) d[i] = (a[i] * 257) >> 8; }                                               // 65535 does
NI void edgem(s16 *d, const u8 *a, const u8 *b, int n) { for (int i = 0; i < n; i++) d[i] = (a[i] * 128 - b[i] * 128 - 128) >> 3; }               // -32768 does
NI void edgen(s16 *d, const u8 *a, const u8 *b, int n) { for (int i = 0; i < n; i++) d[i] = (a[i] * 128 - b[i] * 128 - 129) >> 3; }               // -32769 does not
NI void half16(u16 *d, const u16 *a, const u16 *b, int n) { for (int i = 0; i < n; i++) d[i] = (a[i] + b[i] + 1) >> 1; }                          // 17 bits
NI void shr16(s16 *d, const s16 *a, const u16 *b, int n) { for (int i = 0; i < n; i++) d[i] = (a[i] >> 3) ^ (b[i] >> 9); }
NI void nc1(u8 *d, const s16 *a, int n) { for (int i = 0; i < n; i++) d[i] = near1(a[i]); }
NI void nc2(u8 *d, const s16 *a, int n) { for (int i = 0; i < n; i++) d[i] = near2(a[i]); }
NI void c32(u8 *d, const int *a, int n) { for (int i = 0; i < n; i++) d[i] = clip2(a[i]); }
NI void c16(s16 *d, const int *a, int n) { for (int i = 0; i < n; i++) d[i] = a[i] > 255 ? 255 : a[i] >= 0 ? a[i] : 0; }
NI void tw(s16 *d, const u8 *a, const u8 *b, int n) { for (int i = 0; i < n; i++) d[i] = twice(a[i], b[i]) >> 1; }
NI void sh(u8 *d, const u8 *a, int k, int n) { for (int i = 0; i < n; i++) d[i] = (a[i] * 9) >> k; }
NI void chroma(u8 *du, u8 *dv, long ds, const u8 *s, long ss, int mx, int my, int w, int h) {
    int a = (8 - mx) * (8 - my), b = mx * (8 - my), c = (8 - mx) * my, e = mx * my; const u8 *p = s + ss;
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            du[x] = (a * s[2 * x] + b * s[2 * x + 2] + c * p[2 * x] + e * p[2 * x + 2] + 32) >> 6;
            dv[x] = (a * s[2 * x + 1] + b * s[2 * x + 3] + c * p[2 * x + 1] + e * p[2 * x + 3] + 32) >> 6;
        }
        du += ds; dv += ds; s = p; p += ss;
    }
}
// rows: constants and factors stay in registers for all of them when nothing overlaps
NI void rowa(u8 *d, long ds, const u8 *a, long as, const u8 *b, long bs, int w, int h) { for (int y = 0; y < h; y++) { for (int x = 0; x < w; x++) d[x] = (a[x] + b[x] + 1) >> 1; d += ds; a += as; b += bs; } }
NI void rowb(u8 *d, long ds, const u8 *a, long as, const u8 *b, long bs, int w, int h, int f) { int g = 64 - f; for (int y = 0; y < h; y++, d += ds, a += as, b += bs) for (int x = 0; x < w; x++) d[x] = clip1((a[x] * f + b[x] * g + 32) >> 6); }
NI void rowc(u8 *d, long ds, const u8 *s, long ss, int w, int h, int scale, int denom, int off) { for (int y = 0; y < h; y++, d += ds, s += ss) for (int x = 0; x < w; x++) d[x] = clip1(((s[x] * scale + (1 << (denom - 1))) >> denom) + off); }
NI void rowd(s16 *d, long ds, const s16 *s, long ss, unsigned w, int h) { for (int y = 0; y < h; y++) { for (unsigned x = 0; x < w; x++) d[x] = (s[x] >> 2) - 7; d += ds; s -= ss; } }
NI void rowe(u8 *d, const u8 *s, long ss, int h) { const u8 *p = s + ss; for (int y = 0; y < h; y++) { for (int x = 0; x < 16; x++) d[x] = (3 * s[x] + 5 * p[x] + 4) >> 3; d += 16; p += ss; s = p; } }
typedef struct { u8 t[64]; int k; u8 u[64]; } S;
NI void rowf(u8 *d, long ds, const u8 *a, long as, S *s, int w, int h) { for (int y = 0; y < h; y++) { for (int x = 0; x < w; x++) d[x] = (a[x] * (s->k & 15)) >> 2; d += ds; a += as; } }     // a row writes the factor
static u32 H = 1; static void mix(const void *p, int n) { const u8 *q = p; for (int i = 0; i < n; i++) H = H * 16777619u ^ q[i]; }
static void pr(const char *s) { printf("%s %08x\n", s, H); }
static s16 A[400], B[400], C[400], D[400]; static u8 P[4096], Q[4096], O[4096]; static int I[400]; static s16 W[400];
#ifdef TRACE      // one line for every step, to find the first that differs
#define TR(t) printf("%08x %s\n", H, t)
#else
#define TR(t) (void)0
#endif
#define OUT(call) do { memset(O, 7, sizeof O); memset(W, 7, sizeof W); call; mix(O, sizeof O); mix(W, sizeof W); TR(#call); } while (0)
int main(void) {
    for (int kind = 0; kind < 5; kind++) {
        u32 r = 12345 + kind;
        for (int i = 0; i < 4096; i++) { r = r * 1103515245 + 12345; u32 v = r >> 16; P[i] = kind == 0 ? 255 : kind == 1 ? 0 : kind == 2 ? (v & 1 ? 255 : 0) : v; Q[i] = kind == 0 ? 0 : kind == 1 ? 255 : kind == 2 ? (v & 2 ? 255 : 0) : v >> 7; }
        for (int i = 0; i < 400; i++) {
            r = r * 1103515245 + 12345; u32 v = r >> 8;
            A[i] = kind < 2 ? -32768 : kind == 2 ? (v & 1 ? 32767 : -32768) : v; B[i] = kind == 0 ? -32768 : kind == 1 ? 32767 : kind == 2 ? (v & 2 ? -1 : -32768) : v >> 5;
            C[i] = v >> 3; D[i] = kind == 0 ? -1 : v >> 7; I[i] = kind == 0 ? -2147483647 : kind == 1 ? 2147483647 : kind == 2 ? (int)(v % 515) - 129 : (int)(v * 2654435761u | 1);
        }
        for (int n = 0; n < 72; n += n < 40 ? 1 : 7) {
            long v[] = { dot_u16((u16 *)A, (u16 *)B, n), dot_u15((u16 *)A, (u16 *)B, n), dot_s8u8((s8 *)P, Q, n), dot_mixed(A, (u16 *)B, n), dot_long(A, B, n), (int)wrap(A, B, n),
                         n < 2 ? scaled(A, -32767, n) : 0, scaled(C, 3, n), scaled_int((s8 *)P, 100003, n), ssd(P, Q, n), (int)sq16(A, B, n), cplx(C, D, D, C, n), cut(A, B, n), cut(C, B, n),
                         kind > 1 && n > 1 ? 0 : dot_s16(A, B, n < 2 ? n : 1), kind == 1 && n > 2 ? 0 : dot_s16(C, D, n & 1), dot_s16((s16 *)I, W, n), casts(A, W, n) };
            mix(v, sizeof v); TR("sums");
            OUT(blend(O, P, Q, 256, 0, n)); OUT(blend(O, P, Q, 100, 156, n)); OUT(blend(O, P, Q, 100, 157, n)); OUT(blend(O, P, Q, -3, 259, n)); OUT(blend(O, P, Q, 70000, 30000, n)); OUT(blend(O, P, P + 3, 1, 1, n));
            OUT(weight(O, P, 127, 7, -128, n)); OUT(weight(O, Q, -37, 5, 300, n)); OUT(weight(O, P, 100000, 9, 0, n)); OUT(sh(O, P, n % 32, n));
            OUT(wide(O, P, Q, n)); OUT(edge(O, P, n)); OUT(edgem(W, Q, P, n)); OUT(edgen(W, Q, P, n)); OUT(edgem(W, P, Q, n)); OUT(half16((u16 *)W, (u16 *)A, (u16 *)B, n)); OUT(shr16(W, A, (u16 *)B, n));
            OUT(nc1(O, A, n)); OUT(nc2(O, C, n)); OUT(c32(O, I, n)); OUT(c16(W, I, n)); OUT(tw(W, P, Q, n));
            for (int i = 0; i < 400; i++) W[i] = i * 5 - 300; nc1(O, W, n * 5); mix(O, 400); nc2(O, W, n * 5); mix(O, 400); c32(O, I + 3, n); mix(O, 90);
            OUT(filt(O + 10, O + 700, O + 1400, P + 800, 300, n, W));
            // aliasing: in place, one element apart, into the source of the other operand
            memcpy(O, P, 4096); blend(O, O, Q, 128, 127, n); mix(O, 200); memcpy(O, P, 4096); blend(O + 1, O, Q, 128, 127, n); mix(O, 200); memcpy(O, P, 4096); blend(O + 9, Q, O, 1, 2, n); mix(O, 200);
            memcpy(O, P, 4096); edge(O + 15, O, n); mix(O, 200); memcpy(O, P, 4096); wide(O, O + 1, O + 17, n); mix(O, 200); memcpy(O, P, 4096); edgem((s16 *)O, O, O + 40, n); mix(O, 300);
            OUT(chroma(O, O + 1000, 90, P, 180, n & 7, n >> 3 & 7, n, 5)); memcpy(O, P, 4096); chroma(O + 20, O + 300, 90, O, 180, 3, 5, n, 4); mix(O, 4096);
            for (int h = 0; h < 6; h += 1 + (h > 2)) {
                OUT(rowa(O, 80, P, 70, Q, 75, n, h)); OUT(rowa(O, 20, P, 70, Q, 0, n, h)); OUT(rowa(O + 600, -72, P + 500, -73, Q, 1, n, h)); memcpy(O, P, 4096); rowa(O, 80, O, 80, O + 80, 80, n, h); mix(O, 800);
                OUT(rowb(O, 80, P, 70, Q, 75, n, h, 20)); OUT(rowb(O, 80, P, 70, Q, 75, n, h, 64)); OUT(rowb(O, 80, P, 70, Q, 75, n, h, -9)); OUT(rowc(O, 80, P, 70, n, h, 90, 6, 5)); OUT(rowc(O, 80, P, 70, n, h, 127, 2, -100));
                memcpy(O, P, 4096); rowc(O, 80, O, 80, n, h, 90, 6, 5); mix(O, 800); memcpy(O, P, 4096); rowc(O + 81, 80, O, 80, n, h, 90, 6, 5); mix(O, 800);
                OUT(rowd(W, n + 3, A + 300, 40, n / 2, h)); OUT(rowe(O, P, 50, h)); memcpy(O, P, 4096); rowe(O + 100, O, 50, h); mix(O, 800); memcpy(O, P, 4096); rowe(O + 300, O, 50, h); mix(O, 800);
                S s; memset(&s, 3, sizeof s); s.k = 11; OUT(rowf(O, 80, P, 70, &s, n, h)); rowf(s.t, 30, P, 70, &s, n < 40 ? n : 9, h > 4 ? 4 : h); mix(&s, sizeof s);
            }
            if (n == 31) pr("half");
        }
        { unsigned long v = var16(P + 5, 33) + 7 * var16(Q, 16); int s = ssd8(P, 20, Q + 1, 33); mix(&v, 8); mix(&s, 4); }
        for (int i = 0; i < 400; i++) { A[i] >>= 4; B[i] >>= 4; }
#define RUN(N) { int s = fix##N(A, B) + 3 * fix##N(C, C + 200 - 150); mix(&s, 4); OUT(fst##N(O, P, Q)); memcpy(O, P, 4096); fst##N(O + 1, O, Q); mix(O, 300); memcpy(O, P, 4096); fst##N(O, O, O); mix(O, 300); }
        RUN(4) RUN(7) RUN(8) RUN(12) RUN(16) RUN(20) RUN(24) RUN(28) RUN(40) RUN(64) RUN(80) RUN(150)
        pr("kind");
    }
    return 0;
}
