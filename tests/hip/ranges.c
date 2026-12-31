// Registers per live range (src/gpu_ir_ranges.cuh, GPUCC_RANGES): more locals than registers, scopes that share
// frame slots, values that live across calls in unlikely arms; and look-alikes that must stay in memory.
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <setjmp.h>
#include <signal.h>
typedef unsigned u32; typedef unsigned long u64; typedef unsigned char u8; typedef unsigned short u16;
#define NI __attribute__((noinline))
static void put(const char* n, u64 v) { printf("%-10s %016lx\n", n, v); }
static u32 g; static u32* keep;
NI static u64 slow(u64 a, u64 b) { g += 3; if (keep) *keep += 5; return a * 31 + b; }
NI static u64 slow6(u64 a, u64 b, u64 c, u64 d, u64 e, u64 f) { g ^= 9; return a + 2 * b + 3 * c + 5 * d + 7 * e + 11 * f; }

// an interpreter: a scope per case, locals of different widths in the same slots, calls only in unlikely arms
typedef struct { u64 v; u8 t; } Val;
NI static u64 vm(const u32* code, int n, Val* R, const Val* K) {
    const u32* pc = code; const u32* end = code + n; Val* base = R; int trap = 0; u64 acc = 1, steps = 0;
    while (pc < end) {
        u32 i = *pc++; Val* ra = base + ((i >> 3) & 7);
        if (trap) { acc = slow(acc, i); trap = 0; }
        steps++;
        switch (i & 7) {
        case 0: { const Val* rb = K + ((i >> 6) & 7); ra->v = rb->v; ra->t = rb->t; break; }
        case 1: { Val* rb = base + ((i >> 6) & 7); int im = (int)((i >> 9) & 255) - 127; if (rb->t == 3) { u64 x = rb->v; ra->v = x + im; ra->t = 3; } else { ra->v = slow(rb->v, im); ra->t = 3; } break; }
        case 2: { Val* rb = base + ((i >> 6) & 7); Val* rc = base + ((i >> 9) & 7); if (rb->t == 3 && rc->t == 3) { u64 x = rb->v, y = rc->v; ra->v = x * y; ra->t = 3; } else { u8 t = rb->t; ra->v = slow6(rb->v, rc->v, t, rc->t, acc, steps); ra->t = t ^ 1; } break; }
        case 3: { int k = (i >> 6) & 3; if (ra->v & 1) pc += k; if (pc > end) pc = end; break; }
        case 4: { u16 s = (u16)(ra->v >> 3); u8 c = (u8)(s + i); acc += (u64)s * c; if (c == 77) trap = 1; break; }
        case 5: { Val tmp = *ra; Val* rb = base + ((i >> 6) & 7); *ra = *rb; *rb = tmp; if (tmp.t > 5) acc ^= slow(tmp.v, tmp.t); break; }
        case 6: { u64 q[2]; q[0] = ra->v; q[1] = acc; acc += q[i >> 6 & 1]; if (acc % 97 == 0) { keep = &g; acc += slow(q[0], q[1]); keep = 0; } break; }
        default: { u32 lo = (u32)ra->v; long hi = (int)(ra->v >> 32); ra->v = (u64)lo * 7 + hi; ra->t = (u8)(lo & 1 ? 3 : 4); break; }
        }
    }
    return acc ^ steps ^ (u64)(base - R);
}
// more values than registers, all live across a call in an unlikely arm (also as the arm jumped to, nested, and with a loop in it)
NI static u64 press(const u64* p, int n, u64 lim) {
    u64 a = 1, b = 2, c = 3, d = 4, e = 5, f = 6, x = 7, y = 8, z = 9, w = 10, s = 11, t = 12; u32 m = 0; u8 k = 0;
    for (int i = 0; i < n; i++) {
        u64 v = p[i];
        a += v; b ^= a >> 3; c += b * 5; d ^= c >> 7; e += d; f ^= e << 1;
        if (v < lim) { x += v ^ f; } else { x = slow(x, v); }
        y += x; z ^= y; w += z & 0xFFFF; s ^= w; t += s; m += (u32)t; k += (u8)m;
        if (v > lim * 2) { if (v & 1) { y = slow(y, m); if (v & 2) z += slow(z, k); } else for (u32 q = 0; q < (v & 3); q++) w += slow(w, q); }
    }
    return a ^ b * 3 ^ c * 5 ^ d * 7 ^ e * 9 ^ f * 11 ^ x * 13 ^ y * 17 ^ z * 19 ^ w * 23 ^ s * 29 ^ t * 31 ^ m ^ k;
}
// the unlikely arm changes the value, returns, continues, or leaves the loop; a retry loop around everything
NI static long arms(long* p, int n, int mode) {
    long lo = 0, hi = 0, mid = mode, r = 0, u = 3, v = 5, q = 7; long *cur = p, *stop = p + n;
retry:
    while (cur < stop) {
        long d = *cur++;
        r += d * u; hi ^= r >> 5; lo += hi & v; mid -= lo; q += mid & d;
        if (d == 1000) { lo = (long)slow(lo, q); if (mode == 1) return lo + hi + mid + r + q; continue; }
        if (d == 2000) { hi = (long)slow6(hi, lo, mid, r, u, v); if (mode == 2) break; }
        if (d == 3000 && mode == 3) { mode = 0; cur = p; u = (long)slow(u, v) & 15; goto retry; }
        u += d & 1; v ^= u;
    }
    return lo * 3 + hi * 5 + mid * 7 + r * 11 + u * 13 + v * 17 + q * 19;
}
// look-alikes: an address that is out, volatile locals, setjmp, a signal handler that reads through a pointer
NI static u32 out(int n) { u32 a = 1, b = 2, c = 3; keep = &a; for (int i = 0; i < n; i++) { a += b; b ^= c + i; if (b & 64) c += (u32)slow(b, a); else c++; } keep = 0; return a ^ b ^ c; }
static jmp_buf jb; NI static void jump(int k) { if (k == 3) longjmp(jb, k); }
NI static int sj(int n) { volatile int a = 1; int volatile b = 2; int r = setjmp(jb); if (r) return a * 100 + b * 10 + r; for (int i = 0; i < n; i++) { a++; b += a; jump(i); } return -1; }
static volatile u32* sp; static void onsig(int s) { (void)s; *sp += 1000; }
NI static u32 sig(int n) { volatile u32 v = 1; u32 x = 2, y = 3, z = 4; sp = &v; signal(SIGUSR1, onsig); for (int i = 0; i < n; i++) { v += i; x += y * z; if ((i & 7) == 5) raise(SIGUSR1); y ^= x; z += v; } signal(SIGUSR1, SIG_DFL); return v ^ x ^ y ^ z; }
// a 32-bit store into half of a value, narrow reads of a wide one, two scopes with different types in one slot
NI static u64 parts(u64 s, int n) {
    u64 r = 0;
    for (int i = 0; i < n; i++) {
        { union { u64 q; u32 d[2]; } u; u.q = s + r; u.d[0] = (u32)i; r += u.q; }
        { u64 wide = r * 3 + i; r ^= (u8)wide + (u16)(wide >> 8) + (u32)(wide >> 16); if (wide % 13 == 0) r += slow(wide, r); }
        { u16 h = (u16)r; short sh = (short)(r >> 7); signed char c = (signed char)r; r += h * 3; r -= sh; r ^= (long)c; if (h == 5) r += slow(h, c); }
        { double d = (double)(r & 1023); float f = (float)d * 0.5f; r += (u64)(d + f); }
    }
    return r;
}
NI static int cg(const u8* p, int n) {
    static void* const T[] = {&&a, &&b, &&c, &&d}; int i = 0, x = 1, y = 2, z = 3, w = 4, u = 5;
#define NEXT do { if (i >= n) goto done; goto *T[p[i++] & 3]; } while (0)
    NEXT;
a:  { int t = x + y; x ^= t; if (x == 99) w += (int)slow(x, t); NEXT; }
b:  { long t = (long)y * z; y += (int)(t >> 2); NEXT; }
c:  { u8 t = (u8)(z + w); z -= t; if (t == 200) z = (int)slow(z, t); NEXT; }
d:  { int t = u; u = w; w = t + x; NEXT; }
done: return x ^ y * 3 ^ z * 5 ^ w * 7 ^ u * 11;
}
int main(void) {
    static u32 code[4000]; static u64 data[600]; static long ld[300]; static u8 by[3000]; Val R[8], K[8]; u64 s = 88172645463325252ull;
#define RN (s ^= s << 13, s ^= s >> 7, s ^= s << 17, s)
    for (int i = 0; i < 4000; i++) code[i] = (u32)RN; for (int i = 0; i < 600; i++) data[i] = RN % 1000; for (int i = 0; i < 3000; i++) by[i] = (u8)RN;
    for (int i = 0; i < 300; i++) ld[i] = (long)(RN % 500); ld[100] = 1000; ld[150] = 2000; ld[200] = 3000;
    for (int i = 0; i < 8; i++) { R[i].v = RN; R[i].t = 3 + (i & 3); K[i].v = RN & 255; K[i].t = 3; }
    for (int i = 0; i < 6; i++) put("vm", vm(code, 4000 - i * 7, R, K));
    put("press", press(data, 600, 400)); put("press2", press(data, 600, 5000)); put("press3", press(data, 600, 0));
    for (int m = 0; m < 5; m++) put("arms", (u64)arms(ld, 300, m));
    put("out", out(200)); put("setjmp", (u64)sj(9)); put("signal", sig(100)); put("parts", parts(12345, 400)); put("cgoto", (u64)cg(by, 3000)); put("g", g);
    return 0;
}
