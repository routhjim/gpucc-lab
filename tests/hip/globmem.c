// What is known of the memory of named objects (GPUCC_GLOBMEM): stores handed to loads, dead stores, counters and sums of loops in registers; and
// the look-alikes that must stay: pointers to the object, aliases, assembler names, volatile, calls, asm, overlapping accesses.
#include <stdio.h>
#include <string.h>
short a, b = 3, c = 5, d; int ia, ib = 7, ic = 9, id; unsigned short ux[16]; double da, db = 1.5, dc = 2.5; long la, lb = 4; int arr[64], arr2[64];
static int sa, sb = 11; struct S { int x, y; double z; } gs, gt = {1, 2, 3.5}; union U { int i; float f; unsigned char c[4]; short s[2]; } gu;
int real = 5; extern int other __attribute__((alias("real"))); extern int nick __asm__("real"); __attribute__((weak)) int wk = 6;
volatile int vol; int plain; int *pi = &ia; char *pc; _Atomic int at;
#define N __attribute__((noinline))
N void fwd16(void) { a = b + c; d = a; b = d * 3; c = b + a; }
N void fwd32(void) { ia = ib + ic; id = ia; ib = id * 3; ic = ib + ia; }
N void fwdf(void) { da = db + dc; db = da * 3; dc = db + da; }
N int trunc16(int x) { a = x; return a + 1; }
N int ptr(int v) { ia = v; *pi = v + 1; return ia; }
N int ptr2(int v) { ia = v; ib = *pi; ia = v + 2; return ia + ib; }
N int ptrc(int v) { ia = v; pc[1] = 7; return ia; }
N int ali(int v) { real = v; other = v + 1; return real * 10 + other; }
N int ali2(int v) { int r = real; other = v; return real + r; }
N int asmn(int v) { real = v; nick = v + 1; return real; }
N int blk(int v) { extern int ic; ic = v; { extern int ic; ic++; } return ic; }
int later(int v); N int weak1(int v) { wk = v; ib = 3; return wk + ib; }
N void set(void) { ia += 100; gs.x += 5; }
N int call(int v) { ia = v; set(); int r = ia; ia = 1; set(); return r + ia; }
N int barrier(int v, int *p) { ia = v; __asm__ volatile("addl $5, %0" : "+m"(*p) : : "memory"); return ia; }
N int barrier2(int v) { ia = v; __asm__ volatile("" : : : "memory"); ia = v + 1; return ia; }
N int un(int v) { gu.i = v; gu.c[1] = 9; int r = gu.i; gu.s[1] = 77; return r ^ gu.i; }
N float unf(int v) { gu.i = v; float f = gu.f; gu.f = f * 2; return f + gu.i; }
N int st(int v) { gs.x = v; gs.y = v + 1; gs.z = gs.x * 2.0; gt = gs; gs.x = 3; return gt.x + gs.x + gs.y + (int)gt.z; }
N int idx(int i, int v) { arr[2] = v; arr[i] = v + 1; arr2[i] = 4; int r = arr[2]; arr[2] = 8; return r + arr2[2] + arr[i]; }
N int idxd(int i, int v) { arr[3] = v; int r = arr[i]; arr[3] = v + 5; return r + arr[3]; }
N int join(int v) { ia = v; if (v & 1) ia = v * 2; else ib = ia; return ia + ib; }
N int join2(int v) { int r = ia; if (v & 1) { ia++; r += ia; } r += ia; while (v-- > 0) { r += ia; ia ^= v; } return r + ia; }
N int voll(int n) { int r = 0; for (int i = 0; i < n; i++) { vol = vol + 1; plain += vol; r += plain; } return r; }
N int atom(int v) { plain = v; at = v; plain = v + 1; at++; return plain + at; }
N void sum(int n) { for (int i = 0; i < n; i++) { ia += ux[i & 15]; ib = ia + i; } }
N void sumd(int n) { double x = 0.5; for (int i = 1; i < n; i++) { x = -x; da = da + x; dc = dc + db * da; } }
N void count(void) { for (ia = 0; ia < 64; ia++) arr[ia] = ia * 3; for (ic = 63, sa = 0; ic >= 0; ic--) { arr2[ic] = arr[63 - ic] + sa; sa += arr2[ic]; } }
N int lptr(int n) { int r = 0; for (int i = 0; i < n; i++) { ia += i; *pi ^= 3; r += ia; } return r; }
N int lali(int n) { int r = 0; for (int i = 0; i < n; i++) { real += i; other ^= 3; nick++; r += real; } return r; }
N int lcond(int n) { for (int i = 0; i < n; i++) { if (i % 3 == 0) { sa += i; continue; } if (i == 50) break; sb ^= sa; if (sb & 1) ia++; } return sa + sb + ia; }
N void lown(int n) { for (int i = 0; i < n; i++) { arr[5] += i; arr[i & 7] += 2; arr2[1] += arr[5]; } }
N int over(int n) { int r = 0; for (int i = 0; i < n; i++) { gu.i += 259; gu.c[2]++; r += gu.s[0]; } return r + gu.i; }
N long many(void) { ia = 1; ib = 2; ic = 3; id = 4; sa = 5; sb = 6; la = 7; lb = 8; arr[0] = 9; arr2[0] = 10; gs.x = 11; gt.x = 12; gu.i = 13; plain = 14; wk = 15; real = 16;
    return ia + ib * 2 + ic * 3 + id * 4 + sa * 5 + sb * 6 + la * 7 + lb * 8 + arr[0] * 9 + arr2[0] * 10 + gs.x * 11 + gt.x * 12 + gu.i * 13 + plain * 14 + wk * 15 + real * 16; }
// A pointer loaded from a global and kept in the register that held the address of another one is not the address of that one.
unsigned char buf[64], *c0 = buf + 8, *c1 = buf + 20, *cs; signed char sc; float ff = 91; static double fd = 13;
N void swapped(unsigned n) { sc = ((unsigned)(int)ff ^ (unsigned)sc) & (83u + n); cs = c0; c0 = c1; c1 = cs; *c0 += c1[1] + (unsigned)(int)fd; c1[2] = *cs; }
N unsigned swaps(void) {
    for (int i = 0; i < 64; i++) buf[i] = i * 7;
    for (unsigned n = 1; n < 60; n += 13) swapped(n);
    unsigned h = (c0 - buf) * 13 + (c1 - buf) * 17 + sc; for (int i = 0; i < 64; i++) h = h * 31 + buf[i];
    return h;
}
static void show(const char *w, long r) {
    unsigned h = 0; for (int i = 0; i < 64; i++) h = h * 31 + arr[i] * 7 + arr2[i];
    printf("%s %ld: %d %d %d %d | %d %d %d %d | %g %g %g %ld %ld | %d %d | %d %d %g %d %d %g | %d %d %d %d %d | %u\n", w, r, a, b, c, d, ia, ib, ic, id, da, db, dc, la, lb, sa, sb, gs.x, gs.y, gs.z,
           gt.x, gt.y, gt.z, gu.i, real, wk, vol, plain, h);
}
#define T(e) show(#e, (long)(e))
#define V(e) (e, show(#e, 0))
int main(void) {
    pc = (char *)&ia; for (int i = 0; i < 16; i++) ux[i] = i * 4097;
    V(fwd16()); V(fwd32()); V(fwdf()); T(trunc16(70000)); T(trunc16(-3)); T(ptr(4)); T(ptr2(8)); T(ptrc(3)); T(ali(2)); T(ali2(9)); T(asmn(4)); T(blk(7)); T(weak1(3)); T(call(2)); T(barrier(1, pi)); T(barrier2(1));
    T(un(123456)); T(unf(0x40490fdb)); T(st(6)); T(idx(2, 5)); T(idx(3, 5)); T(idxd(3, 1)); T(idxd(4, 1)); T(join(3)); T(join(4)); T(join2(5)); T(join2(6)); T(voll(9)); T(atom(5));
    V(sum(40)); V(sumd(30)); V(count()); T(lptr(20)); T(lali(20)); T(lcond(90)); V(lown(30)); T(over(50)); T(many()); T(swaps());
    return 0;
}
