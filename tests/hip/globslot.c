// Named objects in registers across the whole function (GPUCC_GLOBSLOT=0 switches them off): stores in the arms of an `if`, constants through several names, loads in front of
// loops; and the look-alikes where the memory must be read or written: pointers, aliases, volatile, atomics, calls, asm, longjmp, overlapping accesses.
#include <setjmp.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
unsigned short ax, bx, cx, dx, si, tmp, x1a2 = 7, tab[16], res, ix; signed char c8; short s16; int ga, gb = 3, gc = 5, arr[20], sel; unsigned gu; long gl = 9; static int st;
double gd = 1.5; float gf; union U { int i; unsigned char b[4]; short s[2]; float f; } un; struct S { int a; short b, c; char d[8]; } gs = {1, 2, 3, "abcdefg"};
int real_ = 5; extern int other __attribute__((alias("real_"))); __attribute__((weak)) int wk = 6; volatile int vo; _Atomic int at; jmp_buf jb; int *pi = &ga; char *pc = (char*)&gb;
volatile sig_atomic_t hits; int seen; int big[5000];
#define N __attribute__((noinline))
N void code(void) { dx = x1a2 + ix; ax = tab[ix]; cx = 0x15a; bx = 0x4e35; tmp = ax; ax = si; si = tmp; tmp = ax; ax = dx; dx = tmp; if (ax != 0) ax = ax * bx; tmp = ax; ax = cx; cx = tmp;
    if (ax != 0) { ax = ax * si; cx = ax + cx; } tmp = ax; ax = si; si = tmp; ax = ax * bx; dx = cx + dx; ax = ax + 1; x1a2 = dx; tab[ix] = ax; res = ax ^ dx; ix = (ix + 1) & 15; }
N int arms(int v) { ga = v; if (v & 1) ga = v * 3; else if (v & 2) ga -= 4; gb = ga; if (gb > 9) { gb = 1; gc = gb; } return ga + gb * gc; }
N int armp(int v) { ga = v; if (v & 1) *pi = v * 3; gb = ga; if (v & 2) pc[1] = 1; return ga + gb; }
N int arma(int v) { real_ = v; if (v & 1) other = v + 4; gb = real_; if (v & 2) real_ = 8; return other + gb; }
N int armw(int v) { wk = v; if (v & 1) ga = 4; return wk + ga; }
N void ext(void) { gc += ga; ga ^= 0x55; if (sel & 1) gb++; }
N int armc(int v) { ga = v; gb = 1; if (v & 1) ext(); else ga = 2; gb += ga; if (v & 2) { ga = 9; ext(); ga = 1; } return ga + gb * gc; }
N int armv(int v) { vo = v; if (v & 1) vo = vo + 1; ga = vo; if (v & 2) ga += vo; vo = 1; vo = 2; return ga + vo; }
N int armt(int v) { ga = v; at = v; if (v & 1) ga = 7; __atomic_store_n(&gb, ga, __ATOMIC_RELEASE); ga = 3; int r = __atomic_load_n(&gb, __ATOMIC_ACQUIRE); if (at) r += ga; __sync_synchronize(); return r + ga; }
N int armasm(int v) { ga = v; if (v & 1) gb = 2; __asm__ volatile("addl $3,%0" : "+m"(ga) : : "memory"); return ga + gb; }
N int uni(int v) { un.i = v; if (v & 1) un.b[1] = 9; int r = un.i; if (v & 2) un.s[1] = 77; r ^= un.i; un.f = 1.5f; return r + un.i; }
N int mem(int v) { gs.a = v; gs.b = v; if (v & 1) { gs.a++; gs.c = gs.b; } struct S t = gs; gs.a = 5; gs.b = t.b + 1; if (v & 2) gs = t; return gs.a + gs.b * gs.c + t.a; }
N int idx(int i, int v) { arr[3] = v; if (v & 1) arr[i] = 11; int r = arr[3]; arr[4] = r; if (v & 2) r += arr[i + 1]; arr[4] = 1; arr[3] = 2; return r + arr[3] + arr[i]; }
N int ext8(int v) { c8 = v; s16 = v * 77; gu = v; if (v & 1) { c8 += 100; s16 += 30000; gu -= 50; } gl = c8 + s16; gl += gu; return (int)gl ^ (c8 << 4) ^ s16; }
N int cst(int v) { bx = 0xfff0; c8 = -3; s16 = -300; gl = 0x123456789abcL; if (v & 1) ga = 4; else ga = 4; if (v & 2) gb = 8; int r = bx + c8 * s16 + (int)(gl >> 20) + ga; if (ga == 4) r += gb; if (c8 > 0) r = 0; return r; }
N int loopr(int n) { int r = 0; for (int i = 0; i < n; i++) { r += gb * i; if (i & 4) r ^= gc; arr[i & 7] = r; } return r; }
N int loopw(int n) { int r = 0; ga = 0; gb = 0; for (int i = 0; i < n; i++) { if (i & 1) ga += i; else gb ^= ga; r += gb; } return r + ga; }
N int loop2(int n) { int r = 0; for (st = 0; st < n; st++) for (ga = 0; ga < st; ga++) { if (ga == 5) break; if (st & 1) continue; r += ga * st; } return r + st + ga; }
N int loopc(int n) { int r = 0; for (ga = 0; ga < n; ga++) { if (ga % 5 == 4) ext(); r += ga; if (r > 100000) return ga; } return r; }
N int loopp(int n) { int r = 0; for (ga = 0; ga < n; ga++) { if (r & 1) *pi += 1; r += ga; } return r; }
N int nest(int n) { int r = 0; for (int i = 0; i < n; i++) for (int j = 0; j < n + i; j++) r += *pi * 2 + j; if (r & 1) r ^= *pi; return r; }      // the inner loop's load is the outer one's
N int before(int v) { if (v & 2) { if (v & 4) ga = v * 9; } int r = 0; for (int i = 0; i < 4; i++) for (int j = 0; j < 3; j++) r += ga ^ j; ga = r & 7; return r; }      // the load in front of the loop needs the store in the arm
struct P { int a; long b; } pa, pb_, *pp; int *ps;
N long addr(int v) { pa.a = v; pa.b = v * 7; pb_ = pa; pp = &pb_; int r = pp->a; ga = 1; ps = &ga; *ps += v; gb = *ps; return r + pp->b + gb + *ps; }      // the address is stored and used
N int zero(int n) { int r = 1; while (n-- > 0) { if (n > 3) ga++; r += ga; } return r + ga; }
N int dw(int n) { ga = 1; do { ga += n; if (ga & 8) gb = ga; } while (--n > 0); return ga + gb; }
N int jump(int v) { ga = v; gb = 0; if (setjmp(jb)) { return ga * 10 + gb; } ga = v + 1; if (v & 1) { gb = 5; longjmp(jb, 1); } ga = v + 2; gb = 6; longjmp(jb, 2); }
void onsig(int s) { (void)s; hits++; seen = ga; }
N int sig(int v) { ga = v; if (v & 1) ga = v + 1; raise(SIGUSR1); ga = 50; raise(SIGUSR1); return seen + ga; }
N int sw(int v) { ga = 1; switch (v & 7) { case 0: ga = 2; break; case 1: ga += 5; case 2: gb = ga; break; case 3: ga = gb; gb = 1; break; case 4: return ga; case 5: ga *= 3; break; default: gc = ga; } return ga * 100 + gb * 10 + gc; }
N int go(int v) { static void *T[] = {&&a, &&b, &&c, &&d}; ga = v; goto *T[v & 3]; a: ga++; b: gb = ga; if (gb & 1) goto d; c: ga += gb; d: gc = ga; return ga + gb + gc; }
N int dbl(int v) { gd = v; gf = v; if (v & 1) { gd += gf; gf = 2; } return (int)(gd * 2 + gf); }
N int farr(int n, int lim) { int r = 0; for (int i = 0; i < n; i++) if (i > lim) r += big[4990]; return r; }
N int rd(int v) { int r = ga; if (v & 1) ga = r + 1; if (v & 2) gb = ga; r += ga; if (ga > 30) ga = 0; return r + ga + gb; }
N int dead(int v) { ga = 1; if (v & 1) { ga = 2; return 7; } ga = 3; if (v & 2) __builtin_trap(); ga = 4; return gb; }
N int str(int v) { gs.d[0] = v; if (v & 1) gs.d[0] = 'z'; int r = strlen(gs.d); gs.d[0] = 0; r += strlen(gs.d) * 10; gs.d[0] = 'q'; return r; }
N int many(int v) { ga = v; gb = v + 1; gc = v + 2; ax = v; bx = v + 3; cx = v ^ 5; dx = v * 3; si = v - 1; tmp = v >> 1; st = v; gu = v; gl = v; if (v & 1) { ga = gb; gc ^= ax; bx += cx; dx -= si; tmp++; st += gu; gl--; }
    return ga + gb * 2 + gc * 3 + ax * 4 + bx * 5 + cx * 6 + dx * 7 + si * 8 + tmp * 9 + st * 10 + (int)gu * 11 + (int)gl * 12; }
#define T(e) do { int r_ = (e); printf("%s %d | %d %d %d %d %d %d %d %d %ld %d %d %d\n", #e, r_, ga, gb, gc, ax, bx, cx, dx, si, gl, c8, s16, arr[3]); } while (0)
// A register copied, then changed, and the change brought back by the loop: the copy is not the constant from in front of the loop (wrong code until 2027-01-01)
N int cp1(int n) { int i = 0, x, r = 0; ga = n; for (;;) { x = i; i = 1; r++; if (r < n) continue; break; } ga += x; return ga + r * 10; }
N int cp2(int n) { short i = 3; int r = 0; ga = 1; while (i--) { ga += i; if (i == n) break; r++; } ga ^= i; return ga * 100 + r; }
N int cp3(int n) { int a = 0, b = 0, r = 0; do { b = a; a = 7; if (n & 1) ga++; r += b; } while (--n > 0); gb = b; ga = gb; return r * 100 + b + ga; }
N int cp4(int n) { unsigned char i = 1, x = 0; ga = 5; while (i--) { x = i; ga += x; if (n-- > 2) { i = 5; n = 0; } } gb = x; return ga * 10 + gb + i; }
N int cp5(int n) { int a = 1, b = 2, t, r = 0; ga = 3; while (n-- > 0) { t = a; a = b; b = t; if (n & 2) ga += t; r = r * 2 + t; } gb = b; return r * 100 + a * 10 + gb + ga; }
// A zero (made by `xor`, which writes the flags) between a comparison and the choice that reads it (wrong code until 2027-01-01)
N long fl1(int a, int v) { struct { char a; unsigned long d; } r = { 0 }; union { unsigned long q; int i[2]; } u = { .q = 0x0123456789ABCDEFul }; if (v & 1) ga++; return ((u.i[0] ? a : r.d) >= 511) * 2 + (v > 3 ? r.d : a) + r.a; }
N int fl2(int a, int v) { ga = 0; gb = 0; if (v & 1) gc++; int x = ga, y = gb, r = a > v ? x : a; r += a == v ? y : v; r = a < 7 ? ga : r; ga = r; return r * 3 + gb; }
// An object that may not exist is not read in front of the loop
extern int nowhere __attribute__((weak));
N int weakl(int n) { int r = 0; for (int i = 0; i < n; i++) { if (&nowhere) r += nowhere; r += i; } return r; }
int main(void) {
    signal(SIGUSR1, onsig);
    for (int k = 0; k < 40; k++) { tab[k & 15] += k * 1000; code(); } printf("%d %d %d %d %d %d %d %d %d\n", ax, bx, cx, dx, si, tmp, x1a2, res, ix);
    for (int v = 0; v < 8; v++) { sel = v; T(arms(v)); T(armp(v)); T(arma(v)); T(armw(v)); T(armc(v)); T(armv(v)); T(armt(v)); T(armasm(v)); T(uni(v)); T(mem(v)); T(idx(v, v * 3)); T(idx(3, v)); T(idx(2, v)); T(ext8(v * 31 - 90)); T(cst(v));
        T(loopr(v * 3)); T(loopw(v * 2)); T(loop2(v)); T(loopc(v * 5)); T(loopp(v * 4)); T(zero(v)); T(nest(v)); T(before(v)); T((int)addr(v)); T(dw(v)); T(jump(v)); T(sig(v)); T(sw(v)); T(go(v)); T(dbl(v)); T(farr(v, 9)); T(rd(v)); T(dead(v & 1)); T(str('a' + v)); T(many(v * 7));
        T(cp1(v)); T(cp2(v)); T(cp3(v)); T(cp4(v)); T(cp5(v)); T(weakl(v)); T((int)fl1(v * 200, v)); T(fl2(v, 4)); T(fl2(v * 3, v)); }
    printf("%d %d\n", (int)hits, memcmp(&gs, "", 1)); return 0;
}
