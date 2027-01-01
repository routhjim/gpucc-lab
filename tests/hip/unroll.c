// Short loops with a constant trip count written out (try_unroll_for), the wider forms: a third clause that goes on behind the step,
// `do { } while (0)` from macros, larger bodies over a local array; and look-alikes that stay loops or must keep their order.
#include <stdio.h>
#define NI __attribute__((noinline))
typedef unsigned u32; typedef unsigned short u16; typedef unsigned char u8;
#define H4(d0, d1, d2, d3, s0, s1, s2, s3) do { u32 t0 = s0 + s1; u32 t1 = s0 - s1; u32 t2 = s2 + s3; u32 t3 = s2 - s3; d0 = t0 + t2; d2 = t0 - t2; d1 = t1 + t3; d3 = t1 - t3; } while (0)
static u32 ab(u32 a) { u32 s = ((a >> 15) & (((u32)1 << 16) + 1)) * (u16)-1; return (a + s) ^ s; }
NI u32 satd(const u8 *p, long ip, const u8 *q, long iq) {
    u32 t[4][4], a0, a1, a2, a3, s = 0;
    for (int i = 0; i < 4; i++, p += ip, q += iq) {
        a0 = (u32)(p[0] - q[0]) + ((u32)(p[4] - q[4]) << 16); a1 = (u32)(p[1] - q[1]) + ((u32)(p[5] - q[5]) << 16);
        a2 = (u32)(p[2] - q[2]) + ((u32)(p[6] - q[6]) << 16); a3 = (u32)(p[3] - q[3]) + ((u32)(p[7] - q[7]) << 16);
        H4(t[i][0], t[i][1], t[i][2], t[i][3], a0, a1, a2, a3);
    }
    for (int i = 0; i < 4; i++) { H4(a0, a1, a2, a3, t[0][i], t[1][i], t[2][i], t[3][i]); s += ab(a0) + ab(a1) + ab(a2) + ab(a3); }
    return (((u16)s) + (s >> 16)) >> 1;
}
static u32 g; NI static u32 f(u32 x, u32 y) { g = g * 7 + x; return y + g % 5; }
NI u32 cont(const u8 *p) { u32 r = 0; for (int i = 0; i < 6; i++, p += 2, r ^= 5) { if (*p & 1) continue; r = r * 3 + *p; } return r + *p; }
NI u32 brk(const u8 *p) { u32 r = 0; int i; for (i = 0; i < 6; i++, p += 2, r += 9) { if (*p == 7) break; r = r * 3 + *p; } return r * 31 + *p + (u32)i * 1000; }
NI u32 inner_brk(const u8 *p) { u32 r = 0; for (int i = 0; i < 5; i++, p++) { do { if (*p & 2) break; r += *p; } while (0); r = r * 5 + (u32)i; } return r; }
NI u32 calls(u32 x) { for (int i = 0; i < 3; i++, x = f(x, 2), f(x, x)) x += (u32)i; return x ^ g; }
NI u32 twod(void) { u32 m[4][4], r = 0; for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) m[i][j] = (u32)(i * 7 + j) ^ g; for (int j = 3; j >= 0; j--) for (int i = 0; i < 4; i++) r = r * 3 + m[i][j]; return r; }
// stay loops: the rest of the clause uses i, a real loop inside, the bound moves, nine iterations
NI u32 s_use(const u8 *p) { u32 r = 0; for (int i = 0; i < 4; i++, p += i) r = r * 3 + *p; return r; }
NI u32 s_loop(u32 x) { u32 r = 0; for (int i = 0; i < 4; i++) { while (x > 9) { x /= 3; r++; } x += 50; } return r * 100 + x; }
NI u32 s_bound(void) { int n = 4; u32 r = 0; for (int i = 0; i < n; i++, n -= (i == 9)) r += 3; return r + (u32)n; }
NI u32 s_move(const u8 *p) { int n = 6; u32 r = 0; for (int i = 0; i < n; i++, n--) r = r * 3 + p[n]; return r + (u32)n; }
NI u32 s_vol(const u8 *p) { volatile int i; u32 r = 0; for (i = 0; i < 4; i++, p++) r += *p * (u32)i; return r; }
int main(void) {
    u8 a[160], b[160]; u32 h = 99; for (int i = 0; i < 160; i++) { h = h * 1103515245u + 12345u; a[i] = (u8)(h >> 16); b[i] = (u8)(h >> 20); }
    for (int k = 0; k < 12; k++) { a[k + 3] = 7; u32 c = calls(a[k]), d = twod(); printf("%u %u %u %u %u %u %u %u %u %u %u %u\n", satd(a + k, 16, b + k * 2, 9), cont(a + k), brk(a + k), brk(b + k), inner_brk(a + k), c, d, s_use(b + k), s_loop(a[k] * 999u), s_bound(), s_move(b + k), s_vol(a + k)); }
    return 0;
}
