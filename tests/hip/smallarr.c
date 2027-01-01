/* Small local arrays in short loops: written out with subscripts of every kind, through an inlined helper's parameter too, c * x, constant indexes */
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#define NI __attribute__((noinline))
typedef uint8_t u8; typedef int16_t s16;
static inline void sub(s16 *d, int n, const u8 *p, int ip, const u8 *q, int iq) { for (int y = 0; y < n; y++) { for (int x = 0; x < n; x++) d[x + y * n] = p[x] - q[x]; p += ip; q += iq; } }
NI void dct(s16 *o, const u8 *a, const u8 *b) { s16 d[16], t[16]; sub(d, 4, a, 16, b, 32);
    for (int i = 0; i < 4; i++) { int s = d[i*4+0] + d[i*4+3], u = d[i*4+1] + d[i*4+2], v = d[i*4+0] - d[i*4+3], w = d[i*4+1] - d[i*4+2]; t[0*4+i] = s + u; t[1*4+i] = 2*v + w; t[2*4+i] = s - u; t[3*4+i] = v - 2*w; }
    for (int i = 0; i < 4; i++) { int s = t[i*4+0] + t[i*4+3], u = t[i*4+1] + t[i*4+2], v = t[i*4+0] - t[i*4+3], w = t[i*4+1] - t[i*4+2]; o[i*4+0] = s + u; o[i*4+1] = 2*v + w; o[i*4+2] = s - u; o[i*4+3] = v - 2*w; } }
/* the helper moves the pointer it was given, or keeps it */
static inline void walk(int *p, int k) { for (int i = 0; i < 4; i++) { *p++ = i * k; p[i * 0 + 3] = k - i; } }
static int *keep; static inline void leak(int *p) { for (int i = 0; i < 4; i++) p[i + 4] = i * 3; keep = p; }
NI int moved(int k) { int v[12] = {0}; walk(v, k); walk(v + 4, k + 1); int s = 0; for (int i = 0; i < 4; i++) s = s * 7 + v[2 * i + 1] + v[i * 3]; return s; }
NI int kept(int k) { int v[8] = {1, 2, 3, 4}; leak(v); int s = 0; for (int i = 0; i < 4; i++) { keep[i * 2] += k; s = s * 5 + v[i * 2] + v[7 - i]; } return s; }
NI int outside(int k) { int v[8]; for (int i = 0; i < 8; i++) v[7 - i] = i * k; for (int i = 0; i < 4; i++) { if (v[i * 2] == 3 * k) continue; if (v[i + i] > 1000) break; v[i * 2 + 1] -= 2 * v[i]; } int s = 0; for (int i = 0; i < 8; i++) s = s * 3 + v[i]; return s; }
NI int two(int n) { s16 m[4][4]; for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) m[j][i] = i * n - j; int s = 0; for (int i = 0; i < 4; i++) { int j = i; s = s * 11 + m[i][3 - i] + m[3 - j][(i + 1) * 1 - 1]; } return s; }
NI int runtime(const int *w, int n) { int v[8] = {0}; for (int i = 0; i < 4; i++) v[w[i] & 7] += i + n; int s = 0; for (int i = 0; i < 4; i++) s = s * 9 + v[i * 2] + v[w[i * 1 + 0] & 7]; return s; }
#define M(name, T, c) NI T name(T x, T y) { T a = c * x, b = x * c; return a * 3 + b + c * (x + y) - c * y; }
M(m2, int, 2) M(m3, int, 3) M(m4, int, 4) M(m9, int, 9) M(m100, int, 100) M(mn, int, -2) M(m0, int, 0) M(u2, unsigned, 2) M(u7, unsigned, 7) M(ub, unsigned, 0x80000001u) M(s2, short, 2) M(l2, long, 2) M(l5, long, 5)
NI int flags(int x) { int r = 2 * x; if (r < 0) return -r; if (!(2 * x)) return 77; return r; }
int main(void) { static u8 a[900], b[900]; s16 o[16]; unsigned long h = 5; for (int i = 0; i < 900; i++) { a[i] = (i * 2654435761u) >> 21; b[i] = (i * 40503u) >> 4; }
#define H(x) h = h * 1000003 + (unsigned long)(x)
    for (int k = 0; k < 400; k++) { dct(o, a + k, b + k); for (int i = 0; i < 16; i++) H(o[i]); } printf("%lx\n", h);
    int w[4] = {3, 9, 3, 6}; for (int k = -5; k < 400; k += 27) { H(moved(k)); H(kept(k)); H(outside(k)); H(two(k)); H(runtime(w, k)); H(flags(k)); H(flags(-k)); } printf("%lx\n", h);
    for (int i = -3; i < 4; i++) for (int j = -40000; j < 50000; j += 13331) { H(m2(j, i)); H(m3(j, i)); H(m4(i, j)); H(m9(j, i)); H(m100(i, j)); H(mn(j, i)); H(m0(j, i)); H(u2(j, i)); H(u7(j, i)); H(ub(j, i)); H(s2(j, i)); H(l2(j * 70000l, i)); H(l5(i, j * 90001l)); } printf("%lx\n", h); return 0; }
