/* Values computed again in the same straight run of code (src/gpu_ir_blockcse.cuh), hoisted values that differ by a constant, and look-alikes: what changed in between,
   volatile locals, locals written through a pointer, early exits, flags in use, more values than slots, calls. */
#include <setjmp.h>
#include <stdio.h>
#include <string.h>
#define NI __attribute__((noinline))
typedef struct { double v, x, y, z; } V4; typedef struct { int a, b; short c; char d[5]; long e; int f[3]; } S44; typedef struct { char a, b, c; } S3;
static unsigned long h = 14695981039346656037ul; static int calls;
static void mix(const void *p, unsigned long n) { const unsigned char *c = p; while (n--) h = (h ^ *c++) * 1099511628211ul; }
#define OUT(e) do { long r_ = (long)(e); mix(&r_, 8); } while (0)
NI static int call(int x) { calls += x; return x ^ 5; }
NI static double id(double x) { calls++; return x; }
NI static void force(const V4 *ra, const V4 *rb, V4 *f, const double *q, int n) { int i, j; for (i = 0; i < n; i++) for (j = 0; j < n; j++) {
    double r = ra[i].v + rb[j].v - (ra[i].x * rb[j].x + ra[i].y * rb[j].y + ra[i].z * rb[j].z), e = id(-r), dx = ra[i].x - rb[j].x, dy = ra[i].y - rb[j].y, dz = ra[i].z - rb[j].z;
    f[i].v += q[j] * e; f[i].x += q[j] * dx * e; f[i].y += q[j] * dy * e; f[i].z += q[j] * dz * e; } }
NI static long fields(S44 *s, int i, int j, int w) { s[i].a += s[j].b; s[i].b ^= s[j].a + w; s[i].c = (short)(s[j].c - s[i].a); s[i].d[j & 3] = (char)s[i].b; s[i].e += s[j].e * 3; s[i].f[1] = s[j].f[2] + s[i].f[0]; return s[i].e + s[j].f[1]; }
NI static long changed(S44 *s, int i) { long r = s[i].a + s[i].b; i++; r = r * 3 + s[i].a + s[i].b; i += s[i].c & 1; r = r * 3 + s[i].a - s[i].e; return r; }          /* the index changes */
NI static long moved(S44 *s, S44 *t, int i) { long r = s[i].a + s[i].b; s = t; r = r * 3 + s[i].a + s[i].b; return r; }                                                /* the base changes */
NI static long byptr(S44 *s, int i, int *p, int **q) { *q = &i; { long r = s[i].a + s[i].b; **q = *p; r = r * 3 + s[i].a + s[i].b; return r; } }                          /* written through a pointer */
NI static long vol(S44 *s, int k) { volatile int i = k; long r = s[i].a + s[i].b; i = i + 1; r = r * 3 + s[i].a + s[i].b + s[i].c; return r; }
static jmp_buf jb; NI static void jump(int x) { if (x) longjmp(jb, x); }
NI static long back(S44 *s, int k) { volatile int i = k; long r = 0; if (setjmp(jb) == 0) { r = s[i].a + s[i].b; i = k + 1; jump(1); } r = s[i].a * 3 + s[i].b + s[i].c; return r; }
NI static long wide(int a, int b, int c, int d) { long r = 0;      /* more values than slots, and all of them twice */
    r += ((a << 3) + b) * 1l ^ ((b << 3) + c) * 2l ^ ((c << 3) + d) * 3l ^ ((d << 3) + a) * 5l ^ ((a << 4) - c) * 7l ^ ((b << 4) - d) * 9l ^ ((c << 4) - a) * 11l ^ ((d << 4) - b) * 13l ^ ((a & 31) + (b & 15)) * 17l ^ ((c & 31) + (d & 15)) * 19l; r = r * 31 + call(a);
    r += ((a << 3) + b) * 23l ^ ((b << 3) + c) * 29l ^ ((c << 3) + d) * 31l ^ ((d << 3) + a) * 37l ^ ((a << 4) - c) * 41l ^ ((b << 4) - d) * 43l ^ ((c << 4) - a) * 47l ^ ((d << 4) - b) * 53l ^ ((a & 31) + (b & 15)) * 59l ^ ((c & 31) + (d & 15)) * 61l; return r; }
NI static int flags(unsigned a, unsigned b) { unsigned x = (a & 0xff0) + b, y; if ((a & 0xff0) + b == 0) return 1; y = (a & 0xff0) + b - 7; if ((int)((a & 0xff0) + b - 7) < 0) return (int)x; if ((a & 0xff0) + b < b) return (int)y; return (int)(x ^ y); }
NI static long leaves(const S44 *s, int n, int k) { int i; for (i = 0; i < n; i++) { if (s[i].a == k) return s[i].b + s[i].c; if (s[i].b == k) return s[i].a - s[i].c; if (s[i].f[2] == k) break; } return i; }
NI static int small(const S3 *s, const S3 *t, int n) { int i, r = 0; for (i = 0; i < n; i++) r += s[i].a * t[i].a + s[i].b * t[i].b - s[i].c * t[i].c; return r; }
NI static void grid(double *a, const double *b, int w, int n) { int y, x; for (y = 1; y < n - 1; y++) for (x = 1; x < n - 1; x++) a[y * w + x] = b[y * w + x - 1] + b[y * w + x + 1] * 2 - b[(y - 1) * w + x] + b[(y + 1) * w + x] * 0.5; }
NI static unsigned narrow(unsigned a, int b) { unsigned char c = (unsigned char)(a + b); short s = (short)(a * 3 + b); unsigned r = (unsigned)(c + s); c = (unsigned char)(a + b); s = (short)(a * 3 + b); return r * 7 + (unsigned)(c - s) + (a + b) + (a * 3 + b); }
NI static long loops(S44 *s, int n) { long r = 0; int i, j, k; for (i = 0; i < n; i++) { for (j = 0; j < i; j++) { s[i].a += s[j].a; s[i].b -= s[j].c; r += call(s[i].a & 7); } for (k = i; k < n; k++) { s[i].f[0] ^= s[k].a; s[i].f[1] += s[k].b; s[i].f[2] += 1; } r ^= s[i].f[0] + s[i].f[1]; } return r; }
// a run that ends in a jump table: what the cases need is computed in it (wrong code from 75a1ed5 on: taken for dead)
__attribute__((noinline)) static long tabrun(const long *a, int i, int n, long acc, int op) {
    long x = a[(i * 5 + 3) % n] * 3, y = a[(i * 5 + 3) % n + 1] ^ acc, z = a[(i * 5 + 3) % n + 2] + i; acc += x * y;
    switch (op) { case 0: return x + acc; case 1: return y - acc; case 2: return z * acc; case 3: return x ^ z; case 4: return y * 3 + z; case 5: return acc; case 6: return x - y - z; case 7: acc ^= z; break; default: return acc + 1; }
    return acc * 7 + y; }
__attribute__((noinline)) static long gotorun(const unsigned char *c, const int *k, int n, int pc, int m) {
    static void *const t[4] = {&&add, &&mul, &&mix, &&end}; long acc = 1; int st = 0; goto *t[c[pc]];
add: acc += k[(c[pc + 1] * 9 + m) % n] + k[(c[pc + 1] * 9 + m) % n + 1] * m; pc += 2; if (++st > 50) return -1; goto *t[c[pc]];
mul: acc = acc * (k[(c[pc + 1] * 9 + m) % n] | 1) + k[(c[pc + 1] * 9 + m) % n + 2] % 1003; pc += 2; goto *t[c[pc]];
mix: { int v[4]; for (int i = 0; i < 4; i++) v[i] = k[(i + c[pc + 1]) % n] * m; for (int i = 0; i < 4; i++) acc += v[i] ^ i; } pc += 2; goto *t[c[pc]];
end: return acc * 31 + st; }
int main(void) {
    static V4 a[12], b[12], f[12]; static double q[12], g[400], g2[400]; static S44 s[20], t[20]; static S3 c[30], d[30]; int i, j, *ip; unsigned x = 7;
#define R (x = x * 1103515245u + 12345u, (int)(x >> 16 & 0x7fff))
    for (i = 0; i < 12; i++) { a[i].v = R * 0.25; a[i].x = R * 0.5; a[i].y = R; a[i].z = R * 0.125; b[i].v = R * 0.5; b[i].x = R; b[i].y = R * 0.25; b[i].z = R * 2; q[i] = R * 0.5; }
    for (i = 0; i < 20; i++) { s[i].a = R; s[i].b = R; s[i].c = (short)R; s[i].e = R * 77777l; for (j = 0; j < 3; j++) s[i].f[j] = R; for (j = 0; j < 5; j++) s[i].d[j] = (char)R; t[i] = s[i]; t[i].a ^= 99; t[i].b += 5; }
    for (i = 0; i < 30; i++) { c[i].a = (char)R; c[i].b = (char)R; c[i].c = (char)R; d[i].a = (char)R; d[i].b = (char)R; d[i].c = (char)R; } for (i = 0; i < 400; i++) g2[i] = R * 0.5;
    for (i = 0; i < 12; i++) force(a, b, f, q, i); for (i = 0; i < 12; i++) { OUT(f[i].v * 16); OUT(f[i].x); OUT(f[i].y); OUT(f[i].z); }
    for (i = 0; i < 18; i++) for (j = 0; j < 18; j++) { OUT(fields(s, i, j, i * j)); OUT(wide(i, j, i ^ j, i - j)); OUT(flags((unsigned)(i * 16), (unsigned)(j - i * 16))); OUT(flags((unsigned)i << 4, (unsigned)-j)); OUT(narrow((unsigned)(i * 977), j * 31 - 200)); }
    for (i = 0; i < 17; i++) { OUT(changed(s, i)); OUT(moved(s, t, i)); j = (i * 7) % 20; OUT(byptr(s, i, &j, &ip)); OUT(vol(s, i)); OUT(back(s, i)); OUT(leaves(s, 20, s[i].b)); OUT(leaves(s, 20, s[i].f[2])); OUT(leaves(s, i, -1)); OUT(small(c, d, i)); }
    grid(g, g2, 20, 20); for (i = 0; i < 400; i++) OUT(g[i] * 4); for (i = 0; i < 20; i++) OUT(loops(s, i)); for (i = 0; i < 20; i++) { OUT(s[i].a); OUT(s[i].f[1]); }
    printf("%016lx %d\n", h, calls); { long a[20]; int k[20]; for (int i = 0; i < 20; i++) { a[i] = i * i * 37 - 90; k[i] = i * 71 % 53 - 20; }
      static const unsigned char pr[] = {0, 1, 2, 5, 1, 3, 0, 9, 2, 0, 1, 7, 2, 11, 3, 0}; for (int o = 0; o < 9; o++) for (int i = 0; i < 4; i++) printf("%ld ", tabrun(a, i, 15, o * 3 + 1, o)); for (int m = 1; m < 6; m++) printf("%ld ", gotorun(pr, k, 15, 0, m)); printf("\n"); }
    return 0; }
