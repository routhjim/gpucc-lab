// Floating-point locals whose address was taken and has gone into the accesses (GPUCC_XADDR=1), and short loops of up to 16 passes over a local array whose elements
// are also used one by one; with look-alikes that stay in memory: addresses that go out, volatile objects, type names that hide `volatile`, setjmp.
#include <setjmp.h>
#include <stdio.h>
#define N __attribute__((noinline))
typedef volatile double vd; double *keep; jmp_buf jb;
static void add(float *s, float *a) { *s = *s + *a; }
static void swp(double *a, double *b) { double t = *a; *a = *b; *b = t; }
static void part(double *a, int k) { a[k] += 0.5; }
N void out(double *p) { keep = p; *p += 1; }
N void poke(void) { if (keep) *keep *= 2; }
N float sum(int n) { float t = 0, z; for (int i = 0; i < n; i++) { z = i * 0.5f; add(&t, &z); if (z > 3) t -= 1; } return t; }
N double swaps(int n) { double a = 1, b = 2; for (int i = 0; i < n; i++) { swp(&a, &b); a += i; if (i & 1) swp(&b, &a); } return a * 10 + b; }
N double esc(int n) { double a = 1, b = 2; out(&a); for (int i = 0; i < n; i++) { swp(&a, &b); poke(); b += a; } keep = 0; return a + b; }
N double esc2(int n) { double a = 1, b = 2, r = 0; for (int i = 0; i < n; i++) { swp(&a, &b); r += a; if (i == 2) out(&b); poke(); } keep = 0; return a + b + r; }
N double arr(int n, int k) { double v[3] = {1, 2, 3}; for (int i = 0; i < n; i++) { part(v, 1); v[0] += v[1]; part(v, k); } return v[0] + v[1] * v[2]; }
N double vol(int n) { volatile double a = 1; double b = 2; for (int i = 0; i < n; i++) { b += a; a = b; swp((double*)&a, &b); } return a + b; }
N double volt(int n) { vd a = 1; double b = 2; for (int i = 0; i < n; i++) { b += a; a = b; } return a + b; }
N double jmp(int n) { volatile double a = 1; double b = 2; swp(&b, (double*)&a); if (setjmp(jb) == 0) { a = n; longjmp(jb, 1); } return a; }
N double uni(int n) { union { double d; int i[2]; float f[2]; } u; double b = 1; for (int i = 0; i < n; i++) { u.d = b; swp(&u.d, &b); u.i[0] ^= 1; b += u.d; u.f[1] = 1.5f; b += u.f[1]; } return b; }
N double alia(int n) { double a = 1, b = 2, *p = n & 1 ? &a : &b; for (int i = 0; i < n; i++) { swp(&a, &b); *p += 1; a += b; } return a + b; }
#define R(a, b) (((a) << (b)) | ((a) >> (32 - (b))))
N void mix(unsigned *out_, unsigned *in, int rounds) { unsigned i, x[16]; for (i = 0; i < 16; ++i) x[i] = in[i];
    for (i = rounds; i > 0; i -= 2) { x[4] ^= R(x[0] + x[12], 7); x[8] ^= R(x[4] + x[0], 9); x[12] ^= R(x[8] + x[4], 13); x[0] ^= R(x[12] + x[8], 18); x[9] ^= R(x[5] + x[1], 7); x[13] ^= R(x[9] + x[5], 9); x[1] ^= R(x[13] + x[9], 13);
        x[5] ^= x[2] + x[3]; x[6] += x[7]; x[10] ^= x[11]; x[14] += x[15]; } for (i = 0; i < 16; ++i) out_[i] = x[i] + in[i]; out_[0] += i; }
N unsigned down(unsigned *p) { unsigned x[12], i, r = 0; for (i = 11; i > 0; i--) x[i] = p[i] + i; x[0] = i; x[1] ^= x[2]; x[3] ^= x[4]; x[5] += x[6]; x[7] -= x[8]; for (unsigned j = 0; j < 12u; j += 1) { if (x[j] & 1) continue; r = r * 31 + x[j] - j; if (r > 4000000000u) break; } return r + i; }
N unsigned idx(unsigned *p, int k) { unsigned x[16]; for (int i = 0; i < 16; i++) x[i] = p[i] * 3; x[0] += x[1]; x[2] += x[3]; x[4] += x[5]; x[6] += x[7]; x[k & 15] = 5; unsigned r = 0; for (int i = 0; i < 16; i++) { r ^= x[i] + i; if (i - 20 < 0) r++; } return r; }
N int wrap(void) { unsigned i; int x[16], r = 0; for (i = 0; i < 16; i++) { x[i] = i - 20 > 5 ? 1 : 2; } r = x[0] + x[1] * x[2] + x[3] + x[4] + x[5] + x[6] + x[7] + x[15]; return r * 100 + (int)i; }
int main(void) {
    unsigned a[16], b[16]; for (int i = 0; i < 16; i++) a[i] = i * 2654435761u;
    for (int n = 0; n < 9; n++) { printf("%g %g %g %g %g %g %g %g %g %g\n", sum(n * 3), swaps(n), esc(n), esc2(n), arr(n, n % 3), vol(n), volt(n), jmp(n), uni(n), alia(n)); mix(b, a, n * 2); unsigned h = 0; for (int i = 0; i < 16; i++) h = h * 31 + b[i]; printf("%u %u %u %d\n", h, down(b), idx(b, n), wrap()); a[n] ^= h; }
    return 0;
}
