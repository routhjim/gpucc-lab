// Leaf functions whose frame opt2 removes (o2c_frame_stage): no frame at all when every local is in
// a register, the red zone below rsp when locals stay in memory. Output is compared with gcc's.
#include <stdio.h>
#include <stdint.h>
#include <stdarg.h>
#include <string.h>

#define NI __attribute__((noinline))
NI static int add3(int a, int b, int c) { return a + b * 2 + c * 3; }
NI static long many(long a, long b, long c, long d, long e, long f, long g, long h, long i) { return a + 2*b + 3*c + 4*d + 5*e + 6*f + 7*g + 8*h + 9*i; }   /* stack arguments */
NI static double fp(double x, float y, int n) { double s = x; for (int i = 0; i < n; i++) s = s * 0.5 + y; return s; }
NI static unsigned loop(const unsigned char *p, unsigned n) { unsigned h = 5381; while (n--) h = h * 33u ^ *p++; return h; }
NI static int local_arr(int k) { int v[8]; for (int i = 0; i < 8; i++) v[i] = i * k; int s = 0; for (int i = 7; i >= 0; i--) s = s * 3 + v[(i * 5) & 7]; return s; }
NI static long local_big(int k) { long v[40]; for (int i = 0; i < 40; i++) v[i] = (long)i * k; long s = 0; for (int i = 0; i < 40; i += 3) s += v[i] ^ v[39 - i]; return s; }   /* too big for the red zone */
struct S { int a; short b; char c[5]; double d; };
NI static double agg(int k) { struct S s; s.a = k; s.b = (short)(k * 3); s.d = 1.25; memset(s.c, k, sizeof s.c); struct S t = s; t.a += t.c[2] + s.b; return t.d * t.a; }
NI static int addr_taken(int k) { int x = k, *p = &x; for (int i = 0; i < 3; i++) *p += i; volatile int y = x; return y + x; }
NI static uint64_t wide(uint64_t a, uint64_t b) { unsigned __int128 m = (unsigned __int128)a * b; return (uint64_t)(m >> 64) ^ (uint64_t)m; }
NI static int sw(int k) { switch (k) { case 0: return 10; case 1: return 21; case 2: return 32; case 3: return 43; case 4: return 54; case 5: return 65; case 6: return 76; default: return -1; } }
NI static int early(const int *p, int n) { if (!p) return -1; if (n <= 0) return 0; int s = 0; for (int i = 0; i < n; i++) { if (p[i] < 0) return s; s += p[i]; } return s; }
NI static long manyvars(long a, long b) {   /* more values than caller-saved registers */
    long c = a + b, d = a - b, e = a * b, f = a ^ b, g = a | b, h = a & b, i = c + d, j = e + f, k = g + h, l = i * j, m = k - l, n = c * e, o = d * f, p = g * i;
    for (int q = 0; q < 3; q++) { c += d; d ^= e; e += f; f -= g; g += h; h ^= i; i += j; j -= k; k += l; l ^= m; m += n; n -= o; o += p; p ^= c; }
    return c + d + e + f + g + h + i + j + k + l + m + n + o + p;
}
NI static int va(int n, ...) { va_list ap; va_start(ap, n); int s = 0; for (int i = 0; i < n; i++) s += va_arg(ap, int) * (i + 1); va_end(ap); return s; }
NI static int al(int n) { char *b = __builtin_alloca((size_t)n + 1); for (int i = 0; i < n; i++) b[i] = (char)(i * 7); int s = 0; for (int i = 0; i < n; i++) s += b[i]; return s; }
NI static int vla(int n) { int v[n]; for (int i = 0; i < n; i++) v[i] = i * i; return v[n - 1] + v[n / 2]; }
NI static int nonleaf(int a) { return add3(a, a + 1, a + 2) + sw(a & 7); }
NI static int rec(int n) { return n < 2 ? n : rec(n - 1) + rec(n - 2); }
static int (*volatile fptr)(int, int, int) = add3;
NI static void out_param(int a, int *lo, int *hi) { int t[2]; t[0] = a & 0xff; t[1] = a >> 8; *lo = t[0]; *hi = t[1]; }
NI static float mixed(const float *v, int n) { float mx = v[0], mn = v[0]; double acc = 0; for (int i = 1; i < n; i++) { if (v[i] > mx) mx = v[i]; if (v[i] < mn) mn = v[i]; acc += v[i]; } return (float)(mx - mn + acc); }
NI static int deep(int a) {   /* a red-zone candidate that is interrupted by signals in real programs: only values */
    int t[4]; t[0] = a; t[1] = a * 2; t[2] = a * 3; t[3] = a * 4;
    unsigned char raw[16]; memcpy(raw, t, 16);
    int s = 0; for (int i = 0; i < 16; i++) s = s * 5 + raw[i];
    return s;
}
int main(void) {
    static const unsigned char txt[] = "leaf functions without a frame";
    int arr[6] = {4, 8, 15, 16, -23, 42}; float fv[5] = {1.5f, -2.25f, 8.0f, 0.5f, 3.0f};
    printf("%d %ld %g %u\n", add3(1, 2, 3), many(1, 2, 3, 4, 5, 6, 7, 8, 9), fp(3.0, 0.25f, 5), loop(txt, sizeof txt - 1));
    printf("%d %ld %g %d\n", local_arr(3), local_big(7), agg(6), addr_taken(11));
    printf("%llu %d %d %d %d\n", (unsigned long long)wide(0x123456789abcdefull, 0xfedcba9876543210ull), sw(3), sw(9), early(arr, 6), early(0, 3));
    printf("%ld %d %d %d\n", manyvars(12345, -678), va(4, 1, 2, 3, 4), al(100), vla(9));
    printf("%d %d %d\n", nonleaf(5), rec(15), fptr(7, 8, 9));
    int lo, hi; out_param(0x1234, &lo, &hi);
    printf("%d %d %g %d\n", lo, hi, mixed(fv, 5), deep(77));
    return 0;
}
