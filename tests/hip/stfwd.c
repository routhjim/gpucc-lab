// A value read from where it was stored a moment ago (src/gpu_ir_stfwd.cuh), and look-alikes that must be read from memory. Output as with gcc.
#include <stdio.h>
#include <string.h>
#define NI __attribute__((noinline))
#define N 64
static float fa[N + 8], fb[N + 8], fc[N + 8]; static double da[N + 8], db[N + 8]; static int ia[N + 8], ib[N + 8]; static long la[N + 8]; static unsigned char ca[N + 8]; static short sa[N + 8];
// taken
NI static void rec(float* a, float* b, const float* c, int n) { for (int i = 1; i < n; i++) { a[i] = b[i - 1] + c[i] * 0.5f; b[i] = a[i] + c[i] * 0.25f; } }
NI static double sum(double* a, const double* b, int n) { double s = 0; for (int i = 0; i < n; i++) { a[i] = b[i] * 1.5 + s * 0.125; s += a[i]; if (a[i] > 40.0) s -= a[i] * 0.5; } return s; }
NI static int mx(int* a, int* b, int n) { int s = 0; for (int i = 0; i < n; i++) { a[i] = (a[i] >> 1) / 7 + b[i]; if (a[i] > s) s = a[i] * b[s & 3] & 1023; } return s; }
NI static long wide(long* a, int n) { long s = 0; for (int i = 0; i < n; i++) { a[i] = (a[i] + 5) * 0x10001; s += a[i] / 3; s ^= a[i]; } return s; }
NI static int bytes(unsigned char* a, short* b, int n) { int s = 0; for (int i = 0; i < n; i++) { a[i] = (unsigned char)(s * 7 + i * 33); s += a[i]; b[i] = (short)(s * 1201); s ^= b[i]; s += (signed char)a[i]; } return s; }
// the store is wider than what is read, and the other way round
NI static long punned(long* a, int n) { long s = 0; for (int i = 0; i < n; i++) { a[i] = s * 0x123456789abcdefL + i; unsigned u; memcpy(&u, &a[i], 4); s += u; short h; memcpy(&h, (char*)&a[i] + 2, 2); s ^= h; } return s; }
NI static long narrow(long* a, int n) { long s = 0; for (int i = 0; i < n; i++) { int k = (int)s + i; memcpy(&a[i], &k, 4); s += a[i]; } return s; }
NI static float bits(float* a, int n) { float s = 1; for (int i = 0; i < n; i++) { int k; a[i] = s * 1.5f; memcpy(&k, &a[i], 4); k ^= 0x80000000; memcpy(&a[i], &k, 4); s = a[i] + 1.0f; } return s; }
// another store in between: elsewhere in the same array, or through a pointer that may be the same
NI static float between(float* a, float* b, int n) { float s = 0; for (int i = 0; i < n; i++) { a[i] = b[i] + s; a[i + 1] = 2.0f; a[i + 2] = s; s += a[i] * 0.5f; } return s; }
NI static int alias(int* a, int* b, int j, int n) { int s = 0; for (int i = 0; i < n; i++) { a[i] = s + i; b[j + i] = 7; s += a[i]; } return s; }
NI static int overlap(int* a, int n) { int s = 0; for (int i = 0; i < n; i++) { a[i] = s + 3 * i; short h = (short)(s + 9); memcpy((char*)&a[i] + 2, &h, 2); s += a[i] & 0xffffff; } return s; }
// the index or the register of the value changes in between; a label; a call
NI static int moved(int* a, int n) { int s = 0; for (int i = 0; i + 1 < n; i++) { a[i] = s * 3 + i; i++; s += a[i]; a[i] = s; s = s * 5 + 1; s += a[i] * 2; } return s; }
NI static int lab(int* a, const int* b, int n) { int s = 0; for (int i = 0; i < n; i++) { a[i] = s + b[i]; if (b[i] & 1) a[i] = 5 * i; s += a[i]; } return s & 0xffff; }
static int* hook; NI static int poke(int i) { hook[i] += 11; return 1; }
NI static int calls(int* a, int n) { int s = 0; for (int i = 0; i < n; i++) { a[i] = s + i; s += poke(i); s += a[i]; s &= 0xfffff; } return s; }
// volatile: read as written
NI static int vol(volatile int* a, int n) { int s = 0; for (int i = 0; i < n; i++) { a[i] = s + i; s += a[i]; s += a[i] >> 1; s &= 0xfffff; } return s; }
static void reset(void) { for (int i = 0; i < N + 8; i++) { fa[i] = i * 0.5f; fb[i] = (i % 9) * 0.25f; fc[i] = (i % 5) - 1.5f; da[i] = i; db[i] = (i % 13) * 0.75; ia[i] = i * 37 % 101; ib[i] = i * 53 % 97; la[i] = i * 1234567L; ca[i] = (unsigned char)(i * 11); sa[i] = (short)(i * 777); } }
NI static unsigned long hash(void) { unsigned long h = 1469598103934665603ul; const void* p[] = {fa, fb, da, ia, ib, la, ca, sa}; unsigned long z[] = {sizeof fa, sizeof fb, sizeof da, sizeof ia, sizeof ib, sizeof la, sizeof ca, sizeof sa}; for (int k = 0; k < 8; k++) for (unsigned long i = 0; i < z[k]; i++) h = (h ^ ((const unsigned char*)p[k])[i]) * 1099511628211ul; return h; }
#define T(x, f) do { reset(); printf(#x " " f " ", x); printf("%lx\n", hash()); } while (0)
int main(void) {
    reset(); rec(fa, fb, fc, N); printf("rec %lx\n", hash()); reset(); rec(fa, fa, fc, N); printf("rec same %lx\n", hash()); reset(); rec(fa + 1, fa, fc, N); printf("rec shifted %lx\n", hash());
    T(sum(da, db, N), "%.17g"); T(sum(da, da + 1, N), "%.17g"); T(mx(ia, ib, N), "%d"); T(mx(ia, ia, N), "%d"); T(wide(la, N), "%ld"); T(bytes(ca, sa, N), "%d");
    T(punned(la, N), "%ld"); T(narrow(la, N), "%ld"); T(bits(fa, 20), "%.9g"); T(between(fa, fb, N), "%.9g"); T(between(fa, fa, N), "%.9g");
    T(alias(ia, ib, 0, N), "%d"); T(alias(ia, ia, 0, N), "%d"); T(alias(ia, ia, 1, N), "%d"); T(overlap(ia, N), "%d"); T(moved(ia, N), "%d"); T(lab(ia, ib, N), "%d");
    hook = ia; T(calls(ia, N), "%d"); T(vol(ia, N), "%d");
    return 0;
}
