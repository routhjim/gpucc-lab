/* What the GPU must reproduce bit for bit: the grouping of the scalars in the product, integers,
 * subtraction, NaNs, infinities, denormals. One line per function with a hash of the result; the
 * output must equal gcc's (-O1 -ffp-contract=off) on every path. Functions whose names start with
 * "cpu" have a nest that must never run on the GPU. */
#include <math.h>
#include <stdio.h>
#include <string.h>
#define N 45
#define M 38
#define K 51
#define NEST for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) for (int k = 0; k < K; k++)
static double A[N][K], B[K][M], C[N][M];
static float fA[N][K], fB[K][M], fC[N][M];
static int iA[N][K], iB[K][M], iC[N][M];
static unsigned uA[N][K], uB[K][M], uC[N][M];
static long lA[N][K], lB[K][M], lC[N][M];
static unsigned long long qA[N][K], qB[K][M], qC[N][M];
static double x = 1.1, y = 0.3; static float fx = 1.1f; static int ix = -7; static unsigned ux = 4000000007u; static long lx = 123456789012345677;

static void sa(void)   { NEST C[i][j] += x * A[i][k] * B[k][j]; }
static void sa2(void)  { NEST C[i][j] += A[i][k] * x * B[k][j]; }
static void sb(void)   { NEST C[i][j] += A[i][k] * (B[k][j] * x); }
static void sb2(void)  { NEST C[i][j] += x * B[k][j] * A[i][k]; }
static void post(void) { NEST C[i][j] += A[i][k] * B[k][j] * x; }
static void post2(void){ NEST C[i][j] += x * (B[k][j] * A[i][k]); }
static void xy(void)   { NEST C[i][j] += x * y * A[i][k] * B[k][j]; }
static void two(void)  { NEST C[i][j] += 2 * A[i][k] * B[k][j]; }
static void hoist(void){ for (int i = 0; i < N; i++) for (int k = 0; k < K; k++) { double t = y * A[i][k]; for (int j = 0; j < M; j++) C[i][j] += t * B[k][j]; } }
static void minus(void){ NEST C[i][j] -= A[i][k] * B[k][j]; }
static void minusx(void){ NEST C[i][j] -= A[i][k] * B[k][j] * x; }
static void accm(void) { for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) { double s = 0; for (int k = 0; k < K; k++) s -= A[i][k] * B[k][j]; C[i][j] += s; } }
static void scale(void){ for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) { C[i][j] *= y; for (int k = 0; k < K; k++) C[i][j] += x * A[i][k] * B[k][j]; } }
static void scale0(double z) { for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) { C[i][j] *= z; for (int k = 0; k < K; k++) C[i][j] += A[i][k] * B[k][j]; } }
static void w0(void)   { scale0(0.0); }
static void f(void)    { NEST fC[i][j] += fA[i][k] * fB[k][j]; }
static void ff(void)   { NEST fC[i][j] += fx * fA[i][k] * fB[k][j]; }
static void fl(void)   { NEST fC[i][j] += lx * fA[i][k] * fB[k][j]; }
static void in(void)   { NEST iC[i][j] += iA[i][k] * iB[k][j]; }
static void un(void)   { NEST uC[i][j] -= ux * uA[i][k] * uB[k][j]; }
static void lo(void)   { NEST lC[i][j] += ix * lA[i][k] * lB[k][j]; }
static void lou(void)  { NEST qC[i][j] -= ux * qA[i][k] * qB[k][j]; }
static void luu(void)  { NEST qC[i][j] += ux * ux * qA[i][k] * qB[k][j]; }   /* wraps at 32 bits, then widens */
static void iacc(void) { for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) { unsigned s = 0; for (int k = 0; k < K; k++) s += uA[i][k] * uB[k][j]; uC[i][j] = s; } }
static void iscal(void){ for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) { qC[i][j] *= 3; for (int k = 0; k < K; k++) qC[i][j] += qA[i][k] * qB[k][j]; } }

static void cpu_scatter(void) { NEST C[i][j] += x * A[i][k] * y * B[k][j]; }    /* ((x a) y) b: no kernel for it */
static void cpu_split(void)   { NEST C[i][j] += (x * A[i][k]) * (y * B[k][j]); }
static void cpu_wide(void)    { NEST fC[i][j] += 1.1 * fA[i][k] * fB[k][j]; }    /* float elements, double arithmetic */
static void cpu_fpint(void)   { for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) { iC[i][j] *= 0.5; for (int k = 0; k < K; k++) iC[i][j] += iA[i][k] * iB[k][j]; } }
static void cpu_mixint(void)  { NEST lC[i][j] += iA[i][k] * iB[k][j]; }

#define F(n) { #n, n }
static const struct { const char* name; void (*fn)(void); } fns[] = { F(sa), F(sa2), F(sb), F(sb2), F(post), F(post2), F(xy), F(two), F(hoist), F(minus),
    F(minusx), F(accm), F(scale), F(w0), F(f), F(ff), F(fl), F(in), F(un), F(lo), F(lou), F(luu), F(iacc), F(iscal),
    F(cpu_scatter), F(cpu_split), F(cpu_wide), F(cpu_fpint), F(cpu_mixint) };

static unsigned long long s = 88172645463325252ull;
static unsigned long long r(void) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
static double val(int kind) {
    double m = 1.0 + (double)(r() >> 12) / 4503599627370496.0;
    if (r() & 1) m = -m;
    if (kind == 1) return ldexp(m, (int)(r() % 40) - 20);
    if (kind == 2) return ldexp(m, -535 + (int)(r() % 16));                      /* products are denormal */
    if (kind == 3 && r() % 97 == 0) return r() & 1 ? INFINITY : r() & 1 ? -INFINITY : NAN;
    return m;
}
static unsigned long long h;
static void hash(const void* p, size_t n) { for (size_t i = 0; i < n; i++) { h ^= ((const unsigned char*)p)[i]; h *= 1099511628211ull; } }

int main(int argc, char** argv) {
    (void)argv;
    for (int kind = argc > 1 ? 3 : 0; kind < (argc > 1 ? 4 : 3); kind++)
        for (unsigned q = 0; q < sizeof fns / sizeof fns[0]; q++) {
            int i, j, k;
            for (i = 0; i < N; i++) for (k = 0; k < K; k++) { A[i][k] = val(kind); fA[i][k] = kind == 2 ? (float)ldexp(val(1), -66) : (float)val(kind); iA[i][k] = (int)r() >> 18; uA[i][k] = (unsigned)r(); lA[i][k] = (long)r() >> 34; qA[i][k] = r(); }
            for (k = 0; k < K; k++) for (j = 0; j < M; j++) { B[k][j] = val(kind); fB[k][j] = kind == 2 ? (float)ldexp(val(1), -66) : (float)val(kind); iB[k][j] = (int)r() >> 20; uB[k][j] = (unsigned)r(); lB[k][j] = (long)r() >> 36; qB[k][j] = r(); }
            for (i = 0; i < N; i++) for (j = 0; j < M; j++) { C[i][j] = val(kind); fC[i][j] = (float)val(kind); iC[i][j] = (int)r() >> 8; uC[i][j] = (unsigned)r(); lC[i][j] = (int)r(); qC[i][j] = r(); }
            fns[q].fn();
            h = 1469598103934665603ull;
            hash(C, sizeof C); hash(fC, sizeof fC); hash(iC, sizeof iC); hash(uC, sizeof uC); hash(lC, sizeof lC); hash(qC, sizeof qC);
            printf("%d %-12s %016llx\n", kind, fns[q].name, h);
        }
    return 0;
}
