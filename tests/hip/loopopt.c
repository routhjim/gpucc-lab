// Loop-optimizer regression: counter narrowing, in-place updates, loop inversion, indexed addressing,
// floating-point temporaries. Output must match a gcc build exactly (integer results, and floating
// point computed in a fixed order without fast-math).
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <limits.h>

#define NOINL __attribute__((noinline))

static NOINL long wrap_int(int start, int steps) {
    int i = start; long acc = 0;
    for (int k = 0; k < steps; k++) { i = (int)((unsigned)i + 1u); acc += i; }   // wraps through INT_MAX
    return acc ^ (long)i;
}
static NOINL unsigned long wrap_uint(unsigned start, int steps) {
    unsigned u = start; unsigned long acc = 0;
    for (int k = 0; k < steps; k++) { u += 3; acc += u; }
    return acc + ((unsigned long)u << 1);
}
static NOINL long neg_index(const int* mid, int lo, int hi) {
    long s = 0;
    for (int i = lo; i < hi; i++) s += mid[i] * (long)i;
    return s;
}
static NOINL long down_count(const short* a, int n) {
    unsigned long s = 0;
    for (int i = n - 1; i >= 0; i--) s = s * 3 + (unsigned long)a[i];
    return (long)s;
}
static NOINL unsigned mixed_width(unsigned char* b, int n, long bias) {
    unsigned h = 0;
    for (int i = 0; i < n; i++) {
        long t = (long)b[i] * i + bias;
        h = h * 31u + (unsigned)(t >> 3);
        b[i] = (unsigned char)(h >> 24);
    }
    return h;
}
static NOINL uint32_t rotl_mix(const uint32_t* a, int n, int r) {
    uint32_t h = 0x9E3779B9u;
    for (int i = 0; i < n; i++) {
        h ^= a[i];
        h = (h << 7) | (h >> 25);
        h += (a[i] << (r & 31)) | (a[i] >> ((32 - r) & 31));
        h = (h >> 11) | (h << 21);
    }
    return h;
}
static NOINL uint64_t rotl64_mix(const uint64_t* a, int n) {
    uint64_t h = 0x9E3779B97F4A7C15ull;
    for (int i = 0; i < n; i++) { h ^= a[i]; h = (h << 13) | (h >> 51); h *= 5; }
    return h;
}
static NOINL int while_break(const int* a, int n, int stop) {
    int i = 0; unsigned c = 0;
    while (i < n) {
        if (a[i] == stop) break;
        if (a[i] & 1) { i += 2; continue; }
        c += (unsigned)a[i]; i++;
    }
    return (int)(c * 1000u + (unsigned)i);
}
static NOINL int do_while(int n) {
    int s = 0, i = 0;
    do { s += i * i; i++; } while (i < n);
    return s;
}
static NOINL int nested(int n, int m) {
    int s = 0;
    for (int i = 0; i < n; i++)
        for (int j = i; j < m; j++) {
            if ((i ^ j) & 4) continue;
            s += i * j;
        }
    return s;
}
static NOINL int empty_body(int n) {
    int i;
    for (i = 0; i < n; i += 7) ;
    return i;
}
static NOINL long cond_calls(long (*f)(int, int), int n) {
    long s = 0;
    for (int i = 0; i < n && s < 1000000; i++) s += f(i, 3);
    return s;
}
static NOINL double fsum(const double* a, const float* b, int n, double k) {
    double s = 0.0; float t = 1.5f;
    for (int i = 0; i < n; i++) { s += a[i] * k - b[i] / (double)(i + 1); t = t * 0.75f + b[i]; }
    return s + t;
}
static NOINL double fnested(double x, double y, double z, int n) {
    double r = 0;
    for (int i = 0; i < n; i++) r += ((x + i) * (y - i) - (z * i) / (x + 1.0)) * ((y + z) - (x - i) * 0.5);
    return r;
}
static NOINL double fcall(double x) { return x * 2.0 + 1.0; }
static NOINL double fmixed(const double* a, int n) {
    double s = 0, p = 1.0;
    for (int i = 0; i < n; i++) { s += fcall(a[i]) * p; p = p * 0.5 + 0.25; }
    return s;
}
static NOINL float fsel(const float* a, int n, float lim) {
    float m = -1e30f, s = 0;
    for (int i = 0; i < n; i++) { float v = a[i]; if (v > lim) v = lim; if (v > m) m = v; s += v; }
    return m + s;
}
typedef struct { int k; short s; char c; double d; long q; } Rec;
static NOINL long structs(Rec* r, int n) {
    long s = 0;
    for (int i = 0; i < n; i++) { r[i].q += r[i].k * (long)r[i].s - r[i].c; s += r[i].q + (long)r[i].d; }
    return s;
}
static NOINL int clampsel(const unsigned char* src, unsigned char* dst, int n, int num, int sh) {
    int over = 0;
    for (int i = 0; i < n; i++) {
        int v = (src[i] * num) >> sh;
        dst[i] = (unsigned char)(v > 255 ? 255 : v);
        over += (v > 255) ? 1 : 0;
        over -= (v < 3 && i > 2) ? v : 0;
    }
    return over;
}
static long addmul(int a, int b) { return (long)a * b + 1; }
static int g_tab[64];
static NOINL int global_idx(int n) {
    int s = 0;
    for (int i = 0; i < n; i++) { g_tab[i & 63] += i; s += g_tab[(i * 7) & 63]; }
    return s;
}
static NOINL long two_d(int rows, int cols) {
    static int m[12][9];
    unsigned long s = 0;
    for (int r = 0; r < rows; r++) for (int c = 0; c < cols; c++) m[r][c] = r * 16 + c;
    for (int c = cols - 1; c >= 0; c--) for (int r = 0; r < rows; r++) s = s * 7 + (unsigned long)m[r][c];
    return (long)s;
}
static NOINL unsigned long ptr_walk(const char* p) {
    unsigned long h = 5381;
    while (*p) h = h * 33 + (unsigned char)*p++;
    return h;
}
static NOINL long big_step(long n) {
    long s = 0;
    for (long i = 0; i < n; i += 0x40000000L) s += i >> 20;
    for (unsigned long u = 0xFFFFFFFF00000000ul; u != 0; u += 0x40000000ul) s ^= (long)(u >> 28);
    return s;
}

static NOINL long sel_mix(const int* a, int n, long big) {
    long s = 0; unsigned u = 0; short sh = 0; int cnt = 0, neg = 0;
    for (int i = 0; i < n; i++) {
        int v = a[i];
        long w = v > 0 ? (long)v * 3 : big;
        unsigned x = (v & 1) ? 0xFFFFFFF0u : (unsigned)v;
        sh = (short)(v < -1000 ? -7 : v);
        int z = v == 0 ? 0 : 1;
        if (v > 100 && v < 5000000) cnt++;
        if (v < 0 || (v & 2)) neg += 2;
        if (!(v & 4)) u += x;
        if (cnt > 40) cnt = 0;
        s += w + sh + z;
        if (s > big) s -= big;
    }
    return s + u + cnt * 7 + neg;
}
static NOINL long cond_wrap(const int* a, int n) {
    int c = INT_MAX - 3; unsigned d = 0xFFFFFFFDu; long e = -2;
    for (int i = 0; i < n; i++) {
        if (a[i] & 1) c = (int)((unsigned)c + 1u);
        if (a[i] & 2) d++;
        if (a[i] & 4) e -= 0x7FFFFFFF;
    }
    return (long)c * 2 + (long)d + e;
}
static NOINL unsigned long pun(double x, int n) {
    union { double d; unsigned long u; unsigned w[2]; } v;
    double acc = 0; float f = 1.0f;
    for (int i = 0; i < n; i++) {
        v.d = x + i;
        acc += (double)(v.w[1] >> 20) + (double)(v.u & 0xFF);
        f = f * 0.5f + (float)v.w[0] * 1e-9f;
        v.w[1] ^= 0x100000u;
        acc += v.d * 1e-300;
    }
    return (unsigned long)acc + (unsigned long)f;
}
static NOINL double fcond(const double* a, int n, double lo, double hi) {
    double s = 0, m = lo; int c = 0;
    for (int i = 0; i < n; i++) {
        double v = a[i];
        if (v > lo && v < hi) { s += v; c++; }
        if (v > m) m = v;
        s = s < 1e6 ? s : s * 0.5;
    }
    return s + m + c;
}
static NOINL float fparams(float a, float b, double c, float d, int n) {
    float r = a;
    for (int i = 0; i < n; i++) { r = r * b + d; c = c * 0.999 + r; d = -d; }
    return r + (float)c;
}
static NOINL int minmax(const int* a, int n, int* lo_out) {
    int lo = a[0], hi = a[0]; unsigned char best = 0; long sum = 0;
    for (int i = 1; i < n; i++) {
        if (a[i] < lo) lo = a[i];
        if (a[i] > hi) hi = a[i];
        unsigned char b = (unsigned char)a[i];
        best = b > best ? b : best;
        sum += (a[i] < 0 ? -a[i] : a[i]) >> 4;
    }
    *lo_out = lo;
    return hi ^ best ^ (int)sum;
}

#define ROTR32(x, n) ((((x) & 0xFFFFFFFF) >> (n)) | ((x) << (32 - (n))))
static NOINL uint32_t sigma(uint32_t* st, const uint32_t* w, int n) {
    for (int i = 0; i < n; i++) {
        uint32_t t1 = st[7] + (ROTR32(st[4], 6) ^ ROTR32(st[4], 11) ^ ROTR32(st[4], 25)) + (st[6] ^ (st[4] & (st[5] ^ st[6]))) + w[i];
        uint32_t t2 = (ROTR32(st[0], 2) ^ ROTR32(st[0], 13) ^ ROTR32(st[0], 22)) + ((st[0] & st[1]) | (st[2] & (st[0] | st[1])));
        st[7] = st[6]; st[6] = st[5]; st[5] = st[4]; st[4] = st[3] + t1;
        st[3] = st[2]; st[2] = st[1]; st[1] = st[0]; st[0] = t1 + t2;
    }
    return st[0] ^ st[3] ^ st[5];
}
// things that look like rotates but are not
static NOINL uint64_t not_rot(const uint64_t* a, int n) {
    uint64_t h = 0;
    for (int i = 0; i < n; i++) {
        uint64_t x = a[i];
        uint32_t lo = (uint32_t)x, y = (uint32_t)(x >> 7);
        h += (uint32_t)(x << 7) | (uint32_t)(x >> 25);          /* x is 64 bits wide: bits 32.. leak in */
        h ^= (uint64_t)((lo << 7) | (lo >> 24)) << 1;            /* counts add up to 31 */
        h += (lo << 9) | (y >> 23);                              /* two different values */
        h ^= (uint64_t)(((int32_t)lo >> 27) | (int32_t)(lo << 5)); /* arithmetic shift */
        uint32_t z = lo << 11; lo += 3; h += z | (lo >> 21);     /* value changed in between */
        h = (h << 17) + (h >> 47) + ((x << 40) ^ (x >> 24));     /* real 64-bit rotates */
    }
    return h;
}

int main(void) {
    static int ia[256]; static short sa[64]; static unsigned char ba[200], bb[200];
    static uint32_t ua[128]; static uint64_t qa[64]; static double da[128]; static float fa[128];
    static Rec rec[40];
    uint32_t r = 77u;
    for (int i = 0; i < 256; i++) { r = r * 1664525u + 1013904223u; ia[i] = (int)(r >> 9) - 3000000; }
    for (int i = 0; i < 64; i++) { sa[i] = (short)(ia[i] >> 3); qa[i] = ((uint64_t)(uint32_t)ia[i] << 29) ^ (uint32_t)ia[i + 64]; }
    for (int i = 0; i < 200; i++) ba[i] = (unsigned char)(ia[i] >> 5);
    for (int i = 0; i < 128; i++) { ua[i] = (uint32_t)ia[i] * 2654435761u; da[i] = ia[i] * 0.001; fa[i] = (float)(ia[i + 100] % 1000) * 0.25f; }
    for (int i = 0; i < 40; i++) { rec[i].k = ia[i]; rec[i].s = sa[i]; rec[i].c = (char)ia[i + 7]; rec[i].d = da[i]; rec[i].q = i; }

    printf("wrap_int %ld %ld\n", wrap_int(INT_MAX - 5, 11), wrap_int(-3, 7));
    printf("wrap_uint %lu %lu\n", wrap_uint(0xFFFFFFF0u, 40), wrap_uint(5, 3));
    printf("neg_index %ld\n", neg_index(ia + 128, -100, 90));
    printf("down_count %ld\n", down_count(sa, 64));
    { unsigned m1 = mixed_width(ba, 200, -12345678901L); unsigned m2 = mixed_width(ba, 13, 99); printf("mixed_width %u %u\n", m1, m2); }
    for (int rr = 0; rr < 40; rr += 13) printf("rotl_mix %u\n", rotl_mix(ua, 128, rr));
    printf("rotl64 %llu\n", (unsigned long long)rotl64_mix(qa, 64));
    printf("while_break %d %d\n", while_break(ia, 256, ia[201]), while_break(ia, 0, 1));
    printf("do_while %d %d\n", do_while(0), do_while(37));
    printf("nested %d %d\n", nested(23, 31), nested(0, 5));
    printf("empty %d %d\n", empty_body(100), empty_body(0));
    printf("cond_calls %ld\n", cond_calls(addmul, 100000));
    printf("fsum %.6f\n", fsum(da, fa, 128, 1.25));
    printf("fnested %.6f\n", fnested(1.5, -2.25, 3.125, 50));
    printf("fmixed %.6f\n", fmixed(da, 128));
    printf("fsel %.4f\n", (double)fsel(fa, 128, 100.0f));
    printf("structs %ld\n", structs(rec, 40));
    { int c1 = clampsel(ba, bb, 200, 400, 8); int c2 = clampsel(bb, ba, 200, 3, 9); printf("clampsel %d %d\n", c1, c2); }
    { unsigned long h = 0; for (int i = 0; i < 200; i++) h = h * 131 + ba[i] + bb[i]; printf("bytes %lu\n", h); }
    printf("global_idx %d\n", global_idx(1000));
    printf("two_d %ld\n", two_d(12, 9));
    printf("ptr_walk %lu\n", ptr_walk("the quick brown fox jumps over the lazy dog"));
    printf("big_step %ld\n", big_step(0x500000000L));
    { uint32_t st[8]; for (int i = 0; i < 8; i++) st[i] = ua[i + 9]; printf("sigma %u\n", sigma(st, ua, 128)); }
    printf("not_rot %llu\n", (unsigned long long)not_rot(qa, 64));
    printf("sel_mix %ld %ld\n", sel_mix(ia, 256, 9000000L), sel_mix(ia, 3, -5L));
    printf("cond_wrap %ld\n", cond_wrap(ia, 256));
    printf("pun %lu\n", pun(3.25, 40));
    printf("fcond %.6f\n", fcond(da, 128, -500.0, 1500.0));
    printf("fparams %.5f\n", (double)fparams(1.25f, 0.875f, 3.0, -0.5f, 60));
    { int lo = 0; int mm = minmax(ia, 256, &lo); printf("minmax %d %d\n", mm, lo); }
    return 0;
}
