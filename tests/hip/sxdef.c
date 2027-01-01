// The sign extension of an `int` at its definition instead of at every use (GPUCC_SXDEF, src/gpu_ir_sxdef.cuh), and values that must keep theirs
#include <stdio.h>
#include <limits.h>
#define NI __attribute__((noinline))
static int A[256]; static char T[512]; static long G[4];
// pays: one step, many uses
NI int decode(const char* in, int off, char* out, int n) {
    int o = 0;
    while (n > 0) {
        out[o++] = (char)(in[off] << 2 | in[off + 1] >> 4);
        out[o++] = (char)(in[off + 1] << 4 | in[off + 2] >> 2);
        out[o++] = (char)(in[off + 2] << 6 | in[off + 3]);
        off += 4; n -= 3;
    }
    return o + off;
}
NI int equal(const int* a, const int* b, int n) { while (n--) if (a[n] != b[n]) return 0; return 1; }
// the upper half is read as well: unsigned, zero-extended, in the same register
NI unsigned long both(const int* a, unsigned u, int k) {
    unsigned long s = 0;
    for (; k > 0; k--) { s += (unsigned long)u + a[(int)u & 255] + a[((int)u + 1) & 255] + (u >> 1); u += 0x60000000u; }
    return s;
}
// wraps on purpose (unsigned arithmetic), then used as a signed index offset
NI long wraps(const int* m, unsigned u, int k) {
    long s = 0;
    for (; k > 0; k--) { int i = (int)u; s += (long)i * 3 + (long)i / 5 + m[(i & 127)]; G[k & 3] += (long)i; u += 0x50000001u; }
    return s;
}
// negative indices, several definitions, one of them behind a branch, one from a call
NI int pick(int x) { return x * 7 - 90; }
NI long defs(const int* mid, int i, int n) {
    long s = 0;
    while (n-- > 0) {
        s += mid[i] + 2L * mid[i + 1] - mid[i - 1] + (long)i;
        if (s & 1) i = -i; else if (s & 2) i = pick(n & 15); else i += 3;
        if (i > 90 || i < -90) i = (int)(signed char)(s & 63);
    }
    return s * 3 + i;
}
// around a loop, and used behind it in 64 bits
NI long after(const int* a, int i, int n) {
    long s = 0;
    do { s += a[i] ^ a[i + 2]; s += a[i + 1]; i += 2; } while (i < n);
    return s + (long)i * 1000000007L;
}
// seven arguments, all of them indices
NI long args(const int* a, int b, int c, int d, int e, int f, int g) {
    long s = 0; int t;
    for (t = 0; t < 5; t++) s = s * 3 + a[b] + a[b + 1] + a[c] * a[c + 1] + a[d] - a[d + 2] + a[e] + a[f] + a[g] + a[e + 1] + a[f + 1];
    return s;
}
NI long sw(const int* a, int i, int n) {
    long s = 0;
    while (n--) {
        switch (a[n & 31] & 7) { case 0: i++; break; case 1: i += 5; break; case 2: i = n; break; case 3: i ^= 1; break; case 4: i = -i; break; case 5: i <<= 1; break; default: i--; }
        i = i < 0 ? (i + 64) & 63 : i & 127;
        s += a[i] + a[i + 1] * 3L + (long)i;
    }
    return s;
}
NI long ext(int i, int n) { long s = 0; while (n--) { s += (long)i; s ^= (long)i << 3; s += (long)i >> 2; i = (int)((unsigned)i * 2654435761u); } return s; }
int main(void) {
    int i; char out[512];
    for (i = 0; i < 256; i++) A[i] = i * 37 % 101 - 50;
    for (i = 0; i < 512; i++) T[i] = (char)(i * 13 + 5);
    i = decode(T, 7, out, 200); printf("%d %d %d %d\n", i, out[0], out[100], out[200]);
    printf("%d %d %d\n", equal(A, A, 256), equal(A, A + 1, 100), equal(A, A + 101, 50));
    printf("%lu %lu\n", both(A, 5, 40), both(A, 0xFFFFFFF0u, 33));
    printf("%ld ", wraps(A, 1, 50)); printf("%ld ", wraps(A, 0x7FFFFFFFu, 9)); printf("%ld\n", G[1] + G[2]);
    printf("%ld %ld\n", defs(A + 128, -5, 200), defs(A + 128, 40, 77));
    printf("%ld %ld\n", after(A, 0, 200), after(A + 50, -40, -3));
    printf("%ld\n", args(A, 1, 20, 33, 47, 58, 69));
    printf("%ld %ld\n", sw(A, 3, 300), sw(A + 9, 0, 41));
    printf("%ld %ld %ld\n", ext(INT_MIN, 20), ext(-1, 7), ext(INT_MAX, 50));
    return 0;
}
