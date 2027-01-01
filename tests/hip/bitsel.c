/* A choice made by one bit of data, without a branch (src/gpu_ir_bitsel.cuh), and its look-alikes. Prints sums; compare with gcc. */
#include <stdio.h>
#include <string.h>
#define N __attribute__((noinline))
typedef unsigned char u8; typedef unsigned int u32; typedef unsigned long u64;
static u8 D[4096]; static u32 W[1024]; static u64 Q[512];
/* ---- these become a cmov ---- */
N u64 heap_walk(const u8 *p, long n) { u64 k = 0, s = 0, mask = 0x80; for (long i = 0; i < n; i++) { k = k * 2 + 1; if (*p & mask) ++k; if (k > 500) { s += k; k = 0; } if (mask > 1) mask >>= 1; else { mask = 0x80; ++p; } } return s; }
N u64 heap_both(const u8 *p, long n, u64 mask) { u64 k = 0, s = 0; for (long i = 0; i < n; i++) { if (p[i] & mask) k = 2 * k + 2; else k = 2 * k + 1; if (k > 900) { s ^= k; k = 1; } } return s + k; }
N u32 crc_if(const u8 *p, long n) { u32 c = ~0u; for (long i = 0; i < n; i++) { c ^= p[i]; for (int b = 0; b < 8; b++) if (c & 1) c = (c >> 1) ^ 0xEDB88320u; else c >>= 1; } return ~c; }
N unsigned short crc16(const u8 *p, long n) { unsigned short c = 0; for (long i = 0; i < n; i++) { c ^= (unsigned short)(p[i] << 8); for (int b = 0; b < 8; b++) { if (c & 0x8000) c = (unsigned short)((c << 1) ^ 0x1021); else c <<= 1; } } return c; }
N int bits_out(const u64 *code, const u8 *d, long n, u8 *out) { char bout = 0; int bit = -1; long o = 0; for (long j = 0; j < n; j++) { u64 m = 1ul << 11; for (int i = 0; i < 12; i++) { if (bit == 7) { out[o++] = bout; bit = 0; bout = 0; } else { ++bit; bout <<= 1; } if (code[d[j]] & m) bout |= 1; m >>= 1; } } return (int)o; }
N long sum_bit(const u32 *w, long n) { long s = 0; for (long i = 0; i < n; i++) if (w[i] & 4) s += 3; return s; }
N long sum_bit64(const u64 *w, long n) { long s = 7; for (long i = 0; i < n; i++) if (w[i] & 0x4000000000ul) s ^= i; else s -= 5; return s; }
N long old_value(const u32 *w, long n) { long a = 1; for (long i = 0; i < n; i++) { if (w[i] & 16) a = -a; if (w[i] & 32) a = (a << 1) + 1; if (w[i] & 64) a = ~a & 0xFFFFF; } return a; }
N int narrow(const u8 *p, long n) { short s = 0; signed char c = 0; for (long i = 0; i < n; i++) { if (p[i] & 2) s = (short)(s + 1000); if (p[i] & 8) c = (signed char)(c | 1); else c = (signed char)(c << 1); s ^= c; } return s * 256 + c; }
/* ---- these must keep their meaning whatever becomes of them ---- */
N long counter(const long *v, long n) { long s = 0; for (long i = 0; i < n; i++) if (i & 1) s += 3; else s -= 1; return s + v[0]; }
N long two_bits(const u32 *w, long n) { long s = 0; for (long i = 0; i < n; i++) if (w[i] & 6) s += 1; return s; }
N long guarded(const u32 *w, long **pp, long n) { long s = 0; for (long i = 0; i < n; i++) { long *p = pp[i & 3]; if (w[i] & 1) p = 0; if (!(w[i] & 1)) s += *p; if (p) s ^= *p; } return s; }
N long stores(u32 *w, long n) { long s = 0; for (long i = 0; i < n; i++) { if (w[i] & 1) w[i] += 2; else s++; } return s; }
N long two_results(const u32 *w, long n) { long a = 0, b = 0; for (long i = 0; i < n; i++) if (w[i] & 8) { a += 2; b ^= a; } else b++; return a * 31 + b; }
N long divide(const u32 *w, long n, long d) { long s = 0; for (long i = 0; i < n; i++) if (w[i] & 1) s = s / d + 1; return s; }
N long flag_after(const u32 *w, long n) { long s = 0; for (long i = 0; i < n; i++) { u32 b = w[i] & 2; if (b) s += 1; s += b; if (!b) s ^= 3; } return s; }
N long mask_changed(u32 x, u32 m) { long s = 0; while (m) { if (x & m) x = (x >> 1) + m; else x = x * 2 + 1; m >>= 1; s += x; } return s; }
N long shared(const u32 *w, long n, int z) { long s = 0; for (long i = 0; i < n; i++) { if (z > 3 && i > 5) goto other; if (w[i] & 1) s += 5; else { other: s -= 2; } } return s; }
N long vol(volatile u32 *w, long n) { long s = 0; for (long i = 0; i < n; i++) if (w[i] & 1) s += 5; else s += 2; return s; }
N void fill(long *a, long k) { for (int i = 0; i < 8; i++) a[i] = i * k; }
/* a load with an index, run where the source does not run it, would fault */
N long local_index(const u64 *q, u64 big, long n) { long a[8], s = 0; fill(a, 7); for (long i = 0; i < n; i++) { u64 j = (q[i] & 1) ? big : (q[i] >> 8 & 7); long x = 1; if (!(q[i] & 1)) x = a[j] + 1; s += x; } return s; }
N long local_limit(u64 i, long x) { long a[8]; fill(a, 7); if (i < 8) x = a[i] + 1; return x; }
N long local_and(u64 i, long x, long k) { long a[8], s = 0; fill(a, k); for (int q = 0; q < 3; q++) { if (i < 8 && a[i] < k) x = 5; s += x; i += 1ul << 50; } return s; }
int main(void) {
    u64 r = 88172645463325252ul; static u8 out[8192]; static u64 code[256]; long v[4] = {3, 5, 7, 11}, *pp[4] = {v, v + 1, v + 2, v + 3};
    for (int i = 0; i < 4096; i++) { r ^= r << 13; r ^= r >> 7; r ^= r << 17; D[i] = (u8)r; if (i < 1024) W[i] = (u32)(r >> 20); if (i < 512) Q[i] = r; if (i < 256) code[i] = r >> 40; }
    printf("%lu %lu %lu\n", heap_walk(D, 4096 * 8), heap_both(D, 4096, 4), heap_both(D, 4096, 0));
    printf("%08x %04x\n", crc_if(D, 4096), crc16(D, 4096));
    int o = bits_out(code, D, 4096, out); printf("%d %08x\n", o, crc_if(out, o));
    printf("%ld %ld %ld %d\n", sum_bit(W, 1024), sum_bit64(Q, 512), old_value(W, 1024), narrow(D, 4096));
    printf("%ld %ld %ld\n", counter(v, 1001), two_bits(W, 1024), guarded(W, pp, 1024));
    printf("%ld %ld %ld\n", two_results(W, 1024), divide(W, 1024, 3), flag_after(W, 1024));
    printf("%ld %ld %ld %ld\n", mask_changed(0x12345678u, 0x80000000u), shared(W, 1024, 1), shared(W, 1024, 9), vol(W, 1024));
    printf("%ld %ld %ld %ld\n", local_index(Q, 1ul << 60, 512), local_limit(3, 9), local_limit(1ul << 50, 9), local_and(0, 9, 7));
    printf("%ld", stores(W, 1024)); printf(" %08x\n", crc_if((u8 *)W, sizeof W));
    return 0;
}
