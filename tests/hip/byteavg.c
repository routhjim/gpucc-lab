/* (a + b + 1) >> 1 over unsigned bytes: vpavgb (src/gpu_vec_rewrite.hpp, Node::AVG) */
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#define NI __attribute__((noinline))
typedef uint8_t pixel;
NI void av(pixel *d, const pixel *a, const pixel *b, int n) { for (int i = 0; i < n; i++) d[i] = (a[i] + b[i] + 1) >> 1; }
NI void av_cast(pixel *d, const pixel *a, const pixel *b, int n) { for (int i = 0; i < n; i++) d[i] = (pixel)((1 + a[i] + b[i]) >> 1); }
NI void av_block(pixel *d, long ds, const pixel *a, long as, const pixel *b, long bs, int w, int h) { for (int y = 0; y < h; y++) { for (int x = 0; x < w; x++) d[x] = (a[x] + b[x] + 1) >> 1; d += ds; a += as; b += bs; } }
#define FILTER(a, b, c, d) ((((a + b + 1) >> 1) + ((c + d + 1) >> 1) + 1) >> 1)
NI void av_half(pixel *d0, pixel *dh, pixel *dv, const pixel *s0, const pixel *s1, const pixel *s2, int n) { for (int x = 0; x < n; x++) { d0[x] = FILTER(s0[x], s1[x], s0[x + 1], s1[x + 1]); dh[x] = FILTER(s0[x + 1], s1[x + 1], s0[x + 2], s1[x + 2]); dv[x] = FILTER(s1[x], s2[x], s1[x + 1], s2[x + 1]); } }
NI void av16(pixel *d, const pixel *a, const pixel *b) { for (int i = 0; i < 16; i++) d[i] = (a[i] + b[i] + 1) >> 1; }
NI void av12(pixel *d, const pixel *a, const pixel *b) { for (int i = 0; i < 12; i++) d[i] = (a[i] + b[i] + 1) >> 1; }
/* not that average */
NI void no_round(pixel *d, const pixel *a, const pixel *b, int n) { for (int i = 0; i < n; i++) d[i] = (a[i] + b[i]) >> 1; }
NI void no_two(pixel *d, const pixel *a, const pixel *b, int n) { for (int i = 0; i < n; i++) d[i] = (a[i] + b[i] + 2) >> 1; }
NI void no_quarter(pixel *d, const pixel *a, const pixel *b, int n) { for (int i = 0; i < n; i++) d[i] = (a[i] + b[i] + 1) >> 2; }
NI void no_signed(int8_t *d, const int8_t *a, const int8_t *b, int n) { for (int i = 0; i < n; i++) d[i] = (a[i] + b[i] + 1) >> 1; }
NI void no_mixed(pixel *d, const pixel *a, const int8_t *b, int n) { for (int i = 0; i < n; i++) d[i] = (a[i] + b[i] + 1) >> 1; }
NI void no_wide(uint16_t *d, const uint16_t *a, const uint16_t *b, int n) { for (int i = 0; i < n; i++) d[i] = (a[i] + b[i] + 1) >> 1; }
NI void no_minus(pixel *d, const pixel *a, const pixel *b, int n) { for (int i = 0; i < n; i++) d[i] = (a[i] - b[i] + 1) >> 1; }
NI void no_three(pixel *d, const pixel *a, const pixel *b, int n) { for (int i = 0; i < n; i++) d[i] = (a[i] + b[i] + d[i] + 1) >> 1; }
NI void no_int(int *d, const pixel *a, const pixel *b, int n) { for (int i = 0; i < n; i++) d[i] = (a[i] + b[i] + 1) >> 1; }
NI void mixed(pixel *d, pixel *e, const pixel *a, const pixel *b, int n) { for (int i = 0; i < n; i++) { d[i] = (a[i] + b[i] + 1) >> 1; e[i] = (3 * a[i] + b[i] + 2) >> 2; } }
static unsigned long h = 5; static void hash(const void *p, int n) { const pixel *c = p; while (n--) h = h * 1000003 + *c++; }
int main(void) {
    static pixel a[65600], b[65600], d[65600], e[300], f[300]; static uint16_t w[300], x[300], z[300]; static int q[300];
    for (int i = 0; i < 65536; i++) { a[i] = i >> 8; b[i] = i; } av(d, a, b, 65536); int bad = 0; for (int i = 0; i < 65536; i++) bad += d[i] != (a[i] + b[i] + 1) / 2; printf("%d wrong\n", bad); hash(d, 65536);
    for (int i = 0; i < 65536; i++) { a[i] = (i * 2654435761u) >> 24; b[i] = (i * 40503u) >> 7; } for (int i = 0; i < 300; i++) { w[i] = i * 977; x[i] = i * 31337; }
    for (int n = 0; n < 71; n++) { int o = n % 5;
        av(d, a + o, b, n); hash(d, 80); av_cast(d + 1, a, b + o, n); hash(d, 80); av_half(d, e, f, a, a + 100, b, n); hash(d, 80); hash(e, 80); hash(f, 80); mixed(d, e, a, b, n); hash(d, 80); hash(e, 80);
        av(a + 500, a + 500, b, n); hash(a + 500, 80); av(a + 601, a + 600, b, n); hash(a + 600, 90); av(a + 700, a + 701, b, n); hash(a + 700, 90); av(a + 808, a + 800, b, n); hash(a + 800, 90);
        no_round(d, a, b, n); hash(d, 80); no_two(d, a, b, n); hash(d, 80); no_quarter(d, a, b, n); hash(d, 80); no_signed((int8_t *)d, (int8_t *)a, (int8_t *)b, n); hash(d, 80); no_mixed(d, a, (int8_t *)b, n); hash(d, 80); no_minus(d, a, b, n); hash(d, 80); no_three(d, a, b, n); hash(d, 80);
        no_wide(z, w, x, n); hash(z, 160); no_int(q, a, b, n); hash(q, 320); }
    for (int wd = 4; wd <= 20; wd += 4) { av_block(d, 64, a, 48, b + 3, 32, wd, 16); hash(d, 1024); } av16(d, a, b); av12(d + 16, a, b); hash(d, 40);
    printf("%016lx\n", h); return 0; }
