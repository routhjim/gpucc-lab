// Loop vectoriser: subscripts linear in the counter (columns, flat matrices, reversed) and loop nests whose
// private scalars become rows. Prints a checksum per case; run.sh compares with gcc and reads the report:
//   col_*  must get a vector loop          row_*  must be exchanged with "scalar(s) as rows"
//   no_*   must be neither vectorised nor exchanged (but still be right)
//   mm_*   must get a vector loop: maximum or minimum written as a conditional expression
//   al_*   vectorised or exchanged, and the arrays overlap in some calls
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#define NI __attribute__((noinline))
#define M 600
#define W 24
typedef double D; typedef float F;
static D da[M][W], db[M][W], dx[M * W], dy[M * W], dz[M * W]; static F fa[W][M], fb[W][M], fx[M * W], fy[M * W], fz[M * W]; static int ia[M * W], ib[M * W], ic[M * W]; static uint8_t ub[M * W];
// ---- columns in a vector loop ----
NI void col_lu(D a[][W], D* o, int n, int j) { for (int k = 0; k < n; k++) o[k] = a[k][j] * 1.5 + o[k] * a[k][j + 1] - o[k] * 0.5; }
NI void col_flat(F* a, F* o, int n, int w) { for (int i = 0; i < n; i++) o[i] = o[i] * 0.5f + a[i * w + 3] * 2.0f - 1.0f; }
NI void col_rev(D* o, const D* x, const D* y, int k) { for (int i = 0; i < k; i++) o[i] = o[i] + x[k - i - 1] * 0.25 + y[i]; }
NI void col_int(int* o, const int* a, int n, int w) { for (int i = 0; i < n; i++) o[i] = (o[i] + a[i * w]) * 3 - (a[i * w] ^ 85); }
// ---- private scalars as rows ----
NI void row_mm(D c[][W], D a[][W], D b[][W], int n) { for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) { D s = 0; for (int k = 0; k < n; k++) s += a[i][k] * b[k][j]; c[i][j] = s; } }
NI void row_flat(F* c, const F* a, const F* b, int n, int m, int w) { for (int j = 0; j < n; j++) { F s = 1; for (int k = 0; k < m; k++) s += a[k] * b[k * w + j]; c[j] = s; } }
NI void row_rev(F* c, const F* a, const F* b, int n, int m, int w) { for (int j = 0; j < n; j++) { F s = c[j]; for (int k = 0; k < m; k++) s -= a[k] * b[(m - 1 - k) * w + j]; c[j] = s; } }
NI void row_neg(F* c, const F* a, const F* b, int n, int m, int w) { for (int j = 0; j < n; j++) { F s = c[j]; for (int k = 0; k < m; k++) s -= a[k] * b[k * w + j]; c[j] = s; } }
NI void row_int(int* c, const int* a, const int* b, int n, int m, int w) { for (int j = 0; j < n; j++) { int s = 7; for (int k = 0; k < m; k++) s += a[k] * b[k * w + j]; c[j] = s; } }
NI D row_after(D* c, const D* a, const D* b, int n, int m, int w) { int j, k = 5; D s = 9; for (j = 0; j < n; j++) { s = 0; for (k = 0; k < m; k++) s += a[k] * b[k * w + j]; c[j] = s; } return s + j * 1000 + k; }   // the scalar and the counters are read behind the nest
NI void row_down(F y[][W], F im[][W], int n, int m) { int i, j; F t1, t2, y1, y2; for (j = 0; j < n; j++) { t1 = 0; t2 = 0; y1 = 0; y2 = 0; for (i = m - 1; i >= 0; i--) { y[i][j] = .3f * t1 + .2f * t2 + .5f * y1 - .1f * y2; t2 = t1; t1 = im[i][j]; y2 = y1; y1 = y[i][j]; } } }
NI int row_down2(D* c, const D* a, const D* b, int n, int m, int w) { int j, k = 5; for (j = 0; j < n; j++) { D s = 1; for (k = m; k > 2; k -= 1) s = s * 0.5 + a[k] * b[k * w + j]; c[j] = s; } return j * 1000 + k; }
// ---- maximum and minimum as a conditional expression ----
#define MAXS(p, q) ((p) >= (q) ? p : q)
NI int mm_ge(const int* a, int n) { int m = -5; for (int i = 0; i < n; i++) m = m >= a[i] ? m : a[i]; return m; }
NI int mm_gt(const int* a, int n) { int m = -5; for (int i = 0; i < n; i++) m = a[i] * 3 > m ? (a[i] * 3) : m; return m; }
NI int mm_lt(const int* a, int n) { int m = 77; for (int i = 0; i < n; i++) m = m < a[i] ? m : a[i]; return m; }
NI int mm_le(const int* a, int n) { int m = 77; for (int i = 0; i < n; i++) m = (a[i] ^ 3) <= m ? a[i] ^ 3 : m; return m; }
NI int mm_flip(const int* a, int n) { int m = 7; for (int i = 0; i < n; i++) m = m > a[i] ? a[i] : m; return m; }
NI int mm_uns(const int* a, int n) { unsigned m = 7; for (int i = 0; i < n; i++) m = m > (unsigned)a[i] ? m : (unsigned)a[i]; return (int)m; }
NI int mm_mixed(const int* a, unsigned k, int n) { int m = 7; for (int i = 0; i < n; i++) m = m > a[i] + k ? m : a[i] + k; return m; }   // compared as unsigned
NI void mm_elem(int* t, const int* a, const int* b, int n, int j, int w) { for (int k = 0; k < n; k++) t[j] = MAXS(t[j], a[k] + b[k * w + j]); }   // nussinov
NI int no_mmself(const int* a, int n) { int m = -5; for (int i = 0; i < n; i++) m = m >= m + a[i] ? m : m + a[i]; return m; }
NI int no_mmarm(const int* a, int n) { int m = -5; for (int i = 0; i < n; i++) m = m >= a[i] ? m : a[i] + 1; return m; }
NI int no_mmlong(const long* a, int n) { long m = -5; for (int i = 0; i < n; i++) m = m >= a[i] ? m : a[i]; return (int)m; }
NI int no_mmflt(const F* a, int n) { F m = -5; for (int i = 0; i < n; i++) m = m >= a[i] ? m : a[i]; return (int)(m * 8); }
NI int no_mmshort(const int* a, int n) { short m = -5; for (int i = 0; i < n; i++) m = m >= a[i] ? m : a[i]; return m; }                       // every step cuts the value to 16 bits
NI void no_mmshort2(short* m, const int* a, int n) { for (int i = 0; i < n; i++) m[0] = m[0] >= a[i] ? m[0] : a[i]; }
NI int no_mmread(const int* a, int n) { int m = -5, s = 0; for (int i = 0; i < n; i++) { s += m; m = m >= a[i] ? m : a[i]; } return s * 3 + m; }
// ---- look-alikes ----
NI D no_carry(D* c, const D* a, const D* b, int n, int m, int w) { D s = 0; for (int j = 0; j < n; j++) { for (int k = 0; k < m; k++) s += a[k] * b[k * w + j]; c[j] = s; } return s; }   // read before it is set: a value from the outer pass before
static void put(D* p) { *p += 1; }
NI void no_addr(D* c, const D* a, const D* b, int n, int m, int w) { for (int j = 0; j < n; j++) { D s; put(&s - 0 + 0 * (int)(s = 0)); for (int k = 0; k < m; k++) s += a[k] * b[k * w + j]; c[j] = s; } }
NI void no_vol(D* c, const D* a, const D* b, int n, int m, int w) { for (int j = 0; j < n; j++) { volatile D s = 0; for (int k = 0; k < m; k++) s += a[k] * b[k * w + j]; c[j] = s; } }
NI void no_bound(int* c, const int* a, const int* b, int n, int m, int w) { for (int j = 0; j < n; j++) { int s = 0; for (int k = 0; k < m + (s & 1); k++) s += a[k] * b[k * w + j]; c[j] = s; } }          // the scalar decides the trip count
NI void no_sub(int* c, const int* a, const int* b, int n, int m, int w) { for (int j = 0; j < n; j++) { int s = 0; for (int k = 0; k < m; k++) s += a[s & 7] * b[k * w + j]; c[j] = s; } }                      // ... or an address
NI void no_stcol(D* a, int n, int w) { for (int i = 0; i < n; i++) a[i * w] = a[i * w + 1] * 0.5 + 1; }                                                                                                       // stored elements that are not consecutive
NI void no_ustep(int* o, const int* a, unsigned n, unsigned w) { for (unsigned i = 0; i < n; i++) o[i] = (o[i] + a[(i * w) & 63]) * 3; }
NI void no_uwrap(int* o, const int* a, unsigned n, unsigned k) { for (unsigned i = 0; i < n; i++) o[i] = (o[i] + a[(k - i - 1) % 64u]) * 3 + 1; }
NI void no_bytes(uint8_t* o, const uint8_t* a, int n, int w) { for (int i = 0; i < n; i++) o[i] = o[i] * 3 + a[i * w]; }
NI void no_square(int* o, const int* a, int n) { for (int i = 0; i < n; i++) o[i] = o[i] * 3 + a[i * i]; }                                                                                                    // not linear
// ---- overlapping arrays ----
NI void al_mm(D* c, const D* a, const D* b, int n, int m, int w) { for (int j = 0; j < n; j++) { D s = 0; for (int k = 0; k < m; k++) s += a[k] * b[k * w + j]; c[j] = s; } }
NI void al_col(D* o, const D* a, int n, int w) { for (int i = 0; i < n; i++) o[i] = o[i] * 0.5 + a[i * w] * 1.25 - 0.75 * o[i] * o[i]; }
NI void al_lud(F* a, int size) { for (int i = 0; i < size; i++) {
    for (int j = i; j < size; j++) { F s = a[i * size + j]; for (int k = 0; k < i; k++) s -= a[i * size + k] * a[k * size + j]; a[i * size + j] = s; }
    for (int j = i + 1; j < size; j++) { F s = a[j * size + i]; for (int k = 0; k < i; k++) s -= a[j * size + k] * a[k * size + i]; a[j * size + i] = s / a[i * size + i]; } } }
static uint64_t sum(void) { uint64_t h = 1; const void* t[] = {da, db, dx, dy, dz, fa, fb, fx, fy, fz, ia, ib, ic, ub}; size_t z[] = {sizeof da, sizeof db, sizeof dx, sizeof dy, sizeof dz, sizeof fa, sizeof fb, sizeof fx, sizeof fy, sizeof fz, sizeof ia, sizeof ib, sizeof ic, sizeof ub};
    for (int q = 0; q < 14; q++) for (size_t i = 0; i + 4 <= z[q]; i += 4) { uint32_t v; memcpy(&v, (const char*)t[q] + i, 4); h = (h ^ v) * 0x100000001b3ull; h ^= h >> 29; } return h; }
static void fill(void) { uint32_t s = 5; for (int i = 0; i < M * W; i++) { s = s * 1103515245u + 12345u; const int v = (int)((s >> 16) & 1023) - 500;
    dx[i] = v * .37; dy[i] = (v % 97) * .011; dz[i] = v; fx[i] = v * .37f; fy[i] = (v % 91) * .013f; fz[i] = (F)v; ia[i] = v; ib[i] = v * 7; ic[i] = v ^ 85; ub[i] = (uint8_t)v; ((D*)da)[i] = v * .21; ((D*)db)[i] = v * .043; ((F*)fa)[i] = v * .5f; ((F*)fb)[i] = v * .11f; } }
#define T(name, e) { fill(); D r = 0; e; printf("%s %d %llx %.17g\n", name, n, (unsigned long long)sum(), r); }
int main(void) {
    static const int N[] = {0, 1, 2, 3, 7, 8, 9, 16, 23, 31, 33, 64, 255, 256, 257, 300, 511, 512, 513};
    for (unsigned q = 0; q < sizeof N / sizeof N[0]; q++) {
        const int n = N[q], s = n < W ? n : W - 1;
        T("col_lu", col_lu(da, dx, n, 4)) T("col_flat", col_flat(fx, fy, n, W)) T("col_flat-", col_flat(fx + M * W - 8, fy, n, -W)) T("col_rev", col_rev(dx, dy, dz, n)) T("col_rev=", col_rev(dx, dx, dz, n)) T("col_int", col_int(ia, ib, n, 5)) T("col_int0", col_int(ia, ib, n, 0))
        T("row_mm", row_mm(da, db, db, s)) T("row_mm=", row_mm(da, da, db, s)) T("row_flat", row_flat(fx, fy, fz, n, 11, 513)) T("row_flat0", row_flat(fx, fy, fz, n, 0, 513)) T("row_rev", row_rev(fx, fy, fz, n, 9, 520)) T("row_neg", row_neg(fx, fy, fz + 9 * 600, n, 9, -600)) T("row_neg1", row_neg(fx, fy, fz, n, 9, 1)) T("row_int", row_int(ia, ib, ic, n, 13, 700))
        T("row_down", row_down((F(*)[W])fx, (F(*)[W])fy, s, n)) T("row_down=", row_down((F(*)[W])fx, (F(*)[W])fx, s, n)) T("row_down+", row_down((F(*)[W])(fx + 5 * W), (F(*)[W])fx, s, n)) T("row_down-", row_down((F(*)[W])fx, (F(*)[W])(fx + 3), s, n))
        for (int m = 0; m < 9; m++) { T("row_down2", r = row_down2(dx, dy, dz, n, m, 520)) T("row_down2=", r = row_down2(dx, dy, dx, n, m, 520)) T("row_down2x", r = row_down2(dx + 9 * 520 + n, dy, dx, n, m, 520)) }
        T("row_after", r = row_after(dx, dy, dz, n, 9, 520)) T("row_after0", r = row_after(dx, dy, dz, n, 0, 520)) T("no_carry", r = no_carry(dx, dy, dz, n, 9, 520)) T("no_addr", no_addr(dx, dy, dz, n, 9, 520)) T("no_vol", no_vol(dx, dy, dz, n, 9, 520)) T("no_bound", no_bound(ia, ib, ic, n, 9, 520)) T("no_sub", no_sub(ia, ib, ic, n, 9, 520))
        T("mm_ge", r = mm_ge(ia, n)) T("mm_gt", r = mm_gt(ia, n)) T("mm_lt", r = mm_lt(ia, n)) T("mm_le", r = mm_le(ia, n)) T("mm_flip", r = mm_flip(ia, n)) T("mm_uns", r = mm_uns(ia, n)) T("mm_mixed", r = mm_mixed(ia, 3, n)) T("mm_elem", mm_elem(ic, ia, ib, n, 2, 24)) T("mm_elem=", mm_elem(ia, ia, ib, n, 2, 24)) T("mm_elem==", mm_elem(ia + 9000, ib, ia, n, 0, 24))
        T("no_mmself", r = no_mmself(ia, n)) T("no_mmarm", r = no_mmarm(ia, n)) T("no_mmlong", r = no_mmlong((long*)ia, n)) T("no_mmflt", r = no_mmflt(fx, n)) T("no_mmshort", ia[5] = 70000; r = no_mmshort(ia, n)) T("no_mmshort2", ia[5] = 70000; no_mmshort2((short*)ic, ia, n)) T("no_mmread", r = no_mmread(ia, n))
        T("no_stcol", no_stcol(dx, n, W)) T("no_ustep", no_ustep(ia, ib, n, 5)) T("no_uwrap", no_uwrap(ia, ib, n, 9)) T("no_bytes", no_bytes(ub, ub + 700, n, 7)) T("no_square", no_square(ia, ib, n < 100 ? n : 100))
        T("al_mm", al_mm(dx, dy, dz, n, 5, 520)) T("al_mm1", al_mm(dx + 3, dx, dz, n, 5, 520)) T("al_mm2", al_mm(dx, dy, dx + 1, n, 5, 520)) T("al_mm3", al_mm(dx, dy, dx - 0, n, 5, 1)) T("al_mm4", al_mm(dx + 2 * 520, dy, dx, n, 5, 520)) T("al_col", al_col(dx, dx + 1, n, 2)) T("al_col1", al_col(dx + n, dx, n, 3)) T("al_col2", al_col(dx, dx + 14000, n, -9))
        T("al_lud", for (int i = 0; i < s; i++) fx[i * s + i] += 900; al_lud(fx, s))
    }
    return 0;
}
