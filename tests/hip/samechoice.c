// A choice between values that do not change is made in front of the loop (GPUCC_RANGECUT bit 4, docs/rangecut.md). Compared with gcc.
#include <stdio.h>
#define min(a,b) ((a)>(b)?(b):(a))
#define max(a,b) ((a)>(b)?(a):(b))
static char P[4096]; static unsigned long cols = 61; volatile int sink;
__attribute__((noinline)) int seg(char *pl, unsigned long x1, unsigned long y1, unsigned long x2, unsigned long y2) {
    unsigned long x, y, index;
    if (x1 == x2) { index = min(y1, y2) * cols + x1; for (y = min(y1, y2); y <= max(y1, y2); y++, index += cols) { if (pl[index]) return 0; } }
    else { index = y1 * cols + min(x1, x2); for (x = min(x1, x2); x <= max(x1, x2); x++, index++) { if (pl[index]) return 0; } }
    return 1;
}
__attribute__((noinline)) long changes(int a, int b) {          // the bound moves: must stay in the loop
    long s = 0; for (int i = 0; i < (a > b ? a : b); i++) { s += i; if (i & 1) a--; else b--; } return s;
}
__attribute__((noinline)) long init_sets(int n, int m) { long s = 0; int i, k; for (i = 0, k = n + 2; i < (k < m ? k : m); i++) s = s * 3 + i; return s; }
__attribute__((noinline)) long by_pointer(int a, int b) { int *p = &a; long s = 0; for (int i = 0; i < (a > b ? a : b); i++) { s += i; if (*p > 3) *p -= 2; } return s; }
__attribute__((noinline)) long shadow(int a, int b) { long s = 0; for (int i = 0; i < 9; i++) { int a = i * 5 % 7; s = s * 7 + (a > b ? a : b); } return s + a; }
__attribute__((noinline)) long types(unsigned a, int b, signed char c, unsigned short d) {
    long s = 0; for (long i = 0; i < 6; i++) { s = s * 11 + (c < b ? c : b) + (a < b ? a : b); s ^= (c > d ? c : d); } return s;
}
__attribute__((noinline)) long nested(int n, int m, int *v) {
    long s = 0;
    for (int i = 0; i < (n < m ? n : m); i++) for (int j = (i > 2 ? i : 2); j < (n > m ? n : m); j++) { if (v[j & 15] == (n > 5 ? 3 : m)) continue; s += i * j + (i < j ? m : n); }
    return s;
}
__attribute__((noinline)) long trap(int n, int d) { long s = 0; for (int i = 0; i < n; i++) if (d) s += (n > 2 ? 100 / d : 7); return s; }
__attribute__((noinline)) long into(int n, int m, int k) {       // a jump into the loop
    long s = 0; int i = 3; if (k) goto in; for (i = 0; i < (n < m ? n : m); i++) { s += 2; in: s += i; } return s;
}
__attribute__((noinline)) long duff(int k, int a, int b) { long s = 0; int i = 0; switch (k) { case 0: while (i < (a > b ? a : b)) { s += 5; case 1: s += i; i++; } } return s; }
__attribute__((noinline)) int dowhile(int n, int m) { int i = 0, s = 0; do { s += (n > m ? n : m); i++; } while (i < (n < m ? n : m)); return s; }
__attribute__((noinline)) int elsefor(int c, int n, int m) { int s = 0; if (c) s = 9; else for (int i = 0; i < (n < m ? n : m); i++) s += i; return s; }
int main(void) {
    unsigned r = 7; long h = 0; int v[16];
    for (int i = 0; i < 4096; i++) { r = r * 1103515245u + 12345u; P[i] = (r >> 16) % 23 == 0; } for (int i = 0; i < 16; i++) v[i] = i % 5;
    for (int t = 0; t < 3000; t++) { r = r * 1103515245u + 12345u; unsigned a = (r >> 8) % 60, b = (r >> 14) % 60, c = (r >> 20) % 60; h = h * 31 + seg(P, a, b, a, c) * 2 + seg(P, a, b, c, b); }
    printf("%ld\n", h); h = 0;
    for (int a = -3; a < 12; a++) for (int b = -3; b < 12; b++) {
        h = h * 31 + changes(a, b); h = h * 31 + init_sets(a, b); h = h * 31 + by_pointer(a, b); h = h * 31 + shadow(a, b); h = h * 31 + types(a, b, b - a, a * b); h = h * 31 + nested(a, b, v);
        h = h * 31 + trap(a, 0) + trap(a, 1); h = h * 31 + into(a, b, a & 1); h = h * 31 + duff(a & 1, a, b); h = h * 31 + dowhile(a, b); h = h * 31 + elsefor(a & 1, a, b); printf("%ld\n", h); }
    return 0;
}
