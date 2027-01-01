// A 32-bit (or shorter) negative number assigned to a 64-bit variable under a condition keeps its sign: the select reads all 64 bits of a register that nobody else does.
// Random ones: fuzz_widen.py. Prints the same as with any other compiler.
#include <stdio.h>
#define NI __attribute__((noinline))
NI unsigned long ul(int c, int w) { unsigned long r = 1; if (c) r = w; return r; }
NI long sl(int c, int w) { long r = 1; if (c) r = w; return r; }
NI void st(int c, int w, long *p) { long r = 1; if (c) r = w; *p = r; }
NI long sh(int c, short w) { long r = 1; if (c) r = w; return r; }
NI long ch(int c, signed char w) { long r = 1; if (c) r = w; return r; }
NI long both(int c, int v, int w) { long r; if (c) r = v; else r = w; return r; }
NI long tern(int c, int w) { return c ? (long)w : 7L; }
NI long diff(int c, const int *p, int w) { const int *q = p; if (c) q = p + w; return q - p; }
NI long lowest(const int *a, int n) { long m = 1000; for (int i = 0; i < n; i++) if (a[i] < m) m = a[i]; return m; }
NI long last(const int *a, int n, int w) { long m = 1; for (int i = 0; i < n; i++) if (a[i]) m = w; return m; }
NI long idx(int c, const char *b, int w) { long r = 2; if (c) r = w; return b[r]; }
int main(void) {
    static const int a[5] = {4, -9, 0, 12, -2}; static const char b[9] = "abcdefgh"; long o;
    for (int c = 0; c < 2; c++) for (int w = -5; w < 2; w += 3) {
        st(c, w, &o);
        printf("%lu %ld %ld %ld %ld %ld %ld %ld %ld %ld %d\n", ul(c, w), sl(c, w), o, sh(c, w), ch(c, w), both(c, w, -w), tern(c, w), diff(c, a + 2, w), lowest(a, 5), last(a, 5, w), (int)idx(c, b + 5, w));
    }
    return 0;
}
