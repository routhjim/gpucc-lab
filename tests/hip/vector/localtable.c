// Local arrays of numbers that are only read are built once (src/gpu_const_array.hpp), and look-alikes that have to stay.
#include <stdio.h>
#include <string.h>
#define NI __attribute__((noinline))
#define TAB {7, 0, 1, 16, 4, 12, 6, 14, 8, 2, 3, 10}
typedef unsigned char u8;
typedef struct { int a, b; } P;
NI int t_plain(int i) { int m[] = TAB; return m[i]; }
NI P t_struct(P p) { int m[12] = TAB; P q; q.a = m[p.a]; q.b = m[p.b]; return q; }
NI int t_short(int i) { u8 const m[20] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}; return m[i] + (int)sizeof(m); }
NI double t_two(int i, int j) { const double m[3][4] = {{1, 2, .5, 1.0 / 3}, {-1, +2, 3, 4}, {5, 6, 7}}; return m[i][j]; }
NI int t_block(int n) { int s = 0; for (int i = 0; i < n; i++) { unsigned short m[] = TAB; s += m[i % 12] & m[(i + 1) % 12]; } return s; }
NI int n_store(int i) { int m[] = TAB; m[i] = 5; return m[0] + m[i]; }
NI int n_inc(int i) { int m[] = TAB; (m[i])++; return m[i]; }
NI int n_pre(int i) { int m[] = TAB; --m[i]; return m[i]; }
NI int use(int *p, int i) { p[i] += 3; return p[i]; }
NI int n_ptr(int i) { int m[] = TAB; return use(m, i) + m[i]; }
NI int n_addr(int i) { int m[] = TAB; return use(&m[i], 0) + m[i]; }
NI int n_row(int i) { int m[3][4] = TAB; return use(m[i], 1) + m[i][1]; }
NI int n_shadow(int i) { int m[] = TAB; { int m[2]; m[0] = i; m[1] = 2; i = m[0] + m[1]; } return m[i]; }
NI int n_expr(int i) { int m[] = {7, 0, 1, 16, 4, 12, 6, 14, 8, 2, 3, i}; return m[i]; }
NI int n_arith(int i) { int m[] = TAB; *(m + i) = 9; return m[i]; }
NI int n_mem(int i) { int m[] = TAB; memset(m, i, sizeof m); return m[i]; }
NI int n_old(int i) { int m[] = TAB, k = m[i]; m[i] = k + 1; return m[i] * k; }
NI int n_paren(int i) { int m[] = TAB; int *p = &(m[i]); *p = 77; return m[i]; }
NI int n_typeof(int i) { int m[] = TAB; __typeof__(m[0]) k = m[i]; k++; return k; }
int main(void) {
    long h = 0;
    for (int r = 0; r < 3; r++) for (int i = 0; i < 9; i++) {
        P p = {i, 8 - i}; p = t_struct(p);
        int v[] = {t_plain(i), p.a, p.b, t_short(i), (int)(t_two(i % 3, i % 4) * 60), t_block(i * 5), n_store(i), n_inc(i), n_pre(i), n_ptr(i), n_addr(i), n_row(i % 3), n_shadow(i), n_expr(i), n_arith(i), n_mem(i), n_old(i), n_paren(i), n_typeof(i)};
        for (unsigned k = 0; k < sizeof v / sizeof *v; k++) { h = h * 31 + v[k]; if (!r) printf("%d ", v[k]); }
        if (!r) printf("\n");
    }
    printf("%ld\n", h);
    return 0;
}
