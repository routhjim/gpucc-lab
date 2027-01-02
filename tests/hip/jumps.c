// Answers of small functions, and other questions that the way there has settled (GPUCC_JUMPS, src/gpu_ir_jumps.cuh). Compared with gcc.
#include <stdio.h>
typedef struct { unsigned f1, f2, t1, t2; int s; } E;
static int after(const E *m, const E *n) {
    if (n->f1 > m->t1) { if (n->f2 > m->t2) return 1; return 0; }
    if (n->f1 <= m->f1) return 0;
    if (n->t2 < m->f2) return 0;
    unsigned a = n->f1 - m->f1, b = m->t1 - n->f1;
    return a > b && a > 3;
}
__attribute__((noinline)) int link_(E **e, int n) {
    int best = 0; for (int i = 0; i < n; i++) { E *m = e[i]; if (m->s > best) best = m->s; for (int j = i + 1; j < n; j++) { E *q = e[j]; if (after(m, q) && m->s >= q->s) q->s = m->s - (int)((q->f1 - m->f1) >> 2); } } return best;
}
static int kind(int c) { if (c >= '0' && c <= '9') return 1; if (c == ' ' || c == '\t') return 2; if (c < 0) return -1; return 0; }
__attribute__((noinline)) int words(const char *p) { int w = 0, d = 0, in = 0; for (; *p; p++) { switch (kind(*p)) { case 1: d++; break; case 2: in = 0; continue; case -1: return -1; } if (!in) { w++; in = 1; } } return w * 100 + d; }
__attribute__((noinline)) int flag(int *v, int n) { int i = 0, done = 0, s = 0; while (!done) { if (i >= n) done = 1; else { s = s * 3 + v[i]; if (v[i] == 7) done = 2; i++; } } return s * 4 + done; }
__attribute__((noinline)) int again(int *v, int n) { int s = 0, r; for (int i = 0; i < n; i++) { r = 0; if (v[i] > 3) { r = 1; if (v[i] & 1) r = 2; } if (r == 2) s += 5; else if (r) s ^= 9; else s--; } return s; }
__attribute__((noinline)) long wide(int a, int b) { long k; if (a < b) k = -1; else if (a > b) k = 1L << 33; else k = 0; if ((int)k == 0) return k + 3; if (k < 0) return 8; return k; }
static _Bool both(int a, int b) { return a && b; }
__attribute__((noinline)) int bools(int a, int b, int c) { int r = 0; if (both(a, b) || both(b, c)) r |= 1; if (!both(a, c) && !(a || b)) r |= 2; if ((a && b) == (b && c)) r |= 4; return r; }
__attribute__((noinline)) int used(int a, int *o) { int r = a > 3 ? 1 : 0; *o = r; if (r) return a; return r - 1; }
__attribute__((noinline)) int jump(int n) { int st = 0, c = 0; top: switch (st) { case 0: st = 2; c += 1; goto top; case 1: st = 3; c += 10; goto top; case 2: st = n > 4 ? 1 : 3; c += 100; goto top; } return c; }
int main(void) {
    static E x[40]; E *e[40]; unsigned r = 5; int v[40], o;
    for (int i = 0; i < 40; i++) { r = r * 1103515245u + 12345u; e[i] = &x[i]; x[i] = (E){(r >> 8) % 90, (r >> 14) % 90, 0, 0, (r >> 20) % 50}; x[i].t1 = x[i].f1 + (r >> 5) % 9; x[i].t2 = x[i].f2 + (r >> 9) % 9; v[i] = (r >> 17) % 13; }
    printf("%d\n", link_(e, 40)); for (int i = 0; i < 40; i++) printf("%d ", x[i].s); puts("");
    printf("%d %d %d\n", words("ab 12\tc3  d"), words(""), words("x\xff"));
    for (int n = 0; n < 40; n++) printf("%d %d ", flag(v, n), again(v, n)); puts("");
    for (int a = -1; a < 2; a++) for (int b = -1; b < 2; b++) printf("%ld %d %d ", wide(a, b), bools(a, b, a + 1), bools(a, b, 0)); puts("");
    for (int a = 2; a < 7; a++) { int t = used(a, &o); printf("%d %d %d ", t, o, jump(a)); } puts(""); return 0;
}
