// Values kept over several calls (src/gpu_ir_vreg.cuh: vr_known, vr_self): a store in front of a call goes only if the place in memory has the value on every way there.
#include <stdio.h>
#include <stdlib.h>
#define NI __attribute__((noinline))
typedef struct N { int v; struct N *l, *r, *next; } N;
static int cnt; static long acc;
NI int ext(int x) { cnt++; return (x * 7 + cnt) % 11; }
NI void clob(long a, long b, long c, long d, long e, long f) { acc = acc * 31 + a + 2 * b + 3 * c + 5 * d + 7 * e + 11 * f; }
NI int walk(N* n, int* lab, int dep, long k) {                 // never written: one store each
    if (!n || !lab || dep > 12) return 0;
    if (ext(n->v) == 3) return 0;
    clob(dep, k, n->v, 1, 2, 3);
    for (N* e = n->l; e; e = e->next) if (walk(e, lab, dep + 1, k ^ 5)) return 1;
    clob(k, dep, 0, 0, 0, lab[dep]);
    return 0;
}
NI long arms(long a, long b, long c, long d, int n) {          // written in one arm, in the loop, behind a call
    for (int i = 0; i < n; i++) {
        ext(i); if (i & 1) a += c; clob(a, b, c, d, i, 0);
        if (i % 3 == 0) { b = ext((int)a); clob(b, a, 0, 0, 0, 0); } else ext((int)b);
        if (i % 5 == 4) { c ^= i; continue; }
        d += ext((int)d & 255); clob(d, c, b, a, 0, 1);
    }
    return a + 3 * b + 5 * c + 7 * d;
}
NI unsigned narrow(unsigned char a, short b, unsigned c, int n) {
    do { ext(a); a += 200; ext(b); b -= 30000; ext(c); if (n & 2) c += a; ext(a + b); } while (--n > 0);
    return a + (b << 3) + c;
}
NI int sw(int k, long x, long y) {
    for (int i = 0; i < 9; i++) switch ((k + i) % 6) { case 0: x++; ext(1); case 1: ext((int)x); break; case 2: y = x; ext(2); break; case 3: ext((int)y); x = ext(3); break; case 4: if (ext(4) > 8) return (int)(x - y); default: y -= 3; ext(5); }
    return (int)(x * 3 + y);
}
NI int tree(N* n, int s) { if (!n) return s; int a = tree(n->l, s + 1), b = tree(n->r, a ^ s); return a * 3 + b - s + n->v; }
int main(void) {
    static N p[64]; int lab[16]; for (int i = 0; i < 16; i++) lab[i] = i * i;
    for (int i = 0; i < 64; i++) { p[i].v = i * 13 % 17; p[i].l = 2 * i + 1 < 64 ? &p[2 * i + 1] : 0; p[i].r = 2 * i + 2 < 64 ? &p[2 * i + 2] : 0; p[i].next = (i & 1) && i + 1 < 64 ? &p[i + 1] : 0; }
    int w = walk(p, lab, 0, 99); printf("%d %ld %d\n", w, acc, cnt); long m = arms(1, 2, 3, 4, 40); printf("%ld %ld\n", m, acc);
    unsigned n1 = narrow(9, 77, 5, 1), n2 = narrow(250, -3, 1, 13); printf("%u %u\n", n1, n2); for (int k = 0; k < 6; k++) printf("%d ", sw(k, k, 9)); w = tree(p, 3); printf("\n%d %d\n", w, cnt);
    return 0;
}
