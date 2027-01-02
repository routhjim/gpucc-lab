// Values that live across calls on rare paths only, registers saved in several regions, addresses of locals held over a loop and through functions that
// are taken in, and the look-alikes: another width through the address, an index, two objects, an address that gets out, bytes used again by the next block.
#include <stdio.h>
#include <string.h>
#define NI __attribute__((noinline))
typedef unsigned char u8; typedef unsigned u32; typedef unsigned long long u64;
struct T { const char* z; u32 n; };
struct E { short* top; int err; struct T t; short st[20]; short* end; };
static u64 H = 1469598103934665603ull;
NI void mix(u64 x) { H = (H ^ x) * 1099511628211ull; }
NI long slow(long a, long b) { mix(a * 31 + b); return a ^ (b << 1); }
NI void report(struct E* e, const char* f, struct T* t) { mix(t->n + f[0]); e->err += (int)t->n; }
NI void touch(long* p) { *p += 3; }

NI long rare(long a, long b, long c, int k) {                    // two arms with calls, a short way between them
    long r = a + b;
    if (k & 1) { long s = slow(a, c); r += slow(s, b) + s; }
    r = r * 3 + c;
    if (k & 2) { long s = slow(c, r); r ^= slow(s, a) - s; }
    return r + b;
}
NI long loopexit(const int* v, int n, long a, long b) {
    long s = 0; int i;
    for (i = 0; i < n; i++) { if (v[i] < 0) { s += slow(s, a) + b; if (v[i] == -7) return s + i; } else s += v[i] * b; }
    return s + a + i;
}
static void syntax(struct E* e, struct T t) { if (t.z[0]) report(e, "a%T", &t); else report(e, "b", &t); }
static void push(struct E* e, int x) { e->top++; if (e->top >= e->end) { e->top--; e->err++; slow(x, e->err); return; } *e->top = (short)x; }
NI int parse(const char* z) {                                   // the address of `e` lives over the loop; bytes of `t` are used again
    struct E e; struct T t; int m = 0; memset(&e, 0, sizeof e); e.top = e.st; e.end = e.st + 12;
    while (*z) {
        t.z = z; t.n = (u32)(z[0] * 7);
        if (z[0] == '(') { int w = z[1]; push(&e, w + m); m = w; }
        else if (z[0] == ')') { short w = *e.top; if (e.top > e.st) e.top--; m += w; }
        else if (z[0] == '!') { syntax(&e, t); m = e.err; }
        else { long q = m; u8 c = (u8)z[0]; q = q * 5 + c; m = (int)(q % 1009); }
        z++;
    }
    return m + e.err + (int)(e.top - e.st);
}
NI u64 widths(u32 a, u32 b, int n) {                            // other widths and places through the address of a local
    u64 x = ((u64)a << 32) | b; u32* lo = (u32*)&x; u8* c = (u8*)&x; u64 s = 0;
    for (int i = 0; i < n; i++) { s += x; *lo += (u32)i * 77u; c[6] ^= (u8)s; s ^= *(unsigned short*)(c + 2); if (s & 1) mix(s); }
    return s + x;
}
NI long index_(const int* v, int n) {                           // an index from the address: it has to stay
    long a[8] = {1, 2, 3, 4, 5, 6, 7, 8}; long* p = a; long s = 0;
    for (int i = 0; i < n; i++) { p[v[i] & 7] += i; s += p[(i + 1) & 7]; if (v[i] < 0) touch(&p[v[i] & 7]); }
    return s + a[0] + a[7];
}
NI long two(int k, int n) {                                     // one of two objects
    long a = 5, b = 9; long* p = k ? &a : &b;
    for (int i = 0; i < n; i++) { *p += i; if (i & 1) a ^= b; if (i == 5) touch(p); if (i == 7) p = &a; }
    return a * 1000 + b;
}
static int sw(int c, int* st) { switch (c) { case 0: return *st + 1; case 1: { int t = *st * 3; *st = t; return t; } case 2: return (int)slow(*st, c); case 3: *st ^= 9; break; case 4: return -1; default: *st += c; } return *st; }
NI int machine(const int* v, int n) { int st = 3, r = 0; for (int i = 0; i < n; i++) { int q = sw(v[i] & 7, &st); if (q < 0) { r += (int)slow(r, st); continue; } r = r * 7 + q; } return r + st; }

int main(void) {
    int v[64]; u32 g = 12345;
    for (int r = 0; r < 200; r++) {
        for (int i = 0; i < 64; i++) { g = g * 1103515245u + 12345u; v[i] = (int)(g >> 16) % 100 - (r % 5 ? 0 : 20); }
        char z[40]; for (int i = 0; i < 39; i++) { g = g * 1103515245u + 12345u; z[i] = "(()!abc)x!"[(g >> 16) % 10]; } z[39] = 0;
        mix(rare(r, v[0], v[1], r & 3)); mix(loopexit(v, 64, r, v[2])); mix(parse(z)); mix(widths(g, r, 9)); mix(index_(v, 50)); mix(two(r & 1, r & 15)); mix(machine(v, 60));
    }
    printf("%016llx\n", H); return 0;
}
