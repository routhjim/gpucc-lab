// Local structs and arrays whose fields / constant-index elements are read and written in place
// (code generator, gen_assign: "core1") and may then live in registers (opt2 frame-slot stage).
// Every case prints values that gcc must print too. The cases are the ones where keeping an element
// in a register would be wrong unless the escape analysis is right.
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <setjmp.h>
#include <stdarg.h>

struct P { int x, y; long z; unsigned char b[4]; short s; float f; double d; int *p; };
union U { uint32_t w; unsigned char c[4]; struct { uint16_t lo, hi; } h; float f; };
__attribute__((noinline)) static void sink(void *p, int n) { unsigned char *q = p; for (int i = 0; i < n; i++) q[i] = (unsigned char)(q[i] * 3 + 1); }
__attribute__((noinline)) static long peek(const struct P *p) { return p->x + 2 * p->y + 3 * p->z + p->b[1] + p->s; }
__attribute__((noinline)) static int opaque(int v) { return v; }

/* 1. plain fields and elements, never escaping */
static long plain(int n) {
    struct P a; int v[8]; long acc = 0;
    a.x = n; a.y = n * 2; a.z = 100; a.s = (short)(n * 300); a.f = 1.5f; a.d = 0.25; a.b[0] = 200; a.b[3] = 7;
    v[0] = 1; v[1] = 2; v[2] = 3; v[3] = 4; v[4] = 5; v[5] = 6; v[6] = 7; v[7] = 8;
    for (int i = 0; i < n; i++) {
        a.x += v[1] * i; a.y ^= a.x >> 1; a.z -= a.y; a.s += 3; a.b[0] += 60; a.b[3] <<= 1;
        v[2] += v[3]; v[3] = v[2] - v[7]; v[7] *= 3; v[0] -= v[1]; v[1] |= i;
        a.f *= 1.25f; a.d += a.f; acc += a.b[0] + a.b[3] + a.s;
    }
    return acc + a.x + a.y + a.z + v[0] + v[2] + v[3] + v[7] + (long)(a.d * 16) + (long)a.f;
}
/* 2. the address escapes in one branch only */
static long esc_branch(int n, int take) {
    struct P a; a.x = 1; a.y = 2; a.z = 3; a.b[1] = 4; a.s = 5;
    long r = 0;
    for (int i = 0; i < n; i++) {
        a.x += i; a.y += a.x;
        if (take && i == 2) { sink(&a.y, 4); r += peek(&a); }
        a.z += a.y;
    }
    return r + a.x + a.y + a.z;
}
/* 3. a variable index somewhere, constants elsewhere */
static long var_index(int n, unsigned k) {
    int v[6]; uint32_t w[16]; long r = 0;
    for (int i = 0; i < 6; i++) v[i] = i * 7 + n;
    v[2] += 100; v[5] -= v[2];
    v[k % 6] = 1000; r += v[2] + v[5];
    v[3] = 9; r += v[(k + 3) % 6];
    for (unsigned i = 0; i < 16; i++) w[i] = i * 0x01010101u + k;
    w[4] ^= w[11]; w[k & 15] += 5; r += w[4] + w[(k + 1) & 15];
    w[0] = 77; { uint32_t *q = &w[k & 3]; *q += 1; } r += w[0] + w[1] + w[2] + w[3];
    return r;
}
/* 4. passed to a function, before and after */
static long passed(int n) {
    struct P a; memset(&a, 0, sizeof a);
    a.x = n; a.y = 5; a.b[1] = 9;
    long r = peek(&a);
    a.x += 10; a.z = r; a.s = 3;
    r += peek(&a);
    a.y = (int)r;
    sink(&a, (int)sizeof(int) * 2);
    return r + a.x + a.y;
}
/* 5. partial overlap through a union, and bytes of a word */
static long overlap(uint32_t x) {
    union U u; long r = 0;
    u.w = x; r += u.c[0] + (u.c[3] << 8) + u.h.hi;
    u.c[1] = 0xAB; r = r * 31 + u.w;
    u.h.lo = 0x1234; r = r * 31 + u.w + u.c[0];
    u.f = 1.0f; r = r * 31 + u.w;
    u.w += 0x01000000u; r = r * 31 + u.c[3];
    struct { uint32_t a; uint16_t b, c; uint64_t q; } t;
    t.q = 0x1122334455667788ull; t.a = x; t.b = 1; t.c = 2;
    unsigned char *raw = (unsigned char *)&t;
    r = r * 31 + raw[4] + raw[9];
    memcpy(&t.a, &t.q, 4); r = r * 31 + t.a + t.b;
    uint64_t wide; uint32_t parts[2]; parts[0] = x; parts[1] = ~x; memcpy(&wide, parts, 8);
    return r ^ (long)wide;
}
/* 5b. a double and the two words under it: no address is taken anywhere */
static double pun_d(double x, int n) {
    union { double d; unsigned long u; unsigned w[2]; } v; double acc = 0;
    for (int i = 0; i < n; i++) { v.d = x + i; acc += (double)(v.w[1] >> 20) + (double)(v.u & 0xFF); v.w[1] ^= 0x100000u; acc += v.d; v.w[0] += 3; acc += v.d * 1e-9; }
    return acc;
}
static long halves(long x) { union { long l; int h[2]; short q[4]; } v; v.l = x; v.h[1] += 5; v.q[0] ^= 0x7f; long r = v.l; v.h[0] = -1; return r ^ v.l; }
/* 6. memcpy / memset / struct assignment of the whole object */
static long whole(int n) {
    struct P a, b, c; int v[4], w[4];
    memset(&a, 0, sizeof a); a.x = n; a.z = 7; a.b[2] = 3;
    b = a; b.y = 11; b.x += a.x;
    memcpy(&c, &b, sizeof c); c.z += b.y + a.z;
    v[0] = n; v[1] = 2; v[2] = 3; v[3] = 4; memcpy(w, v, sizeof v); w[1] += v[3]; v[3] = 40;
    memset(v, 0, 2 * sizeof(int)); v[1] += 6;
    struct P z = {0}; z.s = 4; struct P i2 = { .x = n, .b = {1, 2}, .z = 9 }; i2.b[1] += i2.x;
    return a.x + b.x + b.y + c.x + c.y + c.z + c.b[2] + w[0] + w[1] + w[3] + v[0] + v[1] + v[3] + z.x + z.s + i2.b[1] + i2.b[3] + i2.z;
}
/* 7. struct returned by value and passed by value */
struct Q { int a, b; long c; };
struct Big { long v[5]; int t; };
__attribute__((noinline)) static struct Q mkq(int a) { struct Q q; q.a = a; q.b = a * 2; q.c = a * 3L; q.a += q.b; return q; }
__attribute__((noinline)) static struct Big mkbig(int a) { struct Big g; g.t = a; for (int i = 0; i < 5; i++) g.v[i] = a + i; g.v[2] += g.t; g.t++; return g; }
__attribute__((noinline)) static long byval(struct Q q, struct Big g) { q.a += 1; g.v[4] -= q.a; g.t += (int)g.v[4]; return q.a + q.b + q.c + g.v[2] + g.v[4] + g.t; }
static long retval(int n) {
    struct Q q = mkq(n); q.b += 5; struct Big g = mkbig(n + 1); g.v[0] = q.b; g.t -= 2;
    long r = byval(q, g);
    return r + q.a + q.b + g.v[0] + g.v[2] + g.t + mkq(3).c + mkbig(4).v[2];
}
/* 8. a volatile local struct and a volatile array */
static long vol(int n) {
    volatile struct { int a, b; } v; volatile int w[3];
    v.a = n; v.b = 2; w[0] = 1; w[1] = 2; w[2] = 3;
    for (int i = 0; i < 3; i++) { v.a += v.b; w[1] += v.a; }
    return v.a + v.b + w[0] + w[1] + w[2];
}
/* 9. setjmp: values written between setjmp and longjmp, read afterwards */
static jmp_buf jb;
__attribute__((noinline)) static void thrower(int n) { if (n) longjmp(jb, n); }
static long sj(int n) {
    volatile struct { int cnt; long sum; } st; int plain_arr[2];
    st.cnt = 0; st.sum = 0; plain_arr[0] = 5; plain_arr[1] = 6;
    int rc = setjmp(jb);
    if (rc < 3) { st.cnt++; st.sum += rc * 10 + plain_arr[0]; thrower(rc + 1); }
    return st.cnt * 100 + st.sum + rc + plain_arr[1];
}
/* 10. variable-length array next to fixed ones, alloca-like sizes */
static long vla(int n) {
    int fixed[4]; fixed[0] = n; fixed[1] = 2; fixed[2] = 3; fixed[3] = 4;
    long v[n + 1]; struct P a; a.x = 3; a.y = 4;
    for (int i = 0; i <= n; i++) v[i] = i * (long)fixed[1] + a.x;
    fixed[2] += (int)v[n]; a.y += fixed[2]; v[0] = a.y; v[n] += fixed[3];
    return v[0] + v[n] + v[n / 2] + fixed[0] + fixed[2] + a.x + a.y + (long)sizeof v;
}
/* 11. pointers into the aggregate kept across writes; address arithmetic between fields */
static long ptrs(int n) {
    struct P a; a.x = n; a.y = 2; a.z = 3; a.p = &a.y;
    int *px = &a.x; long r = 0;
    a.x = 10; r += *px; *px = 20; r += a.x; a.y = 30; r += *a.p; *a.p += 1; r += a.y;
    int *q = opaque(n) ? &a.x : &a.y; a.x = 1; a.y = 2; *q = 50; r += a.x * 3 + a.y;
    int arr[5]; arr[0] = 1; arr[1] = 2; arr[2] = 3; arr[3] = 4; arr[4] = 5;
    int *e = arr + opaque(2); arr[2] = 33; r += *e; e[1] = 44; r += arr[3]; r += e[-1] + arr[1];
    struct P *pa = &a; pa->z = 77; r += a.z; a.z = 78; r += pa->z;
    return r;
}
/* 12. increments, compound operators, nested members, bit-fields beside plain fields, conditionals */
struct N { struct { int a; struct { short lo, hi; } in; } o; unsigned bf1 : 5, bf2 : 11; int tail; };
static long ops2(int n) {
    struct N s; s.o.a = n; s.o.in.lo = 1; s.o.in.hi = 2; s.bf1 = 3; s.bf2 = 100; s.tail = 9;
    long r = 0; int v[3]; v[0] = 1; v[1] = 2; v[2] = 3;
    r += s.o.a++; r += ++s.o.in.hi; r += s.o.in.lo--; r += --s.tail; s.bf1++; s.bf2 += 2000;
    s.o.a *= 3; s.o.a /= 2; s.o.a %= 1000; s.o.a <<= 2; s.o.a >>= 1; s.o.a &= 0xffff; s.o.a |= 1; s.o.a ^= 0x55;
    v[1] += v[0]++; v[2] -= --v[1]; r += (v[0] > 1 ? v[1] : v[2]) + (s.o.a ? s.tail : 0);
    s.tail = s.o.a = v[2] = n + 4; r += s.tail + s.o.a + v[2];
    (s.o.in.lo) = 12; (v[1]) += 3; r += s.o.in.lo + v[1];
    long ll[2]; ll[0] = 1L << 40; ll[1] = -1; ll[0] += ll[1]; ll[1] >>= 3; r += ll[0] % 1000 + ll[1];
    return r + s.o.a + s.o.in.lo + s.o.in.hi + s.bf1 + s.bf2 + s.tail;
}
/* 13. variadic function with a local aggregate, and an aggregate in a loop scope that is re-entered */
static long va(int n, ...) {
    va_list ap; struct Q q; q.a = 0; q.b = 0; q.c = 0;
    va_start(ap, n);
    for (int i = 0; i < n; i++) { int t[2]; t[0] = va_arg(ap, int); t[1] = t[0] * 2; q.a += t[0]; q.b ^= t[1]; q.c += q.a; }
    va_end(ap);
    return q.a + q.b + q.c;
}
static long scopes(int n) {
    long r = 0;
    for (int i = 0; i < n; i++) {
        struct Q q; int v[2];
        if (i & 1) { q.a = i; v[0] = i; } else { q.a = -i; v[0] = 2 * i; }
        q.b = q.a * 2; v[1] = v[0] + q.b;
        if (i == 3) { int *p = &v[1]; *p += 1000; }
        r += q.a + q.b + v[0] + v[1];
    }
    return r;
}
/* 13b. parenthesized scalars whose value the compiler knew: the assignment must end that knowledge */
#define NI __attribute__((noinline))
NI static int k1(int y) { int x = 0; ((x)) = y; if (x) return 1; return 2; }
NI static int k2(int y) { int x = 1; ((x)) = y; if (x) return 1; return 2; }
NI static int k3(int y) { int x = 0; (x)++; if (x) return 1 + y; return 2; }
NI static int k4(int y) { int x = 0; ((x)) |= y; return x ? 10 : 20; }
NI static int k5(int y) { const int n = 4; int x = n; ((x)) -= y; int a[8] = {0}; a[x] = 7; return a[0] + a[4] * 2 + (x == 4); }
NI static int k6(int y) { int x = 0; ((x))++; ((x)) = ((x)) + y; while (x) { x--; y += 2; } return y; }
NI static int k7(int y) { struct { int f; } s; int x = 2; s.f = x; (s.f) = y; ((s).f) += x; (s.f)++; return s.f * 10 + x; }
/* 13c. an array at the end of a union member, indexed past its declared length into the union's storage */
NI static long trail(unsigned k, int n) {
    union { struct { int n; int v[1]; } s; int all[8]; } u; long r = 0;
    for (int i = 0; i < 8; i++) u.all[i] = i * 11;
    u.all[5] = n; r += u.s.v[k];          /* k == 4: all[5] */
    u.s.v[k] = n + 1; r = r * 7 + u.all[5];
    u.all[6] += 3; r = r * 7 + u.s.v[k + 1];
    struct { int head; struct { short a[2]; int b[2]; } in; int tail; } t; t.head = 1; t.in.a[0] = 2; t.in.a[1] = 3; t.in.b[0] = 4; t.in.b[1] = 5; t.tail = 6;
    t.in.b[k & 1] += n; t.tail += t.in.b[1] + t.in.a[k & 1]; t.in.a[n & 1] = 9;
    return r * 31 + t.in.b[0] + t.in.b[1] * 3 + t.tail * 5 + t.in.a[0] + t.in.a[1] * 7 + t.head;
}
/* 14. an element address handed out as the array (decay), the struct reached from a member address */
__attribute__((noinline)) static long sum3(const int *p) { return p[0] + p[1] + p[2]; }
static long decay(int n) {
    struct { int head; int arr[3]; int tail; } s; s.head = 1; s.arr[0] = n; s.arr[1] = 2; s.arr[2] = 3; s.tail = 4;
    long r = sum3(s.arr); s.arr[1] = 20; r += sum3(&s.arr[0]); s.arr[2] += 5; r += sum3(s.arr + 0);
    int *t = &s.tail; s.tail = 40; r += t[0] + t[-1];
    return r + s.head;
}
int main(void) {
    printf("plain %ld %ld\n", plain(5), plain(0));
    printf("esc_branch %ld %ld\n", esc_branch(6, 0), esc_branch(6, 1));
    printf("var_index %ld %ld %ld\n", var_index(1, 2u), var_index(3, 5u), var_index(-2, 9u));
    printf("passed %ld\n", passed(4));
    printf("overlap %ld %ld\n", overlap(0x80402010u), overlap(1u));
    printf("pun %.17g %ld\n", pun_d(3.25, 40), halves(0x123456789abcdefL));
    printf("whole %ld\n", whole(6));
    printf("retval %ld\n", retval(7));
    printf("vol %ld sj %ld\n", vol(3), sj(1));
    printf("vla %ld %ld\n", vla(3), vla(10));
    printf("ptrs %ld %ld\n", ptrs(0), ptrs(1));
    printf("ops2 %ld %ld\n", ops2(41), ops2(-7));
    printf("known %d %d %d %d %d %d %d %d %d %d\n", k1(0), k1(5), k2(0), k2(5), k3(3), k4(0), k4(2), k5(4), k6(3), k7(8));
    printf("va %ld scopes %ld decay %ld\n", va(4, 10, 20, 30, 40), scopes(9), decay(8));
    printf("trail %ld %ld\n", trail(4u, 100), trail(4u, -7));
    return 0;
}
