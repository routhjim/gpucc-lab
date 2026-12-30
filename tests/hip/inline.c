/* Inlining edge cases. Every line of output is "name value"; the gate compares it with gcc's.
 * Helpers are static so that gpucc inlines them; the same file is also run with inlining of loop
 * bodies and large bodies forced on, and with inlining off. */
#include <stdio.h>
#include <string.h>

typedef unsigned long long u64;
typedef unsigned int u32;
static u64 H = 1469598103934665603ull;
static void mix(u64 v) { H = (H ^ v) * 1099511628211ull; }
#define OUT(name) do { printf("%s %llu\n", name, H); H = 1469598103934665603ull; } while (0)

/* --- returns in nested control flow --- */
static int classify(int x) {
    if (x < 0) { if (x < -100) return -2; return -1; }
    else if (x == 0) return 0;
    for (int i = 1; i < 6; i++) { if (x == i * i) return 10 + i; if (x < i) break; }
    while (x > 1000) { x /= 3; if (x == 400) return 77; }
    do { if (x & 1) return 1; x >>= 1; } while (x > 64);
    return 2;
}
static void t_returns(void) { for (int i = -150; i < 3000; i += 7) mix((u64)classify(i)); mix((u64)classify(3600)); OUT("returns"); }

/* --- value types of returns and parameters --- */
static signed char ret_sc(int x) { return (signed char)(x * 3); }
static unsigned char ret_uc(int x) { return x * 5; }
static short ret_s(long x) { return x * 1001; }
static _Bool ret_b(int x) { return x & 6; }
static float ret_f(int x) { return x * 0.5f; }
static double ret_d(float a, double b, int c) { return a * b + c; }
static u64 ret_u64(unsigned char a, short b, u32 c) { return (u64)a * 1000003u + (u64)(long)b + ((u64)c << 33); }
static long narrow(signed char c, unsigned short s, _Bool b) { return c * 100000L + s * 10L + b; }
static void t_types(void) {
    for (int i = -300; i < 300; i += 13) {
        mix((u64)(long)ret_sc(i)); mix(ret_uc(i)); mix((u64)(long)ret_s(i * 40L)); mix(ret_b(i));
        mix((u64)(long)(ret_f(i) * 4)); mix((u64)(long)(ret_d(i * 0.25f, 3.5, i) * 8));
        mix(ret_u64(i, i * 77, i * 2654435761u)); mix((u64)narrow(i * 3, i * 1000, i));
    }
    OUT("types");
}

/* --- struct returns and struct parameters --- */
typedef struct { int a; } S4;
typedef struct { long a, b; } S16;
typedef struct { double x, y; } D16;
typedef struct { long a; double d; } M16;
typedef struct { long v[5]; } S40;
typedef struct { char c[3]; } S3;
static S4 mk4(int a) { S4 s; s.a = a * 2; return s; }
static S16 mk16(long a, long b) { S16 s = { a + b, a - b }; return s; }
static D16 mkd(double x) { D16 d; d.x = x * 2; d.y = x / 2; return d; }
static M16 mkm(long a) { M16 m; m.a = a; m.d = a * 1.5; if (a & 1) { m.a = -a; return m; } return m; }
static S40 mk40(long a) { S40 s; for (int i = 0; i < 5; i++) s.v[i] = a * (i + 1); if (a == 3) return s; s.v[0]++; return s; }
static S3 mk3(int a) { S3 s = { { (char)a, (char)(a + 1), (char)(a + 2) } }; return s; }
static long take40(S40 s, int k) { s.v[k] += 1000; long t = 0; for (int i = 0; i < 5; i++) t = t * 7 + s.v[i]; return t; }
static long take16(S16 s) { s.a *= 3; return s.a + s.b; }
static S16 swap16(S16 s) { S16 r; r.a = s.b; r.b = s.a; return r; }
static void t_structs(void) {
    for (int i = 0; i < 9; i++) {
        mix((u64)mk4(i).a); S16 s = mk16(i, 3 * i + 1); mix((u64)s.a); mix((u64)s.b);
        D16 d = mkd(i + 0.25); mix((u64)(d.x * 8)); mix((u64)(d.y * 8));
        M16 m = mkm(i); mix((u64)m.a); mix((u64)(long)(m.d * 2));
        S40 b = mk40(i); mix((u64)take40(b, i % 5)); mix((u64)b.v[i % 5]);
        S3 c = mk3(i * 9); mix((u64)c.c[0] + c.c[2]);
        mix((u64)take16(s)); mix((u64)s.a); s = swap16(swap16(swap16(s))); mix((u64)s.a * 31 + s.b);
        mix((u64)mk16(mk4(i).a, take16(mk16(i, i))).b);
    }
    OUT("structs");
}

/* --- arguments: evaluated once, in the caller's scope, before the body --- */
static int counter;
static int next(void) { return ++counter; }
static int twice(int v) { return v + v; }
static int pick(int c, int a, int b) { if (c) return a; return b; }
static int use3(int a, int b, int c) { return a * 100 + b * 10 + c; }
static void t_args(void) {
    int i = 0, j = 10;
    mix((u64)twice(next())); mix((u64)counter);
    mix((u64)twice(i++)); mix((u64)i); mix((u64)twice(++j)); mix((u64)j);
    mix((u64)pick(i > 0, twice(j), twice(i)));
    mix((u64)use3(twice(1), pick(0, 5, twice(3)), i));
    mix((u64)pick(next() & 1, 7, 9)); mix((u64)counter);
    for (int k = 0; k < 5; k++) mix((u64)(k && twice(next()) > 3 ? pick(k, next(), 4) : -twice(k)));
    mix((u64)counter);
    OUT("args");
}

/* --- parameters changed inside the callee; the caller's variables keep their values --- */
static int sum_down(int n) { int s = 0; while (n > 0) { s += n; n--; } return s; }
static int clear_if(int n) { if (n) n = 0; return n; }
static int via_ptr(int n) { int *p = &n; *p += 9; return n; }
static void set7(int *p) { *p = 7; }
static int nested_set(int n) { set7(&n); return n; }
static int pre_post(int n) { n++; ++n; n += 3; return n--; }
static long ptr_param(const char *s, long n) { long h = 0; while (n--) h = h * 31 + *s++; return h; }
static void t_params(void) {
    int n = 5; const char *str = "inline!";
    mix((u64)sum_down(n)); mix((u64)sum_down(6)); mix((u64)n);
    mix((u64)clear_if(3)); mix((u64)clear_if(0)); mix((u64)clear_if(n)); mix((u64)n);
    mix((u64)via_ptr(1)); mix((u64)via_ptr(n)); mix((u64)nested_set(2)); mix((u64)nested_set(n)); mix((u64)n);
    mix((u64)pre_post(10)); mix((u64)pre_post(n)); mix((u64)n);
    mix((u64)ptr_param(str, 7)); mix((u64)ptr_param(str + 1, 3)); mix((u64)*str);
    OUT("params");
}

/* --- constant arguments: branches on them fold, later changes must still be seen --- */
static int tmpl(int mode, int x) {
    if (mode == 0) return x + 1;
    if (mode == 1) { x *= 3; }
    else if (mode == 2) { for (int i = 0; i < 3; i++) x += mode; }
    if (mode > 2) mode = 1; else mode = 0;
    return x * 2 + mode;
}
static int loop_on_const(int n, int step) { int t = 0; for (; n > 0; n -= step) t += n; return t; }
static int const_then_mod(int k) { int r = k; k = k + 1; if (k == 4) r += 100; for (int i = 0; i < 2; i++) { if (k == 4) r += 10; k++; } return r + k; }
static int narrow_u8(unsigned char c) { if (c == 300) return 1; if (c == 44) return 2; return 0; }   /* 300 arrives as 44 */
static int narrow_s8(signed char c) { return c < 0 ? -1 : c; }
static int narrow_b(_Bool b) { if (b == 2) return 7; return b; }
static double half(double x) { return x / 2; }
static void t_consts(void) {
    unsigned char uc = 300; short sh = 70000; _Bool bb = 2; int folded = 0;
    if (uc == 300) folded |= 1; if (sh == 70000) folded |= 2; if (bb == 2) folded |= 4; uc = 511; if (uc == 511) folded |= 8;
    mix((u64)folded); mix((u64)uc); mix((u64)(long)sh);
    mix((u64)narrow_u8(300)); mix((u64)narrow_u8(44)); mix((u64)(long)narrow_s8(200)); mix((u64)narrow_b(2)); mix((u64)(half(3) * 4)); mix((u64)(half(7) * 4));
    for (int x = 0; x < 4; x++) { mix((u64)tmpl(0, x)); mix((u64)tmpl(1, x)); mix((u64)tmpl(2, x)); mix((u64)tmpl(3, x)); mix((u64)tmpl(x, 5)); }
    mix((u64)loop_on_const(10, 3)); mix((u64)loop_on_const(7, 1)); mix((u64)const_then_mod(3)); mix((u64)const_then_mod(4));
    OUT("consts");
}

/* --- names: the callee's names must not see the caller's locals --- */
static int g = 1000;
static int table[4] = { 1, 2, 3, 4 };
typedef int T;
enum { LIMIT = 50 };
static int read_g(void) { return g; }
static int add_g(int x) { return x + g + table[2]; }
static int swap_names(int y, int x) { return x * 10 + y; }       /* parameters named like the caller's arguments, crossed */
static int own_local(int a) { int g = a * 2; { int a = g + 1; g = a; } return g; }
static long use_T(long v) { T t = (T)v; return (long)sizeof(t) * 1000 + t; }
static int use_enum(int v) { return v < LIMIT ? LIMIT - v : v; }
static int calls_other(int v) { return twice(v) + read_g(); }
static void t_names(void) {
    int g = 5, x = 1, y = 2;           /* shadows the global g */
    long table = 77;                   /* shadows the global table */
    typedef long T;                    /* shadows the file-scope T */
    int (*twice)(int) = 0;             /* shadows the function twice */
    T big = (T)1 << 40;
    mix((u64)read_g()); mix((u64)add_g(g)); mix((u64)add_g((int)table)); mix((u64)swap_names(x, y)); mix((u64)swap_names(y, x));
    mix((u64)own_local(g)); mix((u64)g); mix((u64)use_T(big + 9)); mix((u64)sizeof(T)); mix((u64)use_enum(3)); mix((u64)use_enum(60));
    mix((u64)calls_other(x + (twice ? 1 : 0)));
    { int counter = -1; mix((u64)next() + (u64)counter); }
    OUT("names");
}

/* --- a callee that calls other inlined callees, several levels --- */
static int l0(int x) { return x + 1; }
static int l1(int x) { return l0(x) * 2 + l0(x + 1); }
static int l2(int x) { if (x & 1) return l1(x) + l1(x - 1); return l1(l0(x)); }
static int l3(int x) { int t = 0; for (int i = 0; i < 3; i++) t += l2(x + i); return t; }
static int l4(int x) { return l3(x) - l3(l2(x)) + l1(l1(l1(x))); }
static int l5(int x) { return l4(x) ^ l4(x + 1); }
static int l6(int x) { return l5(x) + l5(l0(x)) + l4(l3(x)); }
static int ping(int n);
static int pong(int n) { return n <= 0 ? 0 : 1 + ping(n - 1); }      /* mutual recursion */
static int ping(int n) { return n <= 0 ? 0 : 2 + pong(n - 1); }
static int fact(int n) { return n < 2 ? 1 : n * fact(n - 1); }       /* self recursion */
static void t_chains(void) {
    for (int i = 0; i < 6; i++) { mix((u64)l6(i)); mix((u64)l2(l2(i))); mix((u64)ping(i * 3)); mix((u64)pong(i + 9)); mix((u64)fact(i + 3)); }
    OUT("chains");
}

/* --- switch in the callee, inside the caller's own loops and switches --- */
static int sw(int v) {
    int r = 0;
    switch (v) {
    case 0: r = 5; break;
    case 1: r = 6;            /* falls through */
    case 2: r += 10; break;
    case 3: return 33;
    case 7: case 8: case 9: { int q = v * v; r = q; break; }
    default: if (v < 0) return -1; r = 99;
    }
    return r + 1;
}
static int sw_big(int v) {
    switch (v) {
    case 10: return 1; case 20: return 2; case 30: return 3; case 40: return 4; case 50: return 5;
    case 60: return 6; case 70: return 7; case 80: return 8; case 90: return 9; case -5: return 10;
    }
    return 0;
}
static int sw_loop(int v) {
    int r = 0;
    for (int i = 0; i < 4; i++) {
        switch ((v + i) & 3) { case 0: continue; case 1: r += 1; break; case 2: if (i == 3) return r + 500; r += 20; break; default: r += 300; }
        r++;
    }
    return r;
}
static void t_switch(void) {
    int acc = 0;
    for (int i = -2; i < 12; i++) {
        switch (i & 3) {
        case 0: acc += sw(i); break;
        case 1: acc += sw(i) * 3; if (i == 5) continue; acc++; break;
        case 2: if (sw(i) > 50) break; acc += 7;   /* falls through */
        default: acc ^= sw(i - 1);
        }
        mix((u64)acc); mix((u64)sw_loop(i)); mix((u64)sw_big(i * 10)); mix((u64)sw(sw(i) & 15));
    }
    mix((u64)sw(1)); mix((u64)sw(3)); mix((u64)sw(8)); mix((u64)sw_big(-5)); mix((u64)sw_big(55));
    OUT("switch");
}

/* --- early return inside the callee's loops, with the caller's break / continue around the call --- */
static int find(const int *a, int n, int key) { for (int i = 0; i < n; i++) { if (a[i] == key) return i; if (a[i] > key) break; } return -1; }
static int find2(const int *a, int n, int key) { for (int i = 0; i < n; i++) for (int j = i; j < n; j++) { if (a[i] + a[j] == key) return i * 16 + j; } return -1; }
static int garr[16] = { 0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150 };
static long neg_index(const int *mid, int lo, int hi) { long s = 0; for (int i = lo; i < hi; i++) s += mid[i] * (long)i; return s; }
static int at(const int *p, int i) { return p[i]; }
static void t_loops(void) {
    int a[8] = { 1, 3, 4, 7, 9, 12, 15, 20 };
    int lo = -3; const int *gp = garr + 9;
    mix((u64)neg_index(garr + 8, -5, 6)); mix((u64)neg_index(garr + 8, lo, 2)); mix((u64)at(garr + 4, -2)); mix((u64)at(&garr[6], lo));
    mix((u64)at(gp, lo)); mix((u64)at(gp - 2, 1)); mix((u64)at((const int *)((const char *)garr + 8), 1));
    for (int k = 0; k < 24; k++) {
        int r = find(a, 8, k);
        if (r < 0) { mix((u64)(long)find2(a, 8, k)); continue; }
        mix((u64)r);
        if (find2(a, 8, k + r) == 0x11) break;
    }
    int w = 0; while (find(a, 8, w) != 4) w++; mix((u64)w);
    OUT("loops");
}

/* --- static locals keep one shared state; a static const table may be copied --- */
static int ticket(void) { static int n; return ++n; }
static int lut(int i) { static const unsigned char t[8] = { 3, 1, 4, 1, 5, 9, 2, 6 }; return t[i & 7]; }
static const char *nm(int i) { static const char *const names[3] = { "a", "bb", "ccc" }; return names[i % 3]; }
static int with_goto(int v) { int r = 0; if (v > 3) goto big; r = v * 2; goto out; big: r = v - 3; out: return r + 1; }
static const char *whoami(void) { return __func__; }
static long vla(int n) { long a[n]; for (int i = 0; i < n; i++) a[i] = i * n; long t = 0; for (int i = 0; i < n; i++) t += a[i]; return t; }
static void t_misc(void) {
    for (int i = 0; i < 5; i++) { mix((u64)ticket()); mix((u64)lut(i) + lut(i + 3)); mix((u64)strlen(nm(i))); mix((u64)with_goto(i)); mix((u64)vla(i + 1)); }
    mix((u64)ticket()); mix((u64)strlen(whoami())); mix((u64)whoami()[0]);
    OUT("misc");
}

/* --- a local whose address escaped must not be treated as a known constant --- */
static void bump(int *p) { *p += 1; }
static int through(int *p) { bump(p); return *p; }
static void store_u(unsigned *p, unsigned v) { *p = v; }
static void store_i(int *p, int v) { *p = v + 1; }
static void t_alias(void) {
    unsigned zero = 0; int izero = 0; long lz = 0;      /* known constants whose address is then passed under a cast */
    store_i((int *)&zero, 41); mix((u64)zero); store_u((unsigned *)&izero, 17u); mix((u64)izero);
    { long *lp = (long *)&lz; if (lp) *lp = 5; mix((u64)lz); mix((u64)(lp != 0)); }
    int x; int *p = &x; x = 5; bump(p); mix((u64)x);
    x = 9; mix((u64)through(p)); mix((u64)x);
    int y = 1; for (int i = 0; i < 3; i++) { bump(&y); } mix((u64)y);
    OUT("alias");
}

/* --- a prototype with other parameter names than the definition --- */
static int proto(int first, int second);
static int proto_user(int v) { return proto(v, v + 1); }
static int proto(int a, int b) { return a * 7 - b; }
static int unnamed(int, long);
static int unnamed_user(int v) { return unnamed(v, 3); }
static int unnamed(int p, long q) { return (int)(p * q); }
static void t_proto(void) { mix((u64)proto_user(5)); mix((u64)proto(1, 2)); mix((u64)unnamed_user(6)); OUT("proto"); }

int main(void) {
    t_returns(); t_types(); t_structs(); t_args(); t_params(); t_consts(); t_names(); t_chains();
    t_switch(); t_loops(); t_misc(); t_alias(); t_proto();
    return 0;
}
