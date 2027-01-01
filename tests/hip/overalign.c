// Automatic objects with more alignment than the stack has. Every check runs at 20 different stack depths, so that a wrong one fails for certain.
#include <stdio.h>
#include <string.h>
#include <stdarg.h>
#include <stdlib.h>
#include <alloca.h>
#define A(n) __attribute__((aligned(n)))
#define CK(p, n) (bad += ((unsigned long)(p) % (n)) != 0)
typedef struct { int v[4]; char c; } A(64) S64; struct T32 { char c; double d A(32); }; union U { char b[40]; long l A(128); };
static int bad; static volatile int sink; static void clean(int *p) { CK(p, 32); sink += *p; } typedef int i64a A(64);
static __attribute__((noinline)) int plain(int k) { char pad = k; char a A(32) = 3; _Alignas(64) int c[4] = { 1, 2, k }; short s A(256); s = k; CK(&a, 32); CK(c, 64); CK(&s, 256); a += 2; c[3] = c[1] + k; c[k & 3]++; return a + c[0] + c[1] + c[2] + c[3] + s + pad; }
static __attribute__((noinline)) S64 type(S64 *in, int k) { S64 x = *in, y = { { k, 2 }, 'c' }, z; z = x; z.v[1] += y.v[0]; struct T32 t[2] = { { 'a', 1.5 }, { 'b', k } }; union U u = { .l = k }; CK(&x, 64); CK(&y, 64); CK(&z, 64); CK(t, 32); CK(&t[1].d, 32); CK(&u, 128); u.b[9] = 4; z.v[2] = (int)(t[0].d * 2 + t[1].d) + u.b[9] + (int)u.l; return z; }
static __attribute__((noinline)) int many(int a, int b, int c, int d, int e, int f, int g, int h, double x, ...) { va_list ap; int loc A(32) = g * 10 + h; va_start(ap, x); int s = loc + a + b + c + d + e + f + (int)x; for (int i = 0; i < a; i++) s += va_arg(ap, int); va_end(ap); CK(&loc, 32); return s; }
static __attribute__((noinline)) int vla(int n) { int q A(64) = n; char v[n]; char *p = alloca(n + 3); memset(v, 1, n); memset(p, 2, n + 3); { long w A(128) = 5; CK(&w, 128); q += w; } int s = 0; for (int i = 0; i < n; i++) s += v[i] + p[i]; CK(&q, 64); return s + q; }
static __attribute__((noinline)) int jump(int k) { int r = 0; if (k & 1) goto in; for (int i = 0; i < 3; i++) { int y A(32) = i; CK(&y, 32); r += y; if (0) { in:; } y = k; CK(&y, 32); r += y; if (k & 1) break; } switch (k & 3) { int z A(64); case 2: z = 7; CK(&z, 64); r += z; break; default: z = 9; CK(&z, 64); r += z; } return r; }
static __attribute__((noinline)) int clup(int k) { { int a A(32) __attribute__((cleanup(clean))) = k; if (k > 3) goto out; { int b A(64) __attribute__((cleanup(clean))) = k * 2; if (k == 2) return a + b; } } out: return sink; }
static __attribute__((noinline)) int lit(int k) { S64 *p = &(S64){ { k, k + 1 }, 'x' }; i64a *q = (i64a *)&(i64a){ k * 3 }; CK(p, 64); CK(q, 64); return p->v[0] + p->v[1] + *q; }
static __attribute__((noinline)) int rec(int n) { double d A(64) = n; volatile float f A(32) = 0.5f; f += n; CK(&d, 64); CK(&f, 32); return n ? rec(n - 1) + (int)(d * 2 + f * 2) : (int)d; }
static __attribute__((noinline)) int ptrs(int k) { int a A(32) = 1, b A(32) = 2, *p = k & 1 ? &a : &b; *p += k; int *q A(32) = p; (*q)++; char *t A(64) = "txt"; struct { unsigned x : 5, y : 11; } bf A(32) = { 3, 900 }; bf.x += k; CK(&q, 32); CK(&bf, 32); CK(&t, 64); return a * 1000 + b + bf.x + bf.y + t[1]; }
static inline int inl(int k) { int a A(64) = k; CK(&a, 64); a *= 2; return a; } static __attribute__((noinline)) int inln(int k) { return inl(k) + inl(k + 1); }
typedef struct { int v[8]; } A(32) B32; typedef struct { int v[6]; } P24; typedef P24 P24a A(64);
static __attribute__((noinline)) int pass(int a, S64 s, char b, B32 t, P24a p, P24 u, S64 w) { s.v[0]++; CK(&s, 64); CK(&t, 32); CK(&p, 64); CK(&w, 64); return a + s.v[0] + b + t.v[7] * 2 + p.v[5] * 3 + u.v[4] * 5 + w.v[3] * 7; }
static inline S64 ipass(S64 s, int k) { CK(&s, 64); s.v[1] = k; return s; }
static __attribute__((noinline)) int vpass(int n, ...) { va_list ap; va_start(ap, n); int r = 0; for (int i = 0; i < n; i++) { r = r * 3 + va_arg(ap, int); S64 s = va_arg(ap, S64); CK(&s, 64); r += s.v[2]; r += va_arg(ap, B32).v[6]; r += va_arg(ap, P24a).v[1]; } va_end(ap); return r; }
static __attribute__((noinline)) int args(int k) { S64 s = { { k, 2, 3, 4 }, 'q' }; B32 t = { { 1, 2, 3, 4, 5, 6, 7, 8 + k } }; P24a p = { { 9, 8, 7, 6, 5, 4 } }; __auto_type z = s; CK(&z, 64); z = ipass(z, k + 7); CK(ipass(s, 1).v, 64); return pass(k, s, 3, t, p, *(P24 *)&p, z) + z.v[1] + vpass(2, k, s, t, p, 5, z, t, p); }
static __attribute__((noinline)) int asmop(int k) { int a A(32) = k, b A(64) = 5, m[4] A(64) = { 1, 2, 3, 4 }; long o A(32); unsigned char f A(64) = 1;
    __asm__("addl %1, %0" : "+r"(a) : "r"(b) : "cc"); __asm__("addl $3, %0\n\tmovl %0, %1" : "+m"(m[2]), "=r"(b) : : "cc"); __asm__("leaq 7(%1), %0" : "=&r"(o) : "r"((long)k)); __asm__("cmpl %2, %1\n\tsete %0" : "=qm"(f) : "r"(b), "g"(a) : "cc"); __asm__("movaps %1, %%xmm0\n\tmovaps %%xmm0, %0" : "=m"(m) : "m"(m) : "xmm0"); __asm__("incl %0" : "=m"(a) : "m"(a) : "cc");
    CK(&a, 32); CK(&o, 32); CK(&f, 64); typeof(a) t = a; int n[sizeof(a) + _Alignof(typeof(m))]; return a + b + m[2] * 3 + (int)o + f + t + (int)sizeof n + (int)__alignof__(a) + (int)__alignof__(m); }
static __attribute__((noinline)) int hidden(int k) { int a A(64) = k, b A(64) = 2, c A(64) = 3, d A(64) = 4; int *p = &_Generic(k, int: a, default: b), *q = &__builtin_choose_expr(1, b, a), *r = & __extension__ (c), *s = &((d)); CK(p, 64); CK(q, 64); CK(r, 64); CK(s, 64); *p += 1; return a + *q + *r * *s; }
static __attribute__((noinline)) int sexp(int k) { int r = ({ int q A(64) = k; CK(&q, 64); q++; q * 2; }); for (long i A(32) = 0; i < 4; i++) { CK(&i, 32); if (i == k) continue; r += i; } struct { char c[3]; } v A(32) = { { 1, 2, k } }, w A(64) = v; w.c[0] += 2; const int cst A(32) = 12; int ar[cst > 3 ? 4 : 1] A(128); ar[3] = cst; CK(ar, 128); return r + w.c[0] * w.c[2] + ar[3] + (int)sizeof ar; }
static __attribute__((noinline)) int big(int k) { int s = 0, a A(64) = k; S64 st = { { 1, k } };
    if (k > 0) { int b0 A(32) = s + 0; CK(&b0, 32); st.v[0] += b0 ^ a; s += b0 & 3; a += 0; } else { s ^= a + 0; st.v[1]--; }
    if (k > 1) { int b1 A(32) = s + 1; CK(&b1, 32); st.v[1] += b1 ^ a; s += b1 & 8; a += 1; } else { s ^= a + 1; st.v[1]--; }
    if (k > 2) { int b2 A(32) = s + 2; CK(&b2, 32); st.v[2] += b2 ^ a; s += b2 & 13; a += 2; } else { s ^= a + 2; st.v[1]--; }
    if (k > 3) { int b3 A(32) = s + 3; CK(&b3, 32); st.v[3] += b3 ^ a; s += b3 & 18; a += 3; } else { s ^= a + 3; st.v[1]--; }
    if (k > 4) { int b4 A(32) = s + 4; CK(&b4, 32); st.v[0] += b4 ^ a; s += b4 & 23; a += 4; } else { s ^= a + 4; st.v[1]--; }
    if (k > 5) { int b5 A(32) = s + 5; CK(&b5, 32); st.v[1] += b5 ^ a; s += b5 & 28; a += 5; } else { s ^= a + 5; st.v[1]--; }
    if (k > 6) { int b6 A(32) = s + 6; CK(&b6, 32); st.v[2] += b6 ^ a; s += b6 & 33; a += 6; } else { s ^= a + 6; st.v[1]--; }
    if (k > 0) { int b7 A(32) = s + 7; CK(&b7, 32); st.v[3] += b7 ^ a; s += b7 & 38; a += 7; } else { s ^= a + 7; st.v[1]--; }
    if (k > 1) { int b8 A(32) = s + 8; CK(&b8, 32); st.v[0] += b8 ^ a; s += b8 & 43; a += 8; } else { s ^= a + 8; st.v[1]--; }
    if (k > 2) { int b9 A(32) = s + 9; CK(&b9, 32); st.v[1] += b9 ^ a; s += b9 & 48; a += 9; } else { s ^= a + 9; st.v[1]--; }
    if (k > 3) { int b10 A(32) = s + 10; CK(&b10, 32); st.v[2] += b10 ^ a; s += b10 & 53; a += 10; } else { s ^= a + 10; st.v[1]--; }
    if (k > 4) { int b11 A(32) = s + 11; CK(&b11, 32); st.v[3] += b11 ^ a; s += b11 & 58; a += 11; } else { s ^= a + 11; st.v[1]--; }
    if (k > 5) { int b12 A(32) = s + 12; CK(&b12, 32); st.v[0] += b12 ^ a; s += b12 & 63; a += 12; } else { s ^= a + 12; st.v[1]--; }
    if (k > 6) { int b13 A(32) = s + 13; CK(&b13, 32); st.v[1] += b13 ^ a; s += b13 & 68; a += 13; } else { s ^= a + 13; st.v[1]--; }
    if (k > 0) { int b14 A(32) = s + 14; CK(&b14, 32); st.v[2] += b14 ^ a; s += b14 & 73; a += 14; } else { s ^= a + 14; st.v[1]--; }
    if (k > 1) { int b15 A(32) = s + 15; CK(&b15, 32); st.v[3] += b15 ^ a; s += b15 & 78; a += 15; } else { s ^= a + 15; st.v[1]--; }
    if (k > 2) { int b16 A(32) = s + 16; CK(&b16, 32); st.v[0] += b16 ^ a; s += b16 & 83; a += 16; } else { s ^= a + 16; st.v[1]--; }
    if (k > 3) { int b17 A(32) = s + 17; CK(&b17, 32); st.v[1] += b17 ^ a; s += b17 & 88; a += 17; } else { s ^= a + 17; st.v[1]--; }
    if (k > 4) { int b18 A(32) = s + 18; CK(&b18, 32); st.v[2] += b18 ^ a; s += b18 & 93; a += 18; } else { s ^= a + 18; st.v[1]--; }
    if (k > 5) { int b19 A(32) = s + 19; CK(&b19, 32); st.v[3] += b19 ^ a; s += b19 & 98; a += 19; } else { s ^= a + 19; st.v[1]--; }
    if (k > 6) { int b20 A(32) = s + 20; CK(&b20, 32); st.v[0] += b20 ^ a; s += b20 & 103; a += 20; } else { s ^= a + 20; st.v[1]--; }
    if (k > 0) { int b21 A(32) = s + 21; CK(&b21, 32); st.v[1] += b21 ^ a; s += b21 & 108; a += 21; } else { s ^= a + 21; st.v[1]--; }
    if (k > 1) { int b22 A(32) = s + 22; CK(&b22, 32); st.v[2] += b22 ^ a; s += b22 & 113; a += 22; } else { s ^= a + 22; st.v[1]--; }
    if (k > 2) { int b23 A(32) = s + 23; CK(&b23, 32); st.v[3] += b23 ^ a; s += b23 & 118; a += 23; } else { s ^= a + 23; st.v[1]--; }
    if (k > 3) { int b24 A(32) = s + 24; CK(&b24, 32); st.v[0] += b24 ^ a; s += b24 & 123; a += 24; } else { s ^= a + 24; st.v[1]--; }
    if (k > 4) { int b25 A(32) = s + 25; CK(&b25, 32); st.v[1] += b25 ^ a; s += b25 & 128; a += 25; } else { s ^= a + 25; st.v[1]--; }
    if (k > 5) { int b26 A(32) = s + 26; CK(&b26, 32); st.v[2] += b26 ^ a; s += b26 & 133; a += 26; } else { s ^= a + 26; st.v[1]--; }
    if (k > 6) { int b27 A(32) = s + 27; CK(&b27, 32); st.v[3] += b27 ^ a; s += b27 & 138; a += 27; } else { s ^= a + 27; st.v[1]--; }
    if (k > 0) { int b28 A(32) = s + 28; CK(&b28, 32); st.v[0] += b28 ^ a; s += b28 & 143; a += 28; } else { s ^= a + 28; st.v[1]--; }
    if (k > 1) { int b29 A(32) = s + 29; CK(&b29, 32); st.v[1] += b29 ^ a; s += b29 & 148; a += 29; } else { s ^= a + 29; st.v[1]--; }
    if (k > 2) { int b30 A(32) = s + 30; CK(&b30, 32); st.v[2] += b30 ^ a; s += b30 & 153; a += 30; } else { s ^= a + 30; st.v[1]--; }
    if (k > 3) { int b31 A(32) = s + 31; CK(&b31, 32); st.v[3] += b31 ^ a; s += b31 & 158; a += 31; } else { s ^= a + 31; st.v[1]--; }
    if (k > 4) { int b32 A(32) = s + 32; CK(&b32, 32); st.v[0] += b32 ^ a; s += b32 & 163; a += 32; } else { s ^= a + 32; st.v[1]--; }
    if (k > 5) { int b33 A(32) = s + 33; CK(&b33, 32); st.v[1] += b33 ^ a; s += b33 & 168; a += 33; } else { s ^= a + 33; st.v[1]--; }
    if (k > 6) { int b34 A(32) = s + 34; CK(&b34, 32); st.v[2] += b34 ^ a; s += b34 & 173; a += 34; } else { s ^= a + 34; st.v[1]--; }
    if (k > 0) { int b35 A(32) = s + 35; CK(&b35, 32); st.v[3] += b35 ^ a; s += b35 & 178; a += 35; } else { s ^= a + 35; st.v[1]--; }
    if (k > 1) { int b36 A(32) = s + 36; CK(&b36, 32); st.v[0] += b36 ^ a; s += b36 & 183; a += 36; } else { s ^= a + 36; st.v[1]--; }
    if (k > 2) { int b37 A(32) = s + 37; CK(&b37, 32); st.v[1] += b37 ^ a; s += b37 & 188; a += 37; } else { s ^= a + 37; st.v[1]--; }
    if (k > 3) { int b38 A(32) = s + 38; CK(&b38, 32); st.v[2] += b38 ^ a; s += b38 & 193; a += 38; } else { s ^= a + 38; st.v[1]--; }
    if (k > 4) { int b39 A(32) = s + 39; CK(&b39, 32); st.v[3] += b39 ^ a; s += b39 & 198; a += 39; } else { s ^= a + 39; st.v[1]--; }
    if (k > 5) { int b40 A(32) = s + 40; CK(&b40, 32); st.v[0] += b40 ^ a; s += b40 & 203; a += 40; } else { s ^= a + 40; st.v[1]--; }
    if (k > 6) { int b41 A(32) = s + 41; CK(&b41, 32); st.v[1] += b41 ^ a; s += b41 & 208; a += 41; } else { s ^= a + 41; st.v[1]--; }
    if (k > 0) { int b42 A(32) = s + 42; CK(&b42, 32); st.v[2] += b42 ^ a; s += b42 & 213; a += 42; } else { s ^= a + 42; st.v[1]--; }
    if (k > 1) { int b43 A(32) = s + 43; CK(&b43, 32); st.v[3] += b43 ^ a; s += b43 & 218; a += 43; } else { s ^= a + 43; st.v[1]--; }
    if (k > 2) { int b44 A(32) = s + 44; CK(&b44, 32); st.v[0] += b44 ^ a; s += b44 & 223; a += 44; } else { s ^= a + 44; st.v[1]--; }
    if (k > 3) { int b45 A(32) = s + 45; CK(&b45, 32); st.v[1] += b45 ^ a; s += b45 & 228; a += 45; } else { s ^= a + 45; st.v[1]--; }
    if (k > 4) { int b46 A(32) = s + 46; CK(&b46, 32); st.v[2] += b46 ^ a; s += b46 & 233; a += 46; } else { s ^= a + 46; st.v[1]--; }
    if (k > 5) { int b47 A(32) = s + 47; CK(&b47, 32); st.v[3] += b47 ^ a; s += b47 & 238; a += 47; } else { s ^= a + 47; st.v[1]--; }
    if (k > 6) { int b48 A(32) = s + 48; CK(&b48, 32); st.v[0] += b48 ^ a; s += b48 & 243; a += 48; } else { s ^= a + 48; st.v[1]--; }
    if (k > 0) { int b49 A(32) = s + 49; CK(&b49, 32); st.v[1] += b49 ^ a; s += b49 & 248; a += 49; } else { s ^= a + 49; st.v[1]--; }
    if (k > 1) { int b50 A(32) = s + 50; CK(&b50, 32); st.v[2] += b50 ^ a; s += b50 & 253; a += 50; } else { s ^= a + 50; st.v[1]--; }
    if (k > 2) { int b51 A(32) = s + 51; CK(&b51, 32); st.v[3] += b51 ^ a; s += b51 & 258; a += 51; } else { s ^= a + 51; st.v[1]--; }
    if (k > 3) { int b52 A(32) = s + 52; CK(&b52, 32); st.v[0] += b52 ^ a; s += b52 & 263; a += 52; } else { s ^= a + 52; st.v[1]--; }
    if (k > 4) { int b53 A(32) = s + 53; CK(&b53, 32); st.v[1] += b53 ^ a; s += b53 & 268; a += 53; } else { s ^= a + 53; st.v[1]--; }
    if (k > 5) { int b54 A(32) = s + 54; CK(&b54, 32); st.v[2] += b54 ^ a; s += b54 & 273; a += 54; } else { s ^= a + 54; st.v[1]--; }
    if (k > 6) { int b55 A(32) = s + 55; CK(&b55, 32); st.v[3] += b55 ^ a; s += b55 & 278; a += 55; } else { s ^= a + 55; st.v[1]--; }
    if (k > 0) { int b56 A(32) = s + 56; CK(&b56, 32); st.v[0] += b56 ^ a; s += b56 & 283; a += 56; } else { s ^= a + 56; st.v[1]--; }
    if (k > 1) { int b57 A(32) = s + 57; CK(&b57, 32); st.v[1] += b57 ^ a; s += b57 & 288; a += 57; } else { s ^= a + 57; st.v[1]--; }
    if (k > 2) { int b58 A(32) = s + 58; CK(&b58, 32); st.v[2] += b58 ^ a; s += b58 & 293; a += 58; } else { s ^= a + 58; st.v[1]--; }
    if (k > 3) { int b59 A(32) = s + 59; CK(&b59, 32); st.v[3] += b59 ^ a; s += b59 & 298; a += 59; } else { s ^= a + 59; st.v[1]--; }
    if (k > 4) { int b60 A(32) = s + 60; CK(&b60, 32); st.v[0] += b60 ^ a; s += b60 & 303; a += 60; } else { s ^= a + 60; st.v[1]--; }
    if (k > 5) { int b61 A(32) = s + 61; CK(&b61, 32); st.v[1] += b61 ^ a; s += b61 & 308; a += 61; } else { s ^= a + 61; st.v[1]--; }
    if (k > 6) { int b62 A(32) = s + 62; CK(&b62, 32); st.v[2] += b62 ^ a; s += b62 & 313; a += 62; } else { s ^= a + 62; st.v[1]--; }
    if (k > 0) { int b63 A(32) = s + 63; CK(&b63, 32); st.v[3] += b63 ^ a; s += b63 & 318; a += 63; } else { s ^= a + 63; st.v[1]--; }
    if (k > 1) { int b64 A(32) = s + 64; CK(&b64, 32); st.v[0] += b64 ^ a; s += b64 & 323; a += 64; } else { s ^= a + 64; st.v[1]--; }
    if (k > 2) { int b65 A(32) = s + 65; CK(&b65, 32); st.v[1] += b65 ^ a; s += b65 & 328; a += 65; } else { s ^= a + 65; st.v[1]--; }
    if (k > 3) { int b66 A(32) = s + 66; CK(&b66, 32); st.v[2] += b66 ^ a; s += b66 & 333; a += 66; } else { s ^= a + 66; st.v[1]--; }
    if (k > 4) { int b67 A(32) = s + 67; CK(&b67, 32); st.v[3] += b67 ^ a; s += b67 & 338; a += 67; } else { s ^= a + 67; st.v[1]--; }
    if (k > 5) { int b68 A(32) = s + 68; CK(&b68, 32); st.v[0] += b68 ^ a; s += b68 & 343; a += 68; } else { s ^= a + 68; st.v[1]--; }
    if (k > 6) { int b69 A(32) = s + 69; CK(&b69, 32); st.v[1] += b69 ^ a; s += b69 & 348; a += 69; } else { s ^= a + 69; st.v[1]--; }
    if (k > 0) { int b70 A(32) = s + 70; CK(&b70, 32); st.v[2] += b70 ^ a; s += b70 & 353; a += 70; } else { s ^= a + 70; st.v[1]--; }
    if (k > 1) { int b71 A(32) = s + 71; CK(&b71, 32); st.v[3] += b71 ^ a; s += b71 & 358; a += 71; } else { s ^= a + 71; st.v[1]--; }
    if (k > 2) { int b72 A(32) = s + 72; CK(&b72, 32); st.v[0] += b72 ^ a; s += b72 & 363; a += 72; } else { s ^= a + 72; st.v[1]--; }
    if (k > 3) { int b73 A(32) = s + 73; CK(&b73, 32); st.v[1] += b73 ^ a; s += b73 & 368; a += 73; } else { s ^= a + 73; st.v[1]--; }
    if (k > 4) { int b74 A(32) = s + 74; CK(&b74, 32); st.v[2] += b74 ^ a; s += b74 & 373; a += 74; } else { s ^= a + 74; st.v[1]--; }
    if (k > 5) { int b75 A(32) = s + 75; CK(&b75, 32); st.v[3] += b75 ^ a; s += b75 & 378; a += 75; } else { s ^= a + 75; st.v[1]--; }
    if (k > 6) { int b76 A(32) = s + 76; CK(&b76, 32); st.v[0] += b76 ^ a; s += b76 & 383; a += 76; } else { s ^= a + 76; st.v[1]--; }
    if (k > 0) { int b77 A(32) = s + 77; CK(&b77, 32); st.v[1] += b77 ^ a; s += b77 & 388; a += 77; } else { s ^= a + 77; st.v[1]--; }
    if (k > 1) { int b78 A(32) = s + 78; CK(&b78, 32); st.v[2] += b78 ^ a; s += b78 & 393; a += 78; } else { s ^= a + 78; st.v[1]--; }
    if (k > 2) { int b79 A(32) = s + 79; CK(&b79, 32); st.v[3] += b79 ^ a; s += b79 & 398; a += 79; } else { s ^= a + 79; st.v[1]--; }
    if (k > 3) { int b80 A(32) = s + 80; CK(&b80, 32); st.v[0] += b80 ^ a; s += b80 & 403; a += 80; } else { s ^= a + 80; st.v[1]--; }
    if (k > 4) { int b81 A(32) = s + 81; CK(&b81, 32); st.v[1] += b81 ^ a; s += b81 & 408; a += 81; } else { s ^= a + 81; st.v[1]--; }
    if (k > 5) { int b82 A(32) = s + 82; CK(&b82, 32); st.v[2] += b82 ^ a; s += b82 & 413; a += 82; } else { s ^= a + 82; st.v[1]--; }
    if (k > 6) { int b83 A(32) = s + 83; CK(&b83, 32); st.v[3] += b83 ^ a; s += b83 & 418; a += 83; } else { s ^= a + 83; st.v[1]--; }
    if (k > 0) { int b84 A(32) = s + 84; CK(&b84, 32); st.v[0] += b84 ^ a; s += b84 & 423; a += 84; } else { s ^= a + 84; st.v[1]--; }
    if (k > 1) { int b85 A(32) = s + 85; CK(&b85, 32); st.v[1] += b85 ^ a; s += b85 & 428; a += 85; } else { s ^= a + 85; st.v[1]--; }
    if (k > 2) { int b86 A(32) = s + 86; CK(&b86, 32); st.v[2] += b86 ^ a; s += b86 & 433; a += 86; } else { s ^= a + 86; st.v[1]--; }
    if (k > 3) { int b87 A(32) = s + 87; CK(&b87, 32); st.v[3] += b87 ^ a; s += b87 & 438; a += 87; } else { s ^= a + 87; st.v[1]--; }
    if (k > 4) { int b88 A(32) = s + 88; CK(&b88, 32); st.v[0] += b88 ^ a; s += b88 & 443; a += 88; } else { s ^= a + 88; st.v[1]--; }
    if (k > 5) { int b89 A(32) = s + 89; CK(&b89, 32); st.v[1] += b89 ^ a; s += b89 & 448; a += 89; } else { s ^= a + 89; st.v[1]--; }
    if (k > 6) { int b90 A(32) = s + 90; CK(&b90, 32); st.v[2] += b90 ^ a; s += b90 & 453; a += 90; } else { s ^= a + 90; st.v[1]--; }
    if (k > 0) { int b91 A(32) = s + 91; CK(&b91, 32); st.v[3] += b91 ^ a; s += b91 & 458; a += 91; } else { s ^= a + 91; st.v[1]--; }
    if (k > 1) { int b92 A(32) = s + 92; CK(&b92, 32); st.v[0] += b92 ^ a; s += b92 & 463; a += 92; } else { s ^= a + 92; st.v[1]--; }
    if (k > 2) { int b93 A(32) = s + 93; CK(&b93, 32); st.v[1] += b93 ^ a; s += b93 & 468; a += 93; } else { s ^= a + 93; st.v[1]--; }
    if (k > 3) { int b94 A(32) = s + 94; CK(&b94, 32); st.v[2] += b94 ^ a; s += b94 & 473; a += 94; } else { s ^= a + 94; st.v[1]--; }
    if (k > 4) { int b95 A(32) = s + 95; CK(&b95, 32); st.v[3] += b95 ^ a; s += b95 & 478; a += 95; } else { s ^= a + 95; st.v[1]--; }
    if (k > 5) { int b96 A(32) = s + 96; CK(&b96, 32); st.v[0] += b96 ^ a; s += b96 & 483; a += 96; } else { s ^= a + 96; st.v[1]--; }
    if (k > 6) { int b97 A(32) = s + 97; CK(&b97, 32); st.v[1] += b97 ^ a; s += b97 & 488; a += 97; } else { s ^= a + 97; st.v[1]--; }
    if (k > 0) { int b98 A(32) = s + 98; CK(&b98, 32); st.v[2] += b98 ^ a; s += b98 & 493; a += 98; } else { s ^= a + 98; st.v[1]--; }
    if (k > 1) { int b99 A(32) = s + 99; CK(&b99, 32); st.v[3] += b99 ^ a; s += b99 & 498; a += 99; } else { s ^= a + 99; st.v[1]--; }
    if (k > 2) { int b100 A(32) = s + 100; CK(&b100, 32); st.v[0] += b100 ^ a; s += b100 & 503; a += 100; } else { s ^= a + 100; st.v[1]--; }
    if (k > 3) { int b101 A(32) = s + 101; CK(&b101, 32); st.v[1] += b101 ^ a; s += b101 & 508; a += 101; } else { s ^= a + 101; st.v[1]--; }
    if (k > 4) { int b102 A(32) = s + 102; CK(&b102, 32); st.v[2] += b102 ^ a; s += b102 & 513; a += 102; } else { s ^= a + 102; st.v[1]--; }
    if (k > 5) { int b103 A(32) = s + 103; CK(&b103, 32); st.v[3] += b103 ^ a; s += b103 & 518; a += 103; } else { s ^= a + 103; st.v[1]--; }
    if (k > 6) { int b104 A(32) = s + 104; CK(&b104, 32); st.v[0] += b104 ^ a; s += b104 & 523; a += 104; } else { s ^= a + 104; st.v[1]--; }
    if (k > 0) { int b105 A(32) = s + 105; CK(&b105, 32); st.v[1] += b105 ^ a; s += b105 & 528; a += 105; } else { s ^= a + 105; st.v[1]--; }
    if (k > 1) { int b106 A(32) = s + 106; CK(&b106, 32); st.v[2] += b106 ^ a; s += b106 & 533; a += 106; } else { s ^= a + 106; st.v[1]--; }
    if (k > 2) { int b107 A(32) = s + 107; CK(&b107, 32); st.v[3] += b107 ^ a; s += b107 & 538; a += 107; } else { s ^= a + 107; st.v[1]--; }
    if (k > 3) { int b108 A(32) = s + 108; CK(&b108, 32); st.v[0] += b108 ^ a; s += b108 & 543; a += 108; } else { s ^= a + 108; st.v[1]--; }
    if (k > 4) { int b109 A(32) = s + 109; CK(&b109, 32); st.v[1] += b109 ^ a; s += b109 & 548; a += 109; } else { s ^= a + 109; st.v[1]--; }
    if (k > 5) { int b110 A(32) = s + 110; CK(&b110, 32); st.v[2] += b110 ^ a; s += b110 & 553; a += 110; } else { s ^= a + 110; st.v[1]--; }
    if (k > 6) { int b111 A(32) = s + 111; CK(&b111, 32); st.v[3] += b111 ^ a; s += b111 & 558; a += 111; } else { s ^= a + 111; st.v[1]--; }
    if (k > 0) { int b112 A(32) = s + 112; CK(&b112, 32); st.v[0] += b112 ^ a; s += b112 & 563; a += 112; } else { s ^= a + 112; st.v[1]--; }
    if (k > 1) { int b113 A(32) = s + 113; CK(&b113, 32); st.v[1] += b113 ^ a; s += b113 & 568; a += 113; } else { s ^= a + 113; st.v[1]--; }
    if (k > 2) { int b114 A(32) = s + 114; CK(&b114, 32); st.v[2] += b114 ^ a; s += b114 & 573; a += 114; } else { s ^= a + 114; st.v[1]--; }
    if (k > 3) { int b115 A(32) = s + 115; CK(&b115, 32); st.v[3] += b115 ^ a; s += b115 & 578; a += 115; } else { s ^= a + 115; st.v[1]--; }
    if (k > 4) { int b116 A(32) = s + 116; CK(&b116, 32); st.v[0] += b116 ^ a; s += b116 & 583; a += 116; } else { s ^= a + 116; st.v[1]--; }
    if (k > 5) { int b117 A(32) = s + 117; CK(&b117, 32); st.v[1] += b117 ^ a; s += b117 & 588; a += 117; } else { s ^= a + 117; st.v[1]--; }
    if (k > 6) { int b118 A(32) = s + 118; CK(&b118, 32); st.v[2] += b118 ^ a; s += b118 & 593; a += 118; } else { s ^= a + 118; st.v[1]--; }
    if (k > 0) { int b119 A(32) = s + 119; CK(&b119, 32); st.v[3] += b119 ^ a; s += b119 & 598; a += 119; } else { s ^= a + 119; st.v[1]--; }
    CK(&a, 64); CK(&st, 64); return s + a + st.v[0] + st.v[1] * 3 + st.v[2] * 5 + st.v[3] * 7; }
static __attribute__((noinline)) void at(int depth, int k, int *out) {
    volatile char pad[16]; pad[0] = k; if (depth) { at(depth - 1, k, out); return; }
    S64 in = { { 1, 2, 3, 4 }, 'z' }, o = type(&in, k); int n = 0; out[n++] = plain(k); out[n++] = o.v[0] + o.v[1] * 10 + o.v[2] * 100 + o.v[3] * 1000 + o.c; out[n++] = many(k, 1, 2, 3, 4, 5, 6, 7, 2.5, 11, 12, 13, 14, 15, 16); out[n++] = vla(k + 5); out[n++] = jump(k); sink = 0; out[n++] = clup(k); out[n++] = lit(k); out[n++] = rec(k); out[n++] = ptrs(k); out[n++] = inln(k); out[n++] = args(k); out[n++] = asmop(k); out[n++] = sexp(k); out[n++] = big(k); out[n++] = hidden(k);
}
int main(void) { int first[15], r[15], diff = 0; for (int k = 0; k < 6; k++) for (int d = 0; d < 20; d++) { char *sh = alloca((d * 16) % 272 + 1); sh[0] = 1; at(d, k, r); if (!d) { memcpy(first, r, sizeof r); for (int i = 0; i < 15; i++) printf("%d ", r[i]); puts(""); } else diff += memcmp(first, r, sizeof r) != 0; } printf("bad %d diff %d\n", bad, diff); return 0; }
