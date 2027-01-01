// __alignof__ of variables: what the declaration asks for, not only the type's; and arrays of variable length with an alignment
#include <stdio.h>
#include <string.h>
int g __attribute__((aligned(64))); extern int h __attribute__((aligned(32))); int h; static char s[3] __attribute__((aligned(16))); char big[100]; typedef int i8 __attribute__((aligned(8))); i8 gi; _Alignas(128) struct { char c; } gs, gt;
enum { KG = __alignof__(g), KS = __alignof__(gt), KH = __alignof__ h, KT = __alignof__ "str", KI = __alignof__ 3.0 }; static int ka[__alignof__(s)]; _Static_assert(__alignof__(g) == 64, "g");
typedef struct { long l[4]; } __attribute__((aligned(32))) E;
static void drop(int *p) { printf("drop %d\n", *p); }
static __attribute__((noinline)) int vla(int n) { int bad = 0, sum = 0; for (int k = 0; k < 20; k++) { char pad[n + k]; memset(pad, 1, n + k); long v[n + k] __attribute__((aligned(64))), w = k; _Alignas(128) char u[k + 1]; E x[n]; bad += (unsigned long)x % 32 != 0; bad += (unsigned long)v % 64 != 0; bad += (unsigned long)u % 128 != 0; memset(v, 0, sizeof v); u[k] = k; v[n + k - 1] = w; x[n - 1].l[3] = 3; for (int i = 0; i < n + k; i++) sum += v[i] + pad[i]; sum += u[k] + x[n - 1].l[3] + (int)sizeof v + (int)sizeof u + (int)__alignof__(v) + (int)__alignof__(u) + (int)__alignof__(x); } return bad * 100000 + sum; }
int main(int c, char **argv) {
    static int t __attribute__((aligned(128))); int a __attribute__((aligned(8))) = 1, b = 2; _Alignas(16) char d[5]; i8 q; struct { char c; int m __attribute__((aligned(16))); } st; int cl __attribute__((aligned(8), cleanup(drop))) = 5, c2 __attribute__((aligned(32), cleanup(drop))) = 6, c3 __attribute__((cleanup(drop))) = 7; const int co __attribute__((aligned(16))) = 9; register int rg = 4;
    printf("%zu %zu %zu %zu %zu %zu %zu %zu %zu %zu %zu %zu %zu\n", __alignof__(g), __alignof__(h), __alignof__(s), __alignof__(big), __alignof__(gi), __alignof__(t), __alignof__(a), __alignof__ a, __alignof__(b), __alignof__(d), __alignof__(q), __alignof__(st.m), __alignof__(d[0]));
    printf("%zu %zu %zu %zu %zu %zu %zu %zu %zu\n", __alignof__(typeof(a)), __alignof__(cl), __alignof__(c2), __alignof__(c3), __alignof__(co), __alignof__((a)), __alignof__(a + 1), __alignof__(c), __alignof__(argv)); enum { K = __alignof__(a) }; printf("%d %d %d %d %zu %d\n", K, KG, KS, KH + KT * 100 + KI * 1000, sizeof ka, co + rg);
    { int a; typedef char g; printf("%zu %zu\n", __alignof__(a), __alignof__(g)); } printf("%d\n", vla(c + 6)); return 0;
}
