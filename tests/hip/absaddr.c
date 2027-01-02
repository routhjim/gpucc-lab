// The address of a named object beside an index in the operand (FE_NONPIE, IR_ABSMEM; GPUCC_ABSADDR=0), and what must stay as it was: an address that is
// stored, compared or used behind the accesses, a weak name without a definition, objects of the C library, thread-local ones, functions, offsets of both signs.
#include <stdio.h>
#include <string.h>
#define N __attribute__((noinline))
typedef struct { char c; int i; double d; short s[3]; } S;
int ti[100]; static long tl[100]; unsigned char tc[300]; short ts[100]; float tf[100]; static double td[100]; S sa[30]; int *ps[100]; int two[10][10]; static _Thread_local int th[16];
extern char **environ; extern int nowhere[] __attribute__((weak)); extern int nofun(int) __attribute__((weak)); void *keep; const char *const names[] = {"zero", "one", "two", "three"};
N int loads(int i, long j, unsigned k, unsigned char b) { return ti[i] + tl[j] + tc[k] + ts[b] + ti[i - 3] + tc[j + 200] + ((signed char *)tc)[i]; }
N void stores(int i, long j, unsigned k, unsigned char b, int v) { ti[i] = v; tl[j] = v + 1; tc[k] = v + 2; ts[b] = v + 3; tf[i] = v; td[j] = v / 2; ti[i + 1] += 5; tl[j + 1] |= 9; tc[k + 1] ^= 3; ts[b + 1]--; ti[j + 4] = 77; tc[i + 9] = 200; }
N double fp(int i, long j) { return tf[i] + td[j] * 2 - td[i + 1] / 4 + (td[j] < tf[i]) + (float)(tf[j] * 3); }
N int cmps(int i) { int r = 0; if (ti[i] == 7) r |= 1; if (tc[i] < 9) r |= 2; if (ti[i + 1] > ti[i]) r |= 4; if (ts[i] & 4) r |= 8; if (!tl[i]) r |= 16; if (i > tc[i]) r |= 32; return r; }
N int kept(int i) { int *p = ti; keep = p; p[i] = 5; return p[i + 1] + (keep == ti); }                    // the address is a value too
N int *elem(int i) { return &ti[i]; }
N char *sum(long a, long b) { return (char *)tc + a + b; }
N long diff(int *p) { return p - ti; }
N int inside(long i) { int *p = &ti[i]; *p = 3; p[1] = 4; ps[i] = p; return ps[i][0] * 10 + p[1]; }
N double fields(int i, int k) { S *p = &sa[i]; p->i = k; p->d = k * 0.5; p->s[k & 1] = 9; sa[i + 1].c = 'x'; return sa[i].i + sa[i].d + sa[i].s[k & 1] + sa[i + 1].c; }
N int deep(int i, int j) { two[i][j] = i * j; return two[j][i] + two[i][j] + th[i & 15]++; }
N int early(int i, int k) { if (tc[i] == 3) return k; if (tc[i + 1] == 4) return k + 1; return tc[i + 2]; }
N int weak(int i) { return (nowhere ? nowhere[i] : -1) + (nofun ? nofun(i) : 40); }
N int loop(int n) { int c = 0; for (int i = 2; i < n; i++) if (!tc[i]) { c++; for (int k = i + i; k < n; k += i) tc[k] = 1; } return c; }
N void copy(int n) { for (int i = 0; i < n; i++) ti[i] = ti[i + 10] + ts[i]; }
N int sw(int x) { switch (x) { case 0: return ti[x]; case 1: return 5; case 2: return tc[x]; case 3: return 2; case 4: return 8; case 5: return 77; case 6: return ts[x + 1]; default: return 0; } }
N int shift(int i, unsigned long big) { return tc[(big >> 60) + i] + ti[(unsigned char)i] + ti[(i & 7) * 3]; }
N int flags(long i, long a) { a += (long)ti; return (a == 0) + (a < 0) + (int)((int *)a == ti + i); }
extern int abs(int); static int fa(int x) { return x + 1; } int fb(int x) { return x * 2; } int (*const ft[])(int) = {fa, fb, abs};
int main(void) {
    for (int i = 0; i < 90; i++) { stores(i, 89 - i, i * 2, i, i * 3); } printf("%d %d %d\n", loads(5, 7, 9, 11), loads(70, 60, 50, 40), loads(3, 0, 0, 0));
    printf("%.3f %.3f\n", fp(4, 9), fp(80, 3)); for (int i = 0; i < 20; i++) printf("%d ", cmps(i)); printf("\n%d ", kept(6)); printf("%d %d\n", ti[6], (int)(elem(9) - ti));
    printf("%d %ld %d\n", (int)(sum(5, 6) - (char *)tc), diff(elem(33)), inside(12)); printf("%.2f %.2f\n", fields(3, 7), fields(28, 8)); for (int i = 0; i < 3; i++) printf("%d ", deep(3, 4)); printf("%d\n", deep(4, 3));
    tc[20] = 3; tc[31] = 4; printf("%d %d %d\n", early(20, 9), early(30, 9), early(40, 9)); printf("%d %d %s\n", weak(1), environ != 0 && stdout != 0, names[loads(0, 0, 0, 0) & 3]);
    memset(tc, 0, sizeof tc); printf("%d\n", loop(300)); copy(50); printf("%d %d\n", ti[0], ti[49]); for (int i = 0; i < 8; i++) printf("%d ", sw(i)); printf("\n%d %d\n", shift(3, 5ul << 60), flags(4, 16));
    printf("%d %d %d %d\n", ft[0](4), ft[1](4), ft[2](-4), ft[2] == abs); return 0; }
