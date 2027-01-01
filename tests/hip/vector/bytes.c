// Byte loops in vectors and loops that end at an element (docs/vectorize.md): every length 0 .. 70, a hit at every place, three alignments, with the memory behind the
// hit (or behind the last element) not mapped: nothing may be read there. Also signed and unsigned char, arguments that overlap, and look-alikes that must stay as they are.
// Prints one hash per kind; the same as with any other compiler.
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
typedef unsigned char u8;
static unsigned long h;
static void mix(long v) { h = (h ^ (unsigned long)v) * 1099511628211ul; h ^= h >> 31; }
static u8 *edge(void) { u8 *p = mmap(0, 4 * 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); mprotect(p, 4096, PROT_NONE); mprotect(p + 3 * 4096, 4096, PROT_NONE); return p + 3 * 4096; }
#define NI __attribute__((noinline))
// ---- run ahead ----
NI long mlen(const u8 *a, const u8 *b, long n) { long i = 0; while (i < n && a[i] == b[i]) i++; return i; }
NI int mlen_for(const signed char *a, const signed char *b, int n) { int i; for (i = 0; i < n; i++) if (a[i] != b[i]) break; return i; }
NI unsigned mlen_pre(const u8 *a, const u8 *b, unsigned len, unsigned lim) { while (++len != lim) if (a[len] != b[len]) break; return len; }
NI long back(const u8 *ip, const u8 *m, const u8 *an, const u8 *lo) { long l = 0; while (((ip > an) & (m > lo)) && (ip[-1] == m[-1])) { ip--; m--; l++; } return l; }
NI long slen(const char *p) { long n = 0; while (p[n]) n++; return n; }
NI const char *quote(const char *p) { while (*p && *p != '"' && *p != '\\') p++; return p; }
NI const u8 *blank(const u8 *p, const u8 *e) { while (p < e && (*p == ' ' || *p == '\t')) p++; return p; }
NI int digits(const char *p, int n) { int i = 0; while (i < n && p[i] >= '0' && p[i] <= '9') i++; return i; }
NI int streq(const char *a, const char *b) { while (*a && *a == *b) a++, b++; return *(const u8 *)a - *(const u8 *)b; }
NI int same(const int *a, const int *b, int n) { for (int i = 0; i < n; i++) if (a[i] != b[i]) return i; return -1; }
NI long wide(const unsigned short *a, unsigned short t) { long i = 0; while (a[i] != t && a[i] != 7) i++; return i; }
// ---- look-alikes: the second element may not be readable, something else happens, the step is another one ----
NI long either(const u8 *a, const u8 *b, long n) { long i = 0; while (i < n && (a[i] == 1 || b[i] == 1)) i++; return i; }
NI long two(const u8 *a, const u8 *b, long n) { long i = 0; while (i < n && a[i] == b[i]) i += 2; return i; }
NI long stores(u8 *a, const u8 *b, long n) { long i = 0; while (i < n && a[i] != b[i]) { a[i] = 3; i++; } return i; }
NI long crossed(const u8 *a, const u8 *b, long n) { long i = 0, j = n; while (i < n && a[i] == b[j - 1]) { i++; j--; } return i; }
NI long vol(const volatile u8 *a, long n) { long i = 0; while (i < n && a[i] != 1 && a[i] != 2) i++; return i; }
// ---- counts, flags, changes ----
NI int count(const char *p, int n, char c) { int k = 0; for (int i = 0; i < n; i++) if (p[i] == c) k++; return k; }
NI long lines(const u8 *p, long n) { long k = 0; while (n--) if (*p++ == '\n') k++; return k; }
NI int any(const int *p, long n, int t) { int r = 0; for (long i = 0; i < n; i++) r |= p[i] == t; return r; }
NI int flag(const u8 *p, int n) { int ok = 1; for (int i = 0; i < n; i++) if (p[i] < 32 || p[i] > 126) ok = 0; return ok; }
NI void lower(char *d, const char *s, long n) { for (long i = 0; i < n; i++) { char c = s[i]; d[i] = c >= 'A' && c <= 'Z' ? c + 32 : c; } }
NI void upper(u8 *s, int n) { for (int i = 0; i < n; i++) if ((unsigned)(s[i] - 'a') < 26) s[i] -= 32; else s[i] = s[i]; }
NI unsigned sum(const u8 *p, int n) { unsigned k = 0; for (int i = 0; i < n; i++) k += p[i]; return k; }
NI int sums(const signed char *p, int n) { int k = 0; for (int i = 0; i < n; i++) k += p[i]; return k; }
NI u8 differ(const u8 *a, const u8 *b, int n) { u8 k = 0; for (int i = 0; i < n; i++) k |= a[i] ^ b[i]; return k; }
NI int sparse(u8 *d, const u8 *s, int n) { for (int i = 0; i < n; i++) if (s[i] == 3) d[i] = 4; return 0; }        // (a store under a condition: not in vectors)
#define SHOW(name) do { printf("%s %lx\n", name, h); h = 1; } while (0)
int main(void) {
    u8 *A = edge(), *B = edge(), *D = edge(); h = 1;
    memset(A - 8192, 'a', 8192); memset(B - 8192, 'a', 8192);
#define EACH for (int al = 0; al < 3; al++) for (int n = 0; n <= 70; n++) for (int at = 0; at <= n; at++)
    // the first difference at `at`; the limit says more than there is, and the memory ends behind the difference (al 0) or soon after (1, 2)
    EACH { u8 *a = A - at - 1 - al * 5, *b = B - at - 1 - al * (al == 2 ? 11 : 5); b[at] = 'b'; mix(mlen(a, b, 1000000)); mix(mlen_for((signed char *)a, (signed char *)b, 1 << 30)); mix(mlen_pre(a - 1, b - 1, 0, ~0u)); mix(mlen_pre(a - 1, b - 1, 0, at + 1)); mix(mlen(a, b, at)); mix(mlen(a, b, n)); b[at] = 'a'; }
    SHOW("mlen");
    for (int k = 0; k < 2; k++) for (int at = 3900; at < 4300; at++) { u8 *a = A - at - 1, *b = B - at - 1 - k * 77; b[at] = 200; mix(mlen(a, b, 1L << 40)); mix(mlen_for((signed char *)a, (signed char *)b, at)); b[at] = 'a'; }
    SHOW("across pages");
    EACH { u8 *a = A - 8192 + at + al * 5, *b = B - 8192 + at + al * 9; if (al * 5 + n) { if (al) b[-at - 1] = 'x'; mix(back(a, b, A - 8192 + (al ? 0 : 0), B - 8192)); if (al) b[-at - 1] = 'a'; } }
    for (int k = 4000; k < 4200; k++) mix(back(A - 8192 + k, B - 8192 + k + 3, A - 8192, B - 8192));
    SHOW("back");
    EACH { char *a = (char *)A - at - 1 - al * 3; a[at] = 0; mix(slen(a)); mix(quote(a) - a); a[at] = al ? '"' : '\\'; mix(quote(a) - a); a[at] = 'a';
           char *b = (char *)B - at - 1 - al * 7; a[at] = b[at] = 0; mix(streq(a, b)); if (at) { b[at - 1] = (char)200; mix(streq(a, b)); b[at - 1] = 'a'; } a[at] = b[at] = 'a'; }
    SHOW("strings");
    EACH { u8 *a = D - at - 1 - al; for (int i = 0; i < at; i++) { a[i] = i % 3 ? ' ' : '\t'; } a[at] = 'x'; mix(blank(a, a + 100000) - a); mix(blank(a, a + at) - a); for (int i = 0; i < at; i++) a[i] = '0' + i % 10; a[at] = al ? '/' : ':'; mix(digits((char *)a, 1 << 30)); mix(digits((char *)a, at)); a[at] = 200; mix(digits((char *)a, 1 << 30)); }
    SHOW("classes");
    EACH { int *a = (int *)A - at - 1 - al, *b = (int *)B - at - 1 - al * 2; b[at]++; mix(same(a, b, 1 << 28)); mix(same(a, b, at)); b[at]--; unsigned short *s = (unsigned short *)A - at - 1 - al; s[at] = al ? 7 : 999; mix(wide(s, 999)); s[at] = 0x6161; }
    SHOW("wider");
    memset(A - 8192, 1, 8192); memset(B - 8192, 1, 8192);
    EACH { u8 *a = A - n, *b = B - at; mix(al ? 0 : either(a, b, n)); mix(two(A - n, B - n, n)); mix(crossed(A - n, B - n, n)); mix(vol(A - n, n)); }
    memset(A - 200, 9, 200); for (int n = 0; n < 70; n++) { mix(stores(A - n, B - n, n)); mix(A[-1]); }
    SHOW("look-alikes");
    unsigned x = 1;
    for (int mode = 0; mode < 3; mode++) for (int al = 0; al < 3; al++) for (int n = 0; n <= 400; n += n < 70 ? 1 : 33) {
        u8 *a = A - n - al * 3, *b = B - n - al, *d = D - n - al * 2;
        for (int i = 0; i < n; i++) { x = x * 1103515245 + 12345; a[i] = mode == 0 ? x >> 16 : mode == 1 ? "aZ\n [@z{"[x >> 16 & 7] : 'n'; b[i] = a[i]; }
        mix(count((char *)a, n, 'Z')); mix(count((char *)a, n, (char)200)); mix(lines(a, n)); mix(flag(a, n)); mix(sum(a, n)); mix(sums((signed char *)a, n)); mix(differ(a, b, n)); if (n) { b[n - 1] ^= 64; b[n / 2] ^= 3; } mix(differ(a, b, n)); mix(any((int *)(A - n / 4 * 4), n / 4, 0x6e6e6e6e));
        memset(D - 500, 5, 500); lower((char *)d, (char *)a, n); for (int i = 1; i <= 500; i++) mix(D[-i]);
        sparse(d, a, n); upper(d, n); for (int i = 1; i <= 500; i++) mix(D[-i]);
        memcpy(D - 500, A - 500, 500); lower((char *)D - n, (char *)D - n - 9, n); for (int i = 1; i <= 500; i++) mix(D[-i]);             // overlapping
        memcpy(D - 500, A - 500, 500); lower((char *)D - n - 9, (char *)D - n, n); lower((char *)D - n, (char *)D - n, n); for (int i = 1; i <= 500; i++) mix(D[-i]);
    }
    SHOW("counts");
    return 0;
}
