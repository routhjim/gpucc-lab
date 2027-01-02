// Cases of a `switch` in the order of the blocks (GPUCC_BLOCKORDER) and its jump table (jtab_density): loops, switches, returns and gotos inside cases,
// a switch inside a loop, in a case of another one, without break, without default, with the default in the middle, and far apart values.
#include <stdio.h>
#include <string.h>
static unsigned char cls[256]; volatile int sink;
__attribute__((noinline)) static int token(const unsigned char* z, int* t) {
    int i;
    switch (cls[*z]) {
        case 0: for (i = 1; cls[z[i]] <= 2; i++) {} break;
        case 1: for (i = 1; cls[z[i]] & 1; i++) {} if (z[i] == '3') *t = 5; return i;
        case 2: for (i = 0; z[i]; i++) if (z[i] == 'x') return 300 + i; *t = 1; return i;
        case 3: *t = 4; return 1;
        case 4: *t = 7; return 2;
        default: *t = 0; return 1;
    }
    while (cls[z[i]] & 2) i++;
    *t = 59; return i;
}
__attribute__((noinline)) static int scan(const char* z, int q) {            // values between ' and `: 63 entries for 9 cases
    char c, w = 0; int n = 0;
plain:
    while ((c = *z++) != 0) {
        if (c == ' ') continue;
        switch (c) {
            case '-': if (*z != '-') break; while ((c = *++z) != 0) if (c == '\n') goto plain; return q + 1000;
            case ';': q |= 256; continue;
            case '/': if (*z == '*') { ++z; w = '*'; goto term; } break;
            case '[': c = ']';
            case '`': case '\'': case '"': w = c; q = 512 | w; goto term;
            case '(': n++; break;
            case ')': n--; break;
            default: break;
        }
        q = (q & ~256) | 512;
    }
    return q + 7 * n;
term:
    while ((c = *z++) != 0) if (c == w) { if (w == '*') { if (*z != '/') continue; ++z; } q &= ~255; goto plain; }
    return q - n;
}
__attribute__((noinline)) static long run(const int* p, long a) {            // an interpreter with a switch in a case
    long s[8] = {0}; int k = 0;
    for (int st = 0; st < 300; st++) {
        switch (*p++) {
            case 1: s[k++ & 7] = *p++; break;
            case 2: a += s[--k & 7]; break;
            case 3: if (a > 1000) return a; break;
            case 4: for (int i = 0; i < 5; i++) a ^= i * a >> 3; break;
            case 5: switch (a & 7) { case 0: a += 3; case 1: a *= 3; break; case 2: a--; continue; case 4: a += 11; break; case 5: while (a % 9) a++; break; default: a += 2; case 7: a ^= 5; } break;
            case 6: p -= *p; if (++a % 13 == 0) p += 3; else if (a > 100000) return -a; break;
            default: a = -a; break;
            case 9: return a;
        }
        sink = (int)a;
    }
    return a + 1;
}
__attribute__((noinline)) static int far(int x) {
    switch (x) { case -40: return 1; case -3: x += 2; break; case 0: return 3; case 9: x *= 7; case 17: x++; break; case 31: return 6; case 32: x = -x; break; case 39: return 8; }
    return x + 100;
}
__attribute__((noinline)) static int wide(unsigned long long x, signed char c) {
    int r = 0;
    switch (x) { case 1ull << 40: r = 1; break; case (1ull << 40) + 5: r = 2; break; case (1ull << 40) + 9: r = 3; break; case (1ull << 40) + 14: r = 4; break; case (1ull << 40) + 30: r = 5; break; case 2: r = 6; }
    switch (c) { case -128: r += 10; break; case -100: r += 20; break; case -90: r += 30; break; case -80: r += 40; break; case -70: r += 50; break; case -66: r += 60; }
    return r;
}
int main(void) {
    static const char* const T[] = {"select * from t where a='x''y';", "-- note\n;", "a-b;", "/* c */ (a(b)) ;", "[q]`r`\"s", "--", "((", "", "/*"};
    static const int P[] = {1, 5, 2, 4, 5, 3, 1, 9, 2, 5, 5, 7, 2, 6, 9, 9, 9, 9, 9};
    for (int i = 0; i < 256; i++) cls[i] = (unsigned char)((i * 7 + (i >> 3)) % 6);
    for (int i = 0; i < 9; i++) for (int q = 0; q < 3; q++) printf("%d ", scan(T[i], q * 256));
    for (int i = 1; i < 250; i++) { unsigned char b[12]; int t = -1; for (int k = 0; k < 11; k++) b[k] = (unsigned char)(i * (k + 3) % 251 + 1); b[11] = 0; int r = token(b, &t); printf("%d,%d ", r, t); }
    for (long a = -20; a < 60; a++) printf("%ld ", run(P, a));
    for (int x = -45; x < 45; x++) printf("%d ", far(x));
    for (int x = -2; x < 34; x++) printf("%d ", wide((1ull << 40) + (unsigned long long)x, (signed char)(-130 + 2 * x)));
    for (int x = -129; x < -60; x++) printf("%d ", wide((unsigned long long)x + 131, (signed char)x));
    puts(""); return 0;
}
