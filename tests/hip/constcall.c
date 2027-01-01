// __ctype_b_loc() and its relatives once per loop (src/gpu_cg_constcall.cuh): loops of every form, nested, entered from
// outside (the call must stay), with the locale changed inside, in inlined helpers, on cold paths, with errno.
#include <ctype.h>
#include <errno.h>
#include <locale.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define NI __attribute__((noinline))
extern const unsigned short **__ctype_b_loc(void);
extern const int **__ctype_tolower_loc(void);
extern const int **__ctype_toupper_loc(void);
#define IS(c, m) ((*__ctype_b_loc())[(int)(unsigned char)(c)] & (unsigned short)(m))
#define LOW(c) ((*__ctype_tolower_loc())[(int)(unsigned char)(c)])
#define UP(c) ((*__ctype_toupper_loc())[(int)(unsigned char)(c)])
#define SP 0x2000
#define DG 0x0800
#define AL 0x0400

NI int f_while(const char *s) { int n = 0; while (*s) { if (IS(*s, SP)) n++; s++; } return n; }
NI int f_cond(const char *s) { const char *b = s; while (IS(*s, SP)) s++; return (int)(s - b); }
NI int f_do(const char *s) { int n = 0; do { n += IS(*s, DG) ? 3 : 1; } while (*++s && !IS(*s, SP)); return n; }
NI int f_for(const char *s, int k) { int n = 0; for (int i = 0; i < k && s[i]; i++) { if (IS(s[i], AL)) n += i; else if (IS(s[i], DG)) n ^= i; } return n; }
// two and three different tables: the first moves, the others stay or move out of the inner loop
NI unsigned f_two(const char *s) { unsigned h = 5; for (; *s; s++) h = h * 31 + (IS(*s, AL) ? LOW(*s) : UP(*s)); return h; }
NI unsigned f_nest(const char *s) {
    unsigned h = 1;
    while (*s) {
        while (IS(*s, SP)) s++;
        for (const char *t = s; *t && !IS(*t, SP); t++) h = h * 33 + LOW(*t);
        do { if (!*s) break; s++; } while (!IS(*s, SP) && *s);
        h ^= UP(*s);
    }
    return h;
}
// control enters the loop past its top: by goto, by a case label, by a goto back into it
NI int g_into(const char *s, int k) { int n = 0; if (k & 1) goto mid; while (*s) { n += 2; mid: if (IS(*s, SP)) n++; if (!*s) break; s++; } return n; }
NI int g_duff(const char *s, int k) { int n = 0; switch (k & 3) { case 0: while (*s) { n += 7; case 1: n += !!IS(*s, DG); if (!*s) break; s++; case 2: n++; } break; default: n = -1; } return n; }
NI int g_back(const char *s, int k) { int n = 0, r = 0, i; for (i = 0; i < 3; i++) { in: n += !!IS(s[i], AL); if (r) break; } if (!r && k) { r = 1; i = 1; goto in; } return n; }
// labels in the outer loop only: the inner one may still
NI int g_outer(const char *s) { int n = 0; while (*s) { if (*s == '#') goto skip; for (; *s && !IS(*s, SP); s++) n += !!IS(*s, DG); skip: if (*s) s++; n += 100; } return n; }
// a switch inside the loop is no entry
NI int g_sw(const char *s) { int n = 0; for (; *s; s++) switch (*s) { case 'a': n++; break; case ' ': n += IS(*s, SP) ? 10 : 20; break; default: n += IS(*s, DG) ? 5 : 0; } return n; }
// computed goto
NI int g_cg(const char *s) { static void *tb[] = {&&a, &&b}; int n = 0; while (*s) { goto *tb[*s & 1]; a: n += !!IS(*s, AL); s++; continue; b: n += 3 * !!IS(*s, AL); s++; } return n; }
// helpers, inlined into the loop
static int is_word(int c) { return IS(c, AL | DG) || c == '_'; }
static const char *skip(const char *p) { while (IS(*p, SP)) p++; return p; }
NI int h_words(const char *s) { int n = 0; for (;;) { s = skip(s); if (!*s) return n; n++; if (!is_word(*s)) { s++; continue; } while (is_word(*s)) s++; } }
// the table changes under the loop: only the pointer to it may be kept
NI unsigned t_change(const char *s) {
    static unsigned short tab[384]; const unsigned short *old = *__ctype_b_loc(); unsigned r = 0; int i;
    for (i = 0; i < 384; i++) tab[i] = (unsigned short)(i * 7);
    for (i = 0; s[i]; i++) { r = r * 3 + (*__ctype_b_loc())[(unsigned char)s[i]]; *__ctype_b_loc() = (i & 1) ? old : tab + 128; }
    *__ctype_b_loc() = old; return r;
}
NI long touch(long x) { errno = (int)(x & 7); return x + 1; }
NI long e_loop(const char *s) { long n = 0; while (*s) { errno = 0; n += touch(*s); if (errno == 3) n += 1000; if (errno) n++; s++; } return n + errno; }
NI long e_strtol(const char *s) { long n = 0; char *e; for (;;) { errno = 0; long v = strtol(s, &e, 10); if (e == s) { if (!*s) break; s++; continue; } if (errno == ERANGE) n += 99; else n += v; s = e; } return n; }
// a call on a path that ends the program, and nothing else
NI int c_cold(const char *s) { int n = 0; while (*s) { if (*s == 1) { fprintf(stderr, "%d\n", errno + !!IS(*s, SP)); exit(1); } n += *s++; } return n; }
// calls around it and values that live across
NI double v_fp(const char *s) { double d = 0.5, e = 1; for (int i = 0; s[i]; i++) { d = d * 1.25 + (IS(s[i], AL) ? i : -i); e += d; } return d + e; }
NI int v_push(const char *s) { int n = 0; for (int i = 0; i < 9; i++) n = n * 2 + (i + (3 - (IS(s[i], AL) ? 1 : (2 * (IS(s[i], DG) ? 4 : 5))))); return n; }
NI int v_sexpr(const char *s) { int t = 1; t += 3 * ({ int n = 0; while (*s) { n += !!IS(*s, SP); s++; } n; }) + t; return t; }
// an own function of that name is an ordinary one
struct st { const unsigned short **(*__ctype_b_loc)(void); };
static int own_calls; static const unsigned short **own(void) { own_calls++; return __ctype_b_loc(); }
NI int o_member(const char *s) { struct st q = {own}; int n = 0; while (*s) { n += !!((*q.__ctype_b_loc())[(unsigned char)*s] & AL); s++; } return n + 1000 * own_calls; }
int main(void) {
    static const char *const T[] = {"", "   ", "hello World 42", " a1_b2  c3; x-9 # q", "12 34 99999999999999999999 7 -5", "#x y#  #", "Zz\t\n09 \x80\xff end", "abcdefghij klm"};
    setlocale(LC_ALL, "C");
    for (unsigned i = 0; i < sizeof T / sizeof *T; i++) {
        const char *s = T[i]; char b[64] = {0}; strcpy(b, s);
        printf("%u: %d %d %d %d %u %u", i, f_while(s), f_cond(s), f_do(*s ? s : " "), f_for(s, 9), f_two(s), f_nest(s));
        for (int k = 0; k < 4; k++) printf(" %d %d %d", g_into(s, k), g_duff(s, k), g_back(b, k));
        printf(" %d %d %d %d %u %ld %ld", g_outer(s), g_sw(s), g_cg(s), h_words(s), t_change(s), e_loop(s), e_strtol(s));
        printf(" %d %.6g %d %d %d\n", c_cold(s), v_fp(s), v_push(b), v_sexpr(s), o_member(s));
    }
    return 0;
}
