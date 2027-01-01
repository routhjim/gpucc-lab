/* String and character literals with the prefixes u8, u, U and L */
#include <stdio.h>
#include <uchar.h>
#include <wchar.h>
static const char a[] = u8"abcd"; char b[] = "x" u8"yz"; const char *p = u8"ptr"; static char n[8] = u8"fix"; char16_t c16[] = u"ab"; char32_t c32[] = U"xyz"; wchar_t cw[] = L"wide"; const char16_t *p16 = u"hi"; const char32_t *tab[] = {U"one", U"two"};
static char16_t pair[] = u"a\U0001F600b", esc[] = u"\u00e9\x41"; static char32_t big[] = U"\U0001F600\u20ac"; struct { int i; char16_t s[4]; char q8[4]; } st = {1, u"abc", u8"xy"}; char16_t joined[] = u"ab" "cd"; char16_t raw[] = u"é€😀", bad = u'€';
#define u 1
#define U 2
#define L 3
#define u8 4
#define STR(x) #x
int main(void) {
    const char c[] = u8"loc"; const char *q = u8"q1"; const char16_t *l16 = u"yo"; char32_t l32[] = U"lo"; char16_t m16[6] = u"mn"; int x = u + U + L + u8;
    printf("%d %d %d %d %d\n", (int)sizeof a, (int)sizeof b, (int)sizeof c, (int)sizeof u8"ab", x); printf("%s %s %s %s %s %s %s %s\n", a, b, p, n, c, q, u8"lit", STR(u8"s" u"t"));
    printf("%d %d %d | %d %d %d %d %d %d | %x %x\n", (int)sizeof c16, (int)sizeof c32, (int)sizeof cw, c16[1], c32[2], cw[3], p16[1], tab[1][2], l16[0], l32[1], m16[1] + m16[5]);
    printf("%d %x %x %x | %d %x %x | %d %x %x | %d %x\n", (int)(sizeof pair / 2), pair[1], pair[2], pair[3], (int)(sizeof esc / 2), esc[0], esc[1], (int)(sizeof big / 4), big[0], big[1], (int)(sizeof joined / 2), joined[3]);
    printf("%d %x %x %x %x %x | %d %d %s\n", (int)(sizeof raw / 2), raw[0], raw[1], raw[2], raw[3], bad, st.s[2], st.i, st.q8);
    printf("%d %d %d %d %d %d\n", (int)sizeof u"ab", (int)sizeof U"ab", (int)sizeof L"ab", (int)sizeof u'a', (int)sizeof U'a', (int)sizeof L'a'); printf("%d %d %x %x %d %d\n", u'a', U'b', u'\u20ac', U'\U0001F600', U'a' - U'b' > 0, u'a' - u'b' > 0);
    printf("%d %d %d\n", _Generic(u'a', unsigned short: 1, int: 2, default: 3), _Generic(U'a', unsigned: 1, int: 2, default: 3), _Generic(u"a", unsigned short *: 1, default: 3)); return 0; }
