// L'x' and L"s" with a macro named L (and the other prefixes): the prefix is no name. Compared with gcc.
#include <stdio.h>
#include <stddef.h>
#define L 1000
#define ID(x) x
#define STR(x) #x
#define XSTR(x) STR(x)
#define CAT(a, b) a ## b
#define TWO(a, b) a + b
#define W L'w'
#if L'1' != 49 || L != 1000
#error wrong
#endif
int main(void) {
    wchar_t a[] = { L'1', L'2', ID(L'3'), W, TWO(L'a', L), L };
    const wchar_t *s = L"abc", *t = ID(L"d" L"e");
    for (int i = 0; i < 6; i++) printf("%d ", (int)a[i]);
    printf("%d %d %d %zu %s %s %d\n", (int)s[1], (int)t[1], (int)CAT(L, 'z'), sizeof L"four" / sizeof(wchar_t), STR(L'q'), XSTR(L), L+L'0');
    return 0;
}
