// Wide string literals: size, element type, contents, in every kind of initialiser; wide character constants in #if.
#include <stdio.h>
#include <wchar.h>
#include <string.h>
const wchar_t ws[] = L"foo"; const wchar_t* wp = L"bar\x263a"; wchar_t wb[8] = L"ab"; struct { int a; wchar_t w[4]; const wchar_t* p; } st = { 1, L"xyz", L"pq" }; const wchar_t* tab[2] = { L"one", L"two" };
#if L'\400' != 256 || '\377' >= 0 || 'a' != 97 || L'x' != 120 || 'ab' != 24930
#error preprocessor
#endif
struct F { int n; wchar_t t[]; }; struct F fl = { 2, L"hi" }; const wchar_t arr[][4] = { L"abc", L"de" }; wchar_t br[] = { L"brace" }; const char* mix = "a" "b";
int main(void) { printf("%d %d %zu %d %zu %s\n", fl.t[1], arr[1][1], sizeof arr, arr[1][3], sizeof br, mix); wchar_t lb[] = { L"xy" }; printf("%zu %d\n", sizeof lb, lb[1]); struct { wchar_t w[3]; } ls = { L"q" }; printf("%d %d\n", ls.w[0], ls.w[1]); printf("%ls|%s\n", L"wide", "narrow"); wchar_t l[] = L"local"; const wchar_t* q = L"ptr"; wchar_t m[6] = L"mn"; static wchar_t s[] = L"st";
 printf("%zu %d %d %d\n", sizeof ws, ws[0], ws[1], ws[3]); printf("%d %d %d\n", wp[0], wp[3], wp[4]); printf("%d %d %d\n", wb[1], wb[2], wb[7]); printf("%d %d %d %d\n", st.w[0], st.w[2], st.w[3], st.p[1]); printf("%d %d\n", tab[1][2], tab[1][3]);
 printf("%zu %d %d\n", sizeof l, l[4], l[5]); printf("%d %d\n", q[2], q[3]); printf("%d %d %d\n", m[1], m[2], m[5]); printf("%zu %d\n", sizeof s, s[1]); printf("%zu %zu %zu\n", wcslen(L"hello"), sizeof L"abc", strlen((char*)L"abc")); printf("%d %d\n", L"abc"[1], *L"z"); printf("%d\n", wcscmp(L"a" L"b", L"ab")); printf("%d\n", L"é€"[1]); return 0; }
