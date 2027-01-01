// \u00e9 and \U0001f600 in strings and character constants are the characters, in UTF-8
#include <stdio.h>
#include <string.h>
#define STR "a\u00e9b" "\U0001f600"
#define TWO "x\u20ac" \
    "y\u00df"
static const char tab[] = "\u00e9\u00e8\u00ea", *const p[] = { "\u00b5m", "no \\u00e9 here", "\\\u00e9" };
static const char five[sizeof "\u20ac\n"] = "12\u00e9"; // a comment with \u00e9
int main(void)
{
    char local[] = "\u03c0=\x33\n"; puts(STR); puts(TWO); puts(tab); puts(local);
    for (int i = 0; i < 3; i++) puts(p[i]);
    puts("one\u00e9\
two\u00e8 \" \u00ea"); printf("%d %d %d %d\n", (int)sizeof tab, (int)sizeof STR, (int)sizeof five, (int)strlen("\u00e9" "9"));
    printf("%x %x %d\n", (unsigned)L'\u20ac', (unsigned)L"z\U0001f600"[1], (int)(sizeof L"\u00e9\u00e8" / sizeof(int)));
    /* \u00e9 */ printf("%d %s\n", __LINE__, "\u0024\u0040");
    return 0;
}
