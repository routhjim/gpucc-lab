// #x has the blanks of the program and no others; #pragma push_macro; __has_include; macro calls that grow large
#include <stdio.h>
#include <string.h>
#define STR(x) #x
#define XSTR(x) STR(x)
#define MAJOR 1
#define MINOR 2
#define PATCH 30
#define VERSION MAJOR.MINOR.PATCH
#define V2 MAJOR . MINOR
#define V3 (MAJOR.MINOR)
#define ID(x) x
#define EMPTY
#define TWO(a, b) a-b
#define PATHPART dir
#define FILENAME PATHPART/file.h
#define LIST [ID(MAJOR),ID( MINOR )]
#define VA(...) XSTR((__VA_ARGS__))
#ifdef __has_include
#if __has_include(<stdio.h>) && !__has_include(<not/there.h>) && __has_include("ppstring.c") && !__has_include("not_there.h")
#define FOUND 1
#endif
#endif
#if defined(__has_include) && \
    __has_include( <string.h> )
#define FOUND2 1
#endif
#ifndef FOUND
#define FOUND 0
#endif
#ifndef FOUND2
#define FOUND2 0
#endif
#ifdef __FILE__
#define HAVE_FILE 1
#else
#define HAVE_FILE 0
#endif
#define P 1
static int p1 = P;
#pragma push_macro("P")
#undef P
#define P 2
static int p2 = P;
#pragma push_macro("P")
#define P2(x) x
#undef P
#define P(x) (x + 1)
static int p3 = P(2);
#pragma pop_macro("P")
static int p4 = P;
# pragma pop_macro( "P" )
static int p5 = P;
#pragma push_macro("NEVER")
#define NEVER 1
#pragma pop_macro("NEVER")
#ifdef NEVER
static int p6 = 1;
#else
static int p6 = 0;
#endif
#define R4(x) x x x x
#define R64(x) R4(R4(R4(x)))
#define R4K(x) R64(R64(x))
int main(void)
{
    puts(XSTR(VERSION)); puts(XSTR(V2)); puts(XSTR(V3)); puts(XSTR(MAJOR.MINOR)); puts(XSTR([MAJOR])); puts(XSTR(MAJOR EMPTY MINOR)); puts(XSTR(MAJOR EMPTY)); puts(XSTR(TWO(MAJOR, MINOR)));
    puts(XSTR(<FILENAME>)); puts(VA(LIST)); puts(VA(MAJOR, MINOR,PATCH)); puts(XSTR(ID(ID(MAJOR)).ID(MINOR))); puts("v" XSTR(MAJOR) "." XSTR(MINOR)); puts(XSTR("a b" 'c' MAJOR)); puts(STR( a  +   b ));
    printf("%d %d %d | %d %d %d %d %d %d\n", FOUND, FOUND2, HAVE_FILE, p1, p2, p3, p4, p5, p6);
#define L 5
    printf("%d %d\n", (int)(L'a' + sizeof L"ab"), L);
#undef L
#define PL(L) (L'1' + (L))
    printf("%d\n", PL(7));
    int n = 0, last = 0;
    R4K(n += 3; n ^= last; last = n & 0xff;)
    printf("%d\n", n);
    return 0;
}
