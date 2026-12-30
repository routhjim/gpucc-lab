/* A tentative array definition without a size, completed by a later declaration. */
#include <stdio.h>
int Array[];
int Array[32];
int Foo;
static long S[];
static long S[4];
static long Bar = 9;
extern char E[];
char E[16];
char Baz = 'z';
int Late[8];
int Late[];
int Init[];
int Init[] = { 1, 2, 3 };
int main(void) {
    unsigned i;
    for (i = 0; i != 32; ++i) Array[i] = 5;
    for (i = 0; i != 4; ++i) S[i] = -1;
    for (i = 0; i != 16; ++i) E[i] = 'e';
    for (i = 0; i != 8; ++i) Late[i] = 7;
    printf("%d %d %ld %ld %c %d %d %d\n", Foo, (int)sizeof(Array), Bar, (long)sizeof(S), Baz, (int)sizeof(E), (int)sizeof(Late), (int)sizeof(Init) + Init[2]);
    return 0;
}
