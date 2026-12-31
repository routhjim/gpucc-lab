/* A file-scope array compound literal used as a pointer initializer ("(const T[]){...}") gave a null pointer (Linux libata command tables). */
#include <stdio.h>
struct s { const char *n; const int *v; const short *w; };
static const unsigned int t1[] = { 5, 10, 0xffffffffu };
static const struct s tab[] = {
    { "a", (const int[]){ 1, 2, 3, 0 }, (short[2]){ 7, 8 } },
    { "b", (int[]){ 9, 0 }, ((const short[]){ 5 }) },
};
struct ent { const unsigned char *commands; const unsigned int *timeouts; };
#define CMDS(cmds...) (const unsigned char []){ cmds, 0 }
static const struct ent table[6] = {
    { .commands = CMDS(0xEC, 0xA1), .timeouts = t1, },
    { .commands = CMDS(0x2F, 0x47), .timeouts = t1, },
    { .commands = CMDS(0xEF), .timeouts = t1, },
};
const int *gp = (const int[]){ 4, 5, 6 };
static const unsigned char *q[3] = { (const unsigned char[]){ 1, 2, 0 }, (const unsigned char[]){ 4, 0 }, (const unsigned char[]){ 0 } };
static int lookup(unsigned char cmd)
{
    int i;
    for (i = 0; i < 3; i++) {
        const unsigned char *cur;
        for (cur = table[i].commands; *cur; cur++)
            if (*cur == cmd) return i;
    }
    return -1;
}
int main(void)
{
    printf("%s %d %d %d %d\n", tab[0].n, tab[0].v[2], tab[0].w[1], tab[1].v[0], tab[1].w[0]);
    printf("%d %d %d %d\n", gp[2], q[0][1], q[1][0], q[2][0]);
    printf("%d %d %d %d %u\n", lookup(0xEC), lookup(0x47), lookup(0xEF), lookup(1), table[1].timeouts[1]);
    return 0;
}
