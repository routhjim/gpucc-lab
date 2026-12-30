/* C99 5.1.2.2.3: reaching the } of main returns 0. */
#include <stdio.h>
int g;
int main(int argc, char **argv) {
    printf("hello\n");
    if (argc > 5) return 3;
    g = printf("x%d\n", argc * 7);
}
