/* sizeof of compound literals without parentheses around them, and of comma expressions */
#include <stdio.h>
struct s { char c[5]; int v; short h[3]; }; char w[5]; static int fs[sizeof (int[]){1, 2, 3}], ft[sizeof ((int[]){1, 2, 3, 4}) / sizeof(int)];
#define COUNT(...) (sizeof (int[]){__VA_ARGS__} / sizeof (int))
static int sum(int n, const int *v) { int r = 0; while (n--) r += *v++; return r; }
#define SUM(...) sum(COUNT(__VA_ARGS__), (int[]){__VA_ARGS__})
int main(void) {
    int n = sizeof (int[]){1, 2, 3} / sizeof (int), k = 5; struct s g = {{1}}; int a[3][4];
    printf("%d %d %d %d\n", n, k, (int)(sizeof fs / sizeof *fs), (int)(sizeof ft / sizeof *ft));
    printf("%d %d %d %d %d %d\n", (int)sizeof (int[5]){0}, 7, (int)(sizeof (int[5]){0}), (int)sizeof (struct s){{0}}, (int)sizeof (struct s){{0}}.c, (int)sizeof (struct s){{0}}.h[1]);
    printf("%d %d %d %d\n", (int)sizeof (int){3}, (int)sizeof (char[]){1, 2}, (int)sizeof (double[][2]){{1, 2}, {3, 4}, {5, 6}}, (int)sizeof (const char *[]){"a", "b"});
    printf("%d %d %d %d\n", SUM(1), SUM(1, 2, 3), SUM(4, 5, 6, 7, 8), (int)COUNT(9, 9));
    printf("%d %d %d %d %d\n", (int)sizeof(0, w), (int)sizeof(w), (int)sizeof(0, g).v, (int)sizeof(1, a[0]), (int)sizeof((0, w)));
    for (int i = 0; i < (int)(sizeof (short[]){1, 2, 3, 4} / sizeof (short)); i++) printf("%d ", i);
    printf("%d %d\n", (int)sizeof(struct s), (int)_Alignof(struct s)); return 0; }
