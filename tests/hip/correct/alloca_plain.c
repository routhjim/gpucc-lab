// alloca() by its plain name: <alloca.h> maps it to __builtin_alloca only under __GNUC__, so gpucc
// left a call to a function that glibc does not have ("undefined reference to alloca").
#include <alloca.h>
#include <stdio.h>
#include <string.h>
static int sum(int n) {
    int *v = alloca(n * sizeof(int)), s = 0;
    char *name = (char *)alloca(16);
    strcpy(name, "alloca");
    for (int i = 0; i < n; i++) v[i] = i * i;
    for (int i = 0; i < n; i++) s += v[i];
    return s + (int)strlen(name);
}
int main(void) {
    int t = 0;
    for (int k = 1; k < 200; k += 37) t += sum(k);
    printf("%d %d\n", sum(10), t);
    return 0;
}
