#include "t.h"
__thread int shared_tls = 40; static __thread int n = 3; __attribute__((visibility("hidden"))) __thread long hid = 6; static __thread struct pt tab[3] = {{1, {2, 3}, "x"}, {4, {5, 6}, "y"}};
int twice(int x) { return 2 * x; } int bump(void) { hid += n; return ++n; } int *get_shared(void) { return &shared_tls; }
long lib_sum(void) { long s = hid; for (int i = 0; i < 3; i++) s += tab[i].a * tab[i].v[1] + (tab[i].name ? tab[i].name[0] : 0); tab[2].a++; return s + n; }
