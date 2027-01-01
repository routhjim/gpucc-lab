#include <stdio.h>
#include "lib.h"
int shared = 5, table[4] = {1, 2, 3, 4}; const int answer = 42; HID int inner = 7; static int own = 9; struct pair pr = {3, "three"};
const char *const names[] = {"zero", "one", "two"}; HID const char *hnames[] = {"ha", "hb"}; int *const where = &shared; static const char *const snames[] = {"sa", "sb"};
int (*handler)(int) = twice; static int local_twice(int x) { return 2 * x + own; } int (*const fns[])(int) = {twice, hidden_add, local_twice};
int twice(int x) { return 2 * x; }
HID int hidden_add(int x) { inner += x; return inner; }
int uses(int x) { return twice(x) + hidden_add(1) + shared + table[x & 3] + own; }
int count(void) { static int n; return ++n; }
int *addr_shared(void) { return &shared; } int (*addr_twice(void))(int) { return twice; }
int call_back(int (*f)(int), int x) { return f(x) + handler(x) + fns[x % 3](x); }
const char *name(int i) { return i < 3 ? names[i] : i < 5 ? hnames[i - 3] : snames[i - 5]; }
int sw(int x) { switch (x) { case 0: return 5; case 1: return 50; case 2: return shared; case 3: return 7; case 4: return inner; case 5: return 11; case 6: return answer; default: return -1; } }
double half(double d) { return d * 0.5 + pr.n; }
void say(const char *s) { printf("%s %d %s\n", s, shared, pr.s); fflush(stdout); }
long sum(int n) { long s = 0; for (int i = 0; i < n; i++) s += table[i & 3] * shared; return s; }
