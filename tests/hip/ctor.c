// constructor and destructor functions: static ones nobody calls, priorities, the attribute on a declaration, order. Compared with gcc.
#include <stdio.h>
static int n, at[16];
static void __attribute__((constructor)) a(void) { at[n++] = 1; }
__attribute__((constructor(300))) static void b(void) { at[n++] = 2; }
static void __attribute__((__constructor__(200))) c(void) { at[n++] = 3; }
void d(void) __attribute__((constructor));
void d(void) { at[n++] = 4; }
static void e(void) __attribute__((constructor, used));
static void __attribute__((destructor)) x(void) { puts("x"); }
static void __attribute__((destructor(500))) y(void) { puts("y"); }
void z(void) __attribute__((__destructor__)); void z(void) { puts("z"); }
void nothere(void) __attribute__((constructor));
static __attribute__((constructor)) void both(void) { at[n++] = 5; }
static __attribute__((constructor, destructor)) void twice(void) { at[n++] = 6; if (n > 7) puts("twice"); }
int main(void) { for (int i = 0; i < n; i++) printf("%d ", at[i]); printf("%d\n", n); return 0; }
static void e(void) { at[n++] = 7; }
