// A variable with a cleanup function keeps it when a constant is assigned to it; _Static_assert as a member.
#include <stdio.h>
#include <stddef.h>
static void un(int *p) { printf("u%d ", *p); } static void fr(char **p) { printf("f%s ", *p ? *p : "0"); }
#define CU __attribute__((cleanup(un)))
#define CF __attribute__((cleanup(fr)))
static void f1(void) { int a CU = 1; a = 4; }
static int f2(int n) { int a CU = 1; a = 4; return n; }
static int f3(int n) { int a CU = n; if (n) a = 7; n++; return n; }
static int f4(char *s) { char *p CF = s; p = NULL; return 5; }
static int f5(int n) { int a CU = 255; a &= 0; return n; }
static int f6(int n) { int a CU = 3, b CU = 4; a = 0; { int c CU = 5; c = 6; if (n) return a + c; } b = 9; return b; }
static char *f7(char *s) { char *p CF = s; char *r = p; p = 0; return r; }
struct S { int a; _Static_assert(1, "b"); char c; _Static_assert(sizeof(int) == 4, "d"); }; union U { _Static_assert(1, "u"); int i; };
int main(void) { struct S s = { 1, 2 }; union U u = { 3 }; struct { int x; _Static_assert(1, "l"); } l = { 4 };
  f1(); int r = f2(2); printf("%d ", r); r = f3(1); printf("%d ", r); r = f3(0); printf("%d ", r); r = f4("x"); printf("%d ", r);
  r = f5(3); printf("%d ", r); r = f6(1); printf("%d ", r); r = f6(0); printf("%d ", r); puts(f7("yes"));
  printf("%d %d %d %d\n", (int)sizeof s, s.c, u.i, l.x); return 0; }
