// The type of c ? x : y is made of both arms: arithmetic conversions, null pointer constants, void pointers. Compared with gcc.
#include <stdio.h>
#include <stddef.h>
int main(void) { int a[4] = { 1, 2, 3, 4 }, *p = a; char c = 3; unsigned u = 1; long l = 7;
 printf("%g %g\n", 1 ? 2 : 2.5, 0 ? 2.5 : 3); printf("%d %d %d\n", (int)sizeof(1 ? 2 : 2.5), (int)sizeof(1 ? c : c), (int)sizeof(0 ? l : 1));
 printf("%d %d\n", (1 ? -1 : u) > 0, (0 ? u : -1) > 0); printf("%ld\n", 1 ? -1 : l); printf("%g\n", (1 ? 3 : 2.5) / 2); printf("%d\n", *((1 ? p : (void *)0) + 1));
 printf("%d\n", (int)((char *)((1 ? (void *)0 : p) + 1) - (char *)0)); printf("%d\n", (int)((char *)((0 ? p : NULL) + 2) - (char *)0)); int k = 1; printf("%d\n", (int)((char *)((k ? NULL : p) + 2) - (char *)0));
 printf("%d %d\n", _Generic(1 ? NULL : p, int *: 1, void *: 2, default: 3), _Generic(1 ? p : (void *)a, int *: 1, void *: 2, default: 3));printf("%d\n", (1 ? c : 2.0) / 2 > 1.4);
 struct S { int x, y; } st = { 5, 6 }, *q = &st; for (k = 0; k < 2; k++) printf("%d %d %d %d\n", (k ? NULL : q) ? (k ? NULL : q)->y : -1, (int)((char *)((k ? 0 : q) + 1) - (char *)(k ? 0 : q)), (int)((char *)((k ? q : ((void *)(0))) + 1) - (char *)(k ? q : 0)), (int)((char *)((k ? (void *)q : q) + 1) - (char *)q));
 printf("%d %d\n", (k ? p : p + 1)[1], *(k ? p : 0)); return 0; }
