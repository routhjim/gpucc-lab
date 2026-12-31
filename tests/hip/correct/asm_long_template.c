// An inline asm template longer than 4 KB was cut in the middle of an instruction (xz range decoder).
#include <stdio.h>
#define A4 "add $1, %[v]\n\t" "add $1, %[v]\n\t" "add $1, %[v]\n\t" "add $1, %[v]\n\t"
#define A20 A4 A4 A4 A4 A4
#define A100 A20 A20 A20 A20 A20
int f(int x) { __asm__(A100 A100 A100 "add $1, %[v]" : [v] "+r"(x)); return x; }
int main(void) { printf("%d\n", f(0)); return 0; }
