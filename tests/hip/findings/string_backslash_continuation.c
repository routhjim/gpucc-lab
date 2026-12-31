// WRONG VALUE (silent, obscure): a backslash-newline directly after a backslash inside a string literal.
// Line splicing comes first in C, so "q1\\<newline>q2" is "q1\q2" (gcc: q1q2, with a warning about \q);
// gpucc reads an escaped backslash and keeps the newline.
// Expected output: q1q2
#include <stdio.h>
int main(void) { puts("q1\\
q2"); return 0; }
