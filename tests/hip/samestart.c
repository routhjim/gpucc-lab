/* A wider element stored from the very address the narrower ones are read from: not "the same element", the loop must stay scalar */
#include <stdio.h>
#include <string.h>
__attribute__((noinline)) void w(short *d, const unsigned char *a, int n) { for (int i = 0; i < n; i++) d[i] = a[i] + 1; }
__attribute__((noinline)) void wi(int *d, const unsigned char *a, int n) { for (int i = 0; i < n; i++) d[i] = a[i] + 1; }
int main(void) { static unsigned char b[1024] __attribute__((aligned(16))); unsigned long h = 1; for (int k = 0; k < 2; k++) { for (int i = 0; i < 1024; i++) b[i] = i * 7; if (k) wi((int *)b, b, 64); else w((short *)b, b, 64); for (int i = 0; i < 300; i++) h = h * 1000003 + b[i]; printf("%d %016lx\n", k, h); } return 0; }
