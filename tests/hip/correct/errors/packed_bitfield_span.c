// ERROR: unsupported: a packed bit-field that spans more bytes than its type has
/* With __attribute__((packed)) a bit-field may start anywhere: `b` covers bits 5..34, five bytes,
   which gpucc cannot access through one 32-bit unit. */
#include <stdio.h>
struct __attribute__((packed)) s { unsigned a : 5; unsigned b : 30; unsigned c : 5; } v;
int main(void) { v.b = 0x2abcdef1; v.a = 3; v.c = 9; printf("%x %u %u\n", v.b, v.a, v.c); return 0; }
