/* A constant-size memcpy is a load or a store, also when the size is `sizeof v` without parentheses. */
#include <stdio.h>
#include <string.h>
struct s { int a, b, c; };
__attribute__((noinline)) unsigned short r2(const unsigned char *p) { unsigned short v; __builtin_memcpy(&v, p, sizeof v); return v; }
__attribute__((noinline)) unsigned long r8(const unsigned char *p) { unsigned long v; memcpy(&v, p, (sizeof v)); return v; }
__attribute__((noinline)) struct s rs(const unsigned char *p) { struct s v; memcpy(&v, p, sizeof v); return v; }
__attribute__((noinline)) void wr(unsigned char *q, unsigned v, struct s *t) { memcpy(q, &v, sizeof v); memcpy(q + 4, t, sizeof *t); }
int vla(int n, char *o) { int a[n]; char b[7]; for (int i = 0; i < n; i++) a[i] = i; memcpy(o, a, sizeof a); { char a[3] = "xy"; memcpy(o, a, sizeof a); } return (int)(sizeof a + sizeof b * 1000); }
int par(int a[10], char c) { return sizeof a * 10 + sizeof c + sizeof +c * 100 + sizeof -1; }
int main(void) {
    unsigned char b[64], o[64] = {0}; for (int i = 0; i < 64; i++) b[i] = i * 7 + 1;
    struct s t = rs(b + 3); wr(o, 0x01020304, &t);
    printf("%x %lx %x %x %x %d\n", r2(b + 1), r8(b + 5), t.a, t.b, t.c, par(0, 1));
    printf("%d\n", vla(5, (char *)o + 20));
    for (int i = 0; i < 44; i++) printf("%d ", o[i]);
    printf("\n"); return 0;
}
