/* Struct results returned through the hidden pointer: sizes up to 64 bytes are copied with plain moves,
 * larger ones with rep movsb. Output must equal gcc's. */
#include <stdio.h>
typedef struct { unsigned long a, b, c; } S24;
typedef struct { char x[13]; } S13;
typedef struct { long v[9]; } S72;
typedef struct { int a; short b; char c; char d[21]; } S28;
__attribute__((noinline)) S24 mk24(unsigned long x) { S24 s; s.a = x; s.b = x * 3; s.c = ~x; return s; }
__attribute__((noinline)) S13 mk13(int k) { S13 s; for (int i = 0; i < 13; i++) s.x[i] = (char)(k + i); return s; }
__attribute__((noinline)) S72 mk72(long k) { S72 s; for (int i = 0; i < 9; i++) s.v[i] = k * i; return s; }
__attribute__((noinline)) S28 mk28(int k) { S28 s; s.a = k; s.b = (short)(k * 2); s.c = 'q'; for (int i = 0; i < 21; i++) s.d[i] = (char)(i ^ k); return s; }
static S24 pick(const S24* p, int i) { return p[i]; }
int main(void) {
    S24 a = mk24(77), arr[3] = {{1,2,3},{4,5,6},{7,8,9}}; S13 b = mk13(5); S72 c = mk72(-3); S28 d = mk28(1000);
    S24 e = pick(arr, 2);
    long h = 0; for (int i = 0; i < 13; i++) h = h * 7 + b.x[i]; for (int i = 0; i < 9; i++) h += c.v[i] * (i + 1); for (int i = 0; i < 21; i++) h = h * 3 + d.d[i];
    printf("%lu %lu %lu %ld %d %d %c %lu %lu\n", a.a, a.b, a.c, h, d.a, d.b, d.c, e.a, e.c);
    return 0;
}
