/* Visibility: compared with gcc's symbol table, symbol by symbol. */
#define H __attribute__((visibility("hidden")))
#define D __attribute__((visibility("default")))
#define P __attribute__((__visibility__("protected")))
#define I __attribute__((visibility("internal")))
typedef unsigned char uch; struct s { int a, b; };
int H h1 = 1; int h2 H = 2; H int h3 = 3, h4, *h5 = &h3; int d1, h6 H, d2 = 4; extern const uch H tab[]; const uch H tab[] = {1, 2, 3}; int p1 P = 5; int i1 I = 6;
struct s sv H = {1, 2}; struct s H *sp = &sv; int arr[3] H = {1, 2, 3}, d3[2] = {7, 8}; int (*fp1)(int) H; int (*D fp2)(int);
extern int ext1 H; extern int H ext2; extern int ext3; int H extf(int); int extg(int) H; int exth(int);
H int f1(int a) { return a + ext1; } int f2(int a) H; int f2(int a) { return a + ext2 + ext3; } int D f3(int a) { return extf(a) + extg(a) + exth(a); } static int f4(int x) { return x * h1; }
__attribute__((noinline, visibility("hidden"))) int f5(struct s *q, int (*cb)(int x, int y)) { return cb(q->a, f4(q->b)); } int f6(int a) __attribute__((visibility("hidden"), noinline)); int f6(int a) { return a; }
#pragma GCC visibility push(hidden)
int a1 = 1; extern int a2; int a3(int); int a4(int x) { return a3(x) + a2; } int D a5 = 2; static int a6 = 9; int a6f(void) { return a6++; }
#pragma GCC visibility push(default)
int b1 = 1; int b2(void) { return b1; } extern int b3; int b4(void) { return b3; }
#  pragma   GCC   visibility   pop
int c1; int c2(void) { return c1; }
#pragma GCC visibility pop
int e1 = 3; int e2(void) { return e1 + a1 + b1 + c1 + h4 + h6 + d2 + tab[1] + arr[2]; }
