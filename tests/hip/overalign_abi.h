// Structures with more alignment than 16 by value between objects of gpucc and gcc: overalign_abi.c is compiled by both, with SIDE 0 and 1
typedef struct { int v[8]; } __attribute__((aligned(32))) B32; typedef struct { int v[4]; char c; } __attribute__((aligned(64))) S64;
typedef struct { int v[6]; } P24; typedef P24 P24a __attribute__((aligned(64))); typedef B32 B8 __attribute__((aligned(8))); typedef struct { int v[4]; } __attribute__((aligned(16))) S16; struct In { char c; long l __attribute__((aligned(64))); };
#define DECL(n) int n##_a(int, S64, char, B32, P24a, int, int, int, int, B8, S16, struct In, long); S64 n##_r(int, B32); int n##_v(int, ...);
DECL(x) DECL(y)
