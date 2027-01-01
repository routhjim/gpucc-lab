/* goto out of blocks with cleanup variables: each variable whose block the label is not in, or that is declared behind the label, is cleaned up. */
#include <stdio.h>
#define NI __attribute__((noinline))
#define C __attribute__((cleanup(fin)))
static void fin(int *p) { printf("fin%d ", *p); }
NI int a1(int k) { { int a C = 1; if (k) goto out; puts("no"); } out: puts("o"); return 0; }
NI int a2(int k) { { int a C = 1; { int b C = 2; int c C = 3; if (k) goto out; printf("in "); } printf("mid "); } out: puts("o"); return 0; }
NI int a3(int k) { int z C = 9; int n = 0; again: { int a C = n + 1; n++; if (n < k) goto again; } puts("e"); return n; }
NI int a4(int k) { for (int i = 0; i < 3; i++) { int a C = i; if (i == k) goto out; } puts("end"); return 1; out: puts("o"); return 0; }
NI int a5(int k) { int a C = 1; if (k) goto l; printf("x "); l: printf("y "); return 0; }
NI int a6(int k) { int n = 0; { int a C = 4; again: n++; if (n < k) goto again; printf("n%d ", n); } puts("e"); return n; }
NI int a7(int k) { switch (k) { case 1: { int a C = 1; goto two; } case 2: two: { int b C = 2; if (k == 2) goto out; } default: printf("d "); } out: puts("o"); return 0; }
NI int a8(int k) { int a C = 1; again:; int b C = k + 10; if (k--) goto again; puts("r"); return 0; }
int main2(void); int main(void) { main2(); for (int k = 0; k < 4; k++) { a1(k); a2(k); a3(k); a4(k); a5(k); puts(""); a6(k); a7(k); a8(k); puts(""); } return 0; }
NI int b1(int k) { for (int a C = 7, i = 0; i < 3; i++) { int d C = i; if (i == k) goto out; if (i == k - 1) goto in; printf("b "); in:; } out: puts("o"); return 0; }
NI int b2(int k) { int a C = 1; int r = ({ int q C = 2; if (k == 1) goto out; if (k == 2) goto in; printf("z "); in: q + k; }); printf("r%d ", r); out: puts("o"); return 0; }
static inline int inl(int k) { int a C = 20; { int b C = 21; if (k & 1) goto out; printf("i "); } out: return a; }
NI int b3(int k) { int m C = 30; { int n C = 31; int z = inl(k); if (k > 1) goto out; printf("%d ", z); } out: puts("o"); return 0; }
NI int b4(int k) { if (k) { int a C = 5; if (k == 2) { int b C = 6; goto other; } printf("t "); } else { other: printf("else "); int c C = 8; if (k == 2) { k = 0; } } puts("e"); return 0; }
NI int b5(int k) { int a C = 1, b C = 2; if (k > 2) goto l2; { l1: printf("l1 "); int c C = 3; if (k == 1) { k = 5; goto l1; } if (k == 2) goto l2; } l2: puts("."); return b; }
int main2(void) { for (int k = 0; k < 4; k++) { b1(k); b2(k); b3(k); b4(k); b5(k); } return 0; }
