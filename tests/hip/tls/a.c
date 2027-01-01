/* Thread-local variables: every kind of declaration, in a program of two files, one of which may be a shared library. */
#include <stdio.h>
#include <pthread.h>
#include "t.h"
__thread int own = 5; static __thread int zero; static _Thread_local long arr[4] = {1, 2, 3, 4}; __thread struct pt pt = {7, {8, 9}, "pt"}; _Thread_local char buf[100]; __thread double dbl = 2.5; __thread unsigned char uc = 250; extern __thread int own; static __thread const int cst = 77;
__thread int al16 __attribute__((aligned(64))) = 3; static __thread int *self; __thread int (*fp)(int) = twice;
static int counter(void) { static __thread int n; static __thread int m = 100; n++; m -= n; return n * 1000 + m; }
int *addr(void) { return &own; } long *addr_arr(int i) { return &arr[i]; }
static long work(int k) {
  long s = 0; self = &own; for (int i = 0; i < k; i++) { own += i; zero += own; arr[i & 3] += zero; shared_tls += i; pt.v[i & 1] ^= i; buf[i % 100] = (char)i; dbl *= 1.5; uc++; s += *self + counter() + bump(); }
  for (int i = 0; i < 4; i++) s = s * 3 + arr[i]; return s + pt.a + pt.v[0] * 5 + pt.v[1] + buf[k / 2 % 100] + (long)dbl + uc + cst + (long)((unsigned long)&al16 & 63) + fp(4) + pt.name[0] + lib_sum(); }
static void *th(void *p) { long *r = p; { extern __thread int late; late += (int)*r; *r = work((int)*r) + late; } return 0; }
__thread int late = 11;
int main(void) {
  pthread_t t[8]; long r[8]; int *mine = addr(); for (int i = 0; i < 8; i++) { r[i] = 10 + i * 7; pthread_create(&t[i], 0, th, &r[i]); } for (int i = 0; i < 8; i++) pthread_join(t[i], 0);
  for (int i = 0; i < 8; i++) printf("%ld ", r[i]); long w5 = work(5); printf("\n%ld %d %d %d %d %d\n", w5, own, zero, late, mine == &own, shared_tls); printf("%ld %s %d\n", *addr_arr(2), pt.name, get_shared() == &shared_tls); return 0; }
