#include <stdio.h>
#include <stdarg.h>
long check(long); long ext(void *p, int n) { long s = 0; for (int i = 0; i < n; i++) s = s * 3 + ((unsigned char *)p)[i]; return s; }
long sum(int n, ...) { va_list ap; va_start(ap, n); long s = 0; while (n--) s = s * 3 + va_arg(ap, long); va_end(ap); return s; }
long sum(int, ...); __attribute__((noinline)) long off(long k) { long r; register long a asm("rdi") = k; asm volatile("movq %%rsp, %%rbx; andq $-16, %%rsp; subq $8, %%rsp; call check; movq %%rbx, %%rsp" : "=a"(r), "+r"(a) : : "rbx", "rcx", "rdx", "rsi", "r8", "r9", "r10", "r11", "memory", "cc"); return r; }
int main(void) { for (long k = 1; k < 6; k++) { long a = check(k), b = off(k); printf("%ld %ld\n", a, b); } return 0; }
