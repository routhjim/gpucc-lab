/* looked at by regress.sh: which instruction stands in which function */
#include <stdatomic.h>
atomic_int a; int data;
void rel_plain(int v) { data = v; atomic_store_explicit(&a, 1, memory_order_release); }
void seq_xchg(int v) { data = v; a = 1; }
int inc_xadd(void) { return a++; }
void or_cmpxchg(void) { a |= 4; }
void fence_mfence(void) { data = 1; atomic_thread_fence(memory_order_seq_cst); data = 2; }
int loop_twoloads(int n) { int s = 0; for (int i = 0; i < n; i++) { while (atomic_load_explicit(&a, memory_order_acquire) != i) ; s += data; } return s; }
