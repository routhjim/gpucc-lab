// Volatile locals stay in memory: tests/hip/vollocal.py counts the frame accesses inside the loops of the
// v_* functions in the object code (the number in the name = loads and stores per round); the p_* functions are look-alikes whose
// loop must not touch the frame. The program's output is compared with gcc's.
#include <stdio.h>
#include <setjmp.h>
#include <signal.h>
#include <string.h>
#define NI __attribute__((noinline))
typedef volatile int vint; typedef int* ip;
NI int v_2_count(int n) { volatile int x = 0; for (int i = 0; i < n; i++) x += i; return x; }
NI int v_2_type(int n) { vint x = 1; for (int i = 0; i < n; i++) x ^= i; return x; }
NI int v_2_after(int n) { int volatile x = 0; int t = 1; for (int i = 0; i < n; i++) { t = t * 3 + i; x += t; } return x + t; }
NI long v_1_store(int n) { volatile long x = 0; long s = 0; for (int i = 0; i < n; i++) { s += i; x = s; } return x; }
NI int v_2_array(int n) { volatile int v[3]; v[0] = v[1] = n; v[2] = 1; for (int i = 0; i < n; i++) v[1] += i; return v[1] + v[0]; }
NI int v_2_member(int n) { volatile struct { int a, b; } s; s.a = 1; s.b = 2; for (int i = 0; i < n; i++) s.a += i; return s.a + s.b; }
NI int v_2_ptr(int n, int* q) { int* volatile p = q; int r = 0; for (int i = 0; i < n; i++) { r += *p; p = q + (r & 1); } return r; }
NI int v_1_char(int n) { volatile unsigned char c = 0; int r = 0; for (int i = 0; i < n; i++) { c = r; r += i; } return c + r; }
NI int p_plain(int n) { int x = 0; for (int i = 0; i < n; i++) x += i * i; return x; }
NI int p_cast(int n, int* q) { int x = 0; for (int i = 0; i < n; i++) x += *(volatile int*)q; return x; }
NI int p_pointee(int n, volatile int* q) { volatile int* p = q; int r = 0; for (int i = 0; i < n; i++) r += *p * i; return r; }
static volatile sig_atomic_t* volatile seen; static jmp_buf jb;
static void on(int s) { if (seen) *seen += s; }
NI static int sig(int n) { volatile sig_atomic_t hits = 0; seen = &hits; for (int i = 0; i < n; i++) raise(SIGUSR1); seen = 0; return hits / SIGUSR1; }
static int lim; NI static void jump(int i) { if (i == lim) longjmp(jb, 7); }
NI static int sj(int n) { volatile int k = 0; volatile long a[2] = {0, 5}; int r = setjmp(jb); if (r) return k * 10 + r + (int)a[0]; for (int i = 0; i < n; i++) { k++; a[0] += a[1]; jump(i); } return -k; }
// locals behind a large array in a short function
NI int big(int n) { int x = 1, y = 2, z = 3; char buf[20000]; int w = 5; memset(buf, 0, 100); for (int i = 0; i < n; i++) { x += y; y ^= z; z += w; w = w * 3 + 1; } buf[n & 7] = x; return x ^ y ^ z ^ w ^ buf[3]; }
int main(void) {
    int q[2] = {3, 4}; signal(SIGUSR1, on);
    printf("%d %d %d %ld %d %d %d %d\n", v_2_count(9), v_2_type(9), v_2_after(9), v_1_store(9), v_2_array(9), v_2_member(9), v_2_ptr(9, q), v_1_char(9));
    printf("%d %d %d %d\n", p_plain(9), p_cast(9, q), p_pointee(9, q), big(20)); lim = 4; printf("%d %d %d\n", sig(5), sj(9), sj(3)); return 0;
}
