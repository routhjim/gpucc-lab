/* Atomic operations: what they compute, for every size, signedness and order (the output must be gcc's), and with threads that they are atomic. */
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
static unsigned long sum; static void P(long v) { sum = sum * 1000003 + (unsigned long)v; printf("%lx ", (unsigned long)v & 0xffffffffffful); }
#define ORD(X) X(__ATOMIC_RELAXED) X(__ATOMIC_ACQUIRE) X(__ATOMIC_RELEASE) X(__ATOMIC_ACQ_REL) X(__ATOMIC_SEQ_CST)
#define T1(T, N) static void t_##N(T a, T b) { T m = a, e, r; int ok; \
    P(__atomic_load_n(&m, __ATOMIC_RELAXED)); P(__atomic_load_n(&m, __ATOMIC_ACQUIRE)); P(__atomic_load_n(&m, __ATOMIC_SEQ_CST)); __atomic_store_n(&m, b, __ATOMIC_RELAXED); P(m); __atomic_store_n(&m, a, __ATOMIC_RELEASE); P(m); __atomic_store_n(&m, b, __ATOMIC_SEQ_CST); P(m); \
    ORD(E_##N) ORD(F_##N) \
    m = a; e = a; ok = __atomic_compare_exchange_n(&m, &e, b, 0, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED); P(ok); P(m); P(e); e = a + 1; ok = __atomic_compare_exchange_n(&m, &e, a, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE); P(ok); P(m); P(e); \
    m = a; P(__sync_fetch_and_add(&m, b)); P(__sync_fetch_and_sub(&m, b)); P(__sync_fetch_and_or(&m, b)); P(__sync_fetch_and_and(&m, b)); P(__sync_fetch_and_xor(&m, a)); P(__sync_fetch_and_nand(&m, b)); P(m); \
    P(__sync_add_and_fetch(&m, b)); P(__sync_sub_and_fetch(&m, a)); P(__sync_or_and_fetch(&m, b)); P(__sync_and_and_fetch(&m, a)); P(__sync_xor_and_fetch(&m, b)); P(__sync_nand_and_fetch(&m, a)); \
    m = a; P(__sync_bool_compare_and_swap(&m, a, b)); P(__sync_bool_compare_and_swap(&m, (T)(b + 1), a)); P(__sync_val_compare_and_swap(&m, b, a)); P(__sync_val_compare_and_swap(&m, (T)(a + 1), b)); P(m); P(__sync_lock_test_and_set(&m, b)); P(m); __sync_lock_release(&m); P(m); \
    __atomic_store(&m, &a, __ATOMIC_SEQ_CST); __atomic_load(&m, &r, __ATOMIC_SEQ_CST); P(r); __atomic_exchange(&m, &b, &r, __ATOMIC_SEQ_CST); P(r); P(m); e = b; ok = __atomic_compare_exchange(&m, &e, &a, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST); P(ok); P(m); printf("\n"); }
#define E_(o) m = a; P(__atomic_exchange_n(&m, b, o)); P(m); P(__atomic_fetch_add(&m, a, o)); P(__atomic_add_fetch(&m, b, o)); P(__atomic_fetch_sub(&m, b, o)); P(__atomic_sub_fetch(&m, a, o)); P(m);
#define F_(o) m = a; P(__atomic_fetch_and(&m, b, o)); P(__atomic_or_fetch(&m, a, o)); P(__atomic_fetch_xor(&m, b, o)); P(__atomic_xor_fetch(&m, a, o)); P(__atomic_fetch_or(&m, b, o)); P(__atomic_and_fetch(&m, a, o)); P(__atomic_fetch_nand(&m, b, o)); P(__atomic_nand_fetch(&m, a, o));
#define E_i8 E_
#define F_i8 F_
#define E_u8 E_
#define F_u8 F_
#define E_i16 E_
#define F_i16 F_
#define E_u16 E_
#define F_u16 F_
#define E_i32 E_
#define F_i32 F_
#define E_u32 E_
#define F_u32 F_
#define E_i64 E_
#define F_i64 F_
#define E_u64 E_
#define F_u64 F_
T1(int8_t, i8) T1(uint8_t, u8) T1(int16_t, i16) T1(uint16_t, u16) T1(int32_t, i32) T1(uint32_t, u32) T1(int64_t, i64) T1(uint64_t, u64)
/* operators on _Atomic objects */
static atomic_int gi = 5; static _Atomic(long) gl = -7; static atomic_uchar gc = 250; static _Atomic double gd = 1.5; static _Atomic float gf = 0.25f; static atomic_bool gb; static int arr[10]; static int *_Atomic gp = arr + 2; enum en { A, B = 3, C }; static _Atomic enum en ge = B;
struct S { int k; atomic_short s; _Atomic unsigned u[3]; } gs = { 1, -2, { 3, 4, 5 } };
static int evals; static int ev(int x) { evals++; return x; }
static void ops(struct S *p, atomic_int *q) {
    P(gi); P(gi++); P(++gi); P(gi--); P(--gi); P(gi += 3); P(gi -= 10); P(gi *= 7); P(gi /= 2); P(gi %= 5); P(gi |= 9); P(gi &= 12); P(gi ^= 5); P(gi <<= 3); P(gi >>= 1); P(gi = 77); P(gi); P(gi += 1.5); P(gi += gl); P(gl *= 3u); P(gl++);
    P(gc += 10); P(gc++); P(gc--); P(--gc); P(gc = 300); P(gc <<= 3); gd += 2; gd *= 1.1; gd++; gd /= 3; printf("%a ", gd); gf -= 1; gf *= gd; printf("%a ", gf); printf("%a ", (double)(gf = 2.5)); P(gb = 7); P(gb); P(gb |= 1); P(gb &= 0); P(gb++); P(gp - arr); P(gp++ - arr); P((gp += 3) - arr); P(--gp - arr); P((gp = arr) - arr); P(ge); P(ge = C); P(ge++); P(ge);
    P(p->s++); P(p->s *= 300); P(p->s); P(p->u[1] += 9); P(p->u[2]--); P(p->u[0] = -1); p->u[ev(1)] += ev(5); P(evals); P((*q)++); P(*q += 4); P(*q = 9); P(q[0]);
    atomic_int l = 3; l += 4; l++; P(l); atomic_int *lp = &l; *lp -= 2; P(l); atomic_long al[3] = { 1, 2, 3 }; for (int i = 0; i < 3; i++) al[i] *= i + 1; P(al[0] + al[1] + al[2]); P(l ? l : 1); P(!l); P(-l); P(sizeof(atomic_short)); if (l && gi) P(1);
    int ex = 8; P(atomic_compare_exchange_strong(lp, &ex, 1)); P(ex); P(atomic_compare_exchange_strong(lp, &ex, 1)); P(*lp); P(atomic_fetch_add(lp, 5)); P(atomic_fetch_or(lp, 8)); P(atomic_fetch_and(lp, 12)); P(atomic_fetch_xor(lp, 3)); P(atomic_fetch_sub_explicit(lp, 1, memory_order_relaxed)); P(atomic_exchange(lp, 50)); atomic_store(lp, 51); P(atomic_load(lp)); atomic_init(lp, 52); P(*lp);
    atomic_flag fl = ATOMIC_FLAG_INIT; P(atomic_flag_test_and_set(&fl)); P(atomic_flag_test_and_set(&fl)); atomic_flag_clear(&fl); P(atomic_flag_test_and_set_explicit(&fl, memory_order_acquire)); P(atomic_is_lock_free(lp)); P(__atomic_always_lock_free(8, 0)); P(__atomic_always_lock_free(3, 0)); P(__atomic_always_lock_free(16, 0));
    int *ip = arr; P(__atomic_fetch_add(&ip, 4, __ATOMIC_SEQ_CST) == arr); P(ip - arr); P(__sync_bool_compare_and_swap(&ip, arr + 1, 0)); P(ip == 0); int ord = 3; __atomic_store_n(&arr[0], 5, ord); P(__atomic_load_n(&arr[0], ord)); atomic_thread_fence(memory_order_seq_cst); atomic_thread_fence(memory_order_acquire); atomic_signal_fence(memory_order_seq_cst); __sync_synchronize(); printf("\n");
}
/* threads */
#define NT 8
#define N 60000
static atomic_char c1; static atomic_short c2; static atomic_int c4, turn; static atomic_long c8; static _Atomic double cd; static _Atomic float cf; static long plain, plain2, spin_lock; static int x4; static long x8; static short x2; static signed char x1; static atomic_uint bits; static atomic_flag lock = ATOMIC_FLAG_INIT; static _Atomic(long *) cp; static long parr[4];
static void *work(void *v) {
    const int me = (int)(long)v;
    for (int i = 0; i < N; i++) {
        c1++; c2 += 3; ++c4; c8 -= 5; cd += 1.0; if (i < 2000) cf += 1; c4 *= 1; c8 ^= 1l << 50; c8 ^= 1l << 50; cp++; cp -= 1;
        __atomic_fetch_add(&x4, 1, __ATOMIC_RELAXED); __sync_fetch_and_add(&x8, 7); __atomic_sub_fetch(&x2, 1, __ATOMIC_ACQ_REL); __sync_add_and_fetch(&x1, 1); __atomic_fetch_or(&x8, 0, __ATOMIC_SEQ_CST); __atomic_xor_fetch(&x4, 0, __ATOMIC_SEQ_CST);
        for (long o = __atomic_load_n(&x8, __ATOMIC_RELAXED); !__atomic_compare_exchange_n(&x8, &o, o + 2, 1, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED);) ;
        if (i % 4 == 0) { while (atomic_flag_test_and_set_explicit(&lock, memory_order_acquire)) ; plain++; atomic_flag_clear_explicit(&lock, memory_order_release); while (__sync_lock_test_and_set(&spin_lock, 1)) ; plain2 += 2; __sync_lock_release(&spin_lock); }
        bits ^= 1u << me;
    }
    return 0;
}
/* store buffering: with sequentially consistent stores both threads can not read 0 */
static atomic_int sbx, sby, go; static int r1, r2; static pthread_barrier_t bar;
static void *sb(void *v) { for (int i = 0; i < 20000; i++) { pthread_barrier_wait(&bar); if (v) { sbx = 1; r1 = sby; } else { atomic_store(&sby, 1); r2 = atomic_load(&sbx); } pthread_barrier_wait(&bar); pthread_barrier_wait(&bar); } return 0; }
/* a message: the data is there when the flag is */
static int data[16]; static atomic_int ready; static long got;
static void *reader(void *v) { (void)v; for (int i = 1; i <= 3000; i++) { while (atomic_load_explicit(&ready, memory_order_acquire) != i) ; for (int k = 0; k < 16; k++) got += data[k] == i; ready = -i; } return 0; }
int main(void) {
    t_i8(100, 77); t_u8(200, 99); t_i16(-30000, 12345); t_u16(60000, 54321); t_i32(-2000000000, 123456789); t_u32(4000000000u, 987654321u); t_i64(-4000000000000000000l, 0x123456789abcdefl); t_u64(0xfedcba9876543210ul, 0x0123456789abcdeful);
    ops(&gs, &gi); printf("%lx\n", sum); cp = parr + 1;
    pthread_t t[NT]; for (long i = 0; i < NT; i++) pthread_create(&t[i], 0, work, (void *)i); for (int i = 0; i < NT; i++) pthread_join(t[i], 0);
    printf("%d %d %d %ld %g %g %ld %d %ld %d %d %u %d\n", c1, c2, c4, (long)c8, (double)cd, (double)cf, plain + plain2 * 10, x4, x8, x2, x1, (unsigned)bits, (int)(cp - parr));
    int both = 0; pthread_barrier_init(&bar, 0, 3); pthread_create(&t[0], 0, sb, 0); pthread_create(&t[1], 0, sb, (void *)1); for (int i = 0; i < 20000; i++) { sbx = 0; sby = 0; pthread_barrier_wait(&bar); pthread_barrier_wait(&bar); both += !r1 && !r2; pthread_barrier_wait(&bar); } pthread_join(t[0], 0); pthread_join(t[1], 0); printf("%d\n", both);
    pthread_create(&t[0], 0, reader, 0); for (int i = 1; i <= 3000; i++) { for (int k = 0; k < 16; k++) data[k] = i; atomic_store_explicit(&ready, i, memory_order_release); while (ready != -i) ; } pthread_join(t[0], 0); printf("%ld\n", got);
    return 0;
}
