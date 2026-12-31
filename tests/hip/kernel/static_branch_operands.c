/* Linux static branches: asm goto with an "i" operand that must be a link-time address.  gpucc left the
 * operand empty (a __jump_table entry without its key) for "&(&obj.member)->key" and "&(&arr[2])->key", and
 * for a key passed through an inline wrapper (static_key_false()), which got an out-of-line copy. */
#include <stdio.h>
struct static_key { int enabled; };
struct static_key_false { struct static_key key; };
static inline __attribute__((__always_inline__)) _Bool arch_static_branch(struct static_key * const key, const _Bool branch)
{
    __asm__ goto("1: .byte 0x0f,0x1f,0x44,0x00,0x00\n .pushsection jt, \"aw\"\n .balign 8\n .long 1b - .\n .long %l[l_yes] - .\n .quad %c0 + %c1 - .\n .popsection\n"
                 : : "i"(key), "i"(2 | branch) : : l_yes);
    return 0;
l_yes:
    return 1;
}
static inline __attribute__((__always_inline__)) _Bool static_key_false(struct static_key *key) { return arch_static_branch(key, 0); }
#define static_branch_unlikely(x) arch_static_branch(&(x)->key, 0)
struct static_key_false k1;
struct wrap { long pad; struct static_key_false k; } w;
struct static_key_false arr[4];
struct outer { int a; struct wrap in[2]; } o;
static inline int enabled(void) { return static_branch_unlikely(&k1); }
__attribute__((noinline)) int f1(void) { return static_branch_unlikely(&k1); }
__attribute__((noinline)) int f2(void) { return static_branch_unlikely(&w.k); }
__attribute__((noinline)) int f3(void) { return static_branch_unlikely(&arr[2]); }
__attribute__((noinline)) int f4(void) { return arch_static_branch(&k1.key, 1); }
__attribute__((noinline)) int f5(void) { return enabled(); }
__attribute__((noinline)) int f6(void) { return static_branch_unlikely(&o.in[1].k); }
__attribute__((noinline)) int f7(void) { return static_key_false(&w.k.key); }
static inline __attribute__((__always_inline__)) _Bool sw_enabled(int ev) { return static_key_false(&arr[ev].key); }
__attribute__((noinline)) int f8(void) { return sw_enabled(3); }
__attribute__((noinline)) int f9(void) { return !sw_enabled(1) + sw_enabled(3); }
struct entry { int code; int target; long key; };
extern struct entry __start_jt[], __stop_jt[];
static int count(char *want)
{
    struct entry *e;
    int n = 0;
    for (e = __start_jt; e < __stop_jt; e++)
        if ((char *)&e->key + e->key == want) n++;
    return n;
}
int main(void)
{
    printf("%d %d %d %d %d %d %d %d %d\n", f1(), f2(), f3(), f4(), f5(), f6(), f7(), f8(), f9());
    printf("entries %d\n", (int)(__stop_jt - __start_jt));
    printf("k1 %d k1+1 %d w.k %d arr[2] %d o.in[1].k %d null %d\n", count((char *)&k1 + 2), count((char *)&k1 + 3),
           count((char *)&w.k + 2), count((char *)&arr[2] + 2), count((char *)&o.in[1].k + 2), count((char *)2));
    printf("arr[3] %d arr[1] %d\n", count((char *)&arr[3] + 2), count((char *)&arr[1] + 2));
    return 0;
}
