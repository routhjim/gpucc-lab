/* Linux __is_constexpr / GENMASK: "c ? (void *)x : (int *)p" is int* only when the void* arm is a null pointer constant; sizeof(struct { int:(-!!(e)); }) is 0 whatever e mentions. */
#include <stdio.h>
#define __is_constexpr(x) (sizeof(int) == sizeof(*(8 ? ((void *)((long)(x) * 0l)) : (int *)8)))
#define BUILD_BUG_ON_ZERO(e) ((int)(sizeof(struct { int:(-!!(e)); })))
#define GENMASK_INPUT_CHECK(h, l) BUILD_BUG_ON_ZERO(__builtin_choose_expr(__is_constexpr((l) > (h)), (l) > (h), 0))
#define __GENMASK_ULL(h, l) (((~0ULL) << (l)) & (~0ULL >> (64 - 1 - (h))))
#define GENMASK_ULL(h, l) (GENMASK_INPUT_CHECK(h, l) + __GENMASK_ULL(h, l))
union reg { struct { unsigned int num:4, lbr:6, nb:6, umc:8; } split; unsigned int full; };
struct pl { int a; int b; };
enum { EA = 3 };
typedef int myint;
int gv;
__attribute__((noinline)) unsigned long long mask(unsigned int v)
{
    union reg r;
    r.full = v;
    return GENMASK_ULL(r.split.num - 1, 0);
}
int main(int argc, char **argv)
{
    enum { LB = 4 };
    int v = argc;
    struct pl s = { argc, 0 };
    union reg r;
    r.full = (unsigned int)argc;
    printf("%d%d%d%d%d%d ", (int)__is_constexpr(7), (int)__is_constexpr(7 > 3), (int)__is_constexpr(EA + 1), (int)__is_constexpr(LB * 2),
           (int)__is_constexpr(sizeof(v)), (int)__is_constexpr((myint)5));
    printf("%d%d%d%d\n", (int)__is_constexpr(v), (int)__is_constexpr(gv + 1), (int)__is_constexpr(s.a), (int)__is_constexpr(argv[0][0]));
    printf("%d %d %d\n", __builtin_choose_expr(__is_constexpr(v), 1, 2), __builtin_choose_expr(__is_constexpr(EA), 1, 2),
           __builtin_choose_expr(__is_constexpr((0) > (s.a - 1)), 7, 9));
    printf("%d %d %d\n", BUILD_BUG_ON_ZERO(0), GENMASK_INPUT_CHECK(s.a - 1, 0), GENMASK_INPUT_CHECK(r.split.num - 1, 0));
    printf("%llx %llx %llx\n", mask(6), mask(0x121), GENMASK_ULL(11, 4));
    return 0;
}
