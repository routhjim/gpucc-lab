/* "extern T a[N];" then "T a[] = { fewer than N };" defines N elements; gpucc sized the object from the initializer, so a[N-1] overlapped the next object (Linux netlink policy tables). */
#include <stdio.h>
struct pol { unsigned char type; unsigned char len; unsigned short pad; int v; void *p; };
enum { A_UNSPEC, A_HDR, A_RX, A_TX, A_LAST, A_MAX = A_LAST };
extern const struct pol policy[A_MAX + 1];
extern int nums[8];
extern int more[2];
const struct pol policy[] = {
    [A_HDR] = { .type = 3 },
    [A_RX]  = { .type = 4, .v = 9 },
    [A_TX]  = { .type = 5 },
};
int nums[] = { 1, 2, 3 };
int after = 0x55555555;
int more[] = { 7, 8 };
int main(void)
{
    nums[7] = 42;
    printf("%d %d %d\n", (int)(sizeof(policy) / sizeof(policy[0])), (int)sizeof(nums), (int)sizeof(more));
    printf("%d %d %d %x %d\n", policy[A_TX].type, policy[A_LAST].type, nums[2] + nums[7], (unsigned)after, more[1]);
    return 0;
}
