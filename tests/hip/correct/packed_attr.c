/* __attribute__((packed)) in its various positions, after a libc header was included (glibc defines
   __attribute__ away when __GNUC__ is not defined; gpucc must keep honouring it). */
#include <stdio.h>
struct __attribute__((packed)) a1 { char c; int i; };
struct a2 { char c; int i; } __attribute__((packed));
struct __attribute__((__packed__)) a3 { char c; int i; };
struct a4 { char c; int i; } __attribute__((__packed__));
struct __attribute__((packed)) a5 { char c; int i; } v5;
struct a6 { char c; int i; } __attribute__((packed)) v6;
typedef struct { char c; int i; } __attribute__((packed)) a7;
typedef struct __attribute__((packed)) { char c; int i; } a8;
struct a9 { char c; int i __attribute__((packed)); };
struct a10 { char c; long l; short s; } __attribute__((packed, aligned(2)));
int main(void) {
    struct a1 x1; struct a2 x2;
    printf("%d %d %d %d %d %d %d %d %d %d\n", (int)sizeof(struct a1), (int)sizeof(struct a2), (int)sizeof(struct a3), (int)sizeof(struct a4),
           (int)sizeof(v5), (int)sizeof(v6), (int)sizeof(a7), (int)sizeof(a8), (int)sizeof(struct a9), (int)sizeof(struct a10));
    printf("%d %d\n", (int)((char*)&x1.i - (char*)&x1), (int)((char*)&x2.i - (char*)&x2));
    return 0;
}
