/* A struct initializer with a designator the fast per-member walk does not know (a member of an anonymous union, ".a.b =", ".a[i] =") restarted with the generic initializer and emitted the relocations of the earlier members twice.  Harmless for a static link; with ld --emit-relocs and a relocating loader (Linux KASLR) the pointers were relocated twice.  The gate also checks this object for duplicate relocation offsets. */
#include <stdio.h>
struct ops {
    const char *name; void (*a)(void); void (*b)(void);
    union { unsigned long mask64; unsigned int mask[2]; };
    void (*c)(void); struct { int x, y; } pos; int arr[4]; void (*d)(void);
};
static void fa(void) {} static void fb(void) {} static void fc(void) {} static void fd(void) {}
static struct ops one __attribute__((__section__(".init.rodata"))) = {
    .name = "one", .a = fa, .b = fb, .mask64 = 0xf00f, .c = fc, .pos.y = 4, .arr[2] = 9, .d = fd,
};
struct ops two = { .name = "two", .a = fa, .b = fb, .mask64 = 0x1234, .c = fc, .pos = { 1, 2 }, .arr = { 5, 6, 7, 8 }, .d = fd,
                   };
int main(void)
{
    printf("%s %d %d %lx %d %d %d %d\n", one.name, one.a == fa, one.b == fb, one.mask64, one.c == fc, one.pos.y, one.arr[2], one.d == fd);
    printf("%s %d %d %lx %d %d %d %d\n", two.name, two.a == fa, two.b == fb, two.mask64, two.c == fc, two.pos.y, two.arr[2], two.d == fd);
    return 0;
}
