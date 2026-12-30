#include <stdio.h>
#pragma pack(1)
struct s { int : 28; unsigned : 17; unsigned a : 25; } b;
#pragma pack()
struct t { unsigned x : 3; unsigned : 0; unsigned y : 5; } u = { 5, 9 };
int main(void) { b.a = 2097152; printf("%u %d %u %u %d\n", b.a, (int)sizeof(b), u.x, u.y, (int)sizeof(u)); return 0; }
