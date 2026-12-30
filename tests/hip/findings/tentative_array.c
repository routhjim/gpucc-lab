#include <stdio.h>
int Array[];
int Array[32];
int Foo;
int main(void) { unsigned i; for (i = 0; i != 32; ++i) Array[i] = 5; printf("%d %d\n", Foo, (int)sizeof(Array)); return 0; }
