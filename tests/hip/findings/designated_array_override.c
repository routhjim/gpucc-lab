/* OPEN (found 2026-12-30, Linux drivers/hid/hid-debug.c): when a designated array initializer gives the same
 * element twice, the object has two relocations for that slot (one per initializer).  A static link applies
 * them in table order, so the result depends on the order the compiler happened to emit them; a relocating
 * loader (Linux KASLR, via ld --emit-relocs) adds its offset twice.  Expected: only the last initializer's
 * relocation.  Check: readelf -r on the object shows offset 0x10 of .rela.data twice. */
#include <stdio.h>
const char *names[4] = { [0] = "zero", [2] = "two", [1] = "one", [2] = "deux" };
int main(void) { printf("%s %s %s\n", names[0], names[1], names[2]); return 0; }
