// MISSING FEATURE (link error): __USER_LABEL_PREFIX__ is not predefined. With -D__GNUC__=7 glibc
// renames functions through __asm__(__ASMNAME("name")), which pastes that macro, so the object asks
// for `__USER_LABEL_PREFIX____isoc23_strtoull`. Found in xz (src/xz). Workaround: -D__USER_LABEL_PREFIX__=
// Compile with -D__GNUC__=7 -D__GNUC_MINOR__=5 "-D_Float128=long double" -D_GNU_SOURCE.
// Expected output: 42
#include <stdio.h>
#include <stdlib.h>
int main(int argc, char **argv) { printf("%llu\n", strtoull(argc > 5 ? argv[1] : "42", 0, 10)); return 0; }
