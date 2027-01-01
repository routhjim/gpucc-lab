#!/usr/bin/env python3
"""Macro calls over several lines with `/(` in their arguments, in a long stretch without directives: gen_slashparen.py. The preprocessor cuts such a stretch at
line ends outside of parentheses; it did not count the one behind a division sign, and cut calls in two (zstd's programs/fileio.c)."""
print("#include <stdio.h>\n#define SHOW(...) { if (on) { OUT(1, __VA_ARGS__); } }\n#define OUT(l, ...) { if (on >= l) { printf(__VA_ARGS__); } }")
print("static void f(int on, int a, int b)\n{")
for i in range(150):
    print("    SHOW(\"%d %%d %%d %%.2f\\n\",\n         a%s,\n         a * %d/((b + %d)),\n         (double)a/((double)b + 1.0)*100%s);" % (i, " " * (i % 7), i + 3, i % 5 + 1, " " * (i % 11)))
print("}\nint main(void) { f(2, 1234, 7); return 0; }")
