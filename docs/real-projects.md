# What makefiles and configure scripts need

Tests: `tests/hip/deps.sh`, `tests/hip/pic.sh`. Shared libraries: `docs/shared-libraries.md`.

- **`-E`** (`-P`, `-o`, `-` for standard input, any kind of text) writes the text of the GPU preprocessor with a line marker where the file changes, not at every jump inside a file. Comments are gone, and so are pragmas other than `pack` and `GCC visibility`.
- **`-M`, `-MM`, `-MD`, `-MMD`, `-MF`, `-MT`, `-MQ`, `-MP`, `-Wp,-MMD,file`.** `-M` and `-MM` do not start the GPU. The list has every header an `#include` line could reach, whatever the `#if` around it says (`write_deps` in `src/main.cu`):
  make may build once too often, never too seldom.
- **`__FILE__`** is the name as it was given: the file of the command line, a header behind the `-I` directory. Until 01-01 it was the absolute path, which put the builder's directories into every program with an `assert`.
  `-ffile-prefix-map=`, `-fmacro-prefix-map=` apply.
- **`x.s`, `x.S`** go to `as`, the second kind through the preprocessor with `__ASSEMBLER__`. `-Wa,` options are passed on.
- **`-U`**, in order with `-D`. It had been ignored.
- **`-v`, `--version`, `-dumpversion`, `-dumpmachine`** answer. Inputs with another ending than `.c .i .h .s .S` are the linker's.

Options that are not known are taken without a word, as before.
