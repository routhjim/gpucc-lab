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

## `__GNUC__`

gpucc says it is gcc 4.2.1: `__GNUC__`, `__GNUC_MINOR__`, `__GNUC_PATCHLEVEL__` and `__GNUC_STDC_INLINE__` are defined. `-fgnuc-version=` (or `GPUCC_GNUC=`) gives another version, `0` none. Kernel code always sees 13.3.

Against none, over 174 programs (01-01): 38 change, instructions -0.01%, cycles -0.3% (noise), every output the same. zlib, Lua, zstd and mbedTLS built with their own makefiles pass their tests.

What a program can then ask for was probed one by one (161 small files: builtins, attributes, statement expressions, inline assembly, types, pragmas). Not there, each refused with its name unless noted:

| since gcc | missing | who uses it |
|---|---|---|
| any | nested functions, `_Complex`, `__builtin_apply`, `__builtin_setjmp`, `__builtin_unwind_init`, 16-byte atomics, `mode(V4SI)` | few programs, all refused |
| 4.2 | `weakref`: the alias stays an undefined name, seen by the linker | C++ run-time headers |
| 4.3 | `__builtin_va_arg_pack`, `__builtin_va_arg_pack_len` | glibc's `_FORTIFY_SOURCE` from `__GNUC__` 4.3 on |
| 4.7 | `__builtin_shuffle` | code with vector types |
| 4.8 | `__builtin_LINE`, `_FILE`, `_FUNCTION`, `__builtin_cpu_init`, `_supports`, `_is` | run-time choice of code |
| 5, 10 | `__has_attribute`, `__has_builtin` (not defined, so `#ifdef` says no) | many headers, with a fallback |
| 5, 11, 12 | `__builtin_addc`, `__builtin_clear_padding`, `__builtin_shufflevector` | |

So 4.2.1, the number clang gives too, is the highest gpucc can honour. `__OPTIMIZE__` is not defined, which is why `_FORTIFY_SOURCE` has no effect at any version; with `-D__OPTIMIZE__` and 4.2.1 the checked calls are made and right.

Faults found on the way: `(__extension__ (...))` was read as a cast and its value lost (`tests/hip/extparen.c`); glibc defines `__extension__` away without `__GNUC__`, which had hidden it. Plain C99 `inline` definitions in a header were exported from every file (`tests/hip/linkage.sh`).
