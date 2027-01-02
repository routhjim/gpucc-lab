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
| 4.3 | `__builtin_va_arg_pack`, `__builtin_va_arg_pack_len` | glibc's `_FORTIFY_SOURCE` from `__GNUC__` 4.3 on |
| 4.7 | `__builtin_shuffle` | code with vector types |
| 4.8 | `__builtin_LINE`, `_FILE`, `_FUNCTION`, `__builtin_cpu_init`, `_supports`, `_is` | run-time choice of code |
| 5, 10 | `__has_attribute`, `__has_builtin` (not defined, so `#ifdef` says no) | many headers, with a fallback |
| 5, 11, 12 | `__builtin_addc`, `__builtin_clear_padding`, `__builtin_shufflevector` | |

So 4.2.1, the number clang gives too, is the highest gpucc can honour. `__OPTIMIZE__` is defined with `-O1` and up (`__OPTIMIZE_SIZE__` too with `-Os`) where the command has `-D_FORTIFY_SOURCE=`, not otherwise, and not for kernel code (its compile-time assertions would call functions that do not exist). Defined always, over 174 programs: 101 change, instructions +0.05%, cycles +0.15% (string and hash loops +2 to +4%), so it is no gain as it stands. glibc then gives `bsearch`, `tolower`, `toupper`, `atoi`, `atof`, `getc_unlocked`, `putchar_unlocked`, `htonl` in line, and `_FORTIFY_SOURCE` works: the checked calls are made and right, but `__builtin_object_size` says "unknown" everywhere, so only the `printf` family is really checked.

Faults found on the way: `(__extension__ (...))` was read as a cast and its value lost (`tests/hip/extparen.c`); glibc defines `__extension__` away without `__GNUC__`, which had hidden it. Plain C99 `inline` definitions in a header were exported from every file (`tests/hip/linkage.sh`).

Repaired on 2027-01-01 (`tests/hip/gnuhdr.c`, `weakref.c`, `choose.c`, `labeltab.py`):

- Operands of asm statements in XMM registers (`"x"`, `"v"`, `"Y.."`; `sqrtsd`, `cvtsd2si`, `minsd` in headers): they got general registers and the assembler refused the statement. A float or double as an operand in a general register had the wrong bits.
  x87 operands (`"t"`, `"u"`, `"f"`) were ignored without a word, now an error; vectors of 16 bytes as operands are refused.
- `weakref("name")`: the alias stayed an undefined name.
- `goto *tab[i]`: see `docs/computed-goto.md`.

Left, in the order of use as far as it is known:

1. Functions with an asm statement are optimised since 2027-01-01 (hosted code; `GPUCC_FE_OFF=4096` switches it off; test `tests/hip/asmopt.c`): the front end
   writes down which registers the statement reads and writes (`IR_ASM_KNOWN` in `src/common.cuh`), and the passes treat it as a call with registers of its own,
   or, if it has no operand in memory, is not volatile and has no "memory" clobber, as an operation on registers. Small helpers with such a statement are put into
   their callers. Still left alone, with the whole function: `asm goto`, statements that name or are given `rsp`, `rbp`, `rbx`, `r12` to `r15`, and texts with pushes,
   calls, named labels or directives. An empty statement with operands now computes them (before, `asm("" : : "r"(f()))` did not call `f`).
   Of the 174 programs one (zstd) has such functions, and none of them is hot; this is for headers and projects, not for the set.
2. `vector_size` types with a scalar operand or a shift (`v * 2`, `v << 3`) are refused.
3. An undefined weak symbol in a file that also has real asm statements comes out strong: the part that goes through `as` names it without `.weak` (`MiniAliasDesc` in `src/host_asm_emit.hpp` would be the place).
4. `__builtin_object_size` for local and global arrays; `__builtin_addc`, `__builtin_cpu_supports`, `__builtin_setjmp`.
5. x264, oggenc, mafft and spiff with their own makefiles were not built.
6. Lua against gcc -O3 (`fib(32)`): instructions 1.28, cycles 1.17 with computed goto. Two things are known, neither begun: most handlers jump to
   the shared dispatcher, whose four instructions could be copied to the jump when the code is laid out (about -2%); and values of a handler
   such as `ra` go through the frame, because a register is given out for the whole function (`docs/computed-goto.md`).
7. zstd decompression (+48% instructions, +45% cycles against gcc -O3): not begun. The places are `ZSTD_decompressSequences_body`,
   `ZSTD_execSequence` and the Huffman loops.
