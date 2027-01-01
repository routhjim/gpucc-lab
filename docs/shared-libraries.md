# Shared libraries

`-fPIC` (`-fpic`), `-shared`, visibility. Test: `tests/hip/pic.sh`.

**Addresses.** What another file defines was always reached through the global offset table, and calls always go through the procedure linkage table. With `-fPIC` that also holds for variables and functions this file defines and others can see:
the program may have its own definition, or hold the variable itself (a copy relocation). `static` and hidden names are reached directly. One function decides: `sym_via_got()` in `src/gpu_types.cuh`. Values of `const` variables that
may be replaced are not folded, functions that may be replaced are not inlined. Tables of pointers lie in `.data`, jump tables hold distances, so a library has no relocations in its code (`-Wl,-z,text` passes).

**Visibility.** `__attribute__((visibility("hidden")))` and the other three, on any declaration of the name; `#pragma GCC visibility push(..)` and `pop`; `-fvisibility=` for what the file defines and nothing else is said about.
`k_mark_vis` finds attributes and pragmas in the tokens, `k_apply_vis` gives each symbol its value, the ELF writer puts it into the symbol table. `pic.sh` compares every symbol of a file with gcc's.

**`.symver`** in file-scope `asm` is done on the finished object (`add_symvers` in `src/host_elf_merge.hpp`), since the assembler sees only the asm statements.

**Thread-local variables** (`__thread`, `_Thread_local`) lie in `.tdata` and `.tbss`. Their address is the distance from the thread pointer, loaded from the offset table (`initial-exec`), plus `fs:0` (`emit_sym_addr`). That is right in programs
and in libraries, and the linker makes a constant of the load in a program. A library loaded with `dlopen` can have little of it: the C library keeps about 1.6 KB for that (`DF_STATIC_TLS`); `-ftls-model=` is not looked at.

**`#pragma weak`**, with a target or without, and `__attribute__((ifunc("resolver")))` are done in `k_mark_vis` and as a kind of alias.

**Real projects** (own makefiles, `CC=gpucc`): zlib's default build with its shared library, bzip2's `Makefile-libbz2_so`, xz with libtool (19 of 19 tests). xz needs `CC="gpucc -D__GNUC__=4 -D__GNUC_MINOR__=8"`: autoconf and libtool
ask for `__GNUC__`, which gpucc does not define by itself, and without it libtool passes no `-fPIC`. `-v`, `--version`, `-dumpversion` and `-dumpmachine` answer configure scripts.
