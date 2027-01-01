# Shared libraries

`-fPIC` (`-fpic`), `-shared`, visibility. Test: `tests/hip/pic.sh`.

**Addresses.** What another file defines was always reached through the global offset table, and calls always go through the procedure linkage table. With `-fPIC` that also holds for variables and functions this file defines and others can see:
the program may have its own definition, or hold the variable itself (a copy relocation). `static` and hidden names are reached directly. One function decides: `sym_via_got()` in `src/gpu_types.cuh`. Values of `const` variables that
may be replaced are not folded, functions that may be replaced are not inlined. Tables of pointers lie in `.data`, jump tables hold distances, so a library has no relocations in its code (`-Wl,-z,text` passes).

**Visibility.** `__attribute__((visibility("hidden")))` and the other three, on any declaration of the name; `#pragma GCC visibility push(..)` and `pop`; `-fvisibility=` for what the file defines and nothing else is said about.
`k_mark_vis` finds attributes and pragmas in the tokens, `k_apply_vis` gives each symbol its value, the ELF writer puts it into the symbol table. `pic.sh` compares every symbol of a file with gcc's.

**`.symver`** in file-scope `asm` is done on the finished object (`add_symvers` in `src/host_elf_merge.hpp`), since the assembler sees only the asm statements.

**Not done:** thread-local variables are refused, in programs too. `-fPIC` does not change code for an executable that uses variables of a library: that was always position-independent.

**Real projects** (own makefiles, `CC=gpucc`): zlib's default build with its shared library, bzip2's `Makefile-libbz2_so`, xz with libtool (19 of 19 tests). xz needs `CC="gpucc -D__GNUC__=4 -D__GNUC_MINOR__=8"`: autoconf and libtool
ask for `__GNUC__`, which gpucc does not define by itself, and without it libtool passes no `-fPIC`. `-v`, `--version`, `-dumpversion` and `-dumpmachine` answer configure scripts.
