# 32-bit pointers inside data structures

A program made of many small linked nodes spends its time waiting for memory. Half of each node is often
the upper halves of pointers. With a mark on a pointer member, gpucc stores that pointer in 4 bytes:

    #include "gpucc_ptr32.h"
    struct node { struct node * GPUCC_PTR32 next; int key; };       /* 8 bytes instead of 16 */

    gpucc -O2 -fptr32 prog.c -o prog

`GPUCC_PTR32` is `__attribute__((gpucc_ptr32))` under gpucc and nothing under any other compiler. Nothing
else in the program changes: `p->next->key`, `p->next = q`, `&p->next`, `p->next++` are written as before.

- **Encoding**: the address itself, in 32 bits. Reading is one 4-byte load (the processor clears the upper
  half); there is no base and no shift. NULL is 0.
- **Memory**: the pointed-to objects must lie below 4 GB. `-fptr32` links `libgpucc_ptr32.a`
  (`runtime/gpucc_ptr32.c`, built by `runtime/build.sh`), which replaces `malloc` and its relatives in that
  program by an allocator that works below 4 GB and puts no header in front of a block.
- **Test**: storing a pointer that does not fit stops the program:
  `gpucc_ptr32: a pointer above 4 GB was stored in a 32-bit pointer (at code address 0x...)`, then
  `abort()`. `addr2line` or a debugger turns the code address into a function. It is never cut off silently.
  `-fno-ptr32-check` leaves the test out; a pointer that does not fit is then cut off.

## What is defined

The mark stands directly after the `*` it applies to (`T * GPUCC_PTR32 name`). It makes a type of its own:
a pointer of size 4 and alignment 4. Only objects in memory have it. The value read from one is an ordinary
`T *`.

| form | meaning |
|---|---|
| member, array of marked pointers, member of a union, nested struct, through a `typedef` (`typedef T * GPUCC_PTR32 ref;`) | 4 bytes each |
| `sizeof`, `_Alignof`, `offsetof` | 4, 4, and the packed offsets |
| read, `->`, `*`, `[]`, comparison, `!`, `? :`, conversion to `void *` or an integer | as for `T *` |
| `=`, `+=`, `-=`, `++`, `--`, local initializer, compound literal | computed in 64 bits, tested, stored in 4 bytes; the value of the expression is the full pointer |
| struct copy, by-value argument and result | plain bytes; the ABI is that of a struct with an `unsigned int` there |
| static pointer or static array with the mark | 4 bytes, starts as null |
| automatic variable, parameter, return type, `va_arg`, `typeof(p->next) x` | the mark is dropped, 8 bytes. (Local *arrays* keep it.) |
| `_Generic(p->next, T *: ...)` | selects `T *` |
| `&p->next` | type `T * GPUCC_PTR32 *`: a parameter must be declared so |
| function pointer member | works, but the code of a normal (position-independent) program lies above 4 GB, so storing one stops the program unless it is linked `-no-pie` |

Compile errors:

- the mark anywhere but directly after a `*` (on an `int`, after the name, on a pointer hidden in a typedef,
  behind `const`);
- a static initializer other than null: the address is only known when the program is loaded;
- `T * GPUCC_PTR32 *` where `T **` is wanted, or the other way round (assignment, argument, `return`, cast, static
  initializer). Only a detour through `void *` or an integer hides this from the compiler.

Not seen by the compiler: a static table `T **tab[] = {marked_array, ...}` (three levels) is not refused.

The test is one compare and a branch that is never taken, with `ud2` behind it. It is left out when the value
was just read from a marked pointer (`p->next = q->next`) and for null.

## Limits

- 4 GB minus the first 512 MB for everything the marked pointers can reach. Requests over 16 KB that no longer
  fit are placed above 4 GB (they may be data no marked pointer refers to); smaller ones then get NULL.
- Pointers to the stack, to memory from `mmap`, and to static data of a position-independent program do not
  fit. The test finds them when the program runs, not when it is compiled.
- The allocator has one lock and no per-thread caches. A program that allocates from many threads at once
  will be slower than with the C library's.
- Marked structures are laid out differently for code compiled by another compiler. All files that share them
  must be compiled by gpucc.
- A structure whose size matters (rounding an address down to a power of two, as `voronoi` does) can break when
  it shrinks. In `voronoi` the integer beside the pointers had to become 32 bits too.
- Without `gpucc_ptr32.h` (attribute written by hand) and without `-fptr32`, a failed test is a bare illegal
  instruction. With the header, leaving out `-fptr32` is a link error.

## Measurements

Ryzen 9 8945HX, gcc 16.2.1, 2026-12-31. The Olden programs, chosen because they are linked structures and little else. The
marked version differs from the original only in the marks (and, in `voronoi`, one `long` made 32 bits). User-mode
cycles in billions, minimum of 5 runs, one link each; fills of the L1 cache, fills from memory, in millions; peak memory.

| program | gcc -O3 | gpucc | gpucc + library only | gpucc marked | marked, no test | marked / gpucc | marked / gcc | time s, gpucc -> marked | L1 fills | from memory | peak MB |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|
| health | 6.28 | 7.53 | 6.96 | 4.78 | 4.86 | 0.63 | 0.76 | 1.88 -> 1.17 | 175 -> 95 | 47 -> 20 | 474 -> 241 |
| bisort | 5.46 | 7.43 | 7.16 | 5.30 | 5.31 | 0.71 | 0.97 | 1.50 -> 1.03 | 66 -> 57 | 11 -> 2 | 66 -> 34 |
| voronoi | 3.49 | 4.70 | 4.07 | 3.84 | 3.82 | 0.82 | 1.10 | 1.24 -> 0.85 | 55 -> 21 | 2.4 -> 0.5 | 818 -> 226 |
| perimeter | 1.43 | 1.91 | 1.68 | 1.57 | 1.62 | 0.82 | 1.10 | 0.53 -> 0.40 | 15 -> 7 | 7.0 -> 2.8 | 343 -> 173 |
| mst | 2.76 | 3.93 | 3.92 | 3.52 | 3.54 | 0.90 | 1.28 | 0.99 -> 0.85 | 98 -> 76 | 33 -> 24 | 400 -> 262 |
| tsp | 3.04 | 4.68 | 5.37 | 4.38 | 4.37 | 0.94 | 1.44 | 0.94 -> 0.87 | 40 -> 30 | 4.2 -> 2.7 | 130 -> 98 |
| treeadd | 8.93 | 20.59 | 20.25 | 19.68 | 19.66 | 0.96 | 2.20 | 4.18 -> 3.90 | 856 -> 428 | 9 -> 3 | 514 -> 258 |
| em3d | 3.33 | 5.83 | 5.83 | (3.35) | 5.79 | 0.99 without the test | 1.74 | see below | 26 -> 20 | 0.6 -> 0.3 | 96 -> 68 |
| bh | 4.32 | 10.59 | 10.68 | 10.64 | 10.66 | 1.00 | 2.46 | 2.02 -> 2.07 | 53 -> 58 | 0.6 -> 0.9 | 10 -> 9 |
| power | 1.65 | 4.34 | 4.34 | 4.34 | 4.34 | 1.00 | 2.63 | 0.85 -> 0.85 | 1 -> 1 | 0 | 3 -> 3 |

- "library only": ordinary pointers, linked with `-fptr32`. The allocator without block headers gives most of the gain in `voronoi`
  and `perimeter`; in the others the smaller pointers do.
- `em3d`: 3.35 with the test and 5.79 without it, although the function with the hot loop is the same machine code in both. Exchanging
  the object file that builds the graph moves the program from one speed to the other. The cause was not found, so the 3.35 is not
  counted as a gain of the marks.
- Cost of the test: under 3% in cycles either way in every other program, which is the noise of these runs; about 1 to 8% more instructions.
- Cycles of a program that waits for memory vary by 5 to 10% between runs; `bh`, `power`, `treeadd` and `tsp` should be read as "no or little gain".

The two encodings, sources edited by hand (`unsigned` members and casts), same allocator, tested stores:

| program | gcc original | gcc plain | gcc scaled by 8 | gpucc original | gpucc plain | gpucc scaled by 8 |
|---|---:|---:|---:|---:|---:|---:|
| health | 6.10 | 3.69 | 3.99 | 7.51 | 4.76 | 5.02 |
| bisort | 5.38 | 4.71 | 4.44 | 7.31 | 5.89 | 7.21 |
| voronoi | 3.39 | 2.79 | 2.89 | 4.54 | 4.16 | 4.32 |
| perimeter | 1.42 | 1.09 | 1.12 | 1.89 | 1.78 | 1.77 |
| mst | 2.88 | 2.63 | 5.52 | 3.85 | 3.53 | 6.48 |
| tsp | 3.14 | 2.66 | 2.78 | 4.73 | 4.48 | 4.44 |
| treeadd | 8.81 | 7.22 | 5.82 | 20.45 | 19.61 | 19.63 |
| em3d | 3.34 | 3.28 | 3.77 | 5.83 | 5.26 | 5.81 |

## Why the plain form and not a scaled one

A scaled form (address divided by 8) reaches 32 GB. It was measured on the same programs, edited by hand, with
both compilers (second table). Only `treeadd` with gcc is clearly faster with it, `mst` is far slower; it needs a shift for every use,
and it cannot hold a pointer to anything that is not 8-byte aligned: `health` (list heads inside a structure) and
`mst` (12-byte nodes) needed extra alignment, which gives part of the gain back. It is worth adding only for a
program that needs more than 3.5 GB of marked nodes.

## Tests

`tests/hip/ptr32.c` (every form), `tests/hip/ptr32.sh` (options, refused uses, the test at run time, link
error) and `tests/hip/fuzz_ptr32.py` (random structures against gcc with `unsigned` members). All three are part of
`tests/hip/regress.sh`.

## Finding the members automatically (not built)

The compiler would have to prove, for the whole program, that every pointer stored in a member comes from an allocation it can redirect
(or from another such member); that the structure is never seen by code it does not compile (library calls, files, `memcpy` with a
constant size, other compilers); that nobody depends on its size, offsets or on `T **` into it; and that the data stays under
the limit. That needs whole-program information, which gpucc does not have: it compiles files separately.
A smaller step is a report: list the structures whose size is mostly pointers, with the size they would have, and leave the mark
to the programmer. The test on every store then catches a wrong guess while the program runs.
