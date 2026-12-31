# 32-bit pointers inside data structures

A program made of many small linked nodes spends its time waiting for memory. Half of each node is often
the upper halves of pointers. A marked pointer member is stored in 4 bytes:

    #include "gpucc_ptr32.h"
    struct node { struct node * GPUCC_PTR32 next; int key; };       /* 8 bytes instead of 16 */

**State: a mechanism and a test hook.** The compiler is meant to choose the structures itself; that selection is not built
(last section). A program without marks compiles and links exactly as before: same code, no library, ordinary `malloc`.

`GPUCC_PTR32` is `__attribute__((gpucc_ptr32))` under gpucc and nothing under any other compiler. Include the header
in every file that uses the mark: it is also what makes the library link and files of different kinds not link.

| option | stored value | reach |
|---|---|---|
| `-fptr32=34g`, `-fptr32`, default | below 2^31 the address; from there on address / 16, a window at 32..64 GB | 1.5 GB + 32 GB |
| `-fptr32=10g` | below 2^31 the address; from there on address / 4, a window at 8..16 GB | 1.5 GB + 8 GB |
| `-fptr32=4g` | the address | 3.5 GB |
| `-fno-ptr32` | the mark means nothing: ordinary 64-bit pointers, no library | all |

- **Each address has one stored form**, so equal pointers have equal bits; NULL is 0. Nothing already stored changes when the
  overflow window comes into use.
- **Memory**: gpucc links `libgpucc_ptr32_<form>.a` (`runtime/gpucc_ptr32.c`, built by `build-hip.sh`) when an object it links includes
  the header. The library replaces `malloc` and its relatives for the whole program: the low area first, the window when that is
  full, no header in front of a block. With another linker driver, name the library; without it there is a link error.
- **Reading** costs a test of the sign bit and a branch that is not taken while data is in the low area (the shift stands out of line).
- **Storing** a pointer that has no stored form stops the program with a message that gives the pointer, the code address, the cause (area
  full, stack, static data, shared library, memory not from `malloc`, middle of a block in the window) and the way out.
  `-fno-ptr32-check` leaves the test out; the pointer is then silently cut off.
- **Middle of a block**: in the window only multiples of 16 (`34g`) or 4 (`10g`) can be stored. A structure with a marked pointer is
  aligned to 4, so with `10g` every pointer to one fits. With `34g` a program that points into arrays of 12-byte nodes, or
  to a small structure inside another, stops once it uses more than 1.5 GB: of `health`, `bisort` and `mst` only `bisort` goes on.
- **Files do not mix**: objects compiled for different forms, with `-fno-ptr32`, or by another compiler (all including the
  header) are refused by gpucc's link step and by the linker itself.
- **Warnings** when a marked pointer is given the address of a local variable (never fits) or of a static object, string or function
  (fits only with `-no-pie`).
- `GPUCC_PTR32_STATS=1` in the environment prints at exit the peak use of both areas and of memory outside them.
  `GPUCC_PTR32_LOW_MB=<n>` makes the low area n MB (0: none), to test the overflow without using gigabytes.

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

The test is left out when the value was just read from a marked pointer (`p->next = q->next`: the stored form is copied)
and for null.

## Limits

- The reach in the table above. What happens at it: a request over 16 KB is placed elsewhere (it may be data no marked pointer refers
  to; storing its address in one stops the program), a smaller one gets NULL.
- Pointers to the stack, to memory from `mmap`, and to static data of a position-independent program do not fit.
- The allocator has one lock and no per-thread caches. Pairs of malloc and free, ns per pair, glibc against this one: 5.0 and 6.7
  with one thread, 5.3 and 18 with two, 5.7 and 53 with four, 7.7 and 121 with eight.
- A structure whose size matters (rounding an address down to a power of two, as `voronoi` does) can break when
  it shrinks. In `voronoi` the integer beside the pointers had to become 32 bits too.
- With the attribute written by hand, without the header, neither the library nor the mixing check is there: a failed test is then a bare
  illegal instruction.

## Measurements

The tables were measured with the plain form (`-fptr32=4g`).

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

- "library only": ordinary pointers, linked with the library. The allocator without block headers gives most of the gain in `voronoi`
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

Cost of the overflow forms, user-mode cycles in billions, minimum of 2 runs (outputs all right). The last two columns have the low
area set to 0 MB, so that all data lies in the window:

| program | 4g | 34g | 10g | 10g, all in the window | 34g, all in the window |
|---|---:|---:|---:|---:|---:|
| health | 5.01 | 5.16 | 5.17 | 5.58 | stops |
| bisort | 6.62 | 6.89 | 6.89 | 7.72 | 7.70 |
| mst | 3.73 | 3.98 | 3.91 | 5.94 | stops |

Decoding with a branch that is taken in the usual case, instead of one that is not, cost 11% on `health` and 21% on `mst`; a conditional
move 6 to 11% on all three.

## Why not one scaled form

A scaled form (address divided by 8) reaches 32 GB. It was measured on the same programs, edited by hand, with
both compilers (second table). Only `treeadd` with gcc is clearly faster with it, `mst` is far slower; it needs a shift for every use,
and it cannot hold a pointer to anything that is not 8-byte aligned: `health` (list heads inside a structure) and
`mst` (12-byte nodes) needed extra alignment, which gives part of the gain back. It is worth adding only for a
program that needs more than 3.5 GB of marked nodes.

## Choosing the structures automatically (not built): what it would find

Rules tried with a script over the syntax trees of whole programs: every use of the structure is in code compiled together; not cast to or from
another type, not in a union, no static initializer with an address, not passed to an unknown function, no requested packing or alignment;
allocated on the heap; pointers at least a quarter of it; smaller afterwards. A field whose address is taken keeps 8 bytes.

| program | structures with pointers | taken | taken without having to follow a `void *` | of these defined in a .c file |
|---|---:|---:|---:|---:|
| Olden, 10 programs | 32 | 18 | 16 | 0 |
| zlib | 8 | 0 | 0 | 0 |
| Lua | 46 | 4 | 0 | 0 |
| zstd | 45 | 0 | 0 | 0 |
| mbedTLS | 53 | 2 | 2 | 0 |
| SQLite and its shell | 225 | 35 | 1 | 1 |
| xz | 35 | 2 | 0 | 0 |
| x264 | 55 | 5 | 3 | 2 |
| Rodinia, C programs (12 of 110 files not parsed) | 26 | 0 | 0 | 0 |

In Olden the rules take the nodes of `bisort`, `em3d`, `health`, `mst`, `perimeter`, `treeadd` and `tsp`, and part of `voronoi`; all are defined in
headers, so only a compiler that sees the whole program at once can take them. In the other programs nothing that is taken is
known to be hot; Lua's and SQLite's central structures are unions or are cast between types.

## Tests

`tests/hip/ptr32.c` (every form of use), `tests/hip/ptr32.sh` (options, overflow, refused uses, warnings, the test at run time and its
messages, linking) and `tests/hip/fuzz_ptr32.py` (random structures against gcc with `unsigned` members, for each form). All three are part of
`tests/hip/regress.sh`.
