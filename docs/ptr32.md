# Small pointers: 4 bytes instead of 8, chosen by the compiler

A program made of many small linked nodes spends its time waiting for memory, and half of each node is often the
upper halves of pointers. gpucc can store the pointers inside such structures in 4 bytes. The program is not changed
and nothing is marked in it:

    gpucc *.c -o prog                     # all files of the program in one invocation
    gpucc -fptr32-report *.c -o prog      # also says for every structure: taken, or why not

**On by default** for an invocation that sees the whole program. `-fno-ptr32` or `GPUCC_PTR32=0` turn it off, and so does `-fno-strict-aliasing`.
Nothing is chosen at `-O0` (unless `-fptr32` is given), with `-c`, or with object files among the inputs. The analysis costs compile time where it runs (SQLite with its shell
0.65 -> 1.16 s, Lua 0.41 -> 0.55 s); a faster one is in work.

A program in which nothing is taken compiles and links exactly as without the option.

## How a structure is chosen (`src/ptr32_select.hpp`)

Host code reads the preprocessed text of all files (a C parser with types), decides, and puts an internal attribute
(`gpucc_ptr32`) behind the `*` of the members it takes. The code generator does the rest.

**It must be safe.** Nothing needs to be known about where a pointer comes from: every pointer can be stored (next section). What must be
certain is that nobody else sees the layout. A structure is refused when

- a pointer to it is cast to or from another type (except structures with a common beginning, below), or passed to a function that is not in the program
  (except `malloc` and relatives, `free`, `memset` with 0, `memcpy` between two of its kind, `qsort`, `printf`), or in a variable argument list
  as anything but a `void *`;
- its bytes are looked at through a `void *` or `char *`, however many variables, parameters and members lie between;
- it is in a union, packed, aligned by request, has a volatile pointer or an atomic member, or is defined inside another structure;
- its size is shown: printed, compared with a constant, used as a subscript, or passed out of the program. Sizes are followed through variables, members,
  parameters and results; as an amount of memory they are harmless, the compiler computes them anew;
- its address is computed with as an integer that becomes a pointer again (followed the same way), its alignment is asked for, or an offset in it is written by hand or shown. `offsetof`
  as a size of memory, to get from a member to its structure, or to the bytes behind the last member is fine;
- it is made from memory that is also used as another type;
- a `char *` or `void *` to it is stepped by a number of bytes that is not made of `sizeof` (an element size in a variable or argument is followed back to where it comes from);
- the address of one plain member is stepped to its neighbours (`int *k = &p->key; k[4]`). Outside of C, and followed through the variables of one function only;
- two files define it differently, or declare a function or variable with it differently;
- a structure it is part of is refused.

**Members, arrays and pointers to pointers.** Every place in memory that holds a pointer (a member, an element of an array, a static variable) belongs to a class: all places that a
`T **` of the program can point to are one. `q = &p->next`, `*q = x`, `a[i]`, passing `T **` to a function and `realloc` of an array join classes. A class is stored in 4 bytes as a
whole or not at all; so arrays of pointers on the heap shrink too, and a member whose address is taken can still be small. A class stays wide when

- the address of a local pointer variable is in it (`T *l; T **q = &l;`), since variables are always 8 bytes;
- a static initializer gives one of its places an address, or the address of a local variable is stored in one directly;
- a pointer to such an array comes out of memory that is also used as something else (copied byte by byte, by `memcpy` to another type, through a union or another structure): what it leads to is unknown;
- it is reached by code that is not in the program, `main`'s arguments included, or read as another type, or in a union or a structure that is not taken;
- it is sorted, filled or copied (`qsort`, `memset`, `memcpy`) by a size that is not written with `sizeof` of such a pointer, or `sizeof(void *)` may stand for it: a number like 8 would run
  over an array of half the size.

Nothing is taken at all when some text is not understood (inline assembly, `__thread`, `_Generic`, vector types, atomics), with
`-fno-strict-aliasing`, with object files, archives or libraries other than `-lm`, or when the program has its own `malloc`.

Values of type `void *` and `char *` are followed from where they are made to where they are used, in the direction they go. What reaches a place, what comes out of it as which
type and whether its bytes are looked at decide. Memory written as one structure and read as another is outside of C; the optimizer relies on the same rule, which is why
`-fno-strict-aliasing` turns this off. The selection uses it for one thing: a `void *` member that holds many kinds of things (a list of anything, a tagged value). What was stored there as
one structure is not taken to be read as another one that the program makes itself (`sizeof` or a variable) and that has a source of its own there; along variables, parameters and results it still is, and refused.

**The program's own allocation functions** are found in a first run over the program: functions whose result is new memory, null or the block they were given, and which do not look into
that block, also through other such functions and through function pointers (`void *(*alloc)(void *ud, void *p, size_t old, size_t new)`). In the second run each call of one is memory
of its own, as with `malloc`; otherwise all structures of a program with an `xmalloc` would seem to share memory with its strings.

**Calls through pointers** reach the functions of that type whose address is taken. A cast between function types, or by way of a `void *`, makes the two types one.

**Structures with a common beginning** (`struct object` and what extends it): a cast between them, or a union of them that is only used through pointers, makes them a family. The members
that are the same from the start on are stored alike in all of them. Without a union nothing behind the beginning may look alike either; without any common beginning a cast refuses.

**Unions.** A pointer and a number in one union are a cast between them: the address is followed as a number. Tagged values keep working.

**Totals.** Sizes that are added to and taken from a member or static variable (`total += n`) are memory statistics: they may be printed, compared and passed on, and **a program that prints
such a total prints a smaller number than with gcc** (Lua's `collectgarbage("count")`), as it would with another allocator or on another machine. A total that is an offset, a subscript, taken modulo
something, or whose bytes are used (a file header) refuses, and so does a size in any other computation (`h * 31 + size`).

If the compiler refuses the edited text after all, the program is compiled again without small pointers.

**How it is read.** The files are read side by side on CPU threads, each into a graph of its own (structures, values, sizes, calls); a file over 400 KB of preprocessed text is read in up to
eight shares, each with all declarations and a part of the function bodies. The graphs are then joined by name, always in the same order, so the choice does not depend on the number of
processors or on timing. `GPUCC_PTR32_SPLIT=<n>` reads every file in n shares (for tests).
It runs beside the other passes over the preprocessed text (GPU offload, loop vectoriser), which are text in, text out: where nothing is taken, what they made of the original text stands; else
they run again on the edited text. The result is the same as one after the other.

**It must pay.** The structure is allocated on the heap, more than a quarter of it is pointers that can shrink, it gets smaller, and the
program has linked data (a taken structure that leads to itself). A structure that is safe but does not pay is still laid out anew when it holds pointers of a class that a taken one needs.

## How a pointer is stored

| stored value v | pointer |
|---|---|
| below 2^31 | v: memory below 2 GB, which is used first (1.5 GB) |
| 2^31 to 0xFC000000 | v x 16: a window of 30 GB from 32 GB on (or v x 4: 7.5 GB from 8 GB on) |
| from 0xFC000000 on | entry number v of a table of full addresses, which stands at address v x 8 |

- Each address has one stored form, so equal pointers have equal bits; NULL is 0. Nothing stored changes when more memory comes into use.
- Reading is a load, a test of the sign bit and a jump that is not taken while data lies low; storing is a comparison and such a jump. Both are single operations to the
  optimizer (`IR_P32_DEC`, `IR_P32_ENC`), without control flow, so loops and addresses are optimized as with ordinary pointers; what the jumps lead to stands in stubs behind the
  function (`ir_p32_stub`). Copying from member to member copies the stored form.
- The units are 4 bytes when the program has pointers into the middle of blocks (arrays of nodes, a structure inside another), else 16.
- A pointer with neither form (stack, `mmap`, memory past the window, the middle of a block that is no multiple of the unit) gets a number from the
  run-time library. An address has one number for good. **The limit is that table: 67 million different such addresses;
  then the program stops with a message.** Its entries are never freed.
- The library (`runtime/gpucc_ptr32.c`, built by `build-hip.sh`) replaces `malloc` and its relatives in that program. There is no header in front of a block, which saves
  memory of its own. When the window is full, memory comes from anywhere and its pointers are numbered. The program is linked with `-no-pie`, so that static data lies low.
- `GPUCC_PTR32_STATS=1` in the environment prints at exit how much of each area was used and how many pointers were numbered.
  `GPUCC_PTR32_LOW_MB=<n>` makes the low area n MB (0: none): tests the rest without using gigabytes.

## The allocator

glibc's `malloc` cannot be kept: its smallest block is 32 bytes, so a node of 12 bytes takes as much as one of 24, and the gain is gone in most programs. The library's own:
blocks without headers, 16 bytes apart; per thread and size two lists of free blocks and a piece of memory to cut new ones from, exchanged with a shared store in batches;
areas grown past 4 MB ask for huge pages, which removes most page walks. ns per malloc and free, glibc / this one, on 8 cores:

| threads | each frees its own | handed to another thread to free |
|---:|---|---|
| 1 | 5.2 / 3.2 | 16 / 4.4 |
| 2 | 6.3 / 5.3 | 131 / 7.4 |
| 4 | 6.5 / 5.4 | 92 / 18 |
| 8 | 9.6 / 7.4 | 110 / 33 |

Memory of a size class stays with that size; large blocks are returned to the system from 1 MB on.

## Limits

- Small pointers trust the program where C is clear: a structure read as an unrelated one after it was kept in a `void *` member, or arithmetic from one member to another in another
  function, is not noticed. `-fno-ptr32` is the way out, as `-fno-strict-aliasing` is.
- A program that calls `dlopen` is left alone, so a Lua built with loadable modules is.
- One invocation must see the whole program. Make-style builds get nothing yet.
- A loop that does nothing but follow a list that lies wholly in the L1 cache takes 0.45 cycles more per node (+11%), for the jump that is not taken.
- Compile time: SQLite with its shell 0.673 -> 0.680 s, Lua (33 files) 0.432 -> 0.453 s (fastest of 7, on a busy machine, without the wait for the GPU). `tests/hip/compile_time.py` is part of `regress.sh` and fails when the
  analysis needs more than 110 ms of CPU time per MB of preprocessed text (76 now).
- More than 96 files in one invocation are compiled in several waves: nothing is taken then (mbedTLS has 97).

## Measurements

Unmodified Olden sources, one invocation, no language model, Ryzen 9 8945HX, 2026-12-31. User-mode cycles in billions, minimum of 3 runs, other jobs running:

| program | -fno-ptr32 | default | change | peak MB | taken |
|---|---:|---:|---:|---|---|
| health | 7.19 | 4.09 | -43% | 474 -> 249 | List, Patient |
| voronoi | 4.74 | 3.53 | -26% | 818 -> 423 | VERTEX, EDGE_STACK |
| bisort | 7.14 | 5.74 | -20% | 66 -> 36 | node |
| perimeter | 1.86 | 1.64 | -12% | 343 -> 174 | quad_struct |
| tsp | 4.65 | 4.04 | -13% | 130 -> 101 | tree |
| mst | 4.41 | 3.74 | -15% | 400 -> 202 | hash, hash_entry, vert_st, graph_st, the hash arrays |
| treeadd | 12.04 | 10.97 | -9% | 514 -> 260 | tree |
| em3d | 5.95 | 5.95 | 0 | 96 -> 70 | node_t, graph_t, table_t, all arrays of pointers |

In `bh` nothing is taken (its nodes are cast between types); `power` (3.94 and 3.93) has too little data to matter. With small inputs nothing changes (runs of a few milliseconds), except
`health` with 10 MB of data: 4.75 and 2.84.

### Lua 5.4.7

The unmodified interpreter, one invocation. Taken: Table 56 -> 32 bytes, LClosure 40 -> 20, CClosure 48 -> 32, Proto 128 -> 84, Udata, GCObject, stringtable, global_State. The test suite of Lua 5.4.7
(`all.lua` with `_U=true`) passes, also with 1 MB and 4 MB of low memory. Million cycles, minimum of 5 (the first two) or 3 runs:

| script | gcc -O3 | -fno-ptr32 | default | against -fno-ptr32 |
|---|---:|---:|---:|---:|
| objects linked by tables (200000, 3 rounds) | 689 | 905 | 401 | -56% |
| closures (200000, 3 rounds) | 259 | 318 | 240 | -25% |
| binary trees (depth 16) | 112 | 140 | 126 | -10% |
| `fib(30)`, no data to speak of | 156 | 228 | 191 | -16% (placement of code, not memory) |

The machine was busy with other work: single runs of the first two vary by up to a factor of two, the medians of five runs give -57% and -20%.

### Other programs

The selection was run over the C programs of the LLVM test-suite that could be preprocessed (2172 programs besides Olden; 1910 have nothing to take, 231 are not understood, mostly inline
assembly). Of 31 where it takes something, 22 give gcc's output with their real inputs, with data low and all in the window; none is wrong because of it; 9 could not be judged (gcc or plain gpucc does not
build or run them). Cycles of those that run long enough, billions, minimum of 3:

| program | -fno-ptr32 | default | change |
|---|---:|---:|---:|
| BitBench/five11 | 3.58 | 1.18 | -67% |
| Shootout/hash | 6.89 | 4.63 | -33% |
| McCat/01-qbsort | 0.113 | 0.081 | -28% |
| Ptrdist/ft | 0.377 | 0.288 | -24% |
| Ptrdist/bc | 0.670 | 0.532 | -21% |
| McGill/chomp | 1.98 | 1.70 | -14% |
| llubenchmark | 13.11 | 12.30 | -6% |
| McCat/08-main | 0.095 | 0.092 | -3% |
| Shootout/lists | 11.88 | 11.50 | -3% |
| Pathfinder, dijkstra, netbench-url, misr, richards | | | -2% to +1% |

### With the attribute put in by hand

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

## What other programs could gain

Rules like these, tried over the syntax trees of whole programs with a script (it did not follow groups of `void *`):

| program | structures with pointers | taken | taken without having to follow a `void *` | taken and defined in a .c file |
|---|---:|---:|---:|---:|
| Olden, 10 programs | 32 | 18 | 16 | 0 |
| zlib | 8 | 0 | 0 | 0 |
| Lua | 46 | 4 | 0 | 0 |
| zstd | 45 | 0 | 0 | 0 |
| mbedTLS | 53 | 2 | 2 | 0 |
| SQLite and its shell | 225 | 35 | 1 | 35 |
| xz | 35 | 2 | 0 | 0 |
| x264 | 55 | 5 | 3 | 3 |
| Rodinia, C programs (12 of 110 files not parsed) | 26 | 0 | 0 | 0 |

What Lua could gain at best, with the hot objects made small by hand in a scratch copy (header of all collectable objects, Table, closures, upvalues, Proto,
strings; `TValue` and `Node` hold a double and cannot shrink). gpucc, cycles in billions:

| workload | original | allocator only | small objects | change | peak MB |
|---|---:|---:|---:|---:|---|
| 1 M linked objects, random order | 5.53 | 4.73 | 3.99 | -28% | 247 -> 186 |
| binary tree kept alive | 1.35 | 1.51 | 1.19 | -12% | 90 -> 50 |
| 1 M closures, random order | 3.66 | 3.58 | 3.31 | -10% | 110 -> 80 |
| fib, small scripts | 0.57 | 0.57 | 0.57 | 0 | 2 |

Today all of these are refused: they are cast to a common header type and live in a union.

SQLite gains nothing: with Mem, VdbeOp, the page, cache and cursor structures and Vdbe made small by hand (100 members), an in-memory database of 97 MB with random lookups
and joins takes 6.30 instead of 6.04 billion cycles, a small one 0.31 instead of 0.30. Its data is pages of bytes, not nodes.

## Why not one scaled form

A scaled form (address divided by 8) reaches 32 GB. It was measured on the same programs, edited by hand, with
both compilers (second table). Only `treeadd` with gcc is clearly faster with it, `mst` is far slower; it needs a shift for every use,
and it cannot hold a pointer to anything that is not 8-byte aligned: `health` (list heads inside a structure) and
`mst` (12-byte nodes) needed extra alignment, which gives part of the gain back. It is worth adding only for a
program that needs more than 3.5 GB of marked nodes.

## The internal attribute (test hook)

`include/gpucc_ptr32.h` gives it the name `GPUCC_PTR32`; the tests use it to reach every form of use. `-fptr32=34g|10g|4g` chooses the units, or (`4g`) the
plain address with nothing else, which stops the program at a pointer that does not fit. Files compiled for different forms, with
`-fno-ptr32`, or by another compiler do not link when they include the header.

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
| function pointer member | works, but the code of a normal (position-independent) program lies above 4 GB: with `4g` storing one stops the program unless it is linked `-no-pie` |

Compile errors:

- the mark anywhere but directly after a `*` (on an `int`, after the name, on a pointer hidden in a typedef,
  behind `const`);
- a static initializer other than null: the address is only known when the program is loaded;
- `T * GPUCC_PTR32 *` where `T **` is wanted, or the other way round (assignment, argument, `return`, cast, static
  initializer). Only a detour through `void *` or an integer hides this from the compiler.

Not seen by the compiler: a static table `T **tab[] = {marked_array, ...}` (three levels) is not refused.

The test is left out when the value was just read from a marked pointer (`p->next = q->next`: the stored form is copied)
and for null.

## Tests

`tests/hip/ptr32_select.sh` (programs that must be taken, look-alikes that must not, each against gcc's output, with data low and all in the window),
`tests/hip/ptr32.c` and `ptr32.sh` (every form of use through the attribute, the limits of each range, linking), `tests/hip/fuzz_ptr32.py` (random
structures), `tests/hip/fuzz_ptr32_select.py` (random whole programs, some of which look at a layout in a roundabout way), `tests/hip/ptr32_malloc.c`
(the allocator with threads and `fork`). All are part of `tests/hip/regress.sh`.
