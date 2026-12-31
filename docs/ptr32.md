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
| member, array of marked pointers, member of a union, nested struct, bit of a `typedef` (`typedef T * GPUCC_PTR32 ref;`) | 4 bytes each |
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

@@TABLES@@

## Why the plain form and not a scaled one

A scaled form (address divided by 8) reaches 32 GB. It was measured on the same programs, edited by hand, with
both compilers (columns `plain` and `scaled` above). It is not faster anywhere it matters, it needs a shift for every use,
and it cannot hold a pointer to anything that is not 8-byte aligned: `health` (list heads inside a structure) and
`mst` (12-byte nodes) needed extra alignment, which gives part of the gain back. It is worth adding only for a
program that needs more than 3.5 GB of marked nodes.

## Tests

`tests/hip/ptr32.c` (every form), `tests/hip/ptr32.sh` (options, refused uses, the test at run time, link
error) and `tests/hip/fuzz_ptr32.py` (random structures against gcc with `unsigned` members). All three are part of
`tests/hip/regress.sh`.
