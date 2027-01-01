# The link step: whole-program work in make-style builds (design)

Status: design, nothing of it is built. Small pointers (docs/ptr32.md) need to see the whole program. `gpucc *.c -o prog` shows it; `make` with
`CC=gpucc` compiles file by file and links at the end, and gets nothing. This is how it could, without marks in the source and without changes to makefiles.

## What must hold

- **Every object is complete.** `gpucc -c` writes ordinary 64-bit code that any linker can use. If gcc, ld or another build system does the last link, if one object comes
  from another compiler or from assembler, if anything is missing or unclear: the program is the plain one and works. The link step only ever replaces a finished plain program by a better one.
- The same inputs give the same program, whatever the order in which parallel compiles finished.
- Work and memory grow with the amount of source, not with the square of the number of files.

## What the object carries: a recipe, not the text

`gpucc -c` adds one section, `.gpucc.recipe`, flagged `SHF_EXCLUDE`: `ar` and `strip` keep it, `ld` leaves it out of the program (tried with binutils: a program linked by gcc from such objects
has no trace of it). It holds the version of gpucc, the directory, the options that matter, the source file, and the list of files the compile read, each with its size and a 64-bit hash.

At the link gpucc reads those files again and compares the hashes. If all agree, preprocessing gives the same text as before, and the link step is the single invocation that gpucc already handles well.

The alternative is to store the preprocessed text, as link-time optimisation stores its intermediate code:

| | files | preprocessed | gcc's objects | text, deflate -1 |
|---|---:|---:|---:|---:|
| Lua | 34 | 1.90 MB | 0.54 MB | 0.45 MB (+85%) |
| SQLite and its shell | 2 | 3.27 MB | 1.91 MB | 0.82 MB (+43%) |
| zlib | 15 | 0.95 MB | 0.13 MB | 0.23 MB (+180%) |
| mbedTLS | 96 | 8.67 MB | 1.25 MB | 1.58 MB (+126%) |

| | recipe | text |
|---|---|---|
| size | about 50 bytes per file read: 1-10 KB per object | see above |
| time at `-c` | hashing what was read anyway | compressing, 4 ms per MB |
| source deleted or edited between compile and link | plain program | still works |
| a library given to somebody else | plain program for them | **contains its source code** |
| paths | the directory is in the object, as in debug information | none needed |

The recipe wins on size and because nobody ships source by accident. Generated sources that a makefile deletes are the one common loss; the text can be added later as a second form of the same section, on request.

A *summary* (structures and how they are used) would make the analysis at the link cheaper, but what is taken has to be compiled again, and that needs the source in any case. As a cache it can come later: the
analysis already reads files into separate graphs and joins them by name (`absorb` in src/ptr32_select.hpp); a summary is such a graph written down.

## What happens at the link

`gpucc a.o b.o libx.a -lm -o prog`:

1. **Link plainly, always.** The result is `prog`, finished and correct. The linker's trace names the archive members that went in.
2. **Is this the whole program?** Every object and member that went in has a recipe of this version of gpucc, the same target and code generation options, and the same rules as for one invocation (no `-shared`, `-r`,
   `-fno-strict-aliasing`, `dlopen`, own `malloc`; libraries: those of the C library). If not: done.
3. **Read and check** the sources (on several threads). A hash that differs: done.
4. **Preprocess on the GPU, then analyse** the text of all files, as now. Nothing taken: done. This is the usual case, and its price is preprocessing plus analysis.
5. **Compile again** the files whose text has edits. The others keep their objects: they do not mention a changed structure, or the edits would be in them. Link with the allocator library into a
   temporary file and rename it over `prog`.

Any failure in 3 to 5 leaves `prog` from step 1.

Different `-D` and `-I` per file are normal in make builds (x264 compiles files twice with other macros). Files are preprocessed in groups with equal options; from then on there is only text, and the analysis takes texts from any number of groups.
For this the front end needs one new entry, "start from this preprocessed text", which step 5 uses too. It also removes today's limit of 96 files: texts are collected on the host over several waves (mbedTLS has 97).

## Cost

- `-c`: below 1 ms per file expected (hashing some MB that are in memory). Parallel compiles do not meet: each writes its own object, there is no shared database and no lock.
- Link, nothing taken, estimated from single invocations: SQLite preprocessing 50 ms + analysis about 60 ms, Lua 35 + 16 ms. This is above the 0.05 s goal for single invocations, and every link of an edit-compile-run
  cycle pays it. Ways down, in this order: a small file next to the program that remembers "nothing taken" for these hashes (then only files that changed are read); summaries.
- Link, something taken: in addition one compile of the affected files.
- A `configure` script links hundreds of tiny programs: step 2 ends at once when the sources define no structure that leads to itself.
- Everything is linear: recipes, texts and graphs are read once, joined in pairs (n log n of small tables).

## Objects that are not gpucc's

At first one such object ends it at step 2. Later its symbol table says enough: what it calls or reads of ours, and what it defines that we call, counts as "used by code that is not in the program", which the analysis already knows (everything reached from there stays wide).

## For others: inlining and constants across files

Step 4 has the text of the whole program in one place and hands files back with edits; step 5 compiles them. Whole-program inlining, constant parameters or dropping unused functions fit in between as further passes over the same texts:
text and options of all files in, edits per file out (`gpucc_p32::Result` is of that shape). The proofs of `-fidle-cores` across files already work that way in single invocations. What such a pass must not
assume: that all files are compiled again (only those with edits are), and that a static function may be named from another file (an edit must export it first). None of this is part of the prototype.

## Prototype

Off by default, switched on by `GPUCC_LINK_STEP=1` in the environment, so that makefiles stay untouched.

1. The section at `-c`; reading it back from objects and archives.
2. Steps 1 to 5 with two simplifications: all files must have equal options, and if something is taken, all files are compiled again. That is the existing single invocation, with the recipe's files as its inputs.
3. Tests: Lua and two small programs with make -j, against gcc; and for each way out (other compiler's object, changed source, missing source, gcc as linker, `strip`, archive, `ld -r`, another version) that the plain program results.

Then measure on Lua, zlib, xz and decide about groups of options, partial recompiles and a default.

## Open questions

- Is the price of step 4 on every link acceptable as a default, or only from an optimisation level on?
- The directory in the object breaks bit-identical builds in different directories. Paths relative to the object would avoid that, but fail when objects are moved.
