# The link step: whole-program work in make-style builds (design)

Status: design, with a prototype (`GPUCC_LINK_STEP=1`, off by default). Small pointers (docs/ptr32.md) need to see the whole program. `gpucc *.c -o prog` shows it; `make` with
`CC=gpucc` compiles file by file and links at the end, and gets nothing. This is how it could, without marks in the source and without changes to makefiles.

## What must hold

- **Every object is complete.** `gpucc -c` writes ordinary 64-bit code that any linker can use. If gcc, ld or another build system does the last link, if one object comes
  from another compiler or from assembler, if anything is missing or unclear: the program is the plain one and works. The link step only ever replaces a finished plain program by a better one.
- The same inputs give the same program, whatever the order in which parallel compiles finished.
- Work and memory grow with the amount of source, not with the square of the number of files.

## What the object carries: a recipe, not the text

`gpucc -c` adds one section, `.gpucc.recipe`, flagged `SHF_EXCLUDE`: `ar` and `strip` keep it, `ld` leaves it out of the program (tried with binutils: a program linked by gcc from such objects
has no trace of it). It holds the build id of gpucc, the directory, the options that matter, the source file, the list of files the compile found, and one 64-bit check sum over their names and contents.

Objects are passed on, so a recipe must not tell who made it, and where. Every path is written from the directory of the object (`../include/x.h`), gpucc's own headers as `@g/x.h`, system headers in full. A path
that would go down again from `/` or `/home`, or an option that names the home or the build directory: no recipe. So two copies of a project in different directories give identical objects, and an object that was moved away from
its sources gives the plain program.

At the link gpucc reads those files again and compares. If the sums agree, preprocessing gives the same text as before, and the link step is the single invocation that gpucc already handles well.

The alternative is to store the preprocessed text, as link-time optimisation stores its intermediate code:

| | files | preprocessed | gcc's objects | text, deflate -1 |
|---|---:|---:|---:|---:|
| Lua | 34 | 1.90 MB | 0.54 MB | 0.45 MB (+85%) |
| SQLite and its shell | 2 | 3.27 MB | 1.91 MB | 0.82 MB (+43%) |
| zlib | 15 | 0.95 MB | 0.13 MB | 0.23 MB (+180%) |
| mbedTLS | 96 | 8.67 MB | 1.25 MB | 1.58 MB (+126%) |

| | recipe | text |
|---|---|---|
| size | 2-4 KB per object | see above |
| time at `-c` | hashing what was read anyway | compressing, 4 ms per MB |
| source deleted or edited between compile and link | plain program | still works |
| a library given to somebody else | plain program for them | **contains its source code** |
| paths | relative ones | none needed |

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
- Link, nothing to gain: reading the recipes. Something in them, but nothing taken: preprocessing and analysis, 0.2 s with the start of the GPU.
- Link, something taken: in addition one compile of the affected files.
- A `configure` script links hundreds of tiny programs: they end with the recipes.
- Everything is linear: recipes, texts and graphs are read once, joined in pairs (n log n of small tables).

## Objects that are not gpucc's

At first one such object ends it at step 2. Later its symbol table says enough: what it calls or reads of ours, and what it defines that we call, counts as "used by code that is not in the program", which the analysis already knows (everything reached from there stays wide).

## For others: inlining and constants across files

Step 4 has the text of the whole program in one place and hands files back with edits; step 5 compiles them. Whole-program inlining, constant parameters or dropping unused functions fit in between as further passes over the same texts:
text and options of all files in, edits per file out (`gpucc_p32::Result` is of that shape). The proofs of `-fidle-cores` across files already work that way in single invocations. What such a pass must not
assume: that all files are compiled again (only those with edits are), and that a static function may be named from another file (an edit must export it first). None of this is part of the prototype.

## Prototype

Off by default, switched on by `GPUCC_LINK_STEP=1` in the environment, so that makefiles stay untouched; `GPUCC_LINK_STEP_REPORT=1` says what it did or why not. `src/link_step.hpp` (recipe, section, archives), `link_step_main`
in `src/main.cu`, tests in `tests/hip/link_step.sh`.

- All objects must come from the same directory with equal options, and if something is taken, all files are compiled again. That is the existing single invocation: gpucc starts itself on the sources of the recipes with an
  internal option that ends it, before anything is compiled, when nothing is taken. Whatever happens to that process, the plain program is already there.
- Archives: the linker is asked which members went in (`-t -t`).
- **Parallel make.** Objects are independent of each other. A link waits for its child only; the child runs in the turn on the GPU that its parent has and does not queue for one (it did at first: parent and child then waited for
  each other). Tested with `make -j16`: eight links with their children and eight compiles at once, beside other work.
- **Reproducible objects.** The recipe names the compiler by its build id (not by date) and the files in sorted order; the same input gives the same object, in any directory. Apart from the section, an object with a recipe is the
  plain object, byte for byte.
- Lua 5.4.7 with its own makefile (static library, `make -j2 lua`) gets the same small structures as `gpucc *.c` and passes its test suite.

Measured (fastest of 3 links, median compile, busy machine, without waiting for the GPU):

| | objects | with recipes | per object | `-c` | link, plain | link with the step |
|---|---:|---:|---:|---|---:|---:|
| Lua, 33 files | 897 KB | 981 KB (+9%) | 2.5 KB | 0.26 -> 0.28 s | 0.039 s | 0.52 s, taken |
| zlib and minigzip, 16 files | 347 KB | 402 KB (+16%) | 3.4 KB | 0.27 -> 0.28 s | 0.034 s | 0.036 s, nothing to gain |

If gpucc never does the link, these KB in the objects and libraries are the whole price; the program does not contain them.

## Links where there is nothing to gain: decided from the recipes

Most programs have nothing to take, and their links must not start the GPU to find that out.

- **At `-c`** the analysis runs on the one file, beside the other text passes as in a whole-program compile. Functions, variables and callers that are not in it are unknown instead of foreign and refuse nothing. What is refused all the same
  would be refused in the whole program too, for reasons only ever add up. The recipe gets two short lists (`hints` in src/ptr32_select.hpp): structures that could be taken as far as this file shows, with a `+` if the file turns a raw pointer
  into one (without that in some file none lies on the heap), and structures that are refused or are known to lead nowhere.
- **At the link** the names with a `+` are joined and the second lists taken away. Nothing left: done, no source is read.
- It never decides what is taken. A name too many costs the full step, which then finds nothing; a name too few would cost a gain. Of 433 programs of the LLVM test-suite the recipes end 383 at once; the 39 where something is taken all go on, and 11
  go on for nothing. Of 800 random programs none with a gain was missed.

**Where something is taken** the 0.5 s for Lua are one compile of the whole. The plain link does not start the GPU, so there is no second start to save, only that one. Less work would come from recompiling only the files with
edits, and from remembering the result beside the program.

Then: groups of options, and a default.

## Open questions

- Is the price of step 4 on every link acceptable as a default, or only from an optimisation level on?
