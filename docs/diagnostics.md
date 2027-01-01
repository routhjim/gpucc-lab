# Refusing invalid source

gpucc used to compile a program with a missing semicolon, an unknown member or a missing argument without a word. Two rules now hold, and
the second one is as important as the first:

1. Source that gcc 16 refuses is refused: `file:line: error: what is wrong`, exit status 1, no object.
2. Source that gcc 16 takes is never refused. What the checker does not understand, it lets pass and counts.

## Where: a checker of its own on the host, beside the GPU

Three places were weighed.

| | coverage | time | risk |
|---|---|---|---|
| checks in the GPU front end, where it skips what it does not expect | poor: the declaration pass and the code generator recover silently in several hundred places, have no types for many expressions (an unknown member has type `int`), and never read bodies that are dropped as unused | none | high: every new `else` in the largest kernels changes register pressure and code of everything else; a wrong refusal is hard to take back |
| syntax and type check on the GPU per function | full, but it is a second parser with types in GPU memory | small | high, and slow to develop (a minute per build, a GPU run per test) |
| **syntax and type check on host threads** | full | small: 2.7 MB of text, 646,000 tokens for SQLite; 20 million tokens/s and thread is the aim (estimate, to be measured in step 1) | low: plain C++, no influence on the code that is generated, tested without a GPU on any corpus |

So: **the third, `src/check.hpp`**. The GPU keeps what it already reports (TUD_*: limits, unsupported things, undeclared names).

**Why not the parser of `src/ptr32_select.hpp`?** It answers another question. It may give up (then nothing is taken), and it does: inline
assembly, vector types, `_Generic`, `__thread`, atomics. Each of these would have to be added, in a file whose every line also carries the analysis
of pointers, and it adds about 0.1 s to SQLite with its shell (docs/ptr32.md, branch `ptr32`). It has no positions in its types, no qualifiers, no `_Static_assert`, and assumes valid
text throughout. What can be shared is the experience: reading declarations once and bodies in shares on several threads, and arenas that are let go later. If the
checker proves itself, the small-pointer analysis can be moved onto its parser; not the other way round.

## How it works

Input is the preprocessed text as the GPU preprocessor left it, before the loop rewriters change it. It is copied to the host.

1. **Tokens** of a file, with identifiers numbered, and the matching of `( [ {`. An unmatched one is found here, reported where the enclosing function or declaration shows it.
2. **File scope**: declarations, types, structures, initialisers; function bodies are jumped over.
3. **Bodies**, shared out over threads. A body sees the file-scope names as they stood in front of it (names keep a list of their declarations with positions).

Types are followed through every expression. There is a type *unknown*: anything that is not understood has it, everything computed from it has it, and **no check fires on
it**. Every check asks "is this certainly wrong", never "is this certainly right". Places where something is given up are counted by reason;
`GPUCC_CHECK_TRACE=1` prints the counts and the time, `GPUCC_CHECK=0` turns the checker off, `GPUCC_CHECK=warn` makes all its errors warnings.

**Headers shared by a batch.** With 16 files and more gpucc compiles common headers once (at most 20 sets) and copies their state. The checker does the same: the text of
each set is checked once, beside the GPU's work on it, and the files that use it start from its names and types, read-only. Each file then costs only its own text.
Errors in a shared header are reported once.

**When the answer is needed.** The checker starts when the preprocessed text is there and runs beside the loop rewriters and the lexer. The back end waits for it. This costs
some milliseconds (to be measured) and has a reason: the GPU stages were written for valid text, and an unmatched brace must not reach them (wrong memory accesses on the GPU can end the process, or
worse, before the message is printed). Budget: 30 ms for sqlite3.c, 5% of a kernel build (16 s).

## What else it decides: `_Generic`

The types on the GPU have no qualifiers, and `long long` is `long` there, as plain `char` is `signed char`. A selection by type cannot be made with them. The checker has exact types, so it chooses (`Parser::generic`), and
everything but the chosen value becomes blank in the text before any other stage reads it. The line breaks stay, so positions do not move. A file with the word `_Generic` is waited for right behind the preprocessor; others lose no time.
Where a type is not known to the last detail the selection is left to the code generator, as before. That is so for bit-fields, for shared header sets, and for waves with more than 16 MB of text (a kernel), where the checker runs late.
Tests: `tests/hip/generic.c`, `tests/hip/fuzz_generic.py`.

## Line numbers

The preprocessor already knows them: its output is put together from pieces (`PpChunk`), each with file, first line, and position in the output. The tables of the last wave stay on the GPU. Only when there
is an error are they read back: position -> piece (binary search) -> file and first line, plus the line ends in front of the position inside the piece. A macro is reported at the line of its use. Nothing
is paid for valid source. `# 7 "x.y"` and `#line` are not in the output; the original text of that one file is searched for them above the line found, and they are applied then.

Undeclared names are reported by the back end, which has no line for them. The checker notes where each name it does not find is used first, and the driver puts that place in front of the message.

## How errors leave

As `gpu_frontend_errors()` of the branch `silent`: pairs of file of the wave and text; `main.cu` prints them, drops what the back end says about the same file, removes the objects, exits with 1. Up to
10 errors per file, in the order of the text. After a syntax error the checker goes on behind the statement or declaration; a name or type that an error concerns becomes unknown, so one
mistake gives one message.

## What is an error

Tried with gcc 16.2, 190 small programs. Order of work:

| step | errors |
|---|---|
| 1 syntax | missing `; ) ] }`, unexpected tokens, `else` without `if`, two types in one declaration, unknown type names, bad numbers and characters; `break`, `continue`, `case`, `default` outside; missing and double labels |
| 2 members and calls | unknown members, `.` on pointers and `->` on structures, number of arguments, call of what is no function, structure where a number belongs and back, `void` values |
| 3 declarations | false `_Static_assert`; double definitions of functions, structures, enumerators, members, locals, parameters; other type than before; `static` after not `static`; incomplete types; negative sizes; bit-field widths; double cases |
| 4 assignments and operators | assignment to what is no lvalue or is `const`; address of constants; operands an operator does not take; static initialisers that are not constant; designators out of range |
| 5 conversions | pointer from integer and back, incompatible pointers, `return` with and without value, in assignments, arguments, initialisers, `?:` |

Depends on the options, as in gcc 16: step 5, implicit `int` and implicit functions are errors by default but **warnings with -std=gnu89/c89/-ansi and -fpermissive**, or with
`-Wno-error=` and `-Wno-` of `int-conversion`, `incompatible-pointer-types`, `return-mismatch`, `implicit-int`, `implicit-function-declaration`. `int g(); g(1)` is an error with -std=gnu23 only: pass unless that is given.

**Never fatal** (gcc 16 only warns): discarded `const` or `volatile` at the first level, pointers that differ in signedness, comparison of different pointers or of pointer and integer, too many initialisers, `extern` with an
initialiser, missing `;` before the `}` of a structure, empty declarations, `return` missing at the end, calls that do not fit an old-style definition, redeclared built-in functions. gpucc says nothing about them.

GNU extensions that are taken: statement expressions, nested functions, `typeof`, `__auto_type`, case ranges, labels as values, local labels, `?:` without middle, empty and zero-length things, old designators (`x: 1`), casts to
unions, arithmetic on `void *`, vectors, `asm` in all forms, attributes everywhere, `__builtin_*` with types as arguments; C23 forms (`[[ ]]`, `bool`, `nullptr`, `constexpr`, `typeof_unqual`, `_BitInt`).

## What is delivered

All five steps are on (`CheckRequest::steps`); `GPUCC_CHECK=2` leaves it at the first two. Measured with step 1: sqlite3.c 11 to 12 ms on threads beside the GPU, of which
the back end waited 0.0 ms; the kernel (37 waves) 0.29 s of waiting in all.

- In a wave with more than 16 MB of text and no loop rewriter (kernel builds) the check runs beside the whole back end and is waited for at the end. A file with an error then does pass through the back end, as
  every such file did before; its object is not kept. `GPUCC_CHECK_EARLY=1` waits in front of the lexer there too.
- A refused file is made blank in the text and goes on as an empty one, so that the others of the wave keep their places.
- The checker sees the text that gpucc's preprocessor made. If the preprocessor is wrong, valid source can be refused. What is known to be valid C and not done in gpucc
  (`u"..."` literals, two backslashes at the end of a line in a string, macro calls that grow too large) is reported as a limit of gpucc, no error of the program.

## Tests

- `scripts/check/chk` is the checker without a GPU: it reads preprocessed files. All valid source (kernel, SingleSource, torture, MultiSource, PolyBench, Rodinia, SQLite, Lua, zlib, zstd, mbedTLS, xz, x264, tests,
  generators) goes through it: zero refusals, and the list of what was not understood.
- `tests/check/`: invalid programs, each next to its valid twin. Small ones written by hand for every error; large numbers made by putting one error into valid programs, with gcc as the judge. Reported: refused / accepted per kind.
- A step goes in when no valid source is refused. A check with a refusal that cannot be cleared up at once is a warning until it is.
