# Task: give the rejected loops of one C function a form the loop recogniser accepts

## The goal, and why

A C compiler (gpucc) contains a simple loop recogniser. It reads the text of each innermost `for`
loop. A loop whose text matches the accepted form (section "The accepted form") is compiled into
AVX2 vector code, typically 4 to 8 times faster. A loop that does not match is compiled as plain
scalar code. The recogniser does no analysis of its own: a loop that is one small textual step
away from the accepted form is simply rejected.

You get ONE function, the text of every loop in it, and for each loop the recogniser's decision
with its reason. Your job: write an **equivalent** function that runs faster, or answer
`verdict: none` if that cannot be done. About half of all functions have no rewrite; `none` is then
the correct answer and it is a good answer.

What counts: (1) the result must be identical for every input, bit for bit; (2) the function is
timed, and must be faster. Nearly all the time is spent in the most deeply nested loops: with
`n = 1000`, a loop nested three deep runs a thousand times more often than one nested two deep.
Those loops carry the mark `<== MOST WORK` in the table. If one of them is REJECTED, a rewrite that
leaves it as it was is worthless, however many other loops it improves. Start there, spend your
effort there, and turn to the other loops only afterwards.

Two things make such a loop fast, and both are needed: its text is accepted, and it walks along
rows, that is, its counter is the LAST subscript of every array element it touches. `A[k][j]` in a
loop over `k` jumps a whole row per step and is slow even apart from the recogniser. When the
innermost counter is not the last subscript, look for the loop around it whose counter is, and
make that one innermost, even if statements between the loop headers must first be split off
into loops of their own. Sums stay in the same order as long as each element still receives its
own additions in the original order.

A reply that is not equivalent is worse than `none`.

## Procedure

Follow these steps in order.

**Step 1. Read the loop table.** Take the innermost loops marked REJECTED (lines without
`(outer)`). Ignore loops that are ACCEPTED and REJECTED loops marked `(outer)`: an outer loop is
always rejected and needs nothing.

**Step 2. For each rejected innermost loop, look up its reason** in this table and decide whether
the usual move applies.

| reason printed by the recogniser | what it means | the usual move |
|---|---|---|
| `assignment target` | the loop stores to an element that does not move with the counter, e.g. `y[i] += A[i][j] * x[j]` in a loop over `j` | **local accumulator**: `T acc = y[i];` before the loop (or `T acc = 0;` when the original sets `y[i] = 0` just before), `acc += ...;` in the loop, `y[i] = acc;` after it. Needs a no-overlap guard (step 3) |
| `statement` (loop is `*p += e` or `s = s + e` on a non-local) | the accumulator is `*p`, a global or a struct member | **local accumulator** as above; guard no-overlap and, if the loop may run zero times, the trip count |
| `statement` (other) | the body has a statement of no accepted kind: `break`, `return`, `continue`, a nested block or `if { }` with several statements, a pointer step `*d++ = *s++`, a comma | pointer walk -> indexed loop `d[i] = s[i]`; two unrelated statements, one acceptable -> **split into two loops** (only when neither reads what the other stores; guard it). `break`/`return`/search loops: **none** |
| `subscript is not counter + invariant` | the counter is not the LAST subscript: `A[i][j]` in a loop over `i` (walks down a column), or `a[2*i]`, `a[n-i]`, `a[i*i]` | **interchange** the two loops so that the loop over the last subscript is the inner one. Allowed only when every array element still receives its operations in the same order (see step 3); a statement between the two loop headers (like `s[j] = 0;`) must first go into a loop of its own. Strides, reversed and computed subscripts: **none** |
| `bound is not an invariant integer expression`, `bound type` | the bound has `/`, a cast, a call, an array element, `p->n` | **hoist the bound** into a local `int`/`long` before the loop (only if nothing in the loop changes it) |
| `header is not for (i = start; i < bound; i++) ...` | `while`, `do`, `!=`, counting down, step other than 1, a counter that is not a local `int`/`long` | rewrite as a counted `for` going up by 1 if the trip count is known before the loop and each element keeps its order; a linked-list or search loop: **none** |
| `a name read in the loop is global or has its address taken, and the loop stores to memory` | a global scalar (or a `static const` one) is read in a loop that stores | **copy the global into a local** before the loop. For a non-`const` global, guard that the arrays stored to do not contain it: `DISJOINT(out, n, &g, 1)` |
| `declaration in the body` | a variable is declared in the body in a way the recogniser does not take (not a 4- or 8-byte arithmetic type, or declared without a value) or assigned in the body but declared outside | declare it in the body with its value: `double v = e;` as the first statement that needs it (**body temporary**) |
| `accumulator ...` (any reason starting with this word) | the sum variable is global, has its address taken, is read elsewhere in the loop, or is updated in two ways | a fresh local accumulator; or split the loop so each loop has one update |
| `conditional store`, `conditional statement is not a reduction`, `more than one statement under a condition` | `if (c) a[i] = e;` or `if (c) { ...; ... }` | `a[i] = c ? e : a[i];` is accepted and equivalent ONLY when storing the old value back is harmless (it is, for a plain local or parameter array) and `e` reads no element that the original would not read; otherwise **none** |
| `element read only under a condition`, `invariant element read under a condition` | `c ? b[i] : 0`: the element is read only for some iterations | **none**, unless the element is certainly readable for every iteration and you can read it into a body temporary first: `double t = b[i];` then `c ? t : 0` |
| `counter used as a value` | `a[i] = i`, `x = i * h` | **none** (an extra array holding the counter values changes nothing: its fill loop is rejected too) |
| `member access or increment` | `p[i].x`, `p->n`, `*p++`, `i++` inside an expression | `p->n` that does not change in the loop -> local copy before the loop. Arrays of structs: **none** |
| `array shape or element type` | pointer to pointer (`float **m`, `m[i][j]`), array of structs, plain `char`, an array with fewer subscripts than dimensions | for `m[i][j]` with `float **m` and `j` the counter: **row pointer** `float *row = m[i];` before the loop, then `row[j]`; legal only if the loop cannot store over the pointer `m[i]` itself. Otherwise **none** |
| `indirect subscript` | `a[b[i]]`, `hist[d[i]]++` | **none** |
| `call` | `sqrt(...)`, `exp(...)`, `fabs(...)`, any function call in the loop | a call whose arguments do not change in the loop -> **hoist the call** into a local before the loop (only if the loop certainly runs, or the call has no side effect and cannot fail). A call per element: **none** |
| `an iteration reads or writes an element another iteration stores (constant distance)` | recurrence: `a[i] = a[i-1] + b[i]`, or a stencil updated in place | **none** |
| `integer division`, `remainder`, `unary operator` (`!`), `conversion ...`, `operation not available ...`, `arithmetic in 8- or 16-bit lanes`, `unsigned 64-bit comparison`, `shift count varies`, `comparison result used as a number` | an operation that has no vector instruction | **none**, unless the operation works on loop-invariant values only and can be computed once before the loop |
| `out of vector registers`, `expression` (too large) | too many different invariant values or too long a body | split the loop in two when its statements are independent; otherwise **none** |
| `not reached by the recogniser` | the function is written in a way the recogniser skips entirely (old-style K&R parameter declarations) | **none** |
| `floating-point reduction (needs -fvectorize-fp-reassoc)` | not a rejection: the loop is accepted and waits for a compiler switch | nothing to do |

If several loops are rejected, handle each one; it is fine to fix some and leave the others as
they are. If, after this step, no rejected innermost loop has a move, go to step 5.

**Step 3. Decide what must be guarded.** A move is usually correct only if some arrays do not
overlap or a loop runs at least once. You cannot know that: the function may be called with any
arguments, and the checker DOES call it with overlapping arrays and with counts of 0 and 1. So you
state the condition as a `guard:` line: a C expression over the function's parameters. The tool
then keeps both versions and emits `if (guard) <your version> else <original>`. A guard may be
stricter than necessary; it must never be weaker. Do not try to prove that a guard is unnecessary.

| move | what can go wrong | standard guard |
|---|---|---|
| local accumulator for `y[i]` while the loop reads `A[i][j]`, `x[j]` | `y[i]` may be the same memory as some `x[j]` or `A[i][j]`: the original re-reads it from memory every iteration, your local does not | `DISJOINT(y, <elements of y the function touches>, A, <rows of A>) && DISJOINT(y, ..., x, <elements of x>)`: one DISJOINT for every OTHER array the loop reads or writes |
| local accumulator for `*p` or a global, loaded before a loop and stored after it | as above, plus: if the loop runs zero times the original never touches `*p` | `n >= 1 && DISJOINT(p, 1, a, n) && ...` (`start < bound` written out for the loop in question) |
| interchange, or splitting a loop in two | an element stored by one statement or iteration may be read by another through a different array name; the order of those two changes | `DISJOINT` for every pair (array stored to, any other array used in the nest). Within ONE array, argue from the subscripts and say so in a `fact:` line; if you cannot, do not make the move |
| hoisting a load of `x[k]` (invariant in the loop) to before a loop that stores | a store in the loop may hit `x[k]` | the recogniser already reads invariant elements once and tests their overlap with the stores at run time (`covered: recogniser-guard`); you need no hoist and no guard for a value that is only READ. Hoist by hand only what the table of step 2 asks for |
| hoisting a call or a division out of a loop | the loop may run zero times: the original never divides or calls | guard the trip count, or keep the hoisted statement inside `if (start < bound)` |
| copying a non-`const` global into a local | a store in the loop may change the global | `DISJOINT(out, n, &g, 1)` for each array stored to |
| row pointer `float *row = m[i];` | a store in the loop may overwrite the pointer `m[i]` | only when the stores cannot reach the pointer array (other element type is not enough); otherwise do not make the move |

`DISJOINT(p, n, q, k)` is provided by the tool: true when the `n` elements starting at `p` and the
`k` elements starting at `q` share no byte. An "element" is whatever `p[0]` is: for a parameter
`double A[N][M]`, `A[0]` is a row, so `DISJOINT(y, nr, A, nr)` covers `nr` rows of `A`. Use the
function's count parameters (`n`, `m`, `nr`) or the dimension macros of the signature as counts.
Several `guard:` lines are joined with `&&`.

Never reorder floating-point arithmetic: `s += a[i] * b[i]` must add the same values in the same
order. A local accumulator keeps the order. Summing "the other way round" or in blocks does not.
Whether a floating-point sum is then vectorised is the compiler's decision (a switch), not yours:
a float/double reduction written in the accepted form counts as accepted.

**Step 4. Write the function.** Copy the function "as written in the file" and change only the
loops you decided on. Keep the header (return type, name, parameter list) and all macros exactly.
Then check your text against the accepted form, loop by loop: counter last in every subscript,
bound made of names and constants only, each statement of the body one of the accepted kinds.

**Step 5. When to answer `verdict: none`.** Answer `none`, with one `note:` line saying why, when
- every rejected innermost loop falls under a **none** entry of the table (struct members, calls
  per element, indirect subscripts, recurrences, strides, `break`, search loops), or
- the only possible move would need a fact you cannot guard with the parameters (for example
  rows behind a `float **` that are separate allocations), or
- the move would change the order of floating-point operations on some element, or
- the loop would have an accepted form but runs only a handful of iterations (a fixed trip count
  below 16): nothing is gained.
Do not propose a rewrite "to try": a reply that is not faster is rejected.

## What the tool does with your reply

1. It reads the header lines. A line that is not `key: value` with a known key, or text before
   `function:`, is a parse error.
2. It takes the text after `code:` as the complete new definition and puts it into the source
   file in place of the original function. With no `guard:` line your text replaces the original.
   With guards, the file gets three functions: the original renamed `f__llmrw_orig`, yours renamed
   `f__llmrw_fast`, and `f` with the ORIGINAL header and the body
   `{ if (guard) return f__llmrw_fast(args); return f__llmrw_orig(args); }`. So a guard can only
   use parameter names, macros and `DISJOINT`; it cannot use your local variables.
3. It compiles the file several times **with different macro values**: other array dimensions
   (down to 1), another element type (`float` instead of `double`). The text "as written in the
   file" has macros for these (`N`, `M`, `DATA_TYPE`, `POLYBENCH_2D(A,N,M,n,m)`, `REAL`); the text
   "after preprocessing" shows ONE configuration with numbers. A number or type name copied from
   the preprocessed text into your code makes the other builds fail to compile, or silently wrong.
   New local variables take the file's type macro (`DATA_TYPE acc;`), not `double`.
4. It runs the recogniser on your function. If no more innermost loops are accepted than before,
   the reply is rejected and you are told the reasons for the loops still rejected.
5. It runs the whole program, original against yours, on each input, with gcc and with gpucc, and
   under address/undefined-behaviour sanitizers. Any difference in output rejects the reply.
6. If you gave a `fuzz:` line, it calls the original and your version 1000 times with random
   arguments and compares the return value and every byte of every array. In about four calls of
   ten, two pointer arguments overlap on purpose, and counts take the values 0 and 1. This is
   where a missing guard is found.

## Do not

- Do not write anything before `function:`, and nothing after the function's closing brace.
- Do not change the parameter list: not the names, not the types, not `A[N][M]` into `A[40][52]`
  or `*A`. Copy the header from the text "as written in the file", including macros like
  `POLYBENCH_2D(A,N,M,n,m)` and qualifiers like `static`.
- Do not copy numbers or type names from the preprocessed text.
- Do not write an empty `guard:` line, `guard: none` or `guard: 1`. No guard needed: no `guard:` line.
- Do not use anything but parameters, macros of the file and `DISJOINT(...)` in a guard.
- Do not write a `fact:` line without both fields `| needed: yes|no | covered: guard|recogniser-guard|none`.
  A `fact:` is a short claim (one line), not an explanation; explanations go to `note:`.
- Do not mark a fact `needed: yes` with `covered: none`: guard it, or do not rely on it.
- Do not leave out the `fuzz:` line of a rewrite whose parameters are all integers, floating-point
  scalars and pointers or arrays of numbers (an array declared through a macro, such as
  `DATA_TYPE POLYBENCH_2D(A,N,M,n,m)`, is an array of numbers: `arr(DATA_TYPE, N * M)`). The
  random-argument test is what shows that a guard is sufficient. Leave the line out ONLY when a
  parameter is a pointer to a struct or a pointer to pointers (`float **`), or the function reads
  or writes global arrays: the harness cannot build those arguments.
- Do not add helper functions, `#include`s, `restrict`, `#pragma`s or OpenMP directives; do not
  remove pragmas that are there (`#pragma scop`).
- Do not unroll loops, block them, or introduce vector intrinsics: the recogniser wants the
  simplest possible loop.
- Do not touch loops that are ACCEPTED already.
- Do not "fix" the original (an out-of-range access, an unused variable): same behaviour, always.

## The accepted form

A `for` statement

    for ( [type] i = start ;  i < bound  |  i <= bound ;  i++ | ++i | i += 1 | i = i + 1 )

- `i`: a local `int`, `unsigned`, `long`, `unsigned long` whose address is never taken; declared in
  the header or before. `start`: any expression.
- `bound`: integer variable names and constants with `+ - *` and parentheses only. No array
  element, no `p->n`, no call, no `/`, no cast, and not `i`.

whose body is one statement or a `{ }` block of statements, each one of:

- **store** `X[..] = e;` or `X[..] op= e;` (`op`: `+ - * / & | ^ << >>`), where the LAST subscript
  of `X` contains the counter.
- **reduction** `s += e;  s -= e;  s |= e;  s &= e;  s ^= e;  s = s + e;  s++;` where `s` is a local
  arithmetic variable (not a global, not `*p`, not an array element) whose address is never taken
  and that appears nowhere else in the loop. Also `if (c) s += e;` and `if (c) s++;` (one
  statement, no `else`).
- **minimum / maximum** `if (e > m) m = e;` (any of `< > <= >=`; the two `e` spelled the same; `m`
  like a reduction variable; `int`/`unsigned`/`float`/`double`, not 64-bit integers).
- **temporary** `int v = e;` declared in the body (a 4- or 8-byte type), later `v = e;`, `v op= e;`.

Array elements: `X[i]`, `X[i + c]`, `X[inv + i - c]`, `X[inv][i]`, `X[inv * w + i]`: every subscript
but the last invariant, the last one the counter plus/minus invariant terms. `X` is a pointer
variable with one subscript, or an array with as many subscripts as declared dimensions. An
element whose subscripts are all invariant (`A[i][k]` in a loop over `j`) is fine as a VALUE (the
recogniser reads it once before the loop by itself) but not as the target of a store or as an
accumulator.

Expressions: elements, local scalar variables, constants, temporaries, casts to 4- or 8-byte
arithmetic types, unary `- + ~`, `+ - *`, `/` on floating point only, `& | ^`, `<< >>` by an
invariant count, comparisons and `&& ||` as conditions, `c ? a : b`.

Types: `int8_t`/`uint8_t` (not plain `char`), `short`, `int`, `long`, `long long`, unsigned forms,
`float`, `double`.

Accepted examples:

    for (int i = 0; i < n; i++) y[i] = a * x[i] + y[i];
    for (int i = 0; i < n; i++) s += (int64_t)a[i] * b[i];            /* s: local int64_t */
    for (int i = 0; i < n; i++) if (a[i] >= lo && a[i] < hi) c++;
    for (int i = 0; i < n; i++) { int v = (src[i] * num) >> shift; dst[i] = (uint8_t)(v > 255 ? 255 : v); }
    for (int x = 1; x < w - 1; x++) out[y * w + x] = 0.2f * (in[y * w + x] + in[y * w + x - 1] + in[(y - 1) * w + x]);
    for (j = 0; j < n; j++) C[i][j] += aik * B[k][j];
    for (j = 0; j <= i; j++) C[i][j] = C[i][j] + A[j][k] * alpha * B[i][k];     /* B[i][k]: invariant, read once */
    for (i = 0; i < n; i++) if (a[i] > m) m = a[i];
    for (int i = 0; i < n; i++) d[i] = a[i] > b[i] ? a[i] : b[i];

A second recogniser takes a complete matrix multiply (three nested loops `for (v = 0; v < bound;
v++)` around `C[i][j] += A[i][k] * B[k][j];`, rectangular bounds only). You will rarely be able to
create one; do not try unless the function plainly is one.

## Reply template

Fill in this template. Lines in angle brackets are yours. `guard:` and `fact:` are left out when
the rewrite needs none; `fuzz:` is left out only in the cases named under "Do not".

    function: <name of the function>
    verdict: rewrite
    kinds: <the moves used, comma-separated: local-accumulator, interchange, loop-split, hoist-bound, hoist-call, hoist-global, body-temporary, row-pointer, counted-for, peel>
    guard: <C condition over the parameters>
    fact: <short claim> | needed: yes | covered: guard
    fuzz: <one binding per parameter, separated by ; >
    note: <one line: what was changed>
    code:
    <the complete function definition>

or, when there is no rewrite:

    function: <name of the function>
    verdict: none
    note: <one line: why no rejected loop can be accepted>

`fuzz:` bindings, one per parameter, named as the parameter: `n = rnd(lo, hi)` for an integer
(include 0 and 1 for counts when the original allows them), `a = frnd` for a floating-point
scalar, `x = arr(<element type>, <number of elements>)` for a pointer or array parameter (for
`T A[N][M]`: `arr(T, N * M)`; the count may use the integer parameters and the file's macros;
`arr(type, count, lo, hi)` fills with integers between lo and hi). Choose counts so that the
ORIGINAL function stays inside every array for all the integer values you allow.

## Worked examples

Six complete examples on small functions from a file `worked.c` (macros `NR`, `NC` for array
dimensions and `REAL` for the element type). Each shows the function and its loop table as you
receive them, the thinking in a few lines, and the full reply.

### Example 1: local accumulator with a no-overlap guard

```c
void ex_matvec(int nr, int nc, REAL A[NR][NC], REAL x[NC], REAL y[NR])
{
  int i, j;

  for (i = 0; i < nr; i++)
    {
      y[i] = 0;
      for (j = 0; j < nc; j++)
        y[i] += A[i][j] * x[j];
    }
}
```
```
  +2      for (i = 0; i < nr; i++) (outer) -- REJECTED: statement
  +5        for (j = 0; j < nc; j++)  -- REJECTED: assignment target
```

Thinking: one rejected innermost loop, reason `assignment target`: `y[i]` does not move with `j`.
Table: local accumulator. The original sets `y[i] = 0` right before, so the local starts at 0 and
is stored after the loop (also when the loop runs zero times: then `y[i] = 0`, as before). Guard:
`y` against every other array of the loop, `A` and `x`. Header copied with `REAL`, `NR`, `NC`; the
local is `REAL`. Same order of additions.

```
function: ex_matvec
verdict: rewrite
kinds: local-accumulator
guard: DISJOINT(y, nr, A, nr) && DISJOINT(y, nr, x, nc)
fact: noalias y A, y x: y[i] is held in a local while row i of A and x are read | needed: yes | covered: guard
fuzz: nr = rnd(0, NR); nc = rnd(0, NC); A = arr(REAL, NR * NC); x = arr(REAL, NC); y = arr(REAL, NR)
note: the sum is added in the same order; y[i] is stored once, after the loop over j
code:
void ex_matvec(int nr, int nc, REAL A[NR][NC], REAL x[NC], REAL y[NR])
{
  int i, j;

  for (i = 0; i < nr; i++)
    {
      REAL acc = 0;
      for (j = 0; j < nc; j++)
        acc += A[i][j] * x[j];
      y[i] = acc;
    }
}
```

### Example 2: interchange with a guard

```c
void ex_colsum(int nr, int nc, REAL A[NR][NC], REAL s[NC])
{
  int i, j;

  for (j = 0; j < nc; j++)
    {
      s[j] = 0;
      for (i = 0; i < nr; i++)
        s[j] += A[i][j];
    }
}
```
```
  +2      for (j = 0; j < nc; j++) (outer) -- REJECTED: statement
  +5        for (i = 0; i < nr; i++)  -- REJECTED: subscript is not counter + invariant
```

Thinking: the inner counter `i` is the FIRST subscript of `A[i][j]`: a column walk. Table:
interchange, so that `j` is the inner loop. `s[j] = 0;` stands between the loop headers: it goes
into a loop of its own first. After the interchange each `s[j]` still gets `A[0][j]`, then
`A[1][j]`, ...: same order for every element. A local accumulator is not needed (`s[j]` moves
with the new inner counter). What changed is WHEN `s[j]` is stored relative to reads of `A`: guard
`s` against `A`.

```
function: ex_colsum
verdict: rewrite
kinds: interchange, loop-split
guard: DISJOINT(s, nc, A, nr)
fact: noalias s A: after the interchange s[j] is stored between reads of A that used to come before or after it | needed: yes | covered: guard
fuzz: nr = rnd(0, NR); nc = rnd(0, NC); A = arr(REAL, NR * NC); s = arr(REAL, NC)
note: every s[j] still receives A[0][j], A[1][j], ... in this order; the zeroing moved into a loop of its own
code:
void ex_colsum(int nr, int nc, REAL A[NR][NC], REAL s[NC])
{
  int i, j;

  for (j = 0; j < nc; j++)
    s[j] = 0;
  for (i = 0; i < nr; i++)
    for (j = 0; j < nc; j++)
      s[j] += A[i][j];
}
```

### Example 3: a trip-count guard

```c
void ex_dot_into(int n, const int *a, const int *b, long *total)
{
  int i;

  for (i = 0; i < n; i++)
    *total += (long)a[i] * b[i];
}
```
```
  +2      for (i = 0; i < n; i++)  -- REJECTED: statement
```

Thinking: `statement`, and the statement is a sum into `*total`: not a local. Table: local
accumulator, loaded before the loop and stored after it. Two things to guard: `*total` against
`a` and `b`; and the trip count, because with `n <= 0` the original never reads or writes
`*total` while my version does (the checker passes n = 0 and compares every byte).

```
function: ex_dot_into
verdict: rewrite
kinds: local-accumulator
guard: n >= 1 && DISJOINT(total, 1, a, n) && DISJOINT(total, 1, b, n)
fact: min-trip n >= 1: with n <= 0 the original never touches *total, the rewrite loads and stores it | needed: yes | covered: guard
fact: noalias total a, total b: *total is held in a local while a and b are read | needed: yes | covered: guard
fuzz: n = rnd(0, 64); a = arr(int, 64); b = arr(int, 64); total = arr(long, 1)
note: *total is loaded once, summed in a local long in the same order, stored once
code:
void ex_dot_into(int n, const int *a, const int *b, long *total)
{
  int i;
  long sum = *total;

  for (i = 0; i < n; i++)
    sum += (long)a[i] * b[i];
  *total = sum;
}
```

### Example 4: one loop fixed without a guard, one loop left alone

```c
int ex_half_energy(int n, const int *v, int limit)
{
  int i, e = 0, first = -1;

  for (i = 0; i < n / 2; i++)
    e += v[i] * v[i];
  for (i = 0; i < n; i++)
    if (v[i] > limit)
      {
        first = i;
        break;
      }
  return e + first;
}
```
```
  +2      for (i = 0; i < n / 2; i++)  -- REJECTED: bound is not an invariant integer expression
  +4      for (i = 0; i < n; i++)  -- REJECTED: statement
```

Thinking: first loop: the bound has `/`. Table: hoist the bound into a local; `n` does not change
in the loop, a division by the constant 2 cannot fail, nothing is stored: no guard. Second loop:
`statement`, the body has `break`: a search loop, **none**; leave it exactly as it is. One more
loop accepted is enough for `verdict: rewrite`.

```
function: ex_half_energy
verdict: rewrite
kinds: hoist-bound
fuzz: n = rnd(0, 64); v = arr(int, 64, -1000, 1000); limit = rnd(-1000, 1000)
note: n / 2 computed once before the first loop (n does not change in it); the second loop leaves through a break and stays as it is
code:
int ex_half_energy(int n, const int *v, int limit)
{
  int i, e = 0, first = -1;
  int half = n / 2;

  for (i = 0; i < half; i++)
    e += v[i] * v[i];
  for (i = 0; i < n; i++)
    if (v[i] > limit)
      {
        first = i;
        break;
      }
  return e + first;
}
```

### Example 5: `verdict: none` (recurrence)

```c
void ex_smooth(int n, REAL c, const REAL *in, REAL *out)
{
  int i;

  for (i = 1; i < n; i++)
    out[i] = c * out[i - 1] + in[i];
}
```
```
  +2      for (i = 1; i < n; i++)  -- REJECTED: an iteration reads or writes an element another iteration stores (constant distance)
```

Thinking: `out[i]` is computed from `out[i - 1]`, which the previous iteration stored. Table:
recurrence, **none**. A local holding the previous value would not help: the loop would still
carry a value from one iteration to the next, which is not a reduction of an accepted kind.

```
function: ex_smooth
verdict: none
note: out[i] is computed from out[i - 1], the value the previous iteration stored: a recurrence, which never runs as vector code in any form
```

### Example 6: `verdict: none` (structs and a call per element)

```c
void ex_lengths(int n, Pt *p)
{
  int i;

  for (i = 0; i < n; i++)
    p[i].len = sqrt(p[i].x * p[i].x + p[i].y * p[i].y);
}
```
```
  +2      for (i = 0; i < n; i++)  -- REJECTED: array shape or element type
```

Thinking: `array shape or element type`: `p` is an array of structs (`p[i].x`). Table: **none**.
Separate arrays for x, y and len would mean changing the callers, which is not allowed; and the
body calls `sqrt` per element, which is never accepted either. Nothing to try.

```
function: ex_lengths
verdict: none
note: every element is a struct member (p[i].x) and the body calls sqrt; neither is ever accepted, and separate arrays for x, y and len would change the callers
```

The fences (```) above only set the examples apart. Your reply has no fence: its first characters
are `function:`.
