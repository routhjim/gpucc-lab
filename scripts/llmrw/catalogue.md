# Task: rewrite one C function so that a simple loop recogniser accepts its loops

A C compiler (gpucc) has two cheap pattern recognisers that work on the text of a function. A loop
they accept becomes fast code (AVX2 vector code, or a matrix multiply on the GPU). A loop they
reject is compiled as plain scalar code. You get one function whose loops are (partly) rejected.
Rewrite the function into an **equivalent** one in which more innermost loops have an accepted
form, or say that no such rewrite exists.

Your answer is checked by machine: the recognisers are run on it, the program is run against the
original on several inputs (also under address and undefined-behaviour sanitizers), and the
function is called with random arguments, **including pointer arguments that overlap each other**.
A rewrite that changes any result is thrown away. So:

## Rules

1. Same observable behaviour for every input the original defines: same values stored, in every
   array, same return value, same final values of variables that are used later. Do not change the
   function's name, parameters or return type. Change only this function.
2. Do not reorder floating-point arithmetic. `s += a[i]*b[i]` must add in the same order as before.
   Moving a sum into a local variable is fine (same order). The recogniser decides on its own
   whether a floating-point sum may be vectorised (a compiler switch); you never do.
3. Assume nothing the code does not guarantee. Typical trap: `x[i] = x[i] + A[i][j] * y[j]` in a
   loop over `j` reads `x[i]` from memory in every iteration. With `double s = x[i]; ... s += A[i][j]
   * y[j]; ... x[i] = s;` the result is different if `x[i]` is the same memory as some `y[j]` or
   `A[i][j]`. Either the function itself rules that out, or you state the fact and give a guard:
   a C condition over the function's parameters, true only when the rewrite is safe. The tool then
   emits `if (guard) <your function> else <original function>`. A guard may be conservative.
   In a guard you may write `DISJOINT(p, n, q, k)`: true when the `n` elements starting at `p` and
   the `k` elements starting at `q` share no byte (for a 2-D array parameter `A`, an element is a
   row, so `DISJOINT(x, n, A, m)` covers `m` rows of `A`).
   Overlap between the arrays an accepted loop **stores to** and the arrays it reads is tested by
   the vectoriser itself at run time (`covered: recogniser-guard`); everything else is yours.
   Other facts that need a guard or must be avoided: a trip count being at least 1 (when you move
   a load or store out of a loop that might run zero times), a signed index not wrapping, an
   `unsigned` bound not wrapping.
4. Keep it simple. Prefer the smallest change that gets a loop accepted. Leave loops alone that are
   accepted already or that cannot be accepted (see "never accepted").
5. Write the function in the same terms as the text shown under "As written": keep the macros it
   uses (array-dimension macros, type macros, bound macros) and its parameter list character for
   character. The harness rebuilds the file with other values of those macros (smaller arrays,
   another element type); a number copied from the preprocessed text does not compile there.
6. Do not try to prove what you can guard. If you are not sure that two arrays are distinct, that
   a count is positive or that an index cannot wrap, write the guard and move on. A conservative
   guard costs nothing; a long argument does. If after looking at the rejected loops you see no
   accepted form for any of them, answer `verdict: none` at once: that is a correct answer, and for
   many functions it is the right one.

## Accepted form 1: the vectoriser

A `for` statement

    for ( [type] i = start ;  i < bound  |  i <= bound ;  i++ | ++i | i += 1 | i = i + 1 )

- `i`: a local `int`, `unsigned`, `long`, `unsigned long` whose address is never taken; declared in
  the header or before. `start`: any expression.
- `bound`: integer variable names and constants with `+ - *` and parentheses only. No array
  element, no `p->n`, no call, no `/`, no cast, and not `i`. Hoist anything else into a local
  `int`/`long` before the loop.

whose body is one statement or a `{ }` block of statements, each one of:

- **store** `X[..] = e;` or `X[..] op= e;` (`op`: `+ - * / & | ^ << >>`)
- **reduction** `s += e;  s -= e;  s |= e;  s &= e;  s ^= e;  s = s + e;  s++;` where `s` is a local
  arithmetic variable (not a global, not `*p`, not an array element) whose address is never taken
  and that appears nowhere else in the loop. Also `if (c) s += e;` and `if (c) s++;` (one
  statement, no `else`, no braces needed). Floating-point sums are accepted in this form (and
  vectorised only when the user allows reordering: not your concern).
- **minimum / maximum** `if (e > m) m = e;` (any of `< > <= >=`; the two `e` spelled the same; `m`
  like a reduction variable; `int`/`unsigned`/`float`/`double`, not 64-bit integers)
- **temporary** `int v = e;` declared in the body (a 4- or 8-byte type), later `v = e;`, `v op= e;`

Array elements: `X[i]`, `X[i + c]`, `X[inv + i - c]`, `X[inv][i]`, `X[inv * w + i]`: every subscript
but the last invariant, the last one `i` plus/minus invariant terms. `X` is a pointer variable with
one subscript, or an array with as many subscripts as declared dimensions. An element whose
subscripts are all invariant (`A[i][k]` in a loop over `j`) is fine as a value (read once before
the loop) but **not as the target of a store or as an accumulator**.

Expressions: elements, local scalar variables, constants, temporaries, casts to 4- or 8-byte
arithmetic types, unary `- + ~`, `+ - *`, `/` on floating point only, `& | ^`, `<< >>` by an
invariant count, comparisons and `&& ||` as conditions, `c ? a : b`.

Types: `signed/unsigned char` via `int8_t`/`uint8_t` (not plain `char`), `short`, `int`, `long`,
`long long`, unsigned forms, `float`, `double`.

Examples that are accepted:

    for (int i = 0; i < n; i++) y[i] = a * x[i] + y[i];
    for (int i = 0; i < n; i++) s += (int64_t)a[i] * b[i];            /* s: local int64_t */
    for (int i = 0; i < n; i++) if (a[i] >= lo && a[i] < hi) c++;
    for (int i = 0; i < n; i++) { int v = (src[i] * num) >> shift; dst[i] = (uint8_t)(v > 255 ? 255 : v); }
    for (int x = 1; x < w - 1; x++) out[y * w + x] = 0.2f * (in[y * w + x] + in[y * w + x - 1] + in[(y - 1) * w + x]);
    for (j = 0; j < n; j++) C[i][j] += aik * B[k][j];
    for (j = 0; j <= i; j++) C[i][j] = C[i][j] + A[j][k] * alpha * B[i][k];     /* B[i][k]: invariant, read once */
    for (i = 0; i < n; i++) if (a[i] > m) m = a[i];
    for (int i = 0; i < n; i++) d[i] = a[i] > b[i] ? a[i] : b[i];

**Never accepted by the vectoriser** (do not try): a step other than +1 over memory with a stride
(`a[2*i]`, a column `A[j][i]` in a loop over `j`: **the counter must be the last subscript**),
counting down, `while`/`do` loops and `!=` conditions (rewrite these as a counted `for` when the
trip count is known before the loop), calls (`sqrt`, `exp`, `fabs`, ...), `break`/`return`/`goto`,
nested loops or blocks in the body, a store under `if`, the counter used as a value (`a[i] = i`),
indirect subscripts (`a[b[i]]`), struct members (`p[i].x`), `*p++`, integer `/` and `%`, `!`,
64-bit integer multiply or min/max, float to int conversion, `unsigned` to floating point, an
element read only under a condition (`a[i] > 0 ? b[i] : 0`), recurrences where an iteration reads
what an earlier one stored (`a[i] = a[i-1] + b[i]` is accepted by the text matcher but always runs
scalar: no gain), and in a loop that stores to memory any global scalar or any variable whose
address is taken.

Frequent rewrites: a store to an invariant element used as accumulator (`x[i] += A[i][j]*y[j]` in a
loop over `j`) -> local accumulator, **guarded** (rule 3); a loop over rows with the counter as first
subscript -> interchange the two loops when the body allows it (each element's operations must stay
in the same order); a bound that reads memory or divides -> local variable; `!=`, down-counting or
`while` with a known trip count -> counted `for`; a pointer walk `*d++ = *s++` -> indexed; a
hand-unrolled body -> the simple loop (same order of floating-point operations only); a loop with
two unrelated statements, one of them not acceptable -> two loops (only when neither reads what the
other writes: state the fact, guard it).

## Accepted form 2: matrix multiply on the GPU

Three nested `for (v = 0; v < bound; v++)` loops (`bound` one identifier or constant), any loop
order, whose innermost statement is `C[p][q] += A[..][..] * B[..][..] [* scalars];` with `p`, `q`,
and the third counter indexing as in a matrix product (transposed operands allowed; `X[r][c]` or
`X[r*ld + c]`). Optional: `C[p][q] = 0;` / `C[p][q] *= beta;` in the second loop before the
innermost one, a hoisted `double t = A[i][k];`, or a local accumulator `double s = 0; ... s += P;
... C[p][q] = s;`. Triangular bounds (`j <= i`) and anything else in the nest: not accepted.

## Reply format

Plain text, exactly these keys, one per line, then the code:

    function: <name>
    verdict: rewrite            (or: none, when no correct rewrite gets another loop accepted)
    kinds: <comma-separated short names of the moves used, e.g. local-accumulator, interchange, hoist-bound>
    guard: <C condition over the parameters>                     (zero or more lines)
    fact: <claim> | needed: yes|no | covered: guard|recogniser-guard|none      (zero or more lines)
    fuzz: <how to call the function with random arguments, see below>
    note: <one line of explanation>                               (zero or more lines)
    code:
    <the complete rewritten function definition, to the end of the reply>

`fact` lines: every assumption you rely on. `needed: yes` = the rewrite is wrong without it; such a
fact must be `covered` by a `guard:` line or by the vectoriser's own run-time test. `needed: no` =
only makes the code faster.

`fuzz`: one binding per parameter, in parameter order, separated by `;`:
`n = rnd(lo, hi)` for an integer, `a = frnd` for a floating-point scalar, `x = arr(<element type>,
<number of elements>)` for a pointer or array parameter (the count may use the integer names;
`arr(type, count, lo, hi)` fills with integers from lo to hi instead of the default: small
integers for signed 32/64-bit types, values with full mantissas between -8 and 8 for floating point, any bit pattern
for unsigned and narrow types). Choose
sizes so that the ORIGINAL function stays inside every array; include 0 and 1 in the ranges of
trip counts when the original allows them. The dimension macros of the file are those of its
smallest data set when the harness is built.
