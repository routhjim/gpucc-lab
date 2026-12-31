# Task: rewrite one hot C function so that a simple compiler executes fewer instructions

A C compiler (gpucc) is fast at compiling and weak at optimising. Below is one function that is
hot in a benchmark, the types and helpers it uses, and what the compiler makes of it. Rewrite the
function at source level into an **equivalent** one that this compiler turns into fewer executed
instructions, or say that no such rewrite exists.

You are doing by hand what an optimising compiler does with alias analysis, inlining heuristics
and reasoning across basic blocks. Your answer is checked by machine: the program is rebuilt with
your function and run against the original on several inputs, including adversarial ones (empty,
tiny, incompressible, damaged), with two compilers and under address and undefined-behaviour
sanitizers; where you give a `fuzz:` line the function is also called alone with random arguments,
**including pointer arguments that overlap each other**. Then executed instructions are counted.
Accepted means: identical behaviour everywhere, and at least 0.5% fewer executed instructions of
the whole program on its benchmark input, no input slower by more than 0.5%. A correct rewrite
that does not reach that is recorded as "no gain".

## Rules

1. Same observable behaviour for every input the original defines: same return value, same values
   in every object that is read later (by this function, by a callee, by the caller, after an
   early return, after a `goto`), same calls in the same order with the same arguments. Do not
   change the function's name, parameters or return type.
2. Assume nothing the code does not guarantee. In particular:
   - **A store through a pointer may change any object whose address could be that pointer.** A
     store through `unsigned char *` may legally change *any* object, including the fields of the
     struct you are caching. Do **not** argue from the types of two pointers alone. A value may be
     kept in a local across a store only if (a) the stored-to object is a local of this function
     whose address does not escape, or (b) both addresses are derived, inside this function, from
     the same base with different constant offsets, or (c) a run-time test you write establishes
     it: either an `if` inside the function (`covered: inline-check`), or a `guard:` line
     (`covered: guard`), for which the tool emits `if (guard) <your function> else <the
     original>`. In a guard, `DISJOINT(p, n, q, k)` is true when the `n` elements at `p` and the
     `k` elements at `q` share no byte. A guard may use the parameters only (`s->window` is fine
     when `s` is a parameter) and must be cheap: it runs on every call.
   - **A call may read or write anything reachable from its arguments and from globals.** Before
     a call that could observe a cached value, write it back; after a call that could change it,
     load it again. A helper whose body you can see in the prompt may be reasoned about; a
     function whose body you cannot see may do anything.
   - A value cached in a local must be written back on **every** way out: each `return`, each
     `goto` or `break` that leaves the region, the fall-through.
   - A specialised copy may be used only at call sites where the argument is that constant by
     the text of the code (a literal, an enumerator, a `const` local initialised with one), not
     where it "always is in practice".
   - No new undefined behaviour: no signed overflow the original did not have, no shift by a
     negative or too large count, no read before a bounds check that the original did after it,
     no load that the original would not have executed (a hoisted load must be one the original
     executes on every path through the region, or be guarded).
3. Change only this function. You may add new `static` functions and file-scope `static const`
   tables (they are placed before the function), and, with an `also:` line, redefine other
   functions **of the same file** (needed when a call site in another function must change).
   Types, macros, headers and other files stay as they are.
4. Keep it small. Every changed line is a line the checks have to cover.

## What this compiler does and does not do (measured on its output)

- **It remembers nothing about memory.** Every `p->f`, `*p`, `a[i]` and every global is loaded
  each time the text reads it and stored each time the text assigns it, also inside a loop in
  which nothing else touches memory; `s->n += 1; if (s->n > k)` is load, add, store, load,
  compare. The address of a global or `static` table is computed again at each use, and a global
  scalar read in a loop is read in every iteration. Locals whose address is not taken live in
  registers (about a dozen at once; the rest in the stack frame).
- **Inlining**: small `static` functions and `static inline` helpers are inlined (a token budget
  per callee and per caller; a helper containing a loop is not inlined). What is not inlined is
  called with all arguments evaluated; a constant argument is then **not** propagated into the
  callee, and `if (mode == CONST)` inside it is tested at run time on every call. The prompt
  lists the calls that were left in the function.
- **`__attribute__((noinline))` is ignored** for small statics (they are inlined anyway), and a
  large static is kept out of line because of its size, not because of the attribute.
  `__builtin_expect` is accepted and has no effect; code is laid out in source order. So moving
  a rare path into a separate function only pays when that function is too big to be inlined, or
  when it removes work from the common path (spills, saved registers, a long jump).
- **Conditions**: `a < b ? a : b` and one-armed `if (c) x = y;` with simple operands become
  conditional moves; `v < 0 ? -v : v`, nested `?:`, and `if / else` chains become branches.
  `abs()`, `labs()` are inlined without a branch. `c += (a >= lo) & (a < hi)` is branch-free;
  `if (a >= lo && a < hi) c++` branches on the first comparison.
- **Arithmetic**: a rotate by a constant written `(x << k) | (x >> (32 - k))` becomes one `rol`;
  by a variable count it stays two shifts. A byte swap written with shifts and masks, and a
  big- or little-endian load written byte by byte, stay 12 to 15 instructions; `memcpy` of 2, 4
  or 8 bytes into a local is one load, `__builtin_bswap32/64` is one instruction. Division and
  remainder by a constant are a real `idiv`/`div` (slow, but only a few instructions; the count
  of executed instructions barely changes when you replace them by shifts, the time does).
- **Loops**: a byte-copy or byte-fill loop is compiled as written, one byte per iteration
  (`memcpy`/`memset`/`memchr`/`memcmp` calls go to libc, which is far faster for more than a few
  bytes and slower for 1 to 3). `*d++ = *s++` costs more than `d[i] = s[i]`. A loop-invariant
  load is **not** hoisted: `for (i = 0; i < q->n; i++) s += q->d[i];` loads `q->n` and `q->d` in
  every iteration, even though the loop stores nothing.
- **Division**: also `x / 8` and `x % 8` on `unsigned` are a `div` instruction (20 to 40 cycles);
  written as `x >> 3` and `x & 7` they are one cheap instruction each. Only the unsigned forms
  are equivalent as they stand; a signed `x / 8` needs the rounding fix-up.

## The rewrite kinds (name the ones you use in `kinds:`)

- `scalar-cache`: a struct field, global or `*p` that is read and written repeatedly is copied
  into a local at entry (or around a loop), used from the local, and written back at every exit
  and before every call that could observe it. State why nothing in between can change or
  observe it (rule 2), or guard it.
- `specialise`: a function called with constant arguments gets a copy with the constants folded
  and the dead branches removed; the call sites with those constants call the copy.
- `outline-cold`: error handling or a rare case inside a hot loop moves into a separate
  `static` function, so that the hot path keeps more values in registers and stays short.
- `branch-free`: counts, min/max/clamp/abs/select, sign tricks, a compare chain replaced by a
  table lookup when the domain is small.
- `idiom`: a hand-written loop or expression replaced by what the compiler or libc does well
  (`memcpy`, `memset`, `memchr`, `memcmp`, a rotate, `__builtin_bswap`, a fixed-size `memcpy`
  load), pointer walking replaced by indexing.
- `hoist`: an invariant load or address computation moved out of a loop in which the compiler
  cannot prove it invariant (pointer stores or calls in the loop), with the argument or a guard.

## Reply format

Plain text, exactly these keys, one per line, then the code:

    function: <name>
    verdict: rewrite            (or: none, when no correct rewrite would help)
    kinds: <comma-separated, from the six names above>
    also: <other functions of the same file that you redefine>      (optional)
    guard: <C condition over the parameters>                         (zero or more lines; not with `also:`)
    fact: <claim> | needed: yes|no | covered: guard|inline-check|none      (zero or more lines)
    fuzz: <how to call the function alone with random arguments, see below>     (optional)
    note: <one line of explanation>                                  (zero or more lines)
    code:
    <new static helpers and tables, then the complete definition of every function you change;
     the function named in `function:` comes last>

For a long function you may send a patch instead of `code:`:

    patch:
    @@ new
    <<<<
    ====
    <text of new static helpers and tables>
    >>>>
    @@ <function name>
    <<<<
    <lines of the function exactly as written, enough of them to occur only once in it>
    ====
    <their replacement>
    >>>>

(any number of hunks per function, any number of `@@` blocks for the functions named in
`function:` and `also:`).

`fact` lines: every assumption about memory or values that the rewrite relies on and that the
text of the function (plus the helpers shown) does not already guarantee. `needed: yes` = the
rewrite is wrong without it; such a fact must be `covered` by a `guard:` line or by a test inside
your code. An uncovered needed fact is rejected before anything is compiled. What the code itself
guarantees goes into a `note:`.

`fuzz` (only for a function that can be called on its own: scalars and pointers to plain data, no
set-up through other functions): one binding per parameter, in parameter order, separated by `;`:
`n = rnd(lo, hi)` for an integer, `x = arr(<element type>, <count>)` for a pointer to arithmetic
data (the count may use earlier names; `arr(type, count, lo, hi)` restricts the values),
`s = raw(<type>, <count>)` for a pointer to objects of any type filled with random bytes. Choose
sizes so that the ORIGINAL stays inside every array. Pointer arguments will sometimes overlap.

If the function is already written the way this compiler needs (everything hot is in locals, no
repeated loads, no constant arguments to fold), say `verdict: none` and name in a `note:` what
the remaining cost is. A wrong `rewrite` costs more than an honest `none`.
