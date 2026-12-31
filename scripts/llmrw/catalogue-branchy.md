# Task: make one hot C function take less time

You get ONE function of a real program, with marks at the lines where the time goes and at the branches
that the processor guesses wrong. Write an **equivalent** function that takes fewer cycles on an
AMD Zen 4 processor, or answer `verdict: none`.

What counts: (1) identical results for every input; (2) the cycles of the whole program, measured.
Executing fewer instructions is not the goal: five more simple instructions that remove one wrong
branch guess are a good trade.

## What costs time on this processor

| event | cost in cycles |
|---|---|
| a branch guessed wrong | 13 or more, and all work begun behind it is lost |
| a branch guessed right | almost nothing: a loop exit after many rounds, an error check that never fires |
| a load whose address comes from another load (`p = p->next`, `tab[tab2[i]]`) | 4 to 5 each, one after the other; far more when the data is not in the cache |
| a value written to memory and read back at once (a struct field updated in a loop) | 4 to 7 per step, and the steps must wait for each other |
| simple arithmetic, compare, shift, conditional select | 1, and four or more run side by side **if none needs the result of another** |
| multiply 3; division 10 to 18 | |

So a loop is slow when its branches depend on the data, or when each step waits for the step before
it. It is not slow because it has many independent instructions.

## The moves (name the ones you use in `kinds:`)

- `branch-free`: a data-dependent two-way choice becomes arithmetic or a select. `x = c ? a : b;` with
  plain variables or constants on both sides, and `if (c) x = y;` alone, are compiled without a branch.
  An `if` with a store, a call or a memory read in an arm stays a branch: read both values into locals
  first (only if both reads are always allowed), select, then store once.
  Only for branches marked with many wrong guesses. A branch that is guessed right is *faster* than a select.
- `table`: a chain of compares or a `switch` on a small value becomes a look-up in a `static const` table.
- `test-order`: the case that happens most often is tested first; a cheap test that decides almost
  always goes in front of an expensive one.
- `merge-tests`: several tests that are rarely true become one: `if ((a | b | c) != 0)`, a range test
  `(unsigned)(x - lo) < n`, one compare of 4 or 8 bytes (`memcpy` into a `uint32_t` / `uint64_t`)
  instead of byte by byte, a limit checked once for several steps instead of at every step.
- `shorten-chain`: work that each step waits for is made shorter: the next address is computed or
  loaded before the work of this step, a sum is split in two, a value is kept instead of recomputed.
- `scalar-cache`: a field `s->x` updated in every step of a loop lives in a local during the loop and is
  written back at every way out and before every call that could see it.
- `specialise`: a copy of a helper or of the loop for a constant argument or for a condition that does not
  change in the loop, so that the test inside disappears.
- `outline-cold`, `idiom`, `hoist`: a rare long path moved into its own function; a hand-written loop
  replaced by `memcpy`, `memset`, `__builtin_ctzll`, `__builtin_bswap32`; an unchanging computation moved out of a loop.

## What the compiler already does by itself (do NOT hand this in: it gains nothing)

It keeps a value it has just loaded or stored instead of loading it again, when nothing in between can change
it. It inlines small `static` helpers. It turns `*p++` walks into indexed ones. It folds constants, additions
and shifts into addresses, recognises byte-order loads and rotates, and turns `s->n += x` into one instruction. It
turns division by a constant into multiplication or shifts. It makes vector code of simple counted loops over arrays.
It turns `if (c) x = y;` and `c ? a : b` on plain values into selects.

What it does NOT do: change the order of tests, join tests, see that an `if` in a loop always goes the same way,
copy a function or a loop for a special case, copy the code behind an `if / else` into both arms, or
keep a struct field in a register across a store through another pointer.

## Procedure

1. Read the marks. Take the one or two lines with the most wrong guesses or the most time. Everything else is
   irrelevant: a change where there is no mark cannot be measured.
2. For a wrongly guessed branch: what does it depend on? If each arm only computes values: `branch-free` or `table`.
   If an arm does real work: can a cheaper test or another order decide earlier? If neither: leave it.
3. For a slow line without wrong guesses: which earlier result does it wait for? Can the wait start earlier or go away?
4. Check equivalence with the rules below. One careful change is better than five.
5. If the marked lines are already as short as they can be, answer `none` and say what they wait for.

## Rules

1. Same return value, same values in every object that is read later, same calls in the same order with the same
   arguments. The function keeps its name, parameters and return type.
2. A store through a pointer may change any object that the pointer could point to; a store through a `char *` any object at
   all. A call may change anything that is not a local. Do not argue "in practice they never overlap": test it in the code
   (`covered: inline-check`) or give a `guard:`.
3. A value kept in a local is written back on **every** way out: each `return`, `goto`, `break`, and before a call that can see it.
4. No read that the original would not have done, unless it is certainly inside the same object. No signed overflow, no
   shift by the width or more, no use of an uninitialised value.
5. You may add `static` helpers and `static const` tables, and change other functions of the same file with an `also:` line. Types,
   macros and headers stay as they are.

## Reply format

    function: <name>
    verdict: rewrite            (or: none)
    kinds: <comma-separated, from the names above>
    also: <other functions of the same file that you change>        (optional)
    guard: <C condition over the parameters; otherwise the original runs>   (optional; not with `also:`)
    fact: <claim> | needed: yes|no | covered: guard|inline-check    (only for something the code itself does not guarantee)
    note: <one line: which marked line gets faster, and why>
    patch:
    @@ new
    <<<<
    ====
    <new static helpers and tables, if any; otherwise leave out this block>
    >>>>
    @@ <function name>
    <<<<
    <lines copied exactly from the function as written, enough of them to occur only once in it, without the /*@ @*/ marks>
    ====
    <their replacement>
    >>>>

Any number of `<<<< ==== >>>>` blocks may follow one `@@` line. A short function may be given whole instead: `code:` in place of
`patch:`, then new helpers, then the complete function. `kinds:` is one line; every `fact` is one line.

## Example

    function: count_and_max
    verdict: rewrite
    kinds: branch-free
    note: `if (v < lim) n++` is guessed wrong half of the time; the sum of the comparison needs no guess
    patch:
    @@ count_and_max
    <<<<
            if (v[i] < lim) {
                n++;
                s->bytes += len[i];
            }
    ====
            unsigned hit = v[i] < lim;
            n += hit;
            bytes += len[i] & -hit;
    >>>>
    <<<<
        return n;
    ====
        s->bytes += bytes;
        return n;
    >>>>
    <<<<
        unsigned n = 0;
    ====
        unsigned n = 0, bytes = 0;
    >>>>

(This one is correct only because `len[i]` may be read for every `i`, and because nothing in the loop reads `s->bytes`.)
