# Code-generator fixes from the branchy-rewrite list

docs/llm-rewrite-branchy.md ends with a list of things a hand rewrite of hot functions did that the
compiler should do itself. This file describes the items of that list that belong to the code
generator and what was built for each (branch `cgfix`). Measurements are in the commit messages and
in docs/progress-amd.md once merged; this is the reference for what exists and how to switch it off.

| what | where | switch |
|---|---|---|
| Division and remainder by a constant without `div` | `cg_emit_divmod_const`, `cg_try_divmod_tail` (src/gpu_func_codegen.cuh) | build with `-DGPUCC_CG_NO_DIVC` |
| Several steps of one pointer in a straight run become one | `cgf_bump_chunk` (src/gpu_ir_cgfix.cuh), last in opt2 | `GPUCC_OPT2B` bit 24 (`0x1000000`) |
| Big- and little-endian loads written byte by byte | `cg_try_bytes_load` (src/gpu_func_codegen.cuh) | `-DGPUCC_CG_NO_BYTES_LOAD`; never with `-mcmodel=kernel` |
| `__builtin_expect`: the branch stays a branch, the unlikely arm goes behind the function | `cg_if_expect`, `mark_cold`, `ir_cold_mark`, `lower_x86_warp` | `GPUCC_NO_COLD_LAYOUT=1` (layout only), `-DGPUCC_CG_NO_EXPECT` |
| `noinline`, `cold`, `always_inline` on static functions | inline classification in src/arch_d.cu (`INLF_ATTR_NO`) | `GPUCC_INLINE_TRACE=1` shows the facts |
| File-scope `const` integers used as their values | `cg_mark_const_scalar` (declaration pass), `cg_const_global` | `-DGPUCC_CG_NO_CONST_GLOBAL` |
| `while (n--)`, `while (n-- > 0)`, `do .. while (n--)` on the flags of the decrement | `cg_cond_postdec` | `-DGPUCC_CG_NO_COND_POSTDEC` |
| Brace-enclosed string literals as initialisers (a wrong-code fix) | both initialiser walkers | none |

## Division by constants

Granlund and Montgomery, "Division by Invariant Integers using Multiplication" (PLDI 1994), figures
4.2, 5.2 and 6.2, and Warren, "Hacker's Delight", chapter 10. Nothing comes from a table: the
multiplier is derived in the code generator, on the GPU, with a 128-by-64-bit division written out
bit by bit (`cg_div128`).

- unsigned, power of two: `shr`; remainder `and`.
- unsigned, other: `q = high(m * n) >> s`. When the multiplier needs N + 1 bits and the divisor is
  even, the dividend is shifted first and an N-bit multiplier suffices; otherwise
  `t = high(m' * n); q = (t + ((n - t) >> 1)) >> (s - 1)`. A divisor above 2^(N-1) is a compare.
- signed, power of two: `(n + (n < 0 ? 2^k - 1 : 0)) >> k`, the bias made with two shifts.
- signed, other: `q = (m * n >> (N + s)) - (n >> (N - 1))`, negated for a negative divisor. For 32
  bits the product is taken exactly in a 64-bit register. For 64 bits the IR has only the unsigned
  one-operand multiply, so the signed high half is `mulhu(m, n) - (n < 0 ? m : 0)`: three
  instructions more than gcc's `imul` form.
- remainder: `n - q * |d|`.

Scratch registers RCX, RDX, R10, R11. 32-bit operands are first extended to 64 bits the way their
type says; the optimizer removes the extension where it is redundant.

The constant is seen in two places: where the right operand is a constant leaf or a folded constant
expression (`try_emit_binary_op_imm`), and where it arrived as `push rax; mov rax, C; pop rcx` (a
compound assignment to memory). A constant under a cast, `x / (unsigned)C`, is not seen and keeps
its `div`.

Test: `tests/hip/gen_divconst.py` writes the program (about 1,300 divisors per type times about
3,000 dividends, plus the multiples of every divisor minus one, plus zero, plus one), the gate
compiles it with gcc and gpucc, with opt2 and without.

## Pointer steps

`*d++ = *s++` is already one `lea` and one access per pointer when the pointers live in registers;
what was left is the repetition. `cgf_bump_chunk` looks at a straight run (no branch target inside,
no branch between the two steps), and when a register is only the base of memory operands between
two `lea R,[R+k]`, the first goes, the displacements take it up and the second becomes
`lea R,[R+k1+k2]`. No liveness is needed; `lea` does not touch EFLAGS.

Not covered: steps separated by a branch (`*++scan == *++match && ...`, zlib's `longest_match`).
That needs compensation code on the exit edges, which is an optimizer job (it must insert).

## Byte-order loads

Token-level, like the rotate recogniser next to it: four or eight parenthesized terms joined by
`|`, `+` or `^`, each `[(cast)] BASE[INDEX [+ k]] [<< s]`. BASE and INDEX must be the same
side-effect-free tokens in every term; the offsets consecutive; the shifts either all `8 * k`
(little-endian: one load) or all `8 * (n - 1 - k)` (big-endian: load and `bswap`). The element type
must be `unsigned char` and its load a plain `movzx`; a term shifted by 24 or more must carry an
unsigned cast wide enough, so that every term really is the unsigned byte at its place.

Off with `-mcmodel=kernel`: gpucc does not record `volatile`, and four byte reads of a device
register must stay four reads. In hosted code the same hole exists in principle (a `volatile
unsigned char *` assembled this way); it is the one soundness caveat of this item.

Not done: the store direction (`p[0] = n >> 24; ...`), where the stored value would have to be
proven unchanged by the earlier byte stores; the long-hand 32-bit swap of a register; `movbe`
(target table field `movbe`, once that branch is merged); rotates by a variable count, which need
new IR ops (`rol`/`ror` by CL) in all three emitters.

## `__builtin_expect`

`cg_if_expect` recognises a condition that is, as a whole, `__builtin_expect(X, c)` (also under `!`
and extra parentheses). Two effects:

1. The conditional jump gets the "biased" flag the profile-guided path already had (`mark_biased`):
   if-conversion leaves it a branch.
2. The unlikely arm is marked: `mark_cold` puts `IR_COLD_MAGIC | <target>` into the `aux` field of
   the forward jump that skips it (`if (unlikely(c)) A;` and `if (unlikely(c)) A; else B;`: the
   conditional jump over A; `if (likely(c)) A; else B;`: the jump at the end of A over B).

The IR itself does not change and still means the same read in order; every pass and both host
emitters ignore the mark. The GPU lowering places a marked region behind the rest of the function,
inverts the conditional jump (or drops the unconditional one) and ends the region with a jump back.
This is a layout permutation, correct for any region; a pass that retargets the jump leaves `aux`
behind, and the mark is void. A function with marks is lowered by one lane (`ir_cold_walk`), and its
loop heads are not padded (`GPUCC_LOOP_ALIGN`, profile alignment): the two would have to share one
walk. The walk is a function of its own on assemblers of its own on purpose: handing the kernel's
assembler objects to anything out of line keeps them in memory and made the whole stage 2.7 times
slower.

Not for the kernel model yet (untested there), not in the chunks of a function compiled in
parallel, not for `else if` chains after the first `if`, and not for `?:`, loops or `&&` chains.
Executed instructions change only where an `else` exists (one `jmp` less on the likely path); the
rest is fewer taken branches.

## Inlining attributes

The classifier scans the tokens of the definition in front of the body. `noinline` and `cold`
inside `__attribute__((...))` keep a static function out of line; `always_inline` lifts the token
limit to 1,024 and the "no loops" rule. The call-site budget still applies, so a large
`always_inline` body in a small caller may stay a call. An attribute on an earlier prototype is not
seen.

## `const` integers at file scope

`static const U32 prime = 2654435761U;` was a load from `.data` at every use. The declaration pass
marks such a symbol when `const` is among the declaration specifiers, the type is an integer type,
there is no `volatile`, `weak`, alias or section, and the initialiser consists of literals and
operators only. A use then reads the value from the initialised data at compile time and is a
constant for the folder (`u * prime` becomes `imul` with an immediate, `x / K` goes through the
division above). `&prime` still yields the object.

Not done: expressions that depend only on parameters and constants computed once per function
(`64 - hBits` in zstd's hash helpers): that is common-subexpression work on values, which the
optimizer's value pass is the place for, and hoisting belongs to the loop stage.

## Count-down conditions

`while (n--)` was seven instructions of loop control: load, copy the old value, decrement, store,
test the copy, jump, and the jump back. The decrement's flags already say what the old value was
(borrow: it was 0; "less": it was <= 0), so the condition is `sub n, 1; jb / jl`, and a `while` loop
gets it as a guard in front and again at the bottom: `while (n--) *d++ = *s++;` is six instructions
per byte instead of eleven. Only for a local integer and the three spellings named above.
