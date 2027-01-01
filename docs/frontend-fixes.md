# Wrong code from the front end, found by random programs and the LLVM test-suite

Numbers 1 to 12 were checked to be in the first commit of the compiler (15c7fcf); none came with the AMD port or an optimisation.
The responsible code of 13 is there as well (`memo_bstore`); 14 to 16 were missing features that nobody reported.
They do not depend on `GPUCC_OPT2`. Tests: `tests/hip/constswitch.c`, `frontexpr.c`, `gen_limits.py`, `fuzz_front.py`, all in the gate;
`scripts/suites/multisource.py` for whole programs.

| # | what was wrong | source that hits it |
|---|---|---|
| 1 | in a `switch` on a constant, a `break` or `return` under an `if` ended the chosen case: the cases it falls into were left out | `switch (sizeof(x))`, `switch` on a constant argument of an inlined function, with a fall-through |
| 2 | the same path: case labels inside blocks, declarations at the top of the body, labels in cases not chosen | Duff's device and generated code |
| 3 | case values were not converted to the type of the controlling expression | `unsigned u; switch (u) { case -1:` and `int i; case 0xffffffff:` |
| 4 | `if (0) { ... case 1: ... }` inside a live switch was dropped with its label | macros |
| 5 | full tables: from the 1025th case or `break`, the 513th `continue`, `return` or label on, jumps were lost; `case a ... b` was cut to 257 values | generated parsers and tables, long ranges |
| 6 | `alloca` and variable-length arrays while the expression around them had pushed values: `p[i] = alloca(n)` stored through garbage | oggenc |
| 7 | `'\377'` was 255, not -1 (also `'\x80'`, `'é'`); `L'\x263a'` lost its upper byte | character tables, `c == '\377'` |
| 8 | `c ? a : b` with a constant `c` had the type of the chosen arm, not the common type | `(1 ? -1 : 0u) / 2`, min / max macros with constants |
| 9 | an unsigned bit-field narrower than `int` was `unsigned` in expressions, not `int` | `s.f - 5 < 0`, `-s.f`, `(long)(s.f - 1)` |
| 10 | `a op ((k) \|\| x)` with a known `k` gave `k` instead of 1 | flags tested as constants |
| 11 | `typeof(a + b)`, `_Generic(a + b, ...)` and `sizeof` of a conditional took the type of the first operand | type-generic macros |
| 12 | constant conditions were computed in 64 bits with one signedness: `-1L < 1u` was false, `0xffffffff + 1 == 0` was false | limits and overflow checks on literals |
| 13 | a constant expression of 16 tokens or more, tested as a condition, was remembered as an `int`: code made for it later used the low 32 bits | `if (!((-2 * 255UL) << 48)) { label: ... }` |
| 14 | arrays of variable length kept their stack until the function returned: in a loop, a `goto` loop or a helper inlined into a loop the stack ran out | `for (...) { int v[n]; ... }` |
| 15 | `L"..."` had elements of one byte, in every kind of initialiser and expression | `const wchar_t s[] = L"foo";`, `wcslen(L"foo")` |
| 16 | `++` and `--` on `__int128` changed the address, not the value; an unsigned value was widened to it with its top bit as sign | a loop counter of that type never arrived |

Where the code generator's tables run full now: jumps are chained through an earlier jump to the same place, a full case table emits a part of the
dispatch, and anything else is an error ("a function is too large to compile"), never wrong code.

## A function copied into its caller

Inlining must not change what belongs to the callee (`tests/hip/inlsem.c`; since functions with external linkage are inlined, that is for the
GCC torture programs pr17377, pr19449 and pr34154):

- `noinline`, `noclone`, `noipa`, `cold` and `returns_twice` count on any declaration of the function (`k_mark_noinline`), not only on the definition.
- Never inlined: callers of `setjmp`, `vfork`, `getcontext`, and functions with a `static const` table whose address is seen (one address,
  whichever copy asks). As before: static locals, `alloca`, variable arguments, return and frame address, labels as values.
- The condition of `__builtin_choose_expr` is decided when it is parsed: no variable is constant there, known value or not.
  `__builtin_constant_p` elsewhere may become true by inlining, as with gcc.

Known differences from gcc that stay:

- Bit-fields wider than `int` are computed in their declared type, as clang does; gcc computes in the width of the field
  (`(long)(s.u37 \| s.s20)`). The standard leaves both open. The random programs read such fields through a cast.
- A function called without a declaration returns `int`, also when it is `malloc` or `strchr`: on a 64-bit machine the pointer is cut.
  gcc knows its built-in functions, and rejects such code since version 14. There is no warning yet (gawk of MallocBench).
- `#if '\377' < 0`: plain `char` counts as signed there, also with `-funsigned-char`.
- `__int128`: only `++`, `--`, conversions, `>>` of unsigned values and 64 x 64 bit products use all 128 bits. Other operators compute with
  the low 64 bits, without a message.
- An array of variable length outside any loop is given back only at the end of the function; one in a `goto` loop of a function that also
  calls `alloca` as well.
- Refused with an error or at link time: `T a[n][m]`, `_Complex`, `long double` arguments, a definition without a return type in the old style
  (`f(d) T d; { }`), functions that outgrow the IR buffer (rdopt.c of lencod).

## Open: C that still goes wrong (2027-01-01)

Files of gcc's torture suite (`gcc-c-torture/execute`) that compile and then fail; without a cause: not looked into.

| File | Cause |
|---|---|
| 970217-1 | `int a[i++]` as a parameter: the size is not evaluated |
| 990130-1 | `asm("" : "+r"(*f()))` calls `f` twice |
| 991014-1 | types of more than 4 GB: the size is kept in 32 bits; should be refused |
| align-3 | `__alignof__` of a function ignores its `aligned` |
| 20021127-1 | a function `llabs` of the program's own; gcc uses its built-in one |
| 20010122-1 | `__builtin_return_address(1)` among others |
| bcp-1 | `__builtin_constant_p` |
| pr58943 | |

Also open:
- Inline assembly with the constraint `x` gets a general register; the assembler then refuses the code.
- `enum E : bool` is refused.
- `constant ? x : s.f` with a bit-field `f` of 33 to 63 bits has the type of the field's declaration if `x` is chosen. Everywhere else such an operand
  has the width of the field, as in GNU C (`ty_bf_prec`, `tests/hip/fuzz_widebits.py`).
