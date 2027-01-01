# _Complex: a design (not built)

Today every `_Complex` is refused. What refuses whole programs: gcc's torture files (8), `<complex.h>` users, some FFT code. Three types are enough: `float`, `double` and `long double _Complex`;
complex integers (GNU C) stay refused.

## Values

`TY_C32`, `TY_C64`, `TY_C80` with sizes 8, 16, 32 and the alignment of the part. A value is the address in RAX of two parts in memory, as with `__int128` and `long double`: they join `ty_is_agg` and a
predicate `ty_is_complex`, and assignment, arguments, initialisers, `?:` and inlining of structures work at once. `ty_is_arith_w` takes them in, `ty_usual_arith` gives the complex type of the larger part.

Loading and storing parts with the existing SSE and x87 ops keeps everything visible to the optimizer: no new IR op. A later step can keep `float _Complex` and `double _Complex` in pairs of registers:
the slots of a local are already two plain `double`s that `gpu_ir_xslot` can put into registers.

## Operations

| what | code |
|---|---|
| `+ -` | part by part; a real operand has no imaginary part: `x - z` is `(x - re, -im)`, not `(x - re, 0 - im)` (the sign of zero) |
| `*` | `ac - bd`, `ad + bc`; if both parts are NaN, `__mulsc3` / `__muldc3` / `__mulxc3` of libgcc (Annex G, gcc's default); by a real number part by part |
| `/` | `__divsc3` / `__divdc3` / `__divxc3`; by a real number part by part |
| `== !=` | both parts; `<` is an error of the checker |
| `-z`, `~z` | both signs, the sign of the imaginary part (conjugate) |
| `__real__ z`, `__imag__ z` | lvalues: the address, plus the size of a part; of a real number: itself and 0 |
| casts | real to complex: imaginary part +0; complex to real: the real part; to `_Bool`: either part is not 0 |
| `++ --` | the real part |

With `-ffast-math` the product needs no test and the quotient no call.

## Calling convention (SysV)

`float _Complex`: one eightbyte of class SSE, both parts in one XMM register. `double _Complex`: two eightbytes, two registers. `classify_sysv_agg` finds both if the type is described as two fields.
`long double _Complex`: on the stack, returned in `st(0)` and `st(1)` (real part first): two `IR_X87` stores behind the call, two loads in the reverse order in front of a return. `ty_in_st0` must not take it.

## Constants

Literals with the suffix `i` or `j` (`2.0i`, `1.0fi`): the lexer marks them, the value is `(0, x)`. `__builtin_complex(a, b)` (`CMPLX`) and `__extension__ 1.0iF` (`_Complex_I`) build on that. `FConstVal` gets
a second value: `FConstEval` works on pairs where one operand is complex, with the product and quotient formulas of Annex G, and `emit_global_complex` writes two parts, like `emit_global_f80`.

## Library

`csqrt`, `cexp` and the rest are ordinary calls. `creal`, `cimag`, `conj` and their `f` and `l` forms in line (`gpu_builtins.cuh`), `cabs` as a call. `printf` takes parts only.

## Order of work and tests

1. Types, parser (`_Complex` before and after the type words), checker, load and store, `__real__`, `__imag__`, `+ -`, casts, compare. 2. Calls and returns. 3. `*` and `/`. 4. Constants and static initialisers. 5. The
builtins. The model for the tests is `fuzz_longdouble.py`: random expressions with zeros of both signs, infinities and NaN, bit for bit against gcc, and calls in both directions between objects of both compilers.

What can go wrong quietly: the sign of zero in mixed operations (never convert the real operand to complex first), `float _Complex` in `...`, and a complex result that an inlined function returns from a
slot that is reused.

## The other open items around this work

- Builtins refused with their name: `__builtin_setjmp` / `longjmp`, `va_arg_pack`, `apply`, `cpu_supports`, `LINE`, the overflow builtins with an `__int128` result; macros `__BASE_FILE__`, `__INCLUDE_LEVEL__`, `__TIMESTAMP__`.
- Atomics: `or`, `and`, `xor` without a use of the result as one `lock or`; 16 bytes (docs/atomics.md).
- long double: variables live in memory; the next step would keep a running sum in an x87 register (docs/longdouble.md). `__bf16`.
- `GPUCC_O2_CHECK=1` stops on `correct/negzero.c`, `fpsum.c`, `fpagain.c` ("the memory stage changed a value"): the check or the optimizer is wrong, not looked at.
