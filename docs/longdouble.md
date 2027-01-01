# long double: the 80-bit format of the x87

`long double` (and `_Float64x`) has 64 bits of mantissa, as with gcc, in 16 bytes aligned to 16. `_Float128` is another type and stays what it was: computed in double precision, with a warning,
and refused where another file or the C library would see it.

## Values live in memory

An expression of type `long double` leaves its value in a 16-byte frame slot (or where the variable is) and the address in RAX, as `__int128` does. So everything that moves structures of 16 bytes
(assignment, arguments, initialisers, `?:`, inlining) works without knowing the type. No x87 register lives longer than one operation, so there is nothing to allocate and no stack that could overflow.

One op, `IR_X87`, does all the work. `r1` says what; the addresses stand in fixed registers:

| what | code |
|---|---|
| `+ - * /` | `fldt [rcx]; fldt [rax]; faddp; fstpt [rdx]` |
| negation, `fabsl`, `sqrtl` | `fldt [rax]; fchs / fabs / fsqrt; fstpt [rdx]` |
| from double, float, long | `fldl / flds / fildll [rax]; fstpt [rdx]`; unsigned long: 2^64 added when the top bit is set |
| to double, float | `fldt [rax]; fstpl / fstps [rdx]` |
| to integers | `fldt [rax]; fisttpll [rdx]` with SSE3; for the generic target the rounding mode is set and set back (`fnstcw`, `fldcw`, `fistpll`); unsigned long by way of 2^63 |
| `== !=` | `fucomip`, and the parity flag: a NaN is unequal to everything |
| `< <= > >=` | `fcomip` with the operands turned so that `seta` / `setae` is false for a NaN |
| result of a call, of a function | `fstpt [rdx]` behind the call, `fldt [rax]` in front of the epilogue |

To the optimizer it is what `rep movsb` is: it reads and writes memory through registers, anywhere; it is not removed, moved or doubled; stores in front of it stay. That costs the values around it some
optimizations, and a loop over `long double` is about as fast as gcc -O1. Keeping values on the x87 stack inside one expression would be the next step.

## Calling convention (SysV)

Passed on the stack, 16 bytes aligned to 16, also through `...` (`va_arg` takes it from the overflow area, aligned). Returned in `st(0)`. A structure whose only member is a `long double` is returned in `st(0)` too and passed on the stack.

## Constants

A literal is converted from its text, exact to 64 bits, rounded to even (`fp80.hpp`: decimal digits as a big number, multiplied or divided by the power of ten; hexadecimal directly). The code stores its two halves into a slot.
Static initialisers are evaluated in the same 80-bit arithmetic in software (`+ - * /`, negation, conversions, comparisons), which is compared with the processor's in a host test.

## Library

`sinl`, `printf("%Lf")`, `strtold` and the rest are called as by gcc. `fabsl` and `sqrtl` are computed in line. `<float.h>` has the limits of the format.

## Not done

`_Complex long double`; `long double` operands of inline asm (`t`, `u` constraints); `_Float128` arithmetic.

## Tests

`tests/hip/fp80_check.cpp` (host: software arithmetic and literals against the x87), `tests/hip/longdouble.c`, `tests/hip/fuzz_longdouble.py`: random expressions, conversions, comparisons with NaN and infinities, calls in both directions between gcc's and gpucc's objects,
bit for bit.
