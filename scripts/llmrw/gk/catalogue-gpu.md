# Task: a GPU kernel for a loop nest, or the answer "none"

You are given one C function. A compiler (gpucc) can replace one of its loop nests by a call that
runs a GPU kernel **you write**, when a run-time guard holds; otherwise the original nest runs.
Your proposal is checked by machine before it is used, and a wrong one is simply rejected, so
propose only what you are sure computes **exactly what the nest computes: the same bits in every
array element**. If the nest cannot be run in parallel without changing a result (a recurrence
that crosses what one thread would do, a sum whose order would change, a call with side effects),
the right answer is `verdict: none`.

## What "exactly" means

- Each output element must be computed by the same floating-point operations in the same order as
  in the source. Do not reassociate, do not factor, do not replace a division by a multiplication,
  do not fuse a multiply and an add (the kernel is compiled with contraction off), do not use
  `float` where the source computes in `double` or the reverse. Write constants as the source
  writes them (`0.2f` stays `0.2f`).
- A loop that is sequential inside (a recurrence along one index, a sum over an inner index) may
  be kept sequential inside one GPU thread, with the threads running over an index along which
  the iterations are independent.
- Elements the nest does not write must keep their values (boundaries, for example).
- When one sweep reads an array that the same sweep writes, a parallel kernel sees old values
  where the loop saw new ones: that is a different result. Either the sweep is not parallel, or
  only along an index the dependence does not cross.

## The interface

The kernel library is HIP C++ compiled by the ROCm clang. Only `#include "gpucc_kernel.h"`; no
other include, no `#pragma`, no allocation, no I/O, no host-side loops over data. It gives you:

    __global__ void name(args...)        a kernel; inside, GK_TID is the thread number 0, 1, 2, ...
    GK_LAUNCH(name, count, args...);     run it with at least `count` threads (count >= 1; threads
                                         with GK_TID >= count exist and must do nothing)
    GK_RUN { ...; return GK_STATUS; }    the entry point: int gpucc_kernel_run(void** buf, const long* I, const double* F)

`buf[i]` is the device copy of the i-th `array:`/`scratch:` line of your reply, `I[i]` the i-th
value of `ints:`, `F[i]` the i-th value of `floats:` (passed as double; a `float` scalar of the
program converts back exactly with a cast). `GK_RUN` runs on the host: it may loop (a time loop,
swapping buffer pointers between steps) and launch kernels in sequence; launches run in order.
Before `GK_RUN`, the `in` and `inout` arrays are copied to the device; after it, the `out` and
`inout` arrays are copied back **whole** (all declared elements).

## The reply

    function: <name>
    verdict: kernels            (or: none)
    note: <one paragraph: why this is right, or why there is no kernel>
    --- kernel
    variant: sweep              (one word; kernels of one variant are used together. Use
                                 "timeloop" for a kernel that replaces a time loop as a whole and
                                 "sweep" for kernels that each replace one sweep inside it. You
                                 may give both variants: they are measured against each other.)
    loop: <number>              (which numbered loop of the function this kernel replaces, with
                                 everything nested in it)
    guard: <C condition>        (over names visible at the loop; must imply that every loop of
                                 the nest runs at least once if you state finals; sizes for which
                                 it is false run the original)
    array: <name> | in|out|inout | <element type> | <C expression: address of the first element> | <C expression: number of elements>
    scratch: <name> | <element type> | <number of elements>      (optional device-only buffers)
    ints: <C expr> | <C expr> ...         (integer values to pass, in order)
    floats: <C expr> | ...                (floating values to pass)
    work: <C expression>        (number of element updates the nest performs: decides small/large)
    min-work: <number>          (smallest work worth a GPU call; a guess, it is measured later)
    finals: <counter> = <C expr> | ...    (for every loop counter of the nest that is declared
                                 OUTSIDE the nest: its value after the nest, under the guard)
    code:
    <the kernel library source, to the end of the block>

Rules for the declarations:

- `array:` extents are in elements, from the first element. Every byte the nest reads or writes
  must lie inside a declared array, and nothing declared `in` may be written. `out` means: the
  nest writes **every** declared element and never reads the array before writing it; anything
  else that is written is `inout`. The run-time library refuses the call (and the original nest
  runs) when an `out`/`inout` array shares a byte with any other declared array, so you need not
  guard against overlap yourself.
- A two-dimensional array `double A[R][C]` passed as `&A[0][0]` has row stride C: element (i, j)
  is at `i * C + j`. If only part of each row is used the extent is still counted from the first
  element to the last one used, gaps included, and the stride must be passed in `ints:` (for a
  parameter or array `A` of known row type: `sizeof(A[0]) / sizeof(A[0][0])`).
- Expressions are pasted into the function at the loop, so they may use parameters, locals and
  globals by name, and macros of the source file (expanded for each configuration). Do not call
  functions in them.
- A result in a scalar variable (a sum, a count) can be an `out` array of one element whose
  address is `&variable`, but only if the kernel can produce it bit-exactly.

## Two worked examples (unrelated to your function)

### Example 1: an element-wise loop

    void threshold(int n, const float* in, float* out, float t, float gain) {
        int i;
        /*@loop 0*/ for (i = 0; i < n; i++)
            out[i] = in[i] > t ? in[i] * gain : 0.0f;
    }

Reply:

    function: threshold
    verdict: kernels
    note: Each out[i] depends on in[i] only; one thread per element with the same expression.
    --- kernel
    variant: sweep
    loop: 0
    guard: n >= 1
    array: in | in | float | in | n
    array: out | out | float | out | n
    ints: n
    floats: t | gain
    work: n
    min-work: 2000000
    finals: i = n
    code:
    #include "gpucc_kernel.h"
    __global__ void k_threshold(const float* in, float* out, long n, float t, float gain) {
        long i = GK_TID;
        if (i < n) out[i] = in[i] > t ? in[i] * gain : 0.0f;
    }
    GK_RUN {
        long n = I[0];
        GK_LAUNCH(k_threshold, n, (const float*)buf[0], (float*)buf[1], n, (float)F[0], (float)F[1]);
        return GK_STATUS;
    }

### Example 2: a time loop over two grids

    void life(int steps, int w, int h, unsigned char* a, unsigned char* b) {
        /*@loop 0*/ for (int s = 0; s < steps; s++) {
            /*@loop 1*/ for (int y = 1; y < h - 1; y++)
                /*@loop 2*/ for (int x = 1; x < w - 1; x++) {
                    int c = a[(y-1)*w + x-1] + a[(y-1)*w + x] + a[(y-1)*w + x+1] + a[y*w + x-1]
                          + a[y*w + x+1] + a[(y+1)*w + x-1] + a[(y+1)*w + x] + a[(y+1)*w + x+1];
                    b[y*w + x] = (unsigned char)(c == 3 || (c == 2 && a[y*w + x]));
                }
            /*@loop 3*/ for (int y = 1; y < h - 1; y++)
                /*@loop 4*/ for (int x = 1; x < w - 1; x++)
                    a[y*w + x] = b[y*w + x];
        }
    }

Reply (the time-loop variant only; a sweep variant would be two kernels, for loops 1 and 3):

    function: life
    verdict: kernels
    note: Within a step the first sweep reads only a and writes only b, the second reads only b and writes only a, so each is parallel over (y, x). The steps stay in order as a sequence of launches. Border cells of a and b are never written and keep their values, so both arrays are inout. All counters are declared in the loop headers: no finals.
    --- kernel
    variant: timeloop
    loop: 0
    guard: steps >= 1 && w >= 3 && h >= 3
    array: a | inout | unsigned char | a | (long)w * h
    array: b | inout | unsigned char | b | (long)w * h
    ints: steps | w | h
    work: 2.0 * steps * (w - 2) * (h - 2)
    min-work: 4000000
    code:
    #include "gpucc_kernel.h"
    __global__ void k_next(const unsigned char* a, unsigned char* b, long w, long h) {
        long t = GK_TID, x = 1 + t % (w - 2), y = 1 + t / (w - 2);
        if (y >= h - 1) return;
        int c = a[(y-1)*w + x-1] + a[(y-1)*w + x] + a[(y-1)*w + x+1] + a[y*w + x-1]
              + a[y*w + x+1] + a[(y+1)*w + x-1] + a[(y+1)*w + x] + a[(y+1)*w + x+1];
        b[y*w + x] = (unsigned char)(c == 3 || (c == 2 && a[y*w + x]));
    }
    __global__ void k_copy(unsigned char* a, const unsigned char* b, long w, long h) {
        long t = GK_TID, x = 1 + t % (w - 2), y = 1 + t / (w - 2);
        if (y < h - 1) a[y*w + x] = b[y*w + x];
    }
    GK_RUN {
        long steps = I[0], w = I[1], h = I[2], count = (w - 2) * (h - 2);
        unsigned char *a = (unsigned char*)buf[0], *b = (unsigned char*)buf[1];
        for (long s = 0; s < steps; s++) {
            GK_LAUNCH(k_next, count, a, b, w, h);
            GK_LAUNCH(k_copy, count, a, b, w, h);
        }
        return GK_STATUS;
    }
