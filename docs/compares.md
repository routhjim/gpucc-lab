# Compares and jumps in the finished code

`src/gpu_ir_cmpjmp.cuh` and the copies of tests in `src/gpu_ir_blockorder.cuh` (`GPUCC_CMPJMP=0` switches both off; test `tests/hip/cmpjmp.c`).
`scripts/gccstudy/jumpforms.py DIR` counts the forms in both compilers' code over a directory that `causes.py run` has filled; `jumpforms.py DIR "form"` names the places.

| form | what becomes of it |
|---|---|
| jump to a short test (up to 5 ops in a loop, 2 elsewhere): the top of a loop, its end behind `continue`, an arm behind the loop | a copy of the test that jumps to the likely side. Never more ops than before; one less where that side is taken |
| `cmp A; jg X; cmp A; jge Y`, also with the second one at X if only that jump leads there | the second compare goes, the flags are still there. In memory only for ordinary accesses, with no store in between |
| `a != b`, `a == b` of floating-point values as a condition: `setne; setp; or; jne` | `jp; jne` |
| an 8-bit value extended, or loaded and extended, for a compare alone | the compare has 8 bits (`IR_CMP8_RI`, `IR_CMP8_RR`, `cmp mem, r8`) |

Figures (2027-01-01, 174 programs): the first version changed 101 programs, mean instructions -0.11% with Ptrdist ks at +22.8%: the copied jump made a second loop head,
and the empty ops that align it ran in every round, because the test still fell into it. Repaired (`OBO_MANY`); then on 15 chosen programs: heapsort -12.1%, Treesort -7.0%, nbench -2.1%,
Lua -1.0%, SQLite -0.2%, ks level, none above +0.5%. SQLite: compile time the same, code +0.8%.

All 174 programs with the repaired version (before the merge with value numbering): 103 change, instructions -0.34%, none above +0.5%; cycles +0.83% on a busy machine, median of the changed ones +0.1%.
The twelve worst in cycles run again one at a time: -0.44%, eight of them level or faster. Open: heapsort (-12% instructions, cycles -2.6, -2.3, +10.2, +7.3% in four runs) and Olden mst (+19.6, then +9.2% at -0.5% instructions):
look at where the copied tests put the branches.

**What the scan says about the 5.0 points of `docs/causes.md`**: the classical small forms add up to about 1.5 points. The rest of the extra compares and branches
is code that runs more often: loops gcc writes out or turns into something else, conditions it joins. Largest: both Dhrystones (Func2, Proc0, Proc2), dt (gcc runs its loop two elements at a time),
yacr2 `SegmentFree`, ks, llubenchmark, Treesort `Insert`, enc-pc1, `ack`.

Left, in order of use:
1. Conditions as values (0.3 points, 19 programs): `return a < 0;` in front of a test of the result, `cmp; setl; movzx; ret` (chomp `equal_data`, methcall, Dhrystone Proc0).
2. Blocks moved behind the function although they always run (enc-pc1 `code`, pi, anagram, 8b10b): a wrong guess of the block order; needs better guesses or profiles.
3. A block with two or more ways in whose first op settles nothing, ending in `ret`: copies of up to 4 ops exist (`OBO_DUP`); `fib`-like functions have 5 with the restores.
4. `x != 0` in McCat bisect `sturm` keeps `setne; setp; or; jne` (10% of its instructions): only with the `fabs` arm and only without `GPUCC_FPCONST=0`. Not understood; the liveness of rax / r11 in front of the arm is the first place to look.
5. drop3: `movzx esi, ax` in front of several tests of its bits; `a == b` of floating-point values as a value with `cmov` behind it.

**bisort** (+5% cycles since 066277f, item 3 of the task): noise. Three runs each in turn, with and without `GPUCC_BLOCKCSE`: lowest 3.28 and 3.32 G cycles, 3.41 and 3.57 G instructions.
