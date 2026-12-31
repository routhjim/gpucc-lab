# Using idle cores to speed up a single-threaded program

Part A describes `-fidle-cores`, the compiler option. Part B is the experiment it came from, written before it: what
pays, what does not, and the measurements.

# Part A: `-fidle-cores`

Off by default. With it gpucc looks for work inside a program that is provably independent and lets idle cores do some of it at
the same time. The programmer marks nothing. Without the option the compiler's output is what it was before.

    runtime/build.sh                          # once: libgpucc_idle.a next to the gpucc binary
    gpucc -fidle-cores prog.c -o prog         # links the library
    gpucc -fidle-cores-report prog.c -o prog  # and says what was taken, and why every other call was not
    gpucc -c -fidle-cores a.c; gcc a.o -L<dir> -lgpucc_idle -lpthread -o prog

| environment of the compiled program | meaning | default |
|---|---|---|
| `GPUCC_IDLE=0` | switch it off | on |
| `GPUCC_IDLE_HELPERS=n` | most helpers, 0 to 7 (0 = off) | 3 |
| `GPUCC_IDLE_MIN_US=n` | a part is given away only after its owner has been busy with its sibling for this long | 2 |
| `GPUCC_IDLE_VERBOSE=1` | a line at exit: calls offered, taken, withdrawals, why it ran plain | off |
| `GPUCC_IDLE_ANYCORE=1` | tests only: helpers do not look for idle cores | off |

`GPUCC_IDLE_LIBDIR` tells gpucc where the library is, if not next to it.

## A.1 What is taken

**Calls that write nothing.** Two or more calls in neighbouring statements, or in one expression, to functions that are proven to write
nothing outside their own frame, that are recursive or contain a loop (or call one that does), and of which none needs the result of
another:

    child = tree->sw; retval += perimeter(child, size/2);  child = tree->se; retval += perimeter(child, size/2);  ...

The calls overlap; the statements that use the results run after all of them, in the original order, so floating-point results are bit
for bit those of the plain program. Also taken: both calls in one arm of `?:`, results returned directly, declarations, structures as
arguments and results. A recursive function is compiled three times (plain, cutting down to a given depth, and the entry that
chooses), so its other callers, in this file or another, need no change.

**Loops over a list** (`while (q) { f(q, a, b); q = q->next; }`, also as `for`, counters allowed) whose call writes only members of the
element it is given. A list that ends in a null pointer has no element twice, as long as the calls do not change the links. That no
call reads what another one writes is shown by member: the program contains a test, evaluated by the compiler from the real
structure layouts, that each written member lies elsewhere than each member read, or has a floating-point type the read one does
not have. If the test fails the plain loop runs. It uses the aliasing rule of C, so `-fno-strict-aliasing` switches loops off.

A proof may use functions of the other files when one gpucc command compiles and links them all, as bh needs, and the types those files share
have the same text. Up to 96 files (one wave) are looked at together.

**The proof refuses** a function that stores through a pointer or to a global (or, for loops, to anything but its element), takes the
address of a local, uses anything declared volatile, `_Atomic` or thread-local, has static locals, inline assembly, a
statement expression, a variable-length array or a local type, is variadic, old-style, weak, aliased, or defined twice, or calls
anything not itself proven: so no I/O, `malloc`, `exit`, `longjmp`, `errno`, `assert`, calls through pointers. Of the C library only the
common math functions are allowed. A construct the parser does not know refuses the function. Volatile names are matched by name
over the whole file, which errs towards refusing. `tests/hip/idle/refuse.c` and `loops.c` hold one case per reason.

## A.2 At run time (`runtime/gpucc_idle.c`)

The thread offers calls by putting them on a small queue and does the last of each group itself. Helpers take the oldest call that
has waited 2 us. That is the size test: the owner has then worked on the sibling call for that long. It is an estimate; in a very
lopsided tree a small part can still be given away. What nobody took the owner takes back and does itself. A place whose
regions take under 8 us goes plain for the next 32 to 262,144 calls, then is tried again.

Helpers start only after a region has run for 20 us. Each looks for a physical core with both SMT threads idle for 10 ms, first
on the program's own chiplet, within the affinity mask and the CPU quota, and pins itself there. Every 10 ms it checks that nobody
else uses the core or its sibling, otherwise it withdraws and looks again. After 2 s without work the threads end.

| situation | what happens |
|---|---|
| signal handler installed (any, by any thread) | plain from then on: it could jump out of a region, or run on a helper. `signal` and `sigaction` are wrapped to see it; handlers set by raw system calls or `sigset` before the first region are found in `/proc/self/status`, later ones are not |
| signal without a handler | helpers block all signals; a crash kills the process as before |
| `fork` | the child starts without helpers and gets its own when it needs them |
| `exit`, `pthread_exit` from main | helpers never hold up `exit`; after `pthread_exit` the process ends at most 2 s later than before |
| deep recursion | a helper's stack is as large as the program's limit plus 1 MB; with no limit: plain |
| `errno`, floating-point flags | carried back, the call that is last in the program wins; helpers run under the program's rounding mode |
| `setjmp` | functions that call it or `longjmp` are not proven |
| a program with threads | one thread at a time can have a region; the others run plain meanwhile |
| `-fprofile`, kernel code | the option is ignored with a message |

Visible differences that remain: CPU time (`clock()`, `getrusage`) includes the helpers; glibc takes its multi-threaded paths once a helper
has been started; asynchronous `pthread_cancel` of a thread inside a region is not handled.

## A.3 Results

Unmodified sources, whole program, wall seconds, best of 3; helpers at most 3. The machine was shared; the load is given.

| program | gcc -O3 | gpucc | gpucc -fidle-cores | gain | CPU time |
|---|---:|---:|---:|---:|---:|
| bh (40000 30) | 0.925 | 1.791 | 0.518 | 3.5 | 1.02 |
| treeadd, nodes scattered (part B, section 3; 21) | 0.859 | 1.527 | 0.441 | 3.5 | 0.97 |
| perimeter (11) | 0.439 | 0.521 | 0.333 | 1.6 | 1.06 |

Load average 5.5. All three are then faster than the one-threaded gcc -O3 build, by 1.8, 1.9 and 1.3. On a crowded machine (load 13 to 23, best of 3) bh gained
1.5 to 1.75, the scattered tree 2.1 to 2.3, perimeter 1.2 to 1.5: helpers withdrew, and nothing ran slower than plain. treeadd as shipped was not timed with
the option; by hand it gained nothing (one core already uses the memory bandwidth). 3 million calls on trees of 7 nodes, which are never worth
giving away, took 79 ms instead of 75. Compiling sqlite3.c showed no clear difference (about 1.1 s either way on the loaded machine).

The other Olden programs, zlib, lua, zstd, mbedtls, sqlite, xz, x264 were not timed with the option: nothing of weight is expected there (part B, section 1).

## A.4 What a run-time test could add

Four more programs gained in part B but are not provable: whether two subtrees share a node is a property of the data. The compiler could
test it instead: walk both structures first, mark every node, and run the parallel version only if none is met twice. This is sound when the
compiler can show that (1) the calls store only pointers they found inside their own structure, so each stays in what the walk
marked, and (2) the walk follows every link the calls follow. Cost of such a walk with a bitmap, measured by hand (the nodes lie in allocation order;
scattered nodes would cost a cache miss each, an estimated ten times more):

| program | nodes | walk | the part it guards | reach |
|---|---:|---:|---:|---|
| power | 18,249 | 0.1 ms | 360 ms | **yes.** Links are never written, so one walk serves the whole run. Also needs the two scratch globals `P`, `Q` made private, which is provable: every call writes them before reading. 3.4 by hand |
| tsp | 2,097,151 | 6 ms | 840 ms | **yes.** `left` and `right` are never written, so one walk at the top covers all levels; `next` and `prev` only get nodes of the own subtree. 2.2 by hand |
| bisort | 2,097,151 | 4 ms | 1,050 ms | **partly.** One walk covers `Bisort` of the two halves; `Bimerge` swaps subtrees, so its own two calls would need a new walk at every level. Less than the 2.8 by hand |
| health | grows | - | - | **no.** The work is itself a walk over the same lists, so the test costs about as much as it guards, and lists change every step |
| voronoi | - | - | - | **no.** The halves allocate edges from one global free list and reach them by address arithmetic; there is nothing to walk before the work |

This is an analysis with measured walk costs, not an implementation. power and tsp are the case for building it.

## A.5 Where it is, and tests

`src/idle_rewrite.hpp`: parser, proof and rewrite, on the host, on the preprocessed text (as `-fgpu-offload` does it). `runtime/gpucc_idle.c`: the library.
The hook is `idle_rewrite_pp` in `src/frontend.cu`. The shared header cache for 16 files and more is off with the option, because the proof must see every declaration.

`tests/hip/idle/run.sh` (part of `tests/hip/regress.sh`): all forms, with helpers that take everything they can get; one look-alike per reason, whose
object must equal that of a plain compile; loops; run-time situations (handlers, a handler that jumps out, `fork`, threads, 40,000-deep recursion, `pthread_exit`,
crash, one CPU, no stack limit, no threads); random programs. With `HOSTCXX` more random programs through the rewriter alone, with `TSAN_LIB` ThreadSanitizer.

# Part B: the experiment

Question: can a program with one thread run faster if the compiler lets
other, idle cores do part of its work? Three forms were tried by hand in C, built with gcc -O3 and in part with
gpucc: running a side of a branch early, a helper that only reads ahead, and independent calls at the same time.
Everything is in `scripts/idle/`. Measured 2026-12-31, Ryzen 9 8945HX (two chiplets of 8 cores, 32 MB L3 each, SMT).

## B Answer

- **Running branch sides early does not pay on any program we have.** It breaks even when the condition *and* the
  side each take about 100 to 200 ns, and gives 20% or more from about 400 ns on both. In 28 programs no branch
  was found whose condition is that slow, whose side does not need what the condition computed, and which matters.
- **Independent calls and loops at the same time pay: 2.2 to 3.5 times on the parallel part with 4 threads**, 1.1 to
  3.4 times on the whole program, for up to 50% more CPU time. treeadd as shipped gains nothing. Three of the ten Olden programs look
  provable by a compiler without help (treeadd, perimeter, bh).
- **A helper that only reads ahead gives 1.2 to 1.8 times** where the main thread can be overtaken (trees, arrays of
  lists), nothing on a plain list with little work per node. Its proof is much easier, because it writes nothing.
- **On one core, looking up 16 hash chains in turn made mst's main part 1.8 times faster (2.0 with gpucc)** while using
  *less* CPU time. Three threads of read-ahead gave 1.6. This should come before any threads.

## B 1. Running a side of a branch before the condition is known

Hand-over round trip (`hop.c`): SMT sibling 30 ns, same chiplet 44 to 60 ns, other chiplet 260 ns, helper asleep in a futex
4.4 to 5.5 us. Time over the plain program (`branch.c`); condition of C ns, side of P ns, helper awake on the same chiplet:

| likely side always right | P 50 | 100 | 200 | 400 | 1000 | 3000 | 10000 |
|---|---:|---:|---:|---:|---:|---:|---:|
| C 50 | 1.54 | 1.27 | 1.23 | 1.13 | 1.06 | 1.03 | 1.01 |
| C 100 | 0.85 | 1.03 | 1.00 | 1.02 | 1.01 | 1.01 | 0.99 |
| C 200 | 0.91 | 0.75 | 0.76 | 0.85 | 0.92 | 0.98 | 0.99 |
| C 400 | 0.99 | 0.91 | 0.75 | 0.65 | 0.80 | 0.92 | 0.98 |
| C 1000 | 1.03 | 0.98 | 0.90 | 0.77 | 0.56 | 0.78 | 0.92 |
| C 3000 | 1.04 | 1.02 | 1.00 | 0.92 | 0.81 | 0.52 | 0.78 |

- The saving is at most the *smaller* of the two times, less the hand-over. A long path after a fast condition gains nothing:
  the condition is known before the other core has started. "The path is long" is not enough; the condition must be slow.
- With C = P = 1000 ns: 0.56 when always right, 0.60 at 90%, 0.78 at 50%. Two helpers, one per side: 0.57 to 0.59 at any
  probability, for a third core.
- Isolating the writes: a private copy of a known object costs nothing up to 4 KB, turns 0.51 into 0.66 at 32 KB and into
  a loss (1.20) at 256 KB (C = P = 10 us). For unknown addresses, a log that every load and store goes through costs 1.1 ns
  per access against 0.24 to 0.47, that is 2.7 to 4.7 times, plus the commit. `fork()` as isolation costs 140 us.

**Do real programs have such places?** `longcalls.py` builds a program with `-finstrument-functions` and lists the call sites
whose callee takes 1 us or longer and holds 1% of the run, marking those whose result is tested within five lines. Run on
zlib, lua, zstd, mbedtls, sqlite, xz, x264, ten Olden and eleven Rodinia programs (nn had no data here and says nothing).
The marked sites were read by hand:

| kind | examples | why not |
|---|---|---|
| error check after the real work | `deflate`, `ZSTD_compressBlock_internal`, `sqlite3_step`, `block_encode`, `slices_write` | the code after it uses what the call wrote: a data dependence |
| the test chooses *whether* to do the work | tsp `if (t->sz <= sz) return conquer(t)` | the condition is one compare |
| compute two alternatives, take the cheaper | x264 `slicetype_path_cost` for P and for B | the only real one: about 11% of the run for both, so at most 5% to gain, and both fill the same cost cache |

Limits of this search: it sees slow *calls*, not a slow condition written out in line, and only above 1 us. A
condition that waits for one cache miss (about 95 ns here) is below break-even anyway.

## B 2. A helper that only reads ahead

**Plain list** (`list.c`, 64 MB of shuffled nodes, same-chiplet helper, ns per node):

| main thread touches | work per node | plain | prefetch of the next node | helper | gain over plain | gain over prefetch |
|---|---:|---:|---:|---:|---:|---:|
| node | 0 steps | 95 | 87 | 98 | 0.97 | 0.89 |
| node | 64 | 136 | 97 | 100 | 1.35 | 0.97 |
| node and payload | 0 | 101 | 109 | 99 | 1.02 | 1.10 |
| node and payload | 16 | 116 | 100 | 107 | 1.09 | 0.93 |
| node and payload | 64 | 243 | 148 | 109 | 2.23 | 1.36 |
| node and payload | 256 | 422 | 312 | 269 | 1.57 | 1.16 |

(one step = a dependent multiply, shift and xor, 0.8 ns.) The helper pays the same miss per node as the main thread, so on a bare walk it
cannot get ahead. It helps only when the main thread has work of its own per node, and then a one-line prefetch gets most of it.

**Programs.** The helper can overtake when the structure lets it jump: subtrees of a tree, or an array collected from a list. The main
thread publishes how far it is; the helper takes the next piece the main thread has not reached. See the table in section 3 (`ra`).

**Stale pointers** (`faults.c`): the helper chased pointers while the main thread unmapped the memory and overwrote links with garbage.
Three runs of 20,000 rounds: about 4,700 faults caught in each, the main thread's result always right. A SIGSEGV handler returns
the helper to the start of its region and passes faults of the program itself on. One fault costs 1.3 us, entering a region 2.4 ns.
What remains: a stale list may be a ring (needs a step limit), and a read of device memory or of a `userfaultfd` range has effects.

## B 3. The Olden programs

gcc -O3. `region` = the part worked on, gain over the plain program (minimum of 5 runs; 3 for treeadd-sc), `whole` = whole program, `CPU` =
total CPU time over the plain program. `pf` = prefetching or grouped look-ups on one core. h = helpers.

| program | pf region | ra h=1 region / CPU | ra h=3 region / CPU | par h=1 region / whole / CPU | par h=3 region / whole / CPU |
|---|---:|---:|---:|---:|---:|
| treeadd, as shipped | 0.68 | 0.93 / 1.50 | 1.00 / 2.24 | 0.96 / 0.95 / 1.48 | 1.07 / 0.99 / 2.18 |
| treeadd-sc, nodes scattered | 0.73 | 1.30 / 1.50 | 2.64 / 1.48 | 1.65 / 1.59 / 1.17 | 2.81 / 2.47 / 1.37 |
| perimeter | 1.00 | 1.79 / 1.07 | 1.81 / 1.60 | 1.17 / 1.05 / 1.10 | 3.50 / 1.52 / 1.08 |
| bisort | 1.05 | 1.20 / 1.11 | 1.17 / 1.13 | 1.70 / 1.28 / 1.10 | 2.84 / 1.55 / 1.24 |
| health | 0.95 | 1.24 / 1.56 | 1.23 / 3.07 | 1.25 / 1.22 / 1.14 | 2.42 / 2.20 / 1.45 |
| mst | **1.78** | 1.15 / 1.49 | 1.57 / 2.03 | 1.87 / 1.44 / 1.05 | 3.13 / 1.81 / 1.19 |
| em3d (compute_nodes only) | 1.00 | 1.23 / 1.02 | 1.46 / 1.11 | 1.78 / 1.08 / 0.98 | 3.49 / 1.12 / 0.98 |
| bh | - | - | - | 1.91 / 1.82 / 1.05 | 3.54 / 3.11 / 1.15 |
| power | - | - | - | 1.83 / 1.83 / 1.09 | 3.40 / 3.36 / 1.18 |
| tsp | - | - | - | 1.42 / 1.19 / 1.24 | 2.17 / 1.73 / 1.16 |
| voronoi | - | - | - | 1.63 / 1.36 / 1.16 | 2.34 / 1.64 / 1.50 |

gpucc (hip-port ed3671f), gain of the region / whole: bh with 3 helpers 3.69 / 3.43, mst grouped on one core 2.03 / 1.51, mst with 3 helpers 3.37 / 1.89.

Reading:
- treeadd as shipped gains nothing: malloc hands out the nodes in the order of the walk, so one core already streams them,
  apparently at the limit of the memory (about 44 GB/s, computed, not measured separately). Threads only add CPU time.
- perimeter: the read-ahead code without a helper is at 0.95, so the 1.8 is the helper's work.
- mst: `pf` looks up 16 hash chains in turn, one hop each. It takes 0.71 of the plain CPU time. It and the threads were not combined.
- em3d as shipped spends 90% in a search of a short array that none of this helps; compute_nodes was repeated 20 times to be measurable.
  treeadd repeats its walk 20 times, not 100.

### What a compiler would have to prove

| program | needed | can it be proved from the source? |
|---|---|---|
| treeadd, perimeter | the recursive function writes nothing outside its frame; the results are added as integers | yes, looks easy |
| bh | iterations write only `new_acc` and `phi` of their own body and nobody reads those; the bodies of a list that ends are all different, because the walk does not change `next` | yes, with field-wise alias facts across two files |
| mst | as bh, plus a minimum that keeps the first; but the look-up can `printf` and `exit` | only if such paths make the helper give up |
| em3d | the values written are never read in the same walk, all are `double *` | no |
| power | two file-scope variables are scratch (provable, one copy per thread); the feeders share no node | no: a property of the data; see A.4 |
| bisort, tsp, health, voronoi | the two subtrees are disjoint and stay so while links are rewritten; voronoi also needs its free list per thread | no: a property of the data; see A.4 |

The read-ahead helper needs none of this: only that its loads are harmless (above) and that it writes nothing.

## B 4. Choosing cores, and what a busy machine costs

`rt.c` is the run-time used for all of this, about 200 lines. The main thread posts a call in a slot; if no helper has
started it by the time the result is needed, the main thread takes it back and does it itself. So a helper that is late costs
a compare-and-swap, not a wait. Helpers spin, then sleep in a futex.

Cost of looking (`coreprobe.c`): `sched_getcpu` 20 ns, `/proc/loadavg` 1.1 us, `/proc/stat` 30 us. Starting 3 helpers adds 60 us to a program.
Choice at the start (`ih_pick`): watch `/proc/stat` for 1 to 20 ms, take physical cores on the caller's chiplet with both SMT threads idle.
While running (`IH_WATCH=1`): every 10 ms the *helper* compares its CPU time with the clock and reads its sibling's ticks, and
withdraws if either shows a second user. The main thread only reads a flag.

One helper, speed-up of the region (3 runs):

| situation | power, no watch | power, watch | mst, no watch | mst, watch |
|---|---:|---:|---:|---:|
| core free, same chiplet | 1.83 | 1.82 | 1.80 | 1.73 |
| core free, other chiplet | 1.92 | 1.93 | 1.77 | 1.69 |
| helper is the main thread's SMT sibling | 1.41 | 1.02 | 0.95 | 0.98 |
| helper's sibling computing | 1.81 | 1.01 | 1.39 | 1.00 |
| another process on the helper's CPU | 1.29 | 0.99 | 0.92 | 0.99 |
| helper on the main thread's own CPU | 0.77 | 1.01 | 0.56 | 0.57 |

- The user's SMT rule holds: a sibling gives 0.95 to 1.41 where a free core gives 1.8, and even a sibling that only spins with `pause`
  slowed code bound by the execution ports by 25%.
- With the watch the loss on a busy machine is within the noise, except for a helper on the main thread's own CPU in a program with
  thousands of short parallel parts. Choosing the cores at the start excludes that case.
- For parts of 100 us and longer the other chiplet is as good as the same one.

## B 5. Correctness

Every variant printed the plain program's output (with a checksum of the results where the program prints none) in 6 runs per helper count
(0 to 3) on small inputs with changing spin times, and in every timed run; the gpucc builds in 4. ThreadSanitizer: no report for any parallel
variant or read-ahead variant (4 runs each, 1 to 3 helpers), except health's read-ahead, which reads lists while they change, by design.
The run-time's watch was added after that; mst and bisort were checked again with it (3 runs each, no report).

## B 6. Risks

- Results: a sum of floating-point halves must be joined in the original order (done here); helpers do not inherit rounding mode or `errno`.
- The program's own `fork`, signal handlers, `exit` inside a parallel part, deep recursion on a helper's stack.
- CPU quotas: in a container limited by CPU time, the extra CPU time comes out of the main thread's share.
- gpucc refuses `__thread` today, so the run-time has to stay a library compiled by another compiler, as here.
- Energy was not measured: the counters are readable by root only.

## B 7. What to build, in this order

1. **Grouped look-ups on one core** (mst: 1.8 to 2.0 on the part, less CPU time). For a loop whose body starts with a read-only pointer chase
   that does not depend on the previous iteration: run 16 chases in turn, then the rest of the body in order. No threads, no flag. Medium.
2. **`-fidle-cores`: read-only recursion and independent loops** (since built: part A). First the functions that write nothing
   (perimeter 3.5 on the part, scattered trees 2.8), then loops like bh's (3.5). Small for the first, medium to large for the second (alias facts by field, across files).
   Needs a size test in front: parts under about 1 us must not be handed over.
3. **A run-time test** in front of the parallel version for what cannot be proved, with the plain code as the fallback (A.4): power 3.4, tsp 2.2, part of bisort. Nothing is ever marked by the programmer.
4. **Read-ahead helper**, only where 2 is not provable and the structure can be cut into pieces (perimeter 1.8, health and bisort 1.2). It costs up to
   half a core more CPU time for 20%. Not now.
5. **Branch sides on other cores: do not build.** The break-even is reachable, the programs are not there.

## B Not measured

Whole machine busy with many processes (only one competing process per case), more than 4 threads, energy, SPEC-size inputs, `par` and `pf` combined.
Load average was 3 to 7 during the runs, from other jobs; the chosen cores' siblings were 0 to 15% busy. Shared L3 and memory bandwidth may have been disturbed,
so differences under about 10% mean nothing here.

## B Running it

    export IH_WORK=/some/dir
    scripts/idle/synth.sh build && scripts/idle/synth.sh           # hop, branch, list, coreprobe, faults
    cd scripts/idle && python3 olden.py build && python3 olden.py check
    python3 olden.py time --only bh,mst                            # 3 rounds, variants take turns
    python3 olden.py busy --only power                             # helper's core not free
    python3 longcalls.py five olden                                # calls long enough to hand over
    GPUCC=path/to/gpucc python3 olden.py build --cc gpucc
