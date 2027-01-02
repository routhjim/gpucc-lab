# Front-end facts per IR op ("F") and what the optimizer does with them

Step 3 of [gcc-gap-plan.md](gcc-gap-plan.md). The code generator knows things about every op it
emits that the x86-level IR cannot express: what kind of C object a load or store touches, how deep
in loops the op sits, whether the source marks its path as unlikely, whether a called function can
write memory. They travel in a side array and the optimizer reads them.

## The array

One 32-bit word per IR op, parallel to the IR arena (`d_ir_facts` in `src/arch_d.cu`; the encoding
is `IRF_*` in `src/common.cuh`). Word 0 means "nothing known", and a pass that gets no array behaves
as if every word were 0.

| bits | meaning |
|---|---|
| 0-2 | loop depth in the source, 0-7 (7 = that or deeper). An inlined body adds its own loops to those around the call; the chunks of a function that is compiled in parts start at the depth of the place they are cut from |
| 3 | cold: the source marks the path as unlikely |
| 4-6 | on a load or store: type class of the lvalue. 0 = unknown access, see below |
| 7 | class 1-7: the struct id is the type id itself (otherwise a hash of it). Class 0: `IRF_NONVOL`, see below |
| 8-18 | struct id: the struct type whose direct member the lvalue is (0 = none) |
| 19-31 | byte offset of that member in its struct |
| 4 | on a call: the callee writes no memory the program can read back |
| 5 | on a call: the callee takes nothing and returns the same pointer every time |

Type classes: 1 `short`, 2 `int`, 3 `long` / `long long`, 4 any pointer, 5 `float`, 6 `double`,
7 "ordinary access that may alias every type" (character types, `_Bool`, `long double`, a member
reached through a union; and everything when type-based rules are off). Signed and unsigned variants
share a class and an enum has the class of the integer type of its size.

**Class 0 is the default and it is a prohibition**: nothing is known about the access. It may touch
an object of any type and it may be volatile, so no pass may remove it, move it or merge it with
another. Everything the code generator emits without describing it has class 0: struct copies,
bit-field reads and writes, `va_arg`, inline-asm operands, accesses through a segment prefix, the
loads and stores of the frame (those the optimizer understands by their address).

One thing can be known about a class 0 access: that nothing volatile was named in its statement. The recorder then
sets bit 7 (`IRF_NONVOL`; `irf_nonvol()` asks for it or a class). The frame-slot stage splits a slot
(`GPUCC_OPT2B` bit 15) only if every direct access has it, because splitting changes the number of accesses.

The recorder (`X64IrRec::emit_ir`, `src/gpu_ir.cuh`) writes the word of every op: the loop depth and
cold bit that are current, plus the access part handed to it for the next op, which it keeps only if
that op is a load, a store or a call. `emit_load` / `emit_store` take the access part as a
parameter; a call site that does not pass one produces class 0.

Cost: 4 bytes per IR op next to its 16 (measured numbers in docs/progress-amd.md). The array is
allocated with the arena, never cleared (every op the optimizer sees was written by the recorder or
copied with its word by the stitcher of split functions), and absent with `GPUCC_FACTS=0` and with
the lean parsers (`GPUCC_ENABLE_LEAN`, `GPUCC_DUAL_LEAN`), which do not record facts.

## Where the access facts come from

`ExprVal::af` describes the access path of an lvalue while the code generator follows it
(`FXA_*`, `fx_acc`, `fx_member` in `src/gpu_func_codegen.cuh`):

- a variable, `*p` and `p[i]` start a path; `a[i]` on an array stays on the array's path;
- `.m` and `->m` on a struct set the struct id and offset of `m` (so the fact always names the
  innermost struct of the path); `->` starts a new path first;
- a member of a union, and a member found through an anonymous struct or union, marks the path:
  everything below it has class 7 and keeps the struct id it had above the union, if any;
- a bit-field has no facts.

### volatile

(Volatile *locals* do not depend on the facts, except for a volatile type name: their declaration leaves an `IR_FRAME_KILL` marker with r1 = 2 that names their
bytes, and the frame-slot, address-slot and remembered-memory stages leave those alone. Two gaps: a parameter declared
volatile gets no marker, and a load whose value nobody uses, `(void)x;`, is still removed.)

The type system drops the qualifier, so volatility is tracked by names and places (`k_fx_vol` in
`src/arch_d.cu`, one thread per token, repeated until a round adds no name):

- a `volatile` keyword, an `__auto_type`, a volatile type name used as a type, or a `typeof` whose
  operand names something volatile is a *place*. Each place marks its block of 8 tokens. A function
  body, or an inlined body, that is compiled from a marked block gets class 0 on every access. This
  covers volatile locals, casts such as `*(volatile T *)p` and the kernel's `READ_ONCE`.
- a place in a parameter list marks the function body that follows.
- a place at file scope makes the identifiers of its declaration volatile: as variables and
  functions, as members, and as type names if the declaration is a typedef. A place inside a struct
  body makes the names up to the `;` volatile members; one in a block of a function does not (its mark covers the
  function, and `volatile unsigned char *p` in one helper used to make every member `p` volatile). Only declared
  names count: not the type names and tags of the declaration, nor what stands in its parameter lists, `typeof`,
  attributes, brackets or initialisers. These names go into a Bloom filter (65,536 bits, two per name and kind).
- a volatile type name and a `typeof` depend on names found before, so the pass runs in rounds. A round reads the filter
  as the round before left it, never the one it is filling. Until 2026-12-31 it read the latter: how far a chain of
  typedefs got was a matter of timing, and one binary gave different code for the same command
  (docs/progress-amd.md).
- while a statement is compiled, looking up a volatile variable or member name ends the
  classification for the rest of that statement (`fx_plain`): every access emitted after it has
  class 0. Statements inside a statement expression do not start afresh, and after an inlined body
  the caller's statement goes on in the state it was in.

The rule is by name, not by object: a member `trap` declared volatile in one struct makes every
member of that name volatile, in every file of the same wave (`--batch-size`), so a file's code can depend on which files
it is compiled with. That is the price of not having the
qualifier in the types; it errs on the safe side.

What this does not catch: an object that is volatile only through a pointer whose volatility was
cast away earlier and reached through a plain name (undefined behaviour in C).

### Cold marks

- the unlikely arm of an `if` whose condition is `__builtin_expect(...)` (the analysis is
  `cg_if_expect` of docs/cgfix.md, which also places such arms behind the function);
- an arm of an `if` that ends in a call to a function that does not return. This goes by name:
  `abort`, `exit`, `_exit`, `_Exit`, `__assert_fail`, `__assert`, `longjmp`, `_longjmp`,
  `siglongjmp`, `__stack_chk_fail`, `panic`, `quick_exit`, `__assert_rtn`, `pthread_exit`.
  The conditional jump of such an `if` is also marked as going one way, so that if-conversion leaves
  it a branch.

### Calls that write nothing

Also by name, hosted code only, and only when the file does not define the function itself: `strlen`, `strcmp`, `strncmp`, `memcmp`, `strchr`, `strrchr`,
`strstr`, `memchr`, `strcasecmp`, `strncasecmp`, `strspn`, `strcspn`, `strpbrk`, `strnlen`, `abs`,
`labs`, `llabs`, the `<ctype.h>` functions and their table accessors, `__errno_location`, `fabs`,
`floor`, `ceil`, `trunc` and their `float` variants. Functions that set `errno` are not on the list.

### Calls that return the same pointer

`__ctype_b_loc`, `__ctype_tolower_loc`, `__ctype_toupper_loc` (behind `isspace()` and its relatives) and `__errno_location`
(behind `errno`), hosted code only and not when the file defines the name itself: one call in front of a loop serves the
loop (`src/gpu_cg_constcall.cuh`). The code generator does it itself when the loop ends, before the optimizer sees the code, so a
loop without another call then has every register. In files whose live code names one of these functions every loop
gets eight dead ops and a frame slot in front of it; at the end of the loop the function of the first such call that is not on a cold
path moves there, and its calls in the loop become loads of the slot. The call in front of an inner loop moves on in front of the
outer one the same way. What the pointer points to is loaded as before.

- Not when control can enter the loop past its top (a label in it, a `case` of a switch around it).
- One function per loop: a second one stays, or moves out of an inner loop only.
- The call is now made when the loop would not have reached it. It has no effect, and costs about a nanosecond per loop entry.

SQLite's shell (`quickscan`, one call per character of the input): -2.8% cycles, -0.9% instructions over the whole program.
`GPUCC_FE_OFF=8` switches it off. Tests: `tests/hip/constcall.c`, `tests/hip/fuzz_tricks.py`.

## Aliasing rules

`irf_may_alias()` in `src/common.cuh` answers "may these two accesses overlap" for two fact words
when nothing is known about the addresses. An access of class 0 may overlap anything. Otherwise:

- **R1, type classes.** Both have a class other than 7 and the classes differ: no overlap. This is
  C11 6.5p7: an object is accessed through an lvalue of a compatible type, the signed or unsigned
  variant of it, or a character type. The classes merge every pair of types that rule allows to
  alias, and more (all pointer types are one class; `long` and `long long` are one class).
- **R2, members of one struct type.** Both name a member of the same struct type at different
  offsets: no overlap. Two objects of one struct type are the same object or disjoint, and direct
  members of one object are disjoint. This holds for character-typed members too. The struct id is
  the type id itself for type ids below 2047 and a hash above; with a hashed id "the same type" is
  not certain, and the claim is then made only where R3 would make it.
- **R3, members of different struct types** (`GPUCC_OPT2B` bit 21, **off by default**: it changed
  no instruction count on the five benchmark programs). Both name a member, of
  different struct types, and neither has class 7: no overlap. An lvalue `p->m` designates a
  member of an object of `p`'s struct type; because a fact names the innermost struct of its path,
  neither struct can contain the other's member at the place in question. GCC and Clang make the
  same assumption (access paths, struct-path TBAA). It is what breaks code that reads one struct
  type through a pointer to another one with a common initial sequence without going through a
  union; such code needs `-fno-strict-aliasing` with those compilers as well.

A union member access is no evidence of distinctness under any rule: it has class 7, and the only
struct id it can carry is that of a struct *around* the union.

**Where the rules are off.** Under `-fno-strict-aliasing` and with `-mcmodel=kernel` the code
generator gives every described access class 7 and no struct id, so R1, R2 and R3 cannot fire. What
remains is what needs no types: two accesses through the same base register do not overlap if
their byte ranges do not, and a store into the frame does not touch what a pointer can reach unless
the address of that part of the frame was taken (below).

## Remembered memory (`o2m_stage` in `src/gpu_ir_opt2.cuh`)

What the value pass does for frame slots within a straight run, for memory reached through a
pointer and for frame slots across joins. A table of up to 12 locations `[base register +
displacement]` per chunk whose content is known to equal a register:

- a second load of a location takes the value from a register that still holds it;
- a load after a store takes the stored register (with the extension the load would have done);
- if no register holds the value any more, but one was free from the first access to here, the
  value is parked in it: a `mov` goes into a dead slot (a NOP) behind the first access, as close to
  it as possible so that the copy coalesces with the load. The register is a call-clobbered one, or
  a call-preserved one that the function saves anyway (so a value can also be kept across a call).
  An XMM value is parked only if the first access is a store: scalar floating-point code changes its
  operands in place, so each further use needs a copy of its own, and a load can become the operand
  of its reader (combiner.md);
- a store through a pointer that is overwritten by a store to the same place, at least as wide,
  before anything can have read it is removed.

Which loads and stores take part:

- through a pointer: those with an access class (not class 0);
- in the frame: those of a slot outside the part of the frame whose address is taken anywhere in
  the function (the union of the objects of all `lea r,[rbp+d]`; everything if RBP is used as a
  value in any other way). Such a slot needs no facts: nothing but its own loads and stores can
  reach it, and calls cannot change it.

- floating-point values also in the other part of the frame, which a pointer may reach
  (`GPUCC_XMEM=0` switches this and their parking off): accesses with an access class, in functions
  without a volatile object. Such an entry (`O2M_F_ESC`) ends like one behind a pointer: at a call
  that may write, and at a store its fact word does not rule out. Two places in the frame are
  compared by their bytes.

Worth of the last point (instructions, cycles; two builds): power -0.3% and -1.7%, -5% and more; whetstone -15%, -6%; oourafft -0.2%, 0;
bh, almabench 0. Before it was built, samples of 45 floating-point programs were searched for reloads of a
value known in the same run of code: none worth naming in PolyBench (deriche 0.9% of the instructions),
lavaMD, nbody, spectral-norm, himeno. almabench shows 16%, but its values live across calls. Tests:
`tests/hip/xmem.c`, `tests/hip/fuzz_xmem.py`.

A location is filed under the register its base register is a known distance from (`mov t,p;
add t,8; load [t]` and `load [p+8]` are the same location): the stage keeps that relation itself for
copies, `add` / `sub` of a constant and `lea`, because it runs in front of the value pass that would
fold such addresses. What ends an entry:

- a store that may overlap it: through the same base by the byte ranges, otherwise by
  `irf_may_alias()`; a store of class 0 overlaps everything not known to be disjoint by address;
  a pointer store never ends a frame entry, a frame store ends the pointer entries only if it lies
  in the escaped part; an indexed store into the frame ends everything;
- a call, unless its fact says it writes nothing; `rep movs` / `rep stos`; a vector store; any
  memory op the stage does not know. (Frame entries survive these.)
- a new definition of the base register (`add r,c`, `sub r,c` and `lea r,[r+c]` move the
  displacement instead);
- a jump target, for the entries made before the first jump that reaches it, and for all entries
  if a jump from behind reaches it. So an entry lives across the join of an `if` / `else`, but never
  into a loop or around one. Registers that took the value behind the first of those jumps are
  forgotten at the label.

**Named objects** (`GPUCC_GLOBMEM`, on; tests `globmem.c`, `fuzz_globmem.py`). The address of a global is made anew at every access, often in the same
register, so an entry filed under that register ended with the next access. A location whose base is `lea r,[rip + sym]` or an address from the GOT
(and what is a known distance from it) is filed under the symbol instead. Two accesses through different symbols do not overlap, elements of
arrays with a variable index included, unless one symbol may share its storage (`IR_SYM_SHARED`: an alias, a name given in assembler, a weak symbol, everything
under `-mcmodel=kernel`). A pointer is compared with a global by `irf_may_alias()` as before. In loops, `o2p_syms` puts the addresses of the objects that
the loop loads and stores in front of it, and they are places like any other. flops-2: 3.15 -> 1.0 times gcc's cycles; enc-pc1: -26% instructions.
`GPUCC_O2_CHECK=1` computes the address of a named object, so it follows values through one from register to register. The random programs use aliases;
gcc from -O1 on may miss that two such names are one object, so build the reference with `-DNO_ALIAS` (the alias is then a macro).

**Across the arms of an `if`, and over the whole function** (`GPUCC_GLOBSLOT`, on; 0 switches it off; numbers in [hunt.md](hunt.md); `src/gpu_ir_globslot.cuh`; tests `globslot.c`, `globsync.c`, `fuzz_globmem.py`). `ax = x; if (x != 0) ax = x * bx; tmp = ax;` with globals: the store in the
arm ends at the join what is remembered. Up to 32 places (an object, an offset, one width; general registers) get a frame slot beside their memory, and `k_vreg` gives the slot a register. Forward over the flow of control: where
does the slot hold what the memory holds; a load there reads the slot, every other access writes it too if somebody reads it later, and where only the way into a loop lacks the value it is loaded in front of the loop. Backward: where is
the place stored again on every way before anything can read it; a store there goes. No store is added or moved. A place that holds one constant on every way gives its loads that constant, and so do copies of a register set before a join.
Accesses of class 0 (volatile, atomic), calls, asm and everything the stage does not know end the forward part and need the memory; so do pointers by `irf_may_alias()`, and names that may share storage. An index stays in its object. Functions with
vector code are left alone.
Two faults were found when it was switched on (random programs, 2027-01-01): a constant was followed upwards through a copy without asking whether a loop brings
another value back to the copied register, and a zero (made by `xor`, which writes the flags) was put between a comparison and its reader.

A store is only removed if, since it, there was no load that may overlap, no call, no jump and no
jump target.

The stage runs once per function, at the top of the first round that starts with the frame-slot
stage done. That round's liveness is exact, which the choice of a register to park in needs, and its
value pass and dead code removal - due anyway after the frame-slot stage - take what the stage turns
into register copies. So the stage costs its own scan and no round of the driver (an earlier version
that ran behind the value pass cost one or two liveness runs on every function it changed: +47 ms
on the SQLite compile instead of +10). Every live range it lengthens it enters in the liveness array,
which therefore still covers the code for the passes that follow in the same round.

Each lane scans its chunk and then, as the push / pop pass does, a range shifted by half a chunk, so
that a chunk boundary inside a loop body does not cut every iteration's knowledge in two (zlib: all
of its gain). `GPUCC_OPT2B` bit 27 restricts the stage to code inside loops (by the facts); that is
off by default, it saves 1 ms on SQLite and loses the gain on Lua.

Access facts end where ops start to move: behind loop inversion and `o2p_stage`, in front of the loop stage, the driver
clears the access part of every word (loop depth and cold bit stay, they describe the place).

What it is worth is less than the study estimated (numbers in docs/progress-amd.md): in code that
was generated one expression at a time, a repeated load mostly turns into a register copy, which
is cheaper but still an instruction; it disappears only where the copy can be propagated into its
readers.

## Loops (`o2p_stage`, `src/gpu_ir_loopmem.cuh`)

Nothing that `o2m_stage` remembers lives through a loop. This stage looks at the innermost loops alone: a place `[r + d]` that the loop
reads in every iteration is loaded into a free register in front of the loop, every load of it becomes a copy of that register,
and every store to it stays and writes the register too. What it saves is the wait: `++s->pos` in iteration n + 1 reads what iteration n
stored, and the core needs several cycles to hand a store to a load. The number of instructions hardly changes.

- **The stores are not moved to the exits.** That needs an op on every exit and a proof, per exit, that the source has stored on
  the way there (C11 allows no store on a path that has none). Tried by hand on `deflate_slow`: keeping the loads away gives -4.9%
  cycles on zlib, keeping both away -6.0%.
- **Aliasing**: every access of the place has the same fact word and width; no store in the loop may overlap it (same base: byte
  ranges; else `irf_may_alias()`, rules R1 and R2, so nothing between different types under `-fno-strict-aliasing`; a store into the frame
  counts where an address was taken). No calls, no vector code, no access of class 0 through a pointer (it may be an atomic one, and
  nothing may be loaded in front of an acquire).
- **The load must be safe** where the source would not have made it: accesses that are certain once the loop is entered cover the place
  or enclose it within a page, or one of them is a later member of the same object. The stage runs behind loop inversion for that:
  the body of `while (c) ...` is then certain to run where the load stands. Loop inversion carries the fact words along.
- **Registers**: one that the loop does not name and that is free at its top. First come places that the loop also stores; places it
  only reads take a register only if another one stays free.
- **Order**: liveness, the stage, value pass, dead code removal and coalescing for the functions it changed.

zlib: -9.1% cycles at the same number of instructions (`deflate_slow`: `strstart`, `prev_length`, `ins_h`); 70 of 1743 functions of SQLite change; 2 ms
more for sqlite3.c. `GPUCC_LOOPMEM=0` switches it off. Left: places `[r + i * s]` with an `i` the loop does not change, loops with calls.
Tests: `tests/hip/loopmem.c`, `tests/hip/fuzz_tricks.py`.

## Loop depth and cold marks in the frame-slot stage

- An access on a cold path counts nothing towards the priority of its frame slot (`GPUCC_OPT2B`
  bit 26), so a slot that is only touched there stays in the frame and takes no register.
- The loop depth of the facts can replace the depth the stage derives from backward jumps (bit 25,
  **off by default**). It is the source's nesting and misses loops made with `goto`, such as an
  interpreter's "start the next function" jump; on Lua it ranked worse (+1.9% instructions) and it
  was neutral elsewhere.
- The conditional jump of an `if` with a cold arm is marked as going one way (the mark
  `-fprofile-use` sets from measurements): if-conversion leaves it a branch instead of running the
  rare arm's code every time.

- A jump of the dispatch of a `switch` carries `IRF_SWITCH` (bit 8 of a jump's word). The dispatch stands behind the cases, so these jumps go
  backward; the loop depths of the frame-slot stages leave them out.

## Rules for other passes

- An op that is rewritten in place keeps its word. An op that becomes a NOP keeps its word.
- **A pass that writes a load, store or call to an index other than its own must copy the word of
  the op it moves, or clear the access part of the word at the new index** (`F[i] &=
  IRF_PLACE_MASK`). A stale access part on a memory op is a silent wrong-code bug.
- The fact words end behind loop inversion and `o2p_stage`, in front of the loop stage and the combiner, but "this access is not
  volatile" does not: the recorder also sets `IR_FL_PLAIN` (bit 1 of `IrOp::flags`) on every load and
  store that gets an access class, and that bit moves with the op. A pass that builds a memory op from
  another one takes the bit from the op whose access it is, never from the slot it writes to. Without
  the bit an access may be moved or folded into its consumer, but it is not repeated, not run where the
  source does not run it, not changed in width, and not exchanged with another access without the bit.
  ([combiner.md](combiner.md) is the one user behind the loop stage.) The code generator's byte-order
  loads ([cgfix.md](cgfix.md)) ask the same question through `fx_plain`.
- New IR ops with a memory operand must be in `ir_is_mem_op()`; the remembered-memory stage treats a
  memory op it does not know as a store to everything.

## Switches

`GPUCC_FACTS=0`: the array is not recorded. `-fno-strict-aliasing`: no type-based facts.
`GPUCC_OPT2B` (see [daemon.md](daemon.md)): bit 16 the optimizer reads the array; 17 remembered
memory; 18 parking; 19 dead stores; 20 entries live across jump targets; 21 rule R3 (off by
default); 22 frame slots; 23 the shifted second scan; 25 loop depth from the facts for the
frame-slot priorities (off by default); 26 cold accesses count nothing there; 27 remembered memory
only inside loops (off by default). (Bit 24 belongs to docs/cgfix.md.)

## Tests

`tests/hip/memfacts.c` (every transformation with arguments that alias and that do not; output
compared with gcc's), `tests/hip/memfacts_nsa.c` (type punning through pointers, compiled with
`-fno-strict-aliasing` by both compilers), `tests/hip/memfacts_vol.c` with `memfacts_vol.py`
(volatile accesses in the object code: their number, order and width, and that none became unconditional).
