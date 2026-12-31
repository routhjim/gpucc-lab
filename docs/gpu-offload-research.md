# Moving CPU code to the GPU: what others do, and what we take

Web research of 2026-12-31, for the design of docs/gpu-offload.md. Ideas only; no code was read or
copied. "Read" says how far each source was checked: **paper/docs** = the source itself was read (in
part, through a page reader), **summary** = only a search summary or abstract was seen, so its claims
are second-hand. Card here: RX 7900 XTX (gfx1100), discrete, PCIe, Linux.

## Short list, in the order of worth for this compiler

1. **Keep data on the device over the outer loop, with explicit copies.** Every source that measured
   copies agrees they decide the outcome, and this card has no page migration to do it for us (below).
   *Take*: next class, time-stepped stencils.
2. **Two versions behind a run-time overlap test** when aliasing is unknown. Cheap, proven, already our
   scheme; extend it from three matrices to the access ranges of any affine nest. *Take.*
3. **A small affine loop-nest representation, dependence test, then parallel loops mapped to a kernel**
   (the PPCG / MLIR route), restricted to what we can prove, without a polyhedral library. *Take, reduced.*
4. **Decide per call from sizes, and learn from the process itself.** Fixed size limits are the common
   practice; a start-up charge that is paid off by missed savings is what a one-shot program needs.
   *Taken* (cost model in `runtime/gpucc_offload.c`).
5. **Fix the order of additions instead of repairing the sum.** Deterministic sums on GPUs are repeatable,
   but not equal to a sequential CPU sum. *Taken*: parallel over elements, source order inside each;
   a floating-point sum over a whole array stays on the CPU.
6. **Compile kernels at build time and embed them.** The kernels of the library take 0.7 s to compile and
   the program needs no compiler. *Taken* for the library; to be done for generated kernels.

## Avoiding copies: what this card can do

| idea | source, hardware | read | here? | take? |
|---|---|---|---|---|
| System-allocated memory used directly by the GPU (HMM) | [HIP unified memory](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_runtime_api/memory_management/unified_memory.html): needs `HSA_XNACK=1`; supported on CDNA 2-4. The table does not list RDNA 3 | docs | **no**: `rocminfo` on this machine says XNACK is off, and the [LLVM processor table](https://llvm.org/docs/AMDGPUUsage.html) gives gfx1100 no `xnack` feature. The kernel's HMM support is there; the GPU's is not | no |
| `hipstdpar` (C++ parallel algorithms on the GPU) | [Bristol evaluation, 2024](https://arxiv.org/html/2401.02680v1): MI100, Radeon VII, an APU. With XNACK near HIP speed on simple kernels, about 70% of HIP on CloverLeaf; without it every access crosses PCIe, "a 40x difference" in bandwidth | paper | only by replacing the allocator, which a C compiler must not do to a program | no |
| Move pages to the device on first GPU use, keep them there | [SCILIB-Accel, 2025](https://arxiv.org/html/2501.00279v4): Grace Hopper, automatic BLAS offload. Against copying on every call: 824 s to 1098 s (MuST), 220 s to 426 s (PARSEC, where copying was slower than the CPU's 415 s) | paper | needs cache-coherent CPU and GPU memory; the authors call copying on PCIe cards impractical for most codes | the lesson (reuse decides), not the method |
| Pinned host memory | [HIP host memory](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_runtime_api/memory_management/host_memory.html): up to 3 times the bandwidth of pageable memory | docs | yes, but pinning a program's own arrays costs time and locks its memory. Not measured by us | later, for the copy back |
| Resizable BAR (CPU writes device memory directly) | nothing usable found | - | unknown | open |

## Finding and mapping parallel loops

| idea | source | read | here? | take? |
|---|---|---|---|---|
| Polyhedral C to CUDA | [PPCG](https://hal.archives-ouvertes.fr/hal-00786677): any static control nest, several kernels when needed | summary (site refused the page reader) | the method does not depend on the card | the pipeline, without isl |
| Affine nests in MLIR to GPU kernels | [PolyBlocks, 2026](https://arxiv.org/html/2603.06731v2): NVIDIA, for AI frameworks; claims to match vendor libraries. Prefers cheap affine checks and names the cost of polyhedral operations as the reason | paper, first two thirds | yes in principle; not evaluated on AMD | "cheap checks first" |
| C/C++ through Polygeist to CUDA and ROCm | [Ivanov et al., CGO 2024](https://domke.gitlab.io/paper/ivan-retargeting-2024.pdf): starts from CUDA, not from C loops | summary | not our input | no |
| Fortran `do concurrent` to OpenMP target | [Flang](https://flang.llvm.org/docs/DoConcurrentConversionToOpenMP.html): opt-in, developed by AMD, device mapping described as still limited | summary | yes, but the *programmer* states independence | no: we have to prove it |
| Run-time overlap tests, two loop versions | [Runtime Pointer Disambiguation, OOPSLA 2015](https://homepages.dcc.ufmg.br/~fernando/publications/papers/OOPSLA15.pdf): Polly, CPU only; disambiguates every pointer pair in PolyBench, "negligible" cost | paper (abstract and results) | yes | yes |
| The same, to place GPU copies | [DawnCC, 2017](https://www.doi.org/10.1145/3084540): speed-ups in many benchmarks, slowdowns in some | summary | yes | ranges from affine subscripts |
| Speculation: run in parallel, watch for conflicts | [Paragon, TACO 2014](https://cccp.eecs.umich.edu/papers/samadi-taco14.pdf) and others | summary | possible; tracking every access costs memory and time | no: a proof or no offload |

## Deciding whether it pays

| idea | source | read | take? |
|---|---|---|---|
| Fixed limit on the average dimension | SCILIB-Accel: offloads above 500, called conservative and to be tuned | paper | a time estimate from steps and bytes says more, at the same cost |
| Decision tree trained on the running program | [Adaptive OpenMP with Apollo, 2023](https://arxiv.org/pdf/2303.08873v1.pdf) | summary (page did not load) | not now: most programs here make a handful of calls |
| Neural cost model at compile time | COMPOFF, found through the same search | summary | no: sizes are known at run time for nothing |

## Start-up

[HIP initialisation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.2.0/how-to/hip_runtime_api/initialization.html)
happens in the first call and can be moved but not avoided. No source gave numbers or a way to shorten
it. Measured here: 36 to 73 ms for HIP itself; about 0.1 s until the first result is back.

## Same results

| idea | source | read | what follows |
|---|---|---|---|
| Sums with atomics vary from run to run; tree sums do not, at little or no cost | [Shanmugavelu et al., 2024](https://arxiv.org/html/2408.05148v3): V100, GH200, H100, MI250X | paper | deterministic is not the same as equal to the sequential loop |
| Reproducible accumulator, same bits on every GPU | [NVIDIA CCCL](https://developer.nvidia.com/blog/controlling-floating-point-determinism-in-nvidia-cccl): 20 to 30% slower on an H200 | summary | the CPU loop would have to use it too: changes the program's result. No |

No source was found that reproduces a sequential CPU loop's bits on a GPU as a goal. The two parts that
turned out to matter here came from testing: which NaN comes out differs between x86 and the GPU (so a
result with a NaN is left to the loop), and how scalars are grouped in a product has to be kept.

## Irregular code

[Goldfarb et al., SC 2013](https://engineering.purdue.edu/~milind/docs/sc13.pdf) (summary): tree traversals up to
38 times faster than 32 CPU threads, for many independent traversals of a tree already laid out for
the GPU. [Seer, 2024](https://ar5iv.labs.arxiv.org/html/2403.17017) (summary) picks among sparse kernels by a decision tree.
Pointers of a C program mean nothing on a card without shared addressing, so the structures would have
to be copied and translated. *Not now.*

## Kernels written by a model

[ProofWright, 2025](https://arxiv.org/html/2511.12294v2) (summary): proves memory safety and freedom from races for 74% of a kernel
benchmark, equivalence only for elementwise kernels. [Volta, 2025](https://arxiv.org/abs/2511.12638v2) (abstract): sound
equivalence checking of NVIDIA kernels for a class around matrix multiply, convolution and attention.
Neither takes the C loop as the specification or handles AMD code. A generator that is correct by
construction needs neither; docs/llm-gpu-kernels.md stays the opt-in route for shapes it cannot do.
