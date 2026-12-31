# The GPU-kernel experiment's files

`units.json` (written by `make_units.py`) lists the units of docs/llm-gpu-kernels.md: one function
each, with the harness that calls it. Each unit's directory holds what `../llmgk.py` wrote and
read:

| file | what |
|---|---|
| `prompts/<function>.txt` | the prompt (rules, the function with its loops numbered, how it is tested) |
| `replies/<function>.<attempt>.txt`, `.verdict` | the model's answer and what the checks said |
| `kernels/<id>.hip.cpp` | the accepted kernel sources (also inside the sidecar) |
| `<source>.gpucc-hints` | the sidecar gpucc reads (`-fgpu-kernels=`): the time-loop variant when there is one |
| `<source>.sweep.gpucc-hints` | the per-sweep variant, when both were accepted |
| `check.json` | the statistics of the checks |
| `controls/` | planted wrong proposals (`make_controls.py`) with the verdict that rejected each |

`controls.json` and `bench.json` are the results of `llmgk.py controls` and `gkbench.py`. The
kernel libraries (`gk_<id>.so`) are not stored: `llmgk.py build units.json` compiles them again
from the sidecars (needs `ROCM`).

Prompts, replies and sidecars quote single functions of third-party benchmarks:

- `polybench/`: PolyBench/C 4.2.1, Copyright (c) 2010-2016 Ohio State University, under the Ohio
  State University Software Distribution License (`../examples/licences/PolyBench-LICENSE.txt`);
- `rodinia/`: Rodinia 3.1, Copyright (c) 2008-2011 University of Virginia, under the licence in
  `../examples/licences/Rodinia-LICENSE.txt`.

No whole upstream file is stored. `loops/` is `tests/hip/loops.c` and `speclike/lbm` is
`../examples/src/speclike_lbm.c`, both this repository's own code.
