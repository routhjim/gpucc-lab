# The experiment's files

`units.json` (written by `make_units.py`) lists the units; each unit's directory holds what
`llmrw.py` wrote and read: `inventory.json`, `prompts/`, `replies/` with a `.verdict` per reply,
`check.json`, and the sidecar `<source>.gpucc-hints` when a rewrite was accepted. `controls/` holds
deliberately wrong replies. `src/speclike_lbm.c` is this repository's own lattice-Boltzmann kernel
(from `scripts/suites/` on branch `speclike`).

Prompts, replies and sidecars quote single functions of third-party benchmarks:

- `polybench/`: PolyBench/C 4.2.1, Copyright (c) 2010-2016 Ohio State University, under the Ohio
  State University Software Distribution License (`licences/PolyBench-LICENSE.txt`);
- `rodinia/`: Rodinia 3.1, Copyright (c) 2008-2011 University of Virginia, under the licence in
  `licences/Rodinia-LICENSE.txt`.

No whole upstream file is stored. The prompts for four Rodinia `main` functions that make up most
of their file (heartwall, srad_v1, myocyte, nn; all answered "no rewrite") were left out;
`llmrw.py prompts units.json rodinia/<name>` writes them again.
