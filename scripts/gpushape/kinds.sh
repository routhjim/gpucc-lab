#!/bin/bash
# The catalogue of docs/gpu-offload.md: kinds of computation, one core (gcc -O3) against the GPU. ROCM and TOOLCHAIN as for runtime/build.sh.
#   kinds.sh <scratch directory>     builds <scratch directory>/kinds; run it with the GPU to itself
set -e; cd "$(dirname "$0")"; O=${1:?scratch directory}; L=$ROCM/lib/llvm/bin
printf '%s\n' '#include "kinds.h"' '#define K(n, c, r, ...) void cpu_##n(long items, long N, const double* restrict A, const double* restrict B, const double* restrict S, const int* restrict I, double* restrict out) { for (long i = 0; i < items; i++) { double R; __VA_ARGS__ out[i] = R; } }' KINDS > $O/kinds_cpu.c
gcc -O3 -march=znver4 -ffp-contract=off -w -I. -c $O/kinds_cpu.c -o $O/kinds_cpu.o
F="--rocm-path=$ROCM --rocm-device-lib-path=$ROCM/lib/llvm/amdgcn/bitcode"
[ -n "$TOOLCHAIN" ] && F="$F --gcc-install-dir=$(ls -d $TOOLCHAIN/lib/gcc/x86_64-conda-linux-gnu/* | tail -1) --sysroot=$TOOLCHAIN/x86_64-conda-linux-gnu/sysroot"
$L/clang++ -x hip --offload-arch=gfx1100 $F -isystem $ROCM/include -std=c++17 -O3 -ffp-contract=off -fno-fast-math -mllvm -sgpr-regalloc=basic -w -c kinds.hip -o $O/kinds.o
$L/clang++ $F $O/kinds.o $O/kinds_cpu.o -o $O/kinds -L$ROCM/lib -lamdhip64 -Wl,-rpath,$ROCM/lib
