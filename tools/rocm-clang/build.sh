#!/bin/bash
# Builds the clang of our ROCm SDK again, from exactly its source commit, with the EXEC-prologue fix
# (docs/amd-toolchain.md, "The fix in the compiler"). Only the compiler is replaced; headers, device
# libraries, lld and the HIP runtime stay those of $ROCM.
#   ROCM=... [TOOLCHAIN=...] tools/rocm-clang/build.sh [source and build root, default ~/src/rocm-llvm]
# Then:  DEVICE_CLANG=<root>/build/bin/clang++ SGPR_RA=greedy ./build-hip.sh
# JOBS (8) compile jobs, one link job. Needs git, cmake, ninja (PATH or $TOOLCHAIN/bin), python3.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${1:-$HOME/src/rocm-llvm}
C=8e85e3138dd485c4221cc12aff9eb60ab48ed3b5          # what "$ROCM/lib/llvm/bin/clang --version" names
R=${ROCM:?set ROCM to the ROCm SDK root}
[ -n "$TOOLCHAIN" ] && PATH=$PATH:$TOOLCHAIN/bin
mkdir -p "$ROOT"; cd "$ROOT"
if [ ! -d src/.git ]; then
  git init -q src
  git -C src remote add origin https://github.com/ROCm/llvm-project.git
  git -C src sparse-checkout set --cone llvm clang cmake third-party libc openmp
fi
if [ "$(git -C src rev-parse -q --verify HEAD)" != $C ]; then
  git -C src fetch -q --depth 1 --filter=blob:none origin $C
  git -C src checkout -q $C
fi
# The patches are applied once, in order (.git/gpucc-patches names those that are in).
S=src/.git/gpucc-patches; touch $S
for p in "$HERE"/*.patch; do
  sum=$(md5sum < "$p" | cut -c1-32)
  grep -q "$sum" $S || { git -C src apply "$p"; echo "$sum ${p##*/}" >> $S; echo "applied: ${p##*/}"; }
done
F=
if [ -n "$TOOLCHAIN" ]; then
  F="--gcc-install-dir=$(ls -d $TOOLCHAIN/lib/gcc/x86_64-conda-linux-gnu/* | tail -1) --sysroot=$TOOLCHAIN/x86_64-conda-linux-gnu/sysroot"
fi
B=$ROOT/build
[ -f $B/build.ninja ] || cmake -G Ninja -S src/llvm -B $B -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=$R/lib/llvm/bin/clang -DCMAKE_CXX_COMPILER=$R/lib/llvm/bin/clang++ \
  -DCMAKE_C_FLAGS="$F" -DCMAKE_CXX_FLAGS="$F" -DCMAKE_EXE_LINKER_FLAGS="-fuse-ld=lld -static-libstdc++ -static-libgcc" \
  -DLLVM_ENABLE_PROJECTS="clang" -DLLVM_TARGETS_TO_BUILD="AMDGPU;X86" \
  -DLLVM_ENABLE_ASSERTIONS=OFF -DLLVM_PARALLEL_LINK_JOBS=1 \
  -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_BENCHMARKS=OFF -DLLVM_INCLUDE_EXAMPLES=OFF -DLLVM_INCLUDE_DOCS=OFF \
  -DCLANG_INCLUDE_TESTS=OFF -DCLANG_ENABLE_STATIC_ANALYZER=OFF \
  -DLLVM_ENABLE_ZLIB=OFF -DLLVM_ENABLE_ZSTD=OFF -DLLVM_ENABLE_LIBXML2=OFF -DLLVM_ENABLE_TERMINFO=OFF
nice -n 15 ninja -C $B -j ${JOBS:-8} ${TARGETS:-clang llc llvm-reduce llvm-objdump llvm-dis}
$B/bin/clang --version | head -1
