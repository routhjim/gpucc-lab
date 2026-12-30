#!/bin/bash
# Build gpucc against ROCm/HIP (AMD). Usage: ./build-hip.sh [obj...|link]
# With no arguments all four objects are built and linked; "link" only links.
# OPT= overrides the optimisation level, EXTRA= adds flags, BUILD= selects the output directory.
set -e
cd "$(dirname "$0")"
# ROCM: root of a ROCm SDK (contains lib/llvm/bin/clang++, include/hip, lib/libamdhip64.so).
# TOOLCHAIN (optional): a conda-style GCC toolchain to take libstdc++ and the sysroot from.
R=${ROCM:?set ROCM to the ROCm SDK root}
T=${TOOLCHAIN:-}
ARCH=${GPU_ARCH:-gfx1100}
CXX="$R/lib/llvm/bin/clang++"
COMMON="--rocm-path=$R --rocm-device-lib-path=$R/lib/llvm/amdgcn/bitcode"
if [ -n "$T" ]; then
  GCCDIR=$(ls -d $T/lib/gcc/x86_64-conda-linux-gnu/* | tail -1)
  COMMON="$COMMON --gcc-install-dir=$GCCDIR --sysroot=$T/x86_64-conda-linux-gnu/sysroot"
fi
FLAGS="-x hip --offload-arch=$ARCH $COMMON -std=c++17 ${OPT:--O3} -mavx2 -Ihip-compat -isystem $R/include -DGPUCC_HIP=1 -Wno-everything ${EXTRA}"
B=${BUILD:-build-hip}; mkdir -p $B
objs=${@:-frontend arch_abc arch_d main}
[ "$objs" = link ] && objs=
# ROCm clang 22 crashes in code generation for k_pp_expand_misses (src/gpu_preprocess.cuh) at -O2 and
# -O3: "Post-RA pseudo instruction expansion pass" hits a copy it cannot lower. The AMDGPU load/store
# vectorizer produces that copy; turning that one pass off for the preprocessor object avoids the
# crash and keeps the rest of -O3.
FLAGS_frontend="-mllvm -amdgpu-load-store-vectorizer=0"
for o in $objs; do
  per=FLAGS_$o
  ( /usr/bin/time -f "$o: %es %MKB" $CXX $FLAGS ${!per} -c src/$o.cu -o $B/$o.o 2> $B/$o.log; echo "$o rc=$? $(tail -1 $B/$o.log)" ) &
done
wait
ls $B/*.o 2>/dev/null | wc -l
if [ "$(ls $B/{frontend,arch_abc,arch_d,main}.o 2>/dev/null | wc -l)" = 4 ]; then
  $CXX $COMMON --hip-link $B/{frontend,arch_abc,arch_d,main}.o -o $B/gpucc -L$R/lib -lamdhip64 -lpthread -Wl,-rpath,$R/lib && echo LINKED
  gcc -O2 src/gpucc_client.c -o $B/gpucc-client
fi
