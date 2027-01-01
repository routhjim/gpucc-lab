#!/bin/bash
# Builds tests/hip/vreg_host.cu (host code only) into $1 (default build-hip/vreg_host). Needs the variables of build-hip.sh.
cd "$(dirname "$0")/../.."; R=${ROCM:?}; T=${TOOLCHAIN:-}; C="--rocm-path=$R --rocm-device-lib-path=$R/lib/llvm/amdgcn/bitcode"
[ -n "$T" ] && C="$C --gcc-install-dir=$(ls -d $T/lib/gcc/x86_64-conda-linux-gnu/* | tail -1) --sysroot=$T/x86_64-conda-linux-gnu/sysroot"
O=${1:-build-hip/vreg_host}; : > $O.fb
$R/lib/llvm/bin/clang++ -x hip --offload-arch=${GPU_ARCH:-gfx1100} $C -std=c++17 ${OPT:--O1} $EXTRA -g -mavx2 -Ihip-compat -isystem $R/include -DGPUCC_HIP=1 -Wno-everything \
  --cuda-host-only -Xclang -fcuda-include-gpubinary -Xclang $O.fb -c tests/hip/vreg_host.cu -o $O.o &&
$R/lib/llvm/bin/clang++ $C $O.o -o $O -L$R/lib -lamdhip64 -lpthread -ldl -Wl,-rpath,$R/lib
