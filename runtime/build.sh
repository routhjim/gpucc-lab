#!/bin/bash
# Build the -fgpu-offload run-time library: libgpucc_offload.so and libgpucc_offload.a.
#   runtime/build.sh [output directory]     (default: build-hip, next to the gpucc binary)
# ROCM (optional): root of a ROCm SDK. Its lib/ directory becomes the first place the library looks
# for libamdhip64.so and librocblas.so at run time; without it the dynamic loader's search path is
# used. GPUCC_OFFLOAD_ROCM_LIB overrides both when a program runs. No ROCm file is needed to build.
set -e
cd "$(dirname "$0")/.."
B=${1:-${BUILD:-build-hip}}; mkdir -p "$B"
DEF=; [ -n "$ROCM" ] && DEF="-DGPUCC_ROCM_LIBDIR=\"$ROCM/lib\""
CC=${HOSTCC:-gcc}
$CC -O2 -Wall -fPIC $DEF -c runtime/gpucc_offload.c -o "$B/gpucc_offload.o"
$CC -shared "$B/gpucc_offload.o" -o "$B/libgpucc_offload.so" -ldl -lpthread
rm -f "$B/libgpucc_offload.a"; ar rcs "$B/libgpucc_offload.a" "$B/gpucc_offload.o"
echo "built $B/libgpucc_offload.so $B/libgpucc_offload.a"
