#!/bin/bash
# Build the run-time libraries. GPU offload: libgpucc_offload.o (what gpucc links into programs that
# have a candidate loop nest) and libgpucc_offload.so (the same for other link lines). No archive: the
# programs' weak definitions would keep the linker from taking anything out of it.
# libgpucc_offload_kernel.o: the opt-in route of -fgpu-kernels.
# -fidle-cores: libgpucc_idle.a.
# Small pointers: libgpucc_ptr32_{34g,10g,4g}.a (docs/ptr32.md). build-hip.sh runs this script after linking gpucc.
#   runtime/build.sh [output directory]     (default: build-hip, next to the gpucc binary)
# ROCM (optional): root of a ROCm SDK. Its compiler builds the library's kernels for the
# architectures in GPU_ARCH (default gfx1100; without ROCM the library has no kernels and exact
# offload is off), and its lib/ directory becomes the first place the library looks for
# libamdhip64.so and librocblas.so at run time; without it the dynamic loader's search path is used.
# GPUCC_OFFLOAD_ROCM_LIB overrides both when a program runs.
# TOOLCHAIN (optional): as for build-hip.sh.
set -e
cd "$(dirname "$0")/.."
B=${1:-${BUILD:-build-hip}}; mkdir -p "$B"
CC=${HOSTCC:-gcc}
DEF=; [ -n "$ROCM" ] && DEF="-DGPUCC_ROCM_LIBDIR=\"$ROCM/lib\""
CO="$B/gpucc_offload_kernels.co"; rm -f "$CO"
if [ -n "$ROCM" ] && [ -x "$ROCM/lib/llvm/bin/clang++" ]; then
  LLVM="$ROCM/lib/llvm/bin"
  F="--rocm-path=$ROCM --rocm-device-lib-path=$ROCM/lib/llvm/amdgcn/bitcode"
  if [ -n "$TOOLCHAIN" ]; then
    F="$F --gcc-install-dir=$(ls -d $TOOLCHAIN/lib/gcc/x86_64-conda-linux-gnu/* | tail -1) --sysroot=$TOOLCHAIN/x86_64-conda-linux-gnu/sysroot"
  fi
  A=; for a in ${GPU_ARCH:-gfx1100}; do A="$A --offload-arch=$a"; done
  # no fused multiply-add and no other licence with floating point: the results must be the source
  # loop's. The register allocator: as in build-hip.sh.
  $LLVM/clang++ -x hip --cuda-device-only --gpu-bundle-output $A $F -isystem $ROCM/include -std=c++17 -O3 \
    -ffp-contract=off -fno-fast-math -mllvm -sgpr-regalloc=basic -c runtime/gpucc_offload_kernels.hip -o "$CO"
fi
[ -f "$CO" ] || : > "$CO"
# The helper that holds the GPU: an executable of its own, which the library carries inside itself.
blob() { # <symbol> <file> <object>: the file as constant data
  printf '%s\n' ".section .rodata.$1,\"a\",@progbits" '.balign 4096' ".globl $1" ".hidden $1" "$1:" ".incbin \"$2\"" \
    ".globl $1_end" ".hidden $1_end" "$1_end:" '.byte 0' '.section .note.GNU-stack,"",@progbits' | $CC -x assembler -c - -o "$3"
}
blob gpucc_mm_co "$CO" "$B/gpucc_offload_co.o"
$CC -O2 -Wall $DEF runtime/gpucc_offload_helper.c "$B/gpucc_offload_co.o" -o "$B/gpucc-offload-helper" -s -Wl,--export-dynamic-symbol=pthread_create -ldl -lpthread
blob gpucc_helper_exe "$B/gpucc-offload-helper" "$B/gpucc_offload_exe.o"
$CC -O2 -Wall -fPIC -c runtime/gpucc_offload.c -o "$B/gpucc_offload.o"
$CC -r -nostdlib "$B/gpucc_offload.o" "$B/gpucc_offload_exe.o" -o "$B/libgpucc_offload.o"
$CC -O2 -Wall -fPIC $DEF -c runtime/gpucc_offload_kernel.c -o "$B/libgpucc_offload_kernel.o"
$CC -shared "$B/libgpucc_offload.o" "$B/libgpucc_offload_kernel.o" -o "$B/libgpucc_offload.so" -ldl -lpthread
rm -f "$B/libgpucc_offload.a"
$CC -O2 -Wall -fPIC -c runtime/gpucc_idle.c -o "$B/gpucc_idle.o"
rm -f "$B/libgpucc_idle.a"; ar rcs "$B/libgpucc_idle.a" "$B/gpucc_idle.o"
# The allocator and message library for 32-bit pointers (docs/ptr32.md), one per form.
for f in 34 10 4; do
  $CC -O2 -Wall -fPIC -fno-builtin -mgeneral-regs-only -ftls-model=initial-exec -DP32_FORM=$f -c runtime/gpucc_ptr32.c -o "$B/gpucc_ptr32_${f}g.o"
  rm -f "$B/libgpucc_ptr32_${f}g.a"; ar rcs "$B/libgpucc_ptr32_${f}g.a" "$B/gpucc_ptr32_${f}g.o"
done
echo "built $B/libgpucc_ptr32_{34g,10g,4g}.a $B/libgpucc_idle.a $B/libgpucc_offload.o .so ($([ -s "$CO" ] && echo "kernels: ${GPU_ARCH:-gfx1100}" || echo "no kernels: ROCM not set"))"
