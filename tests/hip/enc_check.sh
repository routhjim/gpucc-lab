#!/bin/bash
# enc_check.sh <work directory>: builds tests/hip/enc_check.cu for the host and runs the check (see enc_check.py). Needs the variables of build-hip.sh, no GPU.
W=$(realpath "${1:?}"); cd "$(dirname "$0")/../.."; R=${ROCM:?}; T=${TOOLCHAIN:-}; C="--rocm-path=$R --rocm-device-lib-path=$R/lib/llvm/amdgcn/bitcode"
[ -n "$T" ] && C="$C --gcc-install-dir=$(ls -d $T/lib/gcc/x86_64-conda-linux-gnu/* | tail -1) --sysroot=$T/x86_64-conda-linux-gnu/sysroot"
# the encoder's switch, out of the part of gpu_ir.cuh that needs the front end
{ for f in emit_one_ir_op; do awk -v f="void $f(" 'index($0, f) { p = 1 } p { print } p && /^}/ { exit }' src/gpu_ir.cuh; done; } > $W/enc_switch.inc
grep -q 'case IR_JTAB' $W/enc_switch.inc || { echo "enc_check: the encoder's switch was not found"; exit 1; }
: > $W/enc.fb; rm -f $W/enc
$R/lib/llvm/bin/clang++ -x hip --offload-arch=${GPU_ARCH:-gfx1100} $C -std=c++17 -O1 -mavx2 -Ihip-compat -I$W -isystem $R/include -DGPUCC_HIP=1 -Wno-everything \
  --cuda-host-only -Xclang -fcuda-include-gpubinary -Xclang $W/enc.fb -c tests/hip/enc_check.cu -o $W/enc.o &&
$R/lib/llvm/bin/clang++ $C $W/enc.o -o $W/enc -L$R/lib -lamdhip64 -lpthread -ldl -Wl,-rpath,$R/lib || exit 1
python3 tests/hip/enc_check.py $W/enc
