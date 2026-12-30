// BUILD FAILURE (assembler error, not a gpucc diagnostic): an inline asm template longer than
// about 4 KB is cut off in the middle of an instruction ("Error: no such instruction: `m'").
// Found in xz 5.8.5, src/liblzma/lzma/lzma_decoder.c with the x86-64 range-decoder assembly
// (rangecoder/range_decoder.h, on by default when __GNUC__ is defined). speclike.py builds xz with
// -DLZMA_RANGE_DECODER_CONFIG=0 (the C decoder) for both compilers, so it is not hit there.
// Expected output: 301
#include <stdio.h>
#define A4 "add $1, %[v]\n\t" "add $1, %[v]\n\t" "add $1, %[v]\n\t" "add $1, %[v]\n\t"
#define A20 A4 A4 A4 A4 A4
#define A100 A20 A20 A20 A20 A20
int f(int x) { __asm__(A100 A100 A100 "add $1, %[v]" : [v] "+r"(x)); return x; }
int main(void) { printf("%d\n", f(0)); return 0; }
