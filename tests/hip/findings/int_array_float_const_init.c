// WRONG CODE (silent): an integer array of 5 or more elements whose initialisers cast a floating
// constant expression to int gets each floating operand truncated first: (int)(5.737*256+.5) is
// stored as 5*256 = 1280, gcc 1469. A scalar, or a four-element array alone in a file, is right. Found in x264
// (common/tables.c, the FIX8 tables x264_cabac_entropy and x264_dct*_weight*_tab): the encoder ran
// and produced a different bitstream. speclike.py compiles that one file with gcc.
// Expected output: 1469 1469 7 3 / gpucc: 1280 1280 0 2
#include <stdio.h>
#define FIX8(f) ((int)(f*(1<<8)+.5))
const unsigned short big[5] = { FIX8(5.7370), FIX8(5.7370), FIX8(0.0273), FIX8(5.7370), FIX8(5.7370) };
const unsigned short small[4] = { FIX8(5.7370), FIX8(5.7370), FIX8(5.7370), FIX8(5.7370) };
const int mul[8] = { (int)(1.5*2), (int)(1.5*2), (int)(1.5*2), (int)(1.5*2), (int)(1.5*2), (int)(1.5*2), (int)(1.5*2), (int)(1.5*2) };
int main(void) { printf("%d %d %d %d\n", big[0], small[0], big[2], mul[0]); return 0; }
