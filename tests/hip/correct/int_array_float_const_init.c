// An integer array of 5 or more elements whose initialisers cast a floating constant expression to int
// (x264's FIX8 tables): each floating operand used to be truncated first, (int)(5.737*256+.5) gave 1280.
#include <stdio.h>
#define FIX8(f) ((int)(f*(1<<8)+.5))
const unsigned short big[5] = { FIX8(5.7370), FIX8(5.7370), FIX8(0.0273), FIX8(5.7370), FIX8(5.7370) };
const unsigned short small[4] = { FIX8(5.7370), FIX8(5.7370), FIX8(5.7370), FIX8(5.7370) };
const int mul[8] = { (int)(1.5*2), (int)(1.5*2), (int)(1.5*2), (int)(1.5*2), (int)(1.5*2), (int)(1.5*2), (int)(1.5*2), (int)(1.5*2) };
const int mix[6] = { 1, (int)(2.5*2), 3, (int)2.5*2, -(int)(0.5+7.25), (int)(1e3/3) };
const unsigned char bytes[5] = { (unsigned char)(0.5*255), (unsigned char)(.25*255+.5), 3, 4, (unsigned char)(1.0f*7) };
static const long wide[5] = { (long)(1e10*3), (long)-2.5, 0, (long)(4.0/3), 1L<<40 };
int main(void) {
    printf("%d %d %d %d\n", big[0], small[0], big[2], mul[0]);
    printf("%d %d %d %d %d\n", mix[1], mix[3], mix[4], mix[5], mix[0] + mix[2]);
    printf("%d %d %d\n", bytes[0], bytes[1], bytes[4]);
    printf("%ld %ld %ld %ld\n", wide[0], wide[1], wide[3], wide[4]);
    return 0;
}
