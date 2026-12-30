#include <stdio.h>
void test(double X, float Y) { double z = 0.0; printf("%f %f %f %f\n", -0.0 - X, -X, (double)-Y, -z); }
int main(void) { test(+0.0, 0.0f); test(-0.0, -0.0f); printf("%f %f\n", -0.0, +0.0); return 0; }
