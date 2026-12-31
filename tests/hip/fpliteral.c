/* Floating-point literals: every value must be the correctly rounded one (compared with gcc's bits). */
#include <stdio.h>
#include <string.h>
#define D(x) { double v = x; unsigned long u; memcpy(&u, &v, 8); printf("%s %lx\n", #x, u); }
#define F(x) { float v = x; unsigned u; memcpy(&u, &v, 4); printf("%s %x\n", #x, u); }
static const double gd[] = {1e300, 1e23, 1e50, 1e-30, 2.2250738585072014e-308, 4.9e-324, 1.7976931348623157e308, -1e23, 0.1, 3.14159265358979323846264338327950288};
static const float gf[] = {1e-30f, 1.17549435e-38f, 1.4e-45f, 3.4028235e38f, 0.1f, 16777217.0f, 1.00000017881393432617187499f, 1.00000017881393432617187501f};
int main(void) {
    for (unsigned i = 0; i < sizeof gd / 8; i++) { unsigned long u; memcpy(&u, &gd[i], 8); printf("%u %lx\n", i, u); }
    for (unsigned i = 0; i < sizeof gf / 4; i++) { unsigned u; memcpy(&u, &gf[i], 4); printf("%u %x\n", i, u); }
    D(1e300) D(1e23) D(1e50) D(1e-30) D(1e22) D(8.5e-320) D(2.2250738585072011e-308) D(9007199254740993.0) D(9007199254740993.00000000000000000001)
    D(123456789012345678901234567890.0) D(0x1.fffffffffffff8p0) D(0x1.00000000000008p0) D(0x1.000000000000081p0) D(0x1p-1074) D(0x123456789abcdef12.8p-3) D(.5) D(5.) D(0.0) D(1e-400) D(6.02214076e23)
    F(1.00000017881393432617187499f) F(1.00000017881393432617187501f) F(7.0064923216240854e-46f) F(1e10f) F(3.3f) F(0x1.000001p0f) F(0x1.0000011p0f) F(1e23) F(2.5e-1F)
    D(1e300 * 1e-300) D(1e23 + 1.0) D(-4.9e-324)
    return 0;
}
