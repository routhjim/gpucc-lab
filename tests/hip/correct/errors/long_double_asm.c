// ERROR: a long double as an operand of an asm statement
int main(void) { long double x = 2, y; __asm__("fsqrt" : "=t"(y) : "0"(x)); return y > 1; }
