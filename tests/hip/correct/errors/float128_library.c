// ERROR: unsupported: _Float128 passed to or returned from the C library
extern _Float128 sqrtf128(_Float128);
int main(void) { _Float128 x = sqrtf128(2); return x > 1; }
