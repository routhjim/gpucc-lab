// A dispatch block that one jump alone leads to, with other code between the two: the lowering moves it to the place of that jump.
// Also with -S (regress.sh), where the text once lost the jump.
#include <stdarg.h>
#include <stdio.h>
#define N __attribute__((noinline))
static int seen[4];
N int guard(int op, ...) {
    va_list ap; int rc = 0;
    va_start(ap, op);
    if (op < 0 || op > 9) { rc = -7; goto out; }
    if (op & 1) rc = va_arg(ap, int); else rc += 3;
    switch (op) {
        case 0: rc += 11; break;
        case 1: rc ^= va_arg(ap, int); break;
        case 2: seen[0] = va_arg(ap, int); break;
        case 3: seen[1] += rc; return rc;
        case 4: rc *= 3; break;
        case 5: rc = printf("%d\n", rc); break;
        case 6: seen[2] ^= va_arg(ap, int); goto out;
        case 7: rc -= 5; break;
        default: rc = 1; break;
    }
out:
    va_end(ap);
    return rc;
}
N int after_call(int op, const char* s, int* p) {
    int rc = 0;
    if (*p == 77) { printf("busy %s\n", s); return 21; }
    switch (op) {
        case 4: rc = *p; break;
        case 5: *p = 5; break;
        case 6: rc = s[0]; break;
        case 7: *p += 7; break;
        case 9: rc = s[1] + *p; break;
        case 10: *p ^= 10; break;
        case 11: rc = printf("%s\n", s); break;
        default: rc = 1;
    }
    return rc + *p;
}
N unsigned run(const unsigned char* c, unsigned x) {
    for (;; c++) {
        if (*c > 128) { x ^= *c; continue; }
        switch (*c) {
            case 0: return x;
            case 1: x += 1; break;
            case 2: x *= 3; break;
            case 3: x ^= x >> 3; break;
            case 4: x = ~x; break;
            case 5: x -= 9; break;
            case 6: x <<= 1; break;
            case 7: if (x & 1) c++; break;
            default: x += *c; break;
        }
    }
}
int main(void) {
    unsigned s = 0;
    int v = 3;
    unsigned char code[64];
    for (int i = -2; i < 13; i++) s = s * 31u + (unsigned)guard(i, i * 5 + 1, i + 40);
    for (int i = 0; i < 14; i++) s = s * 31u + (unsigned)after_call(i, "xyz", &v);
    v = 77;
    s = s * 31u + (unsigned)after_call(5, "q", &v);
    for (int i = 0; i < 63; i++) code[i] = (unsigned char)(i * 37 % 11 + 1 + (i % 13 == 0) * 150);
    code[63] = 0;
    printf("%u %u %d %d %d\n", s, run(code, 1), seen[0], seen[1], seen[2]);
    return 0;
}
