// __USER_LABEL_PREFIX__ and __REGISTER_PREFIX__ are predefined (empty on x86-64 ELF): glibc pastes the
// first into __asm__ names when __GNUC__ is defined, which gave `__USER_LABEL_PREFIX____isoc23_strtoull`.
#include <stdio.h>
#include <stdlib.h>
#define STR2(x) #x
#define STR(x) STR2(x)
#define CAT2(a, b) a##b
#define CAT(a, b) CAT2(a, b)
#define ASMNAME(n) STR(__USER_LABEL_PREFIX__) n
unsigned long long renamed(const char *, char **, int) __asm__(ASMNAME("strtoull"));
int CAT(__USER_LABEL_PREFIX__, value) = 7;
int main(void) {
    printf("[%s] [%s] %d %llu\n", STR(__USER_LABEL_PREFIX__), STR(__REGISTER_PREFIX__), value, renamed("42", 0, 10));
    return 0;
}
