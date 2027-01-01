// Inline assembler and many literals: the places of the literals must not depend on timing (tests/hip/sameobj.sh), and every reference, in code,
// in data, in functions with an asm statement and in the text of the statement itself, must still reach its own literal.
#include <stdio.h>
#include <string.h>
#define N __attribute__((noinline))
// the address of a literal, written by the statement itself, as the Linux kernel does for its table of warnings
#define WHERE(text) ({ const char *p_; __asm__("leaq 9f(%%rip), %0\n\tmovq (%0), %0\n\t.pushsection .data\n\t.balign 8\n9:\t.quad %c1\n\t.popsection" : "=r"(p_) : "i"(text)); p_; })
static int count = 3; static char zero[40]; static const int odd[5] = { 1, 3, 5, 7, 9 };
#define F(n) \
    N const char *name##n(int k) { static const char *const t[] = { "t" #n "a", "t" #n "bb", "t" #n "ccc" }; return k < 3 ? t[k] : "none" #n; } \
    N const char *in##n(int k) { static int calls = n; static char last; __asm__ volatile("addl $1, %0" : "+m"(calls)); last = (char)k; \
        const char *a = k & 1 ? "in odd " #n : "in even" #n, *b = WHERE("text " #n " of the statement"), *c = WHERE("x" #n); \
        static char out[120]; snprintf(out, sizeof out, "%s|%s|%s|%d|%d|%g", a, b, c, calls, last, k * 1.5 + n); return out; } \
    N int plain##n(const char *s) { return strcmp(s, "in even" #n) ? strcmp(s, "t" #n "bb") ? 0 : 2 : 1; }
#define ALL(X) X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(11) X(12)
ALL(F)
N int shared(int k) { __asm__ volatile("addl %1, %0" : "+m"(count) : "r"(k)); zero[k] = 'z'; __asm__ volatile("" : : : "memory"); return count + zero[k] + odd[k]; }
int also(int k) __attribute__((alias("shared")));
int main(void) {
#define P(n) printf("%s %s ", name##n(n % 3), name##n(7)); printf("%s ", in##n(n)); printf("%s ", in##n(n + 1)); printf("%d ", plain##n("in even" #n)); printf("%d\n", plain##n(name##n(1)));
    ALL(P)
    printf("%d ", shared(2)); printf("%d %s\n", also(4), zero + 2);
    return 0;
}
