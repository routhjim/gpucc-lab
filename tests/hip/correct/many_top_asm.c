/* More than 64 file-scope asm statements in one file: none may be dropped. */
#include <stdio.h>
#define V(n) __asm__(".pushsection .data\n.globl tav_" #n "\ntav_" #n ": .long " #n "\n.popsection\n"); extern int tav_##n;
#define R(d) V(d##0) V(d##1) V(d##2) V(d##3) V(d##4) V(d##5) V(d##6) V(d##7) V(d##8) V(d##9)
R(1) R(2) R(3) R(4) R(5) R(6) R(7) R(8) R(9)
#define S(n) + tav_##n
#define T(d) S(d##0) S(d##1) S(d##2) S(d##3) S(d##4) S(d##5) S(d##6) S(d##7) S(d##8) S(d##9)
int main(void) {
    int s = 0 T(1) T(2) T(3) T(4) T(5) T(6) T(7) T(8) T(9);
    printf("%d %d %d\n", s, tav_10, tav_99);
    return 0;
}
