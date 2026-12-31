// `typedef _Float128 T;` (glibc <math.h> with __GNUC__ >= 7) used to define a global variable T in every
// object. _Float128 / __float128 are now type names (stored like long double; see tests/hip/objchecks.sh).
#include <stdio.h>
typedef _Float128 ft_t;
typedef __float128 ft2_t;
struct s { char c; ft_t v; };
extern ft_t never_defined_f128(ft2_t);
int main(void) {
    int ft_t = 3;   /* the typedef name can be shadowed: it is not a variable */
    printf("%d %d %d %d\n", (int)sizeof(ft2_t), (int)_Alignof(ft2_t), (int)sizeof(struct s), ft_t);
    return 0;
}
