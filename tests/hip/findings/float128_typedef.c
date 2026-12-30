// WRONG OBJECT (silent at compile time, link error later): `_Float128` is not a known type, and a
// declaration that uses it is accepted and turns into a definition of the declared name:
// `typedef _Float128 _Float128_t;` (glibc <math.h> when __GNUC__ >= 7 is defined) makes every
// object define a global variable `_Float128_t`, so two such objects do not link
// ("multiple definition of `_Float128_t'"). Found in x264. Workaround: "-D_Float128=long double".
// gpucc should either know _Float128 or refuse it like the other unsupported types.
// Check: nm on the gpucc object must not list ft_t (gcc: only `main`).
typedef _Float128 ft_t;
int main(void) { return 0; }
