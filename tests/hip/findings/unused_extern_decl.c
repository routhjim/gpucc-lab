// OBJECT QUALITY: every function that is declared gets an undefined symbol in the object, called or
// not (98 of them for a file that only includes <stdio.h>). The link still works because nothing
// relocates against them, but ld prints glibc's "the use of `tempnam' is dangerous" warnings for
// every gpucc object, and a static library member is pulled in for each such name.
// Check: nm on the gpucc object lists `U declared_but_never_called` (gcc: only `main`).
int declared_but_never_called(int);
int main(void) { return 0; }
