// MISSING FEATURE (link error): -fcommon is accepted and ignored. A tentative definition in a header
// that several files include (`int nbody;` without extern: Olden bh, built with -fcommon in the
// LLVM test-suite) becomes a strong .bss definition in each object: "multiple definition".
// speclike.py links bh with -Wl,--allow-multiple-definition.
// Check: gpucc -fcommon -c; nm must show `C shared_counter` (gcc -fcommon), gpucc shows `B`.
int shared_counter;
int main(void) { return shared_counter; }
