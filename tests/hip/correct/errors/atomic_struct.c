// ERROR: unsupported: a __sync_\* or __atomic_\* builtin gpucc does not have, or an atomic object
_Atomic struct { int a, b, c; } s;
int main(void) { return sizeof s; }
