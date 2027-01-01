// ERROR: unsupported: a __sync_\* or __atomic_\* builtin gpucc does not have, or an atomic object
__int128 x;
int main(void) { return (int)__atomic_load_n(&x, 5); }
