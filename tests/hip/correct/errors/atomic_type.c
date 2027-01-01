// ERROR: unsupported: __sync_\* / __atomic_\* builtins, _Atomic
_Atomic int x;
int main(void) { x++; return x; }
