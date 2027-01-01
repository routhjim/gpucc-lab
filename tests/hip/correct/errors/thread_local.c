// ERROR: unsupported: __thread / _Thread_local in this place
// (thread-local variables are supported, tests/hip/tls; an automatic one is an error in gcc as well)
int f(int x) { __thread int tv = 1; tv += x; return tv; }
int main(void) { return f(1); }
