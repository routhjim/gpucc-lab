// ERROR: unsupported: thread-local storage
#include <stdio.h>
#include <pthread.h>
static __thread int tv = 1;
void* th(void* p) { tv += (int)(long)p; return (void*)(long)tv; }
int main(void) { pthread_t a; void* r; pthread_create(&a, 0, th, (void*)1); pthread_join(a, &r); printf("%ld %d\n", (long)r, tv); return 0; }
