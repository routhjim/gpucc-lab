// __attribute__((weakref("name"))): a static declaration that stands for another symbol, weakly
#include <stdio.h>
#include <pthread.h>
static int wr(pthread_t, void **) __attribute__((weakref("pthread_nosuch")));
static int w2(const char *) __attribute__((weakref("puts")));
static __typeof(puts) w3 __attribute__((__weakref__("puts")));
int main(void) { printf("%d %d\n", wr != 0, w2 != 0); w2("x"); w3("y"); return 0; }
