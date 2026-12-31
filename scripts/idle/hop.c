/* Hand-over round trip between two CPUs. usage: hop CPU_A CPU_B 0|1   (1: both sleep in a futex) */
#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>
#include <sys/syscall.h>
#include <linux/futex.h>
static _Alignas(128) atomic_int a; static _Alignas(128) atomic_int b; static int N, slp;
static void pin(int c){ cpu_set_t s; CPU_ZERO(&s); CPU_SET(c,&s); sched_setaffinity(0,sizeof s,&s); }
static void wait_(atomic_int*p,int v){ if(slp){ int c; while((c=atomic_load(p))!=v) syscall(SYS_futex,p,FUTEX_WAIT_PRIVATE,c,0,0,0); } else while(atomic_load_explicit(p,memory_order_acquire)!=v) __builtin_ia32_pause(); }
static void put(atomic_int*p,int v){ atomic_store(p,v); if(slp) syscall(SYS_futex,p,FUTEX_WAKE_PRIVATE,1,0,0,0); }
static void*w(void*x){ pin((int)(long)x); for(int i=1;i<=N;i++){ wait_(&a,i); put(&b,i);} return 0; }
int main(int c,char**v){ int A=atoi(v[1]),B=atoi(v[2]); slp=atoi(v[3]); N=slp?30000:1000000; pin(A); pthread_t t; pthread_create(&t,0,w,(void*)(long)B); struct timespec x,y; clock_gettime(CLOCK_MONOTONIC,&x); for(int i=1;i<=N;i++){ put(&a,i); wait_(&b,i);} clock_gettime(CLOCK_MONOTONIC,&y); pthread_join(t,0); printf("%.0f ns", ((y.tv_sec-x.tv_sec)*1e9+y.tv_nsec-x.tv_nsec)/N); }
