// Tiny in-process sampling profiler: link into a -no-pie binary; set PROF_OUT=file.
#define _GNU_SOURCE
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h>
#include <ucontext.h>
#define MAXS (1<<20)
static unsigned long *samp; static volatile unsigned long ns;
static void h(int s, siginfo_t* si, void* uc){ (void)s;(void)si; if (ns < MAXS) samp[ns++] = ((ucontext_t*)uc)->uc_mcontext.gregs[REG_RIP]; }
__attribute__((constructor)) static void pinit(void){
  if (!getenv("PROF_OUT")) return;
  samp = malloc(sizeof(unsigned long)*MAXS);
  struct sigaction sa; sa.sa_sigaction = h; sa.sa_flags = SA_SIGINFO|SA_RESTART; sigemptyset(&sa.sa_mask); sigaction(SIGPROF,&sa,0);
  struct itimerval it = {{0,1000},{0,1000}}; setitimer(ITIMER_PROF,&it,0);
}
__attribute__((destructor)) static void pfini(void){
  const char* o = getenv("PROF_OUT"); if (!o || !samp) return;
  struct itimerval it = {{0,0},{0,0}}; setitimer(ITIMER_PROF,&it,0);
  FILE* f = fopen(o,"w"); for (unsigned long i=0;i<ns;i++) fprintf(f,"%lx\n",samp[i]); fclose(f);
}
