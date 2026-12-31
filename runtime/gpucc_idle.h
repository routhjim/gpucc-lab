/* Interface between code compiled with -fidle-cores and runtime/gpucc_idle.c. src/idle_rewrite.hpp writes these
   declarations into the program with the same sizes. */
#ifndef GPUCC_IDLE_H
#define GPUCC_IDLE_H
struct gpucc_ic_job { void (*f)(void *); long w[9]; };         /* f gets the job itself; arguments and result follow it */
struct gpucc_ic_site { long skip, depth, ns, small, pad[4]; }; /* one per place that opens a region; skip: go plain that many times without asking */
int  gpucc_ic_enter(struct gpucc_ic_site *);                   /* how deep to cut; 0: run the plain code */
void gpucc_ic_leave(struct gpucc_ic_site *);
void gpucc_ic_push(struct gpucc_ic_job *);
void gpucc_ic_join(struct gpucc_ic_job *);                     /* in the reverse order of the pushes; the result is there afterwards */
#endif
