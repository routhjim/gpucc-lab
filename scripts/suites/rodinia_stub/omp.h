/* Single-threaded stand-in for <omp.h>: the Rodinia OpenMP programs are built without OpenMP
   (the pragmas are ignored), so the few runtime calls they make resolve to omp_stub.c. */
#ifndef GPUCC_OMP_STUB_H
#define GPUCC_OMP_STUB_H
void omp_set_num_threads(int n);
int omp_get_num_threads(void);
int omp_get_max_threads(void);
int omp_get_thread_num(void);
int omp_get_num_procs(void);
double omp_get_wtime(void);
#endif
