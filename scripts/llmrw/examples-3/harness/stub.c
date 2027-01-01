/* lavaMD and particlefilter seed their random numbers from time(); linking this in makes their
   output repeatable so it can be compared between compilers. Always compiled with gcc. */
#include <time.h>
time_t time(time_t* t) {
    if (t) *t = 1000000;
    return 1000000;
}
/* See omp.h. Always compiled with gcc, for the gcc and the gpucc build alike. */
#include <sys/time.h>
#include "omp.h"
void omp_set_num_threads(int n) { (void)n; }
int omp_get_num_threads(void) { return 1; }
int omp_get_max_threads(void) { return 1; }
int omp_get_thread_num(void) { return 0; }
int omp_get_num_procs(void) { return 1; }
double omp_get_wtime(void) {
    struct timeval tv;
    gettimeofday(&tv, 0);
    return (double)tv.tv_sec + (double)tv.tv_usec * 1e-6;
}
