/* lavaMD and particlefilter seed their random numbers from time(); linking this in makes their
   output repeatable so it can be compared between compilers. Always compiled with gcc. */
#include <time.h>
time_t time(time_t* t) {
    if (t) *t = 1000000;
    return 1000000;
}
