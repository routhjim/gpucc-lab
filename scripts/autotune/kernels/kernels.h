// The twelve loop kernels of tests/hip/loops.c, one per translation unit so that each can be compiled
// with its own settings and placed on its own. driver.c times them.
#include <stdint.h>
typedef struct { double x, y, z, vx, vy, vz, m; } Body;
uint64_t k_sum_u32(const uint32_t* a, int n);
int64_t  k_dot_i32(const int32_t* a, const int32_t* b, int n);
void     k_saxpy(float* y, const float* x, float a, int n);
double   k_dot_f64(const double* a, const double* b, int n);
void     k_matmul(double* c, const double* a, const double* b, int n);
void     k_stencil(float* out, const float* in, int w, int h);
void     k_histogram(uint32_t* hist, const uint8_t* data, int n);
void     k_prefix_sum(uint32_t* a, int n);
uint32_t k_xorshift_mix(uint32_t* a, int n);
int      k_count_if(const int32_t* a, int n, int32_t lo, int32_t hi);
void     k_byte_scale(uint8_t* dst, const uint8_t* src, int n, int num, int shift);
void     k_nbody_step(Body* b, int n, double dt);
