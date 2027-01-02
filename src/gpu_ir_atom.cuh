#pragma once
// Atomic operations of the stages that also run on the host with one thread (tests/hip/vreg_host.cu): each returns the old value.
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
#define VR_AT(dev, host) return dev
#else
#define VR_AT(dev, host) { const uint32_t o = *p; host; return o; }
#endif
__host__ __device__ __forceinline__ uint32_t vr_or(uint32_t* p, uint32_t x)  { VR_AT(atomicOr(p, x), *p = o | x); }
__host__ __device__ __forceinline__ uint32_t vr_and(uint32_t* p, uint32_t x) { VR_AT(atomicAnd(p, x), *p = o & x); }
__host__ __device__ __forceinline__ uint32_t vr_add(uint32_t* p, uint32_t x) { VR_AT(atomicAdd(p, x), *p = o + x); }
__host__ __device__ __forceinline__ uint32_t vr_max(uint32_t* p, uint32_t x) { VR_AT(atomicMax(p, x), *p = o > x ? o : x); }
__host__ __device__ __forceinline__ uint32_t vr_min(uint32_t* p, uint32_t x) { VR_AT(atomicMin(p, x), *p = o < x ? o : x); }
__host__ __device__ __forceinline__ uint32_t vr_xchg(uint32_t* p, uint32_t x) { VR_AT(atomicExch(p, x), *p = x); }
__host__ __device__ __forceinline__ uint32_t vr_cas(uint32_t* p, uint32_t c, uint32_t x) { VR_AT(atomicCAS(p, c, x), if (o == c) *p = x); }
#undef VR_AT
