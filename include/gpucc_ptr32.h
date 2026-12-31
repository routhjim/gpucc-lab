// 32-bit pointers inside data structures (docs/ptr32.md).
//
//     #include "gpucc_ptr32.h"
//     struct node { struct node * GPUCC_PTR32 next; int key; };      // 8 bytes, not 16
//
// Compile with gpucc and link with `gpucc -fptr32`: malloc() then hands out addresses below 4 GB.
// Any other compiler sees an ordinary pointer and an ordinary malloc.
#ifndef GPUCC_PTR32_H
#define GPUCC_PTR32_H
#include <stddef.h>
#ifdef __GPUCC__
#define GPUCC_PTR32 __attribute__((gpucc_ptr32))
#else
#define GPUCC_PTR32
#endif
#ifdef __cplusplus
extern "C" {
#endif
#ifdef __GPUCC__
// Defined by the library. A program that includes this header does not link without -fptr32: the
// library is also what turns a failed range test into a message.
extern const char gpucc_ptr32_link_with_fptr32[];
__attribute__((used)) static const char *const gpucc_ptr32_needs_library = gpucc_ptr32_link_with_fptr32;
#endif
#ifdef __cplusplus
}
#endif
#endif
