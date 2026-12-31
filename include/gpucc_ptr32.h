// 32-bit pointers inside data structures (docs/ptr32.md).
//
//     #include "gpucc_ptr32.h"
//     struct node { struct node * GPUCC_PTR32 next; int key; };      // 8 bytes, not 16
//
// gpucc stores such a pointer in 4 bytes and links a malloc() whose addresses fit. Any other compiler, and
// `gpucc -fno-ptr32`, sees an ordinary pointer and an ordinary malloc.
#ifndef GPUCC_PTR32_H
#define GPUCC_PTR32_H
#ifdef __GPUCC__
#define GPUCC_PTR32 __attribute__((gpucc_ptr32))
#else
#define GPUCC_PTR32
#endif
#ifdef __cplusplus
extern "C" {
#endif
// The structures of the two kinds of file differ, and so do the forms (-fptr32=34g, 10g, 4g). Each file says what
// it was compiled for: the first kind needs the library of its form, the second defines a name that the
// libraries define as something else. Files that do not match do not link.
#if defined(__GPUCC__) && !defined(__GPUCC_NO_PTR32__)
#if defined(__GPUCC_PTR32_4G__)
#define GPUCC_PTR32_LIB gpucc_ptr32_lib_4g
#elif defined(__GPUCC_PTR32_10G__)
#define GPUCC_PTR32_LIB gpucc_ptr32_lib_10g
#else
#define GPUCC_PTR32_LIB gpucc_ptr32_lib_34g
#endif
extern const char GPUCC_PTR32_LIB[];
__attribute__((used)) static const char *const gpucc_ptr32_needs_library = GPUCC_PTR32_LIB;
#elif defined(__GPUCC__) || defined(__GNUC__)
extern const char gpucc_ptr32_and_fno_ptr32_files_mixed[1];
__attribute__((weak, used)) const char gpucc_ptr32_and_fno_ptr32_files_mixed[1] = {0};
#endif
#ifdef __cplusplus
}
#endif
#endif
