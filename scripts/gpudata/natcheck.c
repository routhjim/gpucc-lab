/* For the checked build of the function (measure.py): every load and store must lie in an array, in a live block of malloc, on the stack or in the
   program's own data. The calls come from the compiler's thread sanitizer pass. (The address sanitizer reserves more address space than env.sh allows.) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
extern char __executable_start, _end;
typedef struct { char *a, *e; } Block;
static Block* bl; static long nb, room, last; static char* top;
__attribute__((constructor)) static void start(void) { top = (char*)((unsigned long)__builtin_frame_address(0) + 131072); }
static void die(const char* m) { printf("{\"error\": \"%s\"}\n", m); fflush(stdout); _exit(70); }
void gd_block(void* p, size_t n) { if (!p) return; if (nb == room) { room = room * 2 + 64; bl = realloc(bl, room * sizeof *bl); if (!bl) die("no memory"); } bl[nb].a = p; bl[nb++].e = (char*)p + n; }
void* gd_malloc(size_t n) { void* p = malloc(n ? n : 1); if (p) memset(p, 0xA5, n); gd_block(p, n); return p; }
void* gd_calloc(size_t m, size_t n) { void* p = calloc(m ? m : 1, n ? n : 1); gd_block(p, m * n); return p; }
void gd_free(void* p) { if (!p) return; for (long k = nb - 1; k >= 0; k--) if (bl[k].a == p) { bl[k] = bl[--nb]; free(p); return; } die("free of something else"); }
void* gd_realloc(void* p, size_t n) { void* q = gd_malloc(n); if (p) { long k = nb - 1; while (k >= 0 && bl[k].a != p) k--; if (k < 0) die("realloc of something else"); size_t m = bl[k].e - bl[k].a; memcpy(q, p, m < n ? m : n); gd_free(p); } return q; }
static inline void ok(const void* p, long n) {
    const char* a = p; if (last < nb && a >= bl[last].a && a + n <= bl[last].e) return;
    for (long k = nb - 1; k >= 0; k--) if (a >= bl[k].a && a + n <= bl[k].e) { last = k; return; }
    if (((unsigned long)a > (unsigned long)__builtin_frame_address(0) - 65536 && a < top) || (a >= &__executable_start && a < &_end)) return;
    die("access outside the arrays");
}
#define A(n) void __tsan_read##n(void* p) { ok(p, n); } void __tsan_write##n(void* p) { ok(p, n); } void __tsan_read_write##n(void* p) { ok(p, n); } \
  void __tsan_unaligned_read##n(void* p) { ok(p, n); } void __tsan_unaligned_write##n(void* p) { ok(p, n); } void __tsan_unaligned_read_write##n(void* p) { ok(p, n); }
A(1) A(2) A(4) A(8) A(16)
void __tsan_read_range(void* p, unsigned long n) { if (n) ok(p, n); }
void __tsan_write_range(void* p, unsigned long n) { if (n) ok(p, n); }
void* __tsan_memcpy(void* d, const void* s, unsigned long n) { if (n) { ok(s, n); ok(d, n); } return memcpy(d, s, n); }
void* __tsan_memmove(void* d, const void* s, unsigned long n) { if (n) { ok(s, n); ok(d, n); } return memmove(d, s, n); }
void* __tsan_memset(void* d, int c, unsigned long n) { if (n) ok(d, n); return memset(d, c, n); }
void __tsan_init(void) {} void __tsan_func_entry(void* p) { (void)p; } void __tsan_func_exit(void) {} void __tsan_vptr_update(void** a, void* b) { (void)a; (void)b; } void __tsan_vptr_read(void** a) { (void)a; }
