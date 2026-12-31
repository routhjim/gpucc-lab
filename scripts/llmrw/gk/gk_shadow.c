/* Instrumented CPU run of a nest for scripts/llmrw/llmgk.py (check "shadow").
 *
 * The tool wraps the ORIGINAL nest in gk_shadow_begin / gk_shadow_end with the array list of the
 * proposal under test, and builds the program with AddressSanitizer. While the nest runs, every
 * byte of the harness's arrays outside the declared ranges is poisoned, so an access outside what
 * the proposal declared stops the program. In addition:
 *   a declared range must lie inside one of the arrays the harness allocated;
 *   'i' ranges are compared with a copy taken before the nest: the nest must not write them;
 *   'o' ranges are filled with a pattern first: a nest that reads them, or does not write all
 *       of them, then gives a result that differs from the reference run;
 *   the loop counters are compared with the final values the proposal states.
 * Arrays outside the arena (globals, locals) are only reported: nothing here can check them. */
#include <sanitizer/asan_interface.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern unsigned char* gk_arena;   /* the harness's arena and the arrays in it (defined by the generated harness) */
extern long gk_arena_len;
extern unsigned char* gk_reg_p[16];
extern long gk_reg_n[16];
extern int gk_nreg;

enum { MAXA = 16 };
static struct { void* p; long n; char d; void* snap; } A[MAXA];
static int NA;

static int in_arena(void* p) {
    return gk_arena && (unsigned char*)p >= gk_arena && (unsigned char*)p < gk_arena + gk_arena_len;
}
static int in_one_array(void* p, long n) {
    for (int r = 0; r < gk_nreg; r++)
        if ((unsigned char*)p >= gk_reg_p[r] && (unsigned char*)p + n <= gk_reg_p[r] + gk_reg_n[r]) return 1;
    return 0;
}

int gk_shadow_begin(int narr, void* const* p, const long* b, const char* dir) {
    if (narr < 1 || narr > MAXA) { fprintf(stderr, "gk-shadow: FAIL bad array count\n"); exit(3); }
    for (int i = 0; i < narr; i++) {
        if (dir[i] == 't') continue;
        if (b[i] < 1 || !p[i]) { fprintf(stderr, "gk-shadow: refused (empty array %d)\n", i); return 0; }
    }
    /* the run-time library's own test: what is written shares no byte with anything else */
    for (int i = 0; i < narr; i++) {
        if (dir[i] != 'o' && dir[i] != 'b') continue;
        for (int j = 0; j < narr; j++) {
            if (j == i || dir[j] == 't') continue;
            uintptr_t a = (uintptr_t)p[i], c = (uintptr_t)p[j];
            if (a < c + (uintptr_t)b[j] && c < a + (uintptr_t)b[i]) { fprintf(stderr, "gk-shadow: overlap\n"); return 0; }
        }
    }
    NA = narr;
    for (int i = 0; i < narr; i++) {
        A[i].p = p[i]; A[i].n = b[i]; A[i].d = dir[i]; A[i].snap = NULL;
        if (dir[i] == 't' || dir[i] == 'g') continue;
        if (!in_arena(p[i])) fprintf(stderr, "gk-shadow: note array %d is outside the harness's arrays: its range is not checked\n", i);
        else if (!in_one_array(p[i], b[i])) {
            fprintf(stderr, "gk-shadow: FAIL the declared extent of array %d reaches beyond the array the program passes\n", i);
            exit(3);
        }
        if (dir[i] == 'i') { A[i].snap = malloc((size_t)b[i]); memcpy(A[i].snap, p[i], (size_t)b[i]); }
        if (dir[i] == 'o') memset(p[i], 0xA5, (size_t)b[i]);
    }
    if (gk_arena) ASAN_POISON_MEMORY_REGION(gk_arena, (size_t)gk_arena_len);   /* the gaps between the arrays too */
    for (int i = 0; i < narr; i++)
        if (A[i].d != 't' && in_arena(A[i].p)) ASAN_UNPOISON_MEMORY_REGION(A[i].p, (size_t)A[i].n);
    fprintf(stderr, "gk-shadow: enter\n");
    return 1;
}

void gk_shadow_end(void) {
    if (gk_arena) ASAN_UNPOISON_MEMORY_REGION(gk_arena, (size_t)gk_arena_len);
    for (int i = 0; i < NA; i++) {
        if (!A[i].snap) continue;
        if (memcmp(A[i].snap, A[i].p, (size_t)A[i].n) != 0) {
            fprintf(stderr, "gk-shadow: FAIL the nest writes array %d, which the proposal declares as in\n", i);
            exit(3);
        }
        free(A[i].snap); A[i].snap = NULL;
    }
}

void gk_shadow_final(const char* name) {
    fprintf(stderr, "gk-shadow: FAIL after the nest the counter %s does not have the stated final value\n", name);
    exit(3);
}
