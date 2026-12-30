/* Was wrong on hip-port f8b6a93..d3b86e0 with the dataflow optimizer on (fixed: flags check in the value pass),
 * passes with GPUCC_OPT2=0 or with bit 512 (if-conversion) or bit 2 (value tracking) off.
 * Expected output (gcc): "0 0", "8 8", "8 8". gpucc prints "0 0" three times.
 *
 * Cause: in round 0 of the opt2 driver, o2_ifconv_chunk turns `jcc; R = a; jmp; R = z` into
 * `T = z; R = a; cmovcc R, T`, and o2_values_chunk then runs with the liveness computed before that
 * rewrite. At the old jump the flags were dead, so `T = z` with z known to be 0 is folded to
 * `mov T, 0`, which is encoded as `xor` and destroys the flags the cmov reads (dead-code removal then
 * also deletes the compare). Any constant-zero arm held in a register triggers it; inlined helpers
 * called with a literal 0 make that common. */
#include <stdio.h>
__attribute__((noinline)) int sel(int c, int a) { int z = 0; return c ? a : z; }
static inline int pick(int c, int a, int b) { if (c) return a; return b; }
__attribute__((noinline)) int sel2(int c) { return pick(c, 8, 0); }
int main(void) { for (int c = 0; c < 3; c++) printf("%d %d\n", sel(c, 8), sel2(c)); return 0; }
