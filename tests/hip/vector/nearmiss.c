// Loop vectoriser: loops that look close to a recognised form and must NOT get a vector version
// (functions nm_*: run.sh checks the report names none of them), plus loops that are recognised but
// whose guard must send them down the scalar path at run time, or that read globals and variables
// whose address is taken, which the guard tests (functions g_*). Output must equal gcc's.
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define NI __attribute__((noinline)) static
#define N 200
static int32_t ga[N + 8], gb[N + 8], gc[N + 8];
static float gf[N + 8], gg[N + 8];
static int gn = N;
static int32_t* gp = ga;
static volatile int32_t gv[N];
typedef volatile int32_t vint;
typedef struct { int32_t x, y; } pair;
static pair gs[N];
static int32_t gsum;
NI int32_t ext(int32_t x) { return x * 3 + 1; }

NI void nm_stride2(int32_t* d, const int32_t* a, int n) { for (int i = 0; i < n; i += 2) d[i] = a[i] + 1; }
NI void nm_down(int32_t* d, const int32_t* a, int n) { for (int i = n - 1; i >= 0; i--) d[i] = a[i] + 1; }
NI void nm_cond_inv(int32_t* d, const int32_t* a, const int32_t* k, int n) { for (int i = 0; i < n; i++) d[i] = a[i] > 0 ? k[0] : 1; }   // k[0] may not be readable
NI void nm_ne(int32_t* d, const int32_t* a, int n) { for (int i = 0; i != n; i++) d[i] = a[i] + 1; }
NI void nm_call(int32_t* d, const int32_t* a, int n) { for (int i = 0; i < n; i++) d[i] = ext(a[i]); }
NI void nm_call_bound(int32_t* d, const int32_t* a, int n) { for (int i = 0; i < ext(n) / 4; i++) d[i] = a[i] + 1; }
NI void nm_volatile(int32_t* d, int n) { for (int i = 0; i < n; i++) d[i] = gv[i] + 1; }
NI void nm_volatile_td(int32_t* d, vint* a, int n) { for (int i = 0; i < n; i++) d[i] = a[i] + 1; }
NI void nm_volatile_n(int32_t* d, const int32_t* a, volatile int n) { for (int i = 0; i < n; i++) d[i] = a[i] + 1; }
NI int nm_break(const int32_t* a, int n) { int s = 0; for (int i = 0; i < n; i++) { if (a[i] == 77) break; s += a[i]; } return s; }
NI int nm_return(const int32_t* a, int n) { for (int i = 0; i < n; i++) if (a[i] > 1900) return i; return -1; }
NI void nm_counter_mod(int32_t* d, const int32_t* a, int n) { for (int i = 0; i < n; i++) { d[i] = a[i]; if (a[i] < 0) i++; } }
NI void nm_indirect(int32_t* d, const int32_t* a, const uint8_t* ix, int n) { for (int i = 0; i < n; i++) d[i] = a[ix[i]]; }
NI void nm_hist(uint32_t* h, const uint8_t* a, int n) { for (int i = 0; i < n; i++) h[a[i]]++; }
NI void nm_reverse(int32_t* d, const int32_t* a, int n) { for (int i = 0; i < n; i++) d[i] = a[n - 1 - i]; }
NI void nm_twice(int32_t* d, const int32_t* a, int n) { for (int i = 0; i < n / 2; i++) d[i] = a[2 * i]; }
NI void g_global_n(int32_t* d, const int32_t* a) { for (int i = 0; i < gn; i++) d[i] = a[i] + 1; }       // d may point at gn
NI void g_global_ptr(const int32_t* a, int n) { for (int i = 0; i < n; i++) gp[i] = a[i] + 1; }          // the store may hit gp
NI void g_addr_n(int32_t* d, const int32_t* a, int n) { int* pn = &n; for (int i = 0; i < n; i++) d[i] = a[i] + 1; (void)pn; }
NI void g_addr_k(int32_t* d, const int32_t* a, int n) { int k = 5; int* pk = &k; for (int i = 0; i < n; i++) d[i] = a[i] + k; *pk = 6; }
NI void g_addr_ptr(int32_t* d, const int32_t* a, int n) { const int32_t** pa = &a; for (int i = 0; i < n; i++) d[i] = a[i] + 1; (void)pa; }
NI void g_global_acc(const int32_t* a, int n) { for (int i = 0; i < n; i++) gsum += a[i]; }
NI void nm_deref_acc(int32_t* s, const int32_t* a, int n) { for (int i = 0; i < n; i++) *s += a[i]; }
NI int g_addr_acc(const int32_t* a, int n) { int s = 0; int* ps = &s; for (int i = 0; i < n; i++) s += a[i]; return s + *ps; }
NI int nm_acc_used(const int32_t* a, int n) { int s = 1; for (int i = 0; i < n; i++) s += a[i] ^ s; return s; }
NI int nm_acc_mul(const int32_t* a, int n) { int s = 1; for (int i = 0; i < n; i++) s *= a[i] | 1; return s; }
NI int nm_acc_mixed(const int32_t* a, int n) { int s = 1; for (int i = 0; i < n; i++) { s += a[i]; s ^= a[i]; } return s; }
NI uint32_t nm_hash(const uint32_t* a, int n) { uint32_t h = 2166136261u; for (int i = 0; i < n; i++) h = (h ^ a[i]) * 16777619u; return h; }
NI float nm_fp_sum(const float* a, int n) { float s = 0; for (int i = 0; i < n; i++) s += a[i]; return s; }           // no reassociation without the switch
NI double nm_fp_dot(const float* a, const float* b, int n) { double s = 0; for (int i = 0; i < n; i++) s += a[i] * b[i]; return s; }
NI long nm_max64(const int64_t* a, int n) { long m = a[0]; for (int i = 1; i < n; i++) if (a[i] > m) m = a[i]; return m; }
NI float nm_fmax(const float* a, int n) { float m = a[0]; for (int i = 1; i < n; i++) if (a[i] > m) m = a[i]; return m; }   // NaN order: only with the switch
NI int nm_max_other(const int32_t* a, const int32_t* b, int n) { int m = a[0]; for (int i = 1; i < n; i++) if (a[i] > m) m = b[i]; return m; }
NI int nm_argmax(const int32_t* a, int n) { int m = a[0], k = 0; for (int i = 1; i < n; i++) if (a[i] > m) { m = a[i]; k = i; } return k + m; }
NI void nm_cond_store(int32_t* d, const int32_t* a, int n) { for (int i = 0; i < n; i++) if (a[i] > 0) d[i] = a[i]; }
NI void nm_cond_load(int32_t* d, const int32_t* a, const int32_t* b, int n) { for (int i = 0; i < n; i++) d[i] = a[i] > 0 ? b[i] : 0; }   // b[i] may not be readable
NI void nm_div(int32_t* d, const int32_t* a, int n) { for (int i = 0; i < n; i++) d[i] = a[i] / 3; }
NI void nm_mod(int32_t* d, const int32_t* a, int n) { for (int i = 0; i < n; i++) d[i] = a[i] % 7; }
NI void nm_iota(int32_t* d, int n) { for (int i = 0; i < n; i++) d[i] = i * 2; }
NI void nm_not(int32_t* d, const int32_t* a, int n) { for (int i = 0; i < n; i++) d[i] = !a[i]; }
NI void nm_cmp_value(int32_t* d, const int32_t* a, int n) { for (int i = 0; i < n; i++) d[i] = (a[i] > 3) + 1; }
NI void nm_struct(pair* p, int n) { for (int i = 0; i < n; i++) p[i].x = p[i].y + 1; }
NI void nm_ptr_walk(int32_t* d, const int32_t* a, int n) { for (int i = 0; i < n; i++) *d++ = *a++ + 1; }
NI void nm_short_ctr(int32_t* d, const int32_t* a, short n) { for (short i = 0; i < n; i++) d[i] = a[i] + 1; }
NI void nm_char_plain(char* d, const char* a, int n) { for (int i = 0; i < n; i++) d[i] = a[i] + 1; }      // signedness of char is a flag
NI void nm_u32_to_f(float* d, const uint32_t* a, int n) { for (int i = 0; i < n; i++) d[i] = a[i]; }
NI void nm_f_to_i(int32_t* d, const float* a, int n) { for (int i = 0; i < n; i++) d[i] = (int32_t)a[i]; }
NI void nm_mul64(int64_t* d, const int64_t* a, int n) { for (int i = 0; i < n; i++) d[i] = a[i] * 3; }
NI void nm_sar64(int64_t* d, const int64_t* a, int n) { for (int i = 0; i < n; i++) d[i] = a[i] >> 3; }
NI void nm_varshift(int32_t* d, const int32_t* a, const int32_t* b, int n) { for (int i = 0; i < n; i++) d[i] = a[i] << (b[i] & 7); }
NI void nm_two_ctr(int32_t* d, const int32_t* a, int n) { int j = 0; for (int i = 0; i < n; i++) { d[j] = a[i]; j++; } }
NI void nm_comma(int32_t* d, const int32_t* a, int n) { int j; for (int i = 0, j = 0; i < n; i++) d[i] = a[i] + j; (void)j; }
NI void g_shadow(int32_t* d, const int32_t* a, int n) {
    for (int k = 0; k < 2; k++) { float n = 3.5f; (void)n; }
    { int32_t* gn = d; (void)gn; }
    for (int i = 0; i < gn; i++) d[i] = a[i] + n;   // gn is the global again here
}
NI void nm_while(int32_t* d, const int32_t* a, int n) { int i = 0; while (i < n) { d[i] = a[i] + 1; i++; } }
NI void nm_goto(int32_t* d, const int32_t* a, int n) { for (int i = 0; i < n; i++) { if (a[i] == 12345) goto out; d[i] = a[i]; } out:; }
NI void now_nested_decl(int32_t* d, const int32_t* a, int n) { for (int i = 0; i < n; i++) { { int t = a[i]; d[i] = t; } } }
NI void nm_ll_bound(int32_t* d, const int32_t* a, int n) { for (int i = 0; i < n * gn / gn; i++) d[i] = a[i] + 1; }

// look-alikes of "an invariant element as accumulator" (forms.c: acc_*): none of these may be promoted
NI void nm_acc_cond(int32_t* x, const int32_t* a, int n, int k) { for (int j = 0; j < n; j++) if (a[j] > 5000) x[k] += a[j]; }   // the store would become unconditional
NI void nm_acc_idx(int32_t* x, const int32_t* a, int n) { int k = 0; for (int j = 0; j < n; j++) { x[k] += a[j]; k++; } }          // the subscript moves
NI void nm_acc_idx2(int32_t* x, const int32_t* a, int n, int k) { for (int j = 0; j < n; j++) { x[k] += a[j]; k = a[j] & 7; } }
NI void nm_acc_idx3(int32_t* x, const int32_t* a, int n, int k) { for (int j = 0; j < n; j++) { k = a[j] & 7; x[k] += a[j]; } }
NI void nm_acc_call(int32_t* x, const int32_t* a, int n, int k) { for (int j = 0; j < n; j++) x[k] += ext(a[j]); }
NI void nm_acc_vol(const int32_t* a, int n, int k) { for (int j = 0; j < n; j++) gv[k] += a[j]; }
NI void nm_acc_rows(int32_t** x, const int32_t* a, int n, int k) { for (int j = 0; j < n; j++) x[k][1] += a[j]; }
NI void nm_acc_member(pair* p, const int32_t* a, int n, int k) { for (int j = 0; j < n; j++) p[k].x += a[j]; }
NI void nm_acc_gather(int32_t* x, const int32_t* a, const uint8_t* ix, int n) { for (int j = 0; j < n; j++) x[ix[j]] += a[j]; }
NI void nm_acc_bound(int32_t* x, const int32_t* a, int k) { for (int j = 0; j < x[k]; j++) x[k + 1] += a[j]; }                    // the bound reads memory
// look-alikes of "a temporary declared outside the loop"
NI long nm_tmp_carried(int32_t* d, const int32_t* a, int n) { int t = 3; for (int i = 0; i < n; i++) { d[i] = t; t = a[i]; } return t; }   // read before it is assigned
NI long nm_tmp_cond(int32_t* d, const int32_t* a, int n) { int t = 3; for (int i = 0; i < n; i++) { if (a[i] > 0) t = a[i]; d[i] = t; } return t; }
NI long nm_tmp_addr(int32_t* d, const int32_t* a, int n) { int t = 3; int* pt = &t; for (int i = 0; i < n; i++) { t = a[i] * 2; d[i] = t + 1; } return t + *pt; }
NI long nm_tmp_short(int32_t* d, const int32_t* a, int n) { short t = 3; for (int i = 0; i < n; i++) { t = a[i]; d[i] = t + 1; } return t; }
NI long nm_tmp_self(int32_t* d, const int32_t* a, int n) { int t = 3; for (int i = 0; i < n; i++) { t = t * 3 + a[i]; d[i] = t; } return t; }
NI long nm_tmp_global(int32_t* d, const int32_t* a, int n) { for (int i = 0; i < n; i++) { gn = a[i] * 2; d[i] = gn + 1; } return gn; }
// the address of a variable taken where a careless scan does not see a unary `&`
NI long nm_cast_ctr(int32_t* d, const int32_t* a, int n) { int i; char* pi = (char*)&i; for (i = 0; i < n; i++) d[i] = a[i] + 1; return i + *pi; }
NI long g_paren_acc(const int32_t* a, int n) { int s = 0; int* ps = (0, &(s)); for (int i = 0; i < n; i++) s += a[i]; return s + *ps; }   // (promoted, not "nm": see run.sh)
NI long nm_asm(int32_t* d, const int32_t* a, int n) { int i; __asm__ volatile("" : : "m"(i)); for (i = 0; i < n; i++) d[i] = a[i] + 1; return i; }

// an element another iteration stores, at a constant distance: never vectorised
NI void nm_prefix(uint32_t* a, int n) { for (int i = 1; i < n; i++) a[i] += a[i - 1]; }
NI void nm_carried(int32_t* a, const int32_t* b, int n) { for (int i = 1; i < n; i++) a[i] = a[i - 1] + b[i]; }
NI void nm_forward(int32_t* a, int n) { for (int i = 0; i < n - 1; i++) a[i] = a[i + 1] * 2; }
// recognised, but the run-time guard must refuse: a dependence at a distance of 20 elements (a loop of
// up to 20 iterations could run as vectors, a longer one may not), overlapping arguments, too few iterations
NI void g_far(int32_t* a, int n) { for (int i = 20; i < n; i++) a[i] = a[i - 20] + 1; }
NI void g_map(int32_t* d, const int32_t* a, int n) { for (int i = 0; i < n; i++) d[i] = a[i] * 3 + 1; }
// a promoted element that is the very variable the loop reads as a factor, or as its bound (valid C: same type)
static int32_t g_mul = 3; static int g_cnt;
NI void g_acc_scal(int32_t* x, const int32_t* a, int n, int k) { for (int j = 0; j < n; j++) x[k] += (a[j] & 3) - (g_mul >> 1); }
NI long g_acc_cnt(int32_t* x, const int32_t* a, int k) { int j; for (j = 0; j < g_cnt; j++) x[k] += a[j] | -2; return j; }   // adds -1 or -2: the bound comes down to meet j
NI long g_neg_bound(int32_t* d, const int32_t* a, int n) { unsigned i; for (i = 0; i < n; i++) { d[i] = a[i]; if (0) break; } return i; }   // (not vectorised: break)
NI long g_unsigned_wrap(const int32_t* a, unsigned n) { long s = 0; for (unsigned i = 4000000000u; i < n; i++) s += a[i - 4000000000u]; return s; }
static long rnd0(long v) { return v ^ 5; }
// ---- nests that look like the exchangeable ones (forms.c, ix_*) and are not ----
#define NW 16
typedef int32_t row_t[NW];
NI void now_ix_inner(int32_t C[][NW], int32_t A[][NW], int n) { for (int j = 0; j < n; j++) for (int k = 0; k < n; k++) C[k][j] = A[k][j] + 1; }        // the assigned element moves with the inner counter
NI long nm_ix_scalar(int32_t A[][NW], int n) { long s = 0; for (int j = 0; j < n; j++) for (int k = 0; k < n; k++) s += A[k][j]; return s; }      // a scalar is assigned
NI void nm_ix_tri(int32_t* x, int32_t A[][NW], int n) { for (int j = 0; j < n; j++) for (int k = 0; k < j; k++) x[j] += A[k][j]; }               // the inner bound depends on the outer counter
NI void nm_ix_tri2(int32_t* x, int32_t A[][NW], int n) { for (int j = 0; j < n; j++) for (int k = j; k < n; k++) x[j] += A[k][j]; }              // ... and the inner start
NI void nm_ix_fixed(int32_t* x, int32_t A[][NW], int n) { for (int j = 0; j < n; j++) for (int k = 0; k < n; k++) x[0] += A[k][j]; }             // one element for every j
NI void nm_ix_both(int32_t* x, int32_t A[][NW], int n) { for (int j = 0; j < n; j++) for (int k = 0; k < n; k++) x[j + k] += A[k][j]; }          // selected by both counters
NI void nm_ix_cond(int32_t* x, int32_t A[][NW], int n) { for (int j = 0; j < n; j++) for (int k = 0; k < n; k++) if (A[k][j] > 0) x[j] += A[k][j]; }
NI void nm_ix_glob(int32_t* x, int32_t A[][NW]) { for (int j = 0; j < g_cnt; j++) for (int k = 0; k < 5; k++) x[j] += A[k][j]; }                 // a bound in memory
NI void nm_ix_stale(int32_t* x, int32_t A[][NW], int n) { int k = 0; for (int j = 0; j < n; j++) { x[j] = A[k][j]; for (k = 0; k < n - 1; k++) x[j] += A[k][j]; } }   // the statement in front reads the inner counter the pass before left
NI long nm_ix_addr(int32_t* x, int32_t A[][NW], int n) { int k; int* pk = &k; for (int j = 0; j < n; j++) for (k = 0; k < n; k++) x[j] += A[k][j]; return *pk; }
NI void nm_ix_step(int32_t* x, int32_t A[][NW], int n) { for (int j = 0; j < n; j += 2) for (int k = 0; k < n; k++) x[j] += A[k][j]; }
NI void now_ix_two(int32_t* x, int32_t A[][NW], int n) { for (int j = 0; j < n; j++) { for (int k = 0; k < n; k++) x[j] += A[k][j]; for (int k = 0; k < n; k++) x[j] ^= A[k][j]; } }   // two inner loops
NI void nm_ix_call(int32_t* x, int32_t A[][NW], int n) { for (int j = 0; j < n; j++) for (int k = 0; k < n; k++) x[j] += (int32_t)rnd0(A[k][j]); }
NI void nm_ix_mirror(int32_t* x, int32_t A[][NW], int n) { for (int k = 0; k < n; k++) { for (int j = 0; j < n; j++) x[j] += A[j][k]; x[k] ^= 1; } }   // assigned by the inner counter, and a statement after the loop
NI void now_ix_diag(int32_t C[][NW], int32_t A[][NW], int n, int i) { for (int j = i; j < n; j++) { for (int k = 0; k < n; k++) C[i][j] += A[k][j] * A[k][i]; C[j][i] = C[i][j]; } }   // both spellings name C[i][i] in the first pass (covariance)
// exchanged, but the test at run time must refuse: the assigned vector lies in the matrix
NI void g_ix_same(int32_t* x, int32_t A[][NW], int n) { for (int j = 0; j < n; j++) { for (int k = 0; k < n; k++) x[j] += A[k][j]; x[j + 1] = 1; } }          // ... two spellings of one assigned array: one pass writes what the next reads
NI void g_ix(int32_t* x, int32_t A[][NW], int n) { for (int j = 0; j < n; j++) for (int k = 0; k < n; k++) x[j] += A[k][j] * 3; }

// A label whose address is taken is a possible target of every `goto *` of the function: a loop that
// holds one has a second entry, and neither a vector version in front of it nor an exchange of its
// nest may be made. (The same loops without the label are vectorised: forms.c map_add, ix_mvt.)
NI void nm_lab_body(int32_t* d, const int32_t* a, int n, int e) { int i = e; if (e) goto *(&&in); for (i = 0; i < n; i++) { d[i] = a[i] * 3 + 1; in: d[i] += a[i]; } }
NI void nm_lab_first(int32_t* d, const int32_t* a, int n, int e) { int i = e; if (e) goto *(&&in); for (i = 0; i < n; i++) { in: d[i] = a[i] * 3 + 1; } }
NI void nm_lab_last(int32_t* d, const int32_t* a, int n, int e) { int i = e; if (e) goto *(&&end); for (i = 0; i < n; i++) { d[i] = a[i] * 3 + 1; end:; } }
NI long nm_lab_const(const int32_t* a, int e) { int i = e; uint32_t s = 0; if (e) goto *(&&in); for (i = 0; i < 16; i++) { in: s += (uint32_t)a[i]; } return s; }
NI void nm_lab_inner(int32_t* x, row_t* A, const int32_t* y, int n, int e) { int i = 0, j = e; if (e) goto *(&&mid); for (i = 0; i < n; i++) for (j = 0; j < n; j++) { mid: x[i] = x[i] + A[j][i] * y[j]; } }
NI void nm_lab_outer(int32_t* x, row_t* A, const int32_t* y, int n, int e) { int i = e, j; if (e) goto *(&&mid); for (i = 0; i < n; i++) { mid: for (j = 0; j < n; j++) x[i] = x[i] + A[j][i] * y[j]; } }

static uint32_t rs = 7;
static uint32_t rnd(void) { rs = rs * 1664525u + 1013904223u; return rs >> 4; }
static unsigned long long h64(const void* p, size_t n) { const unsigned char* c = p; unsigned long long h = 1469598103934665603ull; for (size_t i = 0; i < n; i++) h = (h ^ c[i]) * 1099511628211ull; return h; }
static void reset(void) {
    for (int i = 0; i < N + 8; i++) { ga[i] = (int32_t)(rnd() % 4001) - 2000; gb[i] = (int32_t)(rnd() % 4001) - 2000; gc[i] = 0; gf[i] = ga[i] * 0.125f; gg[i] = gb[i] * 0.5f; }
    for (int i = 0; i < N; i++) { gv[i] = ga[i]; gs[i].x = ga[i]; gs[i].y = gb[i]; }
    gn = N; gp = gc; gsum = 0;
}
#define T(name, call) do { reset(); long r_ = 0; call; printf("%-16s %016llx %ld\n", name, h64(gc, sizeof gc) ^ h64(ga, sizeof ga) ^ h64(gs, sizeof gs) ^ h64(gg, sizeof gg), r_ + gsum); } while (0)

int main(void) {
    static uint32_t hist[256]; static uint8_t ix[N]; static char ca[N], cb[N]; static int64_t qa[N], qb[N];
    for (int i = 0; i < N; i++) { ix[i] = (uint8_t)(rnd() % N); ca[i] = (char)rnd(); qa[i] = (int64_t)rnd() * rnd() - 5; }
    T("stride2", nm_stride2(gc, ga, N)); T("down", nm_down(gc, ga, N)); T("cond_inv", nm_cond_inv(gc, ga, gb, N)); T("ne", nm_ne(gc, ga, N));
    T("call", nm_call(gc, ga, N)); T("call_bound", nm_call_bound(gc, ga, 100)); T("volatile", nm_volatile(gc, N));
    T("volatile_td", nm_volatile_td(gc, gv, N)); T("volatile_n", nm_volatile_n(gc, ga, N)); T("break", r_ = nm_break(ga, N));
    T("return", r_ = nm_return(ga, N)); T("counter_mod", nm_counter_mod(gc, ga, N)); T("indirect", nm_indirect(gc, ga, ix, N));
    T("hist", { nm_hist(hist, ix, N); r_ = (long)h64(hist, sizeof hist); }); T("reverse", nm_reverse(gc, ga, N)); T("twice", nm_twice(gc, ga, N));
    T("global_n", g_global_n(gc, ga));
    T("global_ptr", g_global_ptr(ga, N)); T("addr_n", g_addr_n(gc, ga, N)); T("addr_k", g_addr_k(gc, ga, N)); T("addr_ptr", g_addr_ptr(gc, ga, N));
    T("global_acc", g_global_acc(ga, N)); T("deref_acc", { int32_t s = 3; nm_deref_acc(&s, ga, N); r_ = s; });
    T("deref_acc_alias", { nm_deref_acc(ga + 50, ga, N); r_ = ga[50]; });
    T("addr_acc", r_ = g_addr_acc(ga, N)); T("acc_used", r_ = nm_acc_used(ga, N)); T("acc_mul", r_ = nm_acc_mul(ga, N));
    T("acc_mixed", r_ = nm_acc_mixed(ga, N)); T("hash", r_ = nm_hash((uint32_t*)ga, N));
    T("fp_sum", { float f = nm_fp_sum(gf, N); memcpy(&r_, &f, 4); }); T("fp_dot", { double f = nm_fp_dot(gf, gg, N); memcpy(&r_, &f, 8); });
    T("max64", r_ = nm_max64(qa, N)); T("fmax", { float f = nm_fmax(gf, N); memcpy(&r_, &f, 4); }); T("max_other", r_ = nm_max_other(ga, gb, N)); T("argmax", r_ = nm_argmax(ga, N)); T("cond_store", nm_cond_store(gc, ga, N)); T("cond_load", nm_cond_load(gc, ga, gb, N));
    T("div", nm_div(gc, ga, N)); T("mod", nm_mod(gc, ga, N)); T("iota", nm_iota(gc, N)); T("not", nm_not(gc, ga, N));
    T("cmp_value", nm_cmp_value(gc, ga, N)); T("struct", nm_struct(gs, N)); T("ptr_walk", nm_ptr_walk(gc, ga, N));
    T("short_ctr", nm_short_ctr(gc, ga, N)); T("char_plain", { nm_char_plain(cb, ca, N); r_ = (long)h64(cb, N); });
    T("u32_to_f", nm_u32_to_f(gg, (uint32_t*)ga, N)); T("f_to_i", nm_f_to_i(gc, gf, N));
    T("mul64", { nm_mul64(qb, qa, N); r_ = (long)h64(qb, sizeof qb); }); T("sar64", { nm_sar64(qb, qa, N); r_ = (long)h64(qb, sizeof qb); });
    T("varshift", nm_varshift(gc, ga, gb, N)); T("two_ctr", nm_two_ctr(gc, ga, N)); T("comma", nm_comma(gc, ga, N));
    T("shadow", g_shadow(gc, ga, 9)); T("while", nm_while(gc, ga, N)); T("goto", nm_goto(gc, ga, N)); T("nested_decl", now_nested_decl(gc, ga, N));
    T("ll_bound", nm_ll_bound(gc, ga, N));
    T("prefix", nm_prefix((uint32_t*)ga, N)); T("carried", nm_carried(ga, gb, N)); T("forward", nm_forward(ga, N));
    T("acc_cond", nm_acc_cond(gc, ga, N, 3)); T("acc_idx", nm_acc_idx(gc, ga, N)); T("acc_idx2", nm_acc_idx2(gc, ga, N, 1)); T("acc_idx3", nm_acc_idx3(gc, ga, N, 1));
    T("acc_call", nm_acc_call(gc, ga, N, 3)); T("acc_vol", { nm_acc_vol(ga, N, 3); r_ = gv[3]; });
    T("acc_rows", { int32_t* rows[2]; rows[0] = gc; rows[1] = gc + 50; nm_acc_rows(rows, ga, N, 1); }); T("acc_member", nm_acc_member(gs, ga, N, 3));
    T("acc_gather", nm_acc_gather(gc, ga, ix, N)); T("acc_bound", { gc[5] = 60; nm_acc_bound(gc, ga, 5); });
    T("acc_bound_al", { gc[5] = 60; gc[6] = 0; nm_acc_bound(gc + 1, ga, 4); gc[4] = 50; nm_acc_bound(gc, ga + 100, 4); });   // the accumulator is the bound's neighbour, then the bound itself
    T("tmp_carried", r_ = nm_tmp_carried(gc, ga, N)); T("tmp_cond", r_ = nm_tmp_cond(gc, ga, N)); T("tmp_addr", r_ = nm_tmp_addr(gc, ga, N));
    T("tmp_short", r_ = nm_tmp_short(gc, ga, N)); T("tmp_self", r_ = nm_tmp_self(gc, ga, N)); T("tmp_global", r_ = nm_tmp_global(gc, ga, N));
    T("cast_ctr", r_ = nm_cast_ctr(gc, ga, N)); T("paren_acc", r_ = g_paren_acc(ga, N)); T("asm", r_ = nm_asm(gc, ga, N));
    T("g_acc_scal", { g_mul = 3; g_acc_scal(gc, ga, N, 2); r_ = g_mul; }); T("g_acc_scal_al", { g_mul = 3; g_acc_scal(&g_mul, ga, N, 0); r_ = g_mul; });
    T("g_acc_cnt", { g_cnt = N; r_ = g_acc_cnt(gc, ga, 2) + g_cnt; }); T("g_acc_cnt_al", { g_cnt = N; r_ = g_acc_cnt(&g_cnt, ga, 0) * 1000 + g_cnt; });
    T("g_far", g_far(ga, N)); T("g_far_short", g_far(ga, 39)); T("g_far_16", g_far(ga, 36));
    for (int n = 0; n < 20; n++) T("g_map_small", g_map(gc, ga, n));
    T("g_map_ovl", g_map(ga + 1, ga, N - 2)); T("g_map_ovl2", g_map(ga, ga + 3, N - 4)); T("g_map_same", g_map(ga, ga, N));
    T("g_neg_bound", r_ = g_neg_bound(gc, ga, 0)); T("g_unsigned_wrap", r_ = g_unsigned_wrap(ga, 4000000100u));
    #define RW(p) ((row_t*)(p))
    T("ix_inner", now_ix_inner(RW(gc), RW(ga), 12)); T("ix_scalar", r_ = nm_ix_scalar(RW(ga), 12)); T("ix_tri", nm_ix_tri(gc, RW(ga), 12)); T("ix_tri2", nm_ix_tri2(gc, RW(ga), 12));
    T("ix_fixed", nm_ix_fixed(gc, RW(ga), 12)); T("ix_both", nm_ix_both(gc, RW(ga), 12)); T("ix_cond", nm_ix_cond(gc, RW(ga), 12)); T("ix_glob", { g_cnt = 12; nm_ix_glob(gc, RW(ga)); });
    T("ix_stale", nm_ix_stale(gc, RW(ga), 12)); T("ix_addr", r_ = nm_ix_addr(gc, RW(ga), 12)); T("ix_step", nm_ix_step(gc, RW(ga), 12)); T("ix_two", now_ix_two(gc, RW(ga), 12));
    T("ix_call", nm_ix_call(gc, RW(ga), 12)); T("ix_mirror", nm_ix_mirror(gc, RW(ga), 12)); T("g_ix_same", g_ix_same(gc, RW(ga), 12)); T("ix_diag", now_ix_diag(RW(gc), RW(ga), 12, 2));
    T("g_ix", g_ix(gc, RW(ga), 12)); T("g_ix_in", g_ix(ga + 3 * NW, RW(ga), 12)); T("g_ix_in0", g_ix(ga, RW(ga), 12)); T("g_ix_last", g_ix(ga + 11 * NW + 11, RW(ga), 12));
    T("g_ix_past", g_ix(ga + 11 * NW + 12, RW(ga), 12)); T("g_ix_before", g_ix(ga, RW(ga + 12), 12)); T("g_ix_before1", g_ix(ga, RW(ga + 11), 12));
    T("lab_body", nm_lab_body(gc, ga, N, 0)); T("lab_body_in", nm_lab_body(gc, ga, N, 7)); T("lab_first", nm_lab_first(gc, ga, N, 0)); T("lab_first_in", nm_lab_first(gc, ga, N, 9));
    T("lab_last", nm_lab_last(gc, ga, N, 0)); T("lab_last_in", nm_lab_last(gc, ga, N, 11)); T("lab_const", r_ = nm_lab_const(ga, 0)); T("lab_const_in", r_ = nm_lab_const(ga, 5));
    T("lab_inner", nm_lab_inner(gc, RW(ga), gb, 12, 0)); T("lab_inner_in", nm_lab_inner(gc, RW(ga), gb, 12, 5)); T("lab_outer", nm_lab_outer(gc, RW(ga), gb, 12, 0)); T("lab_outer_in", nm_lab_outer(gc, RW(ga), gb, 12, 7));
    return 0;
}
