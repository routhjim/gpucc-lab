#!/bin/bash
# Every header of C11 by itself, and something of it used: the same output as gcc's: c11headers.sh <gpucc> <work directory>
# What gpucc does not have must be refused (x), never compiled to something else.
G=$1; W=$2; bad=0
mk() { printf '#include <%s>\n%s\n' "$1" "$2" > $W/c11h.c; rm -f $W/c11h.g $W/c11h.o $W/c11h.p; }
t() { mk "$1" "$2"; gcc -std=gnu17 -w $W/c11h.c -o $W/c11h.g -lm || { echo "gcc refuses <$1>"; bad=1; return; }
      $G $W/c11h.c -o $W/c11h.p -lm > $W/c11h.err 2>&1 || { echo "<$1> refused: $(grep -m1 error $W/c11h.err)"; bad=1; return; }
      $W/c11h.g > $W/c11h.a; local a=$?; $W/c11h.p > $W/c11h.b; local b=$?
      [ $a = $b ] && cmp -s $W/c11h.a $W/c11h.b || { echo "<$1>: exit code $b instead of $a, or another output"; bad=1; }; }
x() { mk "$1" "$2"; $G -c $W/c11h.c -o $W/c11h.o > $W/c11h.err 2>&1 && { echo "<$1> is accepted now: make it a test with a result"; bad=1; }
      grep -q "error" $W/c11h.err || { echo "<$1>: refused without a message"; bad=1; }; }
t assert.h 'int main(void) { int x = 3; assert(x == 3); static_assert(sizeof(int) == 4, "int"); return x; }'
t ctype.h 'int main(void) { return toupper(99) + !!isdigit(55) + !!isalpha(55); }'
t errno.h 'int main(void) { errno = ERANGE; return errno + EDOM; }'
t fenv.h 'int main(void) { feclearexcept(FE_ALL_EXCEPT); feraiseexcept(FE_INEXACT); return fetestexcept(FE_INEXACT) == FE_INEXACT ? 5 : 6; }'
t float.h 'int main(void) { return DBL_DIG + FLT_MANT_DIG + DBL_MAX_EXP / 100 + (FLT_EPSILON > DBL_EPSILON) + (DBL_MIN < FLT_MIN); }'
t inttypes.h 'int main(void) { int64_t x = strtoimax("-77", 0, 10); return (int)imaxabs(x) + sizeof(PRId64) + sizeof(SCNx32); }'
t iso646.h 'int main(void) { int a = 5, b = 3; a and_eq compl 1; b or_eq 8; b xor_eq 1; return (a bitand 4) + (b bitor 1) + (a xor b) + (a not_eq b and not (a == 9) or b == 2); }'
t limits.h 'int main(void) { return (INT_MAX == 2147483647) + (LLONG_MIN < 0) + CHAR_BIT + (UCHAR_MAX >> 4) + (CHAR_MIN == SCHAR_MIN); }'
t locale.h 'int main(void) { setlocale(LC_ALL, "C"); return localeconv()->decimal_point[0]; }'
t math.h 'int main(void) { volatile double x = 2.25; return (int)(sqrt(x) * 10) + (int)floor(x) + (int)fmax(x, 7) + !!isnan(NAN) + !!isinf(INFINITY) + signbit(-x) * 0; }'
t setjmp.h 'static jmp_buf b; static void f(int x) { longjmp(b, x); } int main(void) { int r = setjmp(b); if (!r) f(41); return r; }'
t signal.h 'static volatile sig_atomic_t s; static void h(int n) { s = n; } int main(void) { signal(SIGTERM, h); raise(SIGTERM); return s; }'
t stdalign.h 'alignas(64) static char a[3]; struct S { char c; alignas(16) int i; }; int main(void) { return ((unsigned long)a % 64) + alignof(double) + sizeof(struct S) + __alignas_is_defined; }'
t stdarg.h 'static int f(int n, ...) { va_list a, b; int s = 0; va_start(a, n); va_copy(b, a); while (n--) s += va_arg(a, int); s += va_arg(b, int); va_end(a); va_end(b); return s; } int main(void) { return f(3, 1, 2, 30); }'
t stdbool.h 'int main(void) { bool b = 55; return b + true + false + __bool_true_false_are_defined; }'
t stddef.h 'struct S { char c; long l; }; int main(void) { wchar_t w = 1; ptrdiff_t d = -1; max_align_t m; return offsetof(struct S, l) + sizeof(size_t) + sizeof w + (d < 0) + (NULL == 0) + (sizeof m >= 16); }'
t stdint.h 'int main(void) { uint8_t a = 255; a++; int_fast16_t f = 3; return a + sizeof(intptr_t) + sizeof(uint_least32_t) + (UINT64_MAX == -1ull) + (INT8_MIN == -128) + (UINT32_C(4) >> 1) + f; }'
t stdio.h 'int main(void) { char b[40]; snprintf(b, sizeof b, "%d %s %.2f", 12, "x", 1.5); puts(b); return fputs("end", stdout) == EOF; }'
t stdlib.h 'static int c(const void *a, const void *b) { return *(const int *)a - *(const int *)b; } int main(void) { int a[4] = { 4, 9, 1, 3 }; qsort(a, 4, sizeof *a, c); int *p = malloc(8); p[1] = atoi("20"); int r = a[0] * 100 + p[1] + div(17, 5).rem; free(p); return r + EXIT_FAILURE; }'
t stdnoreturn.h '#include <stdlib.h>
noreturn static void f(int x) { exit(x); } int main(void) { f(23); }'
t string.h 'int main(void) { char b[16]; strcpy(b, "abc"); strcat(b, "de"); return strlen(b) + (strchr(b, 99) - b) + !memcmp(b, "ab", 2) + (strcmp(b, "abd") < 0); }'
t time.h 'int main(void) { struct tm t = { 0 }; t.tm_year = 70; t.tm_mday = 2; char b[20]; strftime(b, 20, "%Y", &t); return b[0] + (time(0) > 1000) + (CLOCKS_PER_SEC == 1000000) + (difftime(5, 3) == 2.0); }'
t threads.h 'static mtx_t m; static int n; static int f(void *p) { mtx_lock(&m); n += *(int *)p; mtx_unlock(&m); return 4; } int main(void) { thrd_t t; int a = 9, r; mtx_init(&m, mtx_plain); thrd_create(&t, f, &a); thrd_join(t, &r); return n + r; }'
t uchar.h 'int main(void) { char16_t a = 65535; char32_t b = 7; a++; char32_t w; mbstate_t s = { 0 }; return a + b + sizeof a + sizeof b + (int)mbrtoc32(&w, "x", 1, &s) + w; }'
t wchar.h 'int main(void) { wchar_t b[8]; wcscpy(b, L"abc"); return wcslen(b) + b[1] + (wcscmp(b, L"abc") == 0); }'
t wctype.h 'int main(void) { return towupper(98) + !!iswdigit(55); }'
x complex.h 'int main(void) { double complex z = 1.0 + 2.0 * I; return (int)creal(z) + (int)cimag(z); }'
t stdatomic.h 'int main(void) { atomic_int a = 3; atomic_fetch_add(&a, 4); return atomic_load(&a); }'
x tgmath.h 'int main(void) { float f = 2.25f; double d = 6.25; return (int)(sqrt(f) * 10) + (int)(sqrt(d) * 10) + sizeof(sqrt(f)) + sizeof(sqrt(d)); }'
exit $bad
