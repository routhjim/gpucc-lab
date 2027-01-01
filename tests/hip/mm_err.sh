#!/bin/sh
# What is refused must be refused, with an error. mm_err.sh <gpucc> <work directory>
cc=$1; w=$2; mkdir -p "$w"; r=0; n=0
no() { n=$((n + 1)); printf '#include <smmintrin.h>\n#include <stdarg.h>\n%s\n' "$1" > "$w/e.c"; if "$cc" -O2 $2 -c "$w/e.c" -o "$w/e.o" > "$w/e.txt" 2>&1; then echo "accepted: $1"; r=1; fi; }
no 'int f(int n, ...) { va_list a; va_start(a, n); return _mm_cvtsi128_si32(va_arg(a, __m128i)); }'
no '__m128i f(__m128i a, int n) { return _mm_shuffle_epi32(a, n); }'
no '__m128i f(__m128i a) { return -a; }'
no 'int f(__m128i a) { return (int)a; }'
no '__m128i f(int a) { return _mm_add_epi32(a, a); }'
no '__m128i f(__m128i a, __m128i b) { return a / b; }'
no '__m128i f(__m128i a) { return _mm_nosuch_epi32(a); }'
no 'int f(__m128i a) { if (a) return 1; return 2; }'
no 'int f(__m128i a) { return !a; }'
no '__m128i f(__m128i a) { return ~a; }'
no '__m128i f(__m128i a) { a++; return a; }'
no 'int f(__m128i a) { return a && 1; }'
no '__m128i f(__m128i a) { return a * 2; }'
no '__m128i f(__m128i a) { return a; }  long g(void) { __m128i x = 5; return 0; }'
echo "mm_err: $n cases, $([ $r = 0 ] && echo all refused || echo FAILED)"; exit $r
