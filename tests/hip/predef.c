// The macros that gcc predefines for the integer types: size, sign and limits
#include <stdio.h>
#define T(n) printf(#n " %d %d\n", (int)sizeof(__##n##_TYPE__), (__##n##_TYPE__)-1 < 0);
#define M(n) printf(#n " %d %llx\n", (int)sizeof(__##n##_MAX__), (unsigned long long)__##n##_MAX__);
#define ALL(X) X(INT_LEAST8) X(INT_LEAST16) X(INT_LEAST32) X(INT_LEAST64) X(UINT_LEAST8) X(UINT_LEAST16) X(UINT_LEAST32) X(UINT_LEAST64) \
    X(INT_FAST8) X(INT_FAST16) X(INT_FAST32) X(INT_FAST64) X(UINT_FAST8) X(UINT_FAST16) X(UINT_FAST32) X(UINT_FAST64) X(SIG_ATOMIC)
#define MORE(X) X(INT8) X(INT16) X(INT32) X(INT64) X(UINT8) X(UINT16) X(UINT32) X(UINT64) X(INTMAX) X(INTPTR) X(PTRDIFF) X(UINTMAX) X(UINTPTR) X(SIZE) X(WCHAR) X(WINT)
int main(void)
{
    ALL(T) MORE(T) ALL(M) MORE(M)
    printf("%d %d %d\n", 0, (int)sizeof(__CHAR16_TYPE__), (int)sizeof(__CHAR32_TYPE__));
    printf("%d %d %d %d %d\n", __INT_FAST16_WIDTH__, __SIZE_WIDTH__, __INT_WIDTH__, __WCHAR_MIN__, __SIG_ATOMIC_MIN__);
    printf("%a %a %a %a %d %d %d %d %d %d\n", __FLT_MAX__, __FLT_MIN__, __FLT_EPSILON__, __FLT_DENORM_MIN__, __FLT_MANT_DIG__, __FLT_DIG__, __FLT_MIN_EXP__, __FLT_MAX_EXP__, __FLT_MIN_10_EXP__, __FLT_MAX_10_EXP__);
    printf("%a %a %a %a %d %d %d %d %d %d\n", __DBL_MAX__, __DBL_MIN__, __DBL_EPSILON__, __DBL_DENORM_MIN__, __DBL_MANT_DIG__, __DBL_DIG__, __DBL_MIN_EXP__, __DBL_MAX_EXP__, __DBL_MIN_10_EXP__, __DBL_MAX_10_EXP__);
    printf("%d %d %d %d | %d %d %d | %d %d\n", __LDBL_MANT_DIG__, __LDBL_DIG__, __LDBL_MIN_EXP__, __LDBL_MAX_EXP__, __FLT_RADIX__, __FLT_EVAL_METHOD__, __DECIMAL_DIG__, __ATOMIC_RELAXED, __ATOMIC_SEQ_CST);
    static double big = __DBL_MAX__, small = -__DBL_MAX__; static float f = __FLT_MIN__; printf("%a %a %a\n", big, small, f);
    return 0;
}
