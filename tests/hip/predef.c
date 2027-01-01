// Predefined macros of gcc that programs use, without any header.
int printf(const char *, ...);
double d = __FLT_MIN__ / 2.0, e[] = { __DBL_MIN__, __DBL_MAX__ / 4, __DBL_EPSILON__, __DBL_DENORM_MIN__, __FLT_DENORM_MIN__ };
int main(void) {
    printf("%g %g %g %g %g %g\n", d, e[0], e[1], e[2], e[3], e[4]);
    printf("%d %d %d %d %d %d %d %d\n", __DBL_MANT_DIG__, __DBL_DIG__, __DBL_MAX_EXP__, __DBL_MIN_10_EXP__, __FLT_MANT_DIG__, __FLT_MIN_EXP__, __FLT_RADIX__, __DBL_DECIMAL_DIG__);
    printf("%.9g %.9g %.9g %.17g\n", __FLT_MAX__, __FLT_MIN__, __FLT_EPSILON__, __DBL_MAX__);
    printf("%d %d %d %ld %lu %d\n", (int)sizeof(__INT64_C(1)), (int)sizeof(__UINT32_C(1)), __INT8_C(3), __INT64_C(5), __UINT64_C(7), __BIGGEST_ALIGNMENT__);
    printf("%d %d %d %d %d\n", __LONG_WIDTH__, __SHRT_WIDTH__, __SCHAR_WIDTH__, __SIZEOF_WINT_T__, __FLT_EVAL_METHOD__);
    return 0;
}
