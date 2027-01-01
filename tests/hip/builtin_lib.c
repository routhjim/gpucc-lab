/* Library functions called by their __builtin_ names only: their declarations in the headers are used nowhere else */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static int calls; static int mine(const char *s) { return (int)__builtin_strlen(s) + ++calls; }
static void late(int c) { if (c) __builtin_abort(); }
int main(void) {
    char b[64]; long l = -7; FILE *f[] = {stdout, 0}, **p = f; int i = 0;
    __builtin_fputs("one\n", *p); __builtin_fputc('2', *p); __builtin_fwrite("\nthree\n", 1, 7, *p); __builtin_puts("four"); __builtin_putchar('5'); __builtin_printf(" %d %s %g\n", 6, "seven", 8.5);
    __builtin_sprintf(b, "%s-%d", "ab", 9); __builtin_printf("%s %d\n", b, __builtin_strcmp(b, "ab-9")); __builtin_snprintf(b, 4, "%d", 123456); __builtin_printf("%s %ld %d\n", b, __builtin_labs(l), __builtin_abs(-3));
    char *m = __builtin_malloc(8), *c = __builtin_calloc(4, 2); __builtin_strcpy(m, "xyz"); m = __builtin_realloc(m, 16); __builtin_strcat(m, "!"); __builtin_printf("%s %d %s %s\n", m, c[7], (char *)__builtin_strchr(m, 'y'), (char *)__builtin_strstr(m, "z"));
    __builtin_fputs(i++ ? "f" : "x", *p++); __builtin_fprintf(*--p, "%d %d\n", i, mine("four") + mine("")); __builtin_printf("%zu %zu %d\n", __builtin_strspn("aab", "a"), __builtin_strcspn("aab", "b"), __builtin_memcmp("a", "b", 1) < 0);
    __builtin_free(m); __builtin_free(c); late(i != 1); __builtin_exit(0); }
