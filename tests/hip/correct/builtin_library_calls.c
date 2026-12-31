// __builtin_<library function> without special code in gpucc (abort, exit, printf, str*, mem*, malloc, ...)
// was refused as an unknown builtin (263 of the GCC torture tests, most through __builtin_abort); it is a
// call of the library function now.
/* no headers on purpose: the builtins must work without declarations */
struct S { char name[16]; int n; };
static int cmp(const char *a, const char *b) { return __builtin_strcmp(a, b); }
int main(void) {
    struct S a, b;
    char *p = __builtin_malloc(32);
    if (!p) __builtin_abort();
    __builtin_memset(&a, 0, sizeof a);
    __builtin_strcpy(a.name, "builtin");
    a.n = (int)__builtin_strlen(a.name);
    __builtin_memcpy(&b, &a, sizeof a);
    if (__builtin_memcmp(&a, &b, sizeof a) != 0) __builtin_abort();
    __builtin_sprintf(p, "%s %d %d", b.name, b.n, cmp("a", "b") < 0);
    __builtin_printf("%s %d\n", p, __builtin_abs(-5));
    __builtin_puts(__builtin_strchr(p, 'l'));
    __builtin_free(p);
    if (b.n != 7) __builtin_abort();
    __builtin_exit(b.n == 7 ? 3 : 4);
}
