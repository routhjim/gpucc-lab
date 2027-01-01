struct pt { int a; int v[2]; const char *name; };
extern __thread int shared_tls; int bump(void); int twice(int); long lib_sum(void); int *get_shared(void);
