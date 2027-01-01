#define HID __attribute__((visibility("hidden")))
struct pair { int n; const char *s; };
extern int shared, table[4]; extern const int answer; extern struct pair pr; extern const char *const names[]; extern int *const where; extern int (*handler)(int);
int twice(int); HID int hidden_add(int); int uses(int); int count(void); int *addr_shared(void); int (*addr_twice(void))(int); int call_back(int (*)(int), int); const char *name(int); int sw(int); double half(double); void say(const char *); long sum(int);
