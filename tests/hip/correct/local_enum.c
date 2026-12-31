// Enumerators declared inside a function were entered in the file's symbol table: every function saw
// them, and the last definition of a name won. They are locals of their block now.
#include <stdio.h>
enum { A = 1, Z = 100 };
static int f(void) { enum { A = 5, B }; return A + B; }
static int g(void) { enum { B = 20 }; { enum { B = 30 }; if (B != 30) return -1; } return A + B; }
static inline int helper(int x) { enum { K = 7, A = 2 }; return x * K + A; }
static int h(int n) {
    enum state { IDLE, RUN = IDLE + 4, STOP = RUN * 2, LAST = STOP + (int)sizeof(int) } s = RUN;
    enum { N = 3, M = N + Z };
    int arr[N + 1] = { IDLE, RUN, STOP, LAST };
    static const int tab[] = { N, M, LAST, A };
    int sum = 0;
    for (int i = 0; i <= N; i++) sum += arr[i];
    switch (n) {
    case IDLE: return sum;
    case RUN:  return tab[0] + tab[1] * 10 + tab[2] * 1000 + tab[3] * 100000;
    case N:    { enum { N = 50 }; sum = N; } return sum + N;
    default:   return (int)s + helper(n) + (int)sizeof(arr);
    }
}
static int k(int B) { return B + A; }   /* B is a parameter here, A the file's */
int main(void) {
    int K = 9;                          /* helper's K must not be visible */
    printf("%d %d %d\n", f(), g(), k(2));
    printf("%d %d %d %d %d\n", h(0), h(4), h(3), h(9), K + helper(1));
    return 0;
}
