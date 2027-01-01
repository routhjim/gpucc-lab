/* Every store of a nest has to come back from the GPU, whatever the condition it is under and however often the loops next to
   it run: a store before, after and between inner loops that run for some, for all or for no elements, in an else
   arm, to a second array. One array is read all over first, so that all of it is copied and no fallback hides a loss. */
#include <stdio.h>
#include <string.h>
#define N 300
static double A[N][N], B[N][N], X[N][N], Y[N][N]; static unsigned K[N][N];
static void reset(void) { for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) { A[i][j] = (i * 7 + j * 3) % 11 * 0.5; B[i][j] = (i + j) % 7 * 0.25; X[i][j] = -1 - j * 0.001; Y[i][j] = -2 - i * 0.001; K[i][j] = i * 5u ^ j; } }
static void show(const char* n) {
    unsigned long h = 0, w; for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) { memcpy(&w, &X[i][j], 8); h = h * 31 + w; memcpy(&w, &Y[i][j], 8); h = h * 31 + w; h = h * 31 + K[i][j]; }
    printf("%s %016lx %g %g %g\n", n, h, X[0][1], X[200][1], Y[N - 1][1]); reset();
}
/* the store in front of the loop; the loop is empty next to the diagonal and below it */
static void s_before(int n) { for (int i = 0; i < n; i++) for (int j = 1; j < n; j++) { if (A[i][j] + X[i][j] > 1.0) X[i][j] = 7.0 + i; for (int k = i + 1; k < j; k++) X[i][j] = X[i][j] + A[i][k] * B[k][j]; } }
/* behind it */
static void s_after(int n) { for (int i = 0; i < n; i++) for (int j = 1; j < n; j++) { for (int k = i + 1; k < j; k++) X[i][j] = X[i][j] + A[i][k] * B[k][j]; if (A[i][j] + X[i][j] > 1.0) X[i][j] = 7.0 + i; } }
/* in an else arm, and both */
static void s_else(int n) { for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) { double s = X[i][j]; for (int k = i + 2; k < j; k++) X[i][j] = X[i][j] + A[i][k] * B[k][j]; if (A[i][j] < 2.0) s = s + 1.0; else X[i][j] = s * 0.5; } }
/* to a second array, which the loop stores to as well */
static void s_second(int n) { for (int i = 0; i < n; i++) for (int j = 1; j < n; j++) { const double v = X[i][j] + Y[i][j]; if (v < -3.1) Y[i][j] = v; for (int k = i + 1; k < j; k++) { X[i][j] = X[i][j] + A[i][k]; Y[i][j] = Y[i][j] - B[k][j]; } if (A[i][j] > 4.0) X[i][j] = 3.0; } }
/* to a second array that only the conditional store knows */
static void s_only(int n) { for (int i = 0; i < n; i++) for (int j = 1; j < n; j++) { double s = Y[i][j]; for (int k = i + 1; k < j; k++) X[i][j] = X[i][j] + A[i][k] * B[k][j]; if (A[i][j] + X[i][j] > 1.0) Y[i][j] = s + X[i][j]; } }
/* the same loop for no element, for all, for one corner: m decides */
static void s_count(int n, int m) { for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) { const unsigned o = K[i][j]; for (int k = j; k < m; k++) K[i][j] = K[i][j] * 3 + k; if (o > 700) K[i][j] = i * 3 + j; } }
/* between two loops of which one is empty where the other is not */
static void s_between(int n) { for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) { const unsigned o = K[i][j]; for (int k = 0; k < i - j; k++) K[i][j] = K[i][j] * 5 + k; if (o & 1) K[i][j] = o + 1; for (int k = i + 1; k < j; k++) K[i][j] = K[i][j] ^ k; } }
/* and with a time loop around it, the bounds following the step */
static void s_steps(int n, int s) { for (int t = 0; t < s; t++) for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) { const double o = X[i][j]; for (int k = t + j; k < 20; k++) X[i][j] = X[i][j] * 0.5 + A[i][k]; if (o < A[i][j]) X[i][j] = o + 0.75; } }
int main(int argc, char** argv) {
    const int n = N - (argc > 5); reset();
    s_before(n); show("s_before"); s_after(n); show("s_after"); s_else(n); show("s_else"); s_second(n); show("s_second"); s_only(n); show("s_only");
    s_count(n, 0); show("s_count none"); s_count(n, 1); show("s_count one column"); s_count(n, n / 2); show("s_count half"); s_count(n, 2 * n); show("s_count all");
    s_between(n); show("s_between"); s_steps(n, 30); show("s_steps");
    return 0;
}
