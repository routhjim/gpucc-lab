/* A floating-point value computed twice in a row is computed once (src/gpu_ir_fpagain.cuh) - and where something in between can change it, twice */
#include <math.h>
#include <stdio.h>
#include <string.h>
#define NI __attribute__((noinline))
NI float sq(const float *a, const float *b, int n) { float s = 0; for (int i = 0; i < n; i++) s += (a[i] - b[i]) * (a[i] - b[i]); return s; }
NI double sqd(const double *a, const double *b, int n) { double s = 0; for (int i = 0; i < n; i++) s += (a[i] - b[i]) * (a[i] - b[i]); return s; }
NI double all(const double *a, const double *b, int n) { double s = 0; for (int i = 0; i < n; i++) s += (a[i] + b[i]) * (a[i] + b[i]) - (a[i] * b[i]) / (a[i] * b[i] + 1) + (a[i] / b[i]) * (a[i] / b[i]) * (a[i] / b[i]); return s; }
NI float order(const float *a, const float *b, int n) { float s = 0; for (int i = 0; i < n; i++) s += (a[i] - b[i]) * (b[i] - a[i]) + (a[i] - b[i + 1]) * (a[i] - b[i]); return s; }
NI float stored(float *a, float *b, float *c, int n) { float s = 0; for (int i = 0; i < n; i++) { float x = a[i] - b[i]; c[i] = x * 2; s += x * (a[i] - b[i]); } return s; }          /* c may be a or b */
NI float moved(const float *a, const float *b, int n) { float s = 0; while (n-- > 0) { float x = *a++ - *b; s += x * (*a - *b); b++; } return s; }
NI float changed(const float *a, const float *b, int n) { float s = 0; for (int i = 0; i < n; i++) { float x = a[i] - b[i]; x += 1; s += x * (a[i] - b[i]); } return s; }
NI float twice(volatile float *a, const float *b) { return (*a - *b) * (*a - *b); }
static volatile float tick; static int reads; NI float next(const float *b) { tick = (float)++reads; return tick; }
NI float called(const float *b) { return (next(b) - *b) * (next(b) - *b); }
NI float punned(float *a, const float *b) { float x = a[0] - b[0]; memset(a, 0, 4); return x * (a[0] - b[0]); }
NI float branchy(const float *a, const float *b, int n) { float s = 0; for (int i = 0; i < n; i++) { float x = a[i] - b[i]; if (x > 1) s += x; s += x * (a[i] - b[i]); } return s; }
NI double mixed(const float *a, const double *b, int n) { double s = 0; for (int i = 0; i < n; i++) s += (a[i] - b[i]) * (a[i] - b[i]) + (double)((a[i] - 1.5f) * (a[i] - 1.5f)); return s; }
struct v { float x, y, z; }; NI float dist(const struct v *p, const struct v *q) { return sqrtf((p->x - q->x) * (p->x - q->x) + (p->y - q->y) * (p->y - q->y) + (p->z - q->z) * (p->z - q->z)); }
NI float kept(const float *a, const float *b, float *o, int n) { float s = 0; for (int i = 0; i < n; i++) { float x = a[i] - b[i], y = a[i] - b[i]; s += x * y; o[0] = x; o[1] = y + s; } return s; }
int main(void) {
    float a[41], b[41], c[41]; double d[41], e[41]; for (int i = 0; i < 41; i++) { a[i] = i * 0.37f - 3; b[i] = (i * 7 % 11) * 0.61f + 0.5f; c[i] = 0; d[i] = a[i] * 1.1; e[i] = b[i] + 0.25; }
    printf("%a %a %a %a\n", sq(a, b, 40), sqd(d, e, 40), all(d, e, 40), order(a, b, 40)); printf("%a %a\n", moved(a, b, 40), changed(a, b, 40));
    printf("%a ", stored(a, b, c, 40)); printf("%a ", stored(a, b, a, 20)); printf("%a ", stored(a, b, b, 20)); printf("%a\n", stored(a, b, a + 1, 20));
    volatile float v = 2; printf("%a %a %a\n", twice(&v, b), called(b + 3), punned(a + 5, b + 5)); printf("%a %a\n", branchy(a, b, 40), mixed(a, d, 40));
    struct v p = {1, 2, 3}, q = {4, 6, 8.5f}; printf("%a ", dist(&p, &q)); printf("%a ", kept(a, b, c, 40)); printf("%a\n", c[1]);
    a[3] = NAN; b[4] = INFINITY; a[6] = INFINITY; b[6] = INFINITY; printf("%d %d %d\n", isnan(sq(a, b, 4)), isinf(sq(a + 4, b + 4, 1)), isnan(sq(a + 6, b + 6, 1))); return 0; }
