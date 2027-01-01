// One small computation of every kind, as the function of one item; the same text runs on both processors (kinds.sh).
// K(name, items, rounds on the same data, body): i is the item; A, B, S are double arrays, I an int array of N; R is the result of an item.
#define KINDS \
 K(map_light,      N, 1,  R = 2.5 * A[i] + B[i];) \
 K(map_heavy,      N, 1,  double x = A[i]; for (int k = 0; k < 50; k++) x = x * 0.999 + B[i]; R = x;) \
 K(stencil_1_round, N - 2048, 1,  const long j = i + 1024; R = 0.2 * (A[j] + A[j - 1] + A[j + 1] + A[j - 1024] + A[j + 1024]);) \
 K(stencil_rounds, N - 2048, 100, const long j = i + 1024; R = 0.2 * (A[j] + A[j - 1] + A[j + 1] + A[j - 1024] + A[j + 1024]);) \
 K(rows_times_vector, N / 1024, 1, double s = 0; for (int k = 0; k < 1024; k++) s += A[i * 1024 + k] * B[k]; R = s;) \
 K(all_pairs,      16384, 1, double s = 0; for (int k = 0; k < 16384; k++) { const double d = A[i] - B[k]; s += d / (d * d + 0.01); } R = s;) \
 K(gather,         N, 1,  R = A[I[i]];) \
 K(gather_rounds,  N, 50, R = A[I[i]] + B[i];) \
 K(sparse_rows,    N / 16, 100, double s = 0; for (int k = 0; k < 16; k++) s += A[i * 16 + k] * B[I[i * 16 + k]]; R = s;) \
 K(table_search,   N, 1,  const double x = B[i]; long lo = 0, hi = N; while (hi - lo > 1) { const long m = (lo + hi) / 2; if (S[m] <= x) lo = m; else hi = m; } R = (double)lo;) \
 K(trials,         N, 1,  unsigned s = (unsigned)i * 2654435761u + 1; int in = 0; for (int k = 0; k < 200; k++) { s = s * 1103515245u + 12345u; const double x = (s >> 8) * 0x1p-24; s = s * 1103515245u + 12345u; const double y = (s >> 8) * 0x1p-24; if (x * x + y * y < 1) in++; } R = in;) \
 K(escape_time,    N, 1,  const double cx = A[i] * 3 - 2, cy = B[i] * 2 - 1; double x = 0, y = 0; int k = 0; while (k < 1000 && x * x + y * y < 4) { const double t = x * x - y * y + cx; y = 2 * x * y + cy; x = t; k++; } R = k;) \
 K(wavefront_rounds, 2048, 4096, const long j = i * 1023 + 4096; R = (A[j] + A[j - 1] + A[j - 1024]) * 0.3;) \
 K(one_long_chain, 1, 1, double s = 0; for (long k = 0; k < N / 16; k++) s += A[k]; R = s;)
