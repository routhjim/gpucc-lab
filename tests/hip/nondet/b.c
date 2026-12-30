typedef struct _IO_FILE FILE; extern FILE *stderr; extern int fprintf(FILE*, const char*, ...); extern void* polybench_alloc_data(unsigned long long, int); extern void free(void*); extern double sqrt(double);
static
void print_array(int n,
   double A[ 120 + 0][120 + 0])
{
  int i, j;
  fprintf(stderr, "==BEGIN DUMP_ARRAYS==\n");
  fprintf(stderr, "begin dump: %s", "A");
  for (i = 0; i < n; i++)
    for (j = 0; j < n; j++) {
      if ((i * n + j) % 20 == 0) fprintf (stderr, "\n");
      fprintf (stderr, "%0.2lf ", A[i][j]);
    }
  fprintf(stderr, "\nend   dump: %s\n", "A");
  fprintf(stderr, "==END   DUMP_ARRAYS==\n");
}
static
void kernel_lu(int n,
        double A[ 120 + 0][120 + 0])
{
  int i, j, k;
#pragma scop
  for (i = 0; i < n; i++) {
    for (j = 0; j <i; j++) {
       for (k = 0; k < j; k++) {
          A[i][j] -= A[i][k] * A[k][j];
       }
        A[i][j] /= A[j][j];
    }
   for (j = i; j < n; j++) {
       for (k = 0; k < i; k++) {
          A[i][j] -= A[i][k] * A[k][j];
       }
    }
  }
#pragma endscop
}
int main(int argc, char** argv)
{
  int n = 120;
  double (*A)[120 + 0][120 + 0]; A = (double(*)[120 + 0][120 + 0])polybench_alloc_data ((120 + 0) * (120 + 0), sizeof(double));;
  ;
  ;
  kernel_lu (n, *A);
  ;
  ;
  print_array(n, *A);
  free((void*)A);;
  return 0;
}
