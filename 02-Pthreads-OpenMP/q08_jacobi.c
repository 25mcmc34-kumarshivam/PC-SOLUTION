#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void *allocate(size_t count, size_t width)
{
    void *p = calloc(count, width);
    if (!p) { perror("calloc"); exit(2); }
    return p;
}

static double jacobi(int n)
{
    double *x = allocate(n, sizeof(*x)), *next = allocate(n, sizeof(*next));
    /* Tridiagonal A has diagonal 4, adjacent diagonals -1, and A*1 = b. */
    for (int step = 0; step < 40; ++step) {
        #pragma omp parallel for
        for (int i = 0; i < n; ++i) {
            double left = i ? x[i-1] : 0, right = i+1 < n ? x[i+1] : 0;
            next[i] = (4-(i>0)-(i+1<n)+left+right)/4;
        }
        double *temp = x; x = next; next = temp;
    }
    double sum = 0;
    for (int i = 0; i < n; ++i) sum += x[i];
    free(x); free(next);
    return sum;
}

int main(int argc, char **argv)
{
    if (argc < 4 || argc > 4) {
        fprintf(stderr, "Usage: ./solution TASK SIZE THREADS\n");
        return 2;
    }
    char *end;
    long n = strtol(argv[2], &end, 10);
    if (!*argv[2] || *end || n < 1 || n > 100000000) return 2;
    long threads = strtol(argv[3], &end, 10);
    if (!*argv[3] || *end || threads < 1 || threads > 256) return 2;
    const char *task = argv[1];
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
    double start = omp_get_wtime(), result;
    if (!strcmp(task, "jacobi")) result = jacobi(n);
    else { fprintf(stderr, "Unknown task: %s\n", task); return 2; }
    printf("%s,%ld,%ld,%.9f,%.17g\n", task, n, threads, omp_get_wtime()-start, result);
    return 0;
}
