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

static double prefix(int n)
{
    long long *out = allocate(n, sizeof(*out));
    long long *totals = allocate(omp_get_max_threads(), sizeof(*totals));
    #pragma omp parallel
    {
        int id = omp_get_thread_num(), nt = omp_get_num_threads();
        int lo = (long long)n*id/nt, hi = (long long)n*(id+1)/nt;
        long long subtotal = 0;
        for (int i = lo; i < hi; ++i) out[i] = (subtotal += 1 + i % 9);
        totals[id] = subtotal;
        #pragma omp barrier
        long long offset = 0;
        for (int t = 0; t < id; ++t) offset += totals[t];
        for (int i = lo; i < hi; ++i) out[i] += offset;
    }
    double sum = 0;
    for (int i = 0; i < n; ++i) sum += out[i];
    free(totals); free(out);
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
    if (!strcmp(task, "prefix")) result = prefix(n);
    else { fprintf(stderr, "Unknown task: %s\n", task); return 2; }
    printf("%s,%ld,%ld,%.9f,%.17g\n", task, n, threads, omp_get_wtime()-start, result);
    return 0;
}
