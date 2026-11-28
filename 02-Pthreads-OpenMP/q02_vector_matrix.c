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

static double vector_matrix(int n, int sections)
{
    double *matrix = allocate((size_t)n * n, sizeof(double));
    double *vector = allocate(n, sizeof(double));
    double *out = allocate(n, sizeof(double));
    for (int i = 0; i < n; ++i) {
        vector[i] = 1 + i % 7;
        for (int j = 0; j < n; ++j) matrix[(size_t)i*n+j] = 1 + (i+j) % 11;
    }
    if (sections) {
        #pragma omp parallel sections
        {
            #pragma omp section
            for (int j = 0; j < n/2; ++j)
                for (int i = 0; i < n; ++i) out[j] += vector[i]*matrix[(size_t)i*n+j];
            #pragma omp section
            for (int j = n/2; j < n; ++j)
                for (int i = 0; i < n; ++i) out[j] += vector[i]*matrix[(size_t)i*n+j];
        }
    } else {
        #pragma omp parallel for
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) out[j] += vector[i]*matrix[(size_t)i*n+j];
    }
    double checksum = 0;
    for (int j = 0; j < n; ++j) checksum += out[j];
    free(matrix); free(vector); free(out);
    return checksum;
}

int main(int argc, char **argv)
{
    if (argc < 4 || argc > 4) {
        fprintf(stderr, "Usage: ./solution TASK SIZE THREADS\n");
        return 2;
    }
    char *end;
    long n = strtol(argv[2], &end, 10);
    if (!*argv[2] || *end || n < 1 || n > 8000) return 2;
    long threads = strtol(argv[3], &end, 10);
    if (!*argv[3] || *end || threads < 1 || threads > 256) return 2;
    const char *task = argv[1];
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
    double start = omp_get_wtime(), result;
    if (!strcmp(task, "vecmat-for")) result = vector_matrix(n, 0);
    else if (!strcmp(task, "vecmat-sections")) result = vector_matrix(n, 1);
    else { fprintf(stderr, "Unknown task: %s\n", task); return 2; }
    printf("%s,%ld,%ld,%.9f,%.17g\n", task, n, threads, omp_get_wtime()-start, result);
    return 0;
}
