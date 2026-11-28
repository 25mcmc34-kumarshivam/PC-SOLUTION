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

static int prime(int x)
{
    if (x < 2) return 0;
    for (int d = 2; d <= x / d; ++d)
        if (x % d == 0) return 0;
    return 1;
}

static double primes(int n, int generate, const char *path)
{
    long long count = 0, sum = 0;
    if (generate) {
        unsigned char *flags = allocate((size_t)n+1, 1);
        #pragma omp parallel for schedule(dynamic, 256)
        for (int i = 1; i <= n; ++i) flags[i] = prime(i);
        FILE *out = path ? fopen(path, "w") : NULL;
        if (path && !out) { perror(path); exit(2); }
        for (int i = 1; i <= n; ++i) if (flags[i]) {
            sum += i;
            if (out && fprintf(out, "%d\n", i) < 0) { perror(path); exit(2); }
        }
        if (out && fclose(out)) { perror(path); exit(2); }
        free(flags);
        return (double)sum;
    }
    #pragma omp parallel for reduction(+:count) schedule(dynamic, 256)
    for (int i = 1; i <= n; ++i) count += prime(i);
    return (double)count;
}

int main(int argc, char **argv)
{
    if (argc < 4 || argc > 5) {
        fprintf(stderr, "Usage: ./solution TASK SIZE THREADS [primes.txt]\n");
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
    if (!strcmp(task, "generate-primes")) result = primes(n, 1, argc == 5 ? argv[4] : NULL);
    else { fprintf(stderr, "Unknown task: %s\n", task); return 2; }
    printf("%s,%ld,%ld,%.9f,%.17g\n", task, n, threads, omp_get_wtime()-start, result);
    return 0;
}
