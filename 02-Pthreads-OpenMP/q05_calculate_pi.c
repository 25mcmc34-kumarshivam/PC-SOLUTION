#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double calculate_pi(int n)
{
    double sum = 0;
    #pragma omp parallel for reduction(+:sum)
    for (int i = 0; i < n; ++i) {
        double x = (i+0.5)/n;
        sum += 4/(1+x*x);
    }
    return sum/n;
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
    if (!strcmp(task, "pi")) result = calculate_pi(n);
    else { fprintf(stderr, "Unknown task: %s\n", task); return 2; }
    printf("%s,%ld,%ld,%.9f,%.17g\n", task, n, threads, omp_get_wtime()-start, result);
    return 0;
}
