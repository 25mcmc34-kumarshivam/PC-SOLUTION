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

static double dijkstra(int n)
{
    int *distance = allocate(n, sizeof(*distance));
    unsigned char *done = allocate(n, 1);
    const int infinity = 1000000000;
    for (int i = 1; i < n; ++i) distance[i] = infinity;
    int vertex = 0, best = infinity;
    #pragma omp parallel
    {
        for (int step = 0; step < n; ++step) {
            int local_best = infinity, local_vertex = n;
            #pragma omp for nowait
            for (int i = 0; i < n; ++i) {
                if (!done[i] && distance[i] < local_best) {
                    local_best = distance[i];
                    local_vertex = i;
                }
            }
            #pragma omp critical
            {
                if (local_best < best || (local_best == best && local_vertex < vertex)) {
                    best = local_best;
                    vertex = local_vertex;
                }
            }
            #pragma omp barrier
            #pragma omp single
            done[vertex] = 1;
            #pragma omp for
            for (int i = 0; i < n; ++i) {
                /* Complete undirected graph with deterministic positive weights. */
                int candidate = best + 1 + ((long long)vertex*i + vertex + i) % 97;
                if (!done[i] && candidate < distance[i]) distance[i] = candidate;
            }
            #pragma omp single
            { best = infinity; vertex = n; }
        }
    }
    double sum = 0;
    for (int i = 0; i < n; ++i) sum += distance[i];
    free(done); free(distance);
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
    if (!strcmp(task, "dijkstra")) result = dijkstra(n);
    else { fprintf(stderr, "Unknown task: %s\n", task); return 2; }
    printf("%s,%ld,%ld,%.9f,%.17g\n", task, n, threads, omp_get_wtime()-start, result);
    return 0;
}
