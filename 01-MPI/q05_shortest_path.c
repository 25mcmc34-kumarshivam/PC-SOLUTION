#include <mpi.h>
#include <stdint.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int rank, workers;

static int begin(int n, int r) { return (long long)n*r/workers; }

static int own(int n, int r) { return begin(n, r+1)-begin(n, r); }

static void fail(const char *message)
{
    if (rank == 0) fprintf(stderr, "%s\n", message);
    MPI_Abort(MPI_COMM_WORLD, 2);
    exit(2);
}

static void *alloc(size_t n, size_t width)
{
    void *p = calloc(n ? n : 1, width);
    if (!p) fail("Allocation failed.");
    return p;
}

static double floyd(int n)
{
    int m = own(n, rank), lo = begin(n, rank);
    int *dist = alloc((size_t)m*n, sizeof(int)), *pivot = alloc(n, sizeof(int));
    for (int i = 0; i < m; ++i) for (int j = 0; j < n; ++j) {
        int vertex = lo+i;
        dist[(size_t)i*n+j] = vertex == j ? 0 : 1 + ((long long)vertex*j+vertex+j)%97;
    }
    for (int k = 0, owner = 0; k < n; ++k) {
        while (begin(n, owner+1) <= k) ++owner;
        if (rank == owner) memcpy(pivot, dist+(size_t)(k-lo)*n, (size_t)n*sizeof(int));
        MPI_Bcast(pivot, n, MPI_INT, owner, MPI_COMM_WORLD);
        for (int i = 0; i < m; ++i) {
            int *row = dist+(size_t)i*n, via = row[k];
            for (int j = 0; j < n; ++j) if (via+pivot[j] < row[j]) row[j] = via+pivot[j];
        }
    }
    double local = 0, total = 0;
    for (size_t i = 0; i < (size_t)m*n; ++i) local += dist[i];
    MPI_Reduce(&local, &total, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    free(dist); free(pivot);
    return total;
}

static int number(const char *s, int low, int high)
{
    char *end;
    long value = strtol(s, &end, 10);
    if (s == end || *end || value < low || value > high) fail("Invalid integer argument.");
    return (int)value;
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &workers);
    if (argc < 3) fail("Usage: ./solution TASK [task arguments]. See README.md.");
    const char *task = argv[1];
    int n = number(argv[2], 1, 100000000);
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime(), value = 0;
    if (!strcmp(task, "floyd") && argc == 3 && n <= 3000) {
        value = floyd(n);
    } else {
        fail("Invalid arguments. See README.md.");
    }
    double elapsed = MPI_Wtime()-start, seconds = 0;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) printf("%s,%d,%d,%.9f,%.17g\n", task, n, workers, seconds, value);
    MPI_Finalize();
    return 0;
}
