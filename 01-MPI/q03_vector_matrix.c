#include <mpi.h>
#include <stdint.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int rank, workers;

static int begin(int n, int r) { return (long long)n*r/workers; }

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

static int a(int i, int j) { return 1 + (i+j)%11; }

static int v(int i) { return 1+i%7; }

static double vecmat(int rows, int cols, const char *task)
{
    double *out = alloc(cols, sizeof(double)), *result = alloc(cols, sizeof(double));
    int lo_r = 0, hi_r = rows, lo_c = 0, hi_c = cols;
    if (!strcmp(task, "vecmat-row")) {
        lo_r = begin(rows, rank); hi_r = begin(rows, rank+1);
    } else if (!strcmp(task, "vecmat-col")) {
        lo_c = begin(cols, rank); hi_c = begin(cols, rank+1);
    } else {
        int dims[2] = {0, 0};
        MPI_Dims_create(workers, 2, dims);
        int rr = rank/dims[1], cc = rank%dims[1];
        lo_r = (long long)rows*rr/dims[0]; hi_r = (long long)rows*(rr+1)/dims[0];
        lo_c = (long long)cols*cc/dims[1]; hi_c = (long long)cols*(cc+1)/dims[1];
    }
    for (int i = lo_r; i < hi_r; ++i)
        for (int j = lo_c; j < hi_c; ++j) out[j] += v(i)*a(i,j);
    MPI_Reduce(out, result, cols, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    double sum = 0;
    if (rank == 0) for (int j = 0; j < cols; ++j) sum += result[j];
    free(out); free(result);
    return sum;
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
    if ((!strcmp(task, "vecmat-row") || !strcmp(task, "vecmat-col") || !strcmp(task, "vecmat-block")) && argc <= 4 && n <= 10000) {
        value = vecmat(n, argc == 4 ? number(argv[3], 1, 10000) : n, task);
    } else {
        fail("Invalid arguments. See README.md.");
    }
    double elapsed = MPI_Wtime()-start, seconds = 0;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) printf("%s,%d,%d,%.9f,%.17g\n", task, n, workers, seconds, value);
    MPI_Finalize();
    return 0;
}
