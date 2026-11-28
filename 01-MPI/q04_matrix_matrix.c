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

static int a(int i, int j) { return 1 + (i+j)%11; }

static int b(int i, int j) { return 1+(3*i+j)%7; }

static double matmul(int rows, int inner, int cols)
{
    int m = own(rows, rank), lo = begin(rows, rank);
    float *right = alloc((size_t)inner*cols, sizeof(float));
    float *out = alloc((size_t)m*cols, sizeof(float));
    if (rank == 0) for (int k = 0; k < inner; ++k)
        for (int j = 0; j < cols; ++j) right[(size_t)k*cols+j] = b(k,j);
    MPI_Bcast(right, inner*cols, MPI_FLOAT, 0, MPI_COMM_WORLD);
    for (int i = 0; i < m; ++i)
        for (int k = 0; k < inner; ++k) {
            float x = a(lo+i,k);
            for (int j = 0; j < cols; ++j) out[(size_t)i*cols+j] += x*right[(size_t)k*cols+j];
        }
    double local = 0, total = 0;
    for (int i = 0; i < m; ++i) for (int j = 0; j < cols; ++j)
        local += out[(size_t)i*cols+j];
    MPI_Reduce(&local, &total, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    free(right); free(out);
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
    if (!strcmp(task, "matmul") && argc == 5 && n <= 6000) {
        value = matmul(n, number(argv[3], 1, 6000), number(argv[4], 1, 6000));
    } else {
        fail("Invalid arguments. See README.md.");
    }
    double elapsed = MPI_Wtime()-start, seconds = 0;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) printf("%s,%d,%d,%.9f,%.17g\n", task, n, workers, seconds, value);
    MPI_Finalize();
    return 0;
}
