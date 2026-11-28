#include <mpi.h>
#include <stdint.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int rank, workers;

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

static double sat(int variables, const char *path)
{
    int clauses = 2*variables;
    int *literals = alloc(3*clauses, sizeof(int));
    if (rank == 0 && path) {
        FILE *input = fopen(path, "r");
        if (!input) fail("Cannot open clause file.");
        for (int i = 0; i < 3*clauses; ++i) {
            if (fscanf(input, "%d", &literals[i]) != 1 || !literals[i] ||
                literals[i] < -variables || literals[i] > variables)
                fail("Expected 2*variables triples of signed literals.");
        }
        fclose(input);
    } else if (rank == 0) {
        for (int i = 0; i < clauses; ++i) {
            int x = i%variables, y = (x+1)%variables, z = (x+2)%variables;
            literals[3*i] = x+1;
            literals[3*i+1] = -(y+1);
            literals[3*i+2] = (i < variables ? -1 : 1)*(z+1);
        }
    }
    MPI_Bcast(literals, 3*clauses, MPI_INT, 0, MPI_COMM_WORLD);
    long long count = 0, total = 0, limit = 1LL << variables;
    long long first = limit, witness = limit;
    for (long long assignment = rank; assignment < limit; assignment += workers) {
        int i = 0;
        for (; i < clauses; ++i) {
            int satisfied = 0;
            for (int j = 0; j < 3; ++j) {
                int literal = literals[3*i+j];
                int bit = (assignment >> (abs(literal)-1)) & 1;
                satisfied |= literal > 0 ? bit : !bit;
            }
            if (!satisfied) break;
        }
        if (i == clauses) {
            if (!count) first = assignment;
            ++count;
        }
    }
    MPI_Reduce(&count, &total, 1, MPI_LONG_LONG_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&first, &witness, 1, MPI_LONG_LONG_INT, MPI_MIN, 0, MPI_COMM_WORLD);
    if (rank == 0) fprintf(stderr, "witness bitmask=%lld\n", total ? witness : -1);
    free(literals);
    return (double)total;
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
    if (!strcmp(task, "sat") && argc <= 4 && n >= 3 && n <= 28) {
        value = sat(n, argc == 4 ? argv[3] : NULL);
    } else {
        fail("Invalid arguments. See README.md.");
    }
    double elapsed = MPI_Wtime()-start, seconds = 0;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) printf("%s,%d,%d,%.9f,%.17g\n", task, n, workers, seconds, value);
    MPI_Finalize();
    return 0;
}
