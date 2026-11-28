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

static void layout(int n, int scale, int *counts, int *offsets)
{
    for (int r = 0; r < workers; ++r) {
        counts[r] = scale*own(n, r);
        offsets[r] = scale*begin(n, r);
    }
}

static int number(const char *s, int low, int high)
{
    char *end;
    long value = strtol(s, &end, 10);
    if (s == end || *end || value < low || value > high) fail("Invalid integer argument.");
    return (int)value;
}

static double shift(const char *source, const char *destination, int amount)
{
    int dimensions[2] = {0, 0};
    unsigned char *image = NULL;
    if (rank == 0) {
        FILE *in = fopen(source, "rb");
        int maxval, separator;
        char magic[3];
        if (!in || fscanf(in, "%2s%d%d%d", magic, dimensions, dimensions+1, &maxval) != 4 ||
            strcmp(magic, "P5") || maxval != 255 ||
            dimensions[0] < 1 || dimensions[0] > 10000 ||
            dimensions[1] < 1 || dimensions[1] > 10000)
            fail("Expected a P5 PGM image with a plain header and maxval 255.");
        separator = fgetc(in);
        if (separator == '\r') separator = fgetc(in);
        if (separator != '\n' && separator != ' ' && separator != '\t') fail("Invalid PGM header.");
        size_t size = (size_t)dimensions[0]*dimensions[1];
        image = alloc(size, 1);
        if (fread(image, 1, size, in) != size) fail("Truncated PGM.");
        fclose(in);
    }
    MPI_Bcast(dimensions, 2, MPI_INT, 0, MPI_COMM_WORLD);
    int width = dimensions[0], height = dimensions[1];
    int *cnt = alloc(workers, sizeof(int)), *off = alloc(workers, sizeof(int));
    layout(height, width, cnt, off);
    unsigned char *local = alloc(cnt[rank], 1);
    MPI_Scatterv(image, cnt, off, MPI_UNSIGNED_CHAR, local, cnt[rank],
                 MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
    if (amount > width) amount = width;
    long long local_sum = 0, sum = 0;
    for (int i = 0; i < own(height, rank); ++i) {
        unsigned char *row = local+(size_t)i*width;
        memmove(row+amount, row, width-amount);
        memset(row, 0, amount);
        for (int j = 0; j < width; ++j) local_sum += row[j];
    }
    MPI_Gatherv(local, cnt[rank], MPI_UNSIGNED_CHAR, image, cnt, off, MPI_UNSIGNED_CHAR, 0,
                MPI_COMM_WORLD);
    MPI_Reduce(&local_sum, &sum, 1, MPI_LONG_LONG_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        FILE *out = fopen(destination, "wb");
        size_t size = (size_t)width*height;
        if (!out || fprintf(out, "P5\n%d %d\n255\n", width, height) < 0 ||
            fwrite(image, 1, size, out) != size || fclose(out)) fail("Cannot write shifted image.");
    }
    free(local); free(image); free(cnt); free(off);
    return (double)sum;
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &workers);
    if (argc < 3) fail("Usage: ./solution TASK [task arguments]. See README.md.");
    const char *task = argv[1];
    int n = 0;
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime(), value = 0;
    if (!strcmp(task, "shift") && argc == 5) {
        n = number(argv[4], 0, 100000000);
        value = shift(argv[2], argv[3], n);
    } else {
        fail("Invalid arguments. See README.md.");
    }
    double elapsed = MPI_Wtime()-start, seconds = 0;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) printf("%s,%d,%d,%.9f,%.17g\n", task, n, workers, seconds, value);
    MPI_Finalize();
    return 0;
}
