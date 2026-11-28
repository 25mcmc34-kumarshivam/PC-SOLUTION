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

static uint64_t hash(uint64_t x)
{
    x += UINT64_C(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}

static void layout(int n, int scale, int *counts, int *offsets)
{
    for (int r = 0; r < workers; ++r) {
        counts[r] = scale*own(n, r);
        offsets[r] = scale*begin(n, r);
    }
}

static unsigned char pixel(int index, int n)
{
    double cr = -2.25+3.25*(index%n)/n, ci = -1.25+2.5*(index/n)/n;
    double re = 0, im = 0;
    int step = 0;
    while (step < 255 && re*re+im*im <= 4) {
        double next = re*re-im*im+cr;
        im = 2*re*im+ci;
        re = next;
        ++step;
    }
    return step;
}

static double sample(int index, double low, double high, const char *function)
{
    double x = low+(high-low)*(hash(index+31) >> 11)*0x1p-53;
    if (!strcmp(function, "sin")) return sin(x);
    if (!strcmp(function, "exp")) return exp(x);
    return x*x;
}

static double distributed(int n, int image, int dynamic, const char *path,
                          double low, double high, const char *function)
{
    enum { JOB = 11, RESULT = 12, PIXELS = 13 };
    int count = image ? n*n : n;
    unsigned char *pixels = alloc(image && rank == 0 ? count : 0, 1);
    double total = 0;
    if (dynamic && workers > 1) {
        int chunk = (count+127)/128;
        if (rank == 0) {
            int next = 0, busy = 0;
            for (int r = 1; r < workers; ++r) {
                int job[2] = {next, count-next < chunk ? count-next : chunk};
                next += job[1]; busy += job[1] > 0;
                MPI_Send(job, 2, MPI_INT, r, JOB, MPI_COMM_WORLD);
            }
            while (busy) {
                double result[3];
                MPI_Status status;
                MPI_Recv(result, 3, MPI_DOUBLE, MPI_ANY_SOURCE, RESULT, MPI_COMM_WORLD, &status);
                int r = status.MPI_SOURCE;
                total += result[2];
                if (image) MPI_Recv(pixels+(int)result[0], (int)result[1],
                                    MPI_UNSIGNED_CHAR, r, PIXELS, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                int job[2] = {next, count-next < chunk ? count-next : chunk};
                next += job[1]; busy -= job[1] == 0;
                MPI_Send(job, 2, MPI_INT, r, JOB, MPI_COMM_WORLD);
            }
        } else {
            unsigned char *buffer = alloc(image ? chunk : 0, 1);
            for (;;) {
                int job[2];
                MPI_Recv(job, 2, MPI_INT, 0, JOB, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                if (job[1] == 0) break;
                double result[3] = {job[0], job[1], 0};
                for (int i = 0; i < job[1]; ++i) {
                    if (image) result[2] += (buffer[i] = pixel(job[0]+i, n));
                    else result[2] += sample(job[0]+i, low, high, function);
                }
                MPI_Send(result, 3, MPI_DOUBLE, 0, RESULT, MPI_COMM_WORLD);
                if (image) MPI_Send(buffer, job[1], MPI_UNSIGNED_CHAR, 0, PIXELS, MPI_COMM_WORLD);
            }
            free(buffer);
        }
    } else {
        int m = own(count, rank), lo = begin(count, rank);
        unsigned char *buffer = alloc(image ? m : 0, 1);
        double local = 0;
        for (int i = 0; i < m; ++i) {
            if (image) local += (buffer[i] = pixel(lo+i, n));
            else local += sample(lo+i, low, high, function);
        }
        MPI_Reduce(&local, &total, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        if (image) {
            int *cnt = alloc(workers, sizeof(int)), *off = alloc(workers, sizeof(int));
            layout(count, 1, cnt, off);
            MPI_Gatherv(buffer, m, MPI_UNSIGNED_CHAR, pixels, cnt, off,
                        MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
            free(cnt); free(off);
        }
        free(buffer);
    }
    if (image && rank == 0 && path) {
        FILE *out = fopen(path, "wb");
        if (!out || fprintf(out, "P5\n%d %d\n255\n", n,n) < 0 ||
            fwrite(pixels, 1, count, out) != (size_t)count || fclose(out))
            fail("Could not write Mandelbrot image.");
    }
    free(pixels);
    return image ? total : total*(high-low)/count;
}

static int number(const char *s, int low, int high)
{
    char *end;
    long value = strtol(s, &end, 10);
    if (s == end || *end || value < low || value > high) fail("Invalid integer argument.");
    return (int)value;
}

static double real_number(const char *s)
{
    char *end;
    double value = strtod(s, &end);
    if (s == end || *end || !isfinite(value)) fail("Invalid real argument.");
    return value;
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
    if ((!strcmp(task, "integral-static") || !strcmp(task, "integral-dynamic")) && (argc == 3 || argc == 6)) {
        const char *function = argc == 6 ? argv[3] : "square";
        if (strcmp(function, "square") && strcmp(function, "sin") && strcmp(function, "exp"))
            fail("Choose square, sin, or exp.");
        double low = argc == 6 ? real_number(argv[4]) : 0;
        double high = argc == 6 ? real_number(argv[5]) : 1;
        if (high <= low || !isfinite(high-low)) fail("Expected lower bound < upper bound.");
        value = distributed(n, 0, !strcmp(task, "integral-dynamic"), NULL, low, high, function);
    } else {
        fail("Invalid arguments. See README.md.");
    }
    double elapsed = MPI_Wtime()-start, seconds = 0;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) printf("%s,%d,%d,%.9f,%.17g\n", task, n, workers, seconds, value);
    MPI_Finalize();
    return 0;
}
