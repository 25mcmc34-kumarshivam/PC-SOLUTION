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

static int compare(const void *a, const void *b)
{
    int x = *(const int *)a, y = *(const int *)b;
    return (x > y) - (x < y);
}

static double records(int n, const char *task, int key)
{
    int *input = alloc(rank == 0 ? n : 0, sizeof(int));
    int *cnt = alloc(workers, sizeof(int)), *off = alloc(workers, sizeof(int));
    int m = own(n, rank);
    int *local = alloc(m, sizeof(int));
    if (rank == 0) for (int i = 0; i < n; ++i) input[i] = hash(i) % 1000;
    layout(n, 1, cnt, off);
    MPI_Scatterv(input, cnt, off, MPI_INT, local, m, MPI_INT, 0, MPI_COMM_WORLD);
    double answer = 0;
    if (!strcmp(task, "search")) {
        int hits = 0, first = n, total = 0, first_global = n;
        for (int i = 0; i < m; ++i) if (local[i] == key) {
            if (hits == 0) first = off[rank]+i;
            ++hits;
        }
        MPI_Reduce(&hits, &total, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&first, &first_global, 1, MPI_INT, MPI_MIN, 0, MPI_COMM_WORLD);
        if (rank == 0) {
            int expected = 0, first_expected = n;
            for (int i = 0; i < n; ++i) if (input[i] == key) {
                if (expected == 0) first_expected = i;
                ++expected;
            }
            if (total != expected || first_global != first_expected) fail("Search mismatch.");
            fprintf(stderr, "key=%d matches=%d first=%d\n", key, total,
                    first_global == n ? -1 : first_global);
        }
        answer = total;
    } else {
        int *bucket, used = 0;
        if (!strcmp(task, "bucket-simple")) {
            bucket = alloc(n, sizeof(int));
            int *source = alloc(n, sizeof(int));
            if (rank == 0) memcpy(source, input, (size_t)n*sizeof(int));
            MPI_Bcast(source, n, MPI_INT, 0, MPI_COMM_WORLD);
            for (int i = 0; i < n; ++i)
                if (source[i]*workers/1000 == rank) bucket[used++] = source[i];
            free(source);
        } else {
            int *send_count = alloc(workers, sizeof(int)), *recv_count = alloc(workers, sizeof(int));
            int *send_off = alloc(workers, sizeof(int)), *recv_off = alloc(workers, sizeof(int));
            int *cursor = alloc(workers, sizeof(int)), *packed = alloc(m, sizeof(int));
            for (int i = 0; i < m; ++i) ++send_count[local[i]*workers/1000];
            MPI_Alltoall(send_count, 1, MPI_INT, recv_count, 1, MPI_INT, MPI_COMM_WORLD);
            for (int r = 0, sent = 0; r < workers; ++r) {
                cursor[r] = send_off[r] = sent;
                recv_off[r] = used;
                sent += send_count[r];
                used += recv_count[r];
            }
            for (int i = 0; i < m; ++i) packed[cursor[local[i]*workers/1000]++] = local[i];
            bucket = alloc(used, sizeof(int));
            MPI_Alltoallv(packed, send_count, send_off, MPI_INT,
                          bucket, recv_count, recv_off, MPI_INT, MPI_COMM_WORLD);
            free(send_count); free(recv_count); free(send_off); free(recv_off);
            free(cursor); free(packed);
        }
        qsort(bucket, used, sizeof(int), compare);
        MPI_Gather(&used, 1, MPI_INT, cnt, 1, MPI_INT, 0, MPI_COMM_WORLD);
        int *sorted = alloc(rank == 0 ? n : 0, sizeof(int));
        if (rank == 0) {
            int total = 0;
            for (int r = 0; r < workers; ++r) { off[r] = total; total += cnt[r]; }
            if (total != n) fail("Bucket counts mismatch.");
        }
        MPI_Gatherv(bucket, used, MPI_INT, sorted, cnt, off, MPI_INT, 0, MPI_COMM_WORLD);
        if (rank == 0) {
            qsort(input, n, sizeof(int), compare);
            for (int i = 0; i < n; ++i) {
                if (sorted[i] != input[i]) fail("Sort mismatch.");
                answer += (i+1.0)*sorted[i];
            }
        }
        free(sorted); free(bucket);
    }
    free(input); free(cnt); free(off); free(local);
    return answer;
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
    if (!strcmp(task, "search") && argc <= 4) {
        value = records(n, task, argc == 4 ? number(argv[3], -100000000, 100000000) : 7);
    } else {
        fail("Invalid arguments. See README.md.");
    }
    double elapsed = MPI_Wtime()-start, seconds = 0;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) printf("%s,%d,%d,%.9f,%.17g\n", task, n, workers, seconds, value);
    MPI_Finalize();
    return 0;
}
