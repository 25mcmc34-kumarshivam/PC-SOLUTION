#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static int *values;
static size_t count, global_index;
static long long sum;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;

static void *worker(void *unused)
{
    (void)unused;
    long long partial = 0;
    for (;;) {
        pthread_mutex_lock(&lock);
        if (global_index == count) {
            sum += partial;
            pthread_mutex_unlock(&lock);
            return NULL;
        }
        size_t index = global_index++;
        pthread_mutex_unlock(&lock);
        partial += values[index];
    }
}

int main(int argc, char **argv)
{
    if (argc != 3) { fprintf(stderr, "Usage: pthread_sum SIZE THREADS\n"); return 2; }
    char *end;
    long n = strtol(argv[1], &end, 10);
    if (*end || n < 1 || n > 100000000) return 2;
    long threads = strtol(argv[2], &end, 10);
    if (*end || threads < 1 || threads > 256) return 2;
    count = n;
    pthread_t ids[256];
    values = calloc(count, sizeof(*values));
    if (!values) { perror("calloc"); return 2; }
    long long expected = 0;
    for (size_t i = 0; i < count; ++i) expected += (values[i] = 1 + i % 9);
    struct timespec start, stop;
    clock_gettime(CLOCK_MONOTONIC, &start);
    long created = 0;
    while (created < threads && pthread_create(&ids[created], NULL, worker, NULL) == 0)
        ++created;
    for (long i = 0; i < created; ++i) pthread_join(ids[i], NULL);
    clock_gettime(CLOCK_MONOTONIC, &stop);
    free(values);
    pthread_mutex_destroy(&lock);
    if (created != threads || sum != expected) {
        fprintf(stderr, "Thread creation or result check failed.\n");
        return 1;
    }
    double seconds = stop.tv_sec-start.tv_sec + (stop.tv_nsec-start.tv_nsec)*1e-9;
    printf("pthread-sum,%ld,%ld,%.9f,%lld\n", n, threads, seconds, sum);
    return 0;
}
