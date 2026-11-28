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

static double julia(int n, const char *path)
{
    unsigned char *pixels = allocate((size_t)n*n, 1);
    long long sum = 0;
    #pragma omp parallel for reduction(+:sum) schedule(dynamic, 8)
    for (int y = 0; y < n; ++y)
        for (int x = 0; x < n; ++x) {
            double re = 3.0*x/n-1.5, im = 3.0*y/n-1.5;
            int step = 0;
            while (step < 255 && re*re+im*im <= 4) {
                double next = re*re-im*im-0.8;
                im = 2*re*im+0.156;
                re = next;
                ++step;
            }
            pixels[(size_t)y*n+x] = step;
            sum += step;
        }
    if (path) {
        FILE *image = fopen(path, "wb");
        if (!image || fprintf(image, "P5\n%d %d\n255\n", n, n) < 0 ||
            fwrite(pixels, 1, (size_t)n*n, image) != (size_t)n*n ||
            fclose(image) != 0) { perror(path); exit(2); }
    }
    free(pixels);
    return (double)sum;
}

int main(int argc, char **argv)
{
    if (argc < 4 || argc > 5) {
        fprintf(stderr, "Usage: ./solution TASK SIZE THREADS [julia.pgm]\n");
        return 2;
    }
    char *end;
    long n = strtol(argv[2], &end, 10);
    if (!*argv[2] || *end || n < 1 || n > 8000) return 2;
    long threads = strtol(argv[3], &end, 10);
    if (!*argv[3] || *end || threads < 1 || threads > 256) return 2;
    const char *task = argv[1];
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
    double start = omp_get_wtime(), result;
    if (!strcmp(task, "julia")) result = julia(n, argc == 5 ? argv[4] : NULL);
    else { fprintf(stderr, "Unknown task: %s\n", task); return 2; }
    printf("%s,%ld,%ld,%.9f,%.17g\n", task, n, threads, omp_get_wtime()-start, result);
    return 0;
}
