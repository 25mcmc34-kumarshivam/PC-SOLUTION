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

typedef struct { double re, im; } Complex;

static double fft(int n)
{
    Complex *a = allocate(n, sizeof(*a));
    for (int i = 0, j = 0; i < n; ++i) {
        a[j].re = i % 17;
        int bit = n/2;
        while (bit && (j & bit)) { j ^= bit; bit /= 2; }
        j ^= bit;
    }
    for (int width = 2; width <= n; width *= 2) {
        #pragma omp parallel for
        for (int k = 0; k < n/2; ++k) {
            int half = width/2, j = k % half;
            int left = k/half*width + j, right = left + half;
            double angle = -2*acos(-1.0)*j/width;
            double c = cos(angle), s = sin(angle);
            Complex t = {c*a[right].re-s*a[right].im, s*a[right].re+c*a[right].im};
            a[right].re = a[left].re-t.re;
            a[right].im = a[left].im-t.im;
            a[left].re += t.re;
            a[left].im += t.im;
        }
    }
    double energy = 0;
    for (int i = 0; i < n; ++i) energy += a[i].re*a[i].re + a[i].im*a[i].im;
    free(a);
    return energy/n;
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
    if (n & (n-1)) {
        fprintf(stderr, "FFT size must be a power of two.\n");
        return 2;
    }
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
    double start = omp_get_wtime(), result;
    if (!strcmp(task, "fft")) result = fft(n);
    else { fprintf(stderr, "Unknown task: %s\n", task); return 2; }
    printf("%s,%ld,%ld,%.9f,%.17g\n", task, n, threads, omp_get_wtime()-start, result);
    return 0;
}
