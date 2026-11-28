# Pthreads and OpenMP

[Start here](../README.md) · Assignment file: pc-questions-2.pdf

### Install once

In Ubuntu or WSL, install the required packages and check the tools.

```bash
sudo apt update
sudo apt install build-essential
gcc --version
export OMP_WAIT_POLICY=PASSIVE
cd ~/PC-SOLUTION/02-Pthreads-OpenMP
```

The example assumes you cloned into your Ubuntu home directory. If you used Download ZIP, open the extracted folder in PowerShell, run wsl, and enter this assignment folder. The commands below are Bash commands.

The final numeric argument in each run command is the thread count. If a command also takes a filename, the filename goes after the thread count.

1. [Shared sum with Pthreads](#q01)
2. [Vector–matrix multiplication](#q02)
3. [Generate primes](#q03)
4. [Prefix sum](#q04)
5. [Calculate π](#q05)
6. [Dijkstra shortest paths](#q06)
7. [Fast Fourier transform](#q07)
8. [Jacobi iteration](#q08)
9. [Julia set](#q09)
10. [Count primes](#q10)

<a id="q01"></a>

## Question 1 · Shared sum with Pthreads

[Source file](q01_pthread_sum.c)

**Task.** Create N threads that take numbers from a list using a shared index, compute partial sums, and add them to a shared result.

**How it works.** A shared index identifies the next list element. Each worker locks the index to claim an element, adds the value to its own partial sum, then locks once more to add its total to the shared result. The program checks the result against a sequential sum.

**Build and run.** Run these commands from this folder.

```bash
gcc -std=c11 -O3 -Wall -Wextra -D_POSIX_C_SOURCE=200809L -pthread q01_pthread_sum.c -o q01_pthread_sum
./q01_pthread_sum 100000 4
```

**Inputs for the timing graph.** The recorded benchmark used 10000, 100000, 500000.

**Expected output.** The input of 100000 values sums to 499996.

```text
pthread-sum,100000,4,0.005035470,499996
```

---

<a id="q02"></a>

## Question 2 · Vector–matrix multiplication

[Source file](q02_vector_matrix.c)

**Task.** Implement vector–matrix multiplication with OpenMP for and sections, then graph timings for different sizes and thread counts.

**How it works.** The product is a row vector times a matrix. Each output column can be computed independently. The for version distributes iterations across the OpenMP team. The sections version creates two explicit groups of columns.

**Build and run.** Run these commands from this folder.

```bash
gcc -std=c11 -O3 -Wall -Wextra -fopenmp q02_vector_matrix.c -lm -o q02_vector_matrix
./q02_vector_matrix vecmat-for 512 4
./q02_vector_matrix vecmat-sections 512 4
```

**Inputs for the timing graph.** The recorded benchmark used 128, 512, 1500.

**Expected output.** Both directives give an output-vector sum of 6282348 for the 512×512 example.

```text
vecmat-for,512,4,0.003325751,6282348
vecmat-sections,512,4,0.003290788,6282348
```

---

<a id="q03"></a>

## Question 3 · Generate primes

[Source file](q03_generate_primes.c)

**Task.** Generate prime numbers with OpenMP and graph performance for multiple input sizes and thread counts.

**How it works.** Threads test different candidates by trial division and mark their results in distinct array entries. An ordered pass writes the marked numbers when an output filename is supplied.

**Build and run.** Run these commands from this folder.

```bash
gcc -std=c11 -O3 -Wall -Wextra -fopenmp q03_generate_primes.c -lm -o q03_generate_primes
./q03_generate_primes generate-primes 30 4 primes.txt
cat primes.txt
```

**Inputs for the timing graph.** The recorded benchmark used 10000, 100000, 500000. Omit the output filename when comparing compute times.

**Expected output.** The example writes ten primes through 30 to primes.txt. Their sum, printed on the CSV line, is 129.

```text
generate-primes,30,4,0.006165684,129
2
3
5
7
11
13
17
19
23
29
```

---

<a id="q04"></a>

## Question 4 · Prefix sum

[Source file](q04_prefix_sum.c)

**Task.** Implement a parallel prefix sum with OpenMP and graph performance across input sizes and thread counts.

**How it works.** Each thread computes an inclusive prefix scan over a consecutive block. After a barrier, it adds the totals of earlier blocks to each value in its own block.

**Build and run.** Run these commands from this folder.

```bash
gcc -std=c11 -O3 -Wall -Wextra -fopenmp q04_prefix_sum.c -lm -o q04_prefix_sum
./q04_prefix_sum prefix 100000 4
```

**Inputs for the timing graph.** The recorded benchmark used 10000, 100000, 1000000.

**Expected output.** For 100000 values, the sum of all prefix entries is 24999583336.

```text
prefix,100000,4,0.002316856,24999583336
```

---

<a id="q05"></a>

## Question 5 · Calculate π

[Source file](q05_calculate_pi.c)

**Task.** Use OpenMP to estimate π and graph performance for different input sizes and thread counts.

**How it works.** The midpoint rule approximates the integral of 4/(1+x²) from 0 to 1. Threads evaluate distinct midpoints and an OpenMP reduction combines their partial sums.

**Build and run.** Run these commands from this folder.

```bash
gcc -std=c11 -O3 -Wall -Wextra -fopenmp q05_calculate_pi.c -lm -o q05_calculate_pi
./q05_calculate_pi pi 1000000 4
```

**Inputs for the timing graph.** The recorded benchmark used 100000, 1000000, 5000000.

**Expected output.** The million-step run estimates π as 3.1415926535898753.

```text
pi,1000000,4,0.001175992,3.1415926535898753
```

---

<a id="q06"></a>

## Question 6 · Dijkstra shortest paths

[Source file](q06_dijkstra.c)

**Task.** Parallelize Dijkstra's minimum-distance algorithm with OpenMP and graph its performance.

**How it works.** Threads find their local closest unvisited vertices, combine those candidates to select one vertex, and update different distances in parallel. The example uses a generated graph with positive edge weights.

**Build and run.** Run these commands from this folder.

```bash
gcc -std=c11 -O3 -Wall -Wextra -fopenmp q06_dijkstra.c -lm -o q06_dijkstra
./q06_dijkstra dijkstra 500 4
```

**Inputs for the timing graph.** The recorded benchmark used 100, 500, 1500.

**Expected output.** For 500 vertices, the sum of the minimum distances from vertex 0 is 5568.

```text
dijkstra,500,4,0.222040793,5568
```

---

<a id="q07"></a>

## Question 7 · Fast Fourier transform

[Source file](q07_fft.c)

**Task.** Parallelize an FFT with OpenMP and graph timings for multiple sizes and thread counts.

**How it works.** The radix-2 FFT rearranges samples in bit-reversed order, then applies independent butterflies within each stage. OpenMP distributes those butterflies.

**Build and run.** Run these commands from this folder.

```bash
gcc -std=c11 -O3 -Wall -Wextra -fopenmp q07_fft.c -lm -o q07_fft
./q07_fft fft 8192 4
```

**Inputs for the timing graph.** The recorded benchmark used 1024, 8192, 65536.

**Expected output.** For 8192 samples, the printed energy divided by the transform size is approximately 720591. By Parseval's identity this equals the input energy.

```text
fft,8192,4,0.004781369,720590.99999999336
```

---

<a id="q08"></a>

## Question 8 · Jacobi iteration

[Source file](q08_jacobi.c)

**Task.** Use OpenMP to solve A x = b with Jacobi iteration and graph performance.

**How it works.** The program applies Jacobi iteration to a diagonally dominant tridiagonal system. Each iteration reads one vector and writes a second vector, then swaps the buffers.

**Build and run.** Run these commands from this folder.

```bash
gcc -std=c11 -O3 -Wall -Wextra -fopenmp q08_jacobi.c -lm -o q08_jacobi
./q08_jacobi jacobi 10000 4
```

**Inputs for the timing graph.** The recorded benchmark used 1000, 10000, 100000.

**Expected output.** The exact solution has 10000 entries equal to one. The recorded sum, 9999.9999999925531, is close to 10000.

```text
jacobi,10000,4,0.009118571,9999.9999999925531
```

---

<a id="q09"></a>

## Question 9 · Julia set

[Source file](q09_julia.c)

**Task.** Generate a Julia set image with OpenMP and graph performance for different image dimensions and thread counts.

**How it works.** Each pixel follows the Julia recurrence independently. Dynamic scheduling spreads rows across the OpenMP team. Give the program a filename to save the image as a grayscale PGM.

**Build and run.** Run these commands from this folder.

```bash
gcc -std=c11 -O3 -Wall -Wextra -fopenmp q09_julia.c -lm -o q09_julia
./q09_julia julia 300 4 julia.pgm
```

**Inputs for the timing graph.** The recorded benchmark used 100, 500, 1000. Omit the output filename when comparing compute times.

**Expected output.** The 300×300 example writes julia.pgm and prints a pixel iteration sum of 2185011. The PNG is a browser preview of the same output.
The example writes julia.pgm in this folder.


```text
julia,300,4,0.008448426,2185011
```

---

<a id="q10"></a>

## Question 10 · Count primes

[Source file](q10_count_primes.c)

**Task.** Count primes from 1 to N in OpenMP and graph performance across sizes and thread counts.

**How it works.** Threads test distinct candidates for primality. Each prime contributes one to an OpenMP reduction.

**Build and run.** Run these commands from this folder.

```bash
gcc -std=c11 -O3 -Wall -Wextra -fopenmp q10_count_primes.c -lm -o q10_count_primes
./q10_count_primes count-primes 100000 4
```

**Inputs for the timing graph.** The recorded benchmark used 10000, 100000, 500000.

**Expected output.** There are 9592 primes from 1 through 100000.

```text
count-primes,100000,4,0.005316537,9592
```

## Record timings

Reuse the same executable with 1, 2, and 4 threads for each of several input sizes. Repeat each case three times and graph the median of the seconds column. The first input argument is the size, and the FFT size must be a power of two.

The examples include recorded output. Your elapsed times will differ. Add 2>&1 | tee q01-run.txt to a run command to keep your own output log.
