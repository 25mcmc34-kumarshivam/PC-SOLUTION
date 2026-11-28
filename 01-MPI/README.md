# MPI and sockets

[Start here](../README.md) · Assignment file: pc-questions.pdf

### Install once

In Ubuntu or WSL, install the required packages and check the tools.

```bash
sudo apt update
sudo apt install build-essential openmpi-bin libopenmpi-dev python3
mpicc --version
mpirun --version
python3 --version
cd ~/PC-SOLUTION/01-MPI
```

The example assumes you cloned into your Ubuntu home directory. If you used Download ZIP, open the extracted folder in PowerShell, run wsl, and enter this assignment folder. The commands below are Bash commands.

These examples run on one PC. Change -np 4 to -np 1 or -np 2 to compare process counts. For actual machine-to-machine timings, use your lab's MPI cluster and record the physical node count separately.

1. [Bucket sorting](#q01)
2. [Parallel search](#q02)
3. [Vector–matrix multiplication](#q03)
4. [Matrix multiplication](#q04)
5. [Shortest paths](#q05)
6. [3-SAT with cyclic allocation](#q06)
7. [Mandelbrot set](#q07)
8. [Shift an image right](#q08)
9. [Monte Carlo integration](#q09)
10. [MPI-style socket collectives](#q10)

<a id="q01"></a>

## Question 1 · Bucket sorting

[Source file](q01_bucket_sort.c)

**Task.** Implement MPI bucket sort with a simple broadcast and an all-to-all exchange. Test 100, 200, 1000, and 5000 records and graph timings across worker configurations.

**How it works.** Each rank owns a range of keys. The broadcast version sends every rank the input and lets it keep its own keys. In the all-to-all version, each rank packs its local keys by destination and exchanges them with MPI_Alltoallv. The root gathers the sorted buckets in key-range order.

**Build and run.** Run these commands from this folder.

```bash
mpicc -std=c11 -O3 -Wall -Wextra q01_bucket_sort.c -lm -o q01_bucket_sort
mpirun --oversubscribe -np 4 ./q01_bucket_sort bucket-simple 5000
mpirun --oversubscribe -np 4 ./q01_bucket_sort bucket-alltoall 5000
```

**Inputs for the timing graph.** The recorded benchmark used 100, 200, 1000, 5000.

**Expected output.** Both variants produce the same position-weighted checksum, 8264216599, for 5000 records.

```text
bucket-simple,5000,4,0.001819565,8264216599
bucket-alltoall,5000,4,0.026594000,8264216599
```

---

<a id="q02"></a>

## Question 2 · Parallel search

[Source file](q02_search.c)

**Task.** Implement parallel MPI searching, test 100, 200, 1000, and 5000 records, and graph timings across worker configurations.

**How it works.** The root distributes contiguous blocks with MPI_Scatterv. Ranks count local matches and send their counts and first matching indices into reductions.

**Build and run.** Run these commands from this folder.

```bash
mpicc -std=c11 -O3 -Wall -Wextra q02_search.c -lm -o q02_search
mpirun --oversubscribe -np 4 ./q02_search search 5000 7
```

**Inputs for the timing graph.** The recorded benchmark used 100, 200, 1000, 5000.

**Expected output.** Key 7 appears 10 times in 5000 records. The first match is at zero-based index 176.

```text
key=7 matches=10 first=176
search,5000,4,0.004996936,10
```

---

<a id="q03"></a>

## Question 3 · Vector–matrix multiplication

[Source file](q03_vector_matrix.c)

**Task.** Implement MPI vector–matrix multiplication using row, column, and block decomposition, then graph timings.

**How it works.** The row version splits the input rows, the column version splits the output columns, and the block version splits both dimensions with a two-dimensional process grid. A reduction combines the partial output vectors.

**Build and run.** Run these commands from this folder.

```bash
mpicc -std=c11 -O3 -Wall -Wextra q03_vector_matrix.c -lm -o q03_vector_matrix
mpirun --oversubscribe -np 4 ./q03_vector_matrix vecmat-row 512
mpirun --oversubscribe -np 4 ./q03_vector_matrix vecmat-col 512
mpirun --oversubscribe -np 4 ./q03_vector_matrix vecmat-block 512
```

**Inputs for the timing graph.** The recorded benchmark used 128, 512, 1500.

**Expected output.** All three decompositions give an output-vector sum of 6282348 for the 512×512 example.

```text
vecmat-row,512,4,0.006080396,6282348
vecmat-col,512,4,0.000661729,6282348
vecmat-block,512,4,0.012225666,6282348
```

---

<a id="q04"></a>

## Question 4 · Matrix multiplication

[Source file](q04_matrix_matrix.c)

**Task.** Implement MPI matrix multiplication and graph performance for the four matrix sizes listed in the PDF and different worker configurations.

**How it works.** The program computes (M×K) × (K×N). The root broadcasts the right operand, and each rank calculates its assigned output rows. The PDF gives M and K for the rectangular cases, so the examples use N=M.

**Build and run.** Run these commands from this folder.

Run the first size before trying the largest case. The final command can take a minute or more on a laptop.

```bash
mpicc -std=c11 -O3 -Wall -Wextra q04_matrix_matrix.c -lm -o q04_matrix_matrix
mpirun --oversubscribe -np 4 ./q04_matrix_matrix matmul 100 100 100
mpirun --oversubscribe -np 4 ./q04_matrix_matrix matmul 200 100 200
mpirun --oversubscribe -np 4 ./q04_matrix_matrix matmul 1000 2000 1000
mpirun --oversubscribe -np 4 ./q04_matrix_matrix matmul 5000 4000 5000
```

**Inputs for the timing graph.** The recorded benchmark used 100x100x100, 200x100x200, 1000x2000x1000, 5000x4000x5000. Read these as M×K×N and enter the dimensions as three arguments.

**Expected output.** The largest case produces a result-matrix sum of 2400000080020. Each command shows all dimensions. The first numeric field on the output line is M.

```text
matmul,100,4,0.024492090,23995578
matmul,200,4,0.013790776,95992786
matmul,1000,4,0.860483355,48000010009
matmul,5000,4,40.939412387,2400000080020
```

---

<a id="q05"></a>

## Question 5 · Shortest paths

[Source file](q05_shortest_path.c)

**Task.** Implement parallel shortest paths with MPI for graphs of 10, 50, and 100 vertices and graph performance.

**How it works.** Floyd–Warshall assigns rows of the distance matrix to ranks. On iteration k, the owner of row k broadcasts it. Each rank then checks whether a route through k shortens any distance in its rows.

**Build and run.** Run these commands from this folder.

```bash
mpicc -std=c11 -O3 -Wall -Wextra q05_shortest_path.c -lm -o q05_shortest_path
mpirun --oversubscribe -np 4 ./q05_shortest_path floyd 100
```

**Inputs for the timing graph.** The recorded benchmark used 10, 50, 100.

**Expected output.** For 100 vertices, the sum of the shortest-path distances over all ordered pairs is 106690.

```text
floyd,100,4,0.001822378,106690
```

---

<a id="q06"></a>

## Question 6 · 3-SAT with cyclic allocation

[Source file](q06_3_sat.c)

**Task.** Solve 3-SAT with MPI by allocating jobs cyclically and evaluate performance across problem and worker sizes.

**How it works.** A candidate assignment is a bitmask. Rank r checks masks r, r+p, r+2p, and so on for p processes, then reductions count satisfying assignments and choose the smallest witness. An optional clause file contains twice as many triples as variables. Each triple contains signed, one-based variable IDs.

**Build and run.** Run these commands from this folder.

```bash
mpicc -std=c11 -O3 -Wall -Wextra q06_3_sat.c -lm -o q06_3_sat
mpirun --oversubscribe -np 4 ./q06_3_sat sat 20
```

**Inputs for the timing graph.** The recorded benchmark used 12, 16, 20.

**Expected output.** For the generated 20-variable formula, the program prints witness bitmask 0 and finds 2 satisfying assignments.

```text
witness bitmask=0
sat,20,4,0.040683274,2
```

---

<a id="q07"></a>

## Question 7 · Mandelbrot set

[Source file](q07_mandelbrot.c)

**Task.** Implement static and dynamic MPI task allocation for the Mandelbrot set and present graphical results. The recorded matrix of cases includes the listed sizes 10, 50, and 100, interpreted as pixels per side.

**How it works.** Each pixel is evaluated by iterating the complex recurrence until it escapes or reaches the iteration limit. Static mode divides pixels into fixed ranges. Dynamic mode sends a new chunk to a worker when it finishes the previous one.

**Build and run.** Run these commands from this folder.

```bash
mpicc -std=c11 -O3 -Wall -Wextra q07_mandelbrot.c -lm -o q07_mandelbrot
mpirun --oversubscribe -np 4 ./q07_mandelbrot mandelbrot-static 350 mandelbrot-static.pgm
mpirun --oversubscribe -np 4 ./q07_mandelbrot mandelbrot-dynamic 350 mandelbrot-dynamic.pgm
```

**Inputs for the timing graph.** The recorded benchmark used 10, 50, 100, 600. When measuring, omit the PGM filename to keep file writing out of the run.

**Expected output.** Both 350×350 runs have a pixel iteration sum of 6415632. The PGM files contain the images written by the program, and the PNG is the browser preview.
Both commands write a PGM image in this folder. Use cmp mandelbrot-static.pgm mandelbrot-dynamic.pgm to check that they are identical.


```text
mandelbrot-static,350,4,0.090919343,6415632
mandelbrot-dynamic,350,4,0.222279409,6415632
```

---

<a id="q08"></a>

## Question 8 · Shift an image right

[Source file](q08_image_shift.c)

**Task.** Read an uncompressed image and use MPI to shift it N pixels right, where N is supplied at run time.

**How it works.** The root reads an uncompressed binary P5 PGM with a plain header and maxval 255, scatters rows, and gathers the shifted rows. Each rank moves its pixels to the right and fills the exposed columns with zeros.

**Build and run.** Run these commands from this folder.

The first command creates the sample image. The last command writes shifted.pgm in this folder.

```bash
python3 -c 'from pathlib import Path; Path("input.pgm").write_bytes(b"P5\n3 2\n255\n" + bytes([1, 2, 3, 4, 5, 6]))'
mpicc -std=c11 -O3 -Wall -Wextra q08_image_shift.c -lm -o q08_image_shift
mpirun --oversubscribe -np 4 ./q08_image_shift shift input.pgm shifted.pgm 1
```

**Expected output.** The sample input rows [1, 2, 3] and [4, 5, 6] become [0, 1, 2] and [0, 4, 5] after a one-pixel shift. Their total is 12.

```text
shift,1,4,0.078347475,12
```

---

<a id="q09"></a>

## Question 9 · Monte Carlo integration

[Source file](q09_monte_carlo_integral.c)

**Task.** Integrate a function numerically using MPI with static and dynamic task assignment, then compare performance.

**How it works.** The program estimates the integral as the interval length times the mean of uniform samples. Each sample is determined by its index, so static ranges and dynamic chunks use the same points. The CLI provides square, sin, and exp. Extend the function mapping and argument check in the source to add another integrand.

**Build and run.** Run these commands from this folder.

```bash
mpicc -std=c11 -O3 -Wall -Wextra q09_monte_carlo_integral.c -lm -o q09_monte_carlo_integral
mpirun --oversubscribe -np 4 ./q09_monte_carlo_integral integral-static 100000 sin 0 3.141592653589793
mpirun --oversubscribe -np 4 ./q09_monte_carlo_integral integral-dynamic 100000 sin 0 3.141592653589793
```

**Inputs for the timing graph.** The recorded benchmark used 10000, 100000, 1000000.

**Expected output.** For sin(x) on [0, π] with 100000 samples, both modes give approximately 1.996814. The exact integral is 2.

```text
integral-static,100000,4,0.001905127,1.9968142570398859
integral-dynamic,100000,4,0.001979205,1.9968142570398892
```

---

<a id="q10"></a>

## Question 10 · MPI-style socket collectives

[Source file](q10_socket_collectives.py)

**Task.** Mimic Broadcast, Scatter, Gather, Scatterv, Gatherv, and Alltoall with sockets.

**How it works.** A TCP server on the loopback interface acts as the coordinator. Its clients represent ranks. Broadcast forwards a shared value, Scatter routes one part to each rank, Gather collects rank values at rank 0, the v variants use variable-sized parts, and Alltoall exchanges one item per source and destination pair.

**Build and run.** Run these commands from this folder.

```bash
python3 q10_socket_collectives.py all 4
```

**Expected output.** Output lists are in rank order. Gather and Gatherv return their combined result to rank 0. The other ranks have None for those calls.

```text
broadcast ['message from rank 0', 'message from rank 0', 'message from rank 0', 'message from rank 0']
scatter [[0, 1], [2, 3], [4, 5], [6, 7]]
gather [[0, 1, 4, 9], None, None, None]
scatterv [[0], [1, 2], [3, 4, 5], [6, 7, 8, 9]]
gatherv [[0, 1, 1, 2, 2, 2, 3, 3, 3, 3], None, None, None]
alltoall [[0, 100, 200, 300], [1, 101, 201, 301], [2, 102, 202, 302], [3, 103, 203, 303]]
```

## Record timings

Repeat the same command with -np 1, -np 2, and -np 4. Run each input and process count three times, keep the median of the seconds column, and graph it against the input size. Use speedup = one-process median divided by the chosen process-count median. The socket exercise shows rank-ordered values and does not require a timing graph.

The examples include recorded output. Your elapsed times will differ. Add 2>&1 | tee q01-run.txt to a run command to keep your own output log.
