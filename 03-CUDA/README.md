# CUDA

[Start here](../README.md) · Assignment file: pc-questions-3.pdf

### Option A · Colab

Use this option if your PC has no CUDA-capable NVIDIA GPU or you want to skip local CUDA setup. Open a new notebook, go to Runtime → Change runtime type, select T4 GPU, and connect.

In the first **code cell**, paste:

```python
!nvidia-smi
!nvcc --version
!git clone https://github.com/25mcmc34-kumarshivam/PC-SOLUTION.git /content/PC-SOLUTION
%cd /content/PC-SOLUTION/03-CUDA
```

Paste a question's Colab commands into a new code cell. If the repository has already been cloned in this runtime, skip the clone line. The Files pane shows the CSV and image outputs while the runtime is connected.

### Option B · A PC with an NVIDIA GPU

On Linux, install the NVIDIA driver and the CUDA Toolkit for your distribution. On Windows, use WSL 2 with an NVIDIA Windows GPU driver. Install the CUDA Toolkit inside Ubuntu using NVIDIA's instructions. The Windows driver supplies GPU access to WSL.

- [Windows driver and WSL setup](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)
- [CUDA Toolkit installer](https://developer.nvidia.com/cuda-downloads)

Install the host C++ compiler on Ubuntu with sudo apt install build-essential. After following NVIDIA's installation instructions, check both CUDA tools and open the CUDA folder.

```bash
nvidia-smi
nvcc --version
cd ~/PC-SOLUTION/03-CUDA
```

Run the Bash version for each question. If nvidia-smi fails or you have Intel/AMD-only graphics, use Colab with an NVIDIA GPU. For the tested T4 the target is sm_75. The local examples use -arch=native so nvcc chooses the architecture of the available GPU.

1. [Vector–matrix multiplication](#q01)
2. [Matrix multiplication](#q02)
3. [Floyd–Warshall shortest paths](#q03)
4. [Mandelbrot set](#q04)

<a id="q01"></a>

## Question 1 · Vector–matrix multiplication

[Source file](q01_vector_matrix.cu)

**Task.** Implement a CUDA vector–matrix product with separate host and device memory. Measure varying input sizes, grid sizes, and block sizes.

**How it works.** The input vector and matrix are allocated on the host and copied to separate device buffers. The kernel computes one output column per thread and uses a grid-stride loop. The output is copied back and compared element by element with direct CPU dot products.

**Build and run on a local CUDA PC**

```bash
nvcc -std=c++17 -O3 --fmad=false -arch=native q01_vector_matrix.cu -o q01_vector_matrix
./q01_vector_matrix > q01_vector_matrix.csv
head -n 3 q01_vector_matrix.csv
```

**Build and run in a Colab T4 code cell**

```python
!nvcc -std=c++17 -O3 --fmad=false -arch=sm_75 q01_vector_matrix.cu -o q01_vector_matrix
!./q01_vector_matrix > q01_vector_matrix.csv
!head -n 3 q01_vector_matrix.csv
```

**Expected output.** The last 4096×4096 row should say OK. The program tests 18 configurations in total.

The CSV goes in this folder. An example row from the T4 run is shown below. Your timings will differ.

```csv
task,rows,inner,columns,grid_x,grid_y,block_x,block_y,kernel_ms,with_transfers_ms,verification
vector-matrix,4096,0,4096,32,1,256,1,0.324992,14.327963,OK
```

---

<a id="q02"></a>

## Question 2 · Matrix multiplication

[Source file](q02_matrix_matrix.cu)

**Task.** Implement CUDA matrix multiplication with separate host and device memory. Measure the listed 100×100, 200×100, 1000×2000, and 5000×4000 input sizes and vary grid and block sizes.

**How it works.** Each CUDA block computes an output tile. Threads load slices of both operands into shared memory, synchronize, and accumulate their output elements across the inner dimension. Out-of-range loads are zero-padded. The CPU computes direct dot products for the repeating rows and columns of the test inputs and checks every result element.

**Build and run on a local CUDA PC**

```bash
nvcc -std=c++17 -O3 --fmad=false -arch=native q02_matrix_matrix.cu -o q02_matrix_matrix
./q02_matrix_matrix > q02_matrix_matrix.csv
head -n 3 q02_matrix_matrix.csv
```

**Build and run in a Colab T4 code cell**

```python
!nvcc -std=c++17 -O3 --fmad=false -arch=sm_75 q02_matrix_matrix.cu -o q02_matrix_matrix
!./q02_matrix_matrix > q02_matrix_matrix.csv
!head -n 3 q02_matrix_matrix.csv
```

**Expected output.** The largest case multiplies 5000×4000 by 4000×5000. There are 24 checked configurations. The CSV dimensions are rows, inner, and columns.

The CSV goes in this folder. An example row from the T4 run is shown below. Your timings will differ.

```csv
task,rows,inner,columns,grid_x,grid_y,block_x,block_y,kernel_ms,with_transfers_ms,verification
matrix-matrix,5000,4000,5000,79,157,32,32,222.894211,283.133545,OK
```

---

<a id="q03"></a>

## Question 3 · Floyd–Warshall shortest paths

[Source file](q03_shortest_paths.cu)

**Task.** Implement a CUDA shortest-path algorithm such as Dijkstra or Floyd–Warshall. Use separate host and device memory, and measure varying input, grid, and block sizes.

**How it works.** Each pivot gets a separate kernel launch. Threads update distance entries independently using the previous distance buffer. The program swaps buffers after each pivot and compares the copied-back distance matrix with sequential Floyd–Warshall.

**Build and run on a local CUDA PC**

```bash
nvcc -std=c++17 -O3 --fmad=false -arch=native q03_shortest_paths.cu -o q03_shortest_paths
./q03_shortest_paths > q03_shortest_paths.csv
head -n 3 q03_shortest_paths.csv
```

**Build and run in a Colab T4 code cell**

```python
!nvcc -std=c++17 -O3 --fmad=false -arch=sm_75 q03_shortest_paths.cu -o q03_shortest_paths
!./q03_shortest_paths > q03_shortest_paths.csv
!head -n 3 q03_shortest_paths.csv
```

**Expected output.** The largest graph has 256 vertices. There are 24 checked configurations. CPU Floyd–Warshall supplies the reference distances.

The CSV goes in this folder. An example row from the T4 run is shown below. Your timings will differ.

```csv
task,rows,inner,columns,grid_x,grid_y,block_x,block_y,kernel_ms,with_transfers_ms,verification
floyd-warshall,256,0,256,512,1,256,1,0.897376,1.078824,OK
```

---

<a id="q04"></a>

## Question 4 · Mandelbrot set

[Source file](q04_mandelbrot.cu)

**Task.** Implement the Mandelbrot set in CUDA with separate host and device memory. Measure varying problem, grid, and block sizes.

**How it works.** Threads map a one-dimensional pixel index to image coordinates and compute escape iteration counts with a grid-stride loop. The samples are generated from pixel coordinates on the GPU. The complete image is copied back and checked pixel by pixel against the CPU.

**Build and run on a local CUDA PC**

```bash
nvcc -std=c++17 -O3 --fmad=false -arch=native q04_mandelbrot.cu -o q04_mandelbrot
./q04_mandelbrot > q04_mandelbrot.csv
head -n 3 q04_mandelbrot.csv
```

**Build and run in a Colab T4 code cell**

```python
!nvcc -std=c++17 -O3 --fmad=false -arch=sm_75 q04_mandelbrot.cu -o q04_mandelbrot
!./q04_mandelbrot > q04_mandelbrot.csv
!head -n 3 q04_mandelbrot.csv
```

**Expected output.** There are 18 checked configurations. The program also writes mandelbrot.pgm in the current directory. In Colab, add the following code cell to preview it:

```python
from PIL import Image
from IPython.display import display
display(Image.open('mandelbrot.pgm'))
```

The CSV goes in this folder. An example row from the T4 run is shown below. Your timings will differ.

```csv
task,rows,inner,columns,grid_x,grid_y,block_x,block_y,kernel_ms,with_transfers_ms,verification
mandelbrot,1024,0,1024,2048,1,256,1,6.008704,6.309657,OK
```

## Record timings

Each program sweeps the dimensions and launch settings automatically. The CSV records the median kernel time, median time including transfers, and correctness status. Import your own CSV into a spreadsheet and compare launch settings for the same input dimensions.
