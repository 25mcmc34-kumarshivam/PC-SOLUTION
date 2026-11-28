#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

void check(cudaError_t err, int line) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error at line %d: %s\n", line, cudaGetErrorString(err));
        exit(1);
    }
}
#define CUDA(call) check((call), __LINE__)

void verify(bool correct) {
    if (!correct) { fprintf(stderr, "CPU verification failed\n"); exit(2); }
}

template<class T> struct Device {
    T* ptr = nullptr;
    size_t bytes;
    explicit Device(size_t count) : bytes(count * sizeof(T)) { CUDA(cudaMalloc(&ptr, bytes)); }
    ~Device() { cudaFree(ptr); }
    Device(const Device&) = delete;
    void upload(const std::vector<T>& v) { CUDA(cudaMemcpy(ptr, v.data(), bytes, cudaMemcpyHostToDevice)); }
    void download(std::vector<T>& v) { CUDA(cudaMemcpy(v.data(), ptr, bytes, cudaMemcpyDeviceToHost)); }
};

template<int Tile> __global__ void matrixMatrix(const float* a, const float* b, float* c,
                                                  int m, int k, int n) {
    __shared__ float left[Tile][Tile], right[Tile][Tile];
    int tx = threadIdx.x, ty = threadIdx.y;
    for (int tileY = blockIdx.y; tileY < (m+Tile-1)/Tile; tileY += gridDim.y) {
        for (int tileX = blockIdx.x; tileX < (n+Tile-1)/Tile; tileX += gridDim.x) {
            int row = tileY*Tile+ty, col = tileX*Tile+tx;
            float sum = 0;
            for (int offset = 0; offset < k; offset += Tile) {
                left[ty][tx] = row < m && offset+tx < k ? a[row*k+offset+tx] : 0;
                right[ty][tx] = offset+ty < k && col < n ? b[(offset+ty)*n+col] : 0;
                __syncthreads();
                #pragma unroll
                for (int q = 0; q < Tile; ++q) sum += left[ty][q]*right[q][tx];
                __syncthreads();
            }
            if (row < m && col < n) c[row*n+col] = sum;
        }
    }
}

int divideUp(int n, int d) { return (n+d-1)/d; }

// Warm up, then report medians of three complete runs. Wall time includes
// host-to-device and device-to-host copies but excludes allocation and checks.
template<class Upload, class Kernel, class Download>
void benchmark(const char* task, int m, int k, int n, dim3 grid, dim3 block,
               Upload upload, Kernel kernel, Download download) {
    cudaEvent_t start, stop;
    CUDA(cudaEventCreate(&start)); CUDA(cudaEventCreate(&stop));
    float device[3];
    double wall[3];
    for (int run = -1; run < 3; ++run) {
        auto begin = std::chrono::steady_clock::now();
        upload();
        CUDA(cudaEventRecord(start));
        kernel();
        CUDA(cudaGetLastError());
        CUDA(cudaEventRecord(stop));
        CUDA(cudaEventSynchronize(stop));
        download();
        auto end = std::chrono::steady_clock::now();
        if (run >= 0) {
            CUDA(cudaEventElapsedTime(&device[run], start, stop));
            wall[run] = std::chrono::duration<double, std::milli>(end-begin).count();
        }
    }
    CUDA(cudaEventDestroy(start)); CUDA(cudaEventDestroy(stop));
    std::sort(device, device+3); std::sort(wall, wall+3);
    printf("%s,%d,%d,%d,%u,%u,%u,%u,%.6f,%.6f,OK\n",
           task,m,k,n,grid.x,grid.y,block.x,block.y,device[1],wall[1]);
}

void q2() {
    for (auto dims : {std::pair<int,int>{100,100},{200,100},{1000,2000},{5000,4000}}) {
        int m = dims.first, k = dims.second, n = m;
        std::vector<float> a(size_t(m)*k), b(size_t(k)*n), c(size_t(m)*n);
        for (int i=0;i<m;++i) for(int q=0;q<k;++q) a[i*k+q] = 1+(i+q)%11;
        for (int q=0;q<k;++q) for(int j=0;j<n;++j) b[q*n+j] = 1+(3*q+j)%7;
        // A repeats every 11 rows and B every 7 columns. Direct CPU dot
        // products of the representative rows/columns cover every output cell.
        float reference[11][7] = {};
        for (int i=0;i<11;++i) for(int j=0;j<7;++j)
            for(int q=0;q<k;++q) reference[i][j] += a[i*k+q]*b[q*n+j];
        Device<float> da(a.size()), db(b.size()), dc(c.size());
        for (int tile : {8,16,32}) for (int factor : {1,2}) {
            dim3 block(tile,tile), grid(divideUp(divideUp(n,tile),factor),divideUp(m,tile));
            benchmark("matrix-matrix",m,k,n,grid,block,
                      [&]{da.upload(a); db.upload(b);},
                      [&]{
                          if(tile==8) matrixMatrix<8><<<grid,block>>>(da.ptr,db.ptr,dc.ptr,m,k,n);
                          else if(tile==16) matrixMatrix<16><<<grid,block>>>(da.ptr,db.ptr,dc.ptr,m,k,n);
                          else matrixMatrix<32><<<grid,block>>>(da.ptr,db.ptr,dc.ptr,m,k,n);
                      },
                      [&]{dc.download(c);});
            for (int i=0;i<m;++i) for(int j=0;j<n;++j) verify(c[i*n+j]==reference[i%11][j%7]);
        }
    }
}

int main() {
    CUDA(cudaFree(nullptr));
    puts("task,rows,inner,columns,grid_x,grid_y,block_x,block_y,kernel_ms,with_transfers_ms,verification");
    q2();
}
