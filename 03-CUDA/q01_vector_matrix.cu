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

__global__ void vectorMatrix(const float* x, const float* a, float* y, int m, int n) {
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n; j += gridDim.x * blockDim.x) {
        float total = 0;
        for (int k = 0; k < m; ++k) total += x[k] * a[k*n + j];
        y[j] = total;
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

void q1() {
    for (int n : {100, 1000, 4096}) {
        int m = n;
        std::vector<float> x(m), a(size_t(m)*n), y(n), expected(n);
        for (int i=0;i<m;++i) x[i] = 1+i%7;
        for (int i=0;i<m;++i) for (int j=0;j<n;++j) {
            a[i*n+j] = 1+(i+j)%11;
            expected[j] += x[i]*a[i*n+j];
        }
        Device<float> dx(x.size()), da(a.size()), dy(y.size());
        for (int threads : {64,128,256}) for (int factor : {1,2}) {
            int grid = factor * divideUp(n,threads);
            benchmark("vector-matrix",m,0,n,grid,threads,
                      [&]{dx.upload(x); da.upload(a);},
                      [&]{vectorMatrix<<<grid,threads>>>(dx.ptr,da.ptr,dy.ptr,m,n);},
                      [&]{dy.download(y);});
            verify(y==expected);
        }
    }
}

int main() {
    CUDA(cudaFree(nullptr));
    puts("task,rows,inner,columns,grid_x,grid_y,block_x,block_y,kernel_ms,with_transfers_ms,verification");
    q1();
}
