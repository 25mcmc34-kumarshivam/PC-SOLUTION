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

__host__ __device__ unsigned char escapeCount(int x, int y, int n) {
    double cr = -2.25+3.25*x/n, ci = -1.25+2.5*y/n;
    double re = 0, im = 0;
    int iteration = 0;
    while (iteration < 255 && re*re+im*im <= 4) {
        double next = re*re-im*im+cr;
        im = 2*re*im+ci;
        re = next;
        ++iteration;
    }
    return static_cast<unsigned char>(iteration);
}

__global__ void mandelbrot(unsigned char* image, int n) {
    for (int p = blockIdx.x*blockDim.x+threadIdx.x; p < n*n; p += gridDim.x*blockDim.x)
        image[p] = escapeCount(p%n, p/n, n);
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

void q4() {
    for(int n : {256,512,1024}) {
        std::vector<unsigned char> image(n*n), expected(n*n);
        for(int y=0;y<n;++y) for(int x=0;x<n;++x) expected[y*n+x]=escapeCount(x,y,n);
        Device<unsigned char> pixels(image.size());
        for(int threads : {64,128,256}) for(int factor : {1,2}) {
            int grid = divideUp(divideUp(n*n,threads),factor);
            benchmark("mandelbrot",n,0,n,grid,threads,[]{},
                      [&]{mandelbrot<<<grid,threads>>>(pixels.ptr,n);},
                      [&]{pixels.download(image);});
            verify(image==expected);
        }
        if(n==1024) {
            FILE* file = fopen("mandelbrot.pgm","wb");
            if(!file) { perror("mandelbrot.pgm"); exit(3); }
            fprintf(file,"P5\n%d %d\n255\n",n,n);
            if(fwrite(image.data(),1,image.size(),file)!=image.size() || fclose(file)!=0) exit(3);
        }
    }
}

int main() {
    CUDA(cudaFree(nullptr));
    puts("task,rows,inner,columns,grid_x,grid_y,block_x,block_y,kernel_ms,with_transfers_ms,verification");
    q4();
}
