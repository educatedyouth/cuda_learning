#include "cuda_runtime.h"
#include <stdio.h>
#include <vector>
#include "../include/cuda_utils.h"
#include "../include/07_aos_soa.h"
#include "device_launch_parameters.h"
// 数据量：1600万个点
static const int N = 1 << 24;

// ==========================================
// 模式 1: AoS (Array of Structures) - 典型的面向对象写法
// 内存布局: [x0, y0, z0], [x1, y1, z1], [x2, y2, z2] ...
// ==========================================
struct InnerStruct {
    float x;
    float y;
    float z;
};

__global__ void aosKernel(InnerStruct* data, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        // 【关键分析】
        // 线程 i 读取 data[i].x
        // 线程 i+1 读取 data[i+1].x
        // 两个 float 之间隔了 y 和 z (共 8 字节)
        // 这是一个 Stride = 12 bytes 的跨步访问！
        // GPU 必须加载很多无用数据才能凑齐这一 Warp 需要的 x。
        data[i].x += 10.0f;
        data[i].y += 10.0f;
        data[i].z += 10.0f;
    }
}

// ==========================================
// 模式 2: SoA (Structure of Arrays) - 数据导向设计 (DOD)
// 内存布局: [x0, x1, x2...], [y0, y1, y2...], [z0, z1, z2...]
// ==========================================
__global__ void soaKernel(float* x, float* y, float* z, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        // 【关键分析】
        // 线程 i 读取 x[i]
        // 线程 i+1 读取 x[i+1]
        // 两个地址是紧挨着的！
        // GPU 一次 Transaction 就能把这一个 Warp 需要的 x 全部读进来。
        // y 和 z 同理。
        x[i] += 10.0f;
        y[i] += 10.0f;
        z[i] += 10.0f;
    }
}

void aosVsSoaDemo() {
    printf("\n[AoS vs SoA] Memory Coalescing Benchmark (N=%d)...\n", N);
    size_t bytes = N * sizeof(InnerStruct); // AoS 总大小
    // SoA 总大小也是一样的，只是拆分了

    // 1. 准备数据 (AoS)
    InnerStruct* d_aos;
    CHECK(cudaMalloc((void**)&d_aos, bytes));

    // 2. 准备数据 (SoA)
    float* d_x, * d_y, * d_z;
    CHECK(cudaMalloc((void**)&d_x, N * sizeof(float)));
    CHECK(cudaMalloc((void**)&d_y, N * sizeof(float)));
    CHECK(cudaMalloc((void**)&d_z, N * sizeof(float)));

    // 配置
    int blockSize = 256;
    int gridSize = (N + blockSize - 1) / blockSize;

    // 创建 CUDA Event 用于精确计时
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    float milliseconds = 0;

    // ==========================================
    // 测试 AoS
    // ==========================================
    cudaEventRecord(start);
    aosKernel << <gridSize, blockSize >> > (d_aos, N);
    cudaEventRecord(stop);

    CHECK(cudaGetLastError());
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&milliseconds, start, stop);
    printf("AoS Time: %.3f ms (Strided Access)\n", milliseconds);

    // ==========================================
    // 测试 SoA
    // ==========================================
    cudaEventRecord(start);
    soaKernel << <gridSize, blockSize >> > (d_x, d_y, d_z, N);
    cudaEventRecord(stop);

    CHECK(cudaGetLastError());
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&milliseconds, start, stop);
    printf("SoA Time: %.3f ms (Coalesced Access)\n", milliseconds);

    // 清理
    CHECK(cudaFree(d_aos));
    CHECK(cudaFree(d_x)); CHECK(cudaFree(d_y)); CHECK(cudaFree(d_z));
    cudaEventDestroy(start); cudaEventDestroy(stop);
}