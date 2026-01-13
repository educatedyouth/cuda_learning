#include "cuda_runtime.h"
#include <stdio.h>
#include <vector>
#include <random>
#include "../include/cuda_utils.h"
#include "../include/11_histogram.h"
#include "device_launch_parameters.h"
#define N 10000000 // 1000万数据
#define NUM_BINS 256 // 256个桶 (假设数据是 0-255 的灰度图片)

// ---------------------------------------------------------
// 版本 1: Global Atomic (最慢)
// 所有线程直接去撞击 Global Memory 的同一个地址
// ---------------------------------------------------------
__global__ void histogramGlobalKernel(const unsigned char* in, int* bins, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        unsigned char val = in[idx];
        // 多个 Block 的线程同时轰炸这里的 Global Memory
        atomicAdd(&bins[val], 1);
    }
}

// ---------------------------------------------------------
// 版本 2 (Refined): 工业级 Shared Memory Atomic
// 特性：
// 1. 鲁棒的初始化：支持任意 blockDim 和 NUM_BINS 的大小关系
// 2. Grid-Stride Loop：一个 Kernel 可以处理无限大的 N，复用 Shared Memory
// ---------------------------------------------------------
__global__ void histogramSharedKernel(const unsigned char* in, int* bins, int n) {
    // 1. 定义 Shared Memory
    // 如果 NUM_BINS 很大（超过 4KB），需要改用 extern __shared__ 动态分配
    __shared__ int s_bins[NUM_BINS];

    int tid = threadIdx.x;

    // -----------------------------------------------------
    // 步骤 A: 鲁棒的初始化 (Block-Stride Loop)
    // -----------------------------------------------------
    // 无论 blockDim.x 是 32 还是 1024，也无论 NUM_BINS 是 256 还是 4096
    // 这个循环都能保证每个 bin 都被且仅被一个线程清零
    for (int i = tid; i < NUM_BINS; i += blockDim.x) {
        s_bins[i] = 0;
    }

    // 必须同步！等待所有桶清零完毕
    __syncthreads();

    // -----------------------------------------------------
    // 步骤 B: 数据统计 (Grid-Stride Loop)
    // -----------------------------------------------------
    // 计算全局索引和步长
    int global_tid = blockIdx.x * blockDim.x + tid;
    int stride = blockDim.x * gridDim.x;

    // 线程不仅仅处理一个像素，而是跳跃式地处理整个数组
    // 这样做的好处是：增加了每个 Block 的工作量，摊薄了 初始化/写回 的开销
    for (int i = global_tid; i < n; i += stride) {
        unsigned char val = in[i];
        atomicAdd(&s_bins[val], 1);
    }

    // 必须同步！等待本 Block 所有线程统计完毕
    __syncthreads();

    // -----------------------------------------------------
    // 步骤 C: 鲁棒的汇聚写回 (Block-Stride Loop)
    // -----------------------------------------------------
    // 同样的循环逻辑，安全地把 Shared Memory 的结果加到 Global Memory
    for (int i = tid; i < NUM_BINS; i += blockDim.x) {
        int count = s_bins[i];
        // 只有当这个桶里有数据时才去 Global Memory 竞争，节省总线带宽
        if (count > 0) {
            atomicAdd(&bins[i], count);
        }
    }
}

void histogramDemo() {
    printf("\n[Histogram] Atomic Performance...\n");
    size_t bytes_in = N * sizeof(unsigned char);
    size_t bytes_bins = NUM_BINS * sizeof(int);

    // 准备数据 (生成随机 0-255)
    std::vector<unsigned char> h_in(N);
    std::vector<int> h_bins_global(NUM_BINS, 0);
    std::vector<int> h_bins_shared(NUM_BINS, 0);

    // 简单的随机生成
    for (int i = 0; i < N; i++) h_in[i] = rand() % NUM_BINS;

    unsigned char* d_in;
    int* d_bins;
    CHECK(cudaMalloc((void**)&d_in, bytes_in));
    CHECK(cudaMalloc((void**)&d_bins, bytes_bins));
    CHECK(cudaMemcpy(d_in, h_in.data(), bytes_in, cudaMemcpyHostToDevice));

    dim3 block(256);
    dim3 grid((N + block.x - 1) / block.x);

    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);
    float ms_global = 0, ms_shared = 0;

    // --- Run Global Atomic ---
    CHECK(cudaMemset(d_bins, 0, bytes_bins)); // 清零
    cudaEventRecord(start);
    histogramGlobalKernel << <grid, block >> > (d_in, d_bins, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms_global, start, stop);
    printf("Global Atomic Time: %.3f ms\n", ms_global);

    // --- Run Shared Atomic ---
    CHECK(cudaMemset(d_bins, 0, bytes_bins)); // 清零
    cudaEventRecord(start);
    histogramSharedKernel << <grid, block >> > (d_in, d_bins, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms_shared, start, stop);
    printf("Shared Atomic Time: %.3f ms\n", ms_shared);

    printf("Speedup: %.2fx\n", ms_global / ms_shared);

    CHECK(cudaFree(d_in)); CHECK(cudaFree(d_bins));
    cudaEventDestroy(start); cudaEventDestroy(stop);
}