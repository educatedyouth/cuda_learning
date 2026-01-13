#include "cuda_runtime.h"
#include <stdio.h>
#include <vector>
#include "../include/cuda_utils.h"
#include "../include/10_constant_memory.h"
#include "device_launch_parameters.h"
// ---------------------------------------------------------
// 1. 定义 Constant Memory
// 必须定义在全局作用域，前面加 __constant__
// 大小限制 64KB
// ---------------------------------------------------------
#define KERNEL_SIZE 256
__constant__ float c_kernel[KERNEL_SIZE];

// 全局内存版本：从 Global Memory 读取系数
__global__ void globalMemKernel(const float* in, const float* k, float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float sum = 0.0f;
        // 模拟卷积：每个线程都要读取整个系数数组 k
        for (int i = 0; i < KERNEL_SIZE; ++i) {
            // k 是 Global Memory 指针，没有缓存优化
            sum += in[idx] * k[i];
        }
        out[idx] = sum;
    }
}

// 常量内存版本：直接从 c_kernel 读取
__global__ void constMemKernel(const float* in, float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float sum = 0.0f;
        // 模拟卷积
        for (int i = 0; i < KERNEL_SIZE; ++i) {
            // 【关键】所有线程在同一时刻都访问 c_kernel[i]
            // 这触发了 Constant Memory 的 "广播" 机制
            // 只需要一次读取，广播给 Warp 里 32 个线程
            sum += in[idx] * c_kernel[i];
        }
        out[idx] = sum;
    }
}

void constantMemoryDemo() {
    printf("\n[Constant Memory] Benchmark...\n");
    int N = 10000000; // 1000万数据
    int bytes = N * sizeof(float);

    // 准备数据
    std::vector<float> h_in(N, 1.0f);
    std::vector<float> h_k(KERNEL_SIZE, 0.01f);
    std::vector<float> h_out(N);

    float* d_in, * d_out, * d_k;
    CHECK(cudaMalloc((void**)&d_in, bytes));
    CHECK(cudaMalloc((void**)&d_out, bytes));
    CHECK(cudaMalloc((void**)&d_k, KERNEL_SIZE * sizeof(float)));

    CHECK(cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_k, h_k.data(), KERNEL_SIZE * sizeof(float), cudaMemcpyHostToDevice));

    // ---------------------------------------------------------
    // 2. 初始化 Constant Memory
    // 必须使用 cudaMemcpyToSymbol，而不是普通的 cudaMemcpy
    // ---------------------------------------------------------
    CHECK(cudaMemcpyToSymbol(c_kernel, h_k.data(), KERNEL_SIZE * sizeof(float)));

    dim3 block(256);
    dim3 grid((N + block.x - 1) / block.x);

    // 计时 Global
    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);
    float ms_global = 0, ms_const = 0;

    cudaEventRecord(start);
    globalMemKernel << <grid, block >> > (d_in, d_k, d_out, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms_global, start, stop);
    printf("Global Memory Kernel: %.3f ms\n", ms_global);

    // 计时 Constant
    cudaEventRecord(start);
    constMemKernel << <grid, block >> > (d_in, d_out, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms_const, start, stop);
    printf("Constant Memory Kernel: %.3f ms\n", ms_const);

    printf("Speedup: %.2fx\n", ms_global / ms_const);

    CHECK(cudaFree(d_in)); CHECK(cudaFree(d_out)); CHECK(cudaFree(d_k));
    cudaEventDestroy(start); cudaEventDestroy(stop);
}