#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <stdio.h>
#include "../include/CudaKernels.h"

// 1. CUDA 核函数 (在 GPU 上运行)
__global__ void vectorAddKernel(const int* a, const int* b, int* c, int size) {
    // 计算全局唯一的线程 ID
    int i = blockDim.x * blockIdx.x + threadIdx.x;

    // 可以在这里设置断点调试 GPU 逻辑
    if (i < size) {
        c[i] = a[i] + b[i];
        // printf 在较新的 GPU 上可以直接输出，用于调试
        printf("GPU Thread %d calculated: %d + %d = %d\n", i, a[i], b[i], c[i]);
    }
}

// 2. 封装函数 (在 CPU 上运行，用于配置和启动核函数)
void launchVectorAdd(const int* a, const int* b, int* c, int size) {
    int* d_a = nullptr;
    int* d_b = nullptr;
    int* d_c = nullptr;

    // 分配显存
    cudaMalloc((void**)&d_a, size * sizeof(int));
    cudaMalloc((void**)&d_b, size * sizeof(int));
    cudaMalloc((void**)&d_c, size * sizeof(int));

    // 数据从 Host (CPU) 拷贝到 Device (GPU)
    cudaMemcpy(d_a, a, size * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, b, size * sizeof(int), cudaMemcpyHostToDevice);

    // 计算 Grid 和 Block 维度
    int threadsPerBlock = 256;
    int blocksPerGrid = (size + threadsPerBlock - 1) / threadsPerBlock;

    printf("Launching Kernel with %d blocks and %d threads...\n", blocksPerGrid, threadsPerBlock);

    // 启动核函数
    vectorAddKernel << <blocksPerGrid, threadsPerBlock >> > (d_a, d_b, d_c, size);

    // 检查核函数启动是否有误
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA Error: %s\n", cudaGetErrorString(err));
    }

    // 等待 GPU 完成 (对于准确计时和调试很重要)
    cudaDeviceSynchronize();

    // 将结果拷回 CPU
    cudaMemcpy(c, d_c, size * sizeof(int), cudaMemcpyDeviceToHost);

    // 释放显存
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
}